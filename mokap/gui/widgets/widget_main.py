"""
Main control window for the application.
"""
import logging
import math
import os
import platform
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from threading import Thread
import numpy as np
import screeninfo
from PySide6.QtCore import QTimer, Qt, QThread
from PySide6.QtGui import QFont, QBrush, QColor, QPen, QGuiApplication, QIcon
from PySide6.QtWidgets import (QMainWindow, QVBoxLayout, QWidget, QFrame, QHBoxLayout, QLabel, QComboBox,
                               QPushButton, QGroupBox, QLineEdit, QCheckBox, QGraphicsView, QGraphicsScene,
                               QProgressBar, QApplication, QGraphicsRectItem, QGraphicsTextItem, QProgressDialog,
                               QDialog, QDialogButtonBox, QFormLayout, QDoubleSpinBox, QFileDialog)
from mokap.utils import hex_to_hls, pretty_size, get_size
from mokap.gui import GUI_LOGGER
from mokap.gui.style import *
from mokap.gui.widgets import (CalibrationVideoWindow, RecordingVideoWindow, Viewer3D,
                               UI_UPDATE_FPS, CALIB_HARDWARE_FPS_MAX)
from mokap.gui.workers import BoardRefiner, CalibrationCoordinator, MultiviewWorker
from lucida import CameraRig, CameraModel, Intrinsics, Extrinsics
from lucida.calibration import CalibrationTarget, CharucoBoard, ChessBoard, Profile

logger = logging.getLogger(__name__)

# TODO: Get rid of the default board
DEFAULT_BOARD = CharucoBoard(rows=6, cols=5, square_length=1.5, marker_size=4)


class OpticsPromptDialog(QDialog):
    """Asks for the focal length and pixel pitch of cameras without intrinsics."""

    def __init__(self, camera_names, parent=None):
        super().__init__(parent)

        self.setWindowTitle('Optics')

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            f"No calibration data for: {', '.join(camera_names)}.\n"
            f"Enter the focal length and sensor pixel pitch\n"
            f"(skip to start from a rough estimation)"
        ))

        form = QFormLayout()
        self.focal_spin = QDoubleSpinBox()
        self.focal_spin.setRange(1.0, 1000.0)
        self.focal_spin.setValue(50.0)
        self.focal_spin.setSuffix(" mm")
        form.addRow("Focal length:", self.focal_spin)

        self.pitch_spin = QDoubleSpinBox()
        self.pitch_spin.setRange(0.1, 50.0)
        self.pitch_spin.setDecimals(3)
        self.pitch_spin.setValue(3.45)
        self.pitch_spin.setSuffix(" µm")
        form.addRow("Pixel pitch:", self.pitch_spin)
        layout.addLayout(form)

        buttons = QDialogButtonBox()
        apply_btn = buttons.addButton('Apply', QDialogButtonBox.AcceptRole)
        skip_btn = buttons.addButton('Skip', QDialogButtonBox.RejectRole)

        apply_btn.clicked.connect(self.accept)
        skip_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)


class MainControls(QMainWindow):
    """Main control window."""

    def __init__(self, camera_controller):
        super().__init__()

        self.setWindowTitle('Controls')

        # References
        self.gui_logger = GUI_LOGGER
        self.controller = camera_controller

        config = self.controller.config or {}

        # Create camera rig
        calib_path = Path(config.get('calibration_file', 'camera_rig.toml'))
        loaded_rig = CameraRig.load(calib_path) if calib_path.is_file() else None

        camera_models = []
        for hw_cam in self.controller.cameras:
            if loaded_rig is not None and hw_cam.name in loaded_rig:
                camera_models.append(loaded_rig[hw_cam.name].copy())
            else:
                intrinsics = Intrinsics(image_size=hw_cam.roi[2:], distortion_model='standard')
                camera_models.append(CameraModel(intrinsics, Extrinsics(), name=hw_cam.name))

        self.rig = CameraRig(camera_models)

        logger.info(f"Created CameraRig with cameras: {[c.name for c in self.rig]}")

        # Calibration board parameters
        board = DEFAULT_BOARD
        board_path = Path(config.get('board_file', 'board.toml'))

        if board_path.is_file():
            try:
                loaded_board = CalibrationTarget.load(board_path)

                if not isinstance(loaded_board, ChessBoard):
                    raise ValueError(f"{type(loaded_board).__name__} is not supported")

                board = loaded_board

            except Exception as e:
                logger.error(f"Could not load board '{board_path}': {e}. Using a default board.")
        else:
            logger.warning(f"No board file at '{board_path}': using a default board (see the 3D view's 'Edit Board').")

        profile_ref = str(config.get('calibration_profile', 'macro'))   # preset name or TOML path
        try:
            profile = Profile.load(profile_ref)
        except (FileNotFoundError, ValueError) as e:
            logger.error(f"Could not load calibration profile '{profile_ref}': {e}. Using 'macro'.")
            profile_ref, profile = 'macro', Profile.load('macro')

        self.coordinator = CalibrationCoordinator(self.rig, board, profile, profile_ref)

        # Multiview worker and board refiner (created when entering calibration mode)
        self.multiview_worker = None
        self.board_refiner = None
        self.board_refiner_thread = None
        self.multiview_thread = None

        self._calib_import_dir = None

        # Camera info
        self.nb_cams = self.controller.nb_cameras
        self._cameras_names = tuple(hwcam.name for hwcam in self.controller.cameras)

        self.sources_shapes_hw = {
            hwcam.name: (hwcam.roi[3], hwcam.roi[2])
            for hwcam in self.controller.cameras
        }

        # Camera colours
        self.main_colours = {
            hwcam.name: self.controller.colours[hwcam.unique_id]
            for hwcam in self.controller.cameras
        }
        self.secondary_colours = {
            k: col_white if hex_to_hls(v)[1] < 60 else col_black
            for k, v in self.main_colours.items()
        }

        # Monitor setup
        self.selected_monitor = None
        self._monitors = screeninfo.get_monitors()
        self._set_monitor()

        # State
        self.is_calibrating = False
        self.is_recording = False
        self._intrinsics_prompted = False

        # Window references
        self.viewer_3d = None
        self.video_windows = []
        self.calibration_views = {}

        self._session_size = 0
        self._size_worker_active = True
        self._size_worker = Thread(target=self._poll_session_size_loop, daemon=True)
        self._size_worker.start()

        # Build UI
        self._init_gui()

        # Keep track of fps settings to restore them after calib
        self._recording_framerates = {}

        # Start secondary windows
        self._start_secondary_windows()

        # Slow update timer
        self.timer_slow = QTimer(self)
        self.timer_slow.timeout.connect(self._update_main)
        self.timer_slow.start(int(1.0 / UI_UPDATE_FPS * 1000))

    @property
    def cameras_names(self):
        return list(self._cameras_names)

    def get_camera_index(self, unique_id: str) -> int:
        """Find camera index by unique ID."""
        for i, cam in enumerate(self.controller.cameras):
            if cam.unique_id == unique_id:
                return i
        raise ValueError(f"Camera not found: {unique_id}")

    # GUI setup

    def _init_gui(self):
        """Build the main control GUI."""

        self.main_layout = QVBoxLayout()
        self.main_layout.setContentsMargins(5, 5, 5, 5)
        self.main_layout.setSpacing(5)

        central_widget = QWidget()
        central_widget.setLayout(self.main_layout)
        self.setCentralWidget(central_widget)

        # Toolbar
        toolbar = QFrame()
        toolbar.setFixedHeight(38)
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(3, 0, 3, 0)

        toolbar_layout.addWidget(QLabel('Mode: '))

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(['Recording', 'Calibration'])
        self.mode_combo.currentIndexChanged.connect(self._toggle_calib_record)
        toolbar_layout.addWidget(self.mode_combo, 1)

        toolbar_layout.addStretch(2)

        self.button_exit = QPushButton("Exit (Esc)")
        self.button_exit.clicked.connect(self.quit)
        self.button_exit.setStyleSheet(f"background-color: {col_red}; color: {col_white};")
        toolbar_layout.addWidget(self.button_exit)

        self.main_layout.addWidget(toolbar)

        # Main content
        content = QWidget()
        content_layout = QHBoxLayout(content)

        # Left pane: Acquisition controls
        left_pane = QGroupBox("Acquisition")
        left_pane.setMinimumWidth(400)
        left_layout = QVBoxLayout(left_pane)

        # Session name
        name_widget = QWidget()
        name_layout = QHBoxLayout(name_widget)
        name_layout.addWidget(QLabel('Name: '))

        self.acq_name_textbox = QLineEdit()
        self.acq_name_textbox.setDisabled(True)
        self.acq_name_textbox.setText(self.controller.session_name)
        self.acq_name_textbox.setPlaceholderText("Default name: yymmdd-hhmm")
        # Connect returnPressed to save the name when Enter is pressed
        self.acq_name_textbox.returnPressed.connect(self._apply_session_name)
        name_layout.addWidget(self.acq_name_textbox, 1)

        self.acq_name_edit_btn = QPushButton("Edit")
        self.acq_name_edit_btn.setCheckable(True)
        self.acq_name_edit_btn.clicked.connect(self._toggle_text_editing)
        name_layout.addWidget(self.acq_name_edit_btn)

        left_layout.addWidget(name_widget)

        # Path display
        path_label_widget = QWidget()
        path_label_layout = QHBoxLayout(path_label_widget)
        self.current_dir_label = QLabel()
        self.current_dir_label.setStyleSheet(f"color: {col_darkgray};")
        self.current_dir_label.setWordWrap(True)
        self.current_dir_label.setText(f'{self.controller.full_path.resolve()}')
        path_label_layout.addWidget(self.current_dir_label)

        self.button_open_folder = QPushButton("Open")
        self.button_open_folder.clicked.connect(self._open_session_folder)
        path_label_layout.addWidget(self.button_open_folder)

        left_layout.addWidget(path_label_widget)

        # Buttons
        btns_h = 60

        self.button_acquisition = QPushButton("Acquisition off")
        self.button_acquisition.setMinimumHeight(btns_h)
        self.button_acquisition.setCheckable(True)
        self.button_acquisition.setIcon(QIcon(icon_capture_bw))
        self.button_acquisition.clicked.connect(self._toggle_acquisition)
        left_layout.addWidget(self.button_acquisition)

        self.button_snapshot = QPushButton("Snapshot")
        self.button_snapshot.setMinimumHeight(btns_h)
        self.button_snapshot.setIcon(QIcon(icon_snapshot_bw))
        self.button_snapshot.clicked.connect(self._take_snapshot)
        self.button_snapshot.setDisabled(True)
        left_layout.addWidget(self.button_snapshot)

        self.button_recpause = QPushButton("Not recording (Space)")
        self.button_recpause.setMinimumHeight(btns_h)
        self.button_recpause.setCheckable(True)
        self.button_recpause.setIcon(QIcon(icon_rec_bw))
        self.button_recpause.clicked.connect(self._toggle_recording)
        self.button_recpause.setDisabled(True)
        left_layout.addWidget(self.button_recpause)

        content_layout.addWidget(left_pane, 4)

        # Right pane: Secondary windows
        right_pane = QWidget()
        right_pane.setMinimumWidth(300)
        right_layout = QVBoxLayout(right_pane)

        windows_group = QGroupBox('Secondary windows')
        windows_layout = QVBoxLayout(windows_group)

        # Window visibility checkboxes
        self.secondary_windows_visibility_buttons = []
        for i in range(self.nb_cams):
            checkbox = QCheckBox(f"Camera {i}")
            checkbox.setChecked(True)
            checkbox.setMinimumHeight(25)
            windows_layout.addWidget(checkbox)
            self.secondary_windows_visibility_buttons.append(checkbox)

        right_layout.addWidget(windows_group)

        # Monitor selector
        monitor_group = QGroupBox('Active monitor')
        monitor_layout = QVBoxLayout(monitor_group)

        self.monitors_buttons = QGraphicsView()
        self.monitors_buttons_scene = QGraphicsScene()
        self.monitors_buttons.setScene(self.monitors_buttons_scene)
        self.monitors_buttons.setStyleSheet("border: none; background-color: transparent;")

        if 'Darwin' in sys.platform:
            self.monitors_buttons.viewport().setAttribute(
                Qt.WidgetAttribute.WA_AcceptTouchEvents, False
            )

        monitor_layout.addWidget(self.monitors_buttons)
        right_layout.addWidget(monitor_group)

        # Memory pressure
        mem_group = QGroupBox('Memory')
        mem_layout = QVBoxLayout(mem_group)

        self._mem_pressure_bar = QProgressBar()
        self._mem_pressure_bar.setRange(0, 100)
        self._mem_pressure_bar.setValue(0)
        mem_layout.addWidget(self._mem_pressure_bar)

        self.frames_saved_label = QLabel("Saved: (0 B)")
        mem_layout.addWidget(self.frames_saved_label)

        right_layout.addWidget(mem_group)
        right_layout.addStretch()

        content_layout.addWidget(right_pane, 3)
        self.main_layout.addWidget(content)

    # Mode switching

    def _toggle_calib_record(self, idx: int):
        """Switch between Recording and Calibration modes."""

        # The combo is disabled while recording but guard anyway
        if self.controller.recording:
            logger.warning('Cannot switch mode while recording.')
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(1 if self.is_calibrating else 0)
            self.mode_combo.blockSignals(False)
            return

        # Clean up old windows
        self._stop_secondary_windows()

        # Update State
        self.is_calibrating = (idx == 1)
        self.is_recording = False

        if self.is_calibrating:
            self._ensure_intrinsics_seeded()

            if self.controller.hardware_triggered:
                self._recording_framerates['trigger'] = self.controller.framerate
                self.controller.framerate = CALIB_HARDWARE_FPS_MAX
                logger.info(f"[Hardware Trigger] Limit applied for calibration: {CALIB_HARDWARE_FPS_MAX} fps")
            else:
                # Save current state and cap framerate
                for cam in self.controller.cameras:
                    self._recording_framerates[cam.name] = cam.framerate

                    if cam.framerate > CALIB_HARDWARE_FPS_MAX:
                        try:
                            cam.framerate = CALIB_HARDWARE_FPS_MAX
                            logger.info(f"[{cam.name}] Limit applied for calibration: {CALIB_HARDWARE_FPS_MAX} fps")
                        except Exception as e:
                            logger.warning(f"[{cam.name}] Could not cap framerate for calibration: {e}")
        else:
            if self.controller.hardware_triggered:
                prev_fps = self._recording_framerates.get('trigger')
                self.controller.framerate = prev_fps
                logger.info(f"[Hardware Trigger] Restored framerate: {prev_fps} fps")
            else:
                # Restore previous framerate (unconstrained)
                for cam in self.controller.cameras:
                    prev_fps = self._recording_framerates.get(cam.name)
                    if prev_fps is not None and cam.framerate != prev_fps:
                        try:
                            cam.framerate = prev_fps
                            logger.info(f"[{cam.name}] Restored framerate: {prev_fps} fps")
                        except Exception as e:
                            logger.warning(f"[{cam.name}] Could not restore framerate: {e}")

        # Restart windows
        self._start_secondary_windows()

    def _ensure_intrinsics_seeded(self):
        """Once per session, ask for the lens specs of cameras without intrinsics."""
        if self._intrinsics_prompted:
            return

        unset = [(hw, self.rig[hw.name]) for hw in self.controller.cameras if not self.rig[hw.name].intrinsics.is_set]
        if not unset:
            return

        self._intrinsics_prompted = True
        dialog = OpticsPromptDialog([cam.name for _, cam in unset], self)
        if dialog.exec() != QDialog.Accepted:
            return

        focal, pixel_pitch = dialog.focal_spin.value(), dialog.pitch_spin.value()
        for hw, cam in unset:
            cam.intrinsics = Intrinsics.from_specs(
                image_size=hw.resolution, focal=focal, pixel_pitch=pixel_pitch,
                roi=hw.roi, distortion_model='standard',
                metadata={'lens_focal': focal}  # the bundle adjustment's focal prior (lens_tolerance)
            )

    # Session name editing

    def _toggle_text_editing(self, checked):
        """Toggle session name editing."""
        if checked:
            # Entering edit mode - only allow if not acquiring
            if self.controller.acquiring:
                self.acq_name_edit_btn.setChecked(False)
                logger.warning("Cannot edit session name while acquisition is running.")
                return
            self.acq_name_textbox.setDisabled(False)
            self.acq_name_edit_btn.setText("Save")
            self.acq_name_textbox.setFocus()
            self.acq_name_textbox.selectAll()
        else:
            # Exiting edit mode - apply the name
            self._apply_session_name()
            self.acq_name_textbox.setDisabled(True)
            self.acq_name_edit_btn.setText("Edit")

    def _apply_session_name(self):
        """Apply the session name from the textbox to the controller."""
        new_name = self.acq_name_textbox.text().strip()
        if not new_name:
            # If empty, restore the current name
            self.acq_name_textbox.setText(self.controller.session_name)
            return

        if new_name == self.controller.session_name:
            # No change
            return

        try:
            self.controller.session_name = new_name
            # Update textbox with the actual name (might be modified if folder existed)
            self.acq_name_textbox.setText(self.controller.session_name)
            # Update path label
            self.current_dir_label.setText(f'{self.controller.full_path.resolve()}')
            logger.info(f"Session name changed to: {self.controller.session_name}")
        except RuntimeError as e:
            # Can't change name while acquiring
            logger.error(f"Cannot change session name: {e}")
            self.acq_name_textbox.setText(self.controller.session_name)
        except Exception as e:
            logger.error(f"Failed to change session name: {e}")
            self.acq_name_textbox.setText(self.controller.session_name)

    # Main actions

    def _sync_recording_ui(self, on: bool):
        self.button_recpause.blockSignals(True)
        self.button_recpause.setChecked(on)
        self.button_recpause.blockSignals(False)

        if on:
            self.button_recpause.setText("RECORDING (Space to stop)")
            self.button_recpause.setIcon(QIcon(icon_rec_on))
            self.button_recpause.setStyleSheet(
                f"background-color: {col_red}; color: {col_white};"
            )
        else:
            self.button_recpause.setText("Not recording (Space)")
            self.button_recpause.setIcon(QIcon(icon_rec_bw))
            self.button_recpause.setStyleSheet("")

        # Switching mode tears the video windows down
        self.mode_combo.setEnabled(not on)
        self.is_recording = on

    def _toggle_acquisition(self, checked):

        if checked:
            self.controller.start_acquisition()
        else:
            self.controller.stop_acquisition()
            self._sync_recording_ui(False)  # stopping acquisition stops the recording too

        # The controller can refuse (e.g. no cameras connected)
        actual = self.controller.acquiring
        if actual != checked:
            logger.warning(f"Acquisition did not {'start' if checked else 'stop'} (see log above).")

        self.button_acquisition.blockSignals(True)
        self.button_acquisition.setChecked(actual)
        self.button_acquisition.blockSignals(False)

        if actual:
            self.button_acquisition.setText("Acquisition ON")
            self.button_acquisition.setIcon(QIcon(icon_capture))
            self.button_acquisition.setStyleSheet(
                f"background-color: {col_green}; color: {col_white};"
            )
        else:
            self.button_acquisition.setText("Acquisition off")
            self.button_acquisition.setIcon(QIcon(icon_capture_bw))
            self.button_acquisition.setStyleSheet("")

        self.button_snapshot.setEnabled(actual)
        self.button_recpause.setEnabled(actual)
        self.acq_name_edit_btn.setEnabled(not actual)

    def _toggle_recording(self, checked):
        if checked:
            self.controller.start_recording()
        else:
            self.controller.stop_recording()

        # start_recording() fast-fails if the previous session is still finalising
        actual = self.controller.recording
        if actual != checked:
            logger.warning(f"Recording did not {'start' if checked else 'stop'} (see log above).")
        self._sync_recording_ui(actual)

    def _take_snapshot(self):
        self.button_snapshot.setEnabled(False)
        Thread(target=self.controller.take_snapshot, daemon=True).start()

        # Debounce
        QTimer.singleShot(1000, lambda: self.button_snapshot.setEnabled(self.controller.acquiring))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space and self.button_recpause.isEnabled():
            self.button_recpause.click()
            event.accept()
            return
        super().keyPressEvent(event)

    # Secondary windows

    def _start_secondary_windows(self):
        self.calibration_views = {}

        if self.is_calibrating:
            self._init_multiview_worker()
            self._init_board_refiner()

        # Create camera windows
        for i, cam in enumerate(self.controller.cameras):
            if self.is_calibrating:
                w = CalibrationVideoWindow(cam, self, self.coordinator.board)
                self.calibration_views[cam.name] = w

                self._wire_calibration_camera(w, cam.name)
            else:
                w = RecordingVideoWindow(cam, self)

            self.video_windows.append(w)

            btn = self.secondary_windows_visibility_buttons[i]
            btn.setText(f" {w.name.title()} camera")
            btn.setStyleSheet(
                f"border-radius: 5px; padding: 0 10 0 10; "
                f"color: {w.secondary_colour}; background-color: {w.colour};"
            )
            btn.clicked.connect(w.toggle_visibility)
            btn.setChecked(True)

            w.show()

        if self.is_calibrating:
            self.viewer_3d = Viewer3D(self)
            self.viewer_3d.show()
            self.multiview_worker.scene_updated.connect(self.viewer_3d.update_3d_scene)
            self.multiview_thread.start()   # once everything is connected: scenes are only sent when they change

        self.tile_windows()

        if self.is_calibrating and self.viewer_3d:
            self.viewer_3d.raise_()

    def _init_multiview_worker(self):
        self.multiview_worker = MultiviewWorker(self.rig, self.coordinator.board, profile=self.coordinator.profile,
                                                rig_refined=self.coordinator.rig_refined)
        self.multiview_thread = QThread()
        self.multiview_worker.moveToThread(self.multiview_thread)

        # Connect Multiview -> Coordinator
        self.multiview_worker.anchor_rebased.connect(self.coordinator.set_seed_camera)
        self.multiview_worker.refinement_complete.connect(self.coordinator.notify_refinement)

        # Connect Coordinator -> Multiview
        self.coordinator.broadcast_rig_refined.connect(self.multiview_worker.set_rig_refined)
        self.coordinator.broadcast_board_changed.connect(self.multiview_worker.update_board)
        self.coordinator.broadcast_profile_changed.connect(self.multiview_worker.update_profile)
        self.coordinator.broadcast_anchor_camera_changed.connect(self.multiview_worker.set_anchor_camera)
        self.coordinator.request_load.connect(self.multiview_worker.load_rig)
        self.multiview_worker.rig_loaded.connect(self.coordinator.notify_loaded)

    def _init_board_refiner(self):
        self.board_refiner = BoardRefiner(self.coordinator.board, self.coordinator.profile)
        self.board_refiner_thread = QThread()
        self.board_refiner.moveToThread(self.board_refiner_thread)

        self.board_refiner.board_refined.connect(self.coordinator.on_board_refined)
        self.coordinator.broadcast_rig_refined.connect(self.board_refiner.reset)
        self.coordinator.broadcast_parameters_loaded.connect(self.board_refiner.reset)
        self.coordinator.broadcast_board_changed.connect(self.board_refiner.update_board)
        self.coordinator.broadcast_profile_changed.connect(self.board_refiner.update_profile)

        self.board_refiner_thread.start()

    def _wire_calibration_camera(self, view_window, cam_name):
        """Helper to wire a single camera's detector/worker."""

        # Coordinator -> Window/Worker (global events)
        self.coordinator.broadcast_rig_refined.connect(view_window._worker.set_rig_refined)
        self.coordinator.broadcast_board_changed.connect(view_window._detector.update_board)
        self.coordinator.broadcast_board_changed.connect(view_window._worker.update_board)
        self.coordinator.broadcast_profile_changed.connect(view_window._worker.update_profile)

        self.coordinator.broadcast_parameters_loaded.connect(view_window._on_parameters_loaded)  # UI checkboxes
        self.coordinator.broadcast_parameters_loaded.connect(view_window._worker.resync)

        # A QObject slot, queued onto the multiview thread (a lambda would run in each detector's thread)
        view_window._detector.detection_ready.connect(self.multiview_worker.on_detection, Qt.QueuedConnection)

        self.multiview_worker.board_history_updated.connect(view_window._on_board_history_updated)

        # Solved cameras -> board refinement -> every camera solved again
        view_window._worker.solved.connect(self.board_refiner.on_solved)
        self.board_refiner.board_refined.connect(view_window._worker.on_board_refined)

    def _stop_secondary_windows(self):
        """Close and clean up secondary windows."""

        for w in self.video_windows:
            w._force_destroy = True
            w.close()

        if self.viewer_3d:
            self.viewer_3d._force_destroy = True
            self.viewer_3d.close()

        self.video_windows.clear()
        self.calibration_views.clear()
        self.viewer_3d = None

        if self.multiview_thread:
            self.multiview_thread.quit()
            self.multiview_thread.wait()
            self.multiview_thread = None
            self.multiview_worker = None

        if self.board_refiner_thread:
            self.board_refiner_thread.quit()
            self.board_refiner_thread.wait()
            self.board_refiner_thread = None
            self.board_refiner = None

    def get_visible_windows(self, include_main=False):
        """Get list of visible windows."""
        try:
            windows = [w for w in self.video_windows if w.isVisible()]
            if self.viewer_3d and self.viewer_3d.isVisible():
                windows.append(self.viewer_3d)
            if include_main:
                windows.append(self)
        except RuntimeError:
            # A window's underlying Qt C++ object was already deleted
            windows = []
        return windows

    def tile_windows(self):
        """Arrange the visible windows in a grid on the selected monitor."""

        self.raise_()  # Bring main window to top

        ax, ay, aw, ah = self._available_screen_space()

        windows = self.get_visible_windows(include_main=True)
        n = len(windows)
        if n == 0:
            return

        cols = max(1, math.ceil(math.sqrt(n)))
        rows = math.ceil(n / cols)

        cell_w = aw // cols
        cell_h = ah // rows

        for i, win in enumerate(windows):
            row, col = divmod(i, cols)
            new_x = ax + col * cell_w
            new_y = ay + row * cell_h
            win.move(new_x, new_y)

    def _available_screen_space(self):
        """
        Get the available screen space (excluding taskbar/dock) for the selected monitor.
        Returns (x, y, width, height).
        """
        # Default to primary screen
        geom = QGuiApplication.primaryScreen().availableGeometry()

        # Try to find the matching QScreen for the selected monitor
        if self.selected_monitor:
            m = self.selected_monitor
            for screen in QGuiApplication.screens():
                rect = screen.geometry()
                if (rect.x() == m.x and rect.y() == m.y and
                        rect.width() == m.width and rect.height() == m.height):
                    geom = screen.availableGeometry()
                    break

        return geom.x(), geom.y(), geom.width(), geom.height()

    # Calibration I/O

    def ask_calibration_file(self, parent, title: str) -> str:
        """Open-file dialog for a calibration TOML."""

        start = self._calib_import_dir or str(self.controller.full_path.parent)

        file_path, _ = QFileDialog.getOpenFileName(parent, title, start, "TOML Files (*.toml)")
        if file_path:
            self._calib_import_dir = str(Path(file_path).parent)

        return file_path

    # Other actions

    def _open_session_folder(self):

        path = self.controller.full_path.resolve()

        try:
            if 'Linux' in platform.system():
                subprocess.Popen(['xdg-open', path])
            elif 'Windows' in platform.system():
                os.startfile(path)
            elif 'Darwin' in platform.system():
                subprocess.Popen(['open', path])

        except Exception as e:
            logger.warning(f"Could not open session folder: {e}")

    # Monitors management

    def _set_monitor(self, idx=None):
        """Set the active monitor."""
        if len(self._monitors) > 1 and idx is None:
            self.selected_monitor = next(
                (m for m in self._monitors if m.is_primary),
                self._monitors[0]
            )
        elif idx is not None and idx < len(self._monitors):
            self.selected_monitor = self._monitors[idx]
        else:
            self.selected_monitor = self._monitors[0]

    def _monitor_update(self, idx, event=None):
        """Handle monitor selection click."""
        self._set_monitor(idx)
        self._update_monitors_buttons()

    def _update_monitors_buttons(self):
        """Update monitor selector display."""
        self.monitors_buttons_scene.clear()

        SCALE = 40
        visible_wins = self.get_visible_windows(include_main=True)

        for i, m in enumerate(self._monitors):
            mx, my = m.x // SCALE, m.y // SCALE
            mw, mh = m.width // SCALE, m.height // SCALE

            # Monitor background
            col = '#7f7f7f' if m == self.selected_monitor else '#807f7f7f'
            rect = QGraphicsRectItem(mx, my, mw - 2, mh - 2)
            rect.setBrush(QBrush(QColor(col)))
            rect.setPen(QPen(Qt.PenStyle.NoPen))
            rect.mousePressEvent = partial(self._monitor_update, i)
            rect.setZValue(0)
            self.monitors_buttons_scene.addItem(rect)

            # Window silhouettes
            for win in visible_wins:
                geom = win.geometry()
                center = geom.center()

                if (m.x <= center.x() < m.x + m.width and
                        m.y <= center.y() < m.y + m.height):
                    sx = geom.x() // SCALE
                    sy = geom.y() // SCALE
                    sw = max(1, geom.width() // SCALE)
                    sh = max(1, geom.height() // SCALE)

                    sil = QGraphicsRectItem(sx, sy, sw, sh)
                    sil.setBrush(QBrush(QColor('#b1b1b1b1')))
                    sil.setPen(QPen(Qt.PenStyle.NoPen))
                    sil.setZValue(1)
                    self.monitors_buttons_scene.addItem(sil)

            # Monitor number
            text = QGraphicsTextItem(f"{i}")
            text.setDefaultTextColor(QColor('#ffffffff'))
            text.setFont(QFont(DEFAULT_FONT, 9))
            text.setPos(mx + 2, my + mh - text.boundingRect().height() - 2)
            text.setZValue(2)
            self.monitors_buttons_scene.addItem(text)

    # Updates

    def _poll_session_size_loop(self):
        while self._size_worker_active:
            try:
                path = self.controller.full_path
                self._session_size = get_size(path) if path.is_dir() else 0
            except Exception:
                pass
            time.sleep(1.0)

    def _update_main(self):
        """Slow periodic update."""

        self._update_monitors_buttons()

        lost = sum(self.controller.nb_lost_frames)
        self.frames_saved_label.setText(f'Saved: {pretty_size(self._session_size)}'
                                        + (f' ({lost} frames LOST)' if lost else ''))
        self.frames_saved_label.setStyleSheet('color: red; font-weight: bold;' if lost else '')

        buffers = np.array(self.controller.nb_buffered_frames)
        # fullest buffer: a single camera falling behind is enough to lose frames
        pressure = np.max(buffers / self.controller.buffer_size, initial=0.0)
        bar_val = int(pressure * 100) if np.isfinite(pressure) else 0
        self._mem_pressure_bar.setValue(bar_val)

    # Shutdown

    def quit(self):
        """Clean shutdown."""

        self.timer_slow.stop()
        self._size_worker_active = False
        self._stop_secondary_windows()

        if self.controller.acquiring:
            self.controller.stop_acquisition()

        # Session finalisation (writers closing, metadata, etc) runs on daemon threads: wait for it
        if self.controller.busy_finalizing:
            progress = QProgressDialog("Finishing writing files...", None, 0, 0, self)
            progress.setWindowTitle("Mokap")
            progress.setWindowModality(Qt.ApplicationModal)
            progress.setMinimumDuration(0)
            progress.show()

            # Must outlast the writers' worst case (~300s in FFmpegWriter.close + the finalise thread's wait)
            deadline = time.monotonic() + 360.0
            while self.controller.busy_finalizing and time.monotonic() < deadline:
                QApplication.processEvents()
                time.sleep(0.05)

            progress.close()
            if self.controller.busy_finalizing:
                logger.error("Finalisation did not complete within 6 minutes, exiting anyway.")

        self.controller.disconnect_cameras()

        QApplication.instance().quit()

    def closeEvent(self, event):
        """Handle window close."""
        event.ignore()
        self.quit()