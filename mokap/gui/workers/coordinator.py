import logging
from typing import Optional, Union
from PySide6.QtCore import QObject, Signal, Slot
from lucida import CameraRig
from lucida.calibration import ChessBoard, CharucoBoard

logger = logging.getLogger(__name__)


class CalibrationCoordinator(QObject):
    """Coordinates calibration stage/anchor state across all workers."""

    broadcast_stage = Signal(int)
    broadcast_board_changed = Signal(object)  # ChessBoard or CharucoBoard
    broadcast_reset = Signal()
    broadcast_parameters_loaded = Signal()
    broadcast_anchor_camera_changed = Signal(str)
    request_refinement = Signal()

    def __init__(self, rig: 'CameraRig'):
        super().__init__()
        
        self._rig = rig
        self._current_stage = 0

        anchor = rig.anchor_camera  # a CameraModel or None (not a name)
        self._anchor_cam: Optional[str] = anchor.name if anchor is not None else None
        if not self._anchor_cam and len(rig) > 0:
            self._anchor_cam = rig[0].name

    @property
    def rig(self) -> 'CameraRig':
        return self._rig

    # Stage management

    @Slot(int)
    def set_stage(self, stage: int):
        """Set the calibration stage: 0 = Intrinsics (monocular), 1 = Extrinsics (multiview)."""
        if stage == self._current_stage:
            return

        logger.info(f"[Coordinator] Stage transition: {self._current_stage} -> {stage}")

        if stage == 0:
            self.broadcast_reset.emit()  # going back to Intrinsics needs a full reset

        self._current_stage = stage
        self.broadcast_stage.emit(stage)

    # Board management

    @Slot(object)
    def update_board(self, new_board: Union['ChessBoard', 'CharucoBoard']):
        """Swap the calibration board: invalidates all accumulated calibration data."""
        logger.info("[Coordinator] Board parameters changed. Triggering full reset.")

        self._current_stage = 0
        self.broadcast_stage.emit(0)
        self.broadcast_reset.emit()
        self.broadcast_board_changed.emit(new_board)

    # Seed camera

    @Slot(str)
    def set_seed_camera(self, camera_name: str):
        """User manually changed the seed via UI."""
        try:
            self._rig.get_index(camera_name)
            self._anchor_cam = camera_name
            logger.info(f"[Coordinator] Seed camera set to: {camera_name}")
            self.broadcast_anchor_camera_changed.emit(camera_name)
        except KeyError:
            logger.error(f"[Coordinator] Unknown camera: {camera_name}")

    @Slot(str)
    def notify_anchor_changed(self, new_anchor_name: str):
        """The Worker/Tool automatically picked a better anchor."""
        self._anchor_cam = new_anchor_name
        self.broadcast_anchor_camera_changed.emit(new_anchor_name)

    # Multiview refinement

    @Slot()
    def trigger_refinement(self):
        """Entry point for the GUI button."""
        if self._current_stage == 0:
            logger.warning("[Coordinator] Cannot refine in Intrinsics stage.")
            return

        logger.info("[Coordinator] Triggering system-wide refinement...")
        self.request_refinement.emit()

    # Calibration I/O

    @Slot(str)
    def load_calibration(self, file_path: str):
        """Load calibration from a TOML file and update the CameraRig."""
        try:
            loaded_rig = CameraRig.load(file_path)

            loaded_anchor = loaded_rig.anchor_camera
            anchor_name = loaded_anchor.name if loaded_anchor is not None else self._anchor_cam

            has_all_extrinsics = True
            with self._rig.locked():
                for cam in loaded_rig:

                    if cam.name not in self._rig:
                        continue

                    self._rig[cam.name] = cam.copy()

                    if not cam.extrinsics.is_set and not cam.name == anchor_name:
                        has_all_extrinsics = False

            del loaded_rig

            self._anchor_cam = anchor_name
            logger.info(f"[Coordinator] Loaded calibration from {file_path} (anchor: {anchor_name})")

            # Decide on Stage Switch
            if has_all_extrinsics and len(self._rig) > 1:
                logger.info("[Coordinator] Loaded valid extrinsics. Switching to Extrinsics mode.")
                self.set_stage(1)
            else:
                self.set_stage(0)

            self.broadcast_parameters_loaded.emit()

            if anchor_name:
                self.broadcast_anchor_camera_changed.emit(anchor_name)  # syncs the seed-camera dropdown too

            if self._current_stage == 1:
                self.broadcast_reset.emit()  # Multiview worker's buffered samples no longer apply

        except Exception as e:
            logger.error(f"[Coordinator] Failed to load calibration: {e}")

    @Slot(str)
    def save_calibration(self, file_path: str):
        """Save the current CameraRig configuration to a TOML file."""
        try:
            self._rig.save(file_path)
            logger.info(f"[Coordinator] Saved calibration to {file_path}")
        except Exception as e:
            logger.error(f"[Coordinator] Failed to save calibration: {e}")