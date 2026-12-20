import logging
from typing import Union, Optional
import numpy as np
from PySide6.QtCore import QObject, Signal, Slot
from lucida import CameraModel, Extrinsics
from lucida.calibration import MonocularCalibrationTool, CharucoBoard, ChessBoard, Profile
from lucida.geometry import project_full
from mokap.gui.workers import IndexedDetection, SOLVE_LOCK
from mokap.gui.workers.board_refiner import SolvedViews


logger = logging.getLogger(__name__)


class MonocularWorker(QObject):
    """
    Single-camera calibration of one CameraModel, fed by a DetectorWorker.
    """

    blocking = Signal(bool)          # Emitted when long computation starts/ends

    # UI refresh signals
    detection_updated = Signal()
    coverage_updated = Signal()
    intrinsics_updated = Signal()
    pose_updated = Signal(object)    # Board reprojection: inner points, outer corners, rms
    status = Signal(str)             # Brief outcome msg of the last action
    rig_refined_changed = Signal(bool)
    loaded = Signal(str)             # Intrinsics loaded from this file

    solved = Signal(object)          # SolvedViews

    def __init__(
            self,
            camera_model: 'CameraModel',
            calibration_board: Union['ChessBoard', 'CharucoBoard'],
            profile: Optional['Profile'] = None,
            recompute_every: int = 10,
            rig_refined: bool = False,
    ):
        super().__init__()

        self._camera_model = camera_model
        self._board = calibration_board
        self._profile = profile if profile is not None else Profile.load('macro')

        # Keep what the solves start from to check against
        self._reference = camera_model.intrinsics.copy()
        self._tool = self._create_tool()

        self._paused = False
        self._rig_refined = rig_refined
        self._latest_detection: Optional['IndexedDetection'] = None

        # TODO: make configurable from GUI
        self._auto_sample = True
        self._auto_compute = True
        self._recompute_every = recompute_every

        self._accepted_since_compute = 0    # since the last solve attempt
        self._computed_once = False

        self._known_version = camera_model.intrinsics.version

    # Handle detections

    @Slot(object)
    def on_detection(self, result: 'IndexedDetection'):
        if self._paused:
            return

        self._latest_detection = result
        tool = self._tool

        if not result.valid:
            self.detection_updated.emit()
            return

        # Auto-sample off: an unreachable area gain
        accepted = tool.register_detection(result, min_area=None if self._auto_sample else np.inf)

        self.detection_updated.emit()

        if accepted:
            self._accepted_since_compute += 1
            self.coverage_updated.emit()

        if (self._auto_compute and not self._rig_refined
                and (not self._computed_once or self._accepted_since_compute >= self._recompute_every)
                and tool.sample_count >= tool.min_samples
                and tool.current_coverage >= self._profile.monocular.min_coverage):
            self._compute_intrinsics()

        if result.pose is not None:
            T_b2c, rms = result.pose
            cam = self._camera_model
            points = np.vstack([self._board.object_points, self._board.corner_points])
            points = np.asarray(project_full(points, T_b2c, cam.K, cam.D, distortion_model=cam.distortion_model))
            self.pose_updated.emit((points[:-4], points[-4:], rms))

    def _compute_intrinsics(self):
        """Solve on the buffered views when no other solve is running."""

        self._computed_once = True
        self._accepted_since_compute = 0

        tool = self._tool

        self.blocking.emit(True)
        try:
            with SOLVE_LOCK:
                if self._camera_model.intrinsics.version != self._known_version:
                    logger.info(f"[{self.name}] Intrinsics were replaced: solve cancelled.")
                    return

                try:
                    solved = tool.compute_intrinsics(keep_samples=True) and tool.last_result_accepted
                    recovered = None if solved or tool.last_result_outdated else tool.recover_intrinsics()
                finally:
                    if not tool.last_result_outdated:   # (otherwise set_rig_refined or resync is on its way)
                        self._known_version = self._camera_model.intrinsics.version

                intrinsics = self._camera_model.intrinsics.copy()
                views = tool.samples

            if tool.last_result_outdated:
                self.status.emit("Intrinsics were replaced: solve discarded.")

            elif solved:
                self.status.emit(f"Solved: {tool.sample_count} views, RMS {intrinsics.rms:.3f} px.")
                self.intrinsics_updated.emit()
                self.solved.emit(SolvedViews(self.name, self._board, self._profile, intrinsics, views))

            elif recovered not in (None, 'kept'):
                self.status.emit(f"Solve rejected, using a rough estimate ({recovered}).")
                self.intrinsics_updated.emit()

            elif tool.sample_count < tool.min_samples:
                self.status.emit(f"Not enough views ({tool.sample_count}/{tool.min_samples}).")

            else:
                self.status.emit("Solve rejected. Keep collecting views.")

        except Exception:
            logger.exception(f"[{self.name}] Intrinsics solve crashed.")
            self.status.emit("Solve crashed.")
        finally:
            self.blocking.emit(False)

    @Slot(object, object, object)
    def on_board_refined(self, board: Union['ChessBoard', 'CharucoBoard'], profile: 'Profile', points: np.ndarray):
        """Use the refined points and solve the current views again."""

        if self._rig_refined or board is not self._board or profile is not self._profile:
            return

        self._tool.board_points = points

        if self._computed_once and self._tool.sample_count >= self._tool.min_samples:
            if self._auto_compute:
                self._compute_intrinsics()
            else:
                self.status.emit("Board refined: compute again to use it.")

    # Manual controls

    @Slot()
    def add_sample(self):
        if self._latest_detection is not None and self._latest_detection.valid:
            if self._tool.register_detection(self._latest_detection, min_area=-1):    # force accept
                self._accepted_since_compute += 1
            self.coverage_updated.emit()

    @Slot()
    def clear_samples(self):
        self._tool.clear_samples()
        self._accepted_since_compute = 0
        self._computed_once = False
        self.coverage_updated.emit()

    @Slot()
    def compute_intrinsics(self):
        if self._rig_refined:
            self.status.emit("Refined with the rig: 'Clear intrinsics' to solve this camera alone.")
            return
        self._compute_intrinsics()

    @Slot()
    def clear_intrinsics(self):
        self._tool.clear_intrinsics()
        self.solved.emit(SolvedViews(self.name, self._board, self._profile))    # views no longer count
        self.clear_samples()
        self.set_rig_refined(False)
        self.intrinsics_updated.emit()

    @Slot(bool)
    def set_rig_refined(self, refined: bool):
        self._rig_refined = refined
        self._known_version = self._camera_model.intrinsics.version
        if refined:
            self._tool.board_points = None  # BA's refined board points are in the board class
        self._accepted_since_compute = 0
        self._computed_once = False
        self.rig_refined_changed.emit(refined)

    # Configuration

    @Slot(bool)
    def set_auto_sample(self, enabled: bool):
        self._auto_sample = enabled

    @Slot(bool)
    def set_auto_compute(self, enabled: bool):
        self._auto_compute = enabled

    @Slot(object)
    def update_board(self, board: Union['ChessBoard', 'CharucoBoard']):
        self._board = board
        self._rebuild_tool()

    @Slot(object)
    def update_profile(self, profile: 'Profile'):
        self._profile = profile
        self._rebuild_tool()

    def _create_tool(self) -> 'MonocularCalibrationTool':

        reference = CameraModel(self._reference.copy(), Extrinsics(), name=self._camera_model.name)

        tool = MonocularCalibrationTool(reference, self._board, profile=self._profile)
        tool.camera = self._camera_model
        return tool

    def _rebuild_tool(self):
        self._tool = self._create_tool()
        self._known_version = self._camera_model.intrinsics.version
        self._latest_detection = None
        self.clear_samples()

    # State management

    def set_paused(self, paused: bool):
        self._paused = paused

    @Slot()
    def resync(self):
        """Intrinsics loaded: they become the reference."""

        self._auto_sample = False  # prevent overwriting what was just loaded
        self._auto_compute = False

        self._reference = self._camera_model.intrinsics.copy()
        self._tool.resync()
        self._known_version = self._camera_model.intrinsics.version
        self._accepted_since_compute = 0
        self._computed_once = False

        self.intrinsics_updated.emit()

    # Load

    @Slot(str)
    def load_intrinsics(self, file_path: str):
        """Load intrinsics from a TOML file (a single camera, or a rig containing this camera)."""

        try:
            loaded = CameraModel.load(file_path, self._camera_model.name).intrinsics

            if tuple(loaded.image_size) != tuple(self._camera_model.image_size):
                raise ValueError(
                    f"image size {tuple(loaded.image_size)}, the camera has "
                    f"{tuple(self._camera_model.image_size)} (different ROI?)"
                )

            self._camera_model.intrinsics = loaded.copy()
            self.resync()
            self.loaded.emit(file_path)

        except Exception as e:
            logger.error(f"[{self.name}] Failed to load intrinsics: {e}")
            self.status.emit(f"Not loaded: {e}")

    # Reads for the UI thread

    @property
    def latest_detection(self) -> Optional['IndexedDetection']:
        return self._latest_detection

    @property
    def name(self):
        return self._camera_model.name

    @property
    def rig_refined(self) -> bool:
        return self._rig_refined

    @property
    def tool(self):
        return self._tool
