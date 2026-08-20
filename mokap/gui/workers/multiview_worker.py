"""
- Receives DetectionResults directly from DetectorThreads
- MultiviewCalibrationTool updates CameraRig directly (thread-safe)
- 3D scene computation using CameraRig properties
"""
import logging
from typing import Dict, Optional, Union, List
import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal, Slot
from lucida import CameraRig
from lucida.calibration import MultiviewCalibrationTool, CharucoBoard, ChessBoard
from lucida.geometry import transform_points
from mokap.gui.style import BOARD_HISTORY_LEN
from mokap.gui.workers import IndexedDetection

logger = logging.getLogger(__name__)


class MultiviewWorker(QObject):
    """
    Worker for multi-camera extrinsic calibration and 3D visualisation.
    
    Responsibilities:
    - Receive detections from DetectorThreads
    - Register detections with MultiviewCalibrationTool
    - Run bundle adjustment
    - Compute 3D scene data for visualisation
    
    The CameraRig is the single source of truth for all camera parameters.
    The MultiviewCalibrationTool updates the rig directly (Lucida's rig is thread-safe)
    """

    # Lifecycle signals
    finished = Signal()
    error = Signal(Exception)
    blocking = Signal(bool)

    # UI refresh signals
    scene_updated = Signal(dict)  # 3D scene data for OpenGL view
    board_history_updated = Signal(dict)  # {cam_name: [(4, 2) array, ...]} oldest -> newest
    coverage_updated = Signal()  # Sample count changed
    refinement_complete = Signal(bool)  # BA finished (success/failure)
    anchor_rebased = Signal(str)
    rig_transformed = Signal()  # World frame moved (rebase/refine), viewport should re-center

    # Stage management
    stage_changed = Signal(int)

    def __init__(
            self,
            rig: 'CameraRig',
            calibration_board: Union['ChessBoard', 'CharucoBoard'],
            anchor_cam: Optional[Union[int, str]] = None,
            min_samples: int = 100,
            max_samples: int = 300,
    ):
        super().__init__()

        self._rig = rig
        self._board = calibration_board
        self._anchor_cam = self._rig.get_name(anchor_cam) if anchor_cam is not None else None
        self._min_samples = min_samples
        self._max_samples = max_samples

        # Tool is created when entering Extrinsics stage, destroyed on leaving it
        self._tool: Optional[MultiviewCalibrationTool] = None

        self._paused = False
        self._current_stage = 0

        # Store latest detections for UI (per camera)
        self._latest_detections: Dict[str, Optional['IndexedDetection']] = {
            cam.name: None for cam in self._rig
        }

        # TODO: Use the rig's internal coord transform methods
        self._T_disp = np.array([
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0]
        ], dtype=np.float32).T

        # Timer for 3D scene updates
        self._scene_timer = QTimer(self)
        self._scene_timer.setInterval(100)
        self._scene_timer.timeout.connect(self._compute_3d_scene)
        self._scene_timer.start()

    # Internal helpers

    def _create_tool(self):
        logger.info("[Multiview] Creating MultiviewCalibrationTool...")

        self._tool = MultiviewCalibrationTool(
            rig=self._rig,
            calibration_board=self._board,
            min_samples=self._min_samples,
            max_samples=self._max_samples,
        )

    # 3D scene computation

    def _compute_3d_scene(self):
        """Compute 3D scene data for the OpenGL visualisation."""

        if self._paused:
            return

        frustum_depth = self._board.diagonal * 5.0
        axis_length = self._board.diagonal * 2.5

        with self._rig.locked():
            C = len(self._rig)
            cam_centers = self._rig.centers
            ready_mask = [cam.extrinsics.is_set for cam in self._rig]
            anchor = self._rig.anchor_camera  # may have changed during BA

        if anchor:
            anchor_idx = self._rig.get_index(anchor)
            ready_mask[anchor_idx] = True

        frustums_3d = np.zeros((C, 5, 3))
        optical_axes_3d = np.zeros((C, 2, 3))

        for i, cam in enumerate(self._rig):
            center = cam_centers[i]

            if not ready_mask[i]:
                frustums_3d[i] = center
                optical_axes_3d[i] = center
                continue

            points_2d = np.vstack([cam.image_corners, cam.c])  # 4 image corners + image centre + principal point
            _, directions = cam.raycast(points_2d)

            # TODO: Use the image centre too

            frustums_3d[i, 0] = center
            frustums_3d[i, 1:] = center + directions[:4] * frustum_depth
            optical_axes_3d[i, 0] = center
            optical_axes_3d[i, 1] = center + directions[4] * axis_length

        if self._current_stage == 0:
            board_3d = self._board.object_points
        else:
            board_3d = None

        detections_3d = self._get_detections(board_3d) if board_3d is not None else [np.zeros((0, 3))] * C

        try:
            board_history_3d, board_history_2d = self._compute_board_history()
        except Exception:
            logger.exception("[Multiview] board_history computation failed")
            board_history_3d, board_history_2d = [], {cam.name: [] for cam in self._rig}

        scene_data = {
            'ready_mask': ready_mask,
            'cam_centers': self._to_gl(cam_centers),
            'frustums_3d': self._to_gl(frustums_3d),
            'optical_axes_3d': self._to_gl(optical_axes_3d),
            'board_3d': self._to_gl(board_3d),
            'detections_3d': [self._to_gl(d) for d in detections_3d],
            'board_history_3d': [self._to_gl(w) for w in board_history_3d],
        }
        self.scene_updated.emit(scene_data)
        self.board_history_updated.emit(board_history_2d)

    def _compute_board_history(self):
        """Last few consensus board poses (oldest -> newest) as world corners + per-camera 2D reprojections."""

        board_history_3d: List[np.ndarray] = []
        board_history_2d: Dict[str, List[np.ndarray]] = {cam.name: [] for cam in self._rig}

        if self._current_stage == 0 or self._tool is None:
            return board_history_3d, board_history_2d

        poses = self._tool.object_poses
        if poses is None:
            return board_history_3d, board_history_2d

        corners_local = self._board.corner_points
        recent_poses = poses[-BOARD_HISTORY_LEN:]  # oldest -> newest

        with self._rig.locked():
            cams = list(self._rig)

        for pose in recent_poses:
            world_corners = np.asarray(transform_points(corners_local, pose))
            board_history_3d.append(world_corners)

            for cam in cams:
                if not cam.extrinsics.is_set:
                    continue
                board_history_2d[cam.name].append(np.asarray(cam.project(world_corners)))

        return board_history_3d, board_history_2d

    def _to_gl(self, points: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Convert to OpenGL coordinates (rotate 180° around X) using Matrix."""
        if points is None or points.size == 0:
            return points

        return points @ self._T_disp

    # Handle detections

    def _get_detections(self, board_3d: np.ndarray) -> List[np.ndarray]:
        """Get 3D detection positions when board is at origin."""

        # TODO: Use the tool's reproject method instead??

        detections = []

        for cam in self._rig:
            det = self._latest_detections.get(cam.name)

            if det is not None and det.valid:
                ids = det.detected_ids  # map directly to board points
                if len(ids) > 0:
                    detections.append(board_3d[ids])
                else:
                    detections.append(np.zeros((0, 3)))
            else:
                detections.append(np.zeros((0, 3)))

        return detections

    @Slot(str, object)
    def on_detection(self, camera_name: str, result: 'IndexedDetection'):
        """Receive a detection from a DetectorThread."""

        if self._paused:
            return

        # Store for UI
        self._latest_detections[camera_name] = result if result.valid else None

        if self._current_stage > 0 and self._tool is not None and result.valid:
            cam_idx = self._rig.get_index(camera_name)

            accepted = self._tool.register_detection(
                cam_idx=cam_idx,
                frame_idx=result.frame_idx,
                detection=result.image_points
            )

            if accepted:
                self.coverage_updated.emit()

        self.finished.emit()

    # State management

    def set_paused(self, paused: bool):
        self._paused = paused

    @Slot(int)
    def set_stage(self, stage: int):
        """Handle stage transitions."""
        if stage == self._current_stage:
            return

        logger.info(f"[Multiview] Stage transition: {self._current_stage} -> {stage}")

        if stage == 0:
            self._tool = None
            self._latest_detections = {cam.name: None for cam in self._rig}
        else:
            self._create_tool()

        self._current_stage = stage
        self.stage_changed.emit(stage)

    @Slot()
    def reset(self):
        """Clear buffered detections and stale sample/pose history, without changing stage."""
        logger.debug("[Multiview] Resetting worker...")

        self._latest_detections = {cam.name: None for cam in self._rig}
        if self._tool is not None:
            self._create_tool()  # fresh tool: discards stale samples/poses, keeps the stage

        self.coverage_updated.emit()

    @Slot()
    def resync(self):
        """Reflect a CameraRig that was updated externally (e.g. loaded from file)."""
        self._compute_3d_scene()

    # Manual controls

    # TODO: Should have clear_samples

    @Slot()
    def trigger_refinement(self):
        """Run bundle adjustment to refine all camera parameters."""
        if self._paused:
            logger.warning("[Multiview] Cannot refine: worker is paused.")
            return

        if self._tool is None:
            logger.warning("[Multiview] Cannot refine: tool not initialized (still in Stage 0?).")
            return

        if self._tool.sample_count < self._min_samples:
            logger.warning(
                f"[Multiview] Cannot refine: not enough samples ({self._tool.sample_count}/{self._min_samples})."
            )
            return

        logger.info(f"[Multiview] Starting Bundle Adjustment with {self._tool.sample_count} samples...")

        self.blocking.emit(True)
        success = self._tool.refine()
        self.blocking.emit(False)

        if success:
            logger.info("[Multiview] Bundle Adjustment successful.")

            # Notify for UI refresh
            self.refinement_complete.emit(True)
            self.rig_transformed.emit()

            best_anchor = self._rig.metadata.get('refinement_anchor')  # Lucida may have picked a new one

            if best_anchor:
                self.anchor_rebased.emit(best_anchor)
        else:
            logger.error("[Multiview] Bundle Adjustment failed.")
            self.refinement_complete.emit(False)

    # Configuration

    # TODO: Should probably have set_auto_sample and set_auto_compute?

    @Slot(object)
    def update_board(self, board: Union['ChessBoard', 'CharucoBoard']):
        """Swap the calibration board: old samples/detections reference the old board's points."""
        logger.debug("[Multiview] Board changed, resetting...")
        self._board = board
        self.reset()

    @Slot(str)
    def set_anchor_camera(self, camera_name: str):
        """Change which camera is the rig's anchor (origin during online estimation and refinement)."""
        try:
            self._anchor_cam = camera_name

            if self._tool is not None:
                self._tool.rebase_to_anchor(camera_name)  # preserves samples
            else:
                self._rig.set_origin(camera_name)
                logger.info(f"[Multiview] Anchor camera set to: {camera_name}")

            self._compute_3d_scene()
            self.rig_transformed.emit()

        except KeyError:
            logger.error(f"[Multiview] Unknown camera: {camera_name}")

    # Properties

    @property
    def name(self):
        return 'multiview'

    @property
    def tool(self):
        return self._tool

    @property
    def current_coverage(self) -> List[float]:
        """Coverage percentage for each camera."""
        if self._tool is not None:
            return self._tool.current_coverage
        return [0.0] * len(self._rig)