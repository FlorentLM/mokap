import logging
import time
from typing import Dict, Optional, Union, List, Tuple
import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal, Slot
from lucida import CameraModel, CameraRig, Extrinsics
from lucida.calibration import MultiviewCalibrationTool, CharucoBoard, ChessBoard, Profile
from lucida.geometry import transform_points, invert_transform
from mokap.gui.style import BOARD_HISTORY_LEN
from mokap.gui.workers import IndexedDetection, SOLVE_LOCK

logger = logging.getLogger(__name__)


AUTO_REFINE_RETRY_SAMPLES = 50      # before retrying a rejected auto refinement

LIVE_POSE_MAX_AGE_S = 0.5           # max age of the board poses used to draw an unplaced camera

MAX_DETECTION_AGE_S = 0.5           # detections older than that are skipped


class MultiviewWorker(QObject):
    """
    Multi-camera calibration and 3D scene data for the viewer.
    """

    blocking = Signal(bool)

    # UI refresh signals
    scene_updated = Signal(dict)
    board_history_updated = Signal(dict)  # {cam_name: [(4, 2) array, ...]} oldest -> newest
    coverage_updated = Signal()
    refinement_complete = Signal(bool)  # True = result kept
    status = Signal(str)
    anchor_rebased = Signal(str)
    rig_loaded = Signal(str)    # anchor camera ('' if none)
    rig_transformed = Signal()  # World frame moved (rebase/refine), viewport should re-center

    def __init__(
            self,
            rig: 'CameraRig',
            calibration_board: Union['ChessBoard', 'CharucoBoard'],
            anchor_cam: Optional[Union[int, str]] = None,
            profile: Optional['Profile'] = None,
            rig_refined: bool = False,
    ):
        super().__init__()

        self._rig = rig
        self._board = calibration_board

        self._anchor_cam = self._rig.get_name(anchor_cam) if anchor_cam is not None else None
        self._profile = profile if profile is not None else Profile.load('macro')

        self._tool: MultiviewCalibrationTool

        self._auto_refine = True    # first refinement only
        self._auto_refine_at = 0

        # Latest frame index delivered by each camera (detected or not) and when
        self._last_frame_idx: Dict[str, int] = {}
        self._last_seen: Dict[str, float] = {}
        self._stale_after_s = 2.0

        # 3D view : last board pose (T_b2c, time) per camera, and the consensus board pose (T_o2w, time)
        self._live_board_poses: Dict[str, Tuple[np.ndarray, float]] = {}
        self._object_pose: Optional[np.ndarray] = None
        self._object_pose_time = 0.0

        self._paused = False

        # Store latest detections for UI
        self._latest_detections: Dict[str, Optional['IndexedDetection']] = {
            cam.name: None for cam in self._rig
        }

        self._T_disp = np.array([
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0]
        ], dtype=np.float32).T

        # Timer for 3D scene updates
        self._scene_state: Optional[tuple] = None   # what the last scene was made from
        self._scene_timer = QTimer(self)
        self._scene_timer.setInterval(100)
        self._scene_timer.timeout.connect(self._refresh_3d_scene)
        self._scene_timer.start()

        self._create_tool(keep_poses=rig_refined)

    # Internal helpers

    def _create_tool(self, keep_poses: bool):
        logger.info("[Multiview] Creating MultiviewCalibrationTool...")

        self._tool = MultiviewCalibrationTool(
            rig=self._rig,
            calibration_board=self._board,
            anchor_cam=self._anchor_cam,
            profile=self._profile,
        )

        self._last_frame_idx.clear()
        self._last_seen.clear()
        self._object_pose = None
        self._tool.keep_poses = keep_poses

    # 3D scene computation

    @Slot()
    def _refresh_3d_scene(self):
        """Rebuild and send the scene, if something it depends on changed."""

        if self._paused:
            return

        now = time.monotonic()
        tool = self._tool
        poses = tool.object_poses

        state = (
            self._rig.version,
            self._board.version,
            tool.positioned_mask.tobytes(),
            [(name, seen_at, now - seen_at < LIVE_POSE_MAX_AGE_S) for name, (_, seen_at) in self._live_board_poses.items()],
            [det.frame_idx if det is not None else None for det in self._latest_detections.values()],
            (self._object_pose_time, self._object_pose is not None and now - self._object_pose_time < LIVE_POSE_MAX_AGE_S),
            None if poses is None else np.asarray(poses[-BOARD_HISTORY_LEN:]).tobytes()
        )

        if state != self._scene_state:
            self._scene_state = state
            self._compute_3d_scene()

    def _compute_3d_scene(self):
        """
        In the board's frame until a camera is placed, then in the rig's.
        Unplaced cameras are drawn from their live board pose.
        """

        if self._paused:
            return

        frustum_depth = self._board.diagonal * 5.0
        axis_length = self._board.diagonal * 2.5
        now = time.monotonic()

        with self._rig.locked():
            rig_cams = list(self._rig)
            C = len(rig_cams)
            cam_centers = np.array(self._rig.centers, dtype=np.float64)

        placed = np.asarray(self._tool.positioned_mask, dtype=bool)
        placed &= np.array([cam.intrinsics.is_set for cam in rig_cams], dtype=bool)

        rig_frame = bool(placed.any())

        T_o2w = None
        if rig_frame and self._object_pose is not None and now - self._object_pose_time < LIVE_POSE_MAX_AGE_S:
            T_o2w = np.asarray(self._object_pose, dtype=np.float64)

        cams = list(rig_cams)
        drawn = placed.copy()

        for i, cam in enumerate(rig_cams):
            if placed[i]:
                continue

            live = self._live_board_poses.get(cam.name)
            if live is None:
                continue

            T_b2c, seen_at = live

            if not rig_frame:
                T_w2c = T_b2c     # board frame
            elif T_o2w is not None and now - seen_at < LIVE_POSE_MAX_AGE_S:
                T_w2c = T_b2c @ invert_transform(T_o2w)
            else:
                continue

            cams[i] = CameraModel(cam.intrinsics, Extrinsics(T=T_w2c), name=cam.name)

            cam_centers[i] = np.asarray(cams[i].center)
            drawn[i] = True

        frustums_3d = np.zeros((C, 5, 3))
        optical_axes_3d = np.zeros((C, 2, 3))

        for i, cam in enumerate(cams):
            center = cam_centers[i]

            if not drawn[i]:
                frustums_3d[i] = center
                optical_axes_3d[i] = center
                continue

            points_2d = np.vstack([cam.image_corners, cam.c])  # 4 image corners + principal point
            _, directions = cam.raycast(points_2d)

            frustums_3d[i, 0] = center
            frustums_3d[i, 1:] = center + directions[:4] * frustum_depth

            optical_axes_3d[i, 0] = center
            optical_axes_3d[i, 1] = center + directions[4] * axis_length

        if not rig_frame:
            board_3d = np.asarray(self._board.object_points)
        elif T_o2w is not None:
            board_3d = np.asarray(transform_points(self._board.object_points, T_o2w))
        else:
            board_3d = None

        # Each camera's detected points, on the board as drawn
        detections_3d = [np.zeros((0, 3))] * C

        if board_3d is not None:
            for i, cam in enumerate(rig_cams):
                det = self._latest_detections[cam.name]
                if det is not None:
                    detections_3d[i] = board_3d[det.detected_ids]

        try:
            board_history_3d, board_history_2d = self._compute_board_history()

        except Exception:
            logger.exception("[Multiview] board_history computation failed")
            board_history_3d, board_history_2d = [], {cam.name: [] for cam in self._rig}

        scene_data = {
            'ready_mask': drawn.tolist(),
            'placed_mask': placed.tolist(),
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
        """Convert to OpenGL coordinates (rotate 180° around X)."""
        if points is None or points.size == 0:
            return points

        return points @ self._T_disp

    # Handle detections

    @Slot(object)
    def on_detection(self, result: 'IndexedDetection'):
        # Must stay a QObject slot (queued onto this thread)

        if self._paused:
            return

        camera_name = result.cam_name
        cam = self._rig[camera_name]
        outdated = time.monotonic() - result.time > MAX_DETECTION_AGE_S

        if not outdated:
            self._latest_detections[camera_name] = result if result.valid else None

            if result.pose is not None:    # kept while the board is out of view
                self._live_board_poses[camera_name] = (result.pose[0], result.time)

        n_before = self._tool.sample_count

        if result.valid and not outdated and cam.intrinsics.is_set:
            self._tool.register_detection(
                cam_idx=self._rig.get_index(camera_name),
                frame_idx=result.frame_idx,
                detection=result
            )

        now = time.monotonic()

        self._last_frame_idx[camera_name] = result.frame_idx
        self._last_seen[camera_name] = now

        if len(self._last_frame_idx) == len(self._rig):
            self._tool.flush(up_to=min(idx for name, idx in self._last_frame_idx.items()
                                       if now - self._last_seen[name] < self._stale_after_s))

        pose = self._tool.current_object_pose
        if pose is not None and pose is not self._object_pose:
            self._object_pose, self._object_pose_time = pose, time.monotonic()

        if self._tool.sample_count != n_before:
            self.coverage_updated.emit()
            self._emit_progress()
            self._maybe_auto_refine()

    def _maybe_auto_refine(self):

        tool = self._tool

        if not self._auto_refine or tool.keep_poses or self._paused or tool.sample_count < self._auto_refine_at:
            return
        if tool.missing or (len(self._rig) > 1 and tool.link_strength[0] < self._profile.multiview.min_shared_samples):
            return

        logger.info("[Multiview] Every camera placed with enough samples: refining automatically.")

        self.trigger_refinement()

        if not tool.keep_poses:
            # Rejected: wait for more samples
            self._auto_refine_at = tool.sample_count + AUTO_REFINE_RETRY_SAMPLES

    @Slot(bool)
    def set_auto_refine(self, enabled: bool):
        self._auto_refine = enabled
        if enabled:
            self._maybe_auto_refine()

    def _emit_progress(self):

        tool = self._tool
        msg = f"Samples {tool.sample_count}/{tool.min_samples}"

        if len(self._rig) > 1:
            shared, pair = tool.link_strength
            min_shared = self._profile.multiview.min_shared_samples

            if pair is None:
                groups = [', '.join(self._rig.get_name(i) for i in g) for g in tool.link_groups()]
                msg += f" | not linked yet: {' | '.join(groups)}"
            else:
                msg += f" | weakest link {shared}/{min_shared}"

        self.status.emit(msg)

    # State management

    def set_paused(self, paused: bool):
        self._paused = paused

    @Slot(bool)
    def set_rig_refined(self, refined: bool):
        self._tool.keep_poses = refined

    @Slot()
    def reset(self):
        logger.debug("[Multiview] Resetting worker...")

        self._latest_detections = {cam.name: None for cam in self._rig}
        self._live_board_poses.clear()
        self._create_tool(self._tool.keep_poses)  # discards stale samples/poses (rig untouched)
        self.coverage_updated.emit()

    @Slot(object, object, str)
    def load_rig(self, loaded: 'CameraRig', board: Union['ChessBoard', 'CharucoBoard', None], anchor_cam: str):

        self._rig.update_from(loaded)
        if board is not None:
            self._board.object_points = None if board.is_grid else board.object_points  # (same pattern)

        self._anchor_cam = anchor_cam or None
        self._tool.resync(self._anchor_cam)
        self._object_pose = None

        self.rig_loaded.emit(anchor_cam)
        self.coverage_updated.emit()
        self._emit_progress()
        self._compute_3d_scene()

    # Manual controls

    @Slot()
    def clear_samples(self):
        self._tool.clear_samples()
        self.coverage_updated.emit()
        self._emit_progress()

    @Slot()
    def trigger_refinement(self):
        """Run bundle adjustment."""

        if self._paused:
            logger.warning("[Multiview] Cannot refine: worker is paused.")
            return

        tool = self._tool
        tool.flush()    # whatever is still waiting for synchronisation

        missing = tool.missing
        if missing:
            msg = f"Cannot refine: {'; '.join(missing)}."
            logger.warning(f"[Multiview] {msg}")
            self.status.emit(msg)
            return

        logger.info(f"[Multiview] Starting Bundle Adjustment with {tool.sample_count} samples...")

        self.blocking.emit(True)

        try:
            with SOLVE_LOCK:
                success = tool.refine()
        except Exception:
            logger.exception("[Multiview] Bundle Adjustment crashed.")
            success = False
        finally:
            self.blocking.emit(False)

        if success:
            # refine() also cleared the samples, moved the origin and may have refined the board's points
            logger.info("[Multiview] Bundle Adjustment successful.")

            self.status.emit("Refinement kept, samples cleared.")

            self.refinement_complete.emit(True)
            self.rig_transformed.emit()
            self.coverage_updated.emit()

            best_anchor = self._rig.metadata.get('refinement_anchor')  # Lucida may have picked a new one

            if best_anchor:
                self.anchor_rebased.emit(best_anchor)
        else:
            self.status.emit("Refinement rejected (see log), samples kept.")
            self.refinement_complete.emit(False)

    # Configuration

    @Slot(object)
    def update_board(self, board: Union['ChessBoard', 'CharucoBoard']):
        logger.debug("[Multiview] Board changed, resetting...")
        self._board = board
        self.reset()

    @Slot(object)
    def update_profile(self, profile: 'Profile'):
        self._profile = profile
        self.reset()

    @Slot(str)
    def set_anchor_camera(self, camera_name: str):
        """Change which camera is the rig's anchor (origin during online estimation and refinement)."""
        try:
            self._anchor_cam = camera_name

            self._tool.rebase_to_anchor(camera_name)  # preserves samples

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
