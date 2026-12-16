import logging
from typing import Union
import numpy as np
from numpy.typing import ArrayLike
from PySide6.QtCore import QObject, Signal, Slot
from lucida import CameraModel
from lucida.calibration import CharucoBoard, ChessBoard, solve_pnp
from mokap.gui.workers import IndexedDetection


logger = logging.getLogger(__name__)

MIN_POSE_POINTS = 6


class DetectorWorker(QObject):
    """Board detection for one camera."""

    detection_ready = Signal(object)  # IndexedDetection
    finished = Signal()  # frame processing done (for synchronisation)

    def __init__(
            self,
            camera: 'CameraModel',
            calibration_board: Union['ChessBoard', 'CharucoBoard'],
    ):
        super().__init__()

        self._camera = camera
        self._board = calibration_board
        self._detector = calibration_board.get_detector()
        self._paused = False

    @property
    def name(self) -> str:
        return f"detector_{self._camera.name}"

    @Slot(np.ndarray, int)
    def handle_frame(self, frame: ArrayLike, frame_idx: int):
        if self._paused:
            self.finished.emit()
            return

        cam = self._camera
        K, D, model = cam.K, cam.D, cam.distortion_model

        detection = self._detector.detect(frame, K=K, D=D, distortion_model=model, refine_markers=True, refine_points=True)

        result = IndexedDetection(
            image_points=detection.image_points,
            valid=detection.valid,
            blur=detection.blur,
            frame_idx=frame_idx,
            cam_name=cam.name,
        )

        # Display only (multiview tool solves its own)
        if result.valid and result.nb_detected >= MIN_POSE_POINTS and cam.intrinsics.is_set:
            points3d, points2d = result.get_correspondences(self._board.object_points)
            ok, T_b2c, metrics = solve_pnp(points3d, points2d, K, D, refine_method='VVS', distortion_model=model)
            if ok:
                result.pose = T_b2c, float(metrics['rms_euclidean'])

        self.detection_ready.emit(result)
        self.finished.emit()

    @Slot(object)
    def update_board(self, board: Union['ChessBoard', 'CharucoBoard']):
        self._board = board
        self._detector = board.get_detector()
        logger.debug(f"[{self.name}] Detector reconfigured for new board.")

    def set_paused(self, paused: bool):
        self._paused = paused
