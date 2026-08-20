import logging
from typing import Union
import numpy as np
from numpy.typing import ArrayLike
from PySide6.QtCore import QObject, Signal, Slot
from lucida import CameraModel
from lucida.calibration import CharucoBoard, ChessBoard, CharucoDetector, ChessboardDetector
from mokap.gui.workers import IndexedDetection


logger = logging.getLogger(__name__)


class DetectorWorker(QObject):
    """Stateless detector running in its own thread: receives frames, runs detection, emits results."""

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
        self._detector = self._make_detector(calibration_board)
        self._paused = False

    @property
    def name(self) -> str:
        return f"detector_{self._camera.name}"

    @staticmethod
    def _make_detector(board: Union['ChessBoard', 'CharucoBoard']):
        if type(board) is CharucoBoard:
            return CharucoDetector(board)
        elif type(board) is ChessBoard:
            return ChessboardDetector(board)
        else:
            raise TypeError(f"Unsupported board type: {type(board)}")

    @Slot(np.ndarray, int)
    def handle_frame(self, frame: ArrayLike, frame_idx: int):
        """Process a frame and emit detection results."""
        if self._paused:
            self.finished.emit()
            return
        
        # Run detection (K, D and refine_markers args are ignored by the detector if it's a Chessboard)
        detection = self._detector.detect(
            frame,
            K=self._camera.K,
            D=self._camera.D,
            refine_markers=True,
            refine_points=True,
        )

        result = IndexedDetection(
            image_points=detection.image_points,
            valid=detection.valid,
            frame_idx=frame_idx
        )

        self.detection_ready.emit(result)
        self.finished.emit()

    @Slot(object)
    def update_board(self, board: Union['ChessBoard', 'CharucoBoard']):
        """Swap the calibration board (recreates the detector)."""
        self._board = board
        self._detector = self._make_detector(board)
        logger.debug(f"[{self.name}] Detector reconfigured for new board.")

    def set_paused(self, paused: bool):
        self._paused = paused