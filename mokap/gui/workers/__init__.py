import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np
from lucida.calibration import Detection

SOLVE_LOCK = threading.Lock()


@dataclass
class IndexedDetection(Detection):
    """Detection with its camera, shared frame index and board pose (T_b2c, rms) if solved."""
    frame_idx: int = 0
    cam_name: str = ''
    pose: Optional[Tuple[np.ndarray, float]] = None
    time: float = field(default_factory=time.monotonic)


from .board_refiner import BoardRefiner
from .coordinator import CalibrationCoordinator
from .detector_worker import DetectorWorker
from .monocular_worker import MonocularWorker
from .multiview_worker import MultiviewWorker
