import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Union
from PySide6.QtCore import QObject, QTimer, Signal, Slot
from lucida import Intrinsics
from lucida.calibration import CharucoBoard, ChessBoard, Detection, Profile
from lucida.calibration.intrinsics import refine_board
from mokap.gui.workers import SOLVE_LOCK

logger = logging.getLogger(__name__)


SETTLE_MS = 2000
MORE_VIEWS = 1.5


@dataclass
class SolvedViews:
    """An accepted single-camera solve and its views. Without intrinsics: the camera's solve was cleared."""
    cam_name: str
    board: Union['ChessBoard', 'CharucoBoard']
    profile: 'Profile'
    intrinsics: Optional['Intrinsics'] = None
    views: Optional[List['Detection']] = None


class BoardRefiner(QObject):
    """Refines the board's points when enough cameras are solved (the shared board is not modified)."""

    board_refined = Signal(object, object, object)  # board, profile, points (N, 3)

    def __init__(
            self,
            calibration_board: Union['ChessBoard', 'CharucoBoard'],
            profile: 'Profile',
    ):
        super().__init__()

        self._board = calibration_board
        self._profile = profile

        self._solved: Dict[str, 'SolvedViews'] = {}

        # Cameras and number of views of last refinement
        self._used_cams: Set[str] = set()
        self._used_views = 0

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(SETTLE_MS)
        self._timer.timeout.connect(self._refine)

    @Slot(object)
    def on_solved(self, solved: 'SolvedViews'):
        if solved.board is not self._board or solved.profile is not self._profile:
            return

        if solved.intrinsics is None:
            self._solved.pop(solved.cam_name, None)
            self._used_cams.discard(solved.cam_name)    # counts as a new camera once solved again
            return

        self._solved[solved.cam_name] = solved
        if self._worth_refining():
            self._timer.start()

    def _worth_refining(self) -> bool:
        if len(self._solved) < 2:
            return False
        nb_views = sum(len(s.views) for s in self._solved.values())
        return bool(self._solved.keys() - self._used_cams) or nb_views >= MORE_VIEWS * self._used_views

    @Slot()
    def _refine(self):
        if not self._worth_refining():
            return

        solved = list(self._solved.values())
        self._used_cams = set(self._solved)
        self._used_views = sum(len(s.views) for s in solved)

        try:
            with SOLVE_LOCK:
                points = refine_board(
                    intrinsics=[s.intrinsics for s in solved],
                    board=self._board,
                    views=[s.views for s in solved],
                    profile=self._profile
                )

        except Exception:
            logger.exception("[Board] Board refinement crashed.")
            return

        if points is not None:
            logger.info("[Board] Board refined: solving the cameras again.")
            self.board_refined.emit(self._board, self._profile, points)

    # State management

    @Slot()
    def reset(self):
        self._timer.stop()
        self._solved.clear()
        self._used_cams.clear()
        self._used_views = 0

    @Slot(object)
    def update_board(self, board: Union['ChessBoard', 'CharucoBoard']):
        self._board = board
        self.reset()

    @Slot(object)
    def update_profile(self, profile: 'Profile'):
        self._profile = profile
        self.reset()
