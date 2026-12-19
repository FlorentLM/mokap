import logging
from pathlib import Path
from typing import Optional, Union
import numpy as np
from PySide6.QtCore import QObject, Signal, Slot
from lucida import CameraRig
from lucida.calibration import CalibrationTarget, ChessBoard, CharucoBoard, Profile, offline

logger = logging.getLogger(__name__)


class CalibrationCoordinator(QObject):
    """
    Calibration state shared by all workers: board, profile, anchor, and whether the rig is refined
    (by a bundle adjustment, or loaded with every camera placed)
    """

    broadcast_rig_refined = Signal(bool)
    broadcast_board_changed = Signal(object)
    broadcast_profile_changed = Signal(object)
    broadcast_parameters_loaded = Signal()
    broadcast_anchor_camera_changed = Signal(str)
    request_load = Signal(object, object, str)  # rig, board (or None), anchor camera ('' if none)

    def __init__(
            self,
            rig: 'CameraRig',
            board: Union['ChessBoard', 'CharucoBoard'],
            profile: 'Profile',
            profile_ref: str = 'macro',
    ):
        super().__init__()

        self._rig = rig
        self._board = board
        self._profile = profile
        self._profile_ref = profile_ref
        self._rig_refined = self._all_placed()
        self._refined_points: Optional[np.ndarray] = None

        anchor = rig.anchor_camera  # a CameraModel or None (not a name)
        self._anchor_cam: Optional[str] = anchor.name if anchor is not None else None
        if not self._anchor_cam and len(rig) > 0:
            self._anchor_cam = rig[0].name

    @property
    def rig(self) -> 'CameraRig':
        return self._rig

    @property
    def board(self) -> Union['ChessBoard', 'CharucoBoard']:
        return self._board

    @property
    def profile(self) -> 'Profile':
        return self._profile

    @property
    def profile_ref(self) -> str:
        return self._profile_ref

    # Rig state

    def _all_placed(self, anchor_name: Optional[str] = None) -> bool:

        if len(self._rig) < 2:
            return False

        if anchor_name is None:
            anchor = self._rig.anchor_camera
            anchor_name = anchor.name if anchor is not None else None

        return all(cam.intrinsics.is_set and (cam.extrinsics.is_set or cam.name == anchor_name)
                   for cam in self._rig)

    @property
    def rig_refined(self) -> bool:
        return self._rig_refined

    @Slot(bool)
    def notify_refinement(self, kept: bool):
        if kept:
            self._rig_refined = True
            self._refined_points = None     # the bundle adjustment's refined results are in the board
            self.broadcast_rig_refined.emit(True)

    # Board management

    @Slot(object)
    def update_board(self, new_board: Union['ChessBoard', 'CharucoBoard']):
        """Workers drop their samples, calibration is kept."""
        if new_board.same_pattern(self._board):
            return

        logger.info("[Coordinator] Board changed: samples cleared.")

        self._board = new_board
        self._refined_points = None
        self.broadcast_board_changed.emit(new_board)

    @Slot(object, object, object)
    def on_board_refined(self, board: Union['ChessBoard', 'CharucoBoard'], profile: 'Profile', points: np.ndarray):
        """
        Remember the refined board points so that save_calibration() writes them in the board file.
        (not set on self._board: they can only move within a tolerance, which must stay relative to the original board)
        """
        if self._rig_refined or board is not self._board or profile is not self._profile:
            return

        self._refined_points = points

    # Profile management

    @Slot(str)
    def set_profile(self, name_or_path: str):
        """Preset name or TOML path."""
        try:
            profile = Profile.load(name_or_path)
        except (FileNotFoundError, ValueError) as e:
            logger.error(f"[Coordinator] Could not load calibration profile: {e}")
            return

        self._profile = profile
        self._profile_ref = str(name_or_path)
        self._refined_points = None

        logger.info(f"[Coordinator] Calibration profile: '{profile.name}'")

        self.broadcast_profile_changed.emit(profile)

    # Seed camera

    @Slot(str)
    def set_seed_camera(self, camera_name: str):
        """Chosen by the user, or a better one picked by the multiview tool."""
        logger.info(f"[Coordinator] Seed camera: {camera_name}")
        self._anchor_cam = camera_name
        self.broadcast_anchor_camera_changed.emit(camera_name)

    # Calibration I/O

    @Slot(str)
    def load_calibration(self, file_path: str):
        """The multiview worker updates the rig, then notify_loaded is called."""
        try:
            loaded_rig = CameraRig.load(file_path)

            loaded_anchor = loaded_rig.anchor_camera
            anchor_name = loaded_anchor.name if loaded_anchor is not None else self._anchor_cam

            loaded = []
            for cam in loaded_rig:
                if cam.name not in self._rig:
                    logger.warning(f"[Coordinator] '{cam.name}' skipped: not connected.")

                elif tuple(cam.image_size) != tuple(self._rig[cam.name].image_size):
                    logger.warning(f"[Coordinator] '{cam.name}' skipped: image size {tuple(cam.image_size)}, the camera "
                                   f"has {tuple(self._rig[cam.name].image_size)} (different ROI?).")

                else:
                    loaded.append(cam)

            if not loaded:
                logger.error(f"[Coordinator] Nothing loaded from {file_path}: no camera matches.")
                return

            # The anchor has to be a camera that the file places
            placed = [cam.name for cam in loaded if cam.extrinsics.is_set or cam.name == anchor_name]
            if any(cam.extrinsics.is_set for cam in loaded) and anchor_name not in placed:
                anchor_name = placed[0]

            board = None
            if 'board' in loaded_rig.metadata:
                board_path = offline.resolve_path(Path(file_path).parent, loaded_rig.metadata['board'])

                try:
                    board = CalibrationTarget.load(board_path)

                    if not isinstance(board, ChessBoard):     # (a CharucoBoard is one too)
                        raise ValueError(f"{type(board).__name__} is not supported")

                    self.update_board(board)

                except Exception as e:
                    logger.warning(f"[Coordinator] Board not loaded ({board_path}): {e}. Keeping the current one.")
                    board = None

            logger.info(f"[Coordinator] Loading calibration from {file_path} (anchor: {anchor_name})")
            self.request_load.emit(CameraRig(loaded, metadata=loaded_rig.metadata), board, anchor_name or '')

        except Exception as e:
            logger.error(f"[Coordinator] Failed to load calibration: {e}")

    @Slot(str)
    def notify_loaded(self, anchor_name: str):
        """The rig has the loaded calibration."""

        self._anchor_cam = anchor_name or None
        self._refined_points = None
        self.broadcast_parameters_loaded.emit()

        self._rig_refined = self._all_placed(self._anchor_cam)
        self.broadcast_rig_refined.emit(self._rig_refined)

        if anchor_name:
            self.broadcast_anchor_camera_changed.emit(anchor_name)

    @Slot(str)
    def save_calibration(self, file_path: str):
        """Save the rig and the board (board points may have been refined)."""
        try:
            rig_path = Path(file_path)
            board_path = rig_path.with_name(f"{rig_path.stem}_board.toml")

            board = self._board
            if self._refined_points is not None:
                board = board.copy()
                board.object_points = self._refined_points

            board.save(board_path)

            self._rig.metadata['board'] = offline.ref_for(board_path, rig_path.parent)
            self._rig.metadata['profile'] = (self._profile_ref if Profile.is_preset(self._profile_ref)
                                             else offline.ref_for(self._profile_ref, rig_path.parent))

            self._rig.save(rig_path)

            logger.info(f"[Coordinator] Saved calibration to {rig_path} (board: {board_path.name}).")

            if len(self._rig) > 1 and not self._rig_refined:
                logger.warning("[Coordinator] Saved without bundle adjustment.")

        except Exception as e:
            logger.error(f"[Coordinator] Failed to save calibration: {e}")