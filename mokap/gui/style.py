import platform
from pathlib import Path
from mokap.utils import hex_to_rgb

if platform.system() == 'Windows':
    DEFAULT_FONT = 'Segoe UI Variable'
elif platform.system() == 'Darwin':
    DEFAULT_FONT = 'SF Pro'
else:
    DEFAULT_FONT = 'Monospace'

TASKBAR_H = 48
TOPBAR_H = 23
SPACING = 5

MAX_PLOT_WIDTH = 50


# Icons

cwd = Path(__file__).parent

icon_capture = str(cwd / 'icons' / 'capture.png')
icon_capture_bw = str(cwd / 'icons' / 'capture_bw.png')
icon_snapshot_bw = str(cwd / 'icons' / 'snapshot_bw.png')
icon_rec_on = str(cwd / 'icons' / 'rec.png')
icon_rec_bw = str(cwd / 'icons' / 'rec_bw.png')

# Colours
col_white = "#ffffff"
col_black = "#000000"
col_darkgray = "#515151"
col_red = "#FF3C3C"
col_orange = "#FF9B32"
col_yellow = "#FFEB1E"
col_green = "#00E655"
col_darkgreen = "#39bd50"
col_purple = "#c887ff"
col_purple_rgb = hex_to_rgb(col_purple)

# Multiview extrinsics: number of past consensus board detections shown as outlines
BOARD_HISTORY_LEN = 5


def board_history_colors(n: int = BOARD_HISTORY_LEN, base_rgb=col_purple_rgb):
    """
    Alpha gradient (r, g, b, a) tuples, oldest (dim) -> newest (bright), for the
    per-frame board-outline history overlay in the 3D view and per-camera views.
    """
    if n <= 0:
        return []
    return [(*base_rgb, int(60 + 195 * (i + 1) / n)) for i in range(n)]