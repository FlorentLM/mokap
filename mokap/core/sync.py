import logging
import math
from collections import deque
from statistics import median
from threading import Lock
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)


class PulseTracker:
    """
    Counts trigger pulses for one camera.

    This follows the camera's frame_number and the hardware timestamps: some SDKs number frames
    when the PC retrieves them (e.g. pylon's ImageNumber), so a frame lost before that leaves no gap in frame_number.

    Counts *are only comparable between* cameras through arrival times.
    """

    def __init__(self, history: int = 1000):
        self._lock = Lock()

        self._arrivals = deque(maxlen=history)     # (pulse count, arrival time in ns)
        self._ticks_per_pulse = deque(maxlen=31)   # Whatever unit the camera's clock is

        self._count = 0

        self._last_number: Optional[int] = None
        self._last_timestamp: Optional[int] = None

        self._settling = 0      # Frames left to ignore for the timing
        self._restarts = 0

    def reset_timing(self, settle: int = 3):
        """
        Forget the trigger period (when the framerate changes), the count continues.
        The first few frames can still be from the old framerate: they are counted but not used for timing.
        """
        with self._lock:
            self._arrivals.clear()
            self._ticks_per_pulse.clear()
            self._settling = settle
            self._restarts += 1

    def update(self, frame_number: Optional[int], timestamp: Optional[int], arrival_ns: int) -> int:
        """Register a new frame, return its pulse count."""

        with self._lock:
            step = 1

            restarted = (None not in (frame_number, self._last_number)) and frame_number <= self._last_number
            if restarted:
                # Camera was stopped and restarted (e.g. ROI change)
                self._arrivals.clear()
                self._ticks_per_pulse.clear()
                self._restarts += 1

            else:
                if None not in (frame_number, self._last_number):
                    step = frame_number - self._last_number

                if None not in (timestamp, self._last_timestamp):
                    ticks = timestamp - self._last_timestamp

                    if len(self._ticks_per_pulse) >= 5:
                        step = max(step, round(ticks / median(self._ticks_per_pulse)))

                    if ticks > 0 and not self._settling:
                        self._ticks_per_pulse.append(ticks / step)

            self._count += step

            self._last_number = frame_number
            self._last_timestamp = timestamp

            if self._settling:
                self._settling -= 1
            else:
                self._arrivals.append((self._count, arrival_ns))

            return self._count

    @property
    def count(self) -> int:
        """Pulse count of the latest frame."""
        return self._count

    @property
    def restarts(self) -> int:
        """Changes when the count can't be compared to the other cameras' as before (camera or timing restarted)."""
        return self._restarts

    def origin(self, period_ns: float, now_ns: int) -> Optional[float]:
        """Arrival time of (virtual) pulse 0 (or None if not enough recent frames to know)."""
        with self._lock:
            arrivals = list(self._arrivals)

        if len(arrivals) < 10 or now_ns - arrivals[-1][1] > max(10 * period_ns, 0.5e9):
            return None

        # min because frames can be retrieved late (busy machine etc) but never early
        return min(t - count * period_ns for count, t in arrivals)


def common_pulse(trackers: Sequence[PulseTracker], period_ns: float, now_ns: int) -> Optional[List[int]]:
    """
    Pick one trigger pulse in the very near future and returns teh count for each camera.
    None if not possible (cameras just started, or one not receiving frames)
    """

    origins = [t.origin(period_ns, now_ns) for t in trackers]
    if not origins or None in origins:
        return None

    # Where in the trigger period do frames arrive on average
    angles = [2 * math.pi * (o % period_ns) / period_ns for o in origins]
    phase = math.atan2(sum(map(math.sin, angles)), sum(map(math.cos, angles))) / (2 * math.pi) * period_ns

    earliest = now_ns + max(2 * period_ns, 20e6)    # A camera half a period away could belong to previous / next pulse
    spread = max(abs((o - phase + period_ns / 2) % period_ns - period_ns / 2) for o in origins) / period_ns

    if spread > 0.3:
        logger.warning(
            "Frames do not arrive at the same time from all cameras (is the computer too busy?). "
            "This recording may be misaligned."
        )

    # Far enough ahead from any grabber
    pulse_time = phase + math.ceil((earliest - phase) / period_ns) * period_ns

    return [round((pulse_time - o) / period_ns) for o in origins]
