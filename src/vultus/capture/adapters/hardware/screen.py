import time
from collections.abc import Callable

import cv2
import mss
import numpy as np

from vultus.capture.adapters.opencv import bgr_image
from vultus.capture.domain import SourceUnavailableError, default_monitor
from vultus.shared.domain import Frame

_BGRA = 4


class ScreenSource:
    """A whole monitor, grabbed on every read. Monitors are numbered as mss does: 0 is all of them
    combined, 1..n each one; `None` is the primary one. Timestamps are seconds since the source opened."""

    def __init__(self, monitor: int | None = None, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._screen = mss.MSS()  # makes the process DPI-aware: created before any window exists
        monitors = self._screen.monitors
        if monitor is None:
            monitor = default_monitor([bool(physical.get("is_primary", False)) for physical in monitors[1:]])
        self.monitor = monitor
        self._origin = f"monitor {monitor}"
        if not 0 <= monitor < len(monitors):
            self._screen.close()
            msg = f"{self._origin} does not exist; available: 0 (all) to {len(monitors) - 1}"
            raise SourceUnavailableError(msg)
        self._region = monitors[monitor]
        self._clock = clock
        self._opened_at = clock()
        self._next_index = 0
        self._open = True

    def read(self) -> Frame | None:
        if not self._open:
            return None
        shot = self._screen.grab(self._region)
        bgra = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, _BGRA)
        image = bgr_image(cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR), self._origin)
        index = self._next_index
        self._next_index += 1
        return Frame(index, self._clock() - self._opened_at, image)

    def close(self) -> None:
        if self._open:
            self._screen.close()
            self._open = False
