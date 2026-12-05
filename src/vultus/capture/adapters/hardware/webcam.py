import logging
import time
from collections.abc import Callable

import cv2

from vultus.capture.adapters.opencv import bgr_image
from vultus.capture.domain import SourceUnavailableError
from vultus.shared.domain import Frame

logger = logging.getLogger(__name__)


class WebcamSource:
    """A camera through Media Foundation: opens ~3x faster than DirectShow and hands out its latest frame,
    not a buffered one (NFR-02; M1 spike). Timestamps are seconds since the camera opened."""

    def __init__(
        self,
        index: int,
        *,
        width: int = 1280,
        height: int = 720,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._origin = f"camera {index}"
        self._capture = cv2.VideoCapture(index, cv2.CAP_MSMF)
        if not self._capture.isOpened():
            self._capture.release()
            msg = f"{self._origin} could not be opened"
            raise SourceUnavailableError(msg)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._clock = clock
        self._opened_at = clock()
        self._next_index = 0
        self._open = True

    def read(self) -> Frame | None:
        if not self._open:
            return None
        grabbed, image = self._capture.read()
        if not grabbed:
            logger.warning("%s stopped delivering frames", self._origin)
            self.close()
            return None
        index = self._next_index
        self._next_index += 1
        return Frame(index, self._clock() - self._opened_at, bgr_image(image, self._origin))

    def close(self) -> None:
        if self._open:
            self._capture.release()
            self._open = False
