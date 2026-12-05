from pathlib import Path

import cv2

from vultus.capture.adapters.opencv import bgr_image
from vultus.capture.domain import SourceUnavailableError, video_timestamp
from vultus.shared.domain import Frame


class VideoFileSource:
    """Every decodable frame of a video file, in order, timed by the container's nominal frame rate."""

    def __init__(self, path: Path) -> None:
        self._origin = f"video {path}"
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            self._capture.release()
            msg = f"{self._origin} could not be opened"
            raise SourceUnavailableError(msg)
        self._fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        self._next_index = 0
        self._open = True

    def read(self) -> Frame | None:
        if not self._open:
            return None
        decoded, image = self._capture.read()
        if not decoded:
            self.close()
            return None
        index = self._next_index
        self._next_index += 1
        return Frame(index, video_timestamp(index, self._fps), bgr_image(image, self._origin))

    def close(self) -> None:
        if self._open:
            self._capture.release()
            self._open = False
