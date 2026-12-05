from pathlib import Path

import cv2
import numpy as np

from vultus.capture.adapters.opencv import bgr_image
from vultus.capture.domain import SourceUnavailableError
from vultus.shared.domain import Frame


class ImageFileSource:
    """A still image, served once as frame 0. Gray and alpha images are converted to BGR."""

    def __init__(self, path: Path) -> None:
        origin = f"image {path}"
        try:
            data = np.fromfile(path, dtype=np.uint8)  # imread cannot open non-ASCII paths on Windows
        except OSError as error:
            msg = f"{origin} could not be read"
            raise SourceUnavailableError(msg) from error
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            msg = f"{origin} could not be decoded"
            raise SourceUnavailableError(msg)
        self._pending: Frame | None = Frame(0, 0.0, bgr_image(image, origin))

    def read(self) -> Frame | None:
        frame, self._pending = self._pending, None
        return frame

    def close(self) -> None:
        self._pending = None
