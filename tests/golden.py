"""Synthetic golden data, generated at test time (AD-010, NFR-07): coloured shapes moving on a plain
background. No people, and nothing binary is committed."""

from pathlib import Path

import cv2
import numpy as np
from cv2.typing import MatLike
from numpy.typing import NDArray

GOLDEN_WIDTH = 160
GOLDEN_HEIGHT = 120
GOLDEN_FRAMES = 30
GOLDEN_FPS = 30.0


def golden_frame(index: int, width: int = GOLDEN_WIDTH, height: int = GOLDEN_HEIGHT) -> NDArray[np.uint8]:
    """Frame `index`: a red square moving right 4 px per frame, a green circle moving down 3 px per frame."""
    image = np.full((height, width, 3), 32, dtype=np.uint8)
    x = (index * 4) % (width - 20)
    cv2.rectangle(image, (x, 10), (x + 20, 30), (0, 0, 255), thickness=-1)
    y = (index * 3) % (height - 20) + 10
    cv2.circle(image, (width // 2, y), 10, (0, 255, 0), thickness=-1)
    return image


def write_golden_video(path: Path, frames: int = GOLDEN_FRAMES, fps: float = GOLDEN_FPS) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (GOLDEN_WIDTH, GOLDEN_HEIGHT))
    for index in range(frames):
        writer.write(golden_frame(index))
    writer.release()
    return path


def write_golden_image(path: Path, image: MatLike | None = None) -> Path:
    """Frame 0 as a lossless PNG (or `image`, e.g. a gray or BGRA variant of it)."""
    encoded, data = cv2.imencode(".png", golden_frame(0) if image is None else image)
    assert encoded
    data.tofile(path)
    return path
