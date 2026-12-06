"""Pixel geometry of the face stage: detection input size (FDT-02) and landmark crops (LMK-01/02/04/05)."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import BoundingBox, InvalidValueError

DETECTION_MAX_SIDE = 640
"""YuNet sees frames scaled down to this longer side: 3x faster than 720p, faces of ~17 px still found."""

LANDMARK_CROP_SCALE = 1.5
"""The landmark crop is a square this many times the face box's longer side: MediaPipe fits it reliably."""

MIN_CROP_SIDE = 8
"""A crop smaller than this on either side is not worth a landmark fit."""


def detection_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """`(width, height)` scaled down so the longer side is `max_side`; unchanged when it already fits."""
    longer = max(width, height)
    if longer <= max_side:
        return width, height
    scale = max_side / longer
    return max(1, round(width * scale)), max(1, round(height * scale))


@dataclass(frozen=True, slots=True)
class CropRegion:
    """A non-empty pixel rectangle `[x1, x2) x [y1, y2)` inside a frame."""

    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        if not (0 <= self.x1 < self.x2 and 0 <= self.y1 < self.y2):
            msg = f"crop must be a non-empty rectangle at non-negative pixels, got {self}"
            raise InvalidValueError(msg)

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


def landmark_crop(
    box: BoundingBox,
    frame_width: int,
    frame_height: int,
    *,
    scale: float = LANDMARK_CROP_SCALE,
    min_side: int = MIN_CROP_SIDE,
) -> CropRegion | None:
    """The square of side `scale x` the box's longer side, centred on it, widened to whole pixels and clipped
    to the frame; `None` when the clipped crop is under `min_side` on either side."""
    cx, cy = box.center
    half = scale * max(box.width, box.height) / 2
    x1, y1 = max(0, math.floor(cx - half)), max(0, math.floor(cy - half))
    x2, y2 = min(frame_width, math.ceil(cx + half)), min(frame_height, math.ceil(cy + half))
    if x2 - x1 < min_side or y2 - y1 < min_side:
        return None
    return CropRegion(x1, y1, x2, y2)


def to_frame(normalised: NDArray[np.float32], region: CropRegion) -> NDArray[np.float32]:
    """Points normalised to the crop (`0..1` across it) in frame pixels."""
    scale = np.array([region.width, region.height], dtype=np.float32)
    origin = np.array([region.x1, region.y1], dtype=np.float32)
    return (normalised * scale + origin).astype(np.float32)


def centroid_inside(points: NDArray[np.float32], box: BoundingBox) -> bool:
    """Whether the mean of `points` lies inside `box` (edges included)."""
    x, y = (float(value) for value in points.mean(axis=0, dtype=np.float64))
    return box.x1 <= x <= box.x2 and box.y1 <= y <= box.y2
