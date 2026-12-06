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


@dataclass(frozen=True, slots=True)
class PixelSquare:
    """A square of whole pixels `[x, x + side) x [y, y + side)`; it may reach past any edge of the frame."""

    x: int
    y: int
    side: int

    def __post_init__(self) -> None:
        if self.side < 1:
            msg = f"side must be >= 1, got {self.side}"
            raise InvalidValueError(msg)


_TIE = 1e-6
"""Within this of a half pixel counts as the half: a box centre recomputed in floats (7.9999999999 for 8)
must not round the other way."""


def _round_half_up(value: float) -> int:
    return math.floor(value + 0.5 + _TIE)


def pixel_square(box: BoundingBox) -> PixelSquare:
    """The whole-pixel square nearest a square box: side `max(1, longer side rounded)`, centred on the box.

    Halves round up, not to even, and float noise cannot move a half: a whole-pixel shift of the box shifts
    the square alike, so a face re-cropped from a stored crop lands on the frame's pixels (CRP-03)."""
    side = max(1, _round_half_up(max(box.width, box.height)))
    cx, cy = box.center
    return PixelSquare(_round_half_up(cx - side / 2), _round_half_up(cy - side / 2), side)


def replicate_crop(image: NDArray[np.uint8], square: PixelSquare) -> NDArray[np.uint8]:
    """The pixels of `square` in `image`; those outside the image repeat its nearest edge pixel (OpenCV's
    `BORDER_REPLICATE`), so every square, even one wholly outside, gives a full `side x side` crop."""
    height, width = image.shape[:2]
    rows = np.clip(np.arange(square.y, square.y + square.side), 0, height - 1)
    columns = np.clip(np.arange(square.x, square.x + square.side), 0, width - 1)
    return image[np.ix_(rows, columns)]
