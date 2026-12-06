"""Boxes as `(n, 4)` arrays for the tracker: corners `x1, y1, x2, y2` or Kalman measurements `cx, cy, a, h`
(centre, aspect ratio `w / h`, height)."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import BoundingBox

type Boxes = NDArray[np.float64]
"""`(n, 4)` float64."""


def boxes_array(boxes: Sequence[BoundingBox]) -> Boxes:
    """The corners of `boxes`, one row each; `(0, 4)` when there is none."""
    return np.array([(box.x1, box.y1, box.x2, box.y2) for box in boxes], np.float64).reshape(-1, 4)


def _usable(corners: Boxes) -> NDArray[np.bool_]:
    """Rows that are finite with a positive width and height: a long-drifted prediction may be neither."""
    finite = np.isfinite(corners).all(axis=1)
    with np.errstate(invalid="ignore"):
        return finite & (corners[:, 2] > corners[:, 0]) & (corners[:, 3] > corners[:, 1])


def iou_matrix(first: Boxes, second: Boxes) -> NDArray[np.float64]:
    """`(n, m)` intersection over union, as `BoundingBox.iou`; a degenerate row overlaps nothing (0)."""
    first_usable, second_usable = _usable(first), _usable(second)
    a = np.where(first_usable[:, None], first, 0.0)
    b = np.where(second_usable[:, None], second, 0.0)
    inter_width = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    inter_height = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    overlap = (inter_width > 0) & (inter_height > 0) & first_usable[:, None] & second_usable[None, :]
    intersection = np.where(overlap, inter_width * inter_height, 0.0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=overlap)
    return np.minimum(iou, 1.0)


def to_xyah(corners: Boxes) -> Boxes:
    """Corners → centre x, centre y, aspect ratio `w / h`, height."""
    width = corners[:, 2] - corners[:, 0]
    height = corners[:, 3] - corners[:, 1]
    return np.stack(
        [(corners[:, 0] + corners[:, 2]) / 2, (corners[:, 1] + corners[:, 3]) / 2, width / height, height],
        axis=1,
    )


def to_xyxy(xyah: Boxes) -> Boxes:
    """Centre x, centre y, aspect ratio, height → corners."""
    half_width = xyah[:, 2] * xyah[:, 3] / 2
    half_height = xyah[:, 3] / 2
    return np.stack(
        [
            xyah[:, 0] - half_width,
            xyah[:, 1] - half_height,
            xyah[:, 0] + half_width,
            xyah[:, 1] + half_height,
        ],
        axis=1,
    )
