import math

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import BoundingBox, InvalidValueError, is_unit_interval

from .detection import Detection
from .letterbox import Letterbox

PERSON = 0
"""The person class id of the detector's `labels` output."""
_ROW = 5  # x1, y1, x2, y2, score


def detections_from(
    rows: NDArray[np.float32], labels: NDArray[np.int64], letterbox: Letterbox, score_threshold: float
) -> tuple[Detection, ...]:
    """The people among the detector's rows, in frame pixels, highest score first (DET-02, DET-03).

    `rows` are `x1, y1, x2, y2, score` in model-input pixels. A row is dropped when it is not a person, scores
    under `score_threshold`, holds a non-finite value or has no area left inside the frame.
    """
    if not is_unit_interval(score_threshold):
        msg = f"score_threshold must be in [0, 1], got {score_threshold}"
        raise InvalidValueError(msg)
    if rows.ndim != 2 or rows.shape[1] != _ROW or labels.shape != (rows.shape[0],):  # noqa: PLR2004 - a matrix
        msg = f"expected N x 5 rows and N labels, got {rows.shape} and {labels.shape}"
        raise InvalidValueError(msg)
    found: list[Detection] = []
    width, height = letterbox.frame_width, letterbox.frame_height
    for row, label in zip(rows.tolist(), labels.tolist(), strict=True):
        score = row[4]
        if label != PERSON or not all(map(math.isfinite, row)) or score < score_threshold:
            continue
        x1, y1, x2, y2 = (value / letterbox.scale for value in row[:4])
        x1, x2 = min(max(x1, 0.0), width), min(max(x2, 0.0), width)
        y1, y2 = min(max(y1, 0.0), height), min(max(y2, 0.0), height)
        if x1 < x2 and y1 < y2:
            found.append(Detection(BoundingBox(x1, y1, x2, y2), min(score, 1.0)))
    return tuple(sorted(found, key=lambda detection: detection.score, reverse=True))
