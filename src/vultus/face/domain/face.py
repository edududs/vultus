from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import BoundingBox, InvalidValueError, is_unit_interval

from .arrays import finite_float32

_KEYPOINTS = 5  # right eye, left eye, nose tip, right and left mouth corners
_COORDINATES = 2  # x, y in pixels


def _point_count(value: object) -> int | None:
    """How many `(x, y)` rows a finite float32 `N x 2` array holds, or `None` when it is not one."""
    array = finite_float32(value)
    if array is None or array.ndim != _COORDINATES or array.shape[1] != _COORDINATES:
        return None
    return array.shape[0]


@dataclass(frozen=True, slots=True, eq=False)
class Face:
    """A face found in one frame. Owns `keypoints` (AD-012): float32, `5 x 2`, pixel coordinates."""

    box: BoundingBox
    score: float
    keypoints: NDArray[np.float32]

    def __post_init__(self) -> None:
        if not is_unit_interval(self.score):
            msg = f"score must be in [0, 1], got {self.score}"
            raise InvalidValueError(msg)
        if _point_count(self.keypoints) != _KEYPOINTS:
            msg = "keypoints must be a finite float32 array of shape 5 x 2"
            raise InvalidValueError(msg)


@dataclass(frozen=True, slots=True, eq=False)
class FaceLandmarks:
    """A face's landmarks. Owns `points` (AD-012): float32, `N x 2` with `N >= 1`, pixel coordinates."""

    points: NDArray[np.float32]

    def __post_init__(self) -> None:
        count = _point_count(self.points)
        if count is None or count < 1:
            msg = "points must be a finite float32 array of shape N x 2 with N >= 1"
            raise InvalidValueError(msg)
