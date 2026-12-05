from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import BoundingBox, InvalidValueError, is_unit_interval, point_count

_KEYPOINTS = 5  # right eye, left eye, nose tip, right and left mouth corners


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
        if point_count(self.keypoints) != _KEYPOINTS:
            msg = "keypoints must be a finite float32 array of shape 5 x 2"
            raise InvalidValueError(msg)


@dataclass(frozen=True, slots=True, eq=False)
class FaceLandmarks:
    """A face's landmarks. Owns `points` (AD-012): float32, `N x 2` with `N >= 1`, pixel coordinates."""

    points: NDArray[np.float32]

    def __post_init__(self) -> None:
        count = point_count(self.points)
        if count is None or count < 1:
            msg = "points must be a finite float32 array of shape N x 2 with N >= 1"
            raise InvalidValueError(msg)
