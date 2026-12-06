from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .checks import is_finite_non_negative, point_count
from .errors import InvalidValueError
from .expression import ExpressionReading
from .geometry import BoundingBox


@dataclass(frozen=True, slots=True)
class FaceObservation:
    """A person's face, the expression read on it when there is one, and its landmarks when they were fitted.

    `landmarks` is float32 `N x 2` in frame pixels, owned (AD-012). It is bulk data, not identity: it takes no
    part in `==` or `hash`.
    """

    box: BoundingBox
    expression: ExpressionReading | None
    landmarks: NDArray[np.float32] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.landmarks is None:
            return
        count = point_count(self.landmarks)
        if count is None or count < 1:
            msg = "landmarks must be None or a finite float32 array of shape N x 2 with N >= 1"
            raise InvalidValueError(msg)


@dataclass(frozen=True, slots=True)
class PersonObservation:
    """A tracked person in one frame, with their face when it is turned to the camera."""

    track_id: int
    box: BoundingBox
    face: FaceObservation | None

    def __post_init__(self) -> None:
        if self.track_id < 1:
            msg = f"track_id must be >= 1, got {self.track_id}"
            raise InvalidValueError(msg)


@dataclass(frozen=True, slots=True)
class SceneAnalysis:
    """Everything Vultus read in one frame: each person at most once."""

    frame_index: int
    timestamp: float
    people: tuple[PersonObservation, ...]

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            msg = f"frame_index must be >= 0, got {self.frame_index}"
            raise InvalidValueError(msg)
        if not is_finite_non_negative(self.timestamp):
            msg = f"timestamp must be finite and >= 0, got {self.timestamp}"
            raise InvalidValueError(msg)
        track_ids = [person.track_id for person in self.people]
        if len(set(track_ids)) != len(track_ids):
            msg = f"each track_id may appear once per scene, got {track_ids}"
            raise InvalidValueError(msg)
