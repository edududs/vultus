from dataclasses import dataclass

from vultus.shared.domain import BoundingBox, InvalidValueError, is_unit_interval


@dataclass(frozen=True, slots=True)
class Detection:
    """A person found in one frame, with the detector's score in `[0, 1]`."""

    box: BoundingBox
    score: float

    def __post_init__(self) -> None:
        if not is_unit_interval(self.score):
            msg = f"score must be in [0, 1], got {self.score}"
            raise InvalidValueError(msg)


@dataclass(frozen=True, slots=True)
class Track:
    """A person followed across frames: `track_id` from 1, stable while they stay tracked."""

    track_id: int
    box: BoundingBox
    score: float

    def __post_init__(self) -> None:
        if self.track_id < 1:
            msg = f"track_id must be >= 1, got {self.track_id}"
            raise InvalidValueError(msg)
        if not is_unit_interval(self.score):
            msg = f"score must be in [0, 1], got {self.score}"
            raise InvalidValueError(msg)
