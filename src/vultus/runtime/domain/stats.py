from dataclasses import dataclass

from vultus.shared.domain import InvalidValueError, is_finite_non_negative


@dataclass(frozen=True, slots=True)
class RunStats:
    """How many frames a run processed and how long it took, in seconds."""

    frames: int
    duration_s: float

    def __post_init__(self) -> None:
        if self.frames < 0:
            msg = f"frames must be >= 0, got {self.frames}"
            raise InvalidValueError(msg)
        if not is_finite_non_negative(self.duration_s):
            msg = f"duration_s must be finite and >= 0, got {self.duration_s}"
            raise InvalidValueError(msg)

    @property
    def fps(self) -> float:
        """Frames per second; `0.0` for a run that took no measurable time."""
        return self.frames / self.duration_s if self.duration_s > 0 else 0.0
