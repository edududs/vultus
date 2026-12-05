from dataclasses import dataclass
from enum import StrEnum

from .checks import is_unit_interval
from .errors import InvalidValueError


class Expression(StrEnum):
    """What a face shows, never what a person feels (AD-001).

    Declaration order is FER2013's and is the canonical class index for scores, datasets and
    exported models (AD-012): `tuple(Expression)[i]` is class `i`.
    """

    ANGRY = "angry"
    DISGUST = "disgust"
    FEAR = "fear"
    HAPPY = "happy"
    SAD = "sad"
    SURPRISE = "surprise"
    NEUTRAL = "neutral"


@dataclass(frozen=True, slots=True)
class ExpressionReading:
    """An expression and how confident the reading is, in `[0, 1]`."""

    expression: Expression
    confidence: float

    def __post_init__(self) -> None:
        if not is_unit_interval(self.confidence):
            msg = f"confidence must be in [0, 1], got {self.confidence}"
            raise InvalidValueError(msg)
