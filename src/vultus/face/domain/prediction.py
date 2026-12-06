from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import Expression, ExpressionReading, InvalidValueError, finite_float32

_CLASSES = tuple(Expression)
_SUM_TOLERANCE = 1e-3


def _is_distribution(value: object) -> bool:
    array = finite_float32(value)
    if array is None or array.shape != (len(_CLASSES),):
        return False
    in_unit_interval = bool(((array >= 0) & (array <= 1)).all())
    return in_unit_interval and abs(float(array.sum(dtype=np.float64)) - 1.0) <= _SUM_TOLERANCE


@dataclass(frozen=True, slots=True, eq=False)
class ExpressionPrediction:
    """A classifier's scores for one face. Owns `scores` (AD-012).

    `scores[i]` is the probability of `tuple(Expression)[i]`: float32, shape `(7,)`, each in `[0, 1]`,
    summing to 1 within 1e-3.
    """

    scores: NDArray[np.float32]

    def __post_init__(self) -> None:
        if not _is_distribution(self.scores):
            msg = "scores must be 7 finite float32 values in [0, 1] summing to 1 (+/- 1e-3)"
            raise InvalidValueError(msg)

    @property
    def top(self) -> Expression:
        """The most likely expression; a tie goes to the earliest in declaration order."""
        return _CLASSES[int(np.argmax(self.scores))]

    @property
    def confidence(self) -> float:
        """The score of `top`."""
        return float(self.scores.max())

    def reading(self) -> ExpressionReading:
        """The expression shown and how confident the reading is: `top` and its score (XPR-07)."""
        return ExpressionReading(self.top, self.confidence)
