from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import InvalidValueError, as_array

from .arrays import CLASS_COUNT

_SHAPE = (CLASS_COUNT, CLASS_COUNT)


def _ratio(numerator: NDArray[np.int64], denominator: NDArray[np.int64]) -> NDArray[np.float64]:
    """Element-wise `numerator / denominator`, with 0 wherever the denominator is 0."""
    out = np.zeros(numerator.shape, dtype=np.float64)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def _is_counts(value: object) -> bool:
    array = as_array(value)
    if array is None or array.dtype != np.int64 or array.shape != _SHAPE:
        return False
    return bool((cast("NDArray[np.int64]", array) >= 0).all())


@dataclass(frozen=True, slots=True, eq=False)
class ConfusionMatrix:
    """`counts[t, p]` = samples of true class `t` predicted as `p`, classes in `Expression` order. Owns
    `counts` (AD-012). Every ratio whose denominator is 0 is 0.0."""

    counts: NDArray[np.int64]

    def __post_init__(self) -> None:
        if not _is_counts(self.counts):
            msg = f"counts must be a non-negative int64 array of shape {_SHAPE}"
            raise InvalidValueError(msg)

    @classmethod
    def of(cls, true: NDArray[np.int64], predicted: NDArray[np.int64]) -> "ConfusionMatrix":
        """Tally paired class indices."""
        valid = (
            true.dtype == np.int64
            and predicted.dtype == np.int64
            and true.ndim == 1
            and true.shape == predicted.shape
            and bool(((true >= 0) & (true < CLASS_COUNT)).all())
            and bool(((predicted >= 0) & (predicted < CLASS_COUNT)).all())
        )
        if not valid:
            msg = f"true and predicted must be equal-length 1-D int64 class indices in [0, {CLASS_COUNT})"
            raise InvalidValueError(msg)
        flat = np.bincount(true * CLASS_COUNT + predicted, minlength=CLASS_COUNT * CLASS_COUNT)
        return cls(flat.reshape(_SHAPE).astype(np.int64))

    @property
    def total(self) -> int:
        return int(self.counts.sum())

    @property
    def support(self) -> NDArray[np.int64]:
        """True samples per class (row sums)."""
        return self.counts.sum(axis=1)

    @property
    def accuracy(self) -> float:
        total = self.total
        return float(np.trace(self.counts)) / total if total else 0.0

    @property
    def precision(self) -> NDArray[np.float64]:
        """Per class: correct / predicted as that class (column sums)."""
        return _ratio(np.diagonal(self.counts), self.counts.sum(axis=0))

    @property
    def recall(self) -> NDArray[np.float64]:
        """Per class: correct / truly that class (row sums)."""
        return _ratio(np.diagonal(self.counts), self.support)

    @property
    def f1(self) -> NDArray[np.float64]:
        precision, recall = self.precision, self.recall
        out = np.zeros(precision.shape, dtype=np.float64)
        total = precision + recall
        np.divide(2 * precision * recall, total, out=out, where=total > 0)
        return out

    @property
    def balanced_accuracy(self) -> float:
        """Mean recall over the classes that have samples."""
        present = self.support > 0
        return float(self.recall[present].mean()) if present.any() else 0.0

    @property
    def macro_f1(self) -> float:
        """Mean F1 over the classes that have samples."""
        present = self.support > 0
        return float(self.f1[present].mean()) if present.any() else 0.0
