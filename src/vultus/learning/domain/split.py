import math

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import InvalidValueError, as_array

_MAX_HOLDOUT = 0.5


def stratified_holdout(
    labels: NDArray[np.int64], fraction: float, seed: int
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Split sample indices into (kept, held out), class by class, reproducibly for a `seed`.

    Each class with `n` samples gives `min(floor(n * fraction + 0.5), n - 1)` of them to the hold-out, so a
    class is never emptied from the kept side. Both index arrays are sorted.
    """
    array = as_array(labels)
    if array is None or array.ndim != 1 or array.dtype != np.int64:
        msg = "labels must be a 1-D int64 array"
        raise InvalidValueError(msg)
    if not 0.0 < fraction <= _MAX_HOLDOUT:
        msg = f"fraction must be in (0, {_MAX_HOLDOUT}], got {fraction}"
        raise InvalidValueError(msg)
    if seed < 0:
        msg = f"seed must be >= 0, got {seed}"
        raise InvalidValueError(msg)
    rng = np.random.default_rng(seed)
    held = [np.empty(0, dtype=np.intp)]
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        size = min(math.floor(members.size * fraction + 0.5), members.size - 1)
        held.append(rng.permutation(members)[:size])
    holdout = np.sort(np.concatenate(held)).astype(np.intp)
    kept = np.setdiff1d(np.arange(labels.size, dtype=np.intp), holdout).astype(np.intp)
    return kept, holdout


def class_weights(counts: NDArray[np.int64], power: float) -> NDArray[np.float32]:
    """Loss weight per class: `(N / (K * n_c)) ** power`, rescaled so present classes average 1.

    `K` counts the present classes (`n_c > 0`); an absent class weighs 0. `power` 0 means no re-weighting,
    1 means full inverse frequency.
    """
    array = as_array(counts)
    if array is None or array.ndim != 1 or array.dtype != np.int64 or bool((counts < 0).any()):
        msg = "counts must be a 1-D int64 array of non-negative counts"
        raise InvalidValueError(msg)
    if not 0.0 <= power <= 1.0:
        msg = f"power must be in [0, 1], got {power}"
        raise InvalidValueError(msg)
    present = counts > 0
    if not present.any():
        msg = "no class has a sample"
        raise InvalidValueError(msg)
    weights = np.zeros(counts.shape, dtype=np.float64)
    weights[present] = (counts.sum() / (present.sum() * counts[present])) ** power
    weights[present] /= weights[present].mean()
    return weights.astype(np.float32)
