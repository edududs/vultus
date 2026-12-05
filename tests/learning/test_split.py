"""SPL-01 stratified hold-out and TRN-03 class weights."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from vultus.learning.domain import CLASS_COUNT, class_weights, stratified_holdout
from vultus.shared.domain import InvalidValueError

labels = arrays(np.int64, st.integers(0, 300), elements=st.integers(0, CLASS_COUNT - 1))
fractions = st.floats(min_value=0.01, max_value=0.5)
seeds = st.integers(0, 2**32 - 1)


@given(labels, fractions, seeds)
def test_holdout_is_a_disjoint_cover_of_every_index(y: np.ndarray, fraction: float, seed: int) -> None:
    kept, held = stratified_holdout(y, fraction, seed)
    assert np.intersect1d(kept, held).size == 0
    assert np.array_equal(np.sort(np.concatenate([kept, held])), np.arange(y.size))
    assert np.array_equal(kept, np.sort(kept))
    assert np.array_equal(held, np.sort(held))


@given(labels, fractions, seeds)
def test_holdout_takes_the_rounded_share_of_each_class_and_never_its_last_sample(
    y: np.ndarray, fraction: float, seed: int
) -> None:
    kept, held = stratified_holdout(y, fraction, seed)
    for label in np.unique(y):
        n = int((y == label).sum())
        assert int((y[held] == label).sum()) == min(math.floor(n * fraction + 0.5), n - 1)
        assert int((y[kept] == label).sum()) >= 1


def test_holdout_rounds_halves_up() -> None:
    y = np.zeros(5, dtype=np.int64)  # 5 * 0.5 = 2.5 -> 3 (but at most n - 1 = 4)
    _, held = stratified_holdout(y, 0.5, 0)
    assert held.size == 3


@given(labels, fractions, seeds)
def test_same_seed_same_split(y: np.ndarray, fraction: float, seed: int) -> None:
    first = stratified_holdout(y, fraction, seed)
    second = stratified_holdout(y, fraction, seed)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_different_seeds_pick_different_samples() -> None:
    y = np.zeros(1000, dtype=np.int64)
    assert not np.array_equal(stratified_holdout(y, 0.1, 0)[1], stratified_holdout(y, 0.1, 1)[1])


@pytest.mark.parametrize(
    ("y", "fraction", "seed"),
    [
        (np.zeros(10, dtype=np.int64), 0.0, 0),
        (np.zeros(10, dtype=np.int64), 0.51, 0),
        (np.zeros(10, dtype=np.int64), 0.1, -1),
        (np.zeros(10, dtype=np.int32), 0.1, 0),
        (np.zeros((2, 5), dtype=np.int64), 0.1, 0),
    ],
)
def test_holdout_rejects_bad_arguments(y: np.ndarray, fraction: float, seed: int) -> None:
    with pytest.raises(InvalidValueError):
        stratified_holdout(y, fraction, seed)


counts = arrays(np.int64, CLASS_COUNT, elements=st.integers(0, 10_000)).filter(lambda c: bool(c.any()))


@given(counts, st.floats(min_value=0.0, max_value=1.0))
def test_weights_average_one_over_present_classes_and_zero_for_absent(c: np.ndarray, power: float) -> None:
    w = class_weights(c, power)
    assert w.dtype == np.float32
    assert w.shape == (CLASS_COUNT,)
    assert np.all(w[c == 0] == 0)
    assert float(w[c > 0].mean()) == pytest.approx(1.0, rel=1e-5)


@given(counts, st.floats(min_value=0.0, max_value=1.0))
def test_weights_follow_the_formula(c: np.ndarray, power: float) -> None:
    present = c > 0
    raw = (c.sum() / (present.sum() * c[present])) ** power
    assert np.allclose(class_weights(c, power)[present], raw / raw.mean(), rtol=1e-5)


@given(counts)
def test_power_zero_means_no_reweighting(c: np.ndarray) -> None:
    assert np.allclose(class_weights(c, 0.0)[c > 0], 1.0)


def test_rarer_classes_weigh_more() -> None:
    w = class_weights(np.array([2100, 119, 532, 7287, 3014, 3149, 8740], dtype=np.int64), 0.5)
    assert w[1] > w[2] > w[0] > w[6]


@pytest.mark.parametrize(
    ("c", "power"),
    [
        (np.zeros(CLASS_COUNT, dtype=np.int64), 0.5),
        (np.array([1, -1, 0, 0, 0, 0, 0], dtype=np.int64), 0.5),
        (np.ones(CLASS_COUNT, dtype=np.int64), 1.5),
        (np.ones(CLASS_COUNT, dtype=np.int64), -0.1),
        (np.ones(CLASS_COUNT, dtype=np.float64), 0.5),
    ],
)
def test_weights_reject_bad_arguments(c: np.ndarray, power: float) -> None:
    with pytest.raises(InvalidValueError):
        class_weights(c, power)
