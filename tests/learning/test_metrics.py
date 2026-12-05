"""EVL-01, EVL-02: confusion matrix and the metrics derived from it."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from vultus.learning.domain import CLASS_COUNT, ConfusionMatrix
from vultus.shared.domain import InvalidValueError

pairs = st.integers(0, 200).flatmap(
    lambda n: st.tuples(
        arrays(np.int64, n, elements=st.integers(0, CLASS_COUNT - 1)),
        arrays(np.int64, n, elements=st.integers(0, CLASS_COUNT - 1)),
    )
)


@given(pairs)
def test_cell_t_p_counts_samples_of_true_t_predicted_p(case: tuple[np.ndarray, np.ndarray]) -> None:
    true, predicted = case
    matrix = ConfusionMatrix.of(true, predicted)
    assert matrix.counts.shape == (CLASS_COUNT, CLASS_COUNT)
    assert matrix.total == true.size
    for t in range(CLASS_COUNT):
        for p in range(CLASS_COUNT):
            assert matrix.counts[t, p] == int(((true == t) & (predicted == p)).sum())


@given(pairs)
def test_accuracy_is_the_share_of_exact_matches(case: tuple[np.ndarray, np.ndarray]) -> None:
    true, predicted = case
    expected = float((true == predicted).mean()) if true.size else 0.0
    assert ConfusionMatrix.of(true, predicted).accuracy == pytest.approx(expected)


@given(pairs)
def test_per_class_metrics_follow_their_definitions(case: tuple[np.ndarray, np.ndarray]) -> None:
    true, predicted = case
    matrix = ConfusionMatrix.of(true, predicted)
    for c in range(CLASS_COUNT):
        hit = int(((true == c) & (predicted == c)).sum())
        claimed, actual = int((predicted == c).sum()), int((true == c).sum())
        precision = hit / claimed if claimed else 0.0
        recall = hit / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        assert matrix.precision[c] == pytest.approx(precision)
        assert matrix.recall[c] == pytest.approx(recall)
        assert matrix.f1[c] == pytest.approx(f1)
        assert matrix.support[c] == actual


def test_hand_computed_example() -> None:
    true = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
    predicted = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    matrix = ConfusionMatrix.of(true, predicted)
    assert matrix.counts[:3, :3].tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    assert matrix.accuracy == pytest.approx(4 / 6)
    assert matrix.precision.tolist() == pytest.approx([1.0, 0.5, 0.5, 0, 0, 0, 0])
    assert matrix.recall.tolist() == pytest.approx([2 / 3, 0.5, 1.0, 0, 0, 0, 0])
    assert matrix.f1[0] == pytest.approx(0.8)
    # averaged over the three classes that have samples, not all seven
    assert matrix.balanced_accuracy == pytest.approx((2 / 3 + 0.5 + 1.0) / 3)
    assert matrix.macro_f1 == pytest.approx(float(matrix.f1[:3].mean()))


def test_an_empty_matrix_scores_zero_everywhere() -> None:
    matrix = ConfusionMatrix(np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=np.int64))
    assert matrix.accuracy == 0.0
    assert matrix.balanced_accuracy == 0.0
    assert matrix.macro_f1 == 0.0
    assert not matrix.precision.any()
    assert not matrix.recall.any()
    assert not matrix.f1.any()


@pytest.mark.parametrize(
    "counts",
    [
        np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=np.int32),
        np.zeros((CLASS_COUNT, CLASS_COUNT - 1), dtype=np.int64),
        -np.eye(CLASS_COUNT, dtype=np.int64),
    ],
)
def test_matrix_rejects_counts_that_are_not_7_by_7_non_negative_int64(counts: np.ndarray) -> None:
    with pytest.raises(InvalidValueError):
        ConfusionMatrix(counts)


@pytest.mark.parametrize(
    ("true", "predicted"),
    [
        (np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int64)),
        (np.array([0, 7], dtype=np.int64), np.array([0, 0], dtype=np.int64)),
        (np.array([0, 0], dtype=np.int64), np.array([0, -1], dtype=np.int64)),
        (np.array([0, 0], dtype=np.int32), np.array([0, 0], dtype=np.int32)),
    ],
)
def test_tally_rejects_unpaired_or_out_of_range_indices(true: np.ndarray, predicted: np.ndarray) -> None:
    with pytest.raises(InvalidValueError):
        ConfusionMatrix.of(true, predicted)
