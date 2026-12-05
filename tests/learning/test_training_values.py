"""Training value objects: `LabelledArrays`, `TrainingConfig`, `EpochReport`, `TrainingSummary`."""

import dataclasses

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from vultus.learning.domain import (
    CLASS_COUNT,
    MODEL_SIDE,
    EpochReport,
    LabelledArrays,
    TrainingConfig,
    TrainingSummary,
    is_better,
)
from vultus.shared.domain import InvalidValueError

sizes = st.integers(0, 20)


@given(sizes.flatmap(lambda n: st.tuples(st.just(n), arrays(np.int64, n, elements=st.integers(0, 6)))))
def test_arrays_own_their_buffers_and_count_per_class(case: tuple[int, np.ndarray]) -> None:
    n, labels = case
    images = np.zeros((n, MODEL_SIDE, MODEL_SIDE), dtype=np.uint8)
    data = LabelledArrays(images, labels)
    assert data.images is images
    assert data.labels is labels
    assert len(data) == n
    assert data.counts().tolist() == [int((labels == c).sum()) for c in range(CLASS_COUNT)]


@pytest.mark.parametrize(
    ("images", "labels"),
    [
        (np.zeros((2, 48, 48), dtype=np.float32), np.zeros(2, dtype=np.int64)),  # dtype
        (np.zeros((2, 48, 47), dtype=np.uint8), np.zeros(2, dtype=np.int64)),  # side
        (np.zeros((2, 48, 48, 3), dtype=np.uint8), np.zeros(2, dtype=np.int64)),  # colour
        (np.zeros((48, 48), dtype=np.uint8), np.zeros(1, dtype=np.int64)),  # not a stack
        (np.zeros((2, 48, 48), dtype=np.uint8), np.zeros(3, dtype=np.int64)),  # count mismatch
        (np.zeros((2, 48, 48), dtype=np.uint8), np.zeros(2, dtype=np.int32)),  # label dtype
        (np.zeros((2, 48, 48), dtype=np.uint8), np.array([0, 7], dtype=np.int64)),  # out of range
        (np.zeros((2, 48, 48), dtype=np.uint8), np.array([-1, 0], dtype=np.int64)),  # negative
    ],
)
def test_arrays_reject_anything_but_48_grey_stacks_with_class_indices(
    images: np.ndarray, labels: np.ndarray
) -> None:
    with pytest.raises(InvalidValueError):
        LabelledArrays(images, labels)


def test_default_config_is_valid_and_seeded() -> None:
    config = TrainingConfig()
    assert config.seed == 0
    assert config.class_weight_power == 0.5


@pytest.mark.parametrize(
    "change",
    [
        {"epochs": 0},
        {"batch_size": 0},
        {"learning_rate": 0.0},
        {"learning_rate": float("nan")},
        {"weight_decay": -0.1},
        {"weight_decay": float("inf")},
        {"label_smoothing": 1.0},
        {"label_smoothing": -0.1},
        {"class_weight_power": 1.1},
        {"seed": -1},
    ],
)
def test_config_rejects_out_of_range_values(change: dict[str, float]) -> None:
    with pytest.raises(InvalidValueError):
        dataclasses.replace(TrainingConfig(), **change)


@pytest.mark.parametrize(
    "args",
    [
        (0, 0.5, 0.5, 1.0),
        (1, -0.1, 0.5, 1.0),
        (1, float("nan"), 0.5, 1.0),
        (1, 0.5, 1.5, 1.0),
        (1, 0.5, 0.5, -1.0),
    ],
)
def test_epoch_report_rejects_out_of_range_values(args: tuple[int, float, float, float]) -> None:
    with pytest.raises(InvalidValueError):
        EpochReport(*args)


def test_summary_keeps_a_valid_best_epoch() -> None:
    summary = TrainingSummary(best_epoch=3, best_val_accuracy=0.8, epochs=5, device="cpu")
    assert summary.best_epoch == 3


@pytest.mark.parametrize(
    "args",
    [(0, 0.5, 5, "cpu"), (6, 0.5, 5, "cpu"), (1, 1.5, 5, "cpu"), (1, 0.5, 0, "cpu"), (1, 0.5, 5, "")],
)
def test_summary_rejects_out_of_range_values(args: tuple[int, float, int, str]) -> None:
    with pytest.raises(InvalidValueError):
        TrainingSummary(*args)


accuracies = st.floats(min_value=0.0, max_value=1.0)


@given(accuracies)
def test_a_tie_keeps_the_earlier_epoch(accuracy: float) -> None:
    assert not is_better(accuracy, accuracy)


@given(accuracies, accuracies)
def test_only_a_strictly_higher_accuracy_is_better(candidate: float, best: float) -> None:
    assert is_better(candidate, best) == (candidate > best)
    assert not (is_better(candidate, best) and is_better(best, candidate))
