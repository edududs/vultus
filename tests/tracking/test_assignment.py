"""BYT-05/06: the Hungarian pairing of tracks (rows) and detections (columns) by IoU, gated at a minimum."""

from itertools import permutations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.typing import NDArray

from vultus.shared.domain import InvalidValueError
from vultus.tracking.domain.assignment import Matching, match

MIN_IOUS = st.sampled_from([0.2, 0.3, 0.5])


def iou_matrices(max_side: int = 4) -> st.SearchStrategy[NDArray[np.float64]]:
    shapes = st.tuples(st.integers(0, max_side), st.integers(0, max_side))
    values = st.sampled_from([0.0, 0.1, 0.2, 0.25, 0.3, 0.45, 0.5, 0.6, 0.8, 1.0])
    return shapes.flatmap(lambda shape: arrays(np.float64, shape, elements=values))


def best_objective(iou: NDArray[np.float64], min_iou: float) -> tuple[int, float]:
    """Brute force: the most pairs with IoU >= `min_iou`, then the least total `1 - IoU` among those."""
    rows, columns = int(iou.shape[0]), int(iou.shape[1])
    best = (0, 0.0)
    for order in permutations(range(max(rows, columns)), max(rows, columns)):
        pairs = [(r, c) for r, c in zip(range(rows), order, strict=False) if c < columns]
        valid = [(r, c) for r, c in pairs if iou[r, c] >= min_iou]
        objective = (len(valid), sum(1 - iou[r, c] for r, c in valid))
        if objective[0] > best[0] or (objective[0] == best[0] and objective[1] < best[1] - 1e-12):
            best = objective
    return best


@given(iou_matrices(), MIN_IOUS)
def test_the_pairing_matches_the_most_pairs_then_the_least_total_cost(
    iou: NDArray[np.float64], min_iou: float
) -> None:
    matching = match(iou, min_iou)

    count, cost = best_objective(iou, min_iou)
    assert len(matching.pairs) == count
    assert sum(1 - iou[r, c] for r, c in matching.pairs) == pytest.approx(cost, abs=1e-9)


@given(iou_matrices(), MIN_IOUS)
def test_every_pair_clears_the_minimum_and_each_side_is_used_once(
    iou: NDArray[np.float64], min_iou: float
) -> None:
    matching = match(iou, min_iou)

    rows = [r for r, _ in matching.pairs]
    columns = [c for _, c in matching.pairs]
    assert all(iou[r, c] >= min_iou for r, c in matching.pairs)
    assert sorted(rows + list(matching.unmatched_rows)) == list(range(iou.shape[0]))
    assert sorted(columns + list(matching.unmatched_columns)) == list(range(iou.shape[1]))
    assert list(matching.pairs) == sorted(matching.pairs)
    assert list(matching.unmatched_rows) == sorted(matching.unmatched_rows)
    assert list(matching.unmatched_columns) == sorted(matching.unmatched_columns)


@pytest.mark.parametrize("min_iou", [0.2, 0.3, 0.5])
def test_an_iou_exactly_at_the_minimum_matches_and_just_below_does_not(min_iou: float) -> None:
    assert match(np.array([[min_iou]]), min_iou).pairs == ((0, 0),)
    below = match(np.array([[np.nextafter(min_iou, 0.0)]]), min_iou)
    assert below == Matching((), (0,), (0,))


def test_a_gated_pair_never_displaces_two_valid_ones() -> None:
    # The cheapest single pair (0, 0) would block both valid pairs; the rule prefers more valid pairs
    iou = np.array([[0.9, 0.3], [0.3, 0.0]])

    assert match(iou, 0.2).pairs == ((0, 1), (1, 0))


def test_crossed_candidates_go_to_the_better_total() -> None:
    # Greedy (highest IoU first) would take (0, 0) = 0.6 then (1, 1) = 0.25 (total cost 1.15); optimal is 0.9
    iou = np.array([[0.6, 0.55], [0.55, 0.25]])

    assert match(iou, 0.2).pairs == ((0, 1), (1, 0))


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (2, 0)])
def test_an_empty_side_leaves_everything_unmatched(shape: tuple[int, int]) -> None:
    rows, columns = shape

    assert match(np.zeros(shape), 0.2) == Matching((), tuple(range(rows)), tuple(range(columns)))


def test_a_matrix_that_is_not_two_dimensional_is_refused() -> None:
    with pytest.raises(InvalidValueError):
        match(np.zeros(3), 0.2)


@pytest.mark.parametrize("min_iou", [0.0, -0.1, 1.0000001, float("nan")])
def test_a_minimum_outside_the_unit_interval_or_zero_is_refused(min_iou: float) -> None:
    with pytest.raises(InvalidValueError):
        match(np.zeros((1, 1)), min_iou)
