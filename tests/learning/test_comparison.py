"""STU-01/02, CMP-03: the crop grid, choosing a cell, scores per condition group and the FER+ guardrail."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.learning.domain import (
    FaceCropPolicy,
    best_cell,
    breaches_guardrail,
    condition_groups,
    grouped_scores,
    study_grid,
)
from vultus.shared.domain import InvalidValueError


def test_the_grid_starts_at_the_base_cell_then_runs_scale_by_scale() -> None:
    grid = study_grid(FaceCropPolicy())
    assert [(cell.scale, cell.aligned) for cell in grid] == [
        (1.25, False),
        (1.0, False), (1.0, True), (1.1, False), (1.1, True), (1.25, True),
        (1.4, False), (1.4, True), (1.5, False), (1.5, True),
    ]  # fmt: skip


def test_a_base_off_the_grid_is_studied_too() -> None:
    grid = study_grid(FaceCropPolicy(scale=1.3, aligned=True))
    assert len(grid) == 11
    assert grid[0] == FaceCropPolicy(scale=1.3, aligned=True)


def test_the_best_cell_is_the_highest_and_the_earliest_on_a_tie() -> None:
    assert best_cell([0.70, 0.74, 0.72]) == 1
    assert best_cell([0.74, 0.70, 0.74]) == 0  # exact tie: the earlier cell (v0.1.0's) keeps it
    assert best_cell([0.5]) == 0
    with pytest.raises(InvalidValueError):
        best_cell([])


@pytest.mark.parametrize(
    ("first", "accuracy", "flagged"),
    [
        (0.8738, 0.8538, False),
        (0.8738, 0.8537, True),
        (0.8738, 0.9, False),
        (0.5, 0.48, False),
        (0.5, 0.4799, True),
    ],
)
def test_the_guardrail_flags_only_beyond_two_points(first: float, accuracy: float, flagged: bool) -> None:  # noqa: FBT001
    """L-009: exactly -2 pp is within the guardrail, -2.01 pp is not."""
    assert breaches_guardrail(first, accuracy) is flagged


TAGS = [("far", "lamp"), ("far",), (), ("lamp",)]
FACE_PX = [40.0, 64.0, 127.9, 128.0]


def test_groups_are_each_tag_with_and_without_then_face_sizes() -> None:
    groups = condition_groups(TAGS, FACE_PX)
    assert [name for name, _ in groups] == [
        "far",
        "no far",
        "lamp",
        "no lamp",
        "< 64 px",
        "64-127 px",
        ">= 128 px",
    ]
    masks = {name: mask.tolist() for name, mask in groups}
    assert masks["far"] == [True, True, False, False]
    assert masks["no lamp"] == [False, True, True, False]
    assert masks["< 64 px"] == [True, False, False, False]
    assert masks["64-127 px"] == [False, True, True, False]  # 64 in, 127.9 in (L-009)
    assert masks[">= 128 px"] == [False, False, False, True]


@given(
    st.lists(
        st.tuples(
            st.sets(st.sampled_from(["far", "lamp", "glasses"])),
            st.floats(1, 400),
            st.integers(0, 6),
            st.integers(0, 6),
        ),
        min_size=1,
        max_size=40,
    )
)
def test_each_pair_of_groups_and_the_size_buckets_cover_every_face_once(
    faces: list[tuple[set[str], float, int, int]],
) -> None:
    tags = [tuple(sorted(face[0])) for face in faces]
    labels = np.array([face[2] for face in faces], dtype=np.int64)
    predictions = np.array([face[3] for face in faces], dtype=np.int64)
    scores = grouped_scores(labels, predictions, condition_groups(tags, [face[1] for face in faces]))
    totals = {score.name: (score.matrix.total if score.matrix is not None else 0) for score in scores}
    for tag in {tag for face in tags for tag in face}:
        assert totals[tag] + totals[f"no {tag}"] == len(faces)
    assert totals["< 64 px"] + totals["64-127 px"] + totals[">= 128 px"] == len(faces)
    assert all(
        (score.matrix is None) == (totals[score.name] == 0) for score in scores
    )  # empty: None, not 0.0


def test_mismatched_lengths_are_refused() -> None:
    with pytest.raises(InvalidValueError):
        condition_groups([()], [])
    with pytest.raises(InvalidValueError):
        grouped_scores(np.zeros(2, dtype=np.int64), np.zeros(3, dtype=np.int64), [])
