"""LBL-01: Microsoft's FER+ "majority" rule."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.learning.domain import FERPLUS_COLUMNS, DropReason, majority_label
from vultus.shared.domain import Expression, InvalidValueError

EXPRESSION_OF_COLUMN = {
    "neutral": Expression.NEUTRAL,
    "happiness": Expression.HAPPY,
    "surprise": Expression.SURPRISE,
    "sadness": Expression.SAD,
    "anger": Expression.ANGRY,
    "disgust": Expression.DISGUST,
    "fear": Expression.FEAR,
}
REASON_OF_COLUMN = {
    "contempt": DropReason.CONTEMPT,
    "unknown": DropReason.UNKNOWN,
    "NF": DropReason.NOT_A_FACE,
}
votes = st.lists(st.integers(min_value=0, max_value=12), min_size=10, max_size=10)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        # rows 0 and 1 of fer2013new.csv
        ([4, 0, 0, 1, 3, 2, 0, 0, 0, 0], DropReason.NO_MAJORITY),  # 4 of 9 kept votes is not > half
        ([6, 0, 1, 1, 0, 0, 0, 0, 2, 0], Expression.NEUTRAL),  # 6 of 8 kept votes
        ([0, 0, 0, 0, 0, 0, 0, 0, 0, 10], DropReason.NOT_A_FACE),
        ([0, 0, 0, 0, 0, 0, 0, 0, 10, 0], DropReason.UNKNOWN),
        ([0, 0, 0, 0, 0, 0, 0, 10, 0, 0], DropReason.CONTEMPT),
        ([0, 0, 0, 0, 0, 0, 0, 0, 0, 0], DropReason.NO_MAJORITY),  # no votes at all
        ([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], DropReason.NO_MAJORITY),  # only outliers
        ([5, 5, 0, 0, 0, 0, 0, 0, 0, 0], DropReason.NO_MAJORITY),  # a tie is exactly half
        ([0, 0, 0, 0, 0, 2, 1, 1, 0, 0], Expression.DISGUST),  # 2 of 2 kept votes
    ],
)
def test_majority_follows_the_reference_rule_on_known_rows(
    row: list[int], expected: Expression | DropReason
) -> None:
    assert majority_label(row) == expected


@given(st.sampled_from(FERPLUS_COLUMNS), votes)
def test_a_column_with_more_than_half_the_kept_votes_wins(column: str, others: list[int]) -> None:
    index = FERPLUS_COLUMNS.index(column)
    rest = sum(vote for i, vote in enumerate(others) if i != index and vote > 1)
    others[index] = rest + 2  # > half of everything kept, and itself kept
    expected = EXPRESSION_OF_COLUMN.get(column) or REASON_OF_COLUMN[column]
    assert majority_label(others) == expected


@given(votes)
def test_no_majority_when_no_column_has_more_than_half_the_kept_votes(row: list[int]) -> None:
    kept = [vote if vote > 1 else 0 for vote in row]
    if any(2 * vote > sum(kept) for vote in kept):
        return
    assert majority_label(row) == DropReason.NO_MAJORITY


@given(votes, st.lists(st.booleans(), min_size=10, max_size=10))
def test_single_votes_are_outliers_that_never_change_the_outcome(row: list[int], add: list[bool]) -> None:
    with_singles = [1 if flag and vote == 0 else vote for vote, flag in zip(row, add, strict=True)]
    assert majority_label(with_singles) == majority_label(row)


@pytest.mark.parametrize("row", [[0] * 9, [0] * 11, [3, 0, 0, 0, 0, 0, 0, 0, 0, -1]])
def test_rejects_rows_that_are_not_ten_non_negative_counts(row: list[int]) -> None:
    with pytest.raises(InvalidValueError):
        majority_label(row)
