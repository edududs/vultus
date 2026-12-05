"""FER+ crowd votes reduced to one expression, by Microsoft's reference "majority" rule.

Reference: `microsoft/FERPlus` `src/ferplus.py::_process_data` (mode `majority`): single votes are outliers
and dropped; the top class wins only with more than half of the remaining votes.
"""

from collections.abc import Sequence
from enum import StrEnum

from vultus.shared.domain import Expression, InvalidValueError

FERPLUS_COLUMNS = (
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust",
    "fear",
    "contempt",
    "unknown",
    "NF",
)
"""The vote columns of `fer2013new.csv`, in file order."""


class DropReason(StrEnum):
    """Why an image gets no expression label."""

    NO_MAJORITY = "no-majority"
    CONTEMPT = "contempt"
    UNKNOWN = "unknown"
    NOT_A_FACE = "not-a-face"


_OUTCOMES: tuple[Expression | DropReason, ...] = (
    Expression.NEUTRAL,
    Expression.HAPPY,
    Expression.SURPRISE,
    Expression.SAD,
    Expression.ANGRY,
    Expression.DISGUST,
    Expression.FEAR,
    DropReason.CONTEMPT,
    DropReason.UNKNOWN,
    DropReason.NOT_A_FACE,
)


def majority_label(votes: Sequence[int]) -> Expression | DropReason:
    """The expression a strict majority of the (non-outlier) votes chose, or why there is none.

    `votes` are the ten FER+ counts in `FERPLUS_COLUMNS` order.
    """
    if len(votes) != len(FERPLUS_COLUMNS) or any(vote < 0 for vote in votes):
        msg = f"expected {len(FERPLUS_COLUMNS)} non-negative vote counts, got {list(votes)}"
        raise InvalidValueError(msg)
    kept = [vote if vote > 1 else 0 for vote in votes]
    top = max(kept)
    if 2 * top <= sum(kept):
        return DropReason.NO_MAJORITY
    return _OUTCOMES[kept.index(top)]
