import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.shared.domain import BoundingBox, InvalidValueError
from vultus.tracking.domain import Detection, Track

BOX = BoundingBox(0, 0, 10, 20)
unit = st.floats(min_value=0.0, max_value=1.0)
out_of_unit = [-1e-9, 1.000001, math.nan, math.inf]


@given(unit)
def test_detection_accepts_a_score_in_the_unit_interval(score: float) -> None:
    assert Detection(BOX, score).score == score


@pytest.mark.parametrize("score", out_of_unit)
def test_detection_rejects_a_score_outside_the_unit_interval(score: float) -> None:
    with pytest.raises(InvalidValueError):
        Detection(BOX, score)


@given(st.integers(min_value=1), unit)
def test_track_accepts_an_id_of_one_or_more_and_a_unit_score(track_id: int, score: float) -> None:
    track = Track(track_id, BOX, score)
    assert (track.track_id, track.score) == (track_id, score)


@given(st.integers(max_value=0))
def test_track_rejects_an_id_below_one(track_id: int) -> None:
    with pytest.raises(InvalidValueError):
        Track(track_id, BOX, 0.5)


@pytest.mark.parametrize("score", out_of_unit)
def test_track_rejects_a_score_outside_the_unit_interval(score: float) -> None:
    with pytest.raises(InvalidValueError):
        Track(1, BOX, score)
