"""OUT-03: labels and colours of what the renderer draws."""

from hypothesis import given
from hypothesis import strategies as st

from vultus.output.domain import PALETTE, expression_label, fps_label, person_label, track_colour
from vultus.shared.domain import BoundingBox, Expression, ExpressionReading, PersonObservation

track_ids = st.integers(min_value=1, max_value=10**6)


def test_person_label_is_hash_and_track_id() -> None:
    assert person_label(PersonObservation(7, BoundingBox(0, 0, 10, 10), None)) == "#7"


def test_expression_label_is_the_expression_and_its_rounded_percent() -> None:
    assert expression_label(ExpressionReading(Expression.HAPPY, 0.874)) == "happy 87%"
    assert expression_label(ExpressionReading(Expression.SURPRISE, 0.876)) == "surprise 88%"
    assert expression_label(ExpressionReading(Expression.NEUTRAL, 1.0)) == "neutral 100%"
    assert expression_label(ExpressionReading(Expression.SAD, 0.0)) == "sad 0%"


def test_palette_has_eight_distinct_colours() -> None:
    assert len(PALETTE) == 8
    assert len(set(PALETTE)) == 8


@given(track_ids)
def test_a_track_keeps_its_colour_and_colours_cycle_every_eight_ids(track_id: int) -> None:
    assert track_colour(track_id) == track_colour(track_id)
    assert track_colour(track_id) == track_colour(track_id + 8)
    assert track_colour(track_id) == PALETTE[(track_id - 1) % 8]


def test_consecutive_track_ids_get_different_colours() -> None:
    assert len({track_colour(track_id) for track_id in range(1, 9)}) == 8


def test_fps_label_has_one_decimal_or_dashes_before_a_rate() -> None:
    assert fps_label(None) == "FPS --"
    assert fps_label(29.84) == "FPS 29.8"
    assert fps_label(30.0) == "FPS 30.0"
