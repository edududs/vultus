import math
from enum import StrEnum

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.shared.domain import (
    BoundingBox,
    Expression,
    ExpressionReading,
    FaceObservation,
    InvalidValueError,
    PersonObservation,
    SceneAnalysis,
)

BOX = BoundingBox(0, 0, 10, 20)


def person(track_id: int) -> PersonObservation:
    return PersonObservation(track_id, BOX, None)


def test_expression_is_a_str_enum_with_exactly_the_seven_fer2013_classes_in_order() -> None:
    assert issubclass(Expression, StrEnum)
    assert [member.value for member in Expression] == [
        "angry",
        "disgust",
        "fear",
        "happy",
        "sad",
        "surprise",
        "neutral",
    ]


@given(st.sampled_from(Expression), st.floats(min_value=0.0, max_value=1.0))
def test_reading_accepts_a_confidence_in_the_unit_interval(expression: Expression, confidence: float) -> None:
    assert ExpressionReading(expression, confidence).confidence == confidence


@pytest.mark.parametrize("confidence", [-1e-9, 1.000001, math.nan, math.inf])
def test_reading_rejects_a_confidence_outside_the_unit_interval(confidence: float) -> None:
    with pytest.raises(InvalidValueError):
        ExpressionReading(Expression.HAPPY, confidence)


@given(st.integers(max_value=0))
def test_person_rejects_a_track_id_below_one(track_id: int) -> None:
    with pytest.raises(InvalidValueError):
        person(track_id)


@given(st.integers(min_value=1))
def test_person_accepts_a_track_id_of_one_or_more(track_id: int) -> None:
    assert person(track_id).track_id == track_id


def test_scene_keeps_its_people_with_their_optional_face_and_reading() -> None:
    reading = ExpressionReading(Expression.SURPRISE, 0.8)
    people = (
        PersonObservation(1, BOX, FaceObservation(BoundingBox(1, 1, 5, 5), reading)),
        PersonObservation(2, BOX, FaceObservation(BoundingBox(2, 2, 6, 6), None)),
        person(3),
    )

    scene = SceneAnalysis(7, 0.25, people)

    assert scene.people == people
    assert scene.people[0].face is not None
    assert scene.people[0].face.expression == reading


@given(st.integers(max_value=-1))
def test_scene_rejects_a_negative_frame_index(frame_index: int) -> None:
    with pytest.raises(InvalidValueError):
        SceneAnalysis(frame_index, 0.0, ())


@pytest.mark.parametrize("timestamp", [-1.0, math.nan, math.inf])
def test_scene_rejects_a_negative_or_non_finite_timestamp(timestamp: float) -> None:
    with pytest.raises(InvalidValueError):
        SceneAnalysis(0, timestamp, ())


def test_scene_rejects_two_people_with_the_same_track_id() -> None:
    with pytest.raises(InvalidValueError):
        SceneAnalysis(0, 0.0, (person(1), person(2), person(1)))
