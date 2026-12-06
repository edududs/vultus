import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from vultus.face.domain import ExpressionPrediction, Face, FaceLandmarks
from vultus.shared.domain import BoundingBox, Expression, ExpressionReading, InvalidValueError

BOX = BoundingBox(0, 0, 10, 20)
pixels = st.floats(min_value=-1e4, max_value=1e4, width=32)


def keypoints(rows: int = 5) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    return np.zeros((rows, 2), dtype=np.float32)


def scores(*values: float) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    return np.array(values, dtype=np.float32)


ONE_HOT_HAPPY = scores(0, 0, 0, 1, 0, 0, 0)


# Face ------------------------------------------------------------------------------------------


@given(st.floats(min_value=0.0, max_value=1.0), arrays(np.float32, (5, 2), elements=pixels))
def test_face_accepts_a_unit_score_and_five_finite_float32_keypoints(
    score: float, points: np.ndarray
) -> None:
    face = Face(BOX, score, points)
    assert face.score == score
    assert face.keypoints is points


@pytest.mark.parametrize("score", [-1e-9, 1.000001, math.nan])
def test_face_rejects_a_score_outside_the_unit_interval(score: float) -> None:
    with pytest.raises(InvalidValueError):
        Face(BOX, score, keypoints())


@pytest.mark.parametrize(
    "points",
    [
        np.zeros((5, 2), dtype=np.float64),  # wrong dtype
        np.zeros((4, 2), dtype=np.float32),  # not five points
        np.zeros((5, 3), dtype=np.float32),  # not two coordinates
        np.zeros(10, dtype=np.float32),  # flat
        np.array([[math.nan, 0]] + [[0, 0]] * 4, dtype=np.float32),  # non-finite
        np.array([[math.inf, 0]] + [[0, 0]] * 4, dtype=np.float32),  # non-finite
    ],
)
def test_face_rejects_keypoints_that_are_not_five_finite_float32_points(points: np.ndarray) -> None:
    with pytest.raises(InvalidValueError):
        Face(BOX, 0.9, points)


def test_face_rejects_keypoints_that_are_not_an_array() -> None:
    with pytest.raises(InvalidValueError):
        Face(BOX, 0.9, [[0.0, 0.0]] * 5)  # pyright: ignore[reportArgumentType]


# FaceLandmarks ---------------------------------------------------------------------------------


@given(st.integers(min_value=1, max_value=500).flatmap(lambda n: arrays(np.float32, (n, 2), elements=pixels)))
def test_landmarks_accept_one_or_more_finite_float32_points(points: np.ndarray) -> None:
    assert FaceLandmarks(points).points is points


@pytest.mark.parametrize(
    "points",
    [
        np.zeros((0, 2), dtype=np.float32),  # no point
        np.zeros((478, 2), dtype=np.float64),  # wrong dtype
        np.zeros((478, 3), dtype=np.float32),  # not two coordinates
        np.zeros(478, dtype=np.float32),  # flat
        np.array([[0, -math.inf]], dtype=np.float32),  # non-finite
        [[0.0, 0.0]],  # not an array
    ],
)
def test_landmarks_reject_anything_but_finite_float32_n_by_two_points(points: np.ndarray) -> None:
    with pytest.raises(InvalidValueError):
        FaceLandmarks(points)


# ExpressionPrediction --------------------------------------------------------------------------


@given(arrays(np.float32, 7, elements=st.floats(min_value=0.0625, max_value=1.0, width=32)))
def test_prediction_of_normalised_scores_reads_top_as_argmax_and_confidence_as_max(raw: np.ndarray) -> None:
    normalised = (raw / raw.sum(dtype=np.float64)).astype(np.float32)

    prediction = ExpressionPrediction(normalised)

    assert prediction.top is tuple(Expression)[int(np.argmax(normalised))]
    assert prediction.confidence == float(normalised.max())


def test_prediction_scores_follow_the_expression_declaration_order() -> None:
    for index, expression in enumerate(Expression):
        one_hot = np.zeros(7, dtype=np.float32)
        one_hot[index] = 1
        assert ExpressionPrediction(one_hot).top is expression


def test_prediction_breaks_a_tie_in_favour_of_the_earliest_expression() -> None:
    prediction = ExpressionPrediction(scores(0, 0, 0.5, 0, 0, 0, 0.5))

    assert prediction.top is Expression.FEAR
    assert prediction.confidence == 0.5


def test_prediction_confidence_is_a_python_float() -> None:
    assert type(ExpressionPrediction(ONE_HOT_HAPPY).confidence) is float


def test_prediction_accepts_scores_summing_to_one_within_the_tolerance() -> None:
    ExpressionPrediction(scores(0.5009, 0.5, 0, 0, 0, 0, 0))
    ExpressionPrediction(scores(0.4991, 0.5, 0, 0, 0, 0, 0))


@pytest.mark.parametrize(
    "values",
    [
        scores(0.5011, 0.5, 0, 0, 0, 0, 0),  # sums above 1 + 1e-3
        scores(0.4989, 0.5, 0, 0, 0, 0, 0),  # sums below 1 - 1e-3
        scores(1.5, -0.5, 0, 0, 0, 0, 0),  # sums to 1 but leaves [0, 1]
        scores(math.nan, 1, 0, 0, 0, 0, 0),  # non-finite
        scores(0, 0, 0, 1, 0, 0),  # six classes
        np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float64),  # wrong dtype
        np.zeros((1, 7), dtype=np.float32) + ONE_HOT_HAPPY,  # not one-dimensional
        [0, 0, 0, 1, 0, 0, 0],  # not an array
    ],
)
def test_prediction_rejects_scores_that_are_not_seven_float32_probabilities(values: np.ndarray) -> None:
    with pytest.raises(InvalidValueError):
        ExpressionPrediction(values)


def test_prediction_reading_is_the_top_expression_and_its_score() -> None:
    prediction = ExpressionPrediction(scores(0.1, 0, 0.2, 0.6, 0.1, 0, 0))

    assert prediction.reading() == ExpressionReading(Expression.HAPPY, float(np.float32(0.6)))
