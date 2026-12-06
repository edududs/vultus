"""SMO-01..07: each track's expression scores follow a time-based moving average."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from vultus.face.domain import EXPRESSION_HALF_LIFE, ExpressionPrediction, ExpressionSmoother
from vultus.shared.domain import Expression, InvalidValueError

CLASSES = len(Expression)


def one_hot(expression: Expression) -> ExpressionPrediction:
    scores = np.zeros(CLASSES, dtype=np.float32)
    scores[tuple(Expression).index(expression)] = 1.0
    return ExpressionPrediction(scores)


HAPPY, SAD = one_hot(Expression.HAPPY), one_hot(Expression.SAD)


@st.composite
def predictions(draw: st.DrawFn) -> ExpressionPrediction:
    raw = draw(arrays(np.float64, CLASSES, elements=st.floats(min_value=0.0, max_value=1.0)))
    raw[draw(st.integers(0, CLASSES - 1))] += 1.0  # never all zero
    return ExpressionPrediction((raw / raw.sum()).astype(np.float32))


half_lives = st.floats(min_value=1e-3, max_value=10.0)
gaps = st.floats(min_value=1e-3, max_value=5.0)


def scores_of(smoother: ExpressionSmoother, timestamp: float, prediction: ExpressionPrediction) -> np.ndarray:
    return smoother.update(timestamp, {7: prediction}, {7})[7].scores


@given(predictions(), st.floats(min_value=0.0, max_value=1e6))
def test_a_first_observation_is_read_as_is(prediction: ExpressionPrediction, timestamp: float) -> None:
    """SMO-01."""
    np.testing.assert_array_equal(scores_of(ExpressionSmoother(), timestamp, prediction), prediction.scores)


@given(predictions(), predictions(), half_lives, gaps)
def test_a_later_observation_moves_the_state_by_the_time_based_weight(
    first: ExpressionPrediction, second: ExpressionPrediction, half_life: float, gap: float
) -> None:
    """SMO-02: `s + a (p - s)`, `a = 1 - 2^(-dt / h)`."""
    smoother = ExpressionSmoother(half_life)
    scores_of(smoother, 1.0, first)

    weight = 1 - 2 ** (-gap / half_life)
    expected = first.scores + weight * (second.scores.astype(np.float64) - first.scores)
    np.testing.assert_allclose(scores_of(smoother, 1.0 + gap, second), expected, atol=1e-6)


def test_after_exactly_one_half_life_the_new_prediction_weighs_one_half() -> None:
    """SMO-02 at its boundary (L-009)."""
    smoother = ExpressionSmoother(0.5)
    scores_of(smoother, 2.0, HAPPY)

    reading = scores_of(smoother, 2.5, SAD)

    assert reading[tuple(Expression).index(Expression.HAPPY)] == 0.5
    assert reading[tuple(Expression).index(Expression.SAD)] == 0.5


def test_the_default_half_life_is_half_a_second() -> None:
    assert EXPRESSION_HALF_LIFE == 0.5
    assert ExpressionSmoother().half_life == EXPRESSION_HALF_LIFE


@given(predictions(), predictions())
def test_the_same_timestamp_leaves_the_state_unchanged(
    first: ExpressionPrediction, second: ExpressionPrediction
) -> None:
    """SMO-03: dt = 0 gives the new prediction no weight."""
    smoother = ExpressionSmoother()
    scores_of(smoother, 3.0, first)

    np.testing.assert_allclose(scores_of(smoother, 3.0, second), first.scores, atol=1e-7)


@given(predictions(), predictions())
def test_a_timestamp_going_back_restarts_from_the_new_prediction(
    first: ExpressionPrediction, second: ExpressionPrediction
) -> None:
    """SMO-03: t < t0 restarts like a first observation."""
    smoother = ExpressionSmoother()
    scores_of(smoother, 3.0, first)

    np.testing.assert_array_equal(scores_of(smoother, 2.999, second), second.scores)


@given(predictions(), predictions(), gaps)
def test_a_zero_half_life_reads_the_latest_prediction(
    first: ExpressionPrediction, second: ExpressionPrediction, gap: float
) -> None:
    """The smallest accepted half-life is no smoothing (L-013)."""
    smoother = ExpressionSmoother(0.0)
    scores_of(smoother, 1.0, first)

    np.testing.assert_array_equal(scores_of(smoother, 1.0 + gap, second), second.scores)
    np.testing.assert_array_equal(scores_of(smoother, 1.0 + gap, first), first.scores)


@given(
    st.lists(st.tuples(predictions(), st.floats(min_value=0.0, max_value=2.0)), min_size=1, max_size=40),
    st.floats(min_value=0.0, max_value=5.0),
)
def test_smoothed_scores_are_always_a_valid_prediction(
    steps: list[tuple[ExpressionPrediction, float]], half_life: float
) -> None:
    """SMO-04: any valid predictions at any timestamps give a valid prediction (validated on construction)."""
    smoother = ExpressionSmoother(half_life)
    timestamp = 0.0
    for prediction, gap in steps:
        timestamp += gap
        reading = smoother.update(timestamp, {1: prediction}, {1})[1]
        assert isinstance(reading, ExpressionPrediction)
        assert abs(float(reading.scores.sum(dtype=np.float64)) - 1) <= 1e-3


def test_a_track_missing_from_the_people_loses_its_state() -> None:
    """SMO-05: back after an absence, a track starts over (SMO-01)."""
    smoother = ExpressionSmoother()
    smoother.update(0.0, {1: HAPPY, 2: HAPPY}, {1, 2})

    smoother.update(0.1, {}, {2})
    assert smoother.tracked == {2}

    np.testing.assert_array_equal(smoother.update(0.2, {1: SAD}, {1, 2})[1].scores, SAD.scores)


def test_a_present_track_without_a_face_keeps_its_state_and_gets_no_reading() -> None:
    """SMO-05: no face this frame, no reading; the state waits unchanged."""
    smoother = ExpressionSmoother(0.5)
    smoother.update(0.0, {1: HAPPY}, {1})

    assert smoother.update(10.0, {}, {1}) == {}
    assert smoother.tracked == {1}
    # unchanged: the next weight is measured from the last observation (t = 0), not from t = 10
    later = smoother.update(10.5, {1: SAD}, {1})[1].scores
    expected_sad = 1 - 2 ** (-10.5 / 0.5)
    assert later[tuple(Expression).index(Expression.SAD)] == pytest.approx(expected_sad, abs=1e-6)


def test_each_track_is_smoothed_on_its_own() -> None:
    """State is keyed by track id: one track's prediction never moves another's."""
    smoother = ExpressionSmoother(0.5)
    smoother.update(0.0, {1: HAPPY, 2: SAD}, {1, 2})

    readings = smoother.update(0.5, {1: SAD, 2: SAD}, {1, 2})

    np.testing.assert_array_equal(readings[2].scores, SAD.scores)
    assert readings[1].scores[tuple(Expression).index(Expression.HAPPY)] == 0.5


@given(
    predictions(),
    predictions(),
    half_lives,
    st.floats(min_value=1e-2, max_value=5.0),
    st.lists(st.floats(min_value=0.01, max_value=0.99), max_size=30),
)
def test_smoothing_depends_on_elapsed_time_not_on_frame_count(
    start: ExpressionPrediction,
    constant: ExpressionPrediction,
    half_life: float,
    span: float,
    fractions: list[float],
) -> None:
    """SMO-06: k observations of `p` up to `t0 + T` equal one observation at `t0 + T`."""
    many, one = ExpressionSmoother(half_life), ExpressionSmoother(half_life)
    for smoother in (many, one):
        scores_of(smoother, 0.0, start)
    for timestamp in sorted(fraction * span for fraction in fractions):
        scores_of(many, timestamp, constant)

    np.testing.assert_allclose(scores_of(many, span, constant), scores_of(one, span, constant), atol=1e-6)


@pytest.mark.parametrize("half_life", [-1e-9, -1.0, math.nan, math.inf])
def test_a_negative_or_non_finite_half_life_is_refused(half_life: float) -> None:
    """SMO-07."""
    with pytest.raises(InvalidValueError):
        ExpressionSmoother(half_life)


def test_predictions_for_tracks_not_present_are_refused() -> None:
    with pytest.raises(InvalidValueError, match=r"not present: \[3\]"):
        ExpressionSmoother().update(0.0, {3: HAPPY}, {1})


@pytest.mark.parametrize("timestamp", [math.nan, math.inf])
def test_a_non_finite_timestamp_is_refused(timestamp: float) -> None:
    with pytest.raises(InvalidValueError):
        ExpressionSmoother().update(timestamp, {1: HAPPY}, {1})
