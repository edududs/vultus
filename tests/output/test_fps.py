"""OUT-05: the FPS overlay is an exponential moving average (alpha 0.1) of the rate between shows."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.output.domain import FpsMeter
from vultus.shared.domain import InvalidValueError

intervals = st.floats(min_value=1e-3, max_value=10.0)


def test_first_tick_has_no_rate_yet() -> None:
    assert FpsMeter().tick(5.0) is None


@given(intervals)
def test_second_tick_is_the_instant_rate(interval: float) -> None:
    meter = FpsMeter()
    meter.tick(1.0)

    assert meter.tick(1.0 + interval) == pytest.approx(1 / interval)


@given(st.lists(intervals, min_size=2, max_size=30))
def test_later_ticks_follow_the_moving_average(gaps: list[float]) -> None:
    meter = FpsMeter()
    now = 0.0
    meter.tick(now)
    expected: float | None = None
    reading: float | None = None
    for gap in gaps:
        now += gap
        reading = meter.tick(now)
        rate = 1 / gap
        expected = rate if expected is None else expected + 0.1 * (rate - expected)

    assert reading == pytest.approx(expected)


def test_a_steady_30_fps_reads_30() -> None:
    meter = FpsMeter()
    readings = [meter.tick(index / 30) for index in range(10)]

    assert readings[0] is None
    assert all(reading == pytest.approx(30) for reading in readings[1:])


def test_ticks_that_do_not_move_forward_are_ignored() -> None:
    meter = FpsMeter()
    meter.tick(1.0)
    assert meter.tick(1.0) is None
    assert meter.tick(1.5) == pytest.approx(2.0)
    assert meter.tick(1.4) == pytest.approx(2.0)
    assert meter.tick(1.5) == pytest.approx(2.0)
    assert meter.tick(2.0) == pytest.approx(2.0)


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.5, math.nan])
def test_alpha_outside_zero_one_is_rejected(alpha: float) -> None:
    with pytest.raises(InvalidValueError):
        FpsMeter(alpha)
