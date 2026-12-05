import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.runtime.domain import RunStats
from vultus.shared.domain import InvalidValueError


@given(st.integers(min_value=0, max_value=10**9), st.floats(min_value=1e-6, max_value=1e6))
def test_fps_is_frames_over_duration(frames: int, duration_s: float) -> None:
    assert RunStats(frames, duration_s).fps == frames / duration_s


def test_fps_of_a_run_that_took_no_time_is_zero() -> None:
    assert RunStats(0, 0.0).fps == 0.0
    assert RunStats(3, 0.0).fps == 0.0


def test_fps_of_a_known_run() -> None:
    assert RunStats(90, 3.0).fps == 30.0


@given(st.integers(max_value=-1))
def test_rejects_a_negative_frame_count(frames: int) -> None:
    with pytest.raises(InvalidValueError):
        RunStats(frames, 1.0)


@pytest.mark.parametrize("duration_s", [-1e-9, math.nan, math.inf])
def test_rejects_a_negative_or_non_finite_duration(duration_s: float) -> None:
    with pytest.raises(InvalidValueError):
        RunStats(1, duration_s)
