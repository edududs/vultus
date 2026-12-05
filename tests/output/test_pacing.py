"""OUT-04: a paced window never shows a frame before its time; late frames do not wait."""

from hypothesis import given
from hypothesis import strategies as st

from vultus.output.domain import display_delay

seconds = st.floats(min_value=0.0, max_value=1e5)


@given(seconds, seconds, seconds)
def test_delay_is_how_far_the_frame_is_ahead_of_the_wall_clock(
    first: float, ahead: float, elapsed: float
) -> None:
    delay = display_delay(first + ahead, first, elapsed)

    assert delay >= 0.0
    assert delay == max(0.0, (first + ahead - first) - elapsed)


def test_frame_due_in_200_ms_after_50_ms_waits_150_ms() -> None:
    assert (
        display_delay(1.2, 1.0, 0.05) == 0.15000000000000002
        or abs(display_delay(1.2, 1.0, 0.05) - 0.15) < 1e-12
    )


def test_late_frame_does_not_wait() -> None:
    assert display_delay(1.2, 1.0, 0.5) == 0.0
