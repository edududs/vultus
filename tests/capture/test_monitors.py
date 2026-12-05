"""CAP-07: without `--monitor`, the screen source captures the primary monitor."""

from hypothesis import given
from hypothesis import strategies as st

from vultus.capture.domain import default_monitor


@given(st.lists(st.booleans(), max_size=8))
def test_the_default_is_the_first_primary_monitor_or_monitor_1(flags: list[bool]) -> None:
    expected = flags.index(True) + 1 if True in flags else 1

    assert default_monitor(flags) == expected


def test_the_primary_need_not_be_monitor_1() -> None:
    assert default_monitor([False, True]) == 2  # the owner's layout: monitor 1 is the left, secondary screen
