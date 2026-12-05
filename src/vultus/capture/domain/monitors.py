from collections.abc import Sequence


def default_monitor(primary_flags: Sequence[bool]) -> int:
    """The number of the first physical monitor flagged primary, counted from 1 as `--monitor` takes it.

    `primary_flags[i]` belongs to physical monitor `i + 1`; when none is flagged, monitor 1.
    """
    return next((number for number, primary in enumerate(primary_flags, start=1) if primary), 1)
