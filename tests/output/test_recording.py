"""REC-02 (constant 30 FPS timeline) and REC-03 (which suffixes can be recorded)."""

import math
from pathlib import PurePath

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.output.domain import RECORDING_FPS, fourcc_for, frames_due


def record(timestamps: list[float], fps: float = RECORDING_FPS) -> list[int]:
    """Frames written after each frame, cumulatively."""
    written = 0
    totals: list[int] = []
    for timestamp in timestamps:
        written += frames_due(timestamp, timestamps[0], fps, written)
        totals.append(written)
    return totals


def test_recording_rate_is_30_fps() -> None:
    assert RECORDING_FPS == 30.0


def test_a_30_fps_source_is_written_once_per_frame() -> None:
    timestamps = [index / 30 for index in range(300)]

    assert record(timestamps) == list(range(1, 301))


def test_a_25_fps_source_repeats_frames_to_keep_real_time() -> None:
    timestamps = [index / 25 for index in range(50)]

    assert record(timestamps) == [math.floor(index * 30 / 25 + 1e-9) + 1 for index in range(50)]
    assert record(timestamps)[-1] == 59


def test_a_gap_is_filled_by_repeating_the_frame() -> None:
    assert record([0.0, 0.1]) == [1, 4]


def test_frames_sharing_a_slot_are_skipped() -> None:
    assert record([0.0, 0.01, 0.02, 0.04]) == [1, 1, 1, 2]


@given(
    st.floats(min_value=0.0, max_value=1e3),
    st.lists(st.floats(min_value=0.0, max_value=0.5), min_size=1, max_size=60),
)
def test_after_each_frame_the_file_holds_one_frame_per_elapsed_slot(start: float, gaps: list[float]) -> None:
    timestamps = [start]
    for gap in gaps:
        timestamps.append(timestamps[-1] + gap)

    totals = record(timestamps)

    assert totals == [math.floor((t - start) * 30 + 1e-6) + 1 for t in timestamps]


@pytest.mark.parametrize(
    ("path", "fourcc"),
    [
        ("out.mp4", "mp4v"),
        ("OUT.MP4", "mp4v"),
        ("dir/run.avi", "MJPG"),
        ("run.Avi", "MJPG"),
        ("run.mkv", None),
        ("run", None),
        ("run.mp4.txt", None),
    ],
)
def test_codec_follows_the_suffix(path: str, fourcc: str | None) -> None:
    assert fourcc_for(PurePath(path)) == fourcc
