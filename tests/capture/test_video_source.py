"""CAP-03 and the unreadable-path edge cases of the video source."""

from pathlib import Path

import pytest

from tests.capture.test_frame_source_contract import read_up_to
from tests.golden import GOLDEN_FRAMES, GOLDEN_HEIGHT, GOLDEN_WIDTH, write_golden_video
from vultus.capture.adapters.video import VideoFileSource
from vultus.capture.domain import SourceUnavailableError


def test_reads_every_frame_in_order_then_none(golden_video: Path) -> None:
    source = VideoFileSource(golden_video)

    frames = read_up_to(source, 1_000)

    assert [frame.index for frame in frames] == list(range(GOLDEN_FRAMES))
    assert all((frame.width, frame.height) == (GOLDEN_WIDTH, GOLDEN_HEIGHT) for frame in frames)
    assert source.read() is None


def test_timestamps_follow_the_container_frame_rate(tmp_path: Path) -> None:
    video = write_golden_video(tmp_path / "25fps.mp4", frames=10, fps=25.0)

    frames = read_up_to(VideoFileSource(video), 1_000)

    assert [frame.timestamp for frame in frames] == [index / 25.0 for index in range(10)]


def test_missing_file_is_unavailable_and_names_the_path(tmp_path: Path) -> None:
    missing = tmp_path / "missing.mp4"

    with pytest.raises(SourceUnavailableError, match=r"missing\.mp4"):
        VideoFileSource(missing)


def test_undecodable_file_is_unavailable(tmp_path: Path) -> None:
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"not a video at all" * 100)

    with pytest.raises(SourceUnavailableError, match=r"garbage\.mp4"):
        VideoFileSource(garbage)
