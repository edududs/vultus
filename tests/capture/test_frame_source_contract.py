"""TST-01: one contract (CAP-01, CAP-02) run against the fake and every real `FrameSource`."""

from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from tests.fakes import ListFrameSource
from tests.golden import golden_frame
from vultus.capture.adapters.image import ImageFileSource
from vultus.capture.adapters.video import VideoFileSource
from vultus.capture.application.ports import FrameSource
from vultus.shared.domain import Frame


def read_up_to(source: FrameSource, limit: int) -> list[Frame]:
    frames: list[Frame] = []
    while len(frames) < limit and (frame := source.read()) is not None:
        frames.append(frame)
    return frames


class FrameSourceContract:
    """What every source promises. Live sources never end, so at most `max_frames` are read."""

    max_frames: ClassVar[int] = 10

    @pytest.fixture
    def source(self) -> Iterator[FrameSource]:
        raise NotImplementedError

    def test_frames_are_bgr_consecutive_and_never_go_back_in_time(self, source: FrameSource) -> None:
        frames = read_up_to(source, self.max_frames)

        assert frames
        assert [frame.index for frame in frames] == list(range(len(frames)))
        timestamps = [frame.timestamp for frame in frames]
        assert timestamps == sorted(timestamps)
        assert all(frame.image.dtype == np.uint8 for frame in frames)
        assert all(frame.image.ndim == 3 and frame.image.shape[2] == 3 for frame in frames)

    def test_close_is_idempotent_and_reading_after_it_gives_none(self, source: FrameSource) -> None:
        source.read()

        source.close()
        source.close()

        assert source.read() is None


class FiniteFrameSourceContract(FrameSourceContract):
    """Sources that end: files and the fake."""

    max_frames: ClassVar[int] = 1_000

    def test_once_exhausted_it_stays_exhausted(self, source: FrameSource) -> None:
        read_up_to(source, self.max_frames)

        assert [source.read() for _ in range(3)] == [None, None, None]


class TestListFrameSourceContract(FiniteFrameSourceContract):
    @pytest.fixture
    def source(self) -> Iterator[FrameSource]:
        source = ListFrameSource([Frame(index, index / 30, golden_frame(index)) for index in range(3)])
        yield source
        source.close()


class TestVideoFileSourceContract(FiniteFrameSourceContract):
    @pytest.fixture
    def source(self, golden_video: Path) -> Iterator[FrameSource]:
        source = VideoFileSource(golden_video)
        yield source
        source.close()


class TestImageFileSourceContract(FiniteFrameSourceContract):
    @pytest.fixture
    def source(self, golden_image: Path) -> Iterator[FrameSource]:
        source = ImageFileSource(golden_image)
        yield source
        source.close()
