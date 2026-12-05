"""CAP-05, CAP-06, TST-01 (heavy part): the live sources need a camera and a display."""

from collections.abc import Iterator

import mss
import pytest

from tests.capture.test_frame_source_contract import FrameSourceContract, read_up_to
from vultus.capture.adapters.hardware.screen import ScreenSource
from vultus.capture.adapters.hardware.webcam import WebcamSource
from vultus.capture.application.ports import FrameSource
from vultus.capture.domain import SourceUnavailableError

pytestmark = pytest.mark.heavy


def monitor_sizes() -> list[tuple[int, int]]:
    screen = mss.MSS()
    try:
        return [(monitor["width"], monitor["height"]) for monitor in screen.monitors]
    finally:
        screen.close()


class TestWebcamSourceContract(FrameSourceContract):
    @pytest.fixture
    def source(self) -> Iterator[FrameSource]:
        source = WebcamSource(0)
        yield source
        source.close()


class TestScreenSourceContract(FrameSourceContract):
    @pytest.fixture
    def source(self) -> Iterator[FrameSource]:
        source = ScreenSource(1)
        yield source
        source.close()


def test_webcam_delivers_720p_by_default() -> None:
    source = WebcamSource(0)
    try:
        frames = read_up_to(source, 3)
    finally:
        source.close()

    assert {(frame.width, frame.height) for frame in frames} == {(1280, 720)}


def test_screen_frames_cover_the_whole_monitor() -> None:
    width, height = monitor_sizes()[1]
    source = ScreenSource(1)
    try:
        frame = source.read()
    finally:
        source.close()

    assert frame is not None
    assert (frame.width, frame.height) == (width, height)


def test_unknown_camera_is_unavailable() -> None:
    with pytest.raises(SourceUnavailableError, match="camera 99"):
        WebcamSource(99)


def test_unknown_monitor_is_unavailable_and_lists_the_range() -> None:
    count = len(monitor_sizes())

    with pytest.raises(SourceUnavailableError, match=rf"monitor {count} .*0 \(all\) to {count - 1}"):
        ScreenSource(count)
