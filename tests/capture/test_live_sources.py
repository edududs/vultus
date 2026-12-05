"""CAP-05, CAP-06, TST-01 (heavy part): the live sources need a camera and a display."""

from collections.abc import Callable, Iterator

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


def ticking(*times: float) -> Callable[[], float]:
    remaining = iter(times)
    return lambda: next(remaining)


def test_webcam_timestamps_are_seconds_since_it_opened() -> None:
    source = WebcamSource(0, clock=ticking(100.0, 100.5, 101.25))
    try:
        frames = read_up_to(source, 2)
    finally:
        source.close()

    assert [frame.timestamp for frame in frames] == [0.5, 1.25]


def test_screen_timestamps_are_seconds_since_it_opened() -> None:
    source = ScreenSource(1, clock=ticking(7.0, 7.25, 8.0))
    try:
        frames = read_up_to(source, 2)
    finally:
        source.close()

    assert [frame.timestamp for frame in frames] == [0.25, 1.0]


def test_without_a_monitor_number_the_screen_source_captures_the_primary_monitor() -> None:
    screen = mss.MSS()
    try:
        monitors = screen.monitors
        primary = next(n for n, monitor in enumerate(monitors) if n and monitor.get("is_primary", False))
    finally:
        screen.close()
    source = ScreenSource()
    try:
        frame = source.read()
    finally:
        source.close()

    assert source.monitor == primary
    assert frame is not None
    assert (frame.width, frame.height) == (monitors[primary]["width"], monitors[primary]["height"])
