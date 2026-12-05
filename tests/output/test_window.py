"""OUT-01, OUT-02, OUT-04, EXC-01..03, TST-02 (heavy part): the live window needs a display."""

import ctypes
import logging
import time
from collections.abc import Iterator
from itertools import count

import cv2
import mss
import numpy as np
import pytest

from tests.output.test_frame_sink_contract import FrameSinkContract, golden_frames, nobody_in
from vultus.output.adapters.hardware import window as window_module
from vultus.output.adapters.hardware.capture_exclusion import (
    display_affinity,
    exclude_from_capture,
    find_own_window,
)
from vultus.output.adapters.hardware.window import LiveWindow
from vultus.output.application.ports import FrameSink
from vultus.output.domain import SinkSignal, track_colour
from vultus.shared.domain import BoundingBox, Frame, PersonObservation, SceneAnalysis

pytestmark = pytest.mark.heavy

MAGENTA = (255, 0, 255)
WM_CHAR = 0x0102


def magenta_frame(index: int = 0, timestamp: float = 0.0) -> Frame:
    return Frame(index, timestamp, np.full((300, 400, 3), MAGENTA, dtype=np.uint8))


def press(title: str, key: str) -> None:
    hwnd = find_own_window(title)
    assert hwnd is not None
    ctypes.WinDLL("user32").PostMessageW(hwnd, WM_CHAR, ord(key), 0)


class TestLiveWindowContract(FrameSinkContract):
    @pytest.fixture
    def sink(self) -> Iterator[FrameSink]:
        window = LiveWindow(title="Vultus contract")
        yield window
        window.close()


@pytest.mark.parametrize(("exclude", "affinity"), [(True, 0x11), (False, 0x00)])  # spec EXC-01 literals
def test_affinity_is_set_only_when_asked(exclude: bool, affinity: int) -> None:  # noqa: FBT001
    title = f"Vultus affinity {exclude}"
    window = LiveWindow(title=title, exclude_from_capture=exclude)
    try:
        window.show(magenta_frame(), nobody_in(magenta_frame()))

        assert display_affinity(title) == affinity
    finally:
        window.close()


@pytest.mark.parametrize("exclude", [True, False])
def test_an_excluded_window_is_missing_from_a_screen_grab(exclude: bool) -> None:  # noqa: FBT001
    screen = mss.MSS()  # DPI-aware before the window exists, so both agree on pixel coordinates
    title = f"Vultus grab {exclude}"
    window = LiveWindow(title=title, exclude_from_capture=exclude)
    try:
        window.show(magenta_frame(), nobody_in(magenta_frame()))
        cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
        cv2.moveWindow(title, 100, 100)
        for _ in range(20):
            cv2.waitKey(10)
        x, y, width, height = cv2.getWindowImageRect(title)
        shot = screen.grab(
            {"left": x + width // 4, "top": y + height // 4, "width": width // 2, "height": height // 2}
        )
        grabbed = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)[..., :3]
        magenta_share = float(np.all(np.abs(grabbed.astype(int) - MAGENTA) < 40, axis=-1).mean())
    finally:
        window.close()
        screen.close()

    if exclude:
        assert magenta_share < 0.1
    else:
        assert magenta_share > 0.9


def test_exclusion_reports_a_missing_window_instead_of_raising() -> None:
    assert (
        exclude_from_capture("no Vultus window has this title")
        == "window 'no Vultus window has this title' not found"
    )


def test_a_paced_window_holds_a_frame_until_it_is_due() -> None:
    window = LiveWindow(title="Vultus paced", paced=True)
    try:
        window.show(magenta_frame(0, 0.0), nobody_in(magenta_frame(0, 0.0)))
        started = time.perf_counter()
        window.show(magenta_frame(1, 0.2), nobody_in(magenta_frame(1, 0.2)))
        waited = time.perf_counter() - started
    finally:
        window.close()

    assert waited >= 0.18


def test_a_live_window_never_waits_for_timestamps() -> None:
    window = LiveWindow(title="Vultus live")
    try:
        window.show(magenta_frame(0, 0.0), nobody_in(magenta_frame(0, 0.0)))
        started = time.perf_counter()
        window.show(magenta_frame(1, 5.0), nobody_in(magenta_frame(1, 5.0)))
        waited = time.perf_counter() - started
    finally:
        window.close()

    assert waited < 1.0


@pytest.mark.parametrize("key", ["q", "Q", "\x1b"])
def test_a_stop_key_stops(key: str) -> None:
    title = "Vultus keys"
    window = LiveWindow(title=title)
    frames = golden_frames(2)
    try:
        assert window.show(frames[0], nobody_in(frames[0])) is SinkSignal.CONTINUE
        press(title, key)
        assert window.show(frames[1], nobody_in(frames[1])) is SinkSignal.STOP
    finally:
        window.close()


def test_closing_the_window_stops() -> None:
    title = "Vultus closed"
    window = LiveWindow(title=title)
    frames = golden_frames(2)
    try:
        window.show(frames[0], nobody_in(frames[0]))
        cv2.destroyWindow(title)  # what the close button does
        cv2.waitKey(1)

        assert window.show(frames[1], nobody_in(frames[1])) is SinkSignal.STOP
    finally:
        window.close()


def test_hold_returns_when_the_user_quits() -> None:
    title = "Vultus hold"
    window = LiveWindow(title=title)
    frame = golden_frames(1)[0]
    try:
        window.show(frame, nobody_in(frame))
        press(title, "q")
        window.hold()
    finally:
        window.close()


def test_hold_returns_at_once_when_the_user_already_quit() -> None:
    title = "Vultus quit early"
    window = LiveWindow(title=title)
    frames = golden_frames(2)
    try:
        window.show(frames[0], nobody_in(frames[0]))
        press(title, "q")
        assert window.show(frames[1], nobody_in(frames[1])) is SinkSignal.STOP
        started = time.perf_counter()
        window.hold()
        held = time.perf_counter() - started
    finally:
        window.close()

    assert held < 0.5


def grab_window(screen: mss.MSS, title: str) -> np.ndarray:
    """What the screen shows inside the window's image area (BGR)."""
    cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
    cv2.moveWindow(title, 100, 100)
    for _ in range(20):
        cv2.waitKey(10)
    x, y, width, height = cv2.getWindowImageRect(title)
    shot = screen.grab({"left": x, "top": y, "width": width, "height": height})
    return np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)[..., :3]


def test_the_window_shows_the_annotations_and_the_fps_overlay() -> None:
    screen = mss.MSS()  # DPI-aware before the window exists
    title = "Vultus overlay"
    window = LiveWindow(title=title)
    frame = Frame(0, 0.0, np.zeros((300, 400, 3), dtype=np.uint8))
    person = PersonObservation(1, BoundingBox(50, 80, 350, 280), None)
    try:
        window.show(frame, SceneAnalysis(0, 0.0, (person,)))
        shown = grab_window(screen, title).astype(int)
    finally:
        window.close()
        screen.close()

    assert shown.shape[:2] == (300, 400)
    overlay = shown[0:30, 0:100]
    assert np.all(overlay > 200, axis=-1).sum() > 20  # white "FPS --" text on the black frame
    box_edge = shown[80, 100:300]
    assert np.all(np.abs(box_edge - track_colour(1)) < 40, axis=-1).mean() > 0.9  # top edge of the person box


def test_a_failed_exclusion_logs_one_warning_and_the_window_keeps_running(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def unavailable(title: str) -> str:
        del title
        return "not Windows"

    monkeypatch.setattr(window_module, "exclude_from_capture", unavailable)
    window = LiveWindow(title="Vultus warning", exclude_from_capture=True)
    frames = golden_frames(2)
    try:
        with caplog.at_level(logging.WARNING, logger=window_module.__name__):
            signals = [window.show(frame, nobody_in(frame)) for frame in frames]
    finally:
        window.close()

    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "not Windows" in warnings[0].getMessage()
    assert signals == [SinkSignal.CONTINUE, SinkSignal.CONTINUE]


def test_the_fps_overlay_shows_the_measured_rate() -> None:
    screen = mss.MSS()
    title = "Vultus rate"
    ticks = count(0.0, 0.1)  # every clock reading is 100 ms after the previous one
    window = LiveWindow(title=title, clock=lambda: next(ticks))
    frame = Frame(0, 0.0, np.zeros((300, 400, 3), dtype=np.uint8))
    try:
        window.show(frame, nobody_in(frame))
        before = grab_window(screen, title)[0:30, 0:100].copy()  # "FPS --"
        window.show(frame, nobody_in(frame))
        after = grab_window(screen, title)[0:30, 0:100]  # "FPS 10.0"
    finally:
        window.close()
        screen.close()

    assert np.abs(after.astype(int) - before.astype(int)).sum(axis=-1).astype(bool).sum() > 20


def test_a_frame_of_all_monitors_opens_a_window_scaled_down_to_fit() -> None:
    title = "Vultus all monitors"
    window = LiveWindow(title=title)
    wide = Frame(0, 0.0, np.zeros((1080, 3840, 3), dtype=np.uint8))  # --monitor 0 on two 1920x1080 screens
    try:
        window.show(wide, nobody_in(wide))
        for _ in range(10):
            cv2.waitKey(10)
        _, _, width, height = cv2.getWindowImageRect(title)
    finally:
        window.close()

    assert abs(width - 1280) <= 2
    assert abs(height - 360) <= 2
