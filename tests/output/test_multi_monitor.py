"""EXC-04: on every physical monitor, the excluded window is missing from that monitor's capture, whether it
was placed there or dragged there from another monitor. A window that is not excluded is the control: it shows
in the same grabbed area, which proves the test looks at the right pixels."""

from typing import TypedDict

import cv2
import mss
import numpy as np
import pytest

from tests.output.test_frame_sink_contract import nobody_in
from vultus.capture.adapters.hardware.screen import ScreenSource
from vultus.output.adapters.hardware.window import LiveWindow
from vultus.shared.domain import Frame

pytestmark = pytest.mark.heavy

MAGENTA = (255, 0, 255)


class Area(TypedDict):
    left: int
    top: int
    width: int
    height: int


def physical_monitors() -> dict[int, Area]:
    screen = mss.MSS()
    try:
        return {
            number: Area(left=m["left"], top=m["top"], width=m["width"], height=m["height"])
            for number, m in enumerate(screen.monitors)
            if number
        }
    finally:
        screen.close()


MONITORS = physical_monitors()
PAIRS = [(here, there) for here in MONITORS for there in MONITORS if here != there]


def magenta_frame() -> Frame:
    return Frame(0, 0.0, np.full((300, 400, 3), MAGENTA, dtype=np.uint8))


def move_onto(title: str, area: Area) -> None:
    cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
    cv2.moveWindow(title, area["left"] + 200, area["top"] + 200)
    for _ in range(25):
        cv2.waitKey(10)


def magenta_share_of_window_in(source: ScreenSource, title: str, area: Area) -> float:
    """How much of the window's middle is magenta in the next frame of `source` (which captures `area`)."""
    x, y, width, height = cv2.getWindowImageRect(title)
    left, top = x - area["left"], y - area["top"]
    frame = source.read()
    assert frame is not None
    middle = frame.image[top + height // 4 : top + 3 * height // 4, left + width // 4 : left + 3 * width // 4]
    assert middle.size > 0, "the window is not on the captured monitor"
    return float(np.all(np.abs(middle.astype(int) - MAGENTA) < 40, axis=-1).mean())


def share_seen(captured: int, exclude: bool, *, opened_on: int | None = None) -> float:  # noqa: FBT001
    source = ScreenSource(captured)  # as `vlts run`: the capture (DPI awareness) exists before the window
    title = f"Vultus monitor {captured} {exclude} {opened_on}"
    window = LiveWindow(title=title, exclude_from_capture=exclude)
    try:
        window.show(magenta_frame(), nobody_in(magenta_frame()))
        if opened_on is not None:
            move_onto(title, MONITORS[opened_on])
        move_onto(title, MONITORS[captured])
        return magenta_share_of_window_in(source, title, MONITORS[captured])
    finally:
        window.close()
        source.close()


@pytest.mark.parametrize("captured", list(MONITORS))
def test_an_excluded_window_on_the_captured_monitor_is_not_captured(captured: int) -> None:
    assert share_seen(captured, exclude=False) > 0.9  # control: these are the window's pixels
    assert share_seen(captured, exclude=True) < 0.1


@pytest.mark.parametrize(("captured", "opened_on"), PAIRS)
def test_a_window_dragged_onto_the_captured_monitor_stays_excluded(captured: int, opened_on: int) -> None:
    assert share_seen(captured, exclude=False, opened_on=opened_on) > 0.9
    assert share_seen(captured, exclude=True, opened_on=opened_on) < 0.1
