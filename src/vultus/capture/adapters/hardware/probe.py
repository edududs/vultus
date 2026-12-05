"""What `vlts doctor` reports about capture devices (FR-11)."""

from dataclasses import dataclass

import mss

from vultus.capture.adapters.hardware.webcam import WebcamSource
from vultus.capture.domain import SourceUnavailableError


@dataclass(frozen=True, slots=True)
class CameraInfo:
    index: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class MonitorInfo:
    number: int
    width: int
    height: int
    left: int
    top: int
    primary: bool


def openable_cameras(limit: int = 5) -> list[CameraInfo]:
    """Cameras `0, 1, ...` that open and deliver a frame, up to the first that does not (at most `limit`).

    Each is opened exactly as `vlts run` would, so the size is the one a run gets.
    """
    cameras: list[CameraInfo] = []
    for index in range(limit):
        try:
            source = WebcamSource(index)
        except SourceUnavailableError:
            break
        try:
            frame = source.read()
        finally:
            source.close()
        if frame is None:
            break
        cameras.append(CameraInfo(index, frame.width, frame.height))
    return cameras


def monitors() -> list[MonitorInfo]:
    """The physical monitors, numbered as `--monitor` takes them (from 1)."""
    screen = mss.MSS()
    try:
        return [
            MonitorInfo(
                number,
                monitor["width"],
                monitor["height"],
                monitor["left"],
                monitor["top"],
                primary=bool(monitor.get("is_primary", False)),
            )
            for number, monitor in enumerate(screen.monitors[1:], start=1)
        ]
    finally:
        screen.close()
