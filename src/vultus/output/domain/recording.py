import math
from pathlib import PurePath

RECORDING_FPS = 30.0

_SLOT_TOLERANCE = 1e-6
"""Absorbs float error in timestamps like `i / 30`, so `(29 / 30) * 30` lands in slot 29, not 28."""

_FOURCC_BY_SUFFIX = {".mp4": "mp4v", ".avi": "MJPG"}
"""Codecs the opencv-python wheel ships."""


def frames_due(timestamp: float, first_timestamp: float, fps: float, written: int) -> int:
    """How many times to write a frame so a constant-rate recording keeps real time.

    After it, the recording holds one frame per `1 / fps` slot from the first frame up to `timestamp`:
    gaps repeat the frame, and a frame whose slot is already written is skipped (0).
    """
    slots = math.floor((timestamp - first_timestamp) * fps + _SLOT_TOLERANCE) + 1
    return max(0, slots - written)


def fourcc_for(path: PurePath) -> str | None:
    """The codec for a recording at `path`, by its suffix; `None` when Vultus cannot write that format."""
    return _FOURCC_BY_SUFFIX.get(path.suffix.lower())
