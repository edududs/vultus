"""Capture domain: frames are the shared kernel's `Frame`; this adds source errors and video timing."""

from .errors import SourceUnavailableError
from .monitors import default_monitor
from .timing import DEFAULT_VIDEO_FPS, video_timestamp

__all__ = ["DEFAULT_VIDEO_FPS", "SourceUnavailableError", "default_monitor", "video_timestamp"]
