"""Capture domain: frames are the shared kernel's `Frame`; this adds source errors and video timing."""

from .errors import SourceUnavailableError
from .timing import DEFAULT_VIDEO_FPS, video_timestamp

__all__ = ["DEFAULT_VIDEO_FPS", "SourceUnavailableError", "video_timestamp"]
