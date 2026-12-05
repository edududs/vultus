import math

DEFAULT_VIDEO_FPS = 30.0
"""Assumed when a video container does not declare a usable frame rate."""


def video_timestamp(index: int, nominal_fps: float) -> float:
    """Seconds from the start of a video to its frame `index`, at the container's nominal frame rate.

    A missing, non-finite or non-positive rate falls back to `DEFAULT_VIDEO_FPS`.
    """
    fps = nominal_fps if math.isfinite(nominal_fps) and nominal_fps > 0 else DEFAULT_VIDEO_FPS
    return index / fps
