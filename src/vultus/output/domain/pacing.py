def display_delay(timestamp: float, first_timestamp: float, elapsed: float) -> float:
    """Seconds to wait before showing a frame so playback never runs ahead of the frames' own clock.

    `elapsed` is the wall-clock time since the first frame was shown. Late frames wait 0.
    """
    return max(0.0, (timestamp - first_timestamp) - elapsed)
