from vultus.shared.domain import InvalidValueError


class FpsMeter:
    """Frames per second, smoothed: an exponential moving average of the rate between consecutive ticks."""

    def __init__(self, alpha: float = 0.1) -> None:
        if not 0.0 < alpha <= 1.0:
            msg = f"alpha must be in (0, 1], got {alpha}"
            raise InvalidValueError(msg)
        self._alpha = alpha
        self._last_tick: float | None = None
        self._fps: float | None = None

    def tick(self, now: float) -> float | None:
        """Record a frame shown at `now` (seconds). `None` until two ticks are at least a moment apart."""
        if self._last_tick is None:
            self._last_tick = now
            return None
        interval = now - self._last_tick
        if interval <= 0:
            return self._fps
        self._last_tick = now
        rate = 1.0 / interval
        self._fps = rate if self._fps is None else self._fps + self._alpha * (rate - self._fps)
        return self._fps
