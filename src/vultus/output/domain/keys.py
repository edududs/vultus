from .signal import SinkSignal

_ESC = 27
_STOP_KEYS = frozenset({ord("q"), ord("Q"), _ESC})
_KEY_MASK = 0xFF
"""Key codes may carry modifier bits above the low byte."""


def signal_for_key(key: int) -> SinkSignal:
    """What a key pressed in the window asks for; `-1` means no key."""
    return SinkSignal.STOP if (key & _KEY_MASK) in _STOP_KEYS else SinkSignal.CONTINUE
