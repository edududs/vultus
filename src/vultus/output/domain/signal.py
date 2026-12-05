from enum import Enum, auto


class SinkSignal(Enum):
    """What a frame sink tells the runner after showing a frame."""

    CONTINUE = auto()
    STOP = auto()  # e.g. the user closed the window
