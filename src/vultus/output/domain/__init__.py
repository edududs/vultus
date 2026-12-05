"""Output domain: sink signals and the rules behind drawing, pacing and recording frames."""

from .annotation import PALETTE, Colour, expression_label, fps_label, person_label, track_colour
from .errors import RecordingError
from .fps import FpsMeter
from .keys import signal_for_key
from .layout import fit_within
from .pacing import display_delay
from .recording import RECORDING_FPS, fourcc_for, frames_due
from .signal import SinkSignal

__all__ = [
    "PALETTE",
    "RECORDING_FPS",
    "Colour",
    "FpsMeter",
    "RecordingError",
    "SinkSignal",
    "display_delay",
    "expression_label",
    "fit_within",
    "fourcc_for",
    "fps_label",
    "frames_due",
    "person_label",
    "signal_for_key",
    "track_colour",
]
