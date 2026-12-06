"""Output domain: sink signals, the event record and the rules behind drawing, pacing and recording frames."""

from .annotation import PALETTE, Colour, expression_label, fps_label, person_label, track_colour
from .cue import Cue, cue_lines, mirror_box
from .errors import EventsError, RecordingError
from .events import EVENTS_SCHEMA, event_record
from .fps import FpsMeter
from .keys import signal_for_key
from .layout import fit_within
from .pacing import display_delay
from .recording import RECORDING_FPS, fourcc_for, frames_due
from .signal import SinkSignal

__all__ = [
    "EVENTS_SCHEMA",
    "PALETTE",
    "RECORDING_FPS",
    "Colour",
    "Cue",
    "EventsError",
    "FpsMeter",
    "RecordingError",
    "SinkSignal",
    "cue_lines",
    "display_delay",
    "event_record",
    "expression_label",
    "fit_within",
    "fourcc_for",
    "fps_label",
    "frames_due",
    "mirror_box",
    "person_label",
    "signal_for_key",
    "track_colour",
]
