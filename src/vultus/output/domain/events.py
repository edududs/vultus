"""The event timeline record (FR-09, EVT-02/03): one JSON object per analysed frame, numbers and labels only.

Schema `vultus.events/1` (AD-012 convention 4): any change to a key or its meaning bumps the version.
`expression` and `confidence` are the smoothed reading the screen shows.
"""

from vultus.shared.domain import BoundingBox, FaceObservation, PersonObservation, SceneAnalysis

EVENTS_SCHEMA = "vultus.events/1"
TIMESTAMP_DECIMALS = 3
BOX_DECIMALS = 2
CONFIDENCE_DECIMALS = 4

type Record = dict[str, object]


def event_record(analysis: SceneAnalysis) -> Record:
    """The JSON-ready line for one frame: plain ints, floats, strings, `None`, lists and dicts."""
    return {
        "schema": EVENTS_SCHEMA,
        "frame_index": analysis.frame_index,
        "timestamp": round(analysis.timestamp, TIMESTAMP_DECIMALS),
        "people": [_person(person) for person in analysis.people],
    }


def _person(person: PersonObservation) -> Record:
    return {
        "track_id": person.track_id,
        "box": _box(person.box),
        "face": None if person.face is None else _face(person.face),
    }


def _face(face: FaceObservation) -> Record:
    reading = face.expression
    return {
        "box": _box(face.box),
        "expression": None if reading is None else reading.expression.value,
        "confidence": None if reading is None else round(reading.confidence, CONFIDENCE_DECIMALS),
    }


def _box(box: BoundingBox) -> list[float]:
    return [round(float(value), BOX_DECIMALS) for value in (box.x1, box.y1, box.x2, box.y2)]
