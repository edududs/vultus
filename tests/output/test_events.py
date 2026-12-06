"""EVT-02, EVT-03: one frame's analysis as a versioned record of numbers and labels only."""

import json
from typing import cast

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from vultus.output.domain import EVENTS_SCHEMA, event_record
from vultus.shared.domain import (
    BoundingBox,
    Expression,
    ExpressionReading,
    FaceObservation,
    PersonObservation,
    SceneAnalysis,
)


@st.composite
def boxes(draw: st.DrawFn) -> BoundingBox:
    x1, y1 = draw(st.floats(0, 2000)), draw(st.floats(0, 2000))
    return BoundingBox(x1, y1, x1 + draw(st.floats(1, 500)), y1 + draw(st.floats(1, 500)))


readings = st.builds(ExpressionReading, st.sampled_from(Expression), st.floats(0, 1))
landmarks = st.none() | st.just(np.ones((478, 2), dtype=np.float32))
faces = st.none() | st.builds(FaceObservation, boxes(), st.none() | readings, landmarks)


@st.composite
def scenes(draw: st.DrawFn) -> SceneAnalysis:
    ids = draw(st.lists(st.integers(1, 10_000), unique=True, max_size=4))
    people = tuple(PersonObservation(i, draw(boxes()), draw(faces)) for i in ids)
    return SceneAnalysis(draw(st.integers(0, 10**7)), draw(st.floats(0, 1e6)), people)


def as_dict(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return cast("dict[str, object]", value)


def as_list(value: object) -> list[object]:
    assert isinstance(value, list)
    return cast("list[object]", value)


def as_float(value: object) -> float:
    assert isinstance(value, float)
    return value


def only_json_values(value: object) -> bool:
    """EVT-03: ints, floats, strings, null, and lists/objects of those; nothing else (no arrays, no bytes)."""
    if value is None or isinstance(value, (int, float, str)):
        return not isinstance(value, bool)
    if isinstance(value, list):
        return all(only_json_values(item) for item in cast("list[object]", value))
    if isinstance(value, dict):
        items = cast("dict[object, object]", value).items()
        return all(isinstance(key, str) and only_json_values(item) for key, item in items)
    return False


def floats(value: object) -> list[float]:
    return [as_float(item) for item in as_list(value)]


def box_list(box: BoundingBox) -> list[float]:
    return [box.x1, box.y1, box.x2, box.y2]


@given(scenes())
def test_a_record_has_exactly_the_schema_keys_and_round_trips_the_analysis(scene: SceneAnalysis) -> None:
    """EVT-02: keys, scene order, values within the stated rounding."""
    record = event_record(scene)

    assert list(record) == ["schema", "frame_index", "timestamp", "people"]
    assert record["schema"] == EVENTS_SCHEMA == "vultus.events/1"
    assert record["frame_index"] == scene.frame_index
    assert abs(as_float(record["timestamp"]) - scene.timestamp) <= 5e-4
    people = as_list(record["people"])
    assert len(people) == len(scene.people)
    for item, person in zip(people, scene.people, strict=True):
        line = as_dict(item)
        assert list(line) == ["track_id", "box", "face"]
        assert line["track_id"] == person.track_id
        np.testing.assert_allclose(floats(line["box"]), box_list(person.box), atol=5e-3)
        if person.face is None:
            assert line["face"] is None
            continue
        face = as_dict(line["face"])
        assert list(face) == ["box", "expression", "confidence"]
        np.testing.assert_allclose(floats(face["box"]), box_list(person.face.box), atol=5e-3)
        reading = person.face.expression
        if reading is None:
            assert (face["expression"], face["confidence"]) == (None, None)
        else:
            assert face["expression"] == reading.expression.value
            assert abs(as_float(face["confidence"]) - reading.confidence) <= 5e-5


@given(scenes())
def test_a_record_holds_numbers_and_labels_only(scene: SceneAnalysis) -> None:
    """EVT-03 (NFR-04): landmarks and images never reach the timeline; the record is valid strict JSON."""
    record = event_record(scene)

    assert only_json_values(record)
    json.dumps(record, allow_nan=False)


def test_a_record_reads_as_the_documented_example() -> None:
    """EVT-02 rounding: timestamp to 1e-3, boxes to 1e-2, confidence to 1e-4."""
    face = FaceObservation(
        BoundingBox(110.004, 70, 140, 100.996),
        ExpressionReading(Expression.HAPPY, 0.871249),
        np.ones((2, 2), np.float32),
    )
    scene = SceneAnalysis(
        12,
        0.40049,
        (
            PersonObservation(3, BoundingBox(100, 60, 150, 110), face),
            PersonObservation(5, BoundingBox(1, 2, 3, 4), None),
        ),
    )

    assert json.dumps(event_record(scene), separators=(",", ":")) == (
        '{"schema":"vultus.events/1","frame_index":12,"timestamp":0.4,"people":['
        '{"track_id":3,"box":[100.0,60.0,150.0,110.0],'
        '"face":{"box":[110.0,70.0,140.0,101.0],"expression":"happy","confidence":0.8712}},'
        '{"track_id":5,"box":[1.0,2.0,3.0,4.0],"face":null}]}'
    )


def test_a_face_without_a_reading_has_null_expression_and_confidence() -> None:
    scene = SceneAnalysis(
        0,
        0.0,
        (PersonObservation(1, BoundingBox(0, 0, 9, 9), FaceObservation(BoundingBox(1, 1, 5, 5), None)),),
    )

    assert event_record(scene)["people"] == [
        {
            "track_id": 1,
            "box": [0.0, 0.0, 9.0, 9.0],
            "face": {"box": [1.0, 1.0, 5.0, 5.0], "expression": None, "confidence": None},
        }
    ]
