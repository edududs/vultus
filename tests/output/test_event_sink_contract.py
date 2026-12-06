"""TST-01 for `EventSink` (EVT-01, EVT-04, EVT-06): the fake and the JSONL sink keep the same promises."""

import json
from pathlib import Path

import pytest

from tests.fakes import RecordingEventSink
from vultus.output.adapters.jsonl import JsonlEventSink
from vultus.output.application.ports import EventSink
from vultus.output.domain import EventsError, event_record
from vultus.shared.domain import (
    BoundingBox,
    Expression,
    ExpressionReading,
    FaceObservation,
    PersonObservation,
    SceneAnalysis,
)

PERSON = PersonObservation(
    4,
    BoundingBox(10, 10, 60, 120),
    FaceObservation(BoundingBox(20, 15, 40, 40), ExpressionReading(Expression.SURPRISE, 0.75)),
)
SCENES = [
    SceneAnalysis(0, 0.0, (PERSON,)),
    SceneAnalysis(1, 0.033, ()),  # nobody: still one line
    SceneAnalysis(2, 0.067, (PERSON, PersonObservation(9, BoundingBox(200, 0, 260, 90), None))),
]


class EventSinkContract:
    """Every analysis emitted is kept once, in order; `close` may be called twice."""

    @pytest.fixture
    def sink(self, tmp_path: Path) -> EventSink:
        raise NotImplementedError

    def records(self, sink: EventSink) -> list[object]:
        raise NotImplementedError

    def test_one_record_per_emit_in_order_including_empty_frames(self, sink: EventSink) -> None:
        for scene in SCENES:
            sink.emit(scene)
        sink.close()

        assert self.records(sink) == [event_record(scene) for scene in SCENES]

    def test_close_is_idempotent(self, sink: EventSink) -> None:
        sink.emit(SCENES[0])
        sink.close()
        sink.close()

        assert self.records(sink) == [event_record(SCENES[0])]


class TestRecordingEventSinkContract(EventSinkContract):
    @pytest.fixture
    def sink(self, tmp_path: Path) -> EventSink:
        del tmp_path
        return RecordingEventSink()

    def records(self, sink: EventSink) -> list[object]:
        assert isinstance(sink, RecordingEventSink)
        return [event_record(scene) for scene in sink.emitted]


def read_lines(path: Path) -> list[object]:
    return [json.loads(line) for line in path.read_bytes().decode("utf-8").split("\n") if line]


class TestJsonlEventSinkContract(EventSinkContract):
    @pytest.fixture
    def path(self, tmp_path: Path) -> Path:
        return tmp_path / "events.jsonl"

    @pytest.fixture
    def sink(self, path: Path) -> EventSink:
        return JsonlEventSink(path)

    def records(self, sink: EventSink) -> list[object]:
        assert isinstance(sink, JsonlEventSink)
        return read_lines(sink.path)

    def test_lines_are_utf8_json_objects_ending_in_a_newline(self, sink: EventSink, path: Path) -> None:
        """EVT-01: `\\n`-terminated, no `\\r`, one object per line."""
        for scene in SCENES:
            sink.emit(scene)
        sink.close()

        content = path.read_bytes()
        assert content.endswith(b"\n")
        assert b"\r" not in content
        assert content.count(b"\n") == len(SCENES)

    def test_each_line_is_on_disk_when_emit_returns(self, sink: EventSink, path: Path) -> None:
        """EVT-04: an interrupted run keeps every frame written so far."""
        sink.emit(SCENES[0])
        sink.emit(SCENES[1])

        assert read_lines(path) == [event_record(SCENES[0]), event_record(SCENES[1])]
        sink.close()

    def test_an_existing_file_is_replaced(self, path: Path) -> None:
        """EVT-05: like `--record`, an existing file is overwritten."""
        path.write_text('{"old": true}\n' * 5, encoding="utf-8")

        sink = JsonlEventSink(path)
        sink.emit(SCENES[1])
        sink.close()

        assert read_lines(path) == [event_record(SCENES[1])]


def test_a_path_that_cannot_be_written_is_an_events_error_naming_it(tmp_path: Path) -> None:
    """EVT-06: a directory cannot be opened as the timeline file."""
    with pytest.raises(EventsError) as caught:
        JsonlEventSink(tmp_path)

    assert str(caught.value).startswith(f"cannot write events to {tmp_path}: ")
