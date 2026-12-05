"""TST-02: one contract run against the fake and every real `FrameSink`."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.fakes import RecordingFrameSink
from tests.golden import golden_frame
from vultus.output.adapters.video import VideoFileSink
from vultus.output.application.ports import FrameSink
from vultus.output.domain import SinkSignal
from vultus.shared.domain import (
    BoundingBox,
    Expression,
    ExpressionReading,
    FaceObservation,
    Frame,
    PersonObservation,
    SceneAnalysis,
)


def golden_frames(count: int = 5) -> list[Frame]:
    return [Frame(index, index / 30, golden_frame(index)) for index in range(count)]


def someone_in(frame: Frame) -> SceneAnalysis:
    """One person with a face showing an expression: everything `SceneAnalysis` can hold."""
    face = FaceObservation(BoundingBox(60, 30, 100, 70), ExpressionReading(Expression.HAPPY, 0.87))
    person = PersonObservation(1, BoundingBox(40, 20, 120, 110), face)
    return SceneAnalysis(frame.index, frame.timestamp, (person,))


def nobody_in(frame: Frame) -> SceneAnalysis:
    return SceneAnalysis(frame.index, frame.timestamp, ())


class FrameSinkContract:
    @pytest.fixture
    def sink(self) -> Iterator[FrameSink]:
        raise NotImplementedError

    def test_show_answers_with_a_sink_signal(self, sink: FrameSink) -> None:
        signals = [
            sink.show(frame, someone_in(frame) if frame.index % 2 else nobody_in(frame))
            for frame in golden_frames()
        ]

        assert all(isinstance(signal, SinkSignal) for signal in signals)

    def test_close_is_idempotent(self, sink: FrameSink) -> None:
        frame = golden_frames(1)[0]
        sink.show(frame, nobody_in(frame))

        sink.close()
        sink.close()


class TestRecordingFrameSinkContract(FrameSinkContract):
    @pytest.fixture
    def sink(self) -> Iterator[FrameSink]:
        sink = RecordingFrameSink()
        yield sink
        sink.close()


class TestVideoFileSinkContract(FrameSinkContract):
    @pytest.fixture
    def sink(self, tmp_path: Path) -> Iterator[FrameSink]:
        sink = VideoFileSink(tmp_path / "contract.mp4")
        yield sink
        sink.close()
