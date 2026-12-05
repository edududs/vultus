"""RUN-01, RUN-02 and the M1 analysis (CLI-01): one frame at a time, nothing queued, nothing closed."""

from collections.abc import Callable

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from tests.fakes import ListFrameSource, RecordingEventSink, RecordingFrameSink
from tests.golden import golden_frame
from vultus.output.domain import SinkSignal
from vultus.runtime.application.analysis import empty_analysis
from vultus.runtime.application.sequential import SequentialPipelineRunner
from vultus.shared.domain import Frame, SceneAnalysis


def frames(n: int) -> list[Frame]:
    return [Frame(index, index / 30, golden_frame(index)) for index in range(n)]


class JournalingSource(ListFrameSource):
    def __init__(self, journal: list[str], items: list[Frame]) -> None:
        super().__init__(items)
        self._journal = journal

    def read(self) -> Frame | None:
        frame = super().read()
        self._journal.append(f"read {None if frame is None else frame.index}")
        return frame


class JournalingFrameSink(RecordingFrameSink):
    def __init__(self, journal: list[str], name: str, stop_after: int | None = None) -> None:
        super().__init__(stop_after)
        self._journal = journal
        self._name = name

    def show(self, frame: Frame, analysis: SceneAnalysis) -> SinkSignal:
        self._journal.append(f"{self._name} {frame.index}")
        return super().show(frame, analysis)


class JournalingEventSink(RecordingEventSink):
    def __init__(self, journal: list[str]) -> None:
        super().__init__()
        self._journal = journal

    def emit(self, analysis: SceneAnalysis) -> None:
        self._journal.append(f"emit {analysis.frame_index}")
        super().emit(analysis)


def journaling_analysis(journal: list[str]) -> Callable[[Frame], SceneAnalysis]:
    def analyze(frame: Frame) -> SceneAnalysis:
        journal.append(f"analyse {frame.index}")
        return empty_analysis(frame)

    return analyze


def test_each_frame_is_read_analysed_and_delivered_before_the_next_read() -> None:
    journal: list[str] = []
    source = JournalingSource(journal, frames(2))
    sinks = [JournalingFrameSink(journal, "window"), JournalingFrameSink(journal, "recorder")]

    SequentialPipelineRunner().run(
        source, journaling_analysis(journal), frame_sinks=sinks, event_sinks=[JournalingEventSink(journal)]
    )

    assert journal == [
        "read 0",
        "analyse 0",
        "emit 0",
        "window 0",
        "recorder 0",
        "read 1",
        "analyse 1",
        "emit 1",
        "window 1",
        "recorder 1",
        "read None",
    ]


def test_every_sink_gets_every_frame_with_its_own_analysis_in_order() -> None:
    analyses: dict[int, SceneAnalysis] = {}

    def analyze(frame: Frame) -> SceneAnalysis:
        analyses[frame.index] = empty_analysis(frame)
        return analyses[frame.index]

    window, events = RecordingFrameSink(), RecordingEventSink()
    played = frames(4)

    SequentialPipelineRunner().run(
        ListFrameSource(played), analyze, frame_sinks=[window], event_sinks=[events]
    )

    assert [(frame, analysis) for frame, analysis in window.shown] == [(f, analyses[f.index]) for f in played]
    assert events.emitted == [analyses[index] for index in range(4)]


def test_a_stop_ends_the_run_after_that_frame_without_reading_again() -> None:
    journal: list[str] = []
    stopper = JournalingFrameSink(journal, "stopper", stop_after=2)
    other = JournalingFrameSink(journal, "other")

    stats = SequentialPipelineRunner().run(
        JournalingSource(journal, frames(5)), empty_analysis, frame_sinks=[stopper, other]
    )

    assert stats.frames == 2
    assert [frame.index for frame, _ in other.shown] == [0, 1]
    assert [frame.index for frame, _ in stopper.shown] == [0, 1]
    assert journal[-1] == "other 1"
    assert "read 2" not in journal


def test_an_empty_source_runs_zero_frames() -> None:
    window = RecordingFrameSink()

    stats = SequentialPipelineRunner().run(ListFrameSource([]), empty_analysis, frame_sinks=[window])

    assert stats.frames == 0
    assert window.shown == []


def test_duration_is_the_clock_time_between_start_and_end() -> None:
    ticks = iter([10.0, 12.5])

    stats = SequentialPipelineRunner(clock=lambda: next(ticks)).run(
        ListFrameSource(frames(3)), empty_analysis
    )

    assert (stats.frames, stats.duration_s) == (3, 2.5)


def test_the_runner_closes_nothing() -> None:
    source, window, events = ListFrameSource(frames(2)), RecordingFrameSink(), RecordingEventSink()

    SequentialPipelineRunner().run(source, empty_analysis, frame_sinks=[window], event_sinks=[events])

    assert (source.closed, window.closed, events.closed) == (False, False, False)


@given(st.integers(min_value=0, max_value=10**6), st.floats(min_value=0.0, max_value=1e6))
def test_empty_analysis_sees_nobody_in_the_same_frame(index: int, timestamp: float) -> None:
    frame = Frame(index, timestamp, np.zeros((2, 2, 3), dtype=np.uint8))

    analysis = empty_analysis(frame)

    assert (analysis.frame_index, analysis.timestamp, analysis.people) == (index, timestamp, ())
