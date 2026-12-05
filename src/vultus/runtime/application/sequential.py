import time
from collections.abc import Callable, Sequence

from vultus.capture.application.ports import FrameSource
from vultus.output.application.ports import EventSink, FrameSink
from vultus.output.domain import SinkSignal
from vultus.runtime.domain import RunStats
from vultus.shared.domain import Frame, SceneAnalysis


class SequentialPipelineRunner:
    """One frame at a time, on the caller's thread (AD-007): read, analyse, deliver, then read again.

    Nothing is queued, so a live source is always asked for its newest frame (NFR-02).
    """

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock

    def run(
        self,
        source: FrameSource,
        analyze: Callable[[Frame], SceneAnalysis],
        *,
        frame_sinks: Sequence[FrameSink] = (),
        event_sinks: Sequence[EventSink] = (),
    ) -> RunStats:
        started = self._clock()
        frames = 0
        while (frame := source.read()) is not None:
            analysis = analyze(frame)
            frames += 1
            for event_sink in event_sinks:
                event_sink.emit(analysis)
            signals = [frame_sink.show(frame, analysis) for frame_sink in frame_sinks]
            if SinkSignal.STOP in signals:
                break
        return RunStats(frames, self._clock() - started)
