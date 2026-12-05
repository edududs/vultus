from collections.abc import Callable, Sequence
from typing import Protocol

from vultus.capture.application.ports import FrameSource
from vultus.output.application.ports import EventSink, FrameSink
from vultus.runtime.domain import RunStats
from vultus.shared.domain import Frame, SceneAnalysis


class PipelineRunner(Protocol):
    """Drives frames from a source through the analysis to the sinks."""

    def run(
        self,
        source: FrameSource,
        analyze: Callable[[Frame], SceneAnalysis],
        *,
        frame_sinks: Sequence[FrameSink] = (),
        event_sinks: Sequence[EventSink] = (),
    ) -> RunStats:
        """Read, analyse and deliver frames until `source` is exhausted or a frame sink returns `STOP`.

        Every sink receives every analysed frame, in order. The runner never closes `source` or the
        sinks: whoever opened them closes them.
        """
        ...
