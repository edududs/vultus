from typing import Protocol

from vultus.output.domain import Cue, SinkSignal
from vultus.shared.domain import Frame, SceneAnalysis


class FrameSink(Protocol):
    """Where annotated frames go: a live window or a recorded video."""

    def show(self, frame: Frame, analysis: SceneAnalysis) -> SinkSignal:
        """Render or record `frame` annotated with `analysis` (both of the same frame).

        Returns `STOP` when the user asked to stop (e.g. closed the window), `CONTINUE` otherwise.
        """
        ...

    def close(self) -> None:
        """Release the window or finish the file. Idempotent."""
        ...


class EventSink(Protocol):
    """Where the analysis timeline goes, e.g. a JSONL file."""

    def emit(self, analysis: SceneAnalysis) -> None:
        """Record one frame's analysis, in the order received."""
        ...

    def close(self) -> None:
        """Flush and release the destination. Idempotent."""
        ...


class CueDisplay(Protocol):
    """The guided-collection window: the live image with the cue of the moment (COL-01)."""

    def show(self, frame: Frame, cue: Cue) -> SinkSignal:
        """Show `frame` with `cue`; `STOP` when the user asked to stop (`q`, Esc, window closed)."""
        ...

    def close(self) -> None:
        """Release the window. Idempotent."""
        ...
