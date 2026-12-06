"""The guided take (COL-01..04): show the cue, find the owner's face, keep the faces worth keeping.

The loop only decides; the writer stores and the display draws. Deleting an unfinished take is the caller's
job (`TakeWriter.discard`), so a crash anywhere — here or in an adapter — is handled in one place.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from vultus.capture.application.ports import FrameSource
from vultus.face.application.ports import FaceDetector
from vultus.face.domain import Face, pixel_square, replicate_crop
from vultus.learning.application.ports import TakeWriter
from vultus.learning.domain import (
    CUE_HINTS,
    CollectPlan,
    KeptFace,
    Phase,
    PhaseKind,
    SparseSampler,
    TakeSummary,
    capture_hint,
    luma,
    thumbnail,
)
from vultus.output.application.ports import CueDisplay
from vultus.output.domain import Cue, SinkSignal
from vultus.shared.domain import Frame


class CollectOutcome(StrEnum):
    COMPLETED = "completed"
    STOPPED = "stopped"  # the user asked to stop
    SOURCE_ENDED = "source ended"  # the camera or file gave no more frames before the plan ended


@dataclass(frozen=True, slots=True)
class CollectionResult:
    outcome: CollectOutcome
    summary: TakeSummary


def largest(faces: Sequence[Face]) -> Face | None:
    """The face with the largest box; the first of equals; `None` for no face (COL-03)."""
    best: Face | None = None
    for face in faces:
        if best is None or face.box.area > best.box.area:
            best = face
    return best


class GuidedCollection:
    """Runs one take's plan over a frame source, by frame timestamps (seconds since the first frame)."""

    def __init__(  # noqa: PLR0913 - one collaborator per port, all keyword-only
        self,
        *,
        source: FrameSource,
        detector: FaceDetector,
        writer: TakeWriter,
        display: CueDisplay,
        plan: CollectPlan,
        sampler: SparseSampler,
    ) -> None:
        self._source = source
        self._detector = detector
        self._writer = writer
        self._display = display
        self._plan = plan
        self._sampler = sampler
        self._resolution: tuple[int, int] | None = None
        self._frames_seen = 0
        self._several = 0

    def run(self) -> CollectionResult:
        first: float | None = None
        while (frame := self._source.read()) is not None:
            if first is None:
                first, self._resolution = frame.timestamp, (frame.width, frame.height)
            elapsed = frame.timestamp - first
            phase = self._plan.phase_at(elapsed)
            if phase.kind is PhaseKind.DONE:
                return self._result(CollectOutcome.COMPLETED)
            if self._step(frame, elapsed, phase) is SinkSignal.STOP:
                return self._result(CollectOutcome.STOPPED)
        return self._result(CollectOutcome.SOURCE_ENDED)

    def _step(self, frame: Frame, elapsed: float, phase: Phase) -> SinkSignal:
        self._frames_seen += 1
        faces = self._detector.detect(frame)
        self._several += len(faces) > 1
        face = largest(faces)
        kept_now = False
        if phase.kind is PhaseKind.CAPTURE and phase.expression is not None and face is not None:
            pixels = replicate_crop(frame.image, pixel_square(face.box))
            if self._sampler.offer(elapsed, thumbnail(luma(pixels))):
                kept = KeptFace(
                    phase.expression, elapsed - phase.started, face.box, face.score, face.keypoints
                )
                self._writer.add(frame, kept)
                kept_now = True
        return self._display.show(frame, self._cue(phase, elapsed, face, kept_now=kept_now))

    def _cue(self, phase: Phase, elapsed: float, face: Face | None, *, kept_now: bool) -> Cue:
        expressions = self._plan.settings.expressions
        expression = phase.expression
        if expression is None:
            title, hint, kept, step = "get ready", "face the camera", 0, 0
        else:
            title = expression.value.upper()
            hint = CUE_HINTS[expression] if phase.kind is PhaseKind.CUE else capture_hint(expression)
            kept, step = self._writer.kept(expression), expressions.index(expression) + 1
        length = phase.ends - phase.started
        return Cue(
            phase=phase.kind.value,
            title=title,
            hint=hint,
            seconds_left=phase.left(elapsed),
            progress=min(1.0, (elapsed - phase.started) / length),
            kept=kept,
            step=(step, len(expressions)),
            face=face.box if face is not None else None,
            kept_now=kept_now,
        )

    def _result(self, outcome: CollectOutcome) -> CollectionResult:
        summary = TakeSummary(
            plan=self._plan.settings,
            sampler=self._sampler.settings,
            resolution=self._resolution,
            frames_seen=self._frames_seen,
            frames_with_several_faces=self._several,
        )
        return CollectionResult(outcome, summary)
