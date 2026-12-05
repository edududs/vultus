"""Hand-written, fully typed fakes: one per port (AD-010). No mocks."""

from collections.abc import Mapping, Sequence

import numpy as np

from vultus.face.domain import ExpressionPrediction, Face, FaceLandmarks
from vultus.learning.domain import LabelledSample
from vultus.output.domain import SinkSignal
from vultus.shared.domain import Expression, Frame, SceneAnalysis
from vultus.tracking.domain import Detection, Track


class ListFrameSource:
    """Plays back the given frames, then is exhausted."""

    def __init__(self, frames: Sequence[Frame]) -> None:
        self._frames = list(frames)
        self._next = 0
        self.closed = False

    def read(self) -> Frame | None:
        if self.closed or self._next >= len(self._frames):
            return None
        frame = self._frames[self._next]
        self._next += 1
        return frame

    def close(self) -> None:
        self.closed = True


class RecordingFrameSink:
    """Remembers every frame shown; asks to stop once it has shown `stop_after` frames."""

    def __init__(self, stop_after: int | None = None) -> None:
        self.shown: list[tuple[Frame, SceneAnalysis]] = []
        self.closed = False
        self._stop_after = stop_after

    def show(self, frame: Frame, analysis: SceneAnalysis) -> SinkSignal:
        self.shown.append((frame, analysis))
        return SinkSignal.STOP if len(self.shown) == self._stop_after else SinkSignal.CONTINUE

    def close(self) -> None:
        self.closed = True


class RecordingEventSink:
    """Remembers every analysis emitted."""

    def __init__(self) -> None:
        self.emitted: list[SceneAnalysis] = []
        self.closed = False

    def emit(self, analysis: SceneAnalysis) -> None:
        self.emitted.append(analysis)

    def close(self) -> None:
        self.closed = True


class ScriptedPersonDetector:
    """Returns the detections scripted for each frame index; none for the others."""

    def __init__(self, by_frame: Mapping[int, Sequence[Detection]]) -> None:
        self._by_frame = by_frame

    def detect(self, frame: Frame) -> Sequence[Detection]:
        return self._by_frame.get(frame.index, ())


class SequentialTracker:
    """Numbers this step's detections 1..n, in order. Enough for wiring, not a real tracker."""

    def update(self, detections: Sequence[Detection], timestamp: float) -> Sequence[Track]:
        del timestamp
        return [Track(number, d.box, d.score) for number, d in enumerate(detections, start=1)]


class ScriptedFaceDetector:
    """Returns the faces scripted for each frame index; none for the others."""

    def __init__(self, by_frame: Mapping[int, Sequence[Face]]) -> None:
        self._by_frame = by_frame

    def detect(self, frame: Frame) -> Sequence[Face]:
        return self._by_frame.get(frame.index, ())


class FixedFaceLandmarker:
    """Returns the same landmarks (or `None`) for every face."""

    def __init__(self, landmarks: FaceLandmarks | None) -> None:
        self._landmarks = landmarks

    def landmarks(self, frame: Frame, face: Face) -> FaceLandmarks | None:
        del frame, face
        return self._landmarks


class ConstantExpressionClassifier:
    """Reads the same expression, with full confidence, on every face."""

    def __init__(self, expression: Expression) -> None:
        scores = np.zeros(len(Expression), dtype=np.float32)
        scores[tuple(Expression).index(expression)] = 1.0
        self._prediction = ExpressionPrediction(scores)

    def classify(self, frame: Frame, faces: Sequence[Face]) -> Sequence[ExpressionPrediction]:
        del frame
        return [self._prediction for _ in faces]


class InMemoryLabelledDataset:
    """A dataset over a list of samples."""

    def __init__(self, samples: Sequence[LabelledSample]) -> None:
        self._samples = list(samples)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> LabelledSample:
        if not 0 <= index < len(self._samples):
            msg = f"index {index} outside [0, {len(self._samples)})"
            raise IndexError(msg)
        return self._samples[index]

    @property
    def classes(self) -> tuple[Expression, ...]:
        return tuple(Expression)


class RecordingWindow:
    """Stands in for the live window: remembers how it was built and how often it was held; shows nothing."""

    built: list[dict[str, bool]] = []  # noqa: RUF012 - class-wide registry, reset per test
    holds = 0

    def __init__(self, *, exclude_from_capture: bool, paced: bool) -> None:
        RecordingWindow.built.append({"exclude_from_capture": exclude_from_capture, "paced": paced})

    @classmethod
    def reset(cls) -> None:
        cls.built = []
        cls.holds = 0

    def show(self, frame: Frame, analysis: SceneAnalysis) -> SinkSignal:
        del frame, analysis
        return SinkSignal.CONTINUE

    def hold(self) -> None:
        RecordingWindow.holds += 1

    def close(self) -> None: ...
