"""Hand-written, fully typed fakes: one per port (AD-010). No mocks."""

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vultus.face.domain import ExpressionPrediction, Face, FaceLandmarks
from vultus.learning.application.ports import LabelledDataset
from vultus.learning.domain import (
    CLASS_COUNT,
    EpochReport,
    ExpressionModelCard,
    KeptFace,
    LabelledArrays,
    LabelledSample,
    TakeMeta,
    TakeSummary,
    TrainingConfig,
    TrainingSummary,
)
from vultus.output.domain import Cue, SinkSignal
from vultus.shared.domain import (
    AssetStatus,
    BoundingBox,
    Expression,
    Frame,
    ModelAsset,
    ModelDownloadError,
    SceneAnalysis,
)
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


class BoxKeyedTracker:
    """The same box keeps its ID, a box never seen gets the next one, an ID is never reused (CON-01).
    Identical boxes in one step are told apart by their order. Enough for wiring and the Tracker contract;
    no motion."""

    def __init__(self) -> None:
        self._ids: dict[tuple[BoundingBox, int], int] = {}

    def update(self, detections: Sequence[Detection], timestamp: float) -> Sequence[Track]:
        del timestamp
        tracks: list[Track] = []
        seen: dict[BoundingBox, int] = {}
        for detection in detections:
            occurrence = seen[detection.box] = seen.get(detection.box, -1) + 1
            key = (detection.box, occurrence)
            track_id = self._ids.setdefault(key, len(self._ids) + 1)
            tracks.append(Track(track_id, detection.box, detection.score))
        return tracks


class RecordingTracker:
    """Numbers detections like `BoxKeyedTracker` and records the timestamp of each update."""

    def __init__(self) -> None:
        self.timestamps: list[float] = []
        self._tracker = BoxKeyedTracker()

    def update(self, detections: Sequence[Detection], timestamp: float) -> Sequence[Track]:
        self.timestamps.append(timestamp)
        return self._tracker.update(detections, timestamp)


class ScriptedFaceDetector:
    """Returns the faces scripted for each frame index; none for the others. Counts its calls."""

    def __init__(self, by_frame: Mapping[int, Sequence[Face]]) -> None:
        self._by_frame = by_frame
        self.calls = 0

    def detect(self, frame: Frame) -> Sequence[Face]:
        self.calls += 1
        return self._by_frame.get(frame.index, ())


class FixedFaceLandmarker:
    """Returns the same landmarks (or `None`) for every face; remembers the faces it was asked about."""

    def __init__(self, landmarks: FaceLandmarks | None) -> None:
        self._landmarks = landmarks
        self.faces: list[Face] = []

    def landmarks(self, frame: Frame, face: Face) -> FaceLandmarks | None:
        del frame
        self.faces.append(face)
        return self._landmarks


class ScriptedYuNetNet:
    """Stands in for `cv2.FaceDetectorYN`: returns the same raw rows (or `None`) for every image and remembers
    every input size set and every image shape it was given."""

    def __init__(self, rows: np.ndarray | None) -> None:
        self._rows = rows
        self.input_sizes: list[tuple[int, int]] = []
        self.shapes: list[tuple[int, ...]] = []
        self.images: list[NDArray[np.uint8]] = []

    def setInputSize(self, input_size: tuple[int, int], /) -> None:  # noqa: N802 - OpenCV's method name
        self.input_sizes.append(input_size)

    def detect(self, image: NDArray[np.uint8], /) -> tuple[int, NDArray[np.float32] | None]:
        self.shapes.append(image.shape)
        self.images.append(image.copy())
        return 1, None if self._rows is None else self._rows.astype(np.float32)


class ScriptedFitter:
    """Stands in for MediaPipe: fits the same normalised points (or nothing) to every crop; remembers each RGB
    crop it was given and how often it was closed."""

    def __init__(self, normalised: NDArray[np.float32] | None) -> None:
        self._normalised = normalised
        self.crops: list[NDArray[np.uint8]] = []
        self.closes = 0

    def fit(self, rgb: NDArray[np.uint8], /) -> NDArray[np.float32] | None:
        self.crops.append(rgb.copy())
        return self._normalised

    def close(self) -> None:
        self.closes += 1


class ConstantExpressionClassifier:
    """Reads the same expression, with full confidence, on every face."""

    def __init__(self, expression: Expression) -> None:
        scores = np.zeros(len(Expression), dtype=np.float32)
        scores[tuple(Expression).index(expression)] = 1.0
        self._prediction = ExpressionPrediction(scores)

    def classify(self, frame: Frame, faces: Sequence[Face]) -> Sequence[ExpressionPrediction]:
        del frame
        return [self._prediction for _ in faces]


def one_hot(expression: Expression) -> ExpressionPrediction:
    scores = np.zeros(len(Expression), dtype=np.float32)
    scores[tuple(Expression).index(expression)] = 1.0
    return ExpressionPrediction(scores)


class ScriptedExpressionClassifier:
    """Reads each face as the expression scripted for its box (neutral otherwise); keeps each call's faces.
    `extra` predictions are appended to each answer: a classifier that breaks its contract."""

    def __init__(self, by_box: Mapping[BoundingBox, Expression], *, extra: int = 0) -> None:
        self._by_box = by_box
        self._extra = extra
        self.calls: list[list[Face]] = []

    def classify(self, frame: Frame, faces: Sequence[Face]) -> Sequence[ExpressionPrediction]:
        del frame
        self.calls.append(list(faces))
        answer = [one_hot(self._by_box.get(face.box, Expression.NEUTRAL)) for face in faces]
        return answer + [one_hot(Expression.NEUTRAL)] * self._extra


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
    """Stands in for the live window: remembers how it was built, what it was shown and how often it was held;
    draws nothing."""

    built: list[dict[str, bool]] = []  # noqa: RUF012 - class-wide registry, reset per test
    shown: list[SceneAnalysis] = []  # noqa: RUF012 - class-wide registry, reset per test
    holds = 0

    def __init__(self, *, exclude_from_capture: bool, paced: bool) -> None:
        RecordingWindow.built.append({"exclude_from_capture": exclude_from_capture, "paced": paced})

    @classmethod
    def reset(cls) -> None:
        cls.built = []
        cls.shown = []
        cls.holds = 0

    def show(self, frame: Frame, analysis: SceneAnalysis) -> SinkSignal:
        del frame
        RecordingWindow.shown.append(analysis)
        return SinkSignal.CONTINUE

    def hold(self) -> None:
        RecordingWindow.holds += 1

    def close(self) -> None: ...


SHADE_STEP = 40
"""Shade-coded synthetic faces: an image of uniform shade `SHADE_STEP * c` belongs to class `c`."""


def shade_scores(images: np.ndarray) -> np.ndarray:
    """One-hot probabilities for the class whose shade is nearest each image's mean pixel."""
    means = images.reshape(len(images), -1).mean(axis=1)
    classes = np.clip(np.rint(means / SHADE_STEP), 0, CLASS_COUNT - 1).astype(np.intp)
    scores = np.zeros((len(images), CLASS_COUNT), dtype=np.float32)
    scores[np.arange(len(images)), classes] = 1.0
    return scores


class NearestShadeScorer:
    """Scores shade-coded faces perfectly; `flip` reverses the class order (a broken export)."""

    def __init__(self, *, flip: bool = False) -> None:
        self._flip = flip

    def score(self, images: np.ndarray) -> np.ndarray:
        scores = shade_scores(images)
        return np.ascontiguousarray(scores[:, ::-1]) if self._flip else scores


class ScriptedTrainer:
    """Learns nothing: predicts like `NearestShadeScorer`, reports every epoch and logs each call."""

    def __init__(self, log: list[str], summary: TrainingSummary) -> None:
        self._log = log
        self._summary = summary
        self.predicted: list[np.ndarray] = []
        """Every batch `predict` was given, in order."""

    def fit(
        self,
        train: LabelledArrays,
        validation: LabelledArrays,
        config: TrainingConfig,
        on_epoch: Callable[[EpochReport], None],
    ) -> TrainingSummary:
        self._log.append(f"fit:{len(train)}:{len(validation)}")
        for epoch in range(1, config.epochs + 1):
            on_epoch(EpochReport(epoch, 1.0 / epoch, 0.5, 0.0))
        return self._summary

    def predict(self, images: np.ndarray) -> np.ndarray:
        self._log.append(f"predict:{len(images)}")
        self.predicted.append(images)
        return shade_scores(images)

    def export(self, path: Path) -> None:
        self._log.append("export")
        path.write_bytes(b"not really onnx")

    @property
    def versions(self) -> tuple[tuple[str, str], ...]:
        return (("scripted", "1"),)


class RecordingDataset:
    """Wraps a dataset and logs `read:<name>` the first time any sample is read."""

    def __init__(self, name: str, dataset: LabelledDataset, log: list[str]) -> None:
        self._name = name
        self._dataset = dataset
        self._log = log

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> LabelledSample:
        entry = f"read:{self._name}"
        if entry not in self._log:
            self._log.append(entry)
        return self._dataset[index]

    @property
    def classes(self) -> tuple[Expression, ...]:
        return self._dataset.classes


class InMemoryModelStore:
    """Model files under `root`; cards kept in memory, in save order."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self.cards: list[ExpressionModelCard] = []

    def model_path(self, name: str) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        return self._root / f"{name}.onnx"

    def digest(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def save_card(self, card: ExpressionModelCard) -> Path:
        self.cards.append(card)
        return self._root / f"{card.name}.json"


class InMemoryModelFiles:
    """`ModelFiles` as a dict of statuses. `fetch` makes an asset present, or fails for names in `failing`."""

    def __init__(self, statuses: Mapping[str, AssetStatus], failing: Sequence[str] = ()) -> None:
        self.statuses = dict(statuses)
        self._failing = frozenset(failing)
        self.fetched: list[str] = []

    def status(self, asset: ModelAsset) -> AssetStatus:
        return self.statuses.get(asset.name, AssetStatus.MISSING)

    def fetch(self, asset: ModelAsset) -> None:
        self.fetched.append(asset.name)
        if asset.name in self._failing:
            msg = f"cannot download {asset.url}: unreachable"
            raise ModelDownloadError(msg)
        self.statuses[asset.name] = AssetStatus.PRESENT


class Node:
    """A tensor as `OnnxSession.get_inputs()` / `get_outputs()` describe it."""

    def __init__(self, name: str, shape: Sequence[int | str | None]) -> None:
        self._name = name
        self._shape = shape

    @property
    def name(self) -> str:
        return self._name

    @property
    def shape(self) -> Sequence[int | str | None]:
        return self._shape


def uniform_scores(faces: int) -> NDArray[np.float32]:
    return np.full((faces, len(Expression)), 1 / len(Expression), dtype=np.float32)


class RecordingExpressionSession:
    """An `OnnxSession` for the expression model: keeps every batch it is fed and answers `scores` (default:
    uniform probabilities, one row per face)."""

    def __init__(self, scores: Callable[[int], NDArray[np.float32]] | None = None) -> None:
        self.feeds: list[dict[str, NDArray[np.float32]]] = []
        self.output_names: list[Sequence[str] | None] = []
        self._scores = scores or uniform_scores

    def run(
        self, output_names: Sequence[str] | None, input_feed: Mapping[str, NDArray[np.float32]]
    ) -> Sequence[object]:
        self.output_names.append(output_names)
        self.feeds.append(dict(input_feed))
        return [self._scores(len(next(iter(input_feed.values()))))]

    def get_inputs(self) -> Sequence[Node]:
        return [Node("faces", ["N", 1, 48, 48])]

    def get_outputs(self) -> Sequence[Node]:
        return [Node("scores", ["N", len(Expression)])]

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]


class RecordingTakeWriter:
    """Remembers each kept face (with its frame index), the summary it finished with and discards; finishing
    builds a `TakeMeta` from fixed test values."""

    def __init__(self) -> None:
        self.added: list[tuple[int, KeptFace]] = []
        self.finished: TakeSummary | None = None
        self.discarded = 0

    def add(self, frame: Frame, face: KeptFace) -> None:
        self.added.append((frame.index, face))

    def kept(self, expression: Expression) -> int:
        return sum(face.expression is expression for _, face in self.added)

    def finish(self, summary: TakeSummary) -> TakeMeta:
        from datetime import UTC, datetime  # noqa: PLC0415 - only this fake needs it

        self.finished = summary
        moment = datetime(2026, 12, 6, tzinfo=UTC)
        return TakeMeta(
            id="20261206-000000",
            started=moment,
            finished=moment,
            tags=(),
            source="test",
            camera=None,
            resolution=summary.resolution or (1, 1),
            plan=summary.plan,
            sampler=summary.sampler,
            counts=tuple(self.kept(expression) for expression in Expression),
            frames_seen=summary.frames_seen,
            frames_with_several_faces=summary.frames_with_several_faces,
            version="test",
        )

    def discard(self) -> None:
        self.discarded += 1


class ScriptedCueDisplay:
    """Remembers every (frame index, cue) shown; asks to stop once it has shown `stop_after` frames."""

    def __init__(self, stop_after: int | None = None) -> None:
        self.shown: list[tuple[int, Cue]] = []
        self.closed = False
        self._stop_after = stop_after

    def show(self, frame: Frame, cue: Cue) -> SinkSignal:
        self.shown.append((frame.index, cue))
        return SinkSignal.STOP if len(self.shown) == self._stop_after else SinkSignal.CONTINUE

    def close(self) -> None:
        self.closed = True


class MeanCropper:
    """A `FaceCropper` that returns a `side x side` grey image of the input's mean value and records the
    boxes it was asked about."""

    def __init__(self, side: int = 48) -> None:
        self.boxes: list[BoundingBox] = []
        self._side = side

    def crop(
        self, image: NDArray[np.uint8], box: BoundingBox, keypoints: NDArray[np.float32]
    ) -> NDArray[np.uint8]:
        del keypoints
        self.boxes.append(box)
        return np.full((self._side, self._side), round(float(image.mean())), dtype=np.uint8)
