"""`vlts run`: open a source, find the people in it, read their faces' expressions, show and/or record it,
write the timeline, close everything opened (CLI-01, CLI-02, RUN-03..05, WIR-01..07, EVT-01..06)."""

import logging
from collections.abc import Callable, Sequence
from contextlib import ExitStack, closing
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from vultus.capture.adapters.hardware.screen import ScreenSource
from vultus.capture.adapters.hardware.webcam import WebcamSource
from vultus.capture.adapters.image import ImageFileSource
from vultus.capture.adapters.video import VideoFileSource
from vultus.capture.application.ports import FrameSource
from vultus.cli.options import INTERRUPTED, ModelsDir
from vultus.face.adapters.landmarks import FACE_LANDMARKER, CroppingFaceLandmarker, mediapipe_landmarker
from vultus.face.adapters.models import DEFAULT_EXPRESSION_MODEL
from vultus.face.adapters.yunet import YUNET, YuNetFaceDetector
from vultus.face.application.ports import ExpressionClassifier, FaceDetector
from vultus.face.domain import ExpressionSmoother
from vultus.output.adapters.hardware.window import LiveWindow
from vultus.output.adapters.jsonl import JsonlEventSink
from vultus.output.adapters.video import VideoFileSink
from vultus.output.domain import fourcc_for
from vultus.runtime.application.analysis import PersonAnalysis, empty_analysis
from vultus.runtime.application.expressions import ExpressionReader
from vultus.runtime.application.faces import FaceStage, with_faces
from vultus.runtime.application.sequential import SequentialPipelineRunner
from vultus.shared.adapters.model_files import DEFAULT_MODELS_DIR, require_model
from vultus.shared.domain import Frame, MissingModelError, ModelAsset, SceneAnalysis, VultusError
from vultus.tracking.adapters.models import PERSON_DETECTOR
from vultus.tracking.domain import ByteTracker

if TYPE_CHECKING:
    from vultus.output.application.ports import EventSink, FrameSink
    from vultus.tracking.adapters.yolox import YoloxPersonDetector

logger = logging.getLogger(__name__)


class SourceKind(StrEnum):
    WEBCAM = "webcam"
    VIDEO = "video"
    IMAGE = "image"
    SCREEN = "screen"


FILE_SOURCES = frozenset({SourceKind.VIDEO, SourceKind.IMAGE})


@dataclass(frozen=True, slots=True)
class WindowOptions:
    exclude_from_capture: bool
    paced: bool


def window_options(source: SourceKind) -> WindowOptions:
    """Only the screen needs hiding from its own capture (EXC-01/03); only a file needs pacing (OUT-04)."""
    return WindowOptions(exclude_from_capture=source is SourceKind.SCREEN, paced=source is SourceKind.VIDEO)


def tracked_people(
    models_dir: Path, providers: Sequence[str], asset: ModelAsset
) -> tuple["YoloxPersonDetector", ByteTracker]:
    """The detector and the tracker `vlts run` pairs (RUN-06, RUN-07): YOLOX keeps the low-score people
    ByteTrack's second stage needs, from the tracker's own low threshold — one value, in `ByteTrackConfig`."""
    from vultus.tracking.adapters.yolox import open_person_detector  # noqa: PLC0415 - loads ONNX Runtime

    tracker = ByteTracker()
    detector = open_person_detector(
        models_dir, providers, asset=asset, score_threshold=tracker.config.low_threshold
    )
    return detector, tracker


def person_analysis(
    *,
    detect: bool,
    models_dir: Path,
    asset: ModelAsset = PERSON_DETECTOR,
    providers: Sequence[str] | None = None,
) -> Callable[[Frame], SceneAnalysis]:
    """What `vlts run` sees in each frame (RUN-03, RUN-04): people when detection is on and the model is
    pulled; nobody, after one warning, when the model is missing; nobody, without opening anything, with
    `--no-detect`. A corrupt model raises `CorruptModelError` (exit 1, RUN-05). `providers` defaults to CUDA
    first."""
    if not detect:
        return empty_analysis
    # ONNX Runtime loads only when detection runs: `vlts --help` stays light (TRN-01)
    from vultus.shared.adapters.onnx_runtime import CUDA_FIRST  # noqa: PLC0415

    try:
        detector, tracker = tracked_people(models_dir, providers or CUDA_FIRST, asset)
    except MissingModelError as error:
        logger.warning("person detection is off: %s", error)
        return empty_analysis
    return PersonAnalysis(detector, tracker)


def open_face_detector(path: Path) -> FaceDetector:
    """YuNet on its verified model file: the seam tests replace."""
    return YuNetFaceDetector.from_model(path)


def open_face_landmarker(path: Path) -> CroppingFaceLandmarker:
    """MediaPipe on its verified `.task` file (imported only now, MDL-04): the seam tests replace."""
    return mediapipe_landmarker(path)


def expression_model_path(models_dir: Path, explicit: Path | None) -> Path:
    """`--expression-model` when given, else where `vlts train` puts its model under `--models-dir`."""
    return models_dir / DEFAULT_EXPRESSION_MODEL if explicit is None else explicit


def open_expression_classifier(path: Path) -> ExpressionClassifier:
    """The trained model on ONNX Runtime, CUDA first (imported only now, WIR-06): the seam tests replace."""
    from vultus.face.adapters.expression import open_expression_classifier as open_onnx  # noqa: PLC0415

    return open_onnx(path)


def expression_reader(*, expressions: bool, model: Path) -> ExpressionReader | None:
    """What reads the faces' expressions (WIR-01, WIR-03): nothing with `--no-expressions`; nothing, after one
    warning, when the model is missing. A corrupt model or card raises `CorruptModelError` (exit 1)."""
    if not expressions:
        return None
    try:
        classifier = open_expression_classifier(model)
    except MissingModelError as error:
        logger.warning("expression reading is off: %s", error)
        return None
    return ExpressionReader(classifier, ExpressionSmoother())


def no_reader() -> ExpressionReader | None:
    return None


def face_stage(  # noqa: PLR0913 - one parameter per stage option
    *,
    faces: bool,
    landmarks: bool,
    people: bool,
    models_dir: Path,
    stack: ExitStack,
    reader: Callable[[], ExpressionReader | None] = no_reader,
) -> FaceStage | None:
    """The face stage `vlts run` adds after the people (RUN-01..04): none with `--no-faces` or without people
    to give faces to; none, after one warning, when YuNet is missing; faces without landmarks, after one
    warning, when `--landmarks` is asked for and the landmarker is missing. `reader` is built only once there
    are faces to read (WIR-05). A corrupt model raises `CorruptModelError` (exit 1). The landmarker is closed
    with `stack`."""
    if not (faces and people):
        return None
    try:
        detector = open_face_detector(require_model(YUNET, models_dir))
    except MissingModelError as error:
        logger.warning("face detection is off: %s", error)
        return None
    expressions = reader()
    if not landmarks:
        return FaceStage(detector, None, expressions)
    try:
        path = require_model(FACE_LANDMARKER, models_dir)
    except MissingModelError as error:
        logger.warning("face landmarks are off: %s", error)
        return FaceStage(detector, None, expressions)
    return FaceStage(detector, stack.enter_context(closing(open_face_landmarker(path))), expressions)


def run(  # noqa: PLR0913 - Typer maps each command-line option to one parameter
    *,
    source: Annotated[SourceKind, typer.Option(help="Where frames come from.")],
    path: Annotated[Path | None, typer.Option(help="The video or image file (video and image only).")] = None,
    camera: Annotated[int | None, typer.Option(min=0, help="Camera index, webcam only (default 0).")] = None,
    monitor: Annotated[
        int | None,
        typer.Option(
            min=0, help="Monitor number, 0 = all of them; screen only (default: the primary monitor)."
        ),
    ] = None,
    record: Annotated[
        Path | None, typer.Option(help="Also record the annotated video (.mp4 or .avi).")
    ] = None,
    events: Annotated[
        Path | None,
        typer.Option(help="Also write the timeline: one JSON line per frame (people, faces, expressions)."),
    ] = None,
    no_window: Annotated[bool, typer.Option("--no-window", help="Do not open the live window.")] = False,
    no_detect: Annotated[bool, typer.Option("--no-detect", help="Do not look for people.")] = False,
    faces: Annotated[bool, typer.Option("--faces/--no-faces", help="Box each person's face.")] = True,
    landmarks: Annotated[
        bool, typer.Option("--landmarks", help="Also fit face landmarks (MediaPipe, slower).")
    ] = False,
    expressions: Annotated[
        bool,
        typer.Option(
            "--expressions/--no-expressions", help="Read each face's expression (needs vlts train first)."
        ),
    ] = True,
    expression_model: Annotated[
        Path | None,
        typer.Option(
            help="The trained expression model (default: <models-dir>/expression/ferplus-cnn.onnx)."
        ),
    ] = None,
    models_dir: ModelsDir = DEFAULT_MODELS_DIR,
) -> None:
    """Watch a webcam, a video, an image or the screen: box the people in it and read their expressions."""
    _check_options(source, path, camera, monitor, record)
    _check_events(events)
    try:
        analyze = person_analysis(detect=not no_detect, models_dir=models_dir, asset=PERSON_DETECTOR)
        with ExitStack() as stack:
            stage = face_stage(
                faces=faces,
                landmarks=landmarks,
                people=analyze is not empty_analysis,
                models_dir=models_dir,
                stack=stack,
                reader=partial(
                    expression_reader,
                    expressions=expressions,
                    model=expression_model_path(models_dir, expression_model),
                ),
            )
            analyze = with_faces(analyze, stage)
            event_sinks: list[EventSink] = []
            if events is not None:
                event_sinks.append(stack.enter_context(closing(JsonlEventSink(events))))
            frame_source = stack.enter_context(closing(_open_source(source, path, camera, monitor)))
            sinks: list[FrameSink] = []
            window: LiveWindow | None = None
            if not no_window:
                options = window_options(source)
                window = LiveWindow(exclude_from_capture=options.exclude_from_capture, paced=options.paced)
                sinks.append(stack.enter_context(closing(window)))
            if record is not None:
                sinks.append(stack.enter_context(closing(VideoFileSink(record))))
            stats = SequentialPipelineRunner().run(
                frame_source, analyze, frame_sinks=sinks, event_sinks=event_sinks
            )
            if window is not None and source is SourceKind.IMAGE:
                window.hold()
    except VultusError as error:
        typer.echo(f"vlts: error: {error}", err=True)
        raise typer.Exit(1) from error
    except KeyboardInterrupt:
        typer.echo("interrupted", err=True)
        raise typer.Exit(INTERRUPTED) from None
    dropped = "" if stage is None else f"  faces dropped: {stage.dropped_faces}"
    typer.echo(f"frames: {stats.frames}  fps: {stats.fps:.1f}{dropped}")


def _check_options(
    source: SourceKind, path: Path | None, camera: int | None, monitor: int | None, record: Path | None
) -> None:
    """Usage errors (exit 2), raised before anything is opened."""
    if source in FILE_SOURCES:
        if path is None:
            msg = f"--source {source} needs --path"
            raise typer.BadParameter(msg, param_hint="--path")
        if not path.is_file():
            msg = f"{path} is not a file"
            raise typer.BadParameter(msg, param_hint="--path")
    elif path is not None:
        msg = "--path is only for --source video or image"
        raise typer.BadParameter(msg, param_hint="--path")
    if camera is not None and source is not SourceKind.WEBCAM:
        msg = "--camera is only for --source webcam"
        raise typer.BadParameter(msg, param_hint="--camera")
    if monitor is not None and source is not SourceKind.SCREEN:
        msg = "--monitor is only for --source screen"
        raise typer.BadParameter(msg, param_hint="--monitor")
    if record is not None:
        if fourcc_for(record) is None:
            msg = f"{record} must be a .mp4 or .avi file"
            raise typer.BadParameter(msg, param_hint="--record")
        _ensure_parent(record, "--record")


def _check_events(events: Path | None) -> None:
    """EVT-05: the timeline's directory is created when missing (exit 2 if it cannot be)."""
    if events is not None:
        _ensure_parent(events, "--events")


def _ensure_parent(output: Path, option: str) -> None:
    """Create the output file's directory (like `mkdir -p`); a usage error when that is impossible."""
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        msg = f"cannot create directory {output.parent}: {error.strerror or error}"
        raise typer.BadParameter(msg, param_hint=option) from error


def _open_source(
    source: SourceKind, path: Path | None, camera: int | None, monitor: int | None
) -> FrameSource:
    match source:
        case SourceKind.WEBCAM:
            return WebcamSource(0 if camera is None else camera)
        case SourceKind.SCREEN:
            return ScreenSource(monitor)
        case SourceKind.VIDEO:
            return VideoFileSource(_checked(path))
        case SourceKind.IMAGE:
            return ImageFileSource(_checked(path))


def _checked(path: Path | None) -> Path:
    if path is None:  # pragma: no cover - `_check_options` already refused it
        msg = "--path is required"
        raise typer.BadParameter(msg, param_hint="--path")
    return path
