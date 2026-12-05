"""`vlts run`: open a source, show and/or record it, close everything opened (CLI-01, CLI-02)."""

from contextlib import ExitStack, closing
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from vultus.capture.adapters.hardware.screen import ScreenSource
from vultus.capture.adapters.hardware.webcam import WebcamSource
from vultus.capture.adapters.image import ImageFileSource
from vultus.capture.adapters.video import VideoFileSource
from vultus.capture.application.ports import FrameSource
from vultus.output.adapters.hardware.window import LiveWindow
from vultus.output.adapters.video import VideoFileSink
from vultus.output.domain import fourcc_for
from vultus.runtime.application.analysis import empty_analysis
from vultus.runtime.application.sequential import SequentialPipelineRunner
from vultus.shared.domain import VultusError

if TYPE_CHECKING:
    from vultus.output.application.ports import FrameSink

INTERRUPTED = 130
"""Conventional exit code after Ctrl+C (128 + SIGINT)."""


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
    no_window: Annotated[bool, typer.Option("--no-window", help="Do not open the live window.")] = False,
) -> None:
    """Watch a webcam, a video, an image or the screen in an annotated window."""
    _check_options(source, path, camera, monitor, record)
    try:
        with ExitStack() as stack:
            frame_source = stack.enter_context(closing(_open_source(source, path, camera, monitor)))
            sinks: list[FrameSink] = []
            window: LiveWindow | None = None
            if not no_window:
                options = window_options(source)
                window = LiveWindow(exclude_from_capture=options.exclude_from_capture, paced=options.paced)
                sinks.append(stack.enter_context(closing(window)))
            if record is not None:
                sinks.append(stack.enter_context(closing(VideoFileSink(record))))
            stats = SequentialPipelineRunner().run(frame_source, empty_analysis, frame_sinks=sinks)
            if window is not None and source is SourceKind.IMAGE:
                window.hold()
    except VultusError as error:
        typer.echo(f"vlts: error: {error}", err=True)
        raise typer.Exit(1) from error
    except KeyboardInterrupt:
        typer.echo("interrupted", err=True)
        raise typer.Exit(INTERRUPTED) from None
    typer.echo(f"frames: {stats.frames}  fps: {stats.fps:.1f}")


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
        if not record.parent.is_dir():
            msg = f"directory {record.parent} does not exist"
            raise typer.BadParameter(msg, param_hint="--record")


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
