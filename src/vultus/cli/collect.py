"""`vlts collect` (record one guided, tagged take) and `vlts collect list` (what the take root holds).

Wiring only: the loop is `runtime.application.collection`, storage `learning.adapters.takes`. Decisions the
options imply are pure functions here (L-002); the camera, YuNet and the window are seams tests replace.
"""

import logging
import statistics
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

from vultus import __version__
from vultus.capture.adapters.hardware.webcam import WebcamSource
from vultus.capture.adapters.video import VideoFileSource
from vultus.capture.application.ports import FrameSource
from vultus.cli.options import INTERRUPTED, ModelsDir
from vultus.face.adapters.yunet import YUNET, YuNetFaceDetector
from vultus.face.application.ports import FaceDetector
from vultus.learning.adapters.takes import STAGING, TakeFolderWriter, TakeListing, local_now, read_takes
from vultus.learning.application.errors import DatasetError
from vultus.learning.domain import (
    CollectPlan,
    PlanSettings,
    Role,
    SamplerSettings,
    SparseSampler,
    TakeKey,
    TakeMeta,
    TakeSplit,
    canonical_order,
    missing,
    normalise_tags,
    split_takes,
    tag_coverage,
)
from vultus.output.adapters.hardware.cue_window import CueWindow
from vultus.output.application.ports import CueDisplay
from vultus.runtime.application.collection import CollectOutcome, GuidedCollection
from vultus.shared.adapters.model_files import DEFAULT_MODELS_DIR, require_model
from vultus.shared.domain import Expression, InvalidValueError, VultusError

logger = logging.getLogger(__name__)

DEFAULT_ROOT = Path("data/collect")
PLAN = PlanSettings()
SAMPLER = SamplerSettings()

Root = Annotated[Path, typer.Option(help="The take root: one folder per take (default data/collect).")]

collect_app = typer.Typer(
    help="Record your own expression takes (run without a sub-command to record one).", no_args_is_help=False
)


def register(app: typer.Typer) -> None:
    app.add_typer(collect_app, name="collect")


# --- Seams ------------------------------------------------------------------------------------------


def open_take_source(camera: int, video: Path | None) -> FrameSource:
    """The camera, or a recorded video in its place (dry runs)."""
    return VideoFileSource(video) if video is not None else WebcamSource(camera)


def open_face_detector(path: Path) -> FaceDetector:
    return YuNetFaceDetector.from_model(path)


def open_cue_display() -> CueDisplay:
    return CueWindow()


# --- Pure decisions ---------------------------------------------------------------------------------


def parse_tags(raw: list[str]) -> tuple[str, ...]:
    """COL-05: normalised tags, or a usage error naming the bad ones."""
    try:
        return normalise_tags(raw)
    except InvalidValueError as error:
        raise typer.BadParameter(str(error), param_hint="--tag") from error


@dataclass(frozen=True, slots=True)
class TakeDecision:
    keep: bool
    exit_code: int
    message: str


def take_decision(outcome: CollectOutcome, faces: int) -> TakeDecision:
    """What becomes of a take once its loop ends (TAK-02, TAK-03, TAK-05)."""
    if outcome is CollectOutcome.STOPPED:
        return TakeDecision(keep=False, exit_code=0, message="stopped; take discarded")
    if outcome is CollectOutcome.SOURCE_ENDED:
        return TakeDecision(
            keep=False, exit_code=1, message="the source ended before the plan; take discarded"
        )
    if faces == 0:
        return TakeDecision(keep=False, exit_code=1, message="no face was kept; take discarded")
    return TakeDecision(keep=True, exit_code=0, message="take complete")


def source_name(camera: int, video: Path | None) -> str:
    return video.name if video is not None else f"camera {camera}"


# --- Commands ----------------------------------------------------------------------------------------


@collect_app.callback(invoke_without_command=True)
def record(  # noqa: PLR0913 - Typer maps each command-line option to one parameter
    ctx: typer.Context,
    *,
    root: Root = DEFAULT_ROOT,
    tag: Annotated[
        list[str] | None, typer.Option(help="A condition of this take, e.g. glasses, far, lamp (repeatable).")
    ] = None,
    camera: Annotated[int | None, typer.Option(min=0, help="Camera index (default 0).")] = None,
    video: Annotated[Path | None, typer.Option(help="Read a recorded video instead of the camera.")] = None,
    expression: Annotated[
        list[Expression] | None, typer.Option(help="Only these expressions (repeatable; default all 7).")
    ] = None,
    start_delay: Annotated[float, typer.Option(min=0, help="Seconds to get ready.")] = PLAN.start_delay,
    cue_seconds: Annotated[
        float, typer.Option(help="Seconds of cue before each capture.")
    ] = PLAN.cue_seconds,
    capture_seconds: Annotated[
        float, typer.Option(help="Seconds captured per expression.")
    ] = PLAN.capture_seconds,
    min_interval: Annotated[
        float, typer.Option(min=0, help="Seconds between two kept faces, at least.")
    ] = SAMPLER.min_interval,
    min_change: Annotated[
        float, typer.Option(min=0, help="Mean grey-level change between two kept faces, at least.")
    ] = SAMPLER.min_change,
    models_dir: ModelsDir = DEFAULT_MODELS_DIR,
) -> None:
    """Record one take: each expression in turn (cue, then capture); faces kept with their condition tags."""
    if ctx.invoked_subcommand is not None:
        return
    tags = parse_tags(tag or [])
    plan, sampler = _settings(
        expressions=expression,
        start_delay=start_delay,
        cue_seconds=cue_seconds,
        capture_seconds=capture_seconds,
        min_interval=min_interval,
        min_change=min_change,
    )
    _check_source(camera, video)
    if not tags:
        logger.warning("no condition tag: the split cannot cover this take's conditions")
    index = 0 if camera is None else camera
    try:
        detector = open_face_detector(require_model(YUNET, models_dir))
        writer = TakeFolderWriter(
            root,
            started=local_now(),
            tags=tags,
            source=source_name(index, video),
            camera=None if video is not None else index,
            version=__version__,
        )
    except VultusError as error:
        typer.echo(f"vlts: error: {error}", err=True)
        raise typer.Exit(1) from error
    _record(writer=writer, detector=detector, plan=plan, sampler=sampler, camera=index, video=video)


def _check_source(camera: int | None, video: Path | None) -> None:
    """Usage errors (exit 2), raised before anything is opened."""
    if video is not None and camera is not None:
        msg = "--camera and --video exclude each other"
        raise typer.BadParameter(msg, param_hint="--video")
    if video is not None and not video.is_file():
        msg = f"{video} is not a file"
        raise typer.BadParameter(msg, param_hint="--video")


def _record(  # noqa: PLR0913 - the pieces of one take
    *,
    writer: TakeFolderWriter,
    detector: FaceDetector,
    plan: PlanSettings,
    sampler: SamplerSettings,
    camera: int,
    video: Path | None,
) -> None:
    """Run the take, then keep it (TAK-02) or discard it (TAK-03, TAK-05) — on any exit path."""
    try:
        with closing(open_take_source(camera, video)) as source, closing(open_cue_display()) as display:
            result = GuidedCollection(
                source=source,
                detector=detector,
                writer=writer,
                display=display,
                plan=CollectPlan(plan),
                sampler=SparseSampler(sampler),
            ).run()
        decision = take_decision(result.outcome, sum(writer.kept(e) for e in Expression))
        meta = writer.finish(result.summary) if decision.keep else None
    except VultusError as error:
        writer.discard()
        typer.echo(f"vlts: error: {error}; take discarded", err=True)
        raise typer.Exit(1) from error
    except KeyboardInterrupt:
        writer.discard()
        typer.echo("interrupted; take discarded", err=True)
        raise typer.Exit(INTERRUPTED) from None
    except BaseException:
        writer.discard()
        raise
    if meta is None:
        writer.discard()
        typer.echo(decision.message, err=decision.exit_code != 0)
        raise typer.Exit(decision.exit_code)
    counts = "  ".join(f"{e.value} {meta.count(e)}" for e in meta.plan.expressions)
    typer.echo(f"take {meta.id} [{', '.join(meta.tags) or 'no tags'}]: {meta.faces} faces ({counts})")


def _settings(  # noqa: PLR0913 - one parameter per option
    *,
    expressions: list[Expression] | None,
    start_delay: float,
    cue_seconds: float,
    capture_seconds: float,
    min_interval: float,
    min_change: float,
) -> tuple[PlanSettings, SamplerSettings]:
    try:
        plan = PlanSettings(
            start_delay=start_delay,
            cue_seconds=cue_seconds,
            capture_seconds=capture_seconds,
            expressions=canonical_order(expressions) if expressions else PLAN.expressions,
        )
        return plan, SamplerSettings(min_interval=min_interval, min_change=min_change)
    except InvalidValueError as error:
        raise typer.BadParameter(str(error)) from error


@collect_app.command("list")
def list_takes(
    root: Root = DEFAULT_ROOT,
    split_seed: Annotated[int, typer.Option(min=0, help="Seed of the split by take.")] = 0,
) -> None:
    """Takes x tags x faces per expression, the split by take, and what is still missing."""
    try:
        typer.echo(takes_report(root, read_takes(root), split_seed))
    except DatasetError as error:
        typer.echo(f"vlts: error: {error}", err=True)
        raise typer.Exit(1) from error


def split_of(metas: list[TakeMeta], seed: int) -> TakeSplit | str:
    """The split by take, or why there is none yet."""
    try:
        return split_takes((TakeKey(meta.id, meta.tags) for meta in metas), seed)
    except InvalidValueError as error:
        return str(error)


def takes_report(root: Path, listing: TakeListing, seed: int = 0) -> str:
    """LST-01..05: one row per complete take with its split role, totals, faces per tag, the split, what is
    missing, then abandoned or unreadable folders."""
    names = [expression.value for expression in Expression]
    metas = [take.meta for take in listing.takes]
    split = split_of(metas, seed)
    lines: list[str] = []
    if not listing.takes:
        lines.append(f"no complete take in {root}")
    else:
        counts = " ".join(f"{n[:7]:>7}" for n in names)
        header = f"{'take':<18} {'tags':<28} {'face px':>7} {counts} {'total':>6}  role"
        lines += [header, "-" * len(header)]
        for take in listing.takes:
            sizes = [face.sidecar.face_px for face in take.faces()]
            median = f"{statistics.median(sizes):.0f}" if sizes else "-"
            role = split.role_of(take.meta.id).value if isinstance(split, TakeSplit) else "-"
            lines.append(
                f"{take.meta.id:<18} {','.join(take.meta.tags) or '-':<28} {median:>7} "
                + " ".join(f"{count:>7}" for count in take.meta.counts)
                + f" {take.meta.faces:>6}  {role}"
            )
        totals = [sum(meta.counts[i] for meta in metas) for i in range(len(names))]
        lines.append(
            f"{f'{len(metas)} takes':<18} {'':<28} {'':>7} "
            + " ".join(f"{count:>7}" for count in totals)
            + f" {sum(totals):>6}"
        )
        lines += ["", f"{'tag':<18} {'takes':>5} {counts} {'total':>6}"]
        lines += [
            f"{cover.tag:<18} {cover.takes:>5} "
            + " ".join(f"{count:>7}" for count in cover.faces)
            + f" {sum(cover.faces):>6}"
            for cover in tag_coverage(metas)
        ]
        lines.append("")
        if isinstance(split, TakeSplit):
            roles = "; ".join(f"{role.value} {', '.join(split.ids(role))}" for role in Role)
            lines.append(f"split (seed {seed}): {roles}")
        else:
            lines.append(f"split (seed {seed}): none yet - {split}")
        lines += [f"missing: {item}" for item in missing(metas)]
    if listing.abandoned:
        lines.append(
            f"abandoned, ignored (unfinished; safe to remove from {root / STAGING}): "
            + ", ".join(listing.abandoned)
        )
    lines += [f"unreadable take folder {name}: {reason}" for name, reason in listing.broken]
    return "\n".join(lines)
