"""`vlts calibrate`, `vlts compare` and `vlts collect study`: models and crops measured on the owner's takes.

ONNX Runtime is imported inside the commands, so `vlts --help` stays light. Every command reads the takes,
splits them by take and prepares faces with `FacePixels` — the pieces `vlts collect list` and `vlts run` use.
"""

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from vultus.cli.collect import DEFAULT_ROOT, Root, collect_app
from vultus.cli.learning import FERPLUS_ROOT
from vultus.cli.tables import CellResult, ModelRow, compare_table, split_line, study_table, tag_table
from vultus.face.adapters.crop import FacePixels
from vultus.learning.adapters.takes import CollectedDataset, StoredTake, read_takes
from vultus.learning.application.datasets import materialise
from vultus.learning.domain import (
    Calibration,
    ConfusionMatrix,
    ExpressionModelCard,
    FaceCropPolicy,
    GroupScore,
    LabelledArrays,
    ModelInterface,
    TakeKey,
    TakeSplit,
    best_cell,
    condition_groups,
    grouped_scores,
    split_takes,
    study_grid,
)
from vultus.shared.domain import (
    CorruptModelError,
    Expression,
    InvalidValueError,
    MissingModelError,
    VultusError,
)

FERPLUS_TEST = "ferplus/test"
SplitSeed = Annotated[int, typer.Option(min=0, help="Seed of the split by take.")]
Ferplus = Annotated[Path, typer.Option(help="Prepared FER+ splits; the card's test is FER+ test.")]


if TYPE_CHECKING:
    from vultus.learning.application.ports import ExpressionScorer

Models = Annotated[
    list[Path], typer.Option("--model", help="An exported .onnx model, its card beside it (repeatable).")
]


def register(app: typer.Typer) -> None:
    app.command("calibrate")(calibrate)
    app.command("compare")(compare)
    collect_app.command("study")(study)


@dataclass(frozen=True, slots=True)
class OwnerTakes:
    split: TakeSplit
    validation: tuple[StoredTake, ...]
    test: tuple[StoredTake, ...]


def owner_takes(root: Path, seed: int) -> OwnerTakes:
    """The complete takes under `root`, split by take (refused with fewer than 3)."""
    takes = read_takes(root).takes
    split = split_takes((TakeKey(take.meta.id, take.meta.tags) for take in takes), seed)
    return OwnerTakes(
        split,
        tuple(take for take in takes if take.meta.id in split.validation),
        tuple(take for take in takes if take.meta.id in split.test),
    )


@dataclass(frozen=True, slots=True)
class OwnerFaces:
    """Faces of some takes as model input, with each face's take tags and size (frame pixels)."""

    data: LabelledArrays
    tags: tuple[tuple[str, ...], ...]
    face_px: tuple[float, ...]


def owner_faces(takes: tuple[StoredTake, ...], crop: FaceCropPolicy, interface: ModelInterface) -> OwnerFaces:
    dataset = CollectedDataset(takes, FacePixels(crop, interface))
    indices = range(len(dataset))
    return OwnerFaces(
        materialise(dataset),
        tuple(dataset.tags_of(i) for i in indices),
        tuple(dataset.face_px_of(i) for i in indices),
    )


def measured(scorer: "ExpressionScorer", faces: OwnerFaces) -> tuple[ConfusionMatrix, tuple[GroupScore, ...]]:
    """Confusion over `faces` and per condition group (STU-01, CMP-02)."""
    from vultus.learning.application.evaluation import predict_classes  # noqa: PLC0415 - with the scorer

    predictions = predict_classes(scorer, faces.data.images)
    groups = grouped_scores(faces.data.labels, predictions, condition_groups(faces.tags, faces.face_px))
    return ConfusionMatrix.of(faces.data.labels, predictions), tuple(groups)


def _fail(message: str) -> typer.Exit:
    typer.echo(f"vlts: error: {message}", err=True)
    return typer.Exit(code=1)


def output_name(out: Path, model: Path) -> str:
    """The new model's name: `--out` without a `.onnx`/`.json` suffix; never the input's own files."""
    name = out.stem if out.suffix in {".onnx", ".json"} else out.name
    if (out.parent / f"{name}.onnx").resolve() == model.resolve():
        msg = f"--out {out} would overwrite the input model"
        raise typer.BadParameter(msg, param_hint="--out")
    return name


def crop_policy(card_crop: FaceCropPolicy, scale: float | None, align: bool | None) -> FaceCropPolicy:  # noqa: FBT001 - an option's value
    """The input card's crop with whatever `--crop-scale` / `--align` override."""
    try:
        return FaceCropPolicy(
            scale=card_crop.scale if scale is None else scale,
            border=card_crop.border,
            aligned=card_crop.aligned if align is None else align,
        )
    except InvalidValueError as error:
        raise typer.BadParameter(str(error), param_hint="--crop-scale") from error


def calibration_lines(calibration: Calibration | None) -> list[str]:
    if calibration is None:
        return ["calibration: none (--no-fit)"]
    bias = "  ".join(f"{e.value} {b:+.3f}" for e, b in zip(Expression, calibration.bias, strict=True))
    return [
        f"calibration on {calibration.fitted_on} ({calibration.samples} faces)",
        f"  T {calibration.temperature:.3f}",
        f"  bias  {bias}",
    ]


def score_line(title: str, matrix: ConfusionMatrix) -> str:
    return (
        f"{title:<34} accuracy {matrix.accuracy:.4f}   balanced accuracy {matrix.balanced_accuracy:.4f}"
        f"   ({matrix.total} faces)"
    )


def calibrate(  # noqa: PLR0913 - one parameter per CLI option
    model: Annotated[Path, typer.Option(help="The exported .onnx model (its card beside it).")],
    out: Annotated[Path, typer.Option(help="Write OUT.onnx (a byte copy) and OUT.json (its new card).")],
    *,
    root: Root = DEFAULT_ROOT,
    split_seed: SplitSeed = 0,
    crop_scale: Annotated[float | None, typer.Option(help="Face crop scale (default: the model's).")] = None,
    align: Annotated[
        bool | None, typer.Option("--align/--no-align", help="Level the eyes (default: the model's).")
    ] = None,
    fit: Annotated[
        bool, typer.Option("--fit/--no-fit", help="Fit a calibration, or only re-card the crop.")
    ] = True,
    ferplus: Ferplus = FERPLUS_ROOT,
) -> None:
    """Fit temperature and per-class bias on the validation takes; re-measure FER+ test with them."""
    from vultus.learning.adapters.model_store import FileModelStore  # noqa: PLC0415 - ONNX Runtime on demand
    from vultus.learning.adapters.npz_dataset import NpzLabelledDataset  # noqa: PLC0415
    from vultus.learning.adapters.onnx_scorer import OnnxExpressionScorer  # noqa: PLC0415
    from vultus.learning.application.calibration import CalibratedScorer, calibrated_card  # noqa: PLC0415
    from vultus.learning.application.evaluation import evaluate  # noqa: PLC0415

    name = output_name(out, model)
    try:
        card = usable_card(model)
        crop = crop_policy(card.crop, crop_scale, align)
        takes = owner_takes(root, split_seed)
        split = takes.split
        validation = owner_faces(takes.validation, crop, card.interface).data
        test = materialise(NpzLabelledDataset(ferplus / "test.npz"))
        scorer = OnnxExpressionScorer(model, card.interface)
        fitted_on = f"{root.name} validation takes (split seed {split_seed}): {', '.join(split.validation)}"
        new_card = calibrated_card(
            card, scorer=scorer, validation=validation, test=test, test_split=FERPLUS_TEST, name=name,
            crop=crop, fitted_on=fitted_on if fit else None,
        )  # fmt: skip
        store = FileModelStore(out.parent)
        target = store.model_path(name)
        shutil.copyfile(model, target)
        card_file = store.save_card(new_card)
    except VultusError as error:
        raise _fail(str(error)) from error
    before = evaluate(scorer, validation)
    after = evaluate(CalibratedScorer(scorer, new_card.calibration), validation)
    _report(new_card.calibration, crop, before, after, new_card.test.confusion)
    typer.echo(f"model {target} and card {card_file}")


def usable_card(model: Path) -> ExpressionModelCard:
    """The card beside `model`, refused (`CorruptModelError`) when it does not fit the file or the adapter."""
    from vultus.face.adapters.expression import card_problems, read_model_card  # noqa: PLC0415 - ORT
    from vultus.shared.adapters.files import sha256_of  # noqa: PLC0415

    if not model.is_file():
        msg = f"no model at {model}"
        raise MissingModelError(msg)
    card = read_model_card(model)
    if problems := card_problems(card, sha256_of(model)):
        msg = f"the card of {model} cannot be used: {'; '.join(problems)}"
        raise CorruptModelError(msg)
    return card


def _report(
    calibration: Calibration | None,
    crop: FaceCropPolicy,
    before: ConfusionMatrix,
    after: ConfusionMatrix,
    test: ConfusionMatrix,
) -> None:
    typer.echo(f"face crop: scale {crop.scale}, {'eye-line' if crop.aligned else 'not'} aligned")
    for line in calibration_lines(calibration):
        typer.echo(line)
    typer.echo(score_line("validation takes, uncalibrated", before))
    typer.echo(score_line("validation takes, calibrated", after))
    typer.echo(score_line("FER+ test, calibrated (the card's)", test))


def compare(
    model: Models,
    *,
    root: Root = DEFAULT_ROOT,
    split_seed: SplitSeed = 0,
    ferplus: Ferplus = FERPLUS_ROOT,
) -> None:
    """Models side by side on the owner's test takes and FER+ test, each with its own card's crop and
    calibration (CMP-01..03); the first is the reference for the FER+ guardrail."""
    from vultus.learning.adapters.npz_dataset import NpzLabelledDataset  # noqa: PLC0415 - ONNX Runtime on demand
    from vultus.learning.adapters.onnx_scorer import OnnxExpressionScorer  # noqa: PLC0415
    from vultus.learning.application.calibration import CalibratedScorer  # noqa: PLC0415
    from vultus.learning.application.evaluation import evaluate  # noqa: PLC0415

    try:
        takes = owner_takes(root, split_seed)
        ferplus_test = materialise(NpzLabelledDataset(ferplus / "test.npz"))
        rows: list[ModelRow] = []
        for path in model:
            card = usable_card(path)
            scorer = CalibratedScorer(OnnxExpressionScorer(path, card.interface), card.calibration)
            owner, groups = measured(scorer, owner_faces(takes.test, card.crop, card.interface))
            rows.append(ModelRow(path.stem, card.calibration, owner, evaluate(scorer, ferplus_test), groups))
    except VultusError as error:
        raise _fail(str(error)) from error
    typer.echo(f"owner test: {rows[0].owner.total} faces; FER+ test: {len(ferplus_test)} faces\n")
    typer.echo(compare_table(rows))
    typer.echo("\nowner-test balanced accuracy per condition\n")
    typer.echo(tag_table(rows))
    typer.echo("\n" + split_line(takes.split))


def study(
    model: Annotated[Path, typer.Option(help="The exported .onnx model, its card beside it.")],
    *,
    root: Root = DEFAULT_ROOT,
    split_seed: SplitSeed = 0,
) -> None:
    """Score one model under each crop of the grid on the validation and test takes; name the crop with the
    best validation balanced accuracy (STU-01, STU-02)."""
    from vultus.learning.adapters.onnx_scorer import OnnxExpressionScorer  # noqa: PLC0415 - ONNX Runtime on demand
    from vultus.learning.application.calibration import CalibratedScorer  # noqa: PLC0415

    try:
        card = usable_card(model)
        takes = owner_takes(root, split_seed)
        scorer = CalibratedScorer(OnnxExpressionScorer(model, card.interface), card.calibration)
        cells: list[CellResult] = []
        for crop in study_grid(card.crop):
            validation, _ = measured(scorer, owner_faces(takes.validation, crop, card.interface))
            test, groups = measured(scorer, owner_faces(takes.test, crop, card.interface))
            cells.append(CellResult(crop, validation, test, groups))
    except VultusError as error:
        raise _fail(str(error)) from error
    best = best_cell([cell.validation.balanced_accuracy for cell in cells])
    typer.echo(study_table(cells, best))
    chosen = cells[best].crop
    typer.echo(
        f"best crop on validation: scale {chosen.scale:g}, {'eye-line' if chosen.aligned else 'unaligned'}"
        f" -> vlts calibrate --crop-scale {chosen.scale:g} {'--align' if chosen.aligned else '--no-align'}"
    )
    typer.echo(split_line(takes.split))
