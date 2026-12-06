"""`vlts calibrate`: a model calibrated on the owner's validation takes, as a new model + card (CAL-03).

ONNX Runtime is imported inside the command, so `vlts --help` stays light. The takes, their split and the
face crop are the same pieces `vlts collect list` and the study use.
"""

import shutil
from pathlib import Path
from typing import Annotated

import typer

from vultus.cli.collect import DEFAULT_ROOT, Root
from vultus.cli.learning import FERPLUS_ROOT
from vultus.learning.adapters.takes import CollectedDataset, read_takes
from vultus.learning.application.datasets import materialise
from vultus.learning.domain import (
    Calibration,
    ConfusionMatrix,
    ExpressionModelCard,
    FaceCropPolicy,
    TakeKey,
    split_takes,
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


def register(app: typer.Typer) -> None:
    app.command("calibrate")(calibrate)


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
    from vultus.face.adapters.crop import FacePixels  # noqa: PLC0415 - cv2 and ONNX Runtime on demand
    from vultus.learning.adapters.model_store import FileModelStore  # noqa: PLC0415
    from vultus.learning.adapters.npz_dataset import NpzLabelledDataset  # noqa: PLC0415
    from vultus.learning.adapters.onnx_scorer import OnnxExpressionScorer  # noqa: PLC0415
    from vultus.learning.application.calibration import CalibratedScorer, calibrated_card  # noqa: PLC0415
    from vultus.learning.application.evaluation import evaluate  # noqa: PLC0415

    name = output_name(out, model)
    try:
        card = usable_card(model)
        crop = crop_policy(card.crop, crop_scale, align)
        listing = read_takes(root)
        split = split_takes((TakeKey(take.meta.id, take.meta.tags) for take in listing.takes), split_seed)
        validation_takes = [take for take in listing.takes if take.meta.id in split.validation]
        validation = materialise(CollectedDataset(validation_takes, FacePixels(crop, card.interface)))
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
