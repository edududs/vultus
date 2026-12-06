"""`vlts dataset …`, `vlts train`, `vlts evaluate`: wiring for the learning context.

Heavy libraries (pyarrow, onnxruntime, torch) are imported inside the commands that need them, so `vlts
--help` and every other command stay light and work without the `train` extra (TRN-01).
"""

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from vultus.cli.own_data import FERPLUS_DATASET, OwnTraining, with_own_takes
from vultus.learning.adapters.image_folder import ImageFolderDataset
from vultus.learning.adapters.npz_dataset import NpzLabelledDataset
from vultus.learning.application.datasets import Subset, materialise
from vultus.learning.application.errors import DatasetError
from vultus.learning.application.evaluation import evaluate as evaluate_model
from vultus.learning.application.ports import LabelledDataset
from vultus.learning.application.training import DEFAULT_CROP, TrainingJob, train_model
from vultus.learning.domain import (
    MAX_OWN_SHARE,
    ConfusionMatrix,
    EpochReport,
    FaceCropPolicy,
    TrainingConfig,
    stratified_holdout,
)
from vultus.shared.domain import Expression, InvalidValueError, VultusError

_TRAIN_EXTRA_HINT = "install the train extra: uv sync --extra train"
FERPLUS_ROOT = Path("data/ferplus")
MAX_VAL_FRACTION = 0.5
DEFAULTS = TrainingConfig()


class Source(StrEnum):
    FERPLUS = "ferplus"
    FOLDER = "folder"


class Device(StrEnum):
    AUTO = "auto"
    CUDA = "cuda"
    CPU = "cpu"


class Split(StrEnum):
    TRAIN = "train"
    VALID = "valid"
    TEST = "test"


def register(app: typer.Typer) -> None:
    dataset = typer.Typer(help="Download and prepare expression datasets.", no_args_is_help=True)
    dataset.command("ferplus")(ferplus)
    app.add_typer(dataset, name="dataset")
    app.command("train")(train)
    app.command("evaluate")(evaluate)


def _missing(error: ImportError) -> str:
    return f"{error.name} is missing; {_TRAIN_EXTRA_HINT}"


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code=1)


def ferplus(
    raw: Annotated[Path, typer.Option(help="Where the downloaded source files go.")] = Path("data/raw"),
    out: Annotated[Path, typer.Option(help="Where the prepared splits go.")] = Path("data/ferplus"),
) -> None:
    """Download FER2013 (HF mirror) + FER+ votes, verify them and write 48x48 grey splits."""
    try:
        from vultus.learning.adapters import ferplus as source  # noqa: PLC0415 - pyarrow only when used
    except ImportError as error:
        raise _fail(_missing(error)) from error
    try:
        source.fetch(raw)
        reports = source.prepare(raw, out)
    except VultusError as error:
        raise _fail(str(error)) from error
    names = [expression.value for expression in Expression]
    typer.echo(f"{'split':<6} {'rows':>6} {'kept':>6} {'agree':>6}  " + " ".join(f"{n:>8}" for n in names))
    for report in reports:
        kept = [report.kept.get(expression, 0) for expression in Expression]
        typer.echo(
            f"{report.split:<6} {report.rows:>6} {sum(kept):>6} {report.agreement:>6.3f}  "
            + " ".join(f"{count:>8}" for count in kept)
        )
        dropped = ", ".join(f"{reason.value} {count}" for reason, count in sorted(report.dropped.items()))
        typer.echo(f"{'':<6} dropped: {dropped}")
    typer.echo(f"prepared splits and manifest.json in {out}")


def open_dataset(source: Source, path: Path | None, split: Split) -> LabelledDataset:
    """A prepared FER+ split (`<path>/<split>.npz`) or an image folder (`--path` required)."""
    if source is Source.FERPLUS:
        return NpzLabelledDataset((path or FERPLUS_ROOT) / f"{split.value}.npz")
    if path is None:
        msg = "--source folder needs --path <root>/<expression>/*.png"
        raise DatasetError(msg)
    return ImageFolderDataset(path)


def format_report(title: str, matrix: ConfusionMatrix) -> str:
    """Accuracy, balanced accuracy, per-class precision/recall/F1/support and the confusion matrix."""
    names = [expression.value for expression in Expression]
    lines = [
        f"{title}: {matrix.total} samples",
        (
            f"accuracy {matrix.accuracy:.4f}   balanced accuracy {matrix.balanced_accuracy:.4f}"
            f"   macro F1 {matrix.macro_f1:.4f}"
        ),
        "",
        f"{'class':<9} {'precision':>9} {'recall':>7} {'f1':>7} {'support':>8}",
    ]
    lines += [
        f"{name:<9} {matrix.precision[i]:>9.4f} {matrix.recall[i]:>7.4f} {matrix.f1[i]:>7.4f} "
        f"{int(matrix.support[i]):>8}"
        for i, name in enumerate(names)
    ]
    lines += [
        "",
        "confusion (rows: true, columns: predicted)",
        f"{'':<9}" + "".join(f"{n:>9}" for n in names),
    ]
    lines += [
        f"{name:<9}" + "".join(f"{int(count):>9}" for count in matrix.counts[i])
        for i, name in enumerate(names)
    ]
    return "\n".join(lines)


def evaluate(
    model: Annotated[Path, typer.Option(help="The exported .onnx model.")],
    source: Annotated[Source, typer.Option(help="Prepared FER+ splits or an image folder.")] = Source.FERPLUS,
    path: Annotated[
        Path | None, typer.Option(help="FER+ splits folder (default data/ferplus) or image-folder root.")
    ] = None,
    split: Annotated[Split, typer.Option(help="Which FER+ split to score.")] = Split.TEST,
) -> None:
    """Score an exported model on a dataset: accuracy, per-class precision/recall, confusion matrix."""
    try:
        from vultus.learning.adapters.onnx_scorer import OnnxExpressionScorer  # noqa: PLC0415 - ORT on demand
    except ImportError as error:
        raise _fail(_missing(error)) from error
    try:
        dataset = open_dataset(source, path, split)
        matrix = evaluate_model(OnnxExpressionScorer(model), materialise(dataset))
    except VultusError as error:
        raise _fail(str(error)) from error
    title = f"{model.name} on {source.value}" + (
        f"/{split.value}" if source is Source.FERPLUS else f" {path}"
    )
    typer.echo(format_report(title, matrix))


def training_job(  # noqa: PLR0913 - one parameter per CLI option
    *,
    source: Source,
    path: Path | None,
    val_path: Path | None,
    val_fraction: float,
    test_path: Path | None,
    name: str,
    config: TrainingConfig,
    own: OwnTraining | None = None,
) -> TrainingJob:
    """The datasets of a training run: FER+ splits (plus the owner's takes, `own`), or an image folder with a
    held-out validation share (or `val_path`) and an optional `test_path` (else validation stands in)."""
    if source is Source.FERPLUS:
        root = path or FERPLUS_ROOT
        train_set, validation, test = (NpzLabelledDataset(root / f"{split.value}.npz") for split in Split)
        if own is not None:
            return with_own_takes(
                own, name=name, train=train_set, validation=validation, test=test, config=config
            )
        return TrainingJob(name, FERPLUS_DATASET, "ferplus/test", train_set, validation, test, config)
    if own is not None:
        msg = "--collected trains on FER+ plus the takes: use --source ferplus"
        raise DatasetError(msg)
    if path is None:
        msg = "--source folder needs --path <root>/<expression>/*.png"
        raise DatasetError(msg)
    full = ImageFolderDataset(path)
    if val_path is not None:
        train_set, validation = full, ImageFolderDataset(val_path)
    else:
        kept, held = stratified_holdout(materialise(full).labels, val_fraction, config.seed)
        train_set, validation = Subset(full, kept.tolist()), Subset(full, held.tolist())
    if test_path is not None:
        return TrainingJob(name, f"image folder {path}", f"folder {test_path}", train_set, validation,
                           ImageFolderDataset(test_path), config)  # fmt: skip
    return TrainingJob(name, f"image folder {path}", "validation (no test set given)", train_set, validation,
                       validation, config)  # fmt: skip


def own_training(
    collected: Path | None,
    *,
    share: float,
    crop_scale: float,
    align: bool,
    split_seed: int,
) -> OwnTraining | None:
    """The `--collected` options, checked before any data is read (exit 2 when impossible)."""
    if collected is None:
        return None
    if not 0.0 < share <= MAX_OWN_SHARE:
        msg = f"must be in (0, {MAX_OWN_SHARE}], got {share}"
        raise typer.BadParameter(msg, param_hint="--collected-share")
    try:
        crop = FaceCropPolicy(scale=crop_scale, aligned=align)
    except InvalidValueError as error:
        raise typer.BadParameter(str(error), param_hint="--crop-scale") from error
    return OwnTraining(collected, share, crop, split_seed)


def _print_epoch(report: EpochReport, epochs: int) -> None:
    typer.echo(
        f"epoch {report.epoch:>3}/{epochs}  loss {report.train_loss:.4f}  "
        f"val acc {report.val_accuracy:.4f}  {report.seconds:.1f}s"
    )


def train(  # noqa: PLR0913 - one parameter per CLI option
    *,
    source: Annotated[Source, typer.Option(help="Prepared FER+ splits or an image folder.")] = Source.FERPLUS,
    path: Annotated[
        Path | None, typer.Option(help="FER+ splits folder (default data/ferplus) or image-folder root.")
    ] = None,
    val_path: Annotated[Path | None, typer.Option(help="Folder source: validation image folder.")] = None,
    val_fraction: Annotated[
        float, typer.Option(help="Folder source: share held out to validate, in (0, 0.5].")
    ] = 0.1,
    test_path: Annotated[Path | None, typer.Option(help="Folder source: test image folder.")] = None,
    name: Annotated[str, typer.Option(help="Model name: <models>/<name>.onnx and .json.")] = "ferplus-cnn",
    models: Annotated[Path, typer.Option(help="Where models and cards go.")] = Path("models/expression"),
    epochs: Annotated[int, typer.Option(min=1)] = DEFAULTS.epochs,
    batch_size: Annotated[int, typer.Option(min=1)] = DEFAULTS.batch_size,
    learning_rate: Annotated[float, typer.Option(help="Peak learning rate.")] = DEFAULTS.learning_rate,
    seed: Annotated[int, typer.Option(min=0)] = DEFAULTS.seed,
    device: Annotated[Device, typer.Option(help="auto: CUDA when PyTorch sees it, else CPU.")] = Device.AUTO,
    collected: Annotated[
        Path | None, typer.Option(help="Also train on your takes under this root (FER+ source).")
    ] = None,
    collected_share: Annotated[
        float, typer.Option(help="About this share of training faces are yours, in (0, 0.9].")
    ] = 0.2,
    crop_scale: Annotated[float, typer.Option(help="--collected: face crop scale.")] = DEFAULT_CROP.scale,
    align: Annotated[bool, typer.Option("--align/--no-align", help="--collected: level the eyes.")] = False,
    split_seed: Annotated[int, typer.Option(min=0, help="--collected: seed of the split by take.")] = 0,
) -> None:
    """Train the expression CNN, export it to ONNX and write its model card next to it."""
    if not 0.0 < val_fraction <= MAX_VAL_FRACTION:
        message = f"--val-fraction must be in (0, {MAX_VAL_FRACTION}], got {val_fraction}"
        raise _fail(message)
    own = own_training(
        collected, share=collected_share, crop_scale=crop_scale, align=align, split_seed=split_seed
    )
    try:
        from vultus.learning.adapters.model_store import FileModelStore  # noqa: PLC0415
        from vultus.learning.adapters.onnx_scorer import OnnxExpressionScorer  # noqa: PLC0415
        from vultus.learning.adapters.torch.trainer import TorchExpressionTrainer  # noqa: PLC0415 - torch on demand
    except ImportError as error:
        raise _fail(_missing(error)) from error
    try:
        trainer = TorchExpressionTrainer(device.value)  # device first: fail before reading any data
        config = TrainingConfig(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed)
        job = training_job(
            source=source, path=path, val_path=val_path, val_fraction=val_fraction, test_path=test_path,
            name=name, config=config, own=own,
        )  # fmt: skip
        if device is Device.AUTO and trainer.device == "cpu":
            typer.echo("warning: PyTorch sees no CUDA device; training on the CPU will be slow")
        if job.test is job.validation:
            typer.echo("warning: no --test-path; the card's test metrics are the validation set's")
        typer.echo(
            f"training {name} on {trainer.device}: {len(job.train)} train / {len(job.validation)} validation"
        )
        card = train_model(
            job,
            trainer=trainer,
            scorer_for=OnnxExpressionScorer,
            store=FileModelStore(models),
            on_epoch=lambda report: _print_epoch(report, epochs),
        )
    except VultusError as error:
        raise _fail(str(error)) from error
    typer.echo(format_report(f"{card.model_file} on {card.test.split}", card.test.confusion))
    typer.echo(
        f"model {models / card.model_file} (sha256 {card.model_sha256}) and card {models / f'{name}.json'}"
    )
