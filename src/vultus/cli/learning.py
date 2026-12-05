"""`vlts dataset …`, `vlts train`, `vlts evaluate`: wiring for the learning context.

Heavy libraries (pyarrow, onnxruntime, torch) are imported inside the commands that need them, so `vlts
--help` and every other command stay light and work without the `train` extra (TRN-01).
"""

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from vultus.learning.adapters.image_folder import ImageFolderDataset
from vultus.learning.adapters.npz_dataset import NpzLabelledDataset
from vultus.learning.application.datasets import materialise
from vultus.learning.application.errors import DatasetError
from vultus.learning.application.evaluation import evaluate as evaluate_model
from vultus.learning.application.ports import LabelledDataset
from vultus.learning.domain import ConfusionMatrix
from vultus.shared.domain import Expression, VultusError

_TRAIN_EXTRA_HINT = "install the train extra: uv sync --extra train"
FERPLUS_ROOT = Path("data/ferplus")


class Source(StrEnum):
    FERPLUS = "ferplus"
    FOLDER = "folder"


class Split(StrEnum):
    TRAIN = "train"
    VALID = "valid"
    TEST = "test"


def register(app: typer.Typer) -> None:
    dataset = typer.Typer(help="Download and prepare expression datasets.", no_args_is_help=True)
    dataset.command("ferplus")(ferplus)
    app.add_typer(dataset, name="dataset")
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
