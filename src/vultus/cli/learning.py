"""`vlts dataset …`, `vlts train`, `vlts evaluate`: wiring for the learning context.

Heavy libraries (pyarrow, onnxruntime, torch) are imported inside the commands that need them, so `vlts
--help` and every other command stay light and work without the `train` extra (TRN-01).
"""

from pathlib import Path
from typing import Annotated

import typer

from vultus.shared.domain import Expression, VultusError

_TRAIN_EXTRA_HINT = "install the train extra: uv sync --extra train"


def register(app: typer.Typer) -> None:
    dataset = typer.Typer(help="Download and prepare expression datasets.", no_args_is_help=True)
    dataset.command("ferplus")(ferplus)
    app.add_typer(dataset, name="dataset")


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
