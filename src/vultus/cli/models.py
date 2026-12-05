"""`vlts models pull [NAME...]` and `vlts models list`: the pretrained models every stage needs (FR-10).

The catalogue is assembled here, in the composition root, from the assets each context's adapters declare.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated

import typer

from vultus.cli.run import INTERRUPTED
from vultus.face.adapters.landmarks import FACE_LANDMARKER
from vultus.face.adapters.yunet import YUNET
from vultus.shared.adapters.model_files import DEFAULT_MODELS_DIR, HttpsModelFiles
from vultus.shared.application.models import PullAction, pull_models
from vultus.shared.application.ports import ModelFiles
from vultus.shared.domain import ModelCatalogue, UnknownModelError
from vultus.tracking.adapters.models import PERSON_DETECTOR

CATALOGUE = ModelCatalogue((PERSON_DETECTOR, YUNET, FACE_LANDMARKER))

ModelsDir = Annotated[
    Path,
    typer.Option(
        "--models-dir",
        envvar="VLTS_MODELS_DIR",
        help="Where pretrained models live (env VLTS_MODELS_DIR).",
    ),
]
"""A plain alias, not a `type` statement: Typer reads the option only through `Annotated` itself."""


def run_pull(
    catalogue: ModelCatalogue,
    names: Sequence[str],
    files: ModelFiles,
    models_dir: Path,
    echo: Callable[[str], None],
) -> int:
    """Pull the named models (all when none is named), one line per model; the exit code (MOD-01..06).

    Raises `UnknownModelError` before any download when a name is not catalogued.
    """
    assets = catalogue.select(names)
    outcomes = pull_models(
        assets, files, on_fetch=lambda asset: echo(f"{asset.name}: downloading {asset.url}")
    )
    for outcome in outcomes:
        name = outcome.asset.name
        if outcome.action is PullAction.FAILED:
            echo(f"{name}: failed: {outcome.error}")
        else:
            echo(f"{name}: {outcome.action.value} {outcome.asset.path_in(models_dir)}")
    return 1 if any(outcome.action is PullAction.FAILED for outcome in outcomes) else 0


def list_lines(catalogue: ModelCatalogue, files: ModelFiles, models_dir: Path) -> list[str]:
    """One line per catalogued model: name, status, licence, path (MOD-07). No network."""
    width = max((len(name) for name in catalogue.names), default=0) + 2
    return [
        f"{asset.name:<{width}}{files.status(asset).value:<9}{asset.license:<12}{asset.path_in(models_dir)}"
        for asset in catalogue.assets
    ]


def pull(
    names: Annotated[list[str] | None, typer.Argument(help="Models to pull (default: all of them).")] = None,
    models_dir: ModelsDir = DEFAULT_MODELS_DIR,
) -> None:
    """Download pretrained models from their official sources and verify their SHA-256."""
    try:
        code = run_pull(CATALOGUE, names or [], HttpsModelFiles(models_dir), models_dir, typer.echo)
    except UnknownModelError as error:
        raise typer.BadParameter(str(error), param_hint="NAMES") from error
    except KeyboardInterrupt:
        typer.echo("interrupted", err=True)
        raise typer.Exit(INTERRUPTED) from None
    raise typer.Exit(code)


def list_models(models_dir: ModelsDir = DEFAULT_MODELS_DIR) -> None:
    """Show each pretrained model: present, missing or corrupt, its licence and where it goes."""
    for line in list_lines(CATALOGUE, HttpsModelFiles(models_dir), models_dir):
        typer.echo(line)


def register(app: typer.Typer) -> None:
    models = typer.Typer(help="Pull and list the pretrained models.", no_args_is_help=True)
    models.command("pull")(pull)
    models.command("list")(list_models)
    app.add_typer(models, name="models")
