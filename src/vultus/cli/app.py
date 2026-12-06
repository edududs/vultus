import logging
from typing import Annotated

import typer

from vultus import __version__
from vultus.cli.doctor import doctor
from vultus.cli.run import run

from .collect import register as register_collect
from .compare import register as register_compare
from .learning import register as register_learning
from .models import register as register_models

app = typer.Typer(name="vlts", help="Vultus: people, tracks and facial expressions in a scene.")


def _print_version(requested: bool) -> None:  # noqa: FBT001 - Typer passes the flag value positionally
    if requested:
        typer.echo(f"vultus {__version__}")
        raise typer.Exit


@app.callback(invoke_without_command=True)
def root(
    *,
    _version: Annotated[
        bool,
        typer.Option("--version", help="Print the version and exit.", callback=_print_version, is_eager=True),
    ] = False,
) -> None:
    """Vultus reads expressions, never feelings."""


app.command()(run)
app.command()(doctor)


register_learning(app)
register_collect(app)
register_compare(app)
register_models(app)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="vlts: %(levelname)s: %(message)s")
    app()
