from typing import Annotated

import typer

from vultus import __version__

app = typer.Typer(name="vlts", help="Vultus: people, tracks and facial expressions in a scene.")


def _print_version(requested: bool) -> None:  # noqa: FBT001 - Typer passes the flag value positionally
    if requested:
        typer.echo(f"vultus {__version__}")
        raise typer.Exit


@app.callback(invoke_without_command=True)
def root(
    *,
    version: Annotated[
        bool,
        typer.Option("--version", help="Print the version and exit.", callback=_print_version, is_eager=True),
    ] = False,
) -> None:
    """Vultus reads expressions, never feelings."""
    del version  # handled by the eager callback


def main() -> None:
    app()
