"""Command-line pieces several commands share."""

from pathlib import Path
from typing import Annotated

import typer

INTERRUPTED = 130
"""Conventional exit code after Ctrl+C (128 + SIGINT)."""

ModelsDir = Annotated[
    Path,
    typer.Option(
        "--models-dir",
        envvar="VLTS_MODELS_DIR",
        help="Where pretrained models live (env VLTS_MODELS_DIR).",
    ),
]
"""A plain alias, not a `type` statement: Typer reads the option only through `Annotated` itself."""
