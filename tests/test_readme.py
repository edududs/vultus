"""USE-01: every `vlts` command the README shows exists and lists every option the README gives it."""

import re
import shlex
from pathlib import Path

import pytest
from typer.testing import CliRunner

from vultus.cli.app import app

README = Path(__file__).resolve().parents[1] / "README.md"
BLOCK = re.compile(r"```console\n(.*?)```", re.DOTALL)
runner = CliRunner()


def shown_commands() -> list[list[str]]:
    """The arguments of each `uv run vlts …` line in the README console blocks (no prompt, no comment)."""
    commands: list[list[str]] = []
    for block in BLOCK.findall(README.read_text(encoding="utf-8")):
        for line in block.splitlines():
            line = line.removeprefix("$ ").split("  #")[0].strip()  # noqa: PLW2901 - normalising the line
            if line.startswith("uv run vlts"):
                commands.append(shlex.split(line)[3:])
    return commands


def command_and_options(args: list[str]) -> tuple[list[str], list[str]]:
    words: list[str] = []
    for arg in args:
        if arg.startswith("-"):
            break
        words.append(arg)
    options = [arg.split("=")[0] for arg in args if arg.startswith("--")]
    return words, options


COMMANDS = shown_commands()


def test_the_readme_shows_the_end_to_end_flow_in_order() -> None:
    """USE-01: models pull -> dataset ferplus -> train -> run --events."""
    flow = [" ".join(command_and_options(args)[0]) for args in COMMANDS]
    steps = ["models pull", "dataset ferplus", "train", "run"]
    positions = [flow.index(step) for step in steps]
    assert positions == sorted(positions)
    assert any(args[0] == "run" and "--events" in args for args in COMMANDS if args)
    shown = {option for args in COMMANDS for option in command_and_options(args)[1]}
    assert {"--expression-model", "--no-expressions"} <= shown


@pytest.mark.parametrize("args", COMMANDS, ids=" ".join)
def test_each_command_exists_and_lists_every_option_shown(args: list[str]) -> None:
    words, options = command_and_options(args)

    result = runner.invoke(app, [*words, "--help"], env={"COLUMNS": "200"}, terminal_width=200)

    assert result.exit_code == 0, result.output
    for option in options:
        assert re.search(rf"{re.escape(option)}\b", result.output), f"vlts {' '.join(words)} has no {option}"


def test_the_readme_says_expression_never_emotion_outside_its_ad_001_notes() -> None:
    """AD-001: the README says emotion or feeling only where it says Vultus does not read them."""
    text = README.read_text(encoding="utf-8")
    note = re.compile(
        r"## Expression, not feeling\n.*?(?=\n## )|- \*\*Expression is not feeling\*\*[^\n]*", re.DOTALL
    )
    notes = note.findall(text)

    assert (
        len(notes) == 2
    )  # the intro section and the limits bullet: the guard would pass vacuously without them
    assert not re.search(r"emotion|feel|sentiment", note.sub("", text), re.IGNORECASE)
