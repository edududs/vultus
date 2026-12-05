"""CLI wiring of the learning context."""

import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from vultus.cli.app import app

runner = CliRunner()


def test_help_lists_the_learning_commands() -> None:
    result = runner.invoke(app, ["dataset", "--help"])
    assert result.exit_code == 0
    assert "ferplus" in result.output


def test_help_and_version_do_not_import_heavy_libraries() -> None:
    """TRN-01: torch (and pyarrow, onnxruntime) load only inside the commands that need them."""
    probe = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from vultus.cli.app import app\n"
        "for args in (['--help'], ['--version'], ['dataset', '--help']):\n"
        "    assert CliRunner().invoke(app, args).exit_code == 0, args\n"
        "print(sorted(m for m in ('torch', 'pyarrow', 'onnxruntime') if m in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)  # noqa: S603 - our own interpreter and code
    assert result.stdout.strip() == "[]"


@pytest.mark.heavy
def test_dataset_ferplus_prepares_the_real_splits_and_prints_counts(tmp_path: Path) -> None:
    result = runner.invoke(app, ["dataset", "ferplus", "--raw", "data/raw", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[1].split()[:3] == ["train", "28709", "24941"]
    assert any(line.split()[:3] == ["test", "3589", "3137"] for line in lines)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "manifest.json", "test.npz", "train.npz", "valid.npz"
    ]  # fmt: skip
