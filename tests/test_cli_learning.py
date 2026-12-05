"""CLI wiring of the learning context."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tests.fakes import SHADE_STEP
from tests.learning.shade_model import write_shade_model
from tests.learning.test_datasets import write_image
from vultus.cli.app import app
from vultus.learning.adapters.npz_dataset import save_split
from vultus.learning.domain import LabelledArrays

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


def shade_folder(root: Path, shades: dict[str, list[int]]) -> Path:
    for name, values in shades.items():
        for i, value in enumerate(values):
            write_image(root / name / f"{i}.png", np.full((48, 48), SHADE_STEP * value, dtype=np.uint8))
    return root


def test_evaluate_prints_accuracy_per_class_metrics_and_the_matrix_for_a_folder(tmp_path: Path) -> None:
    model = write_shade_model(tmp_path / "m.onnx")
    root = shade_folder(tmp_path / "faces", {"angry": [0, 0], "happy": [3], "neutral": [6, 3]})
    result = runner.invoke(
        app, ["evaluate", "--model", str(model), "--source", "folder", "--path", str(root)]
    )
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == f"m.onnx on folder {root}: 5 samples"
    assert lines[1].split()[:2] == ["accuracy", "0.8000"]
    rows = {line.split()[0]: line.split()[1:] for line in lines[4:11]}
    assert rows["neutral"] == ["1.0000", "0.5000", "0.6667", "2"]  # precision, recall, f1, support
    assert rows["happy"] == ["0.5000", "1.0000", "0.6667", "1"]
    matrix = {line.split()[0]: line.split()[1:] for line in lines[14:]}
    assert matrix["neutral"] == ["0", "0", "0", "1", "0", "0", "1"]  # one neutral read as happy


def test_evaluate_reads_a_prepared_ferplus_split(tmp_path: Path) -> None:
    model = write_shade_model(tmp_path / "m.onnx")
    images = np.stack([np.full((48, 48), SHADE_STEP * c, dtype=np.uint8) for c in (1, 2)])
    save_split(tmp_path / "valid.npz", LabelledArrays(images, np.array([1, 2], dtype=np.int64)))
    args = ["evaluate", "--model", str(model), "--path", str(tmp_path), "--split", "valid"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0] == "m.onnx on ferplus/valid: 2 samples"
    assert "accuracy 1.0000" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["--source", "folder"],  # folder without --path
        ["--source", "folder", "--path", "missing-folder"],
        ["--path", "missing-folder"],  # no prepared split there
    ],
)
def test_evaluate_fails_with_a_message_on_a_bad_dataset(tmp_path: Path, args: list[str]) -> None:
    model = write_shade_model(tmp_path / "m.onnx")
    result = runner.invoke(app, ["evaluate", "--model", str(model), *args])
    assert result.exit_code == 1
    assert "error:" in result.output


def test_evaluate_fails_with_a_message_on_a_bad_model(tmp_path: Path) -> None:
    root = shade_folder(tmp_path / "faces", {"angry": [0]})
    args = ["evaluate", "--model", str(tmp_path / "none.onnx"), "--source", "folder", "--path", str(root)]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "no model at" in result.output
