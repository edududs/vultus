"""`vlts models pull` / `vlts models list` (MOD-01..08): output lines, exit codes, models directory."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.fakes import InMemoryModelFiles
from tests.onnx_models import install
from vultus.cli import models as models_module
from vultus.cli.app import app
from vultus.cli.models import CATALOGUE, list_lines, run_pull
from vultus.shared.domain import AssetStatus, ModelAsset, ModelCatalogue, UnknownModelError
from vultus.tracking.adapters.models import PERSON_DETECTOR

runner = CliRunner()
MODELS = Path("models")


def asset(name: str) -> ModelAsset:
    return ModelAsset(name, f"https://example.org/{name}.onnx", "a" * 64, f"{name}.onnx", "MIT")


TWO = ModelCatalogue((asset("person"), asset("face")))


def test_pull_prints_one_line_per_model_and_exits_zero() -> None:
    files = InMemoryModelFiles({"face": AssetStatus.PRESENT})
    lines: list[str] = []

    code = run_pull(TWO, [], files, MODELS, lines.append)

    assert code == 0
    assert lines == [
        "person: downloading https://example.org/person.onnx",
        f"person: downloaded {MODELS / 'person' / 'person.onnx'}",
        f"face: present {MODELS / 'face' / 'face.onnx'}",
    ]


def test_pull_reports_the_failed_model_and_exits_one_after_the_others() -> None:
    files = InMemoryModelFiles({}, failing=["person"])
    lines: list[str] = []

    code = run_pull(TWO, [], files, MODELS, lines.append)

    assert code == 1
    assert "person: failed: cannot download https://example.org/person.onnx: unreachable" in lines
    assert lines[-1] == f"face: downloaded {MODELS / 'face' / 'face.onnx'}"


def test_pull_of_an_unknown_name_downloads_nothing() -> None:
    files = InMemoryModelFiles({})

    with pytest.raises(UnknownModelError):
        run_pull(TWO, ["face", "nope"], files, MODELS, print)

    assert files.fetched == []


def test_pull_of_named_models_only_pulls_those() -> None:
    files = InMemoryModelFiles({})

    run_pull(TWO, ["face"], files, MODELS, lambda _: None)

    assert files.fetched == ["face"]


def test_list_shows_name_status_licence_and_path_of_each_model() -> None:
    files = InMemoryModelFiles({"person": AssetStatus.CORRUPT})

    lines = list_lines(TWO, files, MODELS)

    assert [line.split() for line in lines] == [
        ["person", "corrupt", "MIT", str(MODELS / "person" / "person.onnx")],
        ["face", "missing", "MIT", str(MODELS / "face" / "face.onnx")],
    ]


def test_models_list_on_an_empty_directory_shows_every_model_missing(tmp_path: Path) -> None:
    result = runner.invoke(app, ["models", "list", "--models-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    rows = [line.split(maxsplit=3) for line in result.output.splitlines()]
    assert [row[:3] for row in rows] == [[a.name, "missing", a.license] for a in CATALOGUE.assets]
    assert rows[0][3] == str(tmp_path / "person-yolox-tiny" / "yolox_tiny_humanart.onnx")


def test_models_pull_of_an_unknown_name_is_a_usage_error_listing_the_known_ones(tmp_path: Path) -> None:
    result = runner.invoke(app, ["models", "pull", "nope", "--models-dir", str(tmp_path)])

    assert result.exit_code == 2
    assert "nope" in result.output
    assert "person-yolox-tiny" in result.output
    assert not any(tmp_path.iterdir())


def test_the_models_directory_comes_from_the_environment(tmp_path: Path) -> None:
    path = CATALOGUE.assets[0].path_in(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not the pinned model")

    result = runner.invoke(app, ["models", "list"], env={"VLTS_MODELS_DIR": str(tmp_path)})

    assert result.exit_code == 0, result.output
    assert result.output.split()[:2] == ["person-yolox-tiny", "corrupt"]


def test_the_catalogue_offers_the_face_models() -> None:
    assert CATALOGUE.names[1:] == ("yunet", "face-landmarker")


def present_in(models_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The person model, re-pinned to stand-in bytes already in `models_dir`: pulling it needs no network."""
    pinned = install(PERSON_DETECTOR, models_dir, b"w")
    monkeypatch.setattr(models_module, "CATALOGUE", ModelCatalogue((pinned,)))
    return PERSON_DETECTOR.path_in(models_dir)


def test_models_pull_looks_in_the_models_dir_option(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = present_in(tmp_path, monkeypatch)

    result = runner.invoke(app, ["models", "pull", "--models-dir", str(tmp_path)])

    assert (result.exit_code, result.output) == (0, f"person-yolox-tiny: present {path}\n")


def test_models_pull_looks_in_the_models_dir_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = present_in(tmp_path, monkeypatch)

    result = runner.invoke(app, ["models", "pull"], env={"VLTS_MODELS_DIR": str(tmp_path)})

    assert (result.exit_code, result.output) == (0, f"person-yolox-tiny: present {path}\n")
