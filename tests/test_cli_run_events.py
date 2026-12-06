"""EVT-01, EVT-04..06: `vlts run --events PATH` writes one JSON line per analysed frame, closes the file on
every way out, and refuses a path it cannot write."""

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tests.face.expression_models import write_expression_model
from tests.onnx_models import end2end_detector, install
from tests.test_cli_run_faces import FACE, PERSON_ROW, FaceModels
from vultus.cli import run as run_module
from vultus.cli.app import app
from vultus.output.adapters.jsonl import JsonlEventSink
from vultus.output.domain import EVENTS_SCHEMA
from vultus.shared.domain import Frame, InvalidFrameError
from vultus.tracking.adapters.models import PERSON_DETECTOR

runner = CliRunner()
GOLDEN_FRAMES = 30


@pytest.fixture
def people(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Models for one person with one face in every golden frame, and a trained (shade) expression model."""
    models = tmp_path / "models"
    model = end2end_detector(416, np.array([PERSON_ROW], np.float32), np.zeros(1, np.int64))
    monkeypatch.setattr(run_module, "PERSON_DETECTOR", install(PERSON_DETECTOR, models, model))
    FaceModels(models, monkeypatch, [FACE])
    write_expression_model(models / "expression")
    return models


def vlts_run(golden_video: Path, models: Path, events: Path) -> tuple[int, str, str]:
    args = ["run", "--source", "video", "--path", str(golden_video), "--no-window"]
    result = runner.invoke(app, [*args, "--models-dir", str(models), "--events", str(events)])
    return result.exit_code, result.stdout, result.stderr


def lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_one_line_per_frame_in_order_replacing_an_existing_file(
    golden_video: Path, people: Path, tmp_path: Path
) -> None:
    """EVT-01, EVT-05 (overwrite): 30 golden frames, 30 lines, frame_index 0..29."""
    events = tmp_path / "events.jsonl"
    events.write_text("old content\n" * 100, encoding="utf-8")

    code, stdout, _ = vlts_run(golden_video, people, events)

    assert code == 0, stdout
    records = lines(events)
    assert [record["frame_index"] for record in records] == list(range(GOLDEN_FRAMES))
    assert {record["schema"] for record in records} == {EVENTS_SCHEMA}


def test_the_timeline_carries_each_persons_face_and_reading(
    golden_video: Path, people: Path, tmp_path: Path
) -> None:
    """EVT-01 end to end: what the screen shows is what the file says."""
    events = tmp_path / "events.jsonl"

    assert vlts_run(golden_video, people, events)[0] == 0

    with_people = [record for record in lines(events) if record["people"]]
    assert with_people
    person = with_people[-1]["people"][0]  # pyright: ignore[reportIndexIssue, reportUnknownVariableType]
    assert person["face"]["box"] == [110.0, 70.0, 140.0, 100.0]  # pyright: ignore[reportIndexIssue]
    assert person["face"]["expression"] in {"angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"}  # pyright: ignore[reportIndexIssue]


def test_a_missing_directory_is_created(golden_video: Path, people: Path, tmp_path: Path) -> None:
    """EVT-05 (amended): `--events runs/a/events.jsonl` works without creating `runs/a` first."""
    events = tmp_path / "runs" / "a" / "events.jsonl"

    code, stdout, _ = vlts_run(golden_video, people, events)

    assert code == 0, stdout
    assert len(lines(events)) == GOLDEN_FRAMES


def test_a_directory_that_cannot_be_created_is_a_usage_error_before_anything_opens(
    golden_video: Path, people: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EVT-05: a file where the directory should be: exit 2, no model or source opened."""
    opened: list[str] = []
    monkeypatch.setattr(run_module, "person_analysis", lambda **_: opened.append("models"))  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a directory", encoding="utf-8")

    code, _, stderr = vlts_run(golden_video, people, blocker / "events.jsonl")

    assert code == 2
    assert "--events" in stderr
    assert "cannot create directory" in stderr
    assert opened == []


def test_a_path_that_cannot_be_written_exits_1_naming_it(
    golden_video: Path, people: Path, tmp_path: Path
) -> None:
    """EVT-06: a directory is not a writable file."""
    code, _, stderr = vlts_run(golden_video, people, tmp_path)

    assert code == 1
    assert stderr.startswith(f"vlts: error: cannot write events to {tmp_path}: ")


class FailingSource:
    """Three frames, then `error` from `read`; remembers being closed."""

    def __init__(self, error: BaseException) -> None:
        self._error = error
        self._index = 0

    def read(self) -> Frame | None:
        if self._index == 3:
            raise self._error
        self._index += 1
        return Frame(self._index - 1, (self._index - 1) / 30, np.zeros((120, 160, 3), dtype=np.uint8))

    def close(self) -> None: ...


@pytest.mark.parametrize("ending", [(InvalidFrameError("broken frame"), 1), (KeyboardInterrupt(), 130)])
def test_the_timeline_is_complete_up_to_an_error_or_ctrl_c(
    golden_video: Path,
    people: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: tuple[BaseException, int],
) -> None:
    """EVT-04: the file is closed on every way out and keeps every frame analysed before it."""
    error, exit_code = ending
    monkeypatch.setattr(run_module, "VideoFileSource", lambda _: FailingSource(error))  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    events = tmp_path / "events.jsonl"

    code, _, _ = vlts_run(golden_video, people, events)

    assert code == exit_code
    assert [record["frame_index"] for record in lines(events)] == [0, 1, 2]


class ClosingSink(JsonlEventSink):
    """The real sink, counting how often the run closes it."""

    closes: list[Path] = []  # noqa: RUF012 - class-wide registry, reset per test

    def close(self) -> None:
        ClosingSink.closes.append(self.path)
        super().close()


@pytest.mark.parametrize(
    "ending", [(None, 0), (InvalidFrameError("broken frame"), 1), (KeyboardInterrupt(), 130)], ids=str
)
def test_the_run_closes_the_timeline_on_every_way_out(
    golden_video: Path,
    people: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: tuple[BaseException | None, int],
) -> None:
    """EVT-04: normal end, error (exit 1) and Ctrl+C (exit 130) all close the sink."""
    error, exit_code = ending
    ClosingSink.closes = []
    monkeypatch.setattr(run_module, "JsonlEventSink", ClosingSink)
    if error is not None:
        monkeypatch.setattr(run_module, "VideoFileSource", lambda _: FailingSource(error))  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    events = tmp_path / "events.jsonl"

    code, _, _ = vlts_run(golden_video, people, events)

    assert code == exit_code
    assert ClosingSink.closes == [events]
