"""WIR-01..07: `vlts run` reads each person's expression with the trained model (here the shade-coded ONNX
and its card), shows it, warns when there is no model and stops when the model or card is unusable."""

import logging
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from tests.face.expression_models import shade, write_expression_model
from tests.face.real_models import MODELS_DIR
from tests.fakes import RecordingWindow
from tests.onnx_models import end2end_detector, install
from tests.test_cli_run_faces import FACE, PERSON_ROW, FaceModels, frame, scene_of
from vultus.cli import run as run_module
from vultus.cli.app import app
from vultus.cli.run import expression_model_path, expression_reader, face_stage
from vultus.face.adapters.models import DEFAULT_EXPRESSION_MODEL
from vultus.face.application.ports import ExpressionClassifier
from vultus.output.domain import track_colour
from vultus.shared.domain import CorruptModelError, Expression, ExpressionReading
from vultus.tracking.adapters.models import PERSON_DETECTOR

runner = CliRunner()
HINT = "run: vlts train"
GOLDEN_FRAMES = 30
LABEL_BAND = (slice(62, 67), slice(110, 141))
"""Rows above the face box (y = 70), below the person box top edge (y = 60): where the label goes."""


@pytest.fixture
def people(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A models dir whose person model sees one person at (100, 60)-(150, 110) in every 160 x 120 frame, and
    whose face model finds that person's face at (110, 70)-(140, 100)."""
    models = tmp_path / "models"
    model = end2end_detector(416, np.array([PERSON_ROW], np.float32), np.zeros(1, np.int64))
    monkeypatch.setattr(run_module, "PERSON_DETECTOR", install(PERSON_DETECTOR, models, model))
    FaceModels(models, monkeypatch, [FACE])
    return models


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Every expression model `vlts run` opens, opened for real."""
    paths: list[Path] = []
    real = run_module.open_expression_classifier

    def recording(path: Path) -> ExpressionClassifier:
        paths.append(path)
        return real(path)

    monkeypatch.setattr(run_module, "open_expression_classifier", recording)
    return paths


def happy_image(tmp_path: Path) -> Path:
    """A 160 x 120 image whose person (and so the face crop) is the shade the model reads as happy."""
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[55:115, 95:155] = shade(Expression.HAPPY)
    path = tmp_path / "happy.png"
    cv2.imwrite(str(path), image)
    return path


def vlts(*args: str) -> tuple[int, str, str]:
    result = runner.invoke(app, ["run", *args])
    return result.exit_code, result.stdout, result.stderr


def on_video(golden_video: Path, models: Path, *extra: str) -> tuple[int, str, str]:
    return vlts(
        "--source", "video", "--path", str(golden_video), "--no-window", "--models-dir", str(models), *extra
    )


# Pure decisions (L-002) -----------------------------------------------------------------------------


def test_the_default_model_is_where_vlts_train_puts_it_under_the_models_dir(tmp_path: Path) -> None:
    assert expression_model_path(tmp_path, None) == tmp_path / "expression" / "ferplus-cnn.onnx"
    assert Path("expression/ferplus-cnn.onnx") == DEFAULT_EXPRESSION_MODEL


def test_an_explicit_model_path_wins(tmp_path: Path) -> None:
    assert expression_model_path(tmp_path, Path("elsewhere/m.onnx")) == Path("elsewhere/m.onnx")


def test_no_expressions_opens_nothing(tmp_path: Path, opened: list[Path]) -> None:
    write_expression_model(tmp_path, edit=lambda card: card.update(classes=[]))  # opening it would raise

    assert expression_reader(expressions=False, model=tmp_path / "ferplus-cnn.onnx") is None
    assert opened == []


def test_a_missing_model_is_one_warning_and_no_reader(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """WIR-03, warning asserted where it is logged (L-008)."""
    model = tmp_path / "expression" / "ferplus-cnn.onnx"

    with caplog.at_level(logging.WARNING):
        assert expression_reader(expressions=True, model=model) is None

    assert [r.getMessage() for r in caplog.records] == [
        f"expression reading is off: expression model is not at {model}; {HINT}"
    ]


def test_a_corrupt_card_raises(tmp_path: Path) -> None:
    """WIR-04."""
    model = write_expression_model(tmp_path, edit=lambda card: card.update(classes=[]))

    with pytest.raises(CorruptModelError, match=f"{HINT}$"):
        expression_reader(expressions=True, model=model)


def test_the_face_stage_reads_the_expression_of_each_face(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIR-01 through `face_stage`: the reader is built and attached."""
    FaceModels(tmp_path, monkeypatch, [FACE])
    model = write_expression_model(tmp_path / "expression")
    image = frame()
    image.image[55:115, 95:155] = shade(Expression.SAD)

    with ExitStack() as stack:
        stage = face_stage(
            faces=True,
            landmarks=False,
            people=True,
            models_dir=tmp_path,
            stack=stack,
            reader=lambda: expression_reader(expressions=True, model=model),
        )

    assert stage is not None
    (person,) = stage.attach(image, scene_of(image).people)
    assert person.face is not None
    assert person.face.expression is not None
    assert person.face.expression.expression is Expression.SAD


def test_without_a_face_detector_the_expression_model_is_never_opened(
    tmp_path: Path, opened: list[Path]
) -> None:
    """WIR-05: no faces to read, nothing to open (YuNet is missing here)."""
    with ExitStack() as stack:
        stage = face_stage(
            faces=True,
            landmarks=False,
            people=True,
            models_dir=tmp_path,
            stack=stack,
            reader=lambda: expression_reader(expressions=True, model=tmp_path / "m.onnx"),
        )

    assert stage is None
    assert opened == []


# vlts run, end to end ------------------------------------------------------------------------------


def test_vlts_run_shows_each_persons_smoothed_reading(
    tmp_path: Path, people: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIR-01: the window receives the person with the reading the model gives their face."""
    write_expression_model(people / "expression")
    RecordingWindow.reset()
    monkeypatch.setattr(run_module, "LiveWindow", RecordingWindow)

    code, stdout, _ = vlts(
        "--source", "image", "--path", str(happy_image(tmp_path)), "--models-dir", str(people)
    )

    assert code == 0, stdout
    [analysis] = RecordingWindow.shown
    [person] = analysis.people
    assert person.face is not None
    assert person.face.expression is not None
    assert person.face.expression.expression is Expression.HAPPY
    assert person.face.expression.confidence > 0.999


def test_vlts_run_reads_the_model_given_by_path(
    tmp_path: Path, people: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--expression-model` replaces the default location."""
    model = write_expression_model(tmp_path / "elsewhere", name="mine")
    RecordingWindow.reset()
    monkeypatch.setattr(run_module, "LiveWindow", RecordingWindow)
    image = str(happy_image(tmp_path))

    code, _, _ = vlts(
        "--source", "image", "--path", image, "--models-dir", str(people), "--expression-model", str(model)
    )

    assert code == 0
    [analysis] = RecordingWindow.shown
    assert analysis.people[0].face is not None
    assert analysis.people[0].face.expression is not None


def label_pixels(record: Path) -> int:
    """Pixels in the label band, over the recording, close to track 1's colour."""
    capture = cv2.VideoCapture(str(record))
    count = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        band = np.asarray(image).astype(int)[LABEL_BAND]
        count += int((np.abs(band - np.array(track_colour(1))).max(axis=2) < 60).sum())
    capture.release()
    return count


def test_vlts_run_draws_the_label_above_the_face_only_when_reading(
    golden_video: Path, people: Path, tmp_path: Path
) -> None:
    """WIR-02: the same run with and without expressions differs by the label above the face box."""
    write_expression_model(people / "expression")
    with_label, without = tmp_path / "with.avi", tmp_path / "without.avi"

    assert on_video(golden_video, people, "--record", str(with_label))[0] == 0
    assert on_video(golden_video, people, "--record", str(without), "--no-expressions")[0] == 0

    assert label_pixels(without) == 0
    assert label_pixels(with_label) > GOLDEN_FRAMES * 10


def test_vlts_run_without_a_trained_model_warns_once_and_runs_on(
    golden_video: Path, people: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """WIR-03: exit 0, one warning ending with the train hint."""
    with caplog.at_level(logging.WARNING):
        code, stdout, _ = on_video(golden_video, people)

    assert code == 0, stdout
    model = people / "expression" / "ferplus-cnn.onnx"
    assert [r.getMessage() for r in caplog.records] == [
        f"expression reading is off: expression model is not at {model}; {HINT}"
    ]


def test_vlts_run_with_an_unusable_card_exits_1_before_opening_the_source(
    golden_video: Path, people: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIR-04."""
    write_expression_model(people / "expression", edit=lambda card: card.update(classes=[]))
    sources: list[Path] = []
    monkeypatch.setattr(run_module, "VideoFileSource", sources.append)

    code, _, stderr = on_video(golden_video, people)

    assert code == 1
    assert stderr.startswith(
        f"vlts: error: expression model card {people / 'expression' / 'ferplus-cnn.json'}"
    )
    assert stderr.rstrip().endswith(HINT)
    assert sources == []


@pytest.mark.parametrize("option", ["--no-expressions", "--no-faces", "--no-detect"])
def test_vlts_run_without_faces_to_read_never_opens_the_expression_model(
    golden_video: Path, people: Path, opened: list[Path], option: str
) -> None:
    """WIR-05: an unusable card would stop the run if it were opened."""
    write_expression_model(people / "expression", edit=lambda card: card.update(classes=[]))

    code, stdout, _ = on_video(golden_video, people, option)

    assert code == 0, stdout
    assert opened == []


def test_vlts_run_reads_expressions_with_bytetrack(
    golden_video: Path, people: Path, opened: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIR-07: the real tracker's ids key the smoothing; every frame after confirmation has a reading."""
    write_expression_model(people / "expression")
    readings: list[ExpressionReading | None] = []
    real = run_module.FaceStage.attach

    def spy(stage: run_module.FaceStage, *args: object) -> object:
        people_seen = real(stage, *args)  # pyright: ignore[reportArgumentType]
        readings.extend(p.face.expression if p.face else None for p in people_seen)
        return people_seen

    monkeypatch.setattr(run_module.FaceStage, "attach", spy)
    code, stdout, _ = on_video(golden_video, people)

    assert code == 0, stdout
    assert opened == [people / "expression" / "ferplus-cnn.onnx"]
    assert readings
    assert all(reading is not None for reading in readings)


def test_vlts_help_imports_no_runtime() -> None:
    """WIR-06: neither help loads ONNX Runtime, SciPy or MediaPipe."""
    code = (
        "import sys\nfrom typer.testing import CliRunner\nfrom vultus.cli.app import app\n"
        "for args in (['--help'], ['run', '--help']):\n"
        "    assert CliRunner().invoke(app, args).exit_code == 0, args\n"
        "print(sorted(m for m in ('onnxruntime', 'scipy', 'mediapipe') if m in sys.modules))"
    )

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603

    assert result.stdout.strip() == "[]"


@pytest.mark.heavy
def test_vlts_run_opens_the_real_trained_model_and_its_card(
    golden_image: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """WIR-01/04 on the real models (`VLTS_MODELS_DIR`): the trained model and its card are accepted."""
    models = MODELS_DIR
    if not (models / DEFAULT_EXPRESSION_MODEL).is_file():
        pytest.skip(f"no trained model under {models}; {HINT}")

    with caplog.at_level(logging.WARNING):
        code, stdout, stderr = vlts(
            "--source", "image", "--path", str(golden_image), "--no-window", "--models-dir", str(models)
        )

    assert code == 0, stdout + stderr
    assert [r.getMessage() for r in caplog.records if "expression" in r.getMessage()] == []
