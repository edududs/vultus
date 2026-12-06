"""RUN-01..05: `vlts run` attaches faces (and, with `--landmarks`, landmarks) to the people it detects,
warns when a face model is missing and stops when one is corrupt. Face models are stand-ins re-pinned in place
of the real ones and opened through fakes (no weights, no MediaPipe in the fast gate)."""

import logging
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from tests.fakes import ScriptedFaceDetector, ScriptedFitter
from tests.onnx_models import end2end_detector, install
from vultus.cli import run as run_module
from vultus.cli.app import app
from vultus.cli.run import face_stage, with_faces
from vultus.face.adapters.landmarks import FACE_LANDMARKER, CroppingFaceLandmarker
from vultus.face.adapters.yunet import YUNET
from vultus.face.application.ports import FaceDetector
from vultus.face.domain import Face
from vultus.output.domain import track_colour
from vultus.shared.domain import (
    BoundingBox,
    CorruptModelError,
    Frame,
    PersonObservation,
    SceneAnalysis,
)
from vultus.tracking.adapters.models import PERSON_DETECTOR

runner = CliRunner()
YUNET_HINT = "run: vlts models pull yunet"
LANDMARKER_HINT = "run: vlts models pull face-landmarker"
GOLDEN_FRAMES = 30
# the synthetic person model boxes (100, 60)-(150, 110) in every 160 x 120 golden frame (test_cli_run_people)
PERSON_ROW = [260.0, 156.0, 390.0, 286.0, 0.9]
PERSON_BOX = BoundingBox(100, 60, 150, 110)
FACE = Face(BoundingBox(110, 70, 140, 100), 0.95, np.zeros((5, 2), dtype=np.float32))  # the person's head
STRAY = Face(BoundingBox(10, 10, 30, 30), 0.95, np.zeros((5, 2), dtype=np.float32))  # outside every person
CENTRED = np.array([[0.4, 0.4], [0.6, 0.6]], dtype=np.float32)


class FaceModels:
    """Face models re-pinned to stand-in bytes under `models_dir`, opened as fakes that record what
    happened."""

    def __init__(self, models_dir: Path, monkeypatch: pytest.MonkeyPatch, faces: list[Face]) -> None:
        self.fitter = ScriptedFitter(CENTRED)
        self.opened: list[str] = []
        self._faces = faces
        monkeypatch.setattr(run_module, "YUNET", install(YUNET, models_dir, b"yunet"))
        monkeypatch.setattr(run_module, "FACE_LANDMARKER", install(FACE_LANDMARKER, models_dir, b"task"))
        monkeypatch.setattr(run_module, "open_face_detector", self.open_detector)
        monkeypatch.setattr(run_module, "open_face_landmarker", self.open_landmarker)

    def open_detector(self, path: Path) -> FaceDetector:
        self.opened.append(path.name)
        return ScriptedFaceDetector(dict.fromkeys(range(GOLDEN_FRAMES), self._faces))

    def open_landmarker(self, path: Path) -> CroppingFaceLandmarker:
        self.opened.append(path.name)
        return CroppingFaceLandmarker(self.fitter)


def corrupt(models_dir: Path, *names: str) -> None:
    for asset in (YUNET, FACE_LANDMARKER):
        if asset.name in names:
            path = asset.path_in(models_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"not the pinned model")


def scene_of(frame: Frame) -> SceneAnalysis:
    return SceneAnalysis(frame.index, frame.timestamp, (PersonObservation(4, PERSON_BOX, None),))


def frame(index: int = 0) -> Frame:
    return Frame(index, index / 30, np.zeros((120, 160, 3), dtype=np.uint8))


# face_stage: what gets opened (RUN-01..04) -----------------------------------------------------------


def test_default_options_build_faces_without_landmarks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = FaceModels(tmp_path, monkeypatch, [FACE])

    with ExitStack() as stack:
        stage = face_stage(faces=True, landmarks=False, people=True, models_dir=tmp_path, stack=stack)

    assert stage is not None
    assert models.opened == [YUNET.filename]
    (person,) = stage.attach(frame(), scene_of(frame()).people)
    assert person.face is not None
    assert person.face.box == FACE.box
    assert person.face.landmarks is None


def test_landmarks_add_the_mediapipe_stage_closed_with_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = FaceModels(tmp_path, monkeypatch, [FACE])

    with ExitStack() as stack:
        stage = face_stage(faces=True, landmarks=True, people=True, models_dir=tmp_path, stack=stack)
        assert stage is not None
        (person,) = stage.attach(frame(), scene_of(frame()).people)
        assert models.fitter.closes == 0

    assert models.opened == [YUNET.filename, FACE_LANDMARKER.filename]
    assert person.face is not None
    assert person.face.landmarks is not None
    assert models.fitter.closes == 1


@pytest.mark.parametrize(("faces", "people"), [(False, True), (True, False)])
def test_no_faces_or_no_people_open_no_face_model(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    faces: bool,  # noqa: FBT001
    people: bool,  # noqa: FBT001
) -> None:
    corrupt(tmp_path, "yunet", "face-landmarker")  # opening either would raise

    with ExitStack() as stack:
        stage = face_stage(faces=faces, landmarks=True, people=people, models_dir=tmp_path, stack=stack)

    assert stage is None
    assert caplog.records == []


def test_a_missing_face_detector_is_one_warning_and_no_face_stage(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING), ExitStack() as stack:
        stage = face_stage(faces=True, landmarks=True, people=True, models_dir=tmp_path, stack=stack)

    assert stage is None
    [record] = caplog.records
    assert record.getMessage().endswith(YUNET_HINT)


def test_a_missing_landmarker_is_one_warning_and_faces_without_landmarks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    models = FaceModels(tmp_path, monkeypatch, [FACE])
    FACE_LANDMARKER.path_in(tmp_path).unlink()

    with caplog.at_level(logging.WARNING), ExitStack() as stack:
        stage = face_stage(faces=True, landmarks=True, people=True, models_dir=tmp_path, stack=stack)

    assert stage is not None
    assert models.opened == [YUNET.filename]
    [record] = caplog.records
    assert record.getMessage().endswith(LANDMARKER_HINT)
    (person,) = stage.attach(frame(), scene_of(frame()).people)
    assert person.face is not None
    assert person.face.landmarks is None


@pytest.mark.parametrize(("name", "landmarks"), [("yunet", False), ("face-landmarker", True)])
def test_a_corrupt_face_model_raises_with_its_pull_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    landmarks: bool,  # noqa: FBT001
) -> None:
    FaceModels(tmp_path, monkeypatch, [FACE])
    monkeypatch.setattr(run_module, "YUNET", YUNET)  # the real pins: the stand-in bytes are now "corrupt"
    monkeypatch.setattr(run_module, "FACE_LANDMARKER", FACE_LANDMARKER)
    if name == "face-landmarker":
        monkeypatch.setattr(run_module, "YUNET", install(YUNET, tmp_path, b"yunet"))

    with ExitStack() as stack, pytest.raises(CorruptModelError, match=f"run: vlts models pull {name}$"):
        face_stage(faces=True, landmarks=landmarks, people=True, models_dir=tmp_path, stack=stack)


# with_faces: the composed analysis (RUN-01) ----------------------------------------------------------


def test_with_faces_attaches_the_stage_after_the_person_analysis() -> None:
    stage = run_module.FaceStage(ScriptedFaceDetector({5: [FACE]}), None)

    scene = with_faces(scene_of, stage)(frame(5))

    assert (scene.frame_index, scene.timestamp) == (5, 5 / 30)
    (person,) = scene.people
    assert (person.track_id, person.box) == (4, PERSON_BOX)
    assert person.face is not None
    assert person.face.box == FACE.box


def test_with_faces_and_no_stage_is_the_person_analysis_itself() -> None:
    assert with_faces(scene_of, None) is scene_of


# vlts run, end to end (RUN-01..05) ------------------------------------------------------------------


def vlts_run(
    golden_video: Path, models: Path, *extra: str, record: Path | None = None
) -> tuple[int, str, str]:
    args = [
        "run",
        "--source",
        "video",
        "--path",
        str(golden_video),
        "--no-window",
        "--models-dir",
        str(models),
    ]
    if record is not None:
        args += ["--record", str(record)]
    result = runner.invoke(app, [*args, *extra])
    return result.exit_code, result.stdout, result.stderr


@pytest.fixture
def people(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A models dir whose person model sees one person in every golden frame."""
    models = tmp_path / "models"
    model = end2end_detector(416, np.array([PERSON_ROW], np.float32), np.zeros(1, np.int64))
    monkeypatch.setattr(run_module, "PERSON_DETECTOR", install(PERSON_DETECTOR, models, model))
    return models


def test_vlts_run_records_the_face_box_and_counts_no_drop(
    golden_video: Path, people: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FaceModels(people, monkeypatch, [FACE])
    record = tmp_path / "out.avi"

    code, stdout, _ = vlts_run(golden_video, people, record=record)

    assert code == 0, stdout
    assert stdout.endswith("  faces dropped: 0\n")
    capture = cv2.VideoCapture(str(record))
    ok, image = capture.read()
    capture.release()
    assert ok
    edge = np.asarray(image).astype(int)[70, 125]  # top edge of the face box, 10 px inside the person box
    assert np.all(np.abs(edge - np.array(track_colour(1))) < 60), edge


def test_vlts_run_counts_every_face_nobody_got(
    golden_video: Path, people: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FaceModels(people, monkeypatch, [FACE, STRAY])

    code, stdout, _ = vlts_run(golden_video, people)

    assert code == 0, stdout
    assert stdout.endswith(f"  faces dropped: {GOLDEN_FRAMES}\n")


def test_vlts_run_fits_landmarks_only_with_the_option(
    golden_video: Path, people: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = FaceModels(people, monkeypatch, [FACE])

    assert vlts_run(golden_video, people)[0] == 0
    assert models.fitter.crops == []
    assert vlts_run(golden_video, people, "--landmarks")[0] == 0
    assert len(models.fitter.crops) == GOLDEN_FRAMES
    assert models.fitter.closes == 1


def test_vlts_run_no_faces_opens_no_face_model_and_prints_no_count(
    golden_video: Path, people: Path, caplog: pytest.LogCaptureFixture
) -> None:
    corrupt(people, "yunet", "face-landmarker")

    code, stdout, _ = vlts_run(golden_video, people, "--no-faces", "--landmarks")

    assert code == 0, stdout
    assert stdout.startswith(f"frames: {GOLDEN_FRAMES}  ")
    assert "faces dropped" not in stdout
    assert caplog.records == []


def test_vlts_run_without_the_face_model_warns_once_and_runs_on(
    golden_video: Path, people: Path, caplog: pytest.LogCaptureFixture
) -> None:
    code, stdout, _ = vlts_run(golden_video, people)

    assert code == 0, stdout
    assert "faces dropped" not in stdout
    assert [r.getMessage()[-len(YUNET_HINT) :] for r in caplog.records] == [YUNET_HINT]


def test_vlts_run_with_a_corrupt_face_model_exits_1_before_opening_the_source(
    golden_video: Path, people: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corrupt(people, "yunet")
    opened: list[Path] = []
    real_source = run_module.VideoFileSource

    def recording_source(path: Path) -> object:
        opened.append(path)
        return real_source(path)

    monkeypatch.setattr(run_module, "VideoFileSource", recording_source)

    code, _, stderr = vlts_run(golden_video, people)

    assert code == 1
    assert stderr.startswith("vlts: error: model yunet")
    assert stderr.rstrip().endswith(YUNET_HINT)
    assert opened == []


def test_vlts_help_does_not_import_mediapipe() -> None:
    code = (
        "import sys\nfrom typer.testing import CliRunner\nfrom vultus.cli.app import app\n"
        "CliRunner().invoke(app, ['run', '--help'])\nprint('mediapipe' in sys.modules)"
    )

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603

    assert result.stdout.strip() == "False"
