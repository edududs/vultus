"""RUN-03..05, MOD-08: `vlts run` boxes the people the detector finds, warns when the model is missing and
stops when it is corrupt. Driven by a synthetic model re-pinned in place of the real one (no weights)."""

import logging
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from tests.golden import golden_frame
from tests.onnx_models import end2end_detector, install
from vultus.cli import run as run_module
from vultus.cli.app import app
from vultus.cli.run import person_analysis, tracked_people
from vultus.output.domain import track_colour
from vultus.runtime.application.analysis import empty_analysis
from vultus.shared.adapters.onnx_runtime import CPU_ONLY
from vultus.shared.domain import BoundingBox, CorruptModelError, Frame, ModelAsset, PersonObservation
from vultus.tracking.adapters.models import PERSON_DETECTOR
from vultus.tracking.domain import ByteTrackConfig

runner = CliRunner()
HINT = "run: vlts models pull person-yolox-tiny"
# golden frames are 160 x 120: scale 2.6 into the 416 input, so this row is the frame box (100, 60)-(150, 110)
ROW = [260.0, 156.0, 390.0, 286.0, 0.9]
BOX = BoundingBox(100, 60, 150, 110)
BACKGROUND = 32


def synthetic_person_model(models_dir: Path, score: float = 0.9) -> ModelAsset:
    model = end2end_detector(416, np.array([[*ROW[:4], score]], np.float32), np.zeros(1, np.int64))
    return install(PERSON_DETECTOR, models_dir, model)


def corrupt_person_model(models_dir: Path) -> None:
    path = PERSON_DETECTOR.path_in(models_dir)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not the pinned model")


def first_recorded_frame(path: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    ok, image = capture.read()
    capture.release()
    assert ok
    return np.asarray(image)


def test_with_the_model_each_person_is_one_observation(tmp_path: Path) -> None:
    analyze = person_analysis(
        detect=True, models_dir=tmp_path, asset=synthetic_person_model(tmp_path), providers=CPU_ONLY
    )

    scene = analyze(Frame(3, 0.1, golden_frame(3)))

    assert scene.people == (PersonObservation(1, BOX, None),)


def test_no_detect_opens_nothing(tmp_path: Path) -> None:
    corrupt_person_model(tmp_path)  # would raise if it were opened

    assert person_analysis(detect=False, models_dir=tmp_path) is empty_analysis


def test_a_missing_model_is_one_warning_with_the_pull_hint_and_no_people(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        analyze = person_analysis(detect=True, models_dir=tmp_path)

    assert analyze is empty_analysis
    [record] = caplog.records
    assert record.getMessage().endswith(HINT)


def test_a_corrupt_model_stops_with_the_pull_hint(tmp_path: Path) -> None:
    corrupt_person_model(tmp_path)

    with pytest.raises(CorruptModelError, match=HINT):
        person_analysis(detect=True, models_dir=tmp_path)


def test_vlts_run_records_a_box_around_the_detected_person(
    golden_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = tmp_path / "models"
    monkeypatch.setattr(run_module, "PERSON_DETECTOR", synthetic_person_model(models))
    record = tmp_path / "out.avi"

    result = runner.invoke(
        app,
        ["run", "--source", "video", "--path", str(golden_video), "--no-window", "--record", str(record),
         "--models-dir", str(models)],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    image = first_recorded_frame(record).astype(int)
    edge = image[110, 125]  # bottom edge of the box, mid-way
    assert np.all(np.abs(edge - np.array(track_colour(1))) < 60), edge
    assert np.all(np.abs(image[85, 125] - BACKGROUND) < 20)  # inside the box: still the background


def test_vlts_run_without_the_model_warns_and_draws_nothing(
    golden_video: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    record = tmp_path / "out.avi"

    result = runner.invoke(
        app,
        ["run", "--source", "video", "--path", str(golden_video), "--no-window", "--record", str(record)],
        env={"VLTS_MODELS_DIR": str(tmp_path / "empty")},
    )

    assert result.exit_code == 0, result.output
    assert [r.getMessage()[-len(HINT) :] for r in caplog.records] == [HINT]  # one warning, via logging
    assert np.all(np.abs(first_recorded_frame(record)[110, 125].astype(int) - BACKGROUND) < 20)


def test_vlts_run_with_a_corrupt_model_exits_1_with_the_pull_hint(golden_video: Path, tmp_path: Path) -> None:
    corrupt_person_model(tmp_path)

    result = runner.invoke(
        app,
        [
            "run",
            "--source",
            "video",
            "--path",
            str(golden_video),
            "--no-window",
            "--models-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 1
    assert result.stderr.startswith("vlts: error: model person-yolox-tiny")
    assert HINT in result.stderr


def test_vlts_run_no_detect_never_opens_the_model(
    golden_video: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    corrupt_person_model(tmp_path)  # opening it would exit 1

    result = runner.invoke(
        app,
        ["run", "--source", "video", "--path", str(golden_video), "--no-window", "--no-detect",
         "--models-dir", str(tmp_path)],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("frames: 30  ")
    assert caplog.records == []


def test_vlts_run_tracks_with_bytetrack_fed_from_its_low_threshold(tmp_path: Path) -> None:
    detector, tracker = tracked_people(tmp_path, CPU_ONLY, synthetic_person_model(tmp_path))

    assert tracker.config == ByteTrackConfig()  # RUN-06
    assert detector.score_threshold == tracker.config.low_threshold == 0.1  # RUN-07: one source


@pytest.mark.parametrize(("score", "drawn"), [(0.9, True), (0.3, False)])
def test_vlts_run_on_an_image_boxes_a_confident_person_at_once_and_never_a_low_score_one(
    golden_image: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score: float,
    drawn: bool,  # noqa: FBT001 - pytest parameter
) -> None:
    models = tmp_path / "models"
    monkeypatch.setattr(run_module, "PERSON_DETECTOR", synthetic_person_model(models, score))
    record = tmp_path / "out.avi"

    result = runner.invoke(
        app,
        ["run", "--source", "image", "--path", str(golden_image), "--no-window", "--record", str(record),
         "--models-dir", str(models)],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    edge = first_recorded_frame(record)[110, 125].astype(int)  # bottom edge of the person's box, mid-way
    if drawn:  # RUN-08: the image's only frame is the tracker's first step
        assert np.all(np.abs(edge - np.array(track_colour(1))) < 60), edge
    else:
        assert np.all(np.abs(edge - BACKGROUND) < 20), edge


def test_vlts_run_on_a_video_never_boxes_a_low_score_person(
    golden_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = tmp_path / "models"
    monkeypatch.setattr(run_module, "PERSON_DETECTOR", synthetic_person_model(models, 0.3))
    record = tmp_path / "out.avi"

    result = runner.invoke(
        app,
        ["run", "--source", "video", "--path", str(golden_video), "--no-window", "--record", str(record),
         "--models-dir", str(models)],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    capture = cv2.VideoCapture(str(record))
    edges: list[np.ndarray] = []
    while (read := capture.read())[0]:
        edges.append(np.asarray(read[1])[110, 125].astype(int))
    capture.release()
    assert len(edges) == 30  # RUN-08: on no frame of the video
    assert all(np.all(np.abs(edge - BACKGROUND) < 20) for edge in edges)
