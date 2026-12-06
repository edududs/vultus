"""CAL-03: `vlts calibrate` end to end on a tmp take root, the shade ONNX stand-in and a tiny FER+ split."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from typer.testing import CliRunner

from tests.face.expression_models import shade, write_expression_model
from vultus.cli.app import app
from vultus.learning.adapters.takes import TakeFolderWriter, read_takes
from vultus.learning.domain import (
    CARD_SCHEMA,
    MODEL_SIDE,
    KeptFace,
    PlanSettings,
    SamplerSettings,
    TakeKey,
    TakeSummary,
    split_takes,
)
from vultus.shared.adapters.files import sha256_of
from vultus.shared.domain import BoundingBox, Expression, Frame

runner = CliRunner(env={"COLUMNS": "200"})
BOX = BoundingBox(140, 100, 180, 150)
KEYPOINTS = np.array([[152, 118], [168, 118], [160, 128], [153, 138], [167, 138]], dtype=np.float32)
SHOWN = (Expression.HAPPY, Expression.SAD, Expression.NEUTRAL)


def write_take(root: Path, minute: int, faces_per_expression: int = 3) -> None:
    """A take whose frames are each one flat grey: the shade the stand-in model reads as the expression."""
    started = datetime(2026, 12, 6, 10, minute, tzinfo=UTC)
    take = TakeFolderWriter(
        root, started=started, tags=(), source="camera 0", camera=0, version="0.1.0",
        clock=lambda: started + timedelta(seconds=90),
    )  # fmt: skip
    for expression in SHOWN:
        frame = Frame(0, 0.0, np.full((240, 320, 3), shade(expression), dtype=np.uint8))
        for n in range(faces_per_expression):
            take.add(frame, KeptFace(expression, n * 0.5, BOX, 0.9, KEYPOINTS.copy()))
    take.finish(TakeSummary(PlanSettings(), SamplerSettings(), (320, 240), 300, 0))


def write_ferplus_test(folder: Path) -> Path:
    folder.mkdir(parents=True)
    labels = np.repeat(np.arange(len(Expression)), 2).astype(np.int64)
    images = np.stack(
        [np.full((MODEL_SIDE, MODEL_SIDE), shade(tuple(Expression)[i]), np.uint8) for i in labels]
    )
    np.savez(folder / "test.npz", images=images, labels=labels)
    return folder


@pytest.fixture
def rig(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "collect"
    for minute in range(4):
        write_take(root, minute)
    return {
        "root": root,
        "model": write_expression_model(tmp_path / "models"),
        "ferplus": write_ferplus_test(tmp_path / "ferplus"),
        "out": tmp_path / "out" / "ferplus-cnn-cal",
    }


def calibrate(rig: dict[str, Path], *extra: str) -> list[str]:
    return [
        "calibrate", "--model", str(rig["model"]), "--out", str(rig["out"]), "--root", str(rig["root"]),
        "--ferplus", str(rig["ferplus"]), *extra,
    ]  # fmt: skip


def written_card(rig: dict[str, Path]) -> dict[str, object]:
    loaded: dict[str, object] = json.loads(rig["out"].with_suffix(".json").read_text(encoding="utf-8"))
    return loaded


def test_calibrate_writes_a_copy_and_a_v2_card_fitted_on_the_validation_takes(rig: dict[str, Path]) -> None:
    result = runner.invoke(app, calibrate(rig))

    assert result.exit_code == 0, result.output
    copy = rig["out"].with_suffix(".onnx")
    assert copy.read_bytes() == rig["model"].read_bytes()
    card = written_card(rig)
    assert card["schema"] == CARD_SCHEMA
    assert card["name"] == "ferplus-cnn-cal"
    assert card["model"] == {"file": "ferplus-cnn-cal.onnx", "sha256": sha256_of(copy)}
    assert card["face_crop"] == {
        "square": True, "centre": "face box centre", "scale": 1.25, "border": "replicate",
        "alignment": "none",
    }  # fmt: skip
    assert isinstance(card["calibration"], dict)
    calibration = cast("dict[str, object]", card["calibration"])
    validation = split_takes(
        [TakeKey(t.meta.id, t.meta.tags) for t in read_takes(rig["root"]).takes], 0
    ).validation
    assert calibration["samples"] == len(validation) * 3 * len(SHOWN)
    assert all(take_id in str(calibration["fitted_on"]) for take_id in validation)
    assert len(cast("list[float]", calibration["bias"])) == len(Expression)
    test = card["test"]
    assert isinstance(test, dict)
    assert test["samples"] == 14
    assert test["split"] == "ferplus/test"
    assert "calibration on collect validation takes (split seed 0)" in result.output
    assert "validation takes, calibrated" in result.output
    assert f"card {rig['out'].with_suffix('.json')}" in result.output


def test_the_card_beside_the_copy_opens_in_the_classifier(rig: dict[str, Path]) -> None:
    from vultus.face.adapters.expression import open_expression_classifier  # noqa: PLC0415 - ORT
    from vultus.shared.adapters.onnx_runtime import CPU_ONLY  # noqa: PLC0415

    assert runner.invoke(app, calibrate(rig)).exit_code == 0
    classifier = open_expression_classifier(rig["out"].with_suffix(".onnx"), CPU_ONLY)
    assert classifier.card.calibration is not None


def test_no_fit_re_cards_the_crop_without_a_calibration(rig: dict[str, Path]) -> None:
    result = runner.invoke(app, calibrate(rig, "--no-fit", "--crop-scale", "1.4", "--align"))

    assert result.exit_code == 0, result.output
    card = written_card(rig)
    assert card["calibration"] is None
    face_crop = card["face_crop"]
    assert isinstance(face_crop, dict)
    assert (face_crop["scale"], face_crop["alignment"]) == (1.4, "eye-line")
    assert "calibration: none (--no-fit)" in result.output


def test_fewer_than_three_takes_cannot_be_split(rig: dict[str, Path], tmp_path: Path) -> None:
    rig["root"] = tmp_path / "two"
    write_take(rig["root"], 0)
    write_take(rig["root"], 1)
    result = runner.invoke(app, calibrate(rig))
    assert result.exit_code == 1
    assert "need at least 3 takes, have 2" in result.output
    assert not rig["out"].with_suffix(".json").exists()


@pytest.mark.parametrize(
    ("args", "code", "message"),
    [
        (["--out", "{model_stem}"], 2, "would overwrite the input model"),
        (["--crop-scale", "0"], 2, "scale must be finite and > 0"),
        (["--model", "{missing}"], 1, "no model at"),
    ],
)
def test_refusals(rig: dict[str, Path], tmp_path: Path, args: list[str], code: int, message: str) -> None:
    values = {"model_stem": str(rig["model"].with_suffix("")), "missing": str(tmp_path / "none.onnx")}
    result = runner.invoke(app, [*calibrate(rig), *(arg.format(**values) for arg in args)])
    assert result.exit_code == code, result.output
    assert message in result.output


def test_a_card_for_another_model_is_refused(rig: dict[str, Path]) -> None:
    card_file = rig["model"].with_suffix(".json")
    data = json.loads(card_file.read_text(encoding="utf-8"))
    data["model"]["sha256"] = "0" * 64
    card_file.write_text(json.dumps(data), encoding="utf-8")
    result = runner.invoke(app, calibrate(rig))
    assert result.exit_code == 1
    assert "it is for a model with sha256" in result.output
