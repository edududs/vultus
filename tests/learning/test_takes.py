"""TAK-01..04, LST-04, TSP-04: takes on disk — staged, moved into place when finished, discarded unseen."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.fakes import MeanCropper
from vultus.face.domain import pixel_square, replicate_crop
from vultus.learning.adapters.takes import (
    STAGING,
    TAKE_FILE,
    CollectedDataset,
    TakeFolderWriter,
    read_takes,
)
from vultus.learning.application.errors import DatasetError
from vultus.learning.domain import (
    FaceCropPolicy,
    KeptFace,
    PlanSettings,
    SamplerSettings,
    TakeMeta,
    TakeSummary,
)
from vultus.shared.domain import BoundingBox, Expression, Frame, InvalidValueError

STARTED = datetime(2026, 12, 6, 15, 30, 12, tzinfo=UTC)
SUMMARY = TakeSummary(PlanSettings(), SamplerSettings(), (640, 480), 120, 2)
KEYPOINTS = np.array([[320, 230], [340, 230], [330, 245], [322, 260], [338, 260]], dtype=np.float32)


def image(
    seed: int = 0, size: tuple[int, int] = (480, 640)
) -> np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]:
    return np.random.default_rng(seed).integers(0, 256, (*size, 3), dtype=np.uint8)


def writer(
    root: Path, started: datetime = STARTED, tags: tuple[str, ...] = ("far", "lamp")
) -> TakeFolderWriter:
    return TakeFolderWriter(
        root,
        started=started,
        tags=tags,
        source="camera 0",
        camera=0,
        version="0.1.0",
        clock=lambda: started + timedelta(seconds=96),
    )


def kept(expression: Expression, box: BoundingBox, seconds: float = 1.5) -> KeptFace:
    return KeptFace(expression, seconds, box, 0.93, KEYPOINTS.copy())


def read_png(path: Path) -> np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]:
    decoded = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    return np.asarray(decoded, dtype=np.uint8)


def test_a_kept_face_is_a_lossless_generous_crop_plus_its_sidecar(tmp_path: Path) -> None:
    frame = Frame(37, 3.2, image())
    box = BoundingBox(300.0, 200.0, 360.0, 280.0)  # 80 px tall -> stored square 2.5 x 80 = 200 px
    take = writer(tmp_path)
    take.add(frame, kept(Expression.HAPPY, box))

    folder = tmp_path / STAGING / take.take_id / "happy"
    square = pixel_square(FaceCropPolicy(scale=2.5).crop_box(box))
    np.testing.assert_array_equal(read_png(folder / "0001.png"), replicate_crop(frame.image, square))
    sidecar = json.loads((folder / "0001.json").read_text(encoding="utf-8"))
    assert sidecar["square"] == [square.x, square.y, square.side] == [230, 140, 200]
    assert sidecar["stored_side"] == 200
    assert sidecar["frame_index"] == 37
    assert sidecar["seconds"] == 1.5
    assert sidecar["expression"] == "happy"
    assert sidecar["frame_box"] == [300.0, 200.0, 360.0, 280.0]
    assert sidecar["face_px"] == 80.0
    assert sidecar["box"] == pytest.approx([70.0, 60.0, 130.0, 140.0])
    assert sidecar["keypoints"][0] == pytest.approx([90.0, 90.0])
    assert take.kept(Expression.HAPPY) == 1
    assert take.kept(Expression.SAD) == 0


def test_a_large_square_is_stored_at_256_pixels(tmp_path: Path) -> None:
    frame = Frame(0, 0.0, image(1, (720, 1280)))
    box = BoundingBox(500.0, 100.0, 700.0, 340.0)  # 240 px -> 600 px square -> 256 px stored
    take = writer(tmp_path)
    take.add(frame, kept(Expression.SAD, box))
    folder = tmp_path / STAGING / take.take_id / "sad"
    square = pixel_square(FaceCropPolicy(scale=2.5).crop_box(box))
    expected = cv2.resize(replicate_crop(frame.image, square), (256, 256), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(read_png(folder / "0001.png"), expected)
    assert json.loads((folder / "0001.json").read_text(encoding="utf-8"))["stored_side"] == 256


def test_faces_are_numbered_per_expression(tmp_path: Path) -> None:
    take = writer(tmp_path)
    box = BoundingBox(300, 200, 360, 280)
    for expression in (Expression.HAPPY, Expression.SAD, Expression.HAPPY):
        take.add(Frame(0, 0.0, image()), kept(expression, box))
    folder = tmp_path / STAGING / take.take_id
    assert sorted(p.name for p in (folder / "happy").iterdir()) == [
        "0001.json",
        "0001.png",
        "0002.json",
        "0002.png",
    ]
    assert sorted(p.name for p in (folder / "sad").iterdir()) == ["0001.json", "0001.png"]


def test_a_face_at_the_corner_is_stored_with_replicated_borders(tmp_path: Path) -> None:
    frame = Frame(0, 0.0, image(2))
    box = BoundingBox(0.0, 0.0, 40.0, 30.0)  # the stored square reaches far past the top-left corner (L-001)
    take = writer(tmp_path)
    take.add(frame, kept(Expression.FEAR, box))
    stored = read_png(tmp_path / STAGING / take.take_id / "fear" / "0001.png")
    assert stored.shape == (100, 100, 3)
    np.testing.assert_array_equal(stored[0, 0], frame.image[0, 0])  # replicated top-left pixel


def test_a_take_is_invisible_until_finished_then_moved_into_place(tmp_path: Path) -> None:
    take = writer(tmp_path)
    take.add(Frame(0, 0.0, image()), kept(Expression.HAPPY, BoundingBox(300, 200, 360, 280)))
    assert take.take_id == "20261206-153012"
    assert read_takes(tmp_path).takes == ()
    assert read_takes(tmp_path).abandoned == ("20261206-153012",)

    meta = take.finish(SUMMARY)

    final = tmp_path / "20261206-153012"
    assert not (tmp_path / STAGING / "20261206-153012").exists()
    assert (final / "happy" / "0001.png").is_file()
    stored = TakeMeta.from_json_dict(json.loads((final / TAKE_FILE).read_text(encoding="utf-8")))
    assert stored == meta
    assert meta.tags == ("far", "lamp")
    assert meta.counts == (0, 0, 0, 1, 0, 0, 0)
    assert meta.resolution == (640, 480)
    assert (meta.frames_seen, meta.frames_with_several_faces) == (120, 2)
    assert meta.finished == STARTED + timedelta(seconds=96)
    listing = read_takes(tmp_path)
    assert [t.meta.id for t in listing.takes] == ["20261206-153012"]
    assert listing.abandoned == ()
    assert [face.sidecar.expression for face in listing.takes[0].faces()] == [Expression.HAPPY]


def test_a_new_take_never_reuses_an_existing_or_staged_id(tmp_path: Path) -> None:
    first = writer(tmp_path)
    first.add(Frame(0, 0.0, image()), kept(Expression.HAPPY, BoundingBox(300, 200, 360, 280)))
    first.finish(SUMMARY)
    second = writer(tmp_path)  # same second: final folder taken
    third = writer(tmp_path)  # same second: -2 is staged
    assert (second.take_id, third.take_id) == ("20261206-153012-2", "20261206-153012-3")
    assert (tmp_path / "20261206-153012" / TAKE_FILE).is_file()  # untouched


def test_discard_leaves_no_trace_and_is_idempotent(tmp_path: Path) -> None:
    take = writer(tmp_path)
    take.add(Frame(0, 0.0, image()), kept(Expression.HAPPY, BoundingBox(300, 200, 360, 280)))
    take.discard()
    take.discard()
    assert list((tmp_path / STAGING).iterdir()) == []
    assert read_takes(tmp_path) == read_takes(tmp_path / "nowhere")


def test_discard_after_finish_keeps_the_take(tmp_path: Path) -> None:
    take = writer(tmp_path)
    take.add(Frame(0, 0.0, image()), kept(Expression.HAPPY, BoundingBox(300, 200, 360, 280)))
    take.finish(SUMMARY)
    take.discard()
    assert [t.meta.id for t in read_takes(tmp_path).takes] == ["20261206-153012"]


def test_a_take_without_frames_cannot_be_finished(tmp_path: Path) -> None:
    take = writer(tmp_path)
    with pytest.raises(InvalidValueError, match="without a single frame"):
        take.finish(TakeSummary(PlanSettings(), SamplerSettings(), None, 0, 0))


def test_listing_reports_broken_folders_and_ignores_hidden_ones(tmp_path: Path) -> None:
    good = writer(tmp_path)
    good.add(Frame(0, 0.0, image()), kept(Expression.HAPPY, BoundingBox(300, 200, 360, 280)))
    good.finish(SUMMARY)
    (tmp_path / "20261207-090000").mkdir()  # no take.json
    (tmp_path / "20261207-100000").mkdir()
    (tmp_path / "20261207-100000" / TAKE_FILE).write_text("{not json", encoding="utf-8")
    (tmp_path / ".trash").mkdir()
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")

    listing = read_takes(tmp_path)

    assert [t.meta.id for t in listing.takes] == ["20261206-153012"]
    reasons = dict(listing.broken)
    assert set(reasons) == {"20261207-090000", "20261207-100000"}
    assert "missing" in reasons["20261207-090000"]
    assert "not readable JSON" in reasons["20261207-100000"]


def test_a_take_json_of_another_folder_is_refused(tmp_path: Path) -> None:
    take = writer(tmp_path)
    take.add(Frame(0, 0.0, image()), kept(Expression.HAPPY, BoundingBox(300, 200, 360, 280)))
    take.finish(SUMMARY)
    (tmp_path / "20261206-153012").rename(tmp_path / "20261206-153013")
    assert "is take 20261206-153012" in dict(read_takes(tmp_path).broken)["20261206-153013"]


def test_reading_faces_names_a_broken_sidecar_or_a_missing_image(tmp_path: Path) -> None:
    take = writer(tmp_path)
    take.add(Frame(0, 0.0, image()), kept(Expression.HAPPY, BoundingBox(300, 200, 360, 280)))
    take.finish(SUMMARY)
    stored = read_takes(tmp_path).takes[0]
    (stored.folder / "happy" / "0001.png").unlink()
    with pytest.raises(DatasetError, match=r"0001\.png is missing"):
        stored.faces()
    (stored.folder / "happy" / "0001.json").write_text('{"expression": "happy"}', encoding="utf-8")
    with pytest.raises(DatasetError, match=r"0001\.json: sidecar field\.keypoints is missing"):
        stored.faces()


# --- CollectedDataset (TSP-04) ----------------------------------------------------------------------


def test_collected_faces_become_labelled_samples_through_the_cropper(tmp_path: Path) -> None:
    take = writer(tmp_path, tags=("far",))
    box = BoundingBox(300, 200, 360, 280)
    for expression in (Expression.SAD, Expression.HAPPY, Expression.SAD):
        take.add(Frame(0, 0.0, image()), kept(expression, box))
    take.finish(SUMMARY)
    stored = read_takes(tmp_path).takes
    cropper = MeanCropper(side=48)

    dataset = CollectedDataset(stored, cropper)

    assert len(dataset) == 3
    assert dataset.classes == (Expression.HAPPY, Expression.SAD)
    labels = [dataset[i].label for i in range(3)]
    assert labels == [Expression.HAPPY, Expression.SAD, Expression.SAD]  # `tuple(Expression)` order
    first = read_png(stored[0].folder / "happy" / "0001.png")
    assert dataset[0].image.shape == (48, 48)
    assert int(dataset[0].image[0, 0]) == round(float(first.mean()))
    assert cropper.boxes[-1] == stored[0].faces()[0].sidecar.box  # crop-space box, not the frame's
    assert (dataset.take_of(2), dataset.tags_of(2)) == ("20261206-153012", ("far",))
    assert dataset.face_px_of(0) == 80.0
    with pytest.raises(IndexError):
        dataset[3]


def test_an_undecodable_image_is_a_dataset_error(tmp_path: Path) -> None:
    take = writer(tmp_path)
    take.add(Frame(0, 0.0, image()), kept(Expression.HAPPY, BoundingBox(300, 200, 360, 280)))
    take.finish(SUMMARY)
    stored = read_takes(tmp_path).takes
    (stored[0].folder / "happy" / "0001.png").write_bytes(b"not a png")
    with pytest.raises(DatasetError, match="cannot decode"):
        CollectedDataset(stored, MeanCropper())[0]
