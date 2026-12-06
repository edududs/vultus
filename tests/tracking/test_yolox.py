"""DET-01..DET-06 on the YOLOX adapter: the real call site, driven by a synthetic model or a recording
session (no weights, no GPU)."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.onnx_models import end2end_detector, install
from vultus.shared.adapters.onnx_runtime import CPU_ONLY, OnnxInput
from vultus.shared.domain import CorruptModelError, Frame, MissingModelError
from vultus.tracking.adapters.models import PERSON_DETECTOR
from vultus.tracking.adapters.yolox import YoloxPersonDetector, open_person_detector

PAD = 114
MODEL = PERSON_DETECTOR.path_in(Path("models"))


def frame(width: int, height: int, bgr: tuple[int, int, int] = (10, 20, 30)) -> Frame:
    image = np.empty((height, width, 3), np.uint8)
    image[:] = bgr
    return Frame(0, 0.0, image)


class Input:
    def __init__(self, shape: Sequence[int | str | None]) -> None:
        self.name = "input"
        self.shape = shape


class RecordingSession:
    """An `OnnxSession` that returns scripted rows and keeps every tensor it was fed (no copy)."""

    def __init__(self, shape: Sequence[int | str | None] = (1, 3, 416, 416)) -> None:
        self._inputs = [Input(shape)]
        self.feeds: list[NDArray[np.float32]] = []

    def run(
        self, output_names: Sequence[str] | None, input_feed: Mapping[str, NDArray[np.float32]]
    ) -> Sequence[object]:
        del output_names
        self.feeds.append(input_feed["input"])
        return [np.zeros((1, 0, 5), np.float32), np.zeros((1, 0), np.int64)]

    def get_inputs(self) -> Sequence[OnnxInput]:
        return self._inputs

    def get_outputs(self) -> Sequence[OnnxInput]:
        return ()  # the detector never asks

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]


def synthetic_detector(tmp_path: Path, rows: list[list[float]], labels: list[int]) -> YoloxPersonDetector:
    model = end2end_detector(416, np.array(rows, np.float32), np.array(labels, np.int64))
    return open_person_detector(tmp_path, CPU_ONLY, asset=install(PERSON_DETECTOR, tmp_path, model))


def test_boxes_come_back_in_frame_pixels_for_each_frame_size(tmp_path: Path) -> None:
    detector = synthetic_detector(tmp_path, [[32.5, 65.0, 97.5, 130.0, 0.9]], [0])

    [hd] = detector.detect(frame(1280, 720))  # scale 0.325
    [vga] = detector.detect(frame(640, 480))  # scale 0.65, same instance

    assert (hd.box.x1, hd.box.y1, hd.box.x2, hd.box.y2) == pytest.approx((100, 200, 300, 400))
    assert (vga.box.x1, vga.box.y1, vga.box.x2, vga.box.y2) == pytest.approx((50, 100, 150, 200))
    assert hd.score == pytest.approx(0.9)


def test_rows_below_the_threshold_or_not_people_are_dropped(tmp_path: Path) -> None:
    detector = synthetic_detector(
        tmp_path, [[10, 10, 50, 50, 0.49], [10, 10, 50, 50, 0.9], [60, 60, 90, 90, 0.8]], [0, 1, 0]
    )

    [found] = detector.detect(frame(416, 416))

    assert (found.box.x1, found.score) == pytest.approx((60, 0.8))


def test_a_frame_with_nobody_gives_no_detection(tmp_path: Path) -> None:
    detector = synthetic_detector(tmp_path, [], [])

    assert detector.detect(frame(1280, 720)) == ()


def test_the_model_sees_the_bgr_frame_top_left_on_grey_padding() -> None:
    session = RecordingSession()

    YoloxPersonDetector(session, MODEL).detect(frame(1280, 720, bgr=(10, 20, 30)))

    [tensor] = session.feeds
    assert tensor.shape == (1, 3, 416, 416)
    assert tensor.dtype == np.float32
    assert [float(tensor[0, channel, :234].mean()) for channel in range(3)] == [10.0, 20.0, 30.0]
    assert np.all(tensor[0, :, 234:] == PAD)


def test_a_portrait_frame_is_padded_on_the_right() -> None:
    session = RecordingSession()

    YoloxPersonDetector(session, MODEL).detect(frame(720, 1280, bgr=(1, 2, 3)))

    tensor = session.feeds[0][0]
    assert np.all(tensor[0, :, :234] == 1)
    assert np.all(tensor[:, :, 234:] == PAD)


def test_the_input_buffer_is_reused_and_repainted_when_the_frame_size_changes() -> None:
    session = RecordingSession()
    detector = YoloxPersonDetector(session, MODEL)

    detector.detect(frame(1280, 720, bgr=(5, 5, 5)))
    detector.detect(frame(1280, 720, bgr=(6, 6, 6)))
    detector.detect(frame(720, 1280, bgr=(7, 7, 7)))

    first, second, third = session.feeds
    assert first is second is third  # NFR-03: one input tensor, no per-frame allocation
    assert np.all(third[0, :, :, :234] == 7)
    assert np.all(third[0, :, :, 234:] == PAD)  # the old landscape image does not leak into the padding


@pytest.mark.parametrize(
    "shape", [(1, 3, "height", "width"), (1, 3, 416, 320), (2, 3, 416, 416), (1, 1, 416, 416)]
)
def test_a_model_without_a_static_square_input_is_refused_with_the_pull_hint(
    shape: tuple[int | str, ...],
) -> None:
    with pytest.raises(CorruptModelError) as caught:
        YoloxPersonDetector(RecordingSession(shape), MODEL)

    message = str(caught.value)
    assert message.startswith(f"model person-yolox-tiny at {MODEL} takes ")  # DET-06: names the file
    assert message.endswith("run: vlts models pull person-yolox-tiny")


def test_opening_without_the_model_says_how_to_pull_it(tmp_path: Path) -> None:
    with pytest.raises(MissingModelError):
        open_person_detector(tmp_path)


def test_opening_a_model_with_dynamic_input_axes_names_its_file(tmp_path: Path) -> None:
    model = end2end_detector(
        416, np.zeros((0, 5), np.float32), np.zeros(0, np.int64), input_shape=(1, 3, "height", "width")
    )

    with pytest.raises(CorruptModelError) as caught:
        open_person_detector(tmp_path, CPU_ONLY, asset=install(PERSON_DETECTOR, tmp_path, model))

    message = str(caught.value)
    assert str(PERSON_DETECTOR.path_in(tmp_path)) in message  # DET-06: the file actually opened
    assert message.endswith("run: vlts models pull person-yolox-tiny")


def test_the_score_threshold_defaults_to_one_half_and_is_kept_as_given(tmp_path: Path) -> None:
    model = end2end_detector(416, np.zeros((0, 5), np.float32), np.zeros(0, np.int64))
    asset = install(PERSON_DETECTOR, tmp_path, model)

    assert open_person_detector(tmp_path, CPU_ONLY, asset=asset).score_threshold == 0.5
    assert open_person_detector(tmp_path, CPU_ONLY, asset=asset, score_threshold=0.1).score_threshold == 0.1


def test_a_lowered_threshold_keeps_the_rows_from_it_up(tmp_path: Path) -> None:
    rows = [[0, 0, 100, 100, 0.3], [200, 0, 300, 100, 0.1], [300, 0, 400, 100, 0.09]]
    model = end2end_detector(416, np.array(rows, np.float32), np.zeros(3, np.int64))
    asset = install(PERSON_DETECTOR, tmp_path, model)

    found = open_person_detector(tmp_path, CPU_ONLY, asset=asset, score_threshold=0.1).detect(frame(416, 416))

    assert [round(d.score, 6) for d in found] == [0.3, 0.1]
