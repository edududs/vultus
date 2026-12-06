"""DET-02, DET-03 and the edge cases: detector rows back to frame pixels, clipped, filtered, sorted."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from vultus.shared.domain import BoundingBox, InvalidValueError
from vultus.tracking.domain import Detection, detections_from, letterbox_for

HD = letterbox_for(1280, 720, 416)  # scale 0.325
THRESHOLD = 0.5


def rows(*values: list[float]) -> np.ndarray:
    return np.array(values, dtype=np.float32).reshape(-1, 5)


def labels(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.int64)


def decode(dets: np.ndarray, classes: np.ndarray) -> tuple[Detection, ...]:
    return detections_from(dets, classes, HD, THRESHOLD)


def test_a_box_in_model_pixels_is_divided_by_the_scale() -> None:
    [found] = decode(rows([32.5, 65.0, 97.5, 130.0, 0.9]), labels(0))

    assert found.box.x1 == pytest.approx(100.0)
    assert found.box.y1 == pytest.approx(200.0)
    assert found.box.x2 == pytest.approx(300.0)
    assert found.box.y2 == pytest.approx(400.0)
    assert found.score == pytest.approx(0.9)


def test_a_box_crossing_the_frame_edge_is_clipped_to_it() -> None:
    [found] = decode(rows([390.0, -10.0, 420.0, 300.0, 0.8]), labels(0))

    assert found.box.x2 == 1280.0
    assert found.box.y1 == 0.0
    assert found.box.y2 == 720.0  # 300 / 0.325 = 923 lies in the padding below the frame


@pytest.mark.parametrize(
    ("row", "label"),
    [
        ([10, 10, 50, 50, 0.9], 1),  # not a person
        ([10, 10, 50, 50, 0.49], 0),  # below the threshold
        ([50, 10, 10, 50, 0.9], 0),  # inverted
        ([10, 10, 10, 50, 0.9], 0),  # no width
        ([10, math.nan, 50, 50, 0.9], 0),  # not finite
        ([10, 10, 50, math.inf, 0.9], 0),
        ([10, 10, 50, 50, math.nan], 0),
        ([400, 300, 410, 410, 0.9], 0),  # wholly in the padding: nothing left after clipping
    ],
)
def test_rows_that_are_not_a_person_box_in_the_frame_are_dropped(row: list[float], label: int) -> None:
    assert decode(rows(row), labels(label)) == ()


def test_no_rows_means_no_detections() -> None:
    assert decode(np.zeros((0, 5), np.float32), np.zeros(0, np.int64)) == ()


def test_a_score_a_hair_above_one_is_clamped() -> None:
    [found] = decode(rows([10, 10, 50, 50, 1.0000001]), labels(0))

    assert found.score == 1.0


def test_detections_come_highest_score_first() -> None:
    found = decode(rows([0, 0, 10, 10, 0.6], [20, 20, 30, 30, 0.95], [40, 40, 50, 50, 0.7]), labels(0, 0, 0))

    assert [d.score for d in found] == pytest.approx([0.95, 0.7, 0.6])
    assert found[0].box == BoundingBox(*(np.array([20, 20, 30, 30]) / 0.325))


coordinates = st.floats(min_value=-1e6, max_value=1e6, width=32) | st.sampled_from(
    [math.nan, math.inf, -math.inf]
)


@given(
    arrays(np.float32, st.tuples(st.integers(0, 20), st.just(5)), elements=coordinates),
    st.integers(1, 4000),
    st.integers(1, 4000),
    st.floats(0.0, 1.0),
    st.data(),
)
def test_every_detection_lies_in_the_frame_above_the_threshold_in_score_order(
    dets: np.ndarray, width: int, height: int, threshold: float, data: st.DataObject
) -> None:
    classes: np.ndarray = data.draw(arrays(np.int64, (dets.shape[0],), elements=st.integers(0, 1)))

    found = detections_from(dets, classes, letterbox_for(width, height, 416), threshold)

    assert len(found) <= np.count_nonzero(classes == 0)
    for detection in found:
        assert 0 <= detection.box.x1 < detection.box.x2 <= width
        assert 0 <= detection.box.y1 < detection.box.y2 <= height
        assert threshold <= detection.score <= 1.0
    assert [d.score for d in found] == sorted((d.score for d in found), reverse=True)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, math.nan])
def test_the_threshold_is_a_probability(threshold: float) -> None:
    with pytest.raises(InvalidValueError):
        detections_from(rows([10, 10, 50, 50, 0.9]), labels(0), HD, threshold)


def test_rows_and_labels_must_pair_up() -> None:
    with pytest.raises(InvalidValueError):
        detections_from(rows([10, 10, 50, 50, 0.9]), labels(0, 0), HD, THRESHOLD)


def test_a_score_exactly_at_the_threshold_is_kept() -> None:
    [found] = decode(rows([10, 10, 50, 50, THRESHOLD]), labels(0))

    assert found.score == THRESHOLD
