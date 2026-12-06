"""The tracker's box arrays: IoU means what `BoundingBox.iou` means; a degenerate box overlaps nothing."""

import warnings

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.shared.domain import BoundingBox
from vultus.tracking.domain.boxes import boxes_array, iou_matrix, to_xyah, to_xyxy

coordinate = st.floats(min_value=0.0, max_value=2000.0)
size = st.floats(min_value=1.0, max_value=800.0)


def box_at(x: float, y: float, width: float, height: float) -> BoundingBox:
    return BoundingBox(x, y, x + width, y + height)


valid_boxes = st.builds(box_at, coordinate, coordinate, size, size)
box_lists = st.lists(valid_boxes, max_size=5)


@given(box_lists, box_lists)
def test_iou_matrix_equals_the_pairwise_iou_of_bounding_boxes(
    first: list[BoundingBox], second: list[BoundingBox]
) -> None:
    matrix = iou_matrix(boxes_array(first), boxes_array(second))

    assert matrix.shape == (len(first), len(second))
    for i, a in enumerate(first):
        for j, b in enumerate(second):
            assert matrix[i, j] == pytest.approx(a.iou(b), abs=1e-9)


@given(box_lists)
def test_iou_matrix_of_a_set_with_itself_is_symmetric_with_ones_on_the_diagonal(
    boxes: list[BoundingBox],
) -> None:
    matrix = iou_matrix(boxes_array(boxes), boxes_array(boxes))

    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(matrix), np.ones(len(boxes)))


@pytest.mark.parametrize(
    "degenerate",
    [
        [10.0, 10.0, 10.0, 50.0],  # zero width
        [10.0, 50.0, 40.0, 10.0],  # negative height
        [np.nan, 10.0, 40.0, 50.0],
        [10.0, 10.0, np.inf, 50.0],
    ],
)
def test_a_degenerate_box_overlaps_nothing_without_a_warning(degenerate: list[float]) -> None:
    rows = np.array([degenerate, [10.0, 10.0, 40.0, 50.0]])
    others = np.array([[10.0, 10.0, 40.0, 50.0], [0.0, 0.0, 100.0, 100.0]])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        matrix = iou_matrix(rows, others)

    assert matrix[0].tolist() == [0.0, 0.0]
    assert matrix[1, 0] == 1.0
    assert iou_matrix(others, rows)[:, 0].tolist() == [0.0, 0.0]


def test_an_empty_list_is_a_zero_by_four_array() -> None:
    assert boxes_array([]).shape == (0, 4)
    assert iou_matrix(boxes_array([]), boxes_array([BoundingBox(0, 0, 1, 1)])).shape == (0, 1)


def test_xyah_is_centre_aspect_ratio_and_height() -> None:
    xyah = to_xyah(boxes_array([BoundingBox(10, 20, 50, 100)]))

    assert xyah.tolist() == [[30.0, 60.0, 0.5, 80.0]]


@given(box_lists)
def test_xyah_round_trips_to_the_same_corners(boxes: list[BoundingBox]) -> None:
    corners = boxes_array(boxes)

    np.testing.assert_allclose(to_xyxy(to_xyah(corners)), corners, atol=1e-6)
