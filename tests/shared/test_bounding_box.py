import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.shared.domain import BoundingBox, InvalidBoundingBoxError, InvalidValueError, VultusError

# Realistic pixel space: far beyond any frame, far from float overflow/underflow.
coordinates = st.floats(min_value=-1e6, max_value=1e6)
sizes = st.floats(min_value=1e-3, max_value=1e6)
non_finite = st.sampled_from([math.nan, math.inf, -math.inf])
frame_sizes = st.floats(min_value=1.0, max_value=1e4)


@st.composite
def boxes(draw: st.DrawFn) -> BoundingBox:
    x1, y1 = draw(coordinates), draw(coordinates)
    return BoundingBox(x1, y1, x1 + draw(sizes), y1 + draw(sizes))


def test_invalid_bounding_box_error_is_a_vultus_error() -> None:
    assert issubclass(InvalidBoundingBoxError, InvalidValueError)
    assert issubclass(InvalidBoundingBoxError, VultusError)


@given(coordinates, coordinates, coordinates, sizes)
def test_rejects_x1_not_below_x2(a: float, b: float, y1: float, height: float) -> None:
    with pytest.raises(InvalidBoundingBoxError):
        BoundingBox(max(a, b), y1, min(a, b), y1 + height)


@given(coordinates, coordinates, coordinates, sizes)
def test_rejects_y1_not_below_y2(a: float, b: float, x1: float, width: float) -> None:
    with pytest.raises(InvalidBoundingBoxError):
        BoundingBox(x1, max(a, b), x1 + width, min(a, b))


@given(boxes())
def test_rejects_corners_reversed_on_both_axes(box: BoundingBox) -> None:
    with pytest.raises(InvalidBoundingBoxError):
        BoundingBox(box.x2, box.y2, box.x1, box.y1)


@given(boxes(), st.integers(min_value=0, max_value=3), non_finite)
def test_rejects_any_non_finite_coordinate(box: BoundingBox, position: int, bad: float) -> None:
    values = [box.x1, box.y1, box.x2, box.y2]
    values[position] = bad
    with pytest.raises(InvalidBoundingBoxError):
        BoundingBox(*values)


@pytest.mark.parametrize(
    "corners",
    [
        (0.0, 0.0, 1e-200, 1e-200),  # area underflows to 0.0
        (-1e308, -1e308, 1e308, 1e308),  # width overflows to inf
    ],
)
def test_rejects_boxes_whose_area_is_not_a_finite_positive_float(
    corners: tuple[float, float, float, float],
) -> None:
    with pytest.raises(InvalidBoundingBoxError):
        BoundingBox(*corners)


@given(boxes())
def test_area_is_width_times_height_and_positive(box: BoundingBox) -> None:
    assert box.area == (box.x2 - box.x1) * (box.y2 - box.y1)
    assert box.area > 0


@given(boxes())
def test_center_is_the_midpoint(box: BoundingBox) -> None:
    assert box.center == ((box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2)


@given(boxes(), boxes())
def test_iou_is_symmetric_and_within_unit_interval(a: BoundingBox, b: BoundingBox) -> None:
    assert a.iou(b) == b.iou(a)
    assert 0.0 <= a.iou(b) <= 1.0


@given(boxes())
def test_iou_with_itself_is_one(box: BoundingBox) -> None:
    assert box.iou(box) == 1.0


@given(box=boxes(), width=sizes, gap=st.floats(min_value=0.0, max_value=1e6), horizontal=st.booleans())
def test_iou_of_non_overlapping_or_edge_touching_boxes_is_zero(
    box: BoundingBox, width: float, gap: float, *, horizontal: bool
) -> None:
    if horizontal:
        other = BoundingBox(box.x2 + gap, box.y1, box.x2 + gap + width, box.y2)
    else:
        other = BoundingBox(box.x1, box.y2 + gap, box.x2, box.y2 + gap + width)
    assert box.iou(other) == 0.0


def test_iou_of_partly_overlapping_boxes_is_intersection_over_union() -> None:
    # intersection 1x1, union 4 + 4 - 1
    assert BoundingBox(0, 0, 2, 2).iou(BoundingBox(1, 1, 3, 3)) == pytest.approx(1 / 7)


def test_iou_of_touching_edges_is_zero() -> None:
    assert BoundingBox(0, 0, 1, 1).iou(BoundingBox(1, 0, 2, 1)) == 0.0


@given(boxes(), frame_sizes, frame_sizes)
def test_clip_returns_the_part_inside_the_frame_or_none_when_there_is_none(
    box: BoundingBox, width: float, height: float
) -> None:
    clipped = box.clip(width, height)
    overlaps = box.x1 < width and box.x2 > 0 and box.y1 < height and box.y2 > 0
    assert (clipped is None) == (not overlaps)
    if clipped is not None:
        assert 0 <= clipped.x1 < clipped.x2 <= width
        assert 0 <= clipped.y1 < clipped.y2 <= height
        assert clipped == BoundingBox(max(box.x1, 0), max(box.y1, 0), min(box.x2, width), min(box.y2, height))


@given(sizes, sizes, st.floats(min_value=0.0, max_value=1e3), frame_sizes, frame_sizes)
def test_clip_of_a_box_entirely_outside_the_frame_is_none(
    side: float, other_side: float, offset: float, width: float, height: float
) -> None:
    outside = [
        BoundingBox(width + offset, 0, width + offset + side, other_side),  # right
        BoundingBox(0, height + offset, side, height + offset + other_side),  # below
        BoundingBox(-offset - side, 0, -offset, other_side),  # left
        BoundingBox(0, -offset - other_side, side, -offset),  # above
    ]
    assert [box.clip(width, height) for box in outside] == [None, None, None, None]


def test_clip_cuts_the_parts_outside_the_frame() -> None:
    assert BoundingBox(-5, -5, 10, 10).clip(8, 6) == BoundingBox(0, 0, 8, 6)


def test_clip_keeps_a_box_already_inside_the_frame() -> None:
    assert BoundingBox(1, 2, 3, 4).clip(10, 10) == BoundingBox(1, 2, 3, 4)


@pytest.mark.parametrize("size", [0.0, -1.0, math.nan, math.inf])
def test_clip_rejects_a_frame_size_that_is_not_finite_and_positive(size: float) -> None:
    box = BoundingBox(0, 0, 1, 1)
    with pytest.raises(InvalidValueError):
        box.clip(size, 10)
    with pytest.raises(InvalidValueError):
        box.clip(10, size)
