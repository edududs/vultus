"""CRP-01..03: `FacePixels`, the one function that turns a face into model input everywhere."""

import tempfile
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from vultus.face.adapters.crop import FacePixels
from vultus.face.domain import pixel_square, replicate_crop
from vultus.learning.adapters.takes import TakeFolderWriter, read_takes
from vultus.learning.domain import (
    FaceCropPolicy,
    FaceSidecar,
    KeptFace,
    ModelInterface,
    PlanSettings,
    SamplerSettings,
    TakeSummary,
)
from vultus.shared.domain import BoundingBox, Expression, Frame

type Image = NDArray[np.uint8]
GRID = [FaceCropPolicy(scale=s, aligned=a) for s in (1.0, 1.1, 1.25, 1.4, 1.5) for a in (False, True)]


def smooth_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    grey = 128 + 60 * np.sin(xx / 23) * np.cos(yy / 31) + 30 * np.sin((xx + yy) / 57)
    return np.dstack([grey, np.roll(grey, 40, 1), np.roll(grey, 80, 0)]).clip(0, 255).astype(np.uint8)


def keypoints_for(box: BoundingBox, tilt: float = 6.0) -> np.ndarray:
    cx, cy = box.center
    return np.array(
        [[cx - 15, cy - 10], [cx + 15, cy - 10 + tilt], [cx, cy + 5], [cx - 10, cy + 15], [cx + 10, cy + 16]],
        dtype=np.float32,
    )


def m6_pixels(image: np.ndarray, box: BoundingBox, scale: float, side: int = 48) -> np.ndarray:
    """The v0.1.0 classifier's crop, written out: replicate square -> BT.601 grey -> area resize."""
    pixels = replicate_crop(image, pixel_square(FaceCropPolicy(scale=scale).crop_box(box)))
    return cv2.resize(cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY), (side, side), interpolation=cv2.INTER_AREA)


def box_at(x: float, y: float, width: float, height: float) -> BoundingBox:
    return BoundingBox(x, y, x + width, y + height)


boxes = st.builds(
    box_at,
    st.floats(-40, 600),
    st.floats(-40, 400),
    st.floats(4, 300),
    st.floats(4, 300),
)


@given(boxes, st.sampled_from([1.0, 1.25, 1.5, 2.0]), st.integers(0, 2**32 - 1))
def test_unaligned_pixels_are_the_m6_crop_exactly(box: BoundingBox, scale: float, seed: int) -> None:
    """CRP-01."""
    image = np.random.default_rng(seed).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    pixels = FacePixels(FaceCropPolicy(scale=scale)).crop(image, box, keypoints_for(box))
    assert pixels.shape == (48, 48)
    assert pixels.dtype == np.uint8
    np.testing.assert_array_equal(pixels, m6_pixels(image, box, scale))


def test_the_interface_sets_the_side() -> None:
    box = BoundingBox(100, 100, 160, 180)
    pixels = FacePixels(FaceCropPolicy(), ModelInterface(side=64)).crop(
        smooth_frame(), box, keypoints_for(box)
    )
    assert pixels.shape == (64, 64)


def test_a_grey_image_is_cropped_without_conversion() -> None:
    box = BoundingBox(100, 100, 160, 180)
    colour = smooth_frame()
    grey = np.asarray(cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    policy = FacePixels(FaceCropPolicy())
    np.testing.assert_array_equal(
        policy.crop(grey, box, keypoints_for(box)), policy.crop(colour, box, keypoints_for(box))
    )
    assert policy.policy == FaceCropPolicy()


def eyes_image(angle_degrees: float) -> tuple[np.ndarray, BoundingBox, np.ndarray]:
    """A bright frame with two dark eyes 40 px apart, tilted by `angle_degrees` about the box centre."""
    image = np.full((400, 400, 3), 200, dtype=np.uint8)
    box = BoundingBox(160, 160, 240, 240)
    cx, cy = box.center
    angle = np.radians(angle_degrees)
    eyes = [(cx + dx * np.cos(angle), cy + dx * np.sin(angle) - 0) for dx in (-20.0, 20.0)]
    for x, y in eyes:
        cv2.circle(image, (round(x), round(y)), 4, (0, 0, 0), -1)
    keypoints = np.array([*eyes, (cx, cy + 10), (cx - 10, cy + 20), (cx + 10, cy + 20)], dtype=np.float32)
    return image, box, keypoints


def dark_rows(pixels: np.ndarray) -> tuple[float, float]:
    """The mean row of the dark pixels in the left and in the right half."""
    half = pixels.shape[1] // 2
    rows = [np.nonzero(part < 100)[0].mean() for part in (pixels[:, :half], pixels[:, half:])]
    return rows[0], rows[1]


def test_alignment_levels_eyes_tilted_by_twenty_degrees() -> None:
    """CRP-02: at full resolution (side = the square's side) the eyes come out on one row."""
    image, box, keypoints = eyes_image(20.0)
    policy = FaceCropPolicy(scale=1.5, aligned=True)
    side = pixel_square(policy.crop_box(box)).side
    aligned = FacePixels(policy, ModelInterface(side=side)).crop(image, box, keypoints)
    unaligned = FacePixels(FaceCropPolicy(scale=1.5), ModelInterface(side=side)).crop(image, box, keypoints)
    left, right = dark_rows(aligned)
    assert abs(left - right) <= 1
    before_left, before_right = dark_rows(unaligned)
    assert before_right - before_left == pytest.approx(40 * np.sin(np.radians(20)), abs=1.5)


def test_level_eyes_give_the_unaligned_pixels() -> None:
    """CRP-02: on level eyes alignment is a no-op (within one grey level)."""
    image = smooth_frame()
    box = BoundingBox(500, 200, 590, 310)
    keypoints = keypoints_for(box, tilt=0.0)
    aligned = FacePixels(FaceCropPolicy(aligned=True)).crop(image, box, keypoints)
    unaligned = FacePixels(FaceCropPolicy()).crop(image, box, keypoints)
    assert np.abs(aligned.astype(int) - unaligned.astype(int)).max() <= 1


def stored_and_sidecar(
    image: np.ndarray, box: BoundingBox, keypoints: np.ndarray, root: Path
) -> tuple[Image, FaceSidecar]:
    take = TakeFolderWriter(
        root, started=datetime(2026, 12, 6, tzinfo=UTC), tags=(), source="x", camera=0, version="0"
    )
    take.add(Frame(0, 0.0, image), KeptFace(Expression.HAPPY, 0.0, box, 0.9, keypoints))
    take.finish(TakeSummary(PlanSettings(), SamplerSettings(), (image.shape[1], image.shape[0]), 1, 0))
    face = read_takes(root).takes[0].faces()[0]
    stored = cv2.imdecode(np.fromfile(face.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    return np.asarray(stored, dtype=np.uint8), face.sidecar


@settings(max_examples=40, deadline=None)
@given(
    st.floats(0, 1240),
    st.floats(0, 680),
    st.floats(16, 85),  # longest side 1.2 x 85 = 102 px: stored square 255 px <= 256, every pixel kept
)
def test_a_stored_crop_gives_the_frame_pixels(x: float, y: float, size: float) -> None:
    """CRP-03 for faces whose stored crop keeps every pixel, at the frame corners too (L-001): unaligned
    exactly, aligned within one grey level."""
    image = smooth_frame()
    box = BoundingBox(x, y, x + size, y + size * 1.2)
    keypoints = keypoints_for(box)
    with tempfile.TemporaryDirectory() as folder:
        stored, sidecar = stored_and_sidecar(image, box, keypoints, Path(folder))
    assert sidecar.stored_side == sidecar.square[2]
    for policy in GRID:
        pixels = FacePixels(policy)
        again = pixels.crop(stored, sidecar.box, sidecar.keypoints).astype(int)
        direct = pixels.crop(image, box, keypoints).astype(int)
        if policy.aligned:  # the same rotation from float centres a whole number apart: bilinear rounding
            assert np.abs(again - direct).max() <= 1, policy
        else:
            np.testing.assert_array_equal(again, direct, str(policy))


@pytest.mark.parametrize(
    "box",
    [BoundingBox(500, 150, 700, 400), BoundingBox(1100, 400, 1280, 640), BoundingBox(-30, -40, 170, 200)],
    ids=["large", "large at the edge", "large past the corner"],
)
def test_a_downscaled_stored_crop_gives_the_frame_pixels_within_a_grey_level_or_two(
    tmp_path: Path, box: BoundingBox
) -> None:
    """CRP-03 for faces over 102 px: stored at 256 px, so the two area resizes differ slightly."""
    image = smooth_frame()
    keypoints = keypoints_for(box)
    stored, sidecar = stored_and_sidecar(image, box, keypoints, tmp_path)
    assert sidecar.stored_side == 256
    for policy in GRID:
        pixels = FacePixels(policy)
        diff = np.abs(
            pixels.crop(stored, sidecar.box, sidecar.keypoints).astype(int)
            - pixels.crop(image, box, keypoints).astype(int)
        )
        assert diff.mean() <= 2.0, policy
        assert diff.max() <= 16, policy  # an edge pixel of a high-contrast pattern; measured up to 10
