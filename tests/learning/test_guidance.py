"""COL-02 (phases by time) and COL-04 (sparse sampling) of a guided take."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from vultus.learning.domain import (
    CUE_HINTS,
    CollectPlan,
    PhaseKind,
    PlanSettings,
    SamplerSettings,
    SparseSampler,
    capture_hint,
    luma,
    thumbnail,
)
from vultus.shared.domain import Expression, InvalidValueError

PLAN = CollectPlan(PlanSettings())  # 5 s ready, then 7 x (3 s cue + 10 s capture) = 96 s


def test_the_default_plan_lasts_96_seconds() -> None:
    assert PLAN.total == 96.0


@pytest.mark.parametrize(
    ("elapsed", "kind", "expression"),
    [
        (0.0, PhaseKind.GET_READY, None),
        (4.999, PhaseKind.GET_READY, None),
        (5.0, PhaseKind.CUE, Expression.ANGRY),  # exactly at the end of get-ready: the next phase
        (8.0, PhaseKind.CAPTURE, Expression.ANGRY),
        (17.999, PhaseKind.CAPTURE, Expression.ANGRY),
        (18.0, PhaseKind.CUE, Expression.DISGUST),
        (21.0, PhaseKind.CAPTURE, Expression.DISGUST),
        (83.0, PhaseKind.CUE, Expression.NEUTRAL),
        (86.0, PhaseKind.CAPTURE, Expression.NEUTRAL),
        (95.999, PhaseKind.CAPTURE, Expression.NEUTRAL),
        (96.0, PhaseKind.DONE, None),
        (1e6, PhaseKind.DONE, None),
    ],
)
def test_phase_at_every_boundary(elapsed: float, kind: PhaseKind, expression: Expression | None) -> None:
    phase = PLAN.phase_at(elapsed)
    assert (phase.kind, phase.expression) == (kind, expression)


def test_phases_follow_the_canonical_order() -> None:
    captures = [PLAN.phase_at(5.0 + 13 * i + 3).expression for i in range(7)]
    assert captures == list(Expression)


def test_seconds_left_in_a_phase() -> None:
    assert PLAN.phase_at(9.5).left(9.5) == pytest.approx(8.5)
    assert PLAN.phase_at(100.0).left(100.0) == 0.0


def test_no_get_ready_phase_without_a_delay_and_a_subset_plan() -> None:
    plan = CollectPlan(
        PlanSettings(start_delay=0.0, cue_seconds=1.0, capture_seconds=3.0, expressions=(Expression.HAPPY,))
    )
    assert plan.phase_at(0.0).kind is PhaseKind.CUE
    assert plan.phase_at(1.0).kind is PhaseKind.CAPTURE
    assert plan.phase_at(1.0).expression is Expression.HAPPY
    assert plan.phase_at(4.0).kind is PhaseKind.DONE
    assert plan.total == 4.0


@pytest.mark.parametrize("elapsed", [-0.001, float("nan"), float("inf")])
def test_phase_at_refuses_impossible_moments(elapsed: float) -> None:
    with pytest.raises(InvalidValueError):
        PLAN.phase_at(elapsed)


# --- COL-04: sampling -------------------------------------------------------------------------------


def flat(level: float) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
    return np.full((16, 16), level, dtype=np.float32)


def test_the_first_face_is_kept() -> None:
    assert SparseSampler(SamplerSettings()).offer(0.0, flat(100))


def test_kept_exactly_at_min_interval_and_min_change() -> None:
    sampler = SparseSampler(SamplerSettings(min_interval=0.25, min_change=2.0))
    assert sampler.offer(1.0, flat(100))
    assert sampler.offer(1.25, flat(102))  # Δt = 0.25 and change = 2.0 exactly (L-009)


def test_refused_just_below_either_threshold() -> None:
    sampler = SparseSampler(SamplerSettings(min_interval=0.25, min_change=2.0))
    assert sampler.offer(1.0, flat(100))
    assert not sampler.offer(1.2499, flat(150))  # too soon, however different
    assert not sampler.offer(1.5, flat(101.99))  # late enough, too similar
    assert sampler.offer(1.5, flat(98))  # both met: kept, measured from the last KEPT face (t = 1.0)
    assert not sampler.offer(1.7, flat(120))  # 0.2 s after the new last kept face


def test_change_is_a_mean_absolute_difference() -> None:
    sampler = SparseSampler(SamplerSettings(min_interval=0.0, min_change=2.0))
    assert sampler.offer(0.0, flat(100))
    half = flat(100)
    half[:8] = 104  # half the cells +4: mean |Δ| = 2.0
    assert sampler.offer(0.0, half)
    opposite = flat(104)
    opposite[:8] = 97  # vs `half`: top -7, bottom +4 -> signed mean -1.5, mean |Δ| 5.5
    assert float((opposite - half).mean()) == pytest.approx(-1.5)
    assert sampler.offer(0.0, opposite)  # kept: a signed mean would have refused it


def test_thumbnails_of_another_shape_are_refused() -> None:
    sampler = SparseSampler(SamplerSettings())
    sampler.offer(0.0, flat(1))
    with pytest.raises(InvalidValueError, match="shape"):
        sampler.offer(1.0, np.zeros((8, 8), dtype=np.float32))


# --- thumbnail and luma ------------------------------------------------------------------------------


@given(
    arrays(
        np.float32, st.tuples(st.integers(1, 70), st.integers(1, 70)), elements=st.floats(0, 255, width=32)
    )
)
def test_thumbnail_is_16_by_16_block_means_within_the_image_range(
    grey: np.ndarray[tuple[int, int], np.dtype[np.float32]],
) -> None:
    thumb = thumbnail(grey)
    assert thumb.shape == (16, 16)
    assert thumb.dtype == np.float32
    assert thumb.min() >= grey.min() - 1e-3
    assert thumb.max() <= grey.max() + 1e-3


def test_thumbnail_of_a_divisible_image_averages_each_block() -> None:
    grey = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)
    expected = grey.reshape(16, 2, 16, 2).mean(axis=(1, 3))
    np.testing.assert_allclose(thumbnail(grey), expected, rtol=1e-6)


def test_thumbnail_of_a_single_pixel_repeats_it() -> None:
    np.testing.assert_array_equal(thumbnail(np.array([[7.0]], dtype=np.float32)), flat(7))


def test_luma_uses_bt601_weights_on_bgr() -> None:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[..., 0], image[..., 1], image[..., 2] = 100, 50, 200  # B, G, R
    np.testing.assert_allclose(
        luma(image), np.full((2, 2), 0.114 * 100 + 0.587 * 50 + 0.299 * 200), rtol=1e-6
    )
    grey = np.full((3, 4), 9, dtype=np.uint8)
    np.testing.assert_array_equal(luma(grey), grey.astype(np.float32))
    with pytest.raises(InvalidValueError):
        luma(np.zeros((2, 2, 4), dtype=np.uint8))


def test_capture_hint_is_subtle_to_strong_except_neutral() -> None:  # COL-08
    assert capture_hint(Expression.SAD) == "start subtle, end strong - move your head a little"
    assert capture_hint(Expression.NEUTRAL) == "relaxed face - move your head a little"
    assert set(CUE_HINTS) == set(Expression)
    assert CUE_HINTS[Expression.NEUTRAL] == "relaxed face, no expression"
