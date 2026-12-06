"""COL-05, COL-07, TAK-01, TAK-02: condition tags, the take record and the per-face sidecar."""

import json
from datetime import UTC, datetime, timedelta
from typing import cast

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.learning.domain import (
    STORED_MAX_SIDE,
    TAKE_SCHEMA,
    FaceSidecar,
    PlanSettings,
    SamplerSettings,
    TakeMeta,
    canonical_order,
    face_sidecar,
    normalise_tags,
    stored_side_for,
    take_counts,
)
from vultus.shared.domain import BoundingBox, Expression, InvalidValueError

STARTED = datetime(2026, 12, 6, 15, 30, 12, tzinfo=UTC)
KEYPOINTS = np.array([[110, 118], [147, 117], [128, 140], [114, 158], [143, 157]], dtype=np.float32)

tag_text = st.from_regex(r"[a-z0-9][a-z0-9-]{0,31}", fullmatch=True)


def make_meta(**changes: object) -> TakeMeta:
    values: dict[str, object] = {
        "id": "20261206-153012",
        "started": STARTED,
        "finished": STARTED + timedelta(seconds=96),
        "tags": ("glasses", "lamp", "near"),
        "source": "camera 0",
        "camera": 0,
        "resolution": (1280, 720),
        "plan": PlanSettings(),
        "sampler": SamplerSettings(),
        "counts": (31, 12, 20, 40, 25, 33, 38),
        "frames_seen": 2790,
        "frames_with_several_faces": 3,
        "version": "0.1.0",
    }
    values.update(changes)
    return TakeMeta(**values)  # pyright: ignore[reportArgumentType] - test builder over typed fields


def through_json(data: dict[str, object]) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(json.dumps(data)))


# --- COL-05: tags --------------------------------------------------------------------------------


@given(st.lists(tag_text, max_size=6))
def test_tags_are_normalised_once_and_for_all(tags: list[str]) -> None:
    normal = normalise_tags(tags)
    assert normal == tuple(sorted(set(tags)))
    assert normalise_tags(normal) == normal


def test_tags_are_lower_cased_and_deduplicated() -> None:
    assert normalise_tags(["Far", "far", " LAMP ", "no-glasses"]) == ("far", "lamp", "no-glasses")


@pytest.mark.parametrize("bad", ["-far", "far away", "lamp!", "", "a" * 33, "über"])
def test_a_bad_tag_is_refused_by_name(bad: str) -> None:
    with pytest.raises(InvalidValueError, match="condition tags") as caught:
        normalise_tags(["near", bad])
    assert repr(bad.strip().lower()) in str(caught.value)
    assert "'near'" not in str(caught.value)


def test_a_tag_of_exactly_32_characters_is_accepted() -> None:
    assert normalise_tags(["a" * 32]) == ("a" * 32,)


# --- COL-02 / COL-07: plan settings ---------------------------------------------------------------


def test_plan_defaults_are_the_protocol() -> None:
    plan = PlanSettings()
    assert (plan.start_delay, plan.cue_seconds, plan.capture_seconds) == (5.0, 3.0, 10.0)
    assert plan.expressions == tuple(Expression)


def test_a_subset_of_expressions_is_put_in_canonical_order() -> None:
    assert canonical_order([Expression.NEUTRAL, Expression.ANGRY, Expression.NEUTRAL]) == (
        Expression.ANGRY,
        Expression.NEUTRAL,
    )
    with pytest.raises(InvalidValueError, match="order"):
        PlanSettings(expressions=(Expression.NEUTRAL, Expression.ANGRY))
    with pytest.raises(InvalidValueError, match="non-empty"):
        PlanSettings(expressions=())


@pytest.mark.parametrize(
    "changes",
    [
        {"start_delay": -0.1},
        {"cue_seconds": 0.0},
        {"capture_seconds": float("inf")},
        {"cue_seconds": float("nan")},
    ],
)
def test_plan_settings_refuse_impossible_times(changes: dict[str, float]) -> None:
    with pytest.raises(InvalidValueError):
        PlanSettings(**changes)  # pyright: ignore[reportArgumentType]


def test_plan_settings_accept_the_smallest_values() -> None:
    PlanSettings(start_delay=0.0, cue_seconds=1e-9, capture_seconds=1e-9)
    SamplerSettings(min_interval=0.0, min_change=0.0)
    with pytest.raises(InvalidValueError):
        SamplerSettings(min_interval=-1e-9)


# --- TAK-02: take.json -----------------------------------------------------------------------------


def test_take_json_holds_every_recorded_fact() -> None:
    data = make_meta().to_json_dict()
    assert data == {
        "schema": TAKE_SCHEMA,
        "id": "20261206-153012",
        "started": "2026-12-06T15:30:12+00:00",
        "finished": "2026-12-06T15:31:48+00:00",
        "tags": ["glasses", "lamp", "near"],
        "source": "camera 0",
        "camera": 0,
        "resolution": [1280, 720],
        "plan": {
            "start_delay": 5.0,
            "cue_seconds": 3.0,
            "capture_seconds": 10.0,
            "order": ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"],
        },
        "sampler": {"min_interval": 0.25, "min_change": 2.0},
        "stored_crop": {"scale": 2.5, "max_side": 256},
        "counts": {
            "angry": 31,
            "disgust": 12,
            "fear": 20,
            "happy": 40,
            "sad": 25,
            "surprise": 33,
            "neutral": 38,
        },
        "frames_seen": 2790,
        "frames_with_several_faces": 3,
        "version": "0.1.0",
    }


def test_take_json_round_trips() -> None:
    meta = make_meta(camera=None, source="dry.mp4", plan=PlanSettings(expressions=(Expression.HAPPY,)))
    assert TakeMeta.from_json_dict(through_json(meta.to_json_dict())) == meta
    assert meta.faces == sum(meta.counts)
    assert meta.count(Expression.DISGUST) == 12


def test_take_json_names_what_it_refuses() -> None:
    data = make_meta().to_json_dict()
    with pytest.raises(InvalidValueError, match="unknown take schema"):
        TakeMeta.from_json_dict({**data, "schema": "vultus.collect-take/2"})
    without = {key: value for key, value in data.items() if key != "frames_seen"}
    with pytest.raises(InvalidValueError, match=r"take field\.frames_seen is missing"):
        TakeMeta.from_json_dict(without)
    plan = cast("dict[str, object]", data["plan"])
    with pytest.raises(InvalidValueError, match=r"take field\.plan\.cue_seconds must be a finite number"):
        TakeMeta.from_json_dict({**data, "plan": {**plan, "cue_seconds": "3"}})
    with pytest.raises(InvalidValueError, match="ISO 8601"):
        TakeMeta.from_json_dict({**data, "started": "yesterday"})


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "take-1"},
        {"id": "20261206-153012-0"},
        {"tags": ("near", "glasses")},
        {"finished": STARTED - timedelta(seconds=1)},
        {"counts": (1, 2, 3)},
        {"frames_with_several_faces": 2791},
        {"resolution": (0, 720)},
    ],
)
def test_take_meta_refuses_inconsistent_records(changes: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        make_meta(**changes)


def test_collision_suffixes_are_valid_ids() -> None:
    assert make_meta(id="20261206-153012-2").id.endswith("-2")
    assert take_counts({Expression.SAD: 4}) == (0, 0, 0, 0, 4, 0, 0)


# --- TAK-01: sidecar -------------------------------------------------------------------------------


def test_stored_side_is_capped_at_256_exactly() -> None:
    assert stored_side_for(256) == STORED_MAX_SIDE == 256
    assert stored_side_for(257) == 256
    assert stored_side_for(255) == 255
    assert stored_side_for(1) == 1


@given(
    x=st.integers(-400, 1200),
    y=st.integers(-400, 700),
    side=st.integers(4, 1500),
    shift=st.floats(0.0, 0.3),
    size=st.floats(0.05, 0.4),
)
def test_sidecar_maps_the_face_into_the_stored_crop_and_back(
    x: int, y: int, side: int, shift: float, size: float
) -> None:
    left, top = x + shift * side, y + shift * side
    frame_box = BoundingBox(left, top, left + size * side, top + size * side)
    keypoints = np.array([[0.3, 0.4], [0.7, 0.4], [0.5, 0.6], [0.35, 0.8], [0.65, 0.8]]) * size * side + [
        left,
        top,
    ]
    sidecar = face_sidecar(
        expression=Expression.HAPPY,
        seconds=1.5,
        frame_index=40,
        score=0.9,
        frame_box=frame_box,
        frame_keypoints=keypoints.astype(np.float32),
        square=(x, y, side),
    )
    scale = sidecar.stored_side / side
    assert sidecar.stored_side == min(side, 256)
    back = sidecar.keypoints.astype(np.float64) / scale + [x, y]
    np.testing.assert_allclose(back, keypoints, atol=1e-3 * max(1.0, side / 256))
    assert sidecar.box.x1 == pytest.approx((frame_box.x1 - x) * scale)
    assert sidecar.box.y2 == pytest.approx((frame_box.y2 - y) * scale)
    assert sidecar.face_px == pytest.approx(size * side)


def test_sidecar_json_is_the_documented_record_and_round_trips() -> None:
    sidecar = face_sidecar(
        expression=Expression.HAPPY,
        seconds=4.32,
        frame_index=1480,
        score=0.93,
        frame_box=BoundingBox(512.0, 201.0, 702.0, 438.0),
        frame_keypoints=KEYPOINTS + np.float32(500),
        square=(311, 23, 512),
    )
    data = through_json(sidecar.to_json_dict())
    assert data["expression"] == "happy"
    assert data["square"] == [311, 23, 512]
    assert data["stored_side"] == 256
    assert data["face_px"] == pytest.approx(237.0)
    assert data["box"] == pytest.approx([100.5, 89.0, 195.5, 207.5])
    back = FaceSidecar.from_json_dict(data)
    assert back.to_json_dict() == sidecar.to_json_dict()
    np.testing.assert_array_equal(back.keypoints, sidecar.keypoints)


def test_sidecar_refuses_bad_records() -> None:
    good = face_sidecar(
        expression=Expression.SAD,
        seconds=0.0,
        frame_index=0,
        score=1.0,
        frame_box=BoundingBox(10, 10, 50, 50),
        frame_keypoints=KEYPOINTS / np.float32(4),
        square=(0, 0, 100),
    )
    data = good.to_json_dict()
    with pytest.raises(InvalidValueError, match="unknown expression 'joy'"):
        FaceSidecar.from_json_dict({**data, "expression": "joy"})
    points = cast("list[object]", data["keypoints"])
    with pytest.raises(InvalidValueError, match="5 points"):
        FaceSidecar.from_json_dict({**data, "keypoints": points[:4]})
    with pytest.raises(InvalidValueError, match="stored_side"):
        FaceSidecar.from_json_dict({**data, "stored_side": 101})
    with pytest.raises(InvalidValueError, match="seconds"):
        FaceSidecar.from_json_dict({**data, "seconds": -0.5})
    with pytest.raises(InvalidValueError, match="must be an object"):
        FaceSidecar.from_json_dict([1, 2])
