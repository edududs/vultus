"""The owner's own expression data: takes, their condition tags and one sidecar per stored face (R4).

A **take** is one guided recording of the expressions under one set of conditions (tags such as
`glasses`, `far`, `lamp`). Each kept face is stored as a generous square crop plus a sidecar holding the
detector's box and keypoints in that crop's pixels, so any crop or alignment can be re-applied offline.
"""

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import BoundingBox, Expression, InvalidValueError, is_unit_interval, point_count

from .json_fields import JsonFields

TAKE_SCHEMA = "vultus.collect-take/1"
STORED_SCALE = 2.5
"""The stored square is this many times the face box's longer side: any crop scale up to 1.5, rotated to any
angle, still fits inside it (1.5 x sqrt(2) < 2.5)."""
STORED_MAX_SIDE = 256
"""Stored squares larger than this are downscaled to it (area interpolation)."""

_TAG = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_TAKE_ID = re.compile(r"\d{8}-\d{6}(-[1-9]\d*)?")
_KEYPOINTS = 5
_ORDER = tuple(Expression)


def _require(condition: bool, message: str) -> None:  # noqa: FBT001 - a predicate, not a flag
    if not condition:
        raise InvalidValueError(message)


def normalise_tags(raw: Iterable[str]) -> tuple[str, ...]:
    """Condition tags lower-cased, without duplicates, sorted; a tag outside `[a-z0-9][a-z0-9-]{0,31}` is
    refused, named in the error."""
    tags = {tag.strip().lower() for tag in raw}
    bad = sorted(tag for tag in tags if _TAG.fullmatch(tag) is None)
    _require(not bad, f"condition tags must match [a-z0-9][a-z0-9-]{{0,31}}: {bad}")
    return tuple(sorted(tags))


def canonical_order(expressions: Iterable[Expression]) -> tuple[Expression, ...]:
    """`expressions` without duplicates, in `tuple(Expression)` order (AD-012)."""
    chosen = set(expressions)
    return tuple(expression for expression in _ORDER if expression in chosen)


@dataclass(frozen=True, slots=True)
class PlanSettings:
    """A take's timeline: `start_delay` to get ready, then for each expression a cue and a capture."""

    start_delay: float = 5.0
    cue_seconds: float = 3.0
    capture_seconds: float = 10.0
    expressions: tuple[Expression, ...] = _ORDER

    def __post_init__(self) -> None:
        _require(
            math.isfinite(self.start_delay) and self.start_delay >= 0,
            f"start_delay must be finite and >= 0, got {self.start_delay}",
        )
        for name, value in (("cue_seconds", self.cue_seconds), ("capture_seconds", self.capture_seconds)):
            _require(math.isfinite(value) and value > 0, f"{name} must be finite and > 0, got {value}")
        _require(
            bool(self.expressions) and self.expressions == canonical_order(self.expressions),
            "expressions must be non-empty, unique and in tuple(Expression) order",
        )


@dataclass(frozen=True, slots=True)
class SamplerSettings:
    """A face is kept only `min_interval` seconds after the last kept one and when its thumbnail changed by
    at least `min_change` grey levels (mean absolute difference)."""

    min_interval: float = 0.25
    min_change: float = 2.0

    def __post_init__(self) -> None:
        for name, value in (("min_interval", self.min_interval), ("min_change", self.min_change)):
            _require(math.isfinite(value) and value >= 0, f"{name} must be finite and >= 0, got {value}")


@dataclass(frozen=True, slots=True)
class TakeMeta:
    """What `take.json` records about one complete take (TAK-02)."""

    id: str
    started: datetime
    finished: datetime
    tags: tuple[str, ...]
    source: str
    camera: int | None
    resolution: tuple[int, int]
    plan: PlanSettings
    sampler: SamplerSettings
    counts: tuple[int, ...]
    frames_seen: int
    frames_with_several_faces: int
    version: str
    stored_scale: float = STORED_SCALE
    stored_max_side: int = STORED_MAX_SIDE

    def __post_init__(self) -> None:
        _require(
            _TAKE_ID.fullmatch(self.id) is not None, f"take id must be YYYYMMDD-HHMMSS[-n], got {self.id!r}"
        )
        _require(self.tags == normalise_tags(self.tags), f"tags must be normalised, got {self.tags}")
        _require(self.finished >= self.started, "a take cannot finish before it starts")
        _require(bool(self.source), "source must be named")
        _require(min(self.resolution) >= 1, f"resolution must be positive, got {self.resolution}")
        _require(
            len(self.counts) == len(_ORDER) and min(self.counts) >= 0,
            "counts must hold one non-negative count per expression",
        )
        _require(
            0 <= self.frames_with_several_faces <= self.frames_seen,
            "frame counts must satisfy 0 <= several faces <= seen",
        )
        _require(self.stored_scale > 0 and self.stored_max_side >= 1, "stored crop settings must be positive")

    @property
    def faces(self) -> int:
        return sum(self.counts)

    def count(self, expression: Expression) -> int:
        return self.counts[_ORDER.index(expression)]

    def to_json_dict(self) -> dict[str, object]:
        return {
            "schema": TAKE_SCHEMA,
            "id": self.id,
            "started": self.started.isoformat(),
            "finished": self.finished.isoformat(),
            "tags": list(self.tags),
            "source": self.source,
            "camera": self.camera,
            "resolution": list(self.resolution),
            "plan": {
                "start_delay": self.plan.start_delay,
                "cue_seconds": self.plan.cue_seconds,
                "capture_seconds": self.plan.capture_seconds,
                "order": [expression.value for expression in self.plan.expressions],
            },
            "sampler": {"min_interval": self.sampler.min_interval, "min_change": self.sampler.min_change},
            "stored_crop": {"scale": self.stored_scale, "max_side": self.stored_max_side},
            "counts": {
                expression.value: count for expression, count in zip(_ORDER, self.counts, strict=True)
            },
            "frames_seen": self.frames_seen,
            "frames_with_several_faces": self.frames_with_several_faces,
            "version": self.version,
        }

    @classmethod
    def from_json_dict(cls, data: object) -> "TakeMeta":
        """Read `take.json`; another schema or a missing / ill-typed field is refused, named."""
        fields = JsonFields(data, "take field")
        _require(fields.value("schema") == TAKE_SCHEMA, f"unknown take schema {fields.value('schema')!r}")
        plan, sampler = fields.section("plan"), fields.section("sampler")
        stored, counts = fields.section("stored_crop"), fields.section("counts")
        return cls(
            id=fields.text("id"),
            started=_moment(fields, "started"),
            finished=_moment(fields, "finished"),
            tags=fields.texts("tags"),
            source=fields.text("source"),
            camera=fields.optional_integer("camera"),
            resolution=_pair(fields.integers("resolution", 2)),
            plan=PlanSettings(
                start_delay=plan.number("start_delay"),
                cue_seconds=plan.number("cue_seconds"),
                capture_seconds=plan.number("capture_seconds"),
                expressions=tuple(_expression(name) for name in plan.texts("order")),
            ),
            sampler=SamplerSettings(
                min_interval=sampler.number("min_interval"), min_change=sampler.number("min_change")
            ),
            counts=tuple(counts.integer(expression.value) for expression in _ORDER),
            frames_seen=fields.integer("frames_seen"),
            frames_with_several_faces=fields.integer("frames_with_several_faces"),
            version=fields.text("version"),
            stored_scale=stored.number("scale"),
            stored_max_side=stored.integer("max_side"),
        )


@dataclass(frozen=True, slots=True, eq=False)
class FaceSidecar:
    """One stored face (TAK-01). `square` (x, y, side) is the stored region in frame pixels, downscaled to
    `stored_side`; `box` and `keypoints` (5 x 2 float32, owned — AD-012) are in stored-crop pixels."""

    expression: Expression
    seconds: float
    frame_index: int
    score: float
    frame_box: BoundingBox
    square: tuple[int, int, int]
    stored_side: int
    box: BoundingBox
    keypoints: NDArray[np.float32]

    def __post_init__(self) -> None:
        _require(
            math.isfinite(self.seconds) and self.seconds >= 0, f"seconds must be >= 0, got {self.seconds}"
        )
        _require(self.frame_index >= 0, f"frame_index must be >= 0, got {self.frame_index}")
        _require(is_unit_interval(self.score), f"score must be in [0, 1], got {self.score}")
        _require(
            1 <= self.stored_side <= self.square[2],
            f"stored_side must be in [1, {self.square[2]}], got {self.stored_side}",
        )
        _require(point_count(self.keypoints) == _KEYPOINTS, "keypoints must be a finite float32 5 x 2 array")

    @property
    def face_px(self) -> float:
        """The face's size in the frame: the longer side of its box, in pixels (near vs far)."""
        return max(self.frame_box.width, self.frame_box.height)

    @property
    def scale(self) -> float:
        """Stored-crop pixels per frame pixel."""
        return self.stored_side / self.square[2]

    def to_json_dict(self) -> dict[str, object]:
        return {
            "expression": self.expression.value,
            "seconds": self.seconds,
            "frame_index": self.frame_index,
            "score": self.score,
            "frame_box": _corners(self.frame_box),
            "face_px": self.face_px,
            "square": list(self.square),
            "stored_side": self.stored_side,
            "box": _corners(self.box),
            "keypoints": self.keypoints.astype(float).tolist(),
        }

    @classmethod
    def from_json_dict(cls, data: object) -> "FaceSidecar":
        fields = JsonFields(data, "sidecar field")
        rows = fields.items("keypoints")
        _require(len(rows) == _KEYPOINTS, "sidecar field keypoints must hold 5 points")
        points = [JsonFields({"point": row}, "sidecar field keypoints").numbers("point", 2) for row in rows]
        x, y, side = fields.integers("square", 3)
        return cls(
            expression=_expression(fields.text("expression")),
            seconds=fields.number("seconds"),
            frame_index=fields.integer("frame_index"),
            score=fields.number("score"),
            frame_box=BoundingBox(*fields.numbers("frame_box", 4)),
            square=(x, y, side),
            stored_side=fields.integer("stored_side"),
            box=BoundingBox(*fields.numbers("box", 4)),
            keypoints=np.array(points, dtype=np.float32),
        )


@dataclass(frozen=True, slots=True, eq=False)
class KeptFace:
    """A face the sampler kept: its label, seconds since its capture phase began, and YuNet's box, score and
    5 keypoints (float32 5 x 2, frame pixels, owned — AD-012)."""

    expression: Expression
    seconds: float
    box: BoundingBox
    score: float
    keypoints: NDArray[np.float32]

    def __post_init__(self) -> None:
        _require(
            math.isfinite(self.seconds) and self.seconds >= 0, f"seconds must be >= 0, got {self.seconds}"
        )
        _require(is_unit_interval(self.score), f"score must be in [0, 1], got {self.score}")
        _require(point_count(self.keypoints) == _KEYPOINTS, "keypoints must be a finite float32 5 x 2 array")


@dataclass(frozen=True, slots=True)
class TakeSummary:
    """What the guided loop knows about a take once it ends: the settings it ran with and what it saw.
    `resolution` is `None` when no frame arrived."""

    plan: PlanSettings
    sampler: SamplerSettings
    resolution: tuple[int, int] | None
    frames_seen: int
    frames_with_several_faces: int


def stored_side_for(side: int, max_side: int = STORED_MAX_SIDE) -> int:
    """The side a stored square of `side` frame pixels is saved at."""
    _require(side >= 1 and max_side >= 1, "sides must be >= 1")
    return min(side, max_side)


def face_sidecar(  # noqa: PLR0913 - one parameter per recorded fact
    *,
    expression: Expression,
    seconds: float,
    frame_index: int,
    score: float,
    frame_box: BoundingBox,
    frame_keypoints: NDArray[np.float32],
    square: tuple[int, int, int],
    max_side: int = STORED_MAX_SIDE,
) -> FaceSidecar:
    """The sidecar of a face whose stored region is `square` (frame pixels): box and keypoints mapped into
    the stored crop (`(p - origin) x stored_side / side`)."""
    x, y, side = square
    stored_side = stored_side_for(side, max_side)
    scale = stored_side / side
    origin = np.array([x, y], dtype=np.float64)
    points = ((frame_keypoints.astype(np.float64) - origin) * scale).astype(np.float32)
    box = BoundingBox(
        (frame_box.x1 - x) * scale,
        (frame_box.y1 - y) * scale,
        (frame_box.x2 - x) * scale,
        (frame_box.y2 - y) * scale,
    )
    return FaceSidecar(expression, seconds, frame_index, score, frame_box, square, stored_side, box, points)


def _corners(box: BoundingBox) -> list[float]:
    return [box.x1, box.y1, box.x2, box.y2]


def _pair(values: tuple[int, ...]) -> tuple[int, int]:
    return values[0], values[1]


def _expression(name: str) -> Expression:
    try:
        return Expression(name)
    except ValueError:
        msg = f"unknown expression {name!r}"
        raise InvalidValueError(msg) from None


def _moment(fields: JsonFields, key: str) -> datetime:
    text = fields.text(key)
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        msg = f"take field {key} must be an ISO 8601 time, got {text!r}"
        raise InvalidValueError(msg) from None


def take_counts(counts: Mapping[Expression, int]) -> tuple[int, ...]:
    """Per-expression counts in `tuple(Expression)` order, absent ones 0."""
    return tuple(counts.get(expression, 0) for expression in _ORDER)
