"""Owner takes on disk for tests: each frame one flat grey, the shade the stand-in model reads as its
expression (`tests.face.expression_models.shade`)."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from tests.face.expression_models import shade
from vultus.learning.adapters.takes import TakeFolderWriter
from vultus.learning.domain import KeptFace, PlanSettings, SamplerSettings, TakeSummary
from vultus.shared.domain import BoundingBox, Expression, Frame

BOX = BoundingBox(140, 100, 180, 150)
KEYPOINTS = np.array([[152, 118], [168, 118], [160, 128], [153, 138], [167, 138]], dtype=np.float32)
SHOWN = (Expression.HAPPY, Expression.SAD, Expression.NEUTRAL)


def write_take(root: Path, minute: int, faces_per_expression: int = 3, tags: tuple[str, ...] = ()) -> str:
    """A complete take started at 10:`minute`; returns its id."""
    started = datetime(2026, 12, 6, 10, minute, tzinfo=UTC)
    take = TakeFolderWriter(
        root, started=started, tags=tags, source="camera 0", camera=0, version="0.1.0",
        clock=lambda: started + timedelta(seconds=90),
    )  # fmt: skip
    for expression in SHOWN:
        frame = Frame(0, 0.0, np.full((240, 320, 3), shade(expression), dtype=np.uint8))
        for n in range(faces_per_expression):
            take.add(frame, KeptFace(expression, n * 0.5, BOX, 0.9, KEYPOINTS.copy()))
    return take.finish(TakeSummary(PlanSettings(), SamplerSettings(), (320, 240), 300, 0)).id


def write_tagged_takes(root: Path) -> list[str]:
    """Six takes, three `far` and three `near`."""
    tags = [("far",), ("far",), ("near",), ("near",), ("far",), ("near",)]
    return [write_take(root, minute, tags=tag) for minute, tag in enumerate(tags)]
