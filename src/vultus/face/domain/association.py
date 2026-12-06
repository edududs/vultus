"""Which person each face belongs to: at most one face per person, one person per face (ASC-01..05)."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from vultus.shared.domain import BoundingBox

HEAD_ANCHOR = 0.1
"""Where a person's head is expected: this fraction of the box height below its top edge, centred."""


@dataclass(frozen=True, slots=True)
class FaceAssignment:
    """`faces[i]` is the index of person `i`'s face (`None`: no face); `dropped` faces went to nobody."""

    faces: tuple[int | None, ...]
    dropped: int


def associate(people: Sequence[BoundingBox], faces: Sequence[BoundingBox]) -> FaceAssignment:
    """Give each face to the person whose head it is.

    A pair is eligible when the face centre lies inside the person box (edges included). Eligible pairs are
    taken greedily by ascending distance from the face centre to the person's head anchor, over the person's
    width; ties go to the lower person index, then the lower face index.
    """
    pairs = sorted(
        (_cost(person, face), p, f)
        for p, person in enumerate(people)
        for f, face in enumerate(faces)
        if _contains(person, face.center)
    )
    chosen: list[int | None] = [None] * len(people)
    taken: set[int] = set()
    for _, p, f in pairs:
        if chosen[p] is None and f not in taken:
            chosen[p] = f
            taken.add(f)
    return FaceAssignment(tuple(chosen), len(faces) - len(taken))


def _contains(box: BoundingBox, point: tuple[float, float]) -> bool:
    x, y = point
    return box.x1 <= x <= box.x2 and box.y1 <= y <= box.y2


def _cost(person: BoundingBox, face: BoundingBox) -> float:
    fx, fy = face.center
    anchor_x, _ = person.center
    anchor_y = person.y1 + HEAD_ANCHOR * person.height
    return math.hypot(fx - anchor_x, fy - anchor_y) / person.width
