"""Face <-> person association (ASC-01..05)."""

import math
from collections.abc import Sequence

from hypothesis import given
from hypothesis import strategies as st

from vultus.face.domain import FaceAssignment, associate
from vultus.shared.domain import BoundingBox


@st.composite
def boxes(draw: st.DrawFn, max_side: float = 400.0) -> BoundingBox:
    x = draw(st.integers(0, 1000))
    y = draw(st.integers(0, 1000))
    width = draw(st.integers(1, int(max_side)))
    height = draw(st.integers(1, int(max_side)))
    return BoundingBox(x, y, x + width, y + height)


people_lists = st.lists(boxes(), max_size=5)
face_lists = st.lists(boxes(max_side=80), max_size=6)


def inside(face: BoundingBox, person: BoundingBox) -> bool:
    cx, cy = face.center
    return person.x1 <= cx <= person.x2 and person.y1 <= cy <= person.y2


def spec_greedy(people: Sequence[BoundingBox], faces: Sequence[BoundingBox]) -> tuple[int | None, ...]:
    """ASC-02 as written: eligible pairs sorted by (cost, person, face), taken greedily."""
    pairs: list[tuple[float, int, int]] = []
    for p, person in enumerate(people):
        anchor = (person.center[0], person.y1 + 0.1 * person.height)
        for f, face in enumerate(faces):
            if inside(face, person):
                fx, fy = face.center
                pairs.append((math.hypot(fx - anchor[0], fy - anchor[1]) / person.width, p, f))
    chosen: list[int | None] = [None] * len(people)
    taken: set[int] = set()
    for _, p, f in sorted(pairs):
        if chosen[p] is None and f not in taken:
            chosen[p] = f
            taken.add(f)
    return tuple(chosen)


@given(people_lists, face_lists)
def test_each_person_gets_at_most_one_face_and_each_face_at_most_one_person(
    people: list[BoundingBox], faces: list[BoundingBox]
) -> None:
    assignment = associate(people, faces)

    assert len(assignment.faces) == len(people)
    assigned = [f for f in assignment.faces if f is not None]
    assert len(assigned) == len(set(assigned))
    assert all(0 <= f < len(faces) for f in assigned)


@given(people_lists, face_lists)
def test_an_assigned_face_has_its_centre_inside_its_person(
    people: list[BoundingBox], faces: list[BoundingBox]
) -> None:
    assignment = associate(people, faces)

    for person, face in zip(people, assignment.faces, strict=True):
        if face is not None:
            assert inside(faces[face], person)


@given(people_lists, face_lists)
def test_no_unmatched_face_lies_inside_an_unmatched_person(
    people: list[BoundingBox], faces: list[BoundingBox]
) -> None:
    assignment = associate(people, faces)

    free_faces = set(range(len(faces))) - {f for f in assignment.faces if f is not None}
    for person, face in zip(people, assignment.faces, strict=True):
        if face is None:
            assert not any(inside(faces[f], person) for f in free_faces)


@given(people_lists, face_lists)
def test_dropped_counts_the_faces_nobody_got(people: list[BoundingBox], faces: list[BoundingBox]) -> None:
    assignment = associate(people, faces)

    assert assignment.dropped == len(faces) - sum(f is not None for f in assignment.faces)


@given(people_lists, face_lists)
def test_pairs_are_chosen_greedily_by_head_anchor_cost(
    people: list[BoundingBox], faces: list[BoundingBox]
) -> None:
    assert associate(people, faces).faces == spec_greedy(people, faces)


@given(face_lists)
def test_without_people_every_face_is_dropped(faces: list[BoundingBox]) -> None:
    assert associate([], faces) == FaceAssignment((), len(faces))


@given(people_lists)
def test_without_faces_nobody_gets_one(people: list[BoundingBox]) -> None:
    assert associate(people, []) == FaceAssignment((None,) * len(people), 0)


def test_a_face_inside_two_people_goes_to_the_one_whose_head_anchor_is_nearer() -> None:
    tall = BoundingBox(0, 0, 200, 600)  # head anchor (100, 60), centre (100, 300)
    short = BoundingBox(150, 0, 350, 200)  # head anchor (250, 20), centre (250, 100)
    face = BoundingBox(160, 100, 200, 140)  # centre (180, 120): inside both, nearer the short box's centre

    assert associate([tall, short], [face]) == FaceAssignment((0, None), 0)


def test_a_face_centre_on_the_person_edge_is_eligible() -> None:
    person = BoundingBox(100, 100, 200, 400)
    face_centred_on_left_edge = BoundingBox(90, 100, 110, 120)  # centre (100, 110)

    assert associate([person], [face_centred_on_left_edge]) == FaceAssignment((0,), 0)


def test_a_face_outside_every_person_is_dropped() -> None:
    person = BoundingBox(0, 0, 100, 300)
    near = BoundingBox(40, 10, 60, 30)
    far = BoundingBox(500, 10, 520, 30)

    assert associate([person], [far, near]) == FaceAssignment((1,), 1)


def test_ties_go_to_the_lower_person_then_the_lower_face() -> None:
    same = BoundingBox(0, 0, 100, 300)
    face = BoundingBox(40, 20, 60, 40)
    twin = BoundingBox(40, 20, 60, 40)

    assert associate([same, same], [face]) == FaceAssignment((0, None), 0)
    assert associate([same], [face, twin]) == FaceAssignment((0,), 1)
