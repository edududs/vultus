"""Splitting the owner's takes by take, never by frame (TSP-01..05); what the takes still lack (LST-02/03).

Each take gets a rank from `sha256("<seed>:<id>")`, so its rank does not depend on the other takes: adding a
take moves another between roles only when it covers the same tag with a lower rank.
"""

import hashlib
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from vultus.shared.domain import Expression, InvalidValueError

from .collection import TakeMeta

MIN_TAKES = 3
MIN_TAKES_TO_TRAIN = 8
"""The recording protocol's minimum before training: every tag value on 4 takes (two axes x two sides x 2)."""
MIN_FACES_PER_EXPRESSION = 20
COVERED = 2
"""A tag is covered by a role when at least this many of the takes it is drawn from carry it."""


class Role(StrEnum):
    TEST = "test"
    VALIDATION = "validation"
    TRAIN = "train"


@dataclass(frozen=True, slots=True)
class TakeKey:
    id: str
    tags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TakeSplit:
    """Take ids per role, each sorted."""

    seed: int
    test: tuple[str, ...]
    validation: tuple[str, ...]
    train: tuple[str, ...]

    def role_of(self, take_id: str) -> Role:
        if take_id in self.test:
            return Role.TEST
        if take_id in self.validation:
            return Role.VALIDATION
        if take_id in self.train:
            return Role.TRAIN
        msg = f"take {take_id} is not in this split"
        raise InvalidValueError(msg)

    def ids(self, role: Role) -> tuple[str, ...]:
        return {Role.TEST: self.test, Role.VALIDATION: self.validation, Role.TRAIN: self.train}[role]


def take_rank(seed: int, take_id: str) -> str:
    return hashlib.sha256(f"{seed}:{take_id}".encode()).hexdigest()


def _cover(pool: Sequence[TakeKey], seed: int) -> list[TakeKey]:
    """Takes of `pool` covering every tag carried by >= 2 of them: while one is uncovered, the rarest (then by
    name) picks the take with it covering the most uncovered tags, the lowest rank on ties. The lowest-rank
    take of `pool` when no tag qualifies."""
    counts = Counter(tag for key in pool for tag in key.tags)
    uncovered = {tag for tag, n in counts.items() if n >= COVERED}
    chosen: list[TakeKey] = []
    while uncovered:
        tag = min(uncovered, key=lambda t: (counts[t], t))
        candidates = [key for key in pool if tag in key.tags and key not in chosen]
        best = min(candidates, key=lambda k: (-len(uncovered.intersection(k.tags)), take_rank(seed, k.id)))
        chosen.append(best)
        uncovered -= set(best.tags)
    return chosen or [min(pool, key=lambda k: take_rank(seed, k.id))]


def split_takes(takes: Iterable[TakeKey], seed: int) -> TakeSplit:
    keys = sorted(takes, key=lambda key: key.id)
    ids = [key.id for key in keys]
    if len(set(ids)) != len(ids):
        msg = f"take ids must be unique, got {ids}"
        raise InvalidValueError(msg)
    if len(keys) < MIN_TAKES:
        msg = f"need at least {MIN_TAKES} takes, have {len(keys)}"
        raise InvalidValueError(msg)
    test = _cover(keys, seed)
    rest = [key for key in keys if key not in test]
    validation = _cover(rest, seed)
    train = [key for key in rest if key not in validation]
    if not train:
        msg = f"no take is left to train on: {len(test)} test and {len(validation)} validation of {len(keys)}"
        raise InvalidValueError(msg)
    return TakeSplit(seed, *(tuple(sorted(key.id for key in role)) for role in (test, validation, train)))


@dataclass(frozen=True, slots=True)
class TagCoverage:
    tag: str
    takes: int
    faces: tuple[int, ...]  # per expression, `tuple(Expression)` order


def tag_coverage(metas: Sequence[TakeMeta]) -> list[TagCoverage]:
    """Per tag (sorted): how many takes carry it and their faces per expression."""
    tags = sorted({tag for meta in metas for tag in meta.tags})
    return [
        TagCoverage(
            tag,
            sum(tag in meta.tags for meta in metas),
            tuple(sum(meta.counts[i] for meta in metas if tag in meta.tags) for i in range(len(Expression))),
        )
        for tag in tags
    ]


def missing(metas: Sequence[TakeMeta]) -> list[str]:
    """What the takes still lack (LST-03): tags on fewer than 3 takes, planned expressions with fewer than 20
    faces in a take, fewer than 8 takes."""
    lacking: list[str] = []
    if len(metas) < MIN_TAKES_TO_TRAIN:
        lacking.append(f"{len(metas)} takes: {MIN_TAKES_TO_TRAIN} are the minimum to train")
    lacking += [
        f"tag {cover.tag}: {cover.takes} take{'s' if cover.takes != 1 else ''} "
        f"({MIN_TAKES} needed to test, validate and train on it)"
        for cover in tag_coverage(metas)
        if cover.takes < MIN_TAKES
    ]
    lacking += [
        f"take {meta.id}: {expression.value} has {meta.count(expression)} faces "
        f"(< {MIN_FACES_PER_EXPRESSION})"
        for meta in metas
        for expression in meta.plan.expressions
        if meta.count(expression) < MIN_FACES_PER_EXPRESSION
    ]
    return lacking


MAX_OWN_SHARE = 0.9


def repeat_factor(share: float, public: int, own: int) -> int:
    """How many times the owner's faces are repeated so they make about `share` of the training set (FTN-01):
    `max(1, round(share * public / ((1 - share) * own)))`, `share` in (0, 0.9]."""
    if not 0.0 < share <= MAX_OWN_SHARE:
        msg = f"the owner's share must be in (0, {MAX_OWN_SHARE}], got {share}"
        raise InvalidValueError(msg)
    if public < 0 or own < 1:
        msg = f"need >= 1 own face and >= 0 public ones, got {own} and {public}"
        raise InvalidValueError(msg)
    return max(1, round(share * public / ((1.0 - share) * own)))
