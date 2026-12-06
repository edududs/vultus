"""TSP-01..05, LST-02/03: the split by take and what the takes still lack."""

import hashlib
from collections import Counter
from datetime import UTC, datetime

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from vultus.learning.domain import (
    MAX_OWN_SHARE,
    PlanSettings,
    Role,
    SamplerSettings,
    TakeKey,
    TakeMeta,
    TakeSplit,
    missing,
    repeat_factor,
    split_takes,
    tag_coverage,
    take_rank,
)
from vultus.shared.domain import Expression, InvalidValueError

TAGS = ("glasses", "no-glasses", "near", "far", "day", "lamp")


@st.composite
def take_keys(draw: st.DrawFn) -> list[TakeKey]:
    count = draw(st.integers(3, 20))
    return [
        TakeKey(f"20261206-{i:06d}", tuple(sorted(draw(st.sets(st.sampled_from(TAGS), max_size=3)))))
        for i in range(count)
    ]


def split_or_none(keys: list[TakeKey], seed: int) -> TakeSplit | None:
    try:
        return split_takes(keys, seed)
    except InvalidValueError:
        return None


@given(take_keys(), st.integers(0, 2**32))
def test_every_take_has_exactly_one_role(keys: list[TakeKey], seed: int) -> None:
    split = split_or_none(keys, seed)
    assume(split is not None)
    assert split is not None
    assert sorted((*split.test, *split.validation, *split.train)) == sorted(k.id for k in keys)
    assert split.test
    assert split.validation
    assert split.train
    for role in Role:
        assert list(split.ids(role)) == sorted(split.ids(role))
        assert all(split.role_of(take_id) is role for take_id in split.ids(role))


@given(take_keys(), st.integers(0, 2**32))
def test_the_split_is_a_function_of_the_takes_and_the_seed(keys: list[TakeKey], seed: int) -> None:
    assert split_or_none(keys, seed) == split_or_none(list(reversed(keys)), seed)


@given(take_keys(), st.integers(0, 2**32))
def test_test_holds_out_a_take_of_every_tag_on_two_takes(keys: list[TakeKey], seed: int) -> None:
    """TSP-02: the owner's requirement — a held-out take per tag value that can be both trained and tested."""
    split = split_or_none(keys, seed)
    assume(split is not None)
    assert split is not None
    counts = Counter(tag for key in keys for tag in key.tags)
    tested = {tag for key in keys if key.id in split.test for tag in key.tags}
    assert {tag for tag, n in counts.items() if n >= 2} <= tested


@given(take_keys(), st.integers(0, 2**32))
def test_validation_covers_every_tag_left_on_two_takes(keys: list[TakeKey], seed: int) -> None:
    split = split_or_none(keys, seed)
    assume(split is not None)
    assert split is not None
    rest = [key for key in keys if key.id not in split.test]
    counts = Counter(tag for key in rest for tag in key.tags)
    validated = {tag for key in rest if key.id in split.validation for tag in key.tags}
    assert {tag for tag, n in counts.items() if n >= 2} <= validated


def test_the_protocol_minimum_tests_validates_and_trains_on_every_tag() -> None:
    """Eight takes: glasses/no-glasses x near/far, twice, all by day (protocol session A)."""
    keys = [
        TakeKey(f"20261206-1000{i:02d}", (glasses, distance, "day"))
        for i, (glasses, distance) in enumerate(
            [(g, d) for g in ("glasses", "no-glasses") for d in ("near", "far")] * 2
        )
    ]
    for seed in range(20):
        split = split_takes(keys, seed)
        for role in Role:
            covered = {tag for key in keys if key.id in split.ids(role) for tag in key.tags}
            assert covered >= {"glasses", "no-glasses", "near", "far", "day"}, (seed, role)


def test_a_worked_split() -> None:
    """Single-tag takes: the rarest tag first, the lowest sha256 rank within a tag."""
    keys = [
        TakeKey("a", ("far",)),
        TakeKey("b", ("far",)),
        TakeKey("c", ("near",)),
        TakeKey("d", ("near",)),
        TakeKey("e", ("near",)),
    ]
    seed = 7

    def lowest(*ids: str) -> str:
        return min(ids, key=lambda take_id: take_rank(seed, take_id))

    far_test, near_test = lowest("a", "b"), lowest("c", "d", "e")
    near_left = [i for i in ("c", "d", "e") if i != near_test]
    near_validation = lowest(*near_left)
    split = split_takes(keys, seed)
    assert split.test == tuple(sorted((far_test, near_test)))
    assert split.validation == (near_validation,)
    assert set(split.train) == {*"abcde"} - {far_test, near_test, near_validation}


def test_a_take_covering_more_tags_wins_over_rank() -> None:
    keys = [
        TakeKey("a", ("far",)),
        TakeKey("b", ("far", "near")),
        TakeKey("c", ("near",)),
        TakeKey("d", ("near",)),
    ]
    for seed in range(10):
        split = split_takes(keys, seed)
        assert split.test == ("b",)
        assert split.validation == (min("cd", key=lambda take_id: take_rank(seed, take_id)),)


def test_untagged_takes_still_split() -> None:
    keys = [TakeKey(f"t{i}", ()) for i in range(3)]
    split = split_takes(keys, 0)
    assert (len(split.test), len(split.validation), len(split.train)) == (1, 1, 1)


def test_take_rank_is_sha256_of_seed_and_id() -> None:
    assert take_rank(0, "20261206-153012") == hashlib.sha256(b"0:20261206-153012").hexdigest()


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        ([TakeKey("a", ()), TakeKey("b", ())], "need at least 3 takes, have 2"),
        ([TakeKey("a", ()), TakeKey("a", ()), TakeKey("b", ())], "unique"),
        (
            [TakeKey("a", ("x", "y")), TakeKey("b", ("x", "z")), TakeKey("c", ("y", "z"))],  # test 2, val 1
            "no take is left to train on",
        ),
    ],
)
def test_impossible_splits_are_refused(keys: list[TakeKey], message: str) -> None:
    with pytest.raises(InvalidValueError, match=message):
        split_takes(keys, 0)


def test_role_of_an_unknown_take_is_refused() -> None:
    with pytest.raises(InvalidValueError, match="not in this split"):
        TakeSplit(0, ("a",), ("b",), ("c",)).role_of("d")


# --- coverage and what is missing (LST-02, LST-03) --------------------------------------------------


def meta(take_id: str, tags: tuple[str, ...], counts: tuple[int, ...], plan: PlanSettings) -> TakeMeta:
    started = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)
    return TakeMeta(
        id=take_id,
        started=started,
        finished=started,
        tags=tags,
        source="camera 0",
        camera=0,
        resolution=(640, 480),
        plan=plan,
        sampler=SamplerSettings(),
        counts=counts,
        frames_seen=100,
        frames_with_several_faces=0,
        version="0.1.0",
    )


def test_tag_coverage_counts_takes_and_faces_per_tag() -> None:
    plan = PlanSettings()
    metas = [
        meta("20261206-100000", ("far", "lamp"), (1, 2, 3, 4, 5, 6, 7), plan),
        meta("20261206-100001", ("far",), (10, 0, 0, 0, 0, 0, 1), plan),
    ]
    assert [(c.tag, c.takes, c.faces) for c in tag_coverage(metas)] == [
        ("far", 2, (11, 2, 3, 4, 5, 6, 8)),
        ("lamp", 1, (1, 2, 3, 4, 5, 6, 7)),
    ]


def test_missing_names_exact_boundaries() -> None:
    """LST-03 at the boundaries: 3 takes per tag, 20 faces per planned expression, 8 takes."""
    happy = PlanSettings(expressions=(Expression.HAPPY,))
    enough = (0, 0, 0, 20, 0, 0, 0)
    metas = [meta(f"20261206-10000{i}", ("near",), enough, happy) for i in range(8)]
    assert missing(metas) == []

    short = [*metas[:7], meta("20261206-100007", ("far", "near"), (0, 0, 0, 19, 0, 0, 0), happy)]
    assert missing(short) == [
        "tag far: 1 take (3 needed to test, validate and train on it)",
        "take 20261206-100007: happy has 19 faces (< 20)",
    ]
    assert missing(metas[:7]) == ["7 takes: 8 are the minimum to train"]
    assert missing(
        [
            *metas[:6],
            meta("20261206-110000", ("far",), enough, happy),
            meta("20261206-110001", ("far",), enough, happy),
        ]
    ) == ["tag far: 2 takes (3 needed to test, validate and train on it)"]


def test_the_seed_changes_the_split() -> None:
    keys = [TakeKey(f"20261206-1000{i:02d}", ("near",)) for i in range(6)]
    assert len({split_takes(keys, seed).test for seed in range(10)}) > 1


@pytest.mark.parametrize("carriers", [1, 2, 3])
def test_a_tag_is_held_out_from_two_takes_on(carriers: int) -> None:
    """L-009 boundaries: a tag on 1 take cannot be both trained and tested, so test falls back to the lowest
    rank; on 2 or more, test takes its lowest-rank carrier."""
    keys = [TakeKey(f"g{i}", ("glasses",) if i < carriers else ()) for i in range(6)]
    for seed in range(10):
        pool = keys[:carriers] if carriers >= 2 else keys
        expected = min(pool, key=lambda key: take_rank(seed, key.id)).id
        assert split_takes(keys, seed).test == (expected,)


# --- the owner's share of training (FTN-01) -----------------------------------------------------------


def test_repeat_factor_at_the_worked_example_and_its_floor() -> None:
    assert repeat_factor(0.2, 25_000, 2_000) == 3  # 0.2 x 25 000 / (0.8 x 2 000) = 3.125
    assert repeat_factor(0.2, 30_000, 2_000) == 4  # 3.75 rounds up, not down
    assert repeat_factor(0.5, 5, 2) == 2  # exactly 2.5: halves round to even (FTN-01)
    assert repeat_factor(0.5, 7, 2) == 4  # exactly 3.5: halves round to even
    assert repeat_factor(0.01, 100, 2_000) == 1  # 0.0006 rounds to 0: never fewer than one pass
    assert repeat_factor(0.5, 1_000, 100) == 10
    assert repeat_factor(MAX_OWN_SHARE, 10, 1) == 90


@pytest.mark.parametrize(
    ("share", "public", "own"), [(0.0, 10, 1), (0.9001, 10, 1), (-0.1, 10, 1), (0.2, 10, 0), (0.2, -1, 5)]
)
def test_impossible_shares_are_refused(share: float, public: int, own: int) -> None:
    with pytest.raises(InvalidValueError):
        repeat_factor(share, public, own)
