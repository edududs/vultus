# M3 — Tracking Validation

**Final verdict (iteration 2, HEAD `c1155f0`)**: **PASS ✅, with no open gaps**. The fix closes SPG-1 and the
RUN-08 video note. Check exit 0 (844 passed), coverage 96.32 %, and all 4 `_expired` faults are killed. See
"Iteration 2" at the end.

*Iteration 1 verdict (HEAD `6ab9f0a`)*: **PASS ✅**. All 30 ACs and the 5 edge cases (35 items) are covered. Each one has a
`file:line` assertion that targets the outcome the spec gives. Gates: check exit 0 (842 passed), coverage 96.32 %
(exit 0), heavy exit 0 (70 passed, 2 expected `VULTUS_FACE_IMAGE` skips). PERF-02 median **0.451 ms** (< 1 ms).
Sensor: 24 behaviour faults injected, 22 killed. The 2 survivors are equivalent mutants of a defensive guard in
`boxes._usable`, proven by probe (see Sensor). One **spec-precision gap** is flagged and does not block the verdict
(SPG-1, the lost buffer below one frame period).

**Date**: 2026-12-05
**Spec**: `.specs/features/m3-tracking/spec.md` (KAL-01..06, BYT-01..08, TRK-01..08, CON-01, RUN-06..09, ARC-05/06,
PERF-02 + 5 edge cases)
**Diff range**: `f678509..6ab9f0a`. Commits: `7312453` (spec), `bf22a4d` T1, `7543c72` T2, `70efce4` T3,
`457ef99` T4, `995f1e5` T5, `c4d1113` T6, `aa1da58` T7, `6ab9f0a` (docs)
**Verifier**: an independent sub-agent (author ≠ verifier), evidence-or-zero, read-only. Mutations ran on a scratch
copy of `src/` shadowed through `PYTHONPATH`.

---

## Gate Check

| Gate | Command | Exit | Result |
| ---- | ------- | ---- | ------ |
| Quick | `uv run poe check` (ruff format --check → ruff check → pyright strict → fast tests) | **0** | 248 files formatted, ruff clean, pyright 0 errors, **842 passed**, 72 deselected (heavy) |
| Coverage | `uv run poe coverage` | **0** | **96.32 %** (floor 87 %). Every new `tracking/domain` module is at 100 %. `yolox.py` is at 98 % (line 34, pre-M3) |
| Heavy | `VLTS_MODELS_DIR=…/vultus/models uv run poe heavy` | **0** | **70 passed, 2 skipped**. Both skips are `tests/face/real_models.py:32` (no `VULTUS_FACE_IMAGE`; M4 tests, expected) |
| PERF-02 print | `pytest -m heavy tests/tracking/test_bytetrack_heavy.py -s` | **0** | `PERF-02 ByteTracker.update, 20 people: median 0.451 ms over 200 warm runs`. 3 passed, RUN-09 ×2 among them |

- **Test count**: before (`f678509`) 737 fast + 69 heavy; after, 842 fast + 72 heavy, so **+105 fast, +3 heavy**.
  The only deletion is `tests/tracking/test_provisional.py`, which RUN-06 requires. The `SequentialTracker` /
  `PerFrameTracker` call sites now use `BoxKeyedTracker`, and no assertion became weaker. The person-analysis test
  now expects RIGHT=1, LEFT=2 (detection order) instead of left-to-right numbering. That is the intended semantic
  change.
- RUN-06: `git ls-files` finds neither `tracking/domain/provisional.py`, `tracking/adapters/provisional.py` nor
  `tests/tracking/test_provisional.py`, and no source or test names `provisional`, `PerFrameTracker` or
  `SequentialTracker` (only stale, git-ignored `.pyc` files remain).

## Task Completion

| Task | Commit | Status | Notes |
| ---- | ------ | ------ | ----- |
| T1 assignment door | `bf22a4d` | ✅ | |
| T2 box arrays | `7543c72` | ✅ | |
| T3 Kalman | `70efce4` | ✅ | KAL-01 amended (see below) |
| T4 ByteTracker | `457ef99` | ✅ | design amended: expiry runs before association |
| T5 scenarios + contract | `995f1e5` | ✅ | |
| T6 CLI swap | `c4d1113` | ✅ | |
| T7 heavy / PERF-02 | `aa1da58` | ✅ | |

Bookkeeping only: the status table in `tasks.md` reads Done, but most per-task "Done when" checkboxes are still
`[ ]`. Tick them when this report is recorded.

---

## Spec-Anchored Acceptance Criteria

### Motion model (Kalman) — `tests/tracking/test_kalman.py`

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| KAL-01 | dt>0: strictly larger trace and no smaller diagonal entry; dt=0: unchanged | `test_kalman.py:70-71` `trace(pred) > trace(state)`; `all(diag(pred) >= diag(state))` (Hypothesis over reachable states). `:82-83` `assert_array_equal` mean and cov at dt=0 | ✅ |
| KAL-02 | P−P′ PSD, smaller trace, symmetric | `:101` `eigvalsh(shrink).min() >= -1e-9·max`; `:102` `trace(updated) < trace(state)`; `:103` `assert_array_equal(P′, P′.T)` | ✅ |
| KAL-03 | converge on a static box, velocity → 0 | `:112-113` `assert_allclose(mean[:4], BOX, atol=1e-3)`; `assert_allclose(mean[4:], 0, atol=1e-3)` | ✅ |
| KAL-04 | prediction error → ~0, velocity learnt | `:128` `error < 0.1`; `:129` velocity ≈ (3,1,0,0) atol 0.05 | ✅ |
| KAL-05 | mean += v·dt/period; dt=1/30 is exactly ByteTrack's one-frame step | `:141-142` equals the transcribed ByteTrack `predict` (rtol 1e-12 / 1e-9); `:163` two periods = BOX + 2v; `:165` `REFERENCE_PERIOD == 1/30` | ✅ |
| KAL-06 | the initiated box equals the input exactly, with zero velocity | `:173` `assert_array_equal(mean, hstack([boxes, zeros]))`; `:178` ByteTrack's initial spread | ✅ |

**KAL-01 amendment: I agree with it.** For a constant-velocity filter, `F P Fᵀ − P` with `P = diag(p, v)` and
`F = [[1, s], [0, 1]]` gives `[[s²v, sv], [sv, 0]]`. Its determinant is `−s²v² < 0`, so it is indefinite. Adding
`Q` does not repair this when the velocity noise is tiny (aspect: `(1e-5)²·s`). The "PSD difference" wording was a
false property. The amended text (strictly larger trace, no smaller diagonal entry) is true for the states the
tracker can actually hold, and the test is scoped to exactly those (`reachable`, `:33`). This scoping matters: the
diagonal claim depends on a non-negative position/velocity cross-covariance, so it would not hold for an arbitrary
PSD matrix.

### Two-stage association — `tests/tracking/test_bytetrack.py`, `test_assignment.py`

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| BYT-01 | low-band detection keeps the ID and is returned with the low score | `test_bytetrack.py:84` `update([Detection(A, 0.3)]) == (Track(1, A, 0.3),)` ×3 steps | ✅ |
| BYT-02 | low band never creates a track, first step included | `:91` five low steps → `[[]]*5`, and 0.5 is included as low; `:92-93` the next ID is still 1 | ✅ |
| BYT-03 | score ≤ 0.1 ignored entirely | `:102` at exactly 0.1 → `()`, at `nextafter(0.1, 1)` → `Track(1, A, s)` | ✅ |
| BYT-04 | 0.5 < s < 0.6 never born; 0.6 born | `:110-111` 0.6 is born (first step, and on its 2nd hit later); `nextafter(0.6, 0)` is never born; `:121` exactly 0.5 is low (IoU 0.3 fails the 0.5 low stage) | ✅ |
| BYT-05 | IoU exactly 0.2 / 0.5 / 0.3 matches, just below does not | `:133` (0.2, high stage), `:142` (0.5, low stage), `:153` (0.3, tentative); unit level `test_assignment.py:66-68` | ✅ |
| BYT-06 | most pairs above the minimum, then least Σ(1−IoU) | `test_assignment.py:44-45` Hypothesis vs a brute-force optimum (count, cost); `:75` a gated pair never displaces two valid ones; `:82` not greedy | ✅ |
| BYT-07 | a tentative track that misses one step is removed, with no ID | `test_bytetrack.py:162` `[[], A, [], A, A] → [[], [], [], [], [1]]` | ✅ |
| BYT-08 | a lost track is revived only in the high stage | `:168-170` lost → low 0.3 at A gives `()` → high gives `Track(1, …)`; `:209` the same holds after an empty step | ✅ |

### Stable IDs — `tests/tracking/test_tracking_scenarios.py`

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| TRK-01 | same ID every step, with this step's box and score | `:15-17` `[(id, box, score)] == [(1, STANDING, 0.9)]` ×10 | ✅ |
| TRK-02 | crossing people keep their own IDs | `:30` `ids == {"left": [1]*41, "right": [2]*41}` (overlap around frame 20) | ✅ |
| TRK-03 | missing ≤ 1.0 s: not returned while missing, old ID back | `:40` 1-frame gap; `:50` 15-frame (0.5 s) gap while moving → `[1]*10 + [None]*15 + [1]*15`; exactly 1.0 s: `test_bytetrack.py:184-185` | ✅ |
| TRK-04 | > 1.0 s: removed; the person afterwards gets a new, never-used ID | `:60` → `[1]*5 + [None]*38 + [2]*7`; `test_bytetrack.py:184-185` `nextafter(1.0, 2)` → `()` then ID 2 | ✅ |
| TRK-05 | a jittering box uses exactly one ID | `:68` `[1]*90` (±4 px per corner) | ✅ |
| TRK-06 | dropped frames: same ID, prediction by elapsed time | `:79` `[1]*len(frames)` over two 6-frame gaps at 300 px/s (a one-frame prediction misses; killed M10) | ✅ |
| TRK-07 | reported from the 2nd matched step with the next unused ID; a one-frame ghost is never returned and consumes no ID | `:91-95` ghost `[None]*6`, newcomer `[None, None, None, None, 2, 2]` (2, not 3, so the ghost took no ID) | ✅ |
| TRK-08 | first step: every s ≥ 0.6 returned at once with IDs 1..n | `:106` scores 0.9/0.7/0.6/0.59 → `[(1,b0), (2,b1), (3,b2)]` | ✅ |

### `vlts run`, contract, architecture, performance

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| RUN-06 | person stage uses ByteTracker; provisional modules and tests are gone | `test_cli_run_people.py:162` `tracker.config == ByteTrackConfig()` from `tracked_people`, which `person_analysis` calls (`run.py:93`); deletions confirmed above | ✅ |
| RUN-07 | detector threshold = tracker low threshold (0.1), from one place; plain default stays 0.5 | `test_cli_run_people.py:163` `detector.score_threshold == tracker.config.low_threshold == 0.1`; `test_yolox.py:158` default `== 0.5`; `:169` rows from 0.1 up are kept | ✅ |
| RUN-08 | a single low-score person on an image or video is not drawn; 0.9 drawn with ID 1 on the first frame (image included) | `test_cli_run_people.py:187` image 0.9 → `track_colour(1)` edge; `:189` image 0.3 → background; `:101` video 0.9 → `track_colour(1)` on the first recorded frame | ✅ (see note) |
| RUN-09 | real YOLOX at 0.1 on the synthetic golden frames draws nobody (heavy) | `test_bytetrack_heavy.py:60` `scene.people == ()` for 10 frames × 2 sizes via `person_analysis(detect=True, …)`; ran green | ✅ |
| CON-01 | one suite against the fake and ByteTracker: empty → nothing; still person keeps one ID from step 1; far apart → distinct; IDs distinct and ≥ 1; ≤ detections; a departed ID is never reused | `test_tracker_contract.py:40`, `:45-46`, `:51`, `:59`, `:86-87` (Hypothesis, both subjects) | ✅ |
| ARC-05 | scipy only through `tracking.domain.assignment` (in `LIBRARY_DOORS`); the self-test proves door-only | `test_architecture.py:25` the entry; `:248-249` the door opens for assignment only. Probe: with `LIBRARY_DOORS` cleared, the real `assignment.py` → `['scipy.optimize.linear_sum_assignment']`; `import scipy` added to `bytetrack.py` → `['scipy']` | ✅ |
| ARC-06 | `tracking/domain` imports only the stdlib, numpy, its own domain, `shared.domain` and the door | `test_architecture.py:145-151` real-tree scan (with `ast.walk`, so the function-level scipy import is seen); green | ✅ |
| PERF-02 | warm median < 1 ms, 20 detections × 20 tracks (heavy, printed) | `test_bytetrack_heavy.py:47` `median < 1.0`; `:43` IDs 1..20 every step; **median 0.451 ms** | ✅ |

**RUN-08 note**: the "low-score person on a video" clause has no CLI-level test. The image test (`:189`) and the
tracker test (BYT-02, five low-score steps) exercise the same `PersonAnalysis` and `ByteTracker` path, and the
source kind does not enter it, so I count the clause as covered by composition. Adding a one-line video
parametrisation would make the coverage literal.

### Edge Cases

- [x] An empty `update` loses everyone (kept for 1.0 s) and returns nothing: `test_bytetrack.py:208-209`, and
      `:184` (kept for exactly 1.0 s).
- [x] A decreasing timestamp raises `InvalidValueError`; an equal one is accepted: `:220-221` (also NaN and inf);
      `:227`.
- [x] A degenerate prediction gives IoU 0, with no exception and no match: `:230-248` (warnings raised as errors,
      `returned == ()`); `test_boxes.py:56-66`.
- [x] Identical detections go to distinct tracks: `test_bytetrack.py:257-259` (IDs [1, 2] at both steps, score sum
      1.7, so each detection is used once).
- [x] An inconsistent config raises: `:66-68`, 13 cases (low ≥ high, new < high, IoU out of (0, 1], `confirm_hits`
      0, negative / inf / NaN buffer). Defaults are pinned at `:42-45`.

**Status**: ✅ 30/30 ACs + 5/5 edge cases matched · ⚠️ 1 spec-precision gap (below)

---

## Spec-Precision Gaps

**SPG-1: the lost buffer removes tracked people, not only lost ones, and the config accepts a buffer below one frame
period.** The spec's boundary row says "a **lost** track is removed when `now − last_seen > 1.0 s`".
`bytetrack.py:98` expires **every** track before association, as the design amended at T4 intends: a frame gap
longer than 1 s must revive nobody. With the default 1.0 s this is only visible on a gap longer than 1 s, which is
pinned at `test_bytetrack.py:188-192`. But `ByteTrackConfig` accepts any `lost_seconds >= 0`, and
`test_bytetrack.py:71-74` explicitly allows 0. Probe on the real code, with one person detected at score 0.9 on
every frame at 30 FPS:

```
lost_seconds=0.0  → [[1], [], [], [], []]
lost_seconds=0.02 → [[1], [], [], [], []]
lost_seconds=1.0  → [[1], [1], [1], [1], [1]]
```

So a valid config produces a tracker that loses a continuously visible person after the first frame. The spec does
not say what a buffer shorter than the frame interval means, or whether expiry applies to tracked tracks. `vlts run`
uses the defaults, so no AC is affected. **Suggested fix task (Minor)**: either refuse
`lost_seconds < REFERENCE_PERIOD` (or `<= 0`) in `ByteTrackConfig.__post_init__` and replace `:71-74` with a
refusal case, or expire only tracks not seen on the previous step. Then amend the spec row to name the chosen rule.

---

## Discrimination Sensor

Scratch copy of `src/` at `…/scratchpad/m3-verify/src`. Shadowing was verified (`vultus.__file__` and the
sanity mutant M0, which raises in `ByteTracker.__init__`, was killed). Runner:
`pytest tests/tracking tests/test_cli_run_people.py tests/runtime/test_person_analysis.py -m "not heavy" -x`, with
the Hypothesis DB redirected to scratch. Each mutant was applied to a fresh copy.

| # | File:line | Mutation | Result | Killed by |
| - | --------- | -------- | ------ | --------- |
| M1 | `bytetrack.py:119` | high band `>` → `>=` | ✅ Killed | `test_a_score_of_exactly_the_high_threshold_is_low[0.5-False]` |
| M2 | `bytetrack.py:123` | low band `low < s` → `low <= s` | ✅ Killed | `test_a_detection_at_the_low_threshold_is_ignored…[0.1-False]` |
| M3 | `bytetrack.py:181` | new track `>=` → `>` | ✅ Killed | `test_a_track_is_born_at_the_new_track_threshold_not_below[0.6-True]` |
| M4 | `assignment.py:41` | IoU minimum `>=` → `>` | ✅ Killed | `test_the_pairing_matches_the_most_pairs_then_the_least_total_cost` |
| M5 | `bytetrack.py:98` | lost buffer `<=` → `<` | ✅ Killed | `test_a_person_unseen_for_exactly_the_buffer…[1.0-True]` |
| M6 | `bytetrack.py:139` | lost tracks admitted to the low-score stage | ✅ Killed | `test_a_lost_person_comes_back_on_a_high_detection_only` |
| M7 | `bytetrack.py:166` | tentative track kept on a miss | ✅ Killed | `test_a_tentative_track_that_misses_one_step_is_dropped…` |
| M8 | `bytetrack.py:186` | ID given at birth, not at confirmation | ✅ Killed | `test_a_tentative_track_that_misses_one_step_is_dropped…` |
| M9 | `bytetrack.py:187` | first-step confirmation removed | ✅ Killed | `test_a_low_score_detection_keeps_a_confirmed_person…` |
| M10 | `bytetrack.py:99` | predict by at most one frame (not elapsed seconds) | ✅ Killed | `test_a_prediction_that_collapses_matches_nothing…` |
| M11 | `assignment.py:42` | big-M gate removed (`cost = 1 − iou`) | ✅ Killed | `test_a_gated_pair_never_displaces_two_valid_ones` |
| M12 | `assignment.py:42` | big-M too small (1.0) | ✅ Killed | `test_a_gated_pair_never_displaces_two_valid_ones` |
| M13 | `cli/run.py:71` | detector threshold not passed from `ByteTrackConfig` | ✅ Killed | `test_vlts_run_tracks_with_bytetrack_fed_from_its_low_threshold` |
| M14 | `boxes.py:24` | size guard removed from `_usable` (finite only) | ⚪ Survived, **equivalent** | — |
| M15 | `boxes.py:24` | whole `_usable` guard removed | ⚪ Survived, **equivalent in reachable inputs** | — |
| M16 | `kalman.py:80` | process noise not scaled by elapsed time | ✅ Killed | `test_predicting_by_zero_seconds_changes_nothing` |
| M17 | `kalman.py:76` | transition by seconds, not reference periods | ✅ Killed | `test_a_prediction_that_collapses_matches_nothing…` |
| M18 | `bytetrack.py:93` | an equal timestamp refused | ✅ Killed | `test_the_same_timestamp_twice_is_accepted` |
| M19 | `bytetrack.py:137` | lost tracks excluded from the first stage | ✅ Killed | `test_a_lost_person_comes_back_on_a_high_detection_only` |
| M20 | `bytetrack.py:139` | low stage uses the 0.2 minimum | ✅ Killed | `test_a_score_of_exactly_the_high_threshold_is_low[0.5-False]` |
| M21 | `bytetrack.py:181` | births also from detections already taken | ✅ Killed | `test_a_prediction_that_collapses_matches_nothing…` |
| M22 | `bytetrack.py:104` | reported score is not this step's | ✅ Killed | `test_a_low_score_detection_keeps_a_confirmed_person…` |
| M23 | `kalman.py:65` | initiated with a non-zero velocity | ✅ Killed | `test_a_low_score_detection_keeps_a_confirmed_person…` |
| M24 | `bytetrack.py:142` | tentative stage uses 0.2 instead of 0.3 | ✅ Killed | `test_a_tentative_track_matches_from_an_iou…[29.99…-False]` |

**Equivalence of M14/M15 (probe `…/m3-verify/equiv.py`)**:

- **M14**: an inverted or zero-width axis always gives a non-positive intersection extent, so `overlap` is already
  false. 20 000 random cases with degenerate predicted rows showed 0 output differences and 0 warnings. Equivalent.
- **M15**: the result differs only when **both** sides are infinite (`[[-inf, -inf, inf, inf]]` against itself gives
  NaN and a warning, where the real code gives 0). Detections are `BoundingBox`es, which refuse inf, NaN and zero
  size, and a Kalman prediction cannot reach inf. So the case is unreachable from any caller. The finite guard is
  kept as a defence for the public helper. It is not a weak test.

**Sensor depth**: P0-style, 24 manual faults on every boundary and lifecycle branch. **Result**: 22/22
non-equivalent mutants killed. PASS ✅

---

## Code Quality

| Check | Status |
| ----- | ------ |
| Minimum code / no scope creep (out-of-scope items such as fuse_score, ReID and CMC are absent) | ✅ |
| Surgical changes (CLI: one helper `tracked_people`; yolox: one pass-through and a read-only property) | ✅ |
| Matches patterns: frozen+slots `MotionState` / `ByteTrackConfig` validated in `__post_init__` (AD-004/012); scipy imported lazily (TRN-01) | ✅ |
| Ports & adapters: scipy only through the door; the domain stays pure; `cli/` is wiring only (AD-003) | ✅ |
| Spec-anchored outcomes (each boundary tested at its exact value and at `nextafter`, L-009) | ✅ |
| Per-layer coverage: domain 1:1 to KAL/BYT/TRK; CLI at the real call site (L-001, L-002); yolox pass-through read back | ✅ |
| Every test maps to an AC, edge case or Done-when (`test_kalman.py:181` inputs-not-mutated maps to AD-012) | ✅ |
| Guidelines: `AGENTS.md`, `.specs/STATE.md` AD-003/004/006/010/012, confirmed lessons L-001/L-002/L-009 | ✅ |
| Design deviations are documented: the reported box is this step's detection; expiry runs before association; no zeroing of lost-height velocity | ✅ |

---

## Requirement Traceability Update (for the orchestrator to apply to `spec.md`)

| Requirement | Previous | New |
| ----------- | -------- | --- |
| KAL-01..06, BYT-01..08, TRK-01..08, CON-01, RUN-06..09, ARC-05, ARC-06, PERF-02 | Implementing | ✅ Verified |

## Fix Plans

- **Fix 1 (Minor, SPG-1)**: make the lost-buffer rule total. Either bound `lost_seconds` from below in
  `ByteTrackConfig.__post_init__` (`src/vultus/tracking/domain/bytetrack.py:55`) and turn
  `tests/tracking/test_bytetrack.py:71-74` into a refusal case, or expire only tracks not seen on the previous step
  (`bytetrack.py:98`). Then amend the spec's boundary row to state whether expiry also applies to tracked tracks.
  Done when a test pins the chosen behaviour at the smallest accepted buffer.
- *Optional*: add a video parametrisation to `test_cli_run_people.py:167` for RUN-08's low-score clause.

## Lessons Distilled

- SPG-1 → recorded (`spec_precision_gap`, scope `domain`).
- M14/M15 survivors are equivalent mutants, not weak tests, so no lesson is recorded for them.

## Summary

**Overall**: ✅ Ready. Every AC is verified against the outcome the spec gives, all gates are green, and every
non-equivalent fault is killed.
**Spec-anchored check**: 35/35 matched (30 ACs + 5 edge cases), 1 spec-precision gap flagged (SPG-1, non-blocking).
**Sensor**: 24 injected, 22 killed, 2 survived (both equivalent).
**Gate**: check 842 passed · coverage 96.32 % · heavy 70 passed / 2 expected skips · PERF-02 0.451 ms.
**Next steps**: apply the traceability update, tick the `tasks.md` checkboxes, and schedule Fix 1 (Minor).

---

## Iteration 2 (fix `c1155f0` "fix(tracking): expire only lost tracks")

**Verdict**: **PASS ✅**. SPG-1 is closed, the RUN-08 video clause is now pinned directly, and no new gap was found.
Diff range re-checked: `6ab9f0a..c1155f0`. The commit touches `bytetrack.py`, `test_bytetrack.py`,
`test_cli_run_people.py`, `spec.md` and `design.md`.

### Gates

| Gate | Exit | Result |
| ---- | ---- | ------ |
| `uv run poe check` | **0** | ruff format/lint clean, pyright 0 errors, **844 passed** (+2 net: 1 test replaced, 1 added in `test_bytetrack.py`, 1 added in `test_cli_run_people.py`), 72 deselected |
| `uv run poe coverage` | **0** | **96.32 %**, floor 87 % |

Heavy was not re-run. The change is confined to the expiry predicate, and PERF-02 stays bounded by the same
association path (0.451 ms at iteration 1).

### (1) Is the replaced test a legitimate decision change, or a weaker assertion?

**It is a legitimate decision change, and the assertion is not weaker.**

- **Old test**: `test_a_frame_gap_longer_than_the_buffer_forgets_even_a_tracked_person`. It pinned "a 1.5 s stall
  gives a tracked person a new ID". That was the T4 design choice, and it is the root of SPG-1.
- **New test**: `test_bytetrack.py:188-191` pins the opposite outcome with an assertion of the same strength (an
  exact tuple): `update([Detection(A, 0.9)], 1.5) == (Track(1, A, 0.9),)`. Same ID, this step's box and score.
- **The spec changed first, in the same commit**: a new edge case at `spec.md:179-180` ("a person seen on the last
  frame SHALL keep their ID if matched: only tracks that missed a step (lost) expire"), with design step 1 amended to
  match. The old test asserts behaviour that the amended spec forbids, so it had to go. Keeping it would leave the
  spec and the tests contradicting each other.
- **What the old test guarded is still pinned**: TRK-04, a person *missed* for more than 1.0 s gets a new ID. It is
  held at the exact boundary by `test_bytetrack.py:174-185` (gap exactly 1.0 s keeps the ID, `nextafter(1.0, 2)`
  forgets it) and by the scenario `test_tracking_scenarios.py:60`. The TRK-04 text ("not **detected** for more than
  1.0 s") is consistent with the new rule: during a stall nothing was missed, because no frame arrived.
- **The new rule also matches the reference**: ByteTrack removes only `lost_stracks` older than `max_time_lost`.
  This is also more faithful to NFR-02, where dropped frames should not reset IDs.

Behaviour I probed on `c1155f0`, which follows from the new rule and is not a gap: after a stall, a person who is
then missed is LOST with `last_seen` from before the stall, so they expire on the next step. Concretely: `t=0` seen,
`t=1.5` empty, then `t=1.5+1/30` expired, then ID 2. This matches "the buffer counts from the last sighting".

### SPG-1 re-probe (the same probe as iteration 1, on the real code)

```
lost_seconds=0.0  → [[1], [1], [1], [1], [1]]   (was [[1], [], [], [], []])
lost_seconds=0.02 → [[1], [1], [1], [1], [1]]   (was [[1], [], [], [], []])
lost_seconds=1.0  → [[1], [1], [1], [1], [1]]
```

The new edge case at `spec.md:181` (`lost_seconds = 0`) is pinned by `test_bytetrack.py:198`
`run(...[at_a]*5) == [[1]]*5` and `:199` (one missed step, then `[[], [], [2]]`). **SPG-1 is closed.**

### RUN-08, video clause

`test_cli_run_people.py:192-212` runs `vlts run --source video` with a 0.3 person. It asserts `len(edges) == 30`
and that every frame's box edge is background. A probe fault (births allowed from any score above the low
threshold, `bytetrack.py:186`) **is killed by this test alone**, so it discriminates. The note is closed.

### Sensor on `_expired` (fresh scratch copy of `c1155f0`'s `src/`, same rules; sanity fault E0 killed first)

| # | File:line | Mutation | Result | Killed by |
| - | --------- | -------- | ------ | --------- |
| E1 | `bytetrack.py:116` | LOST check dropped (every track expires, the old rule) | ✅ Killed | `test_a_stall_longer_than_the_buffer_keeps_a_person_tracked_up_to_it`; `test_with_no_buffer_a_person_seen_every_step_…` |
| E2 | `bytetrack.py:116` | `>` → `>=` | ✅ Killed | `test_a_person_unseen_for_exactly_the_buffer_…[1.0-True]` |
| E3 | `bytetrack.py:98` | expiry moved after association (just before `return`) | ✅ Killed | `test_a_person_unseen_for_exactly_the_buffer_…[nextafter-False]` |
| E4 | `bytetrack.py:116` | `is LOST` → `is not CONFIRMED` (tentative tracks may expire too, lost ones never) | ✅ Killed | `test_with_no_buffer_a_person_seen_every_step_…` |
| P1 | `bytetrack.py:186` | births from any score above the low threshold (probe for the RUN-08 video test) | ✅ Killed | `test_vlts_run_on_a_video_never_boxes_a_low_score_person` |

**Result**: 5/5 killed. E3 has exactly one killer, the direct jump past the buffer. The scenario test cannot catch
it, because its intermediate empty steps expire the track either way. That single killer is enough and is
intentional (L-009 boundary pair).

### Lessons

Nothing new surfaced: no surviving mutant, no new spec-precision gap, no failed AC. L-013 stays as recorded at
iteration 1. Its grounding (SPG-1) was real, and this fix applies it.

### Summary (iteration 2)

**Overall**: ✅ Ready. **Spec-anchored**: 37/37 (30 ACs + 7 edge cases, 2 of them new) · **Sensor**: 5/5 killed ·
**Gate**: check 844 passed, coverage 96.32 %. **Open**: only the `tasks.md` / `spec.md` bookkeeping, which the
orchestrator owns.
