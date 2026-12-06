# M3 — Tracking Tasks

## Execution Protocol (MANDATORY -- do not skip)

Implement these tasks with the `tlc-spec-driven` skill: **activate it by name and follow its Execute flow and
Critical Rules.** Do not search for skill files by filesystem path. The skill is the source of truth for the full
flow (per-task cycle, sub-agent delegation, adequacy review, Verifier, discrimination sensor).

**If the skill cannot be activated, STOP and tell the user — do not proceed without it.**

---

**Design**: `.specs/features/m3-tracking/design.md` · **Status**: Done (T1–T7) · Verifier PASS (iteration 2, `validation.md`)

| Task | Commit | Gate |
| ---- | ------ | ---- |
| T1 | `bf22a4d` | check ✅ |
| T2 | `7543c72` | check ✅ |
| T3 | `70efce4` | check ✅ (KAL-01 wording amended) |
| T4 | `457ef99` | check ✅ (design: expiry before association) |
| T5 | `995f1e5` | check ✅ |
| T6 | `c4d1113` | check + coverage 96.32 % ✅ |
| Fix (SPG-1) | `c1155f0` | check + coverage 96.32 % ✅ · only lost tracks expire; RUN-08 video case |
| T7 | `aa1da58` | check + coverage + heavy (70 passed, 2 skipped: no `VULTUS_FACE_IMAGE`) ✅ · PERF-02 median 0.46 ms |

7 tasks → one batch, executed inline by the milestone master; the Verifier runs as a fresh sub-agent after T7.

---

## Test Coverage Matrix

> Generated from codebase, project guidelines, and spec. Guidelines found: `AGENTS.md`, `.specs/STATE.md`
> (AD-009, AD-010), `pytest.toml`, `poe_tasks.toml` (coverage floor 87 %), confirmed lessons L-001, L-002, L-009.

| Code Layer | Required Test Type | Coverage Expectation | Location Pattern | Run Command |
| ---------- | ------------------ | -------------------- | ---------------- | ----------- |
| `tracking/domain` (Kalman, boxes, assignment, ByteTracker) | unit — Hypothesis properties first | All branches; 1:1 to KAL/BYT/TRK ACs; every edge case; every threshold at its exact boundary (L-009) | `tests/tracking/test_*.py` | `uv run poe test` |
| `Tracker` port | contract suite | CON-01 on the fake and ByteTracker | `tests/tracking/test_tracker_contract.py` | `uv run poe test` |
| `tracking/adapters/yolox.py` | unit over a synthetic end2end ONNX | the new pass-through read back from the built object (L-010) | `tests/tracking/test_yolox.py` | `uv run poe test` |
| `cli/run.py` person stage | integration (CliRunner + synthetic model) | RUN-06..08 at the real call site (L-001, L-002) | `tests/test_cli_run_people.py` | `uv run poe test` |
| Real model / wall-clock | heavy | RUN-09, PERF-02 (median printed) | `tests/tracking/*_heavy.py` | `VLTS_MODELS_DIR=… uv run poe heavy` |
| Architecture guard | unit | the door opens for `assignment` only | `tests/test_architecture.py` | `uv run poe test` |

## Gate Check Commands

| Gate Level | When to Use | Command |
| ---------- | ----------- | ------- |
| Quick | Every task | `uv run poe fix` then `uv run poe check` (format check → lint → types → fast tests) |
| Full | T6, T7, end of milestone | Quick + `uv run poe coverage` (≥ 87 %) |
| Heavy | T7, Verifier | `VLTS_MODELS_DIR=D:/Projects/visao-computacional/vultus/models uv run poe heavy` |

---

## Execution Plan

### Phase 1: Foundation (pure building blocks)

```
T1 → T2 → T3
```

### Phase 2: Tracker

```
T4 → T5
```

### Phase 3: Integration

```
T6 → T7
```

---

## Task Breakdown

### T1: Hungarian assignment through the scipy door

**What**: `tracking/domain/assignment.py` (`Matching`, `match(iou, min_iou)`), scipy + scipy-stubs added, first
`LIBRARY_DOORS` entry and its self-test on the real dict.
**Where**: `pyproject.toml`, `uv.lock`, `src/vultus/tracking/domain/assignment.py`, `tests/test_architecture.py`,
`tests/tracking/test_assignment.py`
**Depends on**: None · **Reuses**: guard's `test_a_library_door_opens_for_its_module_only` · **Requirement**:
BYT-06, ARC-05, ARC-06

**Done when**:

- [x] Hypothesis: result equals the brute-force optimum (max #pairs with IoU ≥ min, then min total `1 − IoU`) on
      random ≤ 4×4 matrices; each row/column at most once; matched ∪ unmatched partitions both sides; sorted.
- [x] `iou == min_iou` matches, `np.nextafter(min_iou, 0)` does not (L-009); empty rows/columns → all unmatched.
- [x] Guard: the real `LIBRARY_DOORS` opens scipy for `vultus.tracking.domain.assignment`; the same import in
      `vultus.tracking.domain.bytetrack` is a violation; full guard green.
- [x] Quick gate passes.

**Tests**: unit · **Gate**: quick · **Commit**: `feat(tracking): add Hungarian assignment through the scipy door`

---

### T2: Box arrays for the tracker

**What**: `tracking/domain/boxes.py` — `boxes_array`, `iou_matrix`, `to_xyah`, `to_xyxy`.
**Where**: `src/vultus/tracking/domain/boxes.py`, `tests/tracking/test_boxes.py`
**Depends on**: T1 (phase order only) · **Reuses**: `BoundingBox.iou` as the reference · **Requirement**: BYT-05
(IoU meaning), edge case "degenerate prediction"

**Done when**:

- [x] Hypothesis: `iou_matrix` equals `BoundingBox.iou` pairwise (abs 1e-9); shape `(n, m)` incl. 0; symmetric.
- [x] A degenerate row (zero/negative width or height, NaN) gives 0 against every box, no warning/exception.
- [x] `to_xyxy(to_xyah(b)) ≈ b`; `to_xyah` of a known box gives the hand-computed `cx, cy, w/h, h`.
- [x] Quick gate passes.

**Tests**: unit · **Gate**: quick · **Commit**: `feat(tracking): add vectorised box geometry for the tracker`

---

### T3: Time-based constant-velocity Kalman filter

**What**: `tracking/domain/kalman.py` — `MotionState`, `initiate`, `predict`, `update`, ByteTrack constants,
`REFERENCE_PERIOD`.
**Where**: `src/vultus/tracking/domain/kalman.py`, `tests/tracking/test_kalman.py`
**Depends on**: T2 · **Reuses**: `InvalidValueError` · **Requirement**: KAL-01..06

**Done when**:

- [x] KAL-01: predict by `dt > 0` → larger trace, no smaller variance (spec amended: not PSD); `dt = 0` →
      identical; `dt < 0` → `InvalidValueError`.
- [x] KAL-02: update → `P − P'` PSD, smaller trace, `P'` symmetric.
- [x] KAL-03: 60 updates of one static box → mean box within 1e-3 px, |velocity| < 1e-3.
- [x] KAL-04: constant-velocity box measured each step → prediction error < 0.5 px after 30 steps.
- [x] KAL-05: `predict(state, 1/30)` equals a hand-written ByteTrack one-frame step (mean and covariance);
      `predict(·, 2/30)` advances the mean twice as far.
- [x] KAL-06: `initiate` mean[:4] == the box's xyah exactly, velocity 0; inputs never mutated; `MotionState`
      refuses mismatched shapes.
- [x] Quick gate passes.

**Tests**: unit · **Gate**: quick · **Commit**: `feat(tracking): add a time-based constant-velocity Kalman filter`

---

### T4: ByteTracker

**What**: `tracking/domain/bytetrack.py` — `ByteTrackConfig`, `ByteTracker.update` (the 8-step algorithm in the
design), exported from `tracking.domain`.
**Where**: `src/vultus/tracking/domain/bytetrack.py`, `src/vultus/tracking/domain/__init__.py`,
`tests/tracking/test_bytetrack.py`
**Depends on**: T1, T2, T3 · **Reuses**: `Detection`, `Track` · **Requirement**: BYT-01..05, BYT-07, BYT-08, edge
cases, config validation

**Done when**:

- [x] Config: defaults equal ByteTrack's (pinned one by one); each invalid combination in the spec's edge case
      raises `InvalidValueError`.
- [x] BYT-01 low-band detection keeps a confirmed track (returned with the low score); BYT-02 low band never births
      (first step included); BYT-03 `0.1` exactly is ignored, `nextafter(0.1, 1)` is low; BYT-04 `0.6` births,
      `nextafter(0.6, 0)` does not, `0.5` exactly is low not high (L-009).
- [x] BYT-05 IoU exactly 0.2 / 0.5 / 0.3 matches in its stage, just below does not (constructed boxes).
- [x] BYT-07 tentative missing one step is removed and never returned; BYT-08 a lost track is not revived by a
      low-score detection, but is by a high one.
- [x] Lost buffer: missing exactly `1.0 s` → still revivable; `nextafter(1.0, 2)` → removed (L-009).
- [x] Decreasing timestamp raises; equal timestamp accepted; degenerate prediction → no exception, no match.
- [x] Returned tracks carry this step's detection box/score, sorted by `track_id`.
- [x] Quick gate passes.

**Tests**: unit · **Gate**: quick · **Commit**: `feat(tracking): add ByteTracker with two-stage association`

---

### T5: Scenarios and the Tracker contract

**What**: synthetic scenario builders + TRK-01..08 scenario tests + `TrackerContract` (CON-01) on fake and
ByteTracker; `SequentialTracker` fake replaced by `BoxKeyedTracker`.
**Where**: `tests/tracking/scenarios.py`, `tests/tracking/test_tracking_scenarios.py`,
`tests/tracking/test_tracker_contract.py`, `tests/fakes.py`, `tests/test_smoke.py`, `tests/test_port_conformance.py`,
`tests/runtime/test_person_analysis.py`
**Depends on**: T4 · **Reuses**: `RecordingTracker`, `ScriptedPersonDetector` · **Requirement**: TRK-01..08, CON-01

**Done when**:

- [x] TRK-01..08 each one test on ByteTracker with a sequence that a plausible wrong tracker fails (e.g. TRK-02
      fails with greedy nearest-centre matching without velocity; TRK-06 fails with a frame-count buffer).
- [x] Contract suite green on `BoxKeyedTracker` and `ByteTracker`.
- [x] No test imports the provisional tracker anymore except the files T6 deletes.
- [x] Quick gate passes; test count only grows.

**Tests**: unit + contract · **Gate**: quick · **Commit**: `test(tracking): pin ByteTrack scenarios and the Tracker contract`

---

### T6: `vlts run` tracks with ByteTrack

**What**: `open_person_detector(score_threshold=…)` + `YoloxPersonDetector.score_threshold`; `person_analysis`
builds `ByteTrackConfig()` once, opens the detector at `config.low_threshold`, uses `ByteTracker(config)`; the
provisional modules and their test are deleted.
**Where**: `src/vultus/tracking/adapters/yolox.py`, `src/vultus/cli/run.py`, `src/vultus/tracking/domain/__init__.py`,
deleted `tracking/{domain,adapters}/provisional.py`, `tests/tracking/test_provisional.py`; tests in
`tests/tracking/test_yolox.py`, `tests/test_cli_run_people.py`
**Depends on**: T4, T5 · **Reuses**: `end2end_detector`, `install` · **Requirement**: RUN-06, RUN-07, RUN-08

**Done when**:

- [x] RUN-07: the detector `person_analysis` builds reads back `score_threshold == ByteTrackConfig().low_threshold`
      (0.1) and `open_person_detector` without the argument still reads 0.5.
- [x] RUN-08 at the real call site (L-001): `vlts run --source image` with a synthetic model returning one 0.9
      person records a box with ID 1's colour; with one 0.3 person records no box (pixel check against the
      background, L-004 style).
- [x] RUN-06: `rg provisional src tests` finds nothing; `PerFrameTracker` gone.
- [x] Full gate passes (coverage ≥ 87 %).

**Tests**: unit + integration · **Gate**: full · **Commit**: `feat(cli): track people with ByteTrack in vlts run`

---

### T7: Heavy checks — latency and the real model

**What**: PERF-02 benchmark and RUN-09 on the real YOLOX at the low threshold; heavy helpers honour
`VLTS_MODELS_DIR`.
**Where**: `tests/tracking/test_bytetrack_heavy.py`, `tests/tracking/test_yolox_heavy.py`,
`tests/face/real_models.py`
**Depends on**: T6 · **Reuses**: `model_file`, `golden_frame` · **Requirement**: PERF-02, RUN-09

**Done when**:

- [x] PERF-02: 20 tracks, 20 detections moving 2 px/step, 20 warm-up + 200 timed updates → median < 1 ms, printed.
- [x] RUN-09: `person_analysis` on the real model, synthetic golden frames 160×120 and 1280×720 over 10 frames →
      no person on any frame.
- [x] `MODELS_DIR` = `VLTS_MODELS_DIR` when set, else the repo's `models/`; `test_yolox_heavy` uses `model_file`.
- [x] `uv run poe heavy` green with `VLTS_MODELS_DIR` pointing at the main checkout's models; full gate passes.

**Tests**: heavy · **Gate**: full + heavy · **Commit**: `test(tracking): measure ByteTrack latency and the low-threshold path`

---

## Phase Execution Map

```
Phase 1 → Phase 2 → Phase 3

Phase 1:  T1 ──→ T2 ──→ T3
Phase 2:  T4 ──→ T5
Phase 3:  T6 ──→ T7
```

## Task Granularity Check

| Task | Scope | Status |
| ---- | ----- | ------ |
| T1 | 1 module + its door registration | ✅ cohesive |
| T2 | 1 module | ✅ |
| T3 | 1 module | ✅ |
| T4 | 1 module (config + tracker) | ✅ cohesive |
| T5 | tests only, 1 concern (behavioural acceptance) | ✅ |
| T6 | 1 swap: adapter pass-through + call site + deletions | ⚠️ 2–3 related files, cohesive |
| T7 | heavy tests + helper | ✅ |

## Diagram-Definition Cross-Check

| Task | Depends On (body) | Diagram Shows | Status |
| ---- | ----------------- | ------------- | ------ |
| T1 | None | start of Phase 1 | ✅ |
| T2 | T1 | T1 → T2 | ✅ |
| T3 | T2 | T2 → T3 | ✅ |
| T4 | T1, T2, T3 | Phase 1 → T4 | ✅ |
| T5 | T4 | T4 → T5 | ✅ |
| T6 | T4, T5 | Phase 2 → T6 | ✅ |
| T7 | T6 | T6 → T7 | ✅ |

## Test Co-location Validation

| Task | Code Layer | Matrix Requires | Task Says | Status |
| ---- | ---------- | --------------- | --------- | ------ |
| T1 | tracking/domain + guard | unit | unit | ✅ |
| T2 | tracking/domain | unit | unit | ✅ |
| T3 | tracking/domain | unit | unit | ✅ |
| T4 | tracking/domain | unit | unit | ✅ |
| T5 | port contract (tests) | contract | unit + contract | ✅ |
| T6 | adapter + cli | unit + integration | unit + integration | ✅ |
| T7 | heavy | heavy | heavy | ✅ |
