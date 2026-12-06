# R4 — Tasks

## Execution Protocol (MANDATORY -- do not skip)

Implement these tasks with the `tlc-spec-driven` skill: **activate it by name and follow its Execute flow and
Critical Rules.** If the skill cannot be activated, STOP and tell the user.

**Design**: `.specs/features/r4-collect-finetune/design.md` · **Status**: Draft (checkpoint 1)

---

## Test Coverage Matrix

> Guidelines found: `AGENTS.md` (Hypothesis first, hand-written fakes in `tests/fakes.py`, no mocks, `heavy`
> marker, no `Any`), `poe_tasks.toml` (coverage floor 87 %), `.specs/STATE.md` AD-009/AD-010, confirmed lessons
> L-001/L-002/L-009. Fast tests never read `./models` or `./data` (tmp roots, stand-in ONNX — L-007 candidate).

| Code Layer | Required Test Type | Coverage Expectation | Location Pattern | Run Command |
| ---------- | ------------------ | -------------------- | ---------------- | ----------- |
| Domain (`learning/domain`, `face/domain`, `output/domain`) | unit, Hypothesis properties | every AC 1:1; exact boundaries (L-009); JSON round trips; order-independence of the split | `tests/<context>/test_*.py` | `uv run poe check` |
| Runtime application (`GuidedCollection`) | unit with fakes | COL-02..04, TAK-03 outcomes, worked example (face at a corner) | `tests/runtime/test_collection.py` | `uv run poe check` |
| Adapters (`learning/adapters/takes.py`, `face/adapters/crop.py`, classifier) | unit + contract on tmp folders / shade ONNX | TAK-01..05, CRP-01..04, CRD-02 through the real adapters (L-001) | `tests/<context>/test_*.py` | `uv run poe check` |
| Hardware (`cue_window.py`) | none (excluded like other hardware adapters) | drawing math pure and tested in `output/domain/cue.py` | — | build gate |
| CLI composition | integration (`CliRunner`) + pure helpers (L-002) | each command: happy + every exit code; seams replaced, tmp roots | `tests/test_cli_collect*.py`, `tests/test_cli_compare.py` | `uv run poe check` |
| Real models / data | heavy | FacePixels latency, real classifier with a v2 card, CRP-03 on a real stored take when present | `tests/**/test_*_heavy.py` | `VLTS_MODELS_DIR=D:\Projects\visao-computacional\vultus\models uv run poe heavy` |

## Gate Check Commands

| Gate Level | When to Use | Command |
| ---------- | ----------- | ------- |
| Quick | every task | `uv run poe fix` then `uv run poe check` |
| Full | T3, T5, T6, T7, T8 | Quick + `uv run poe coverage` (≥ 87 %) |
| Heavy | T5, T6, T8 | `VLTS_MODELS_DIR=D:\Projects\visao-computacional\vultus\models uv run poe heavy` |

---

## Execution Plan

### Phase 1: Collect (ends with checkpoint 2 — recording request)
```
T1 → T2 → T3
```
### Phase 2: Data, crops, calibration
```
T4 → T5 → T6
```
### Phase 3: Measure and fine-tune
```
T7 → T8
```
Then: real experiments (study → calibrate → train → compare) and the Verifier. 8 tasks = one batch → inline.

---

## Task Breakdown

### T1: Collection domain
**What**: `learning/domain/collection.py` (`normalise_tags`, `PlanSettings`, `SamplerSettings`, `TakeMeta` ±JSON,
`FaceSidecar` ±JSON, `face_sidecar`, `stored_side_for`; JSON readers in `json_fields.py`) and `learning/domain/guidance.py` (`CollectPlan`,
`Phase`, `thumbnail`, `SparseSampler`); exported from `learning.domain`.
**Where**: `src/vultus/learning/domain/{collection,guidance,__init__}.py`, `tests/learning/test_collection.py`,
`tests/learning/test_guidance.py`
**Depends on**: None · **Requirement**: COL-02, COL-04, COL-05, TAK-01, TAK-02
**Done when**:
- [x] Hypothesis: tag normalisation idempotent, bad tags refused naming them; JSON round trips equal;
      keypoints map back to frame pixels within 1e-3; `stored_side = min(side, 256)` at side 256 and 257
- [x] Plan: phase at every boundary (exactly `start_delay`, each cue/capture end → next phase; total → DONE)
- [x] Sampler: first kept; `Δt = min_interval` & change `= min_change` kept, either just below refused (L-009)
- [x] Quick gate passes (1026 passed)
- Design change: the stored square's rounding is not re-implemented in `learning.domain`; the writer (T3)
  calls `face.domain.pixel_square(FaceCropPolicy(2.5).crop_box(box))` — one rounding rule (its test moves to T3)
**Tests**: unit · **Gate**: quick · **Commit**: `feat(learning): take, sidecar and guided-plan domain for own data`

### T2: Guided collection use case
**What**: `TakeWriter` port (`learning/application/ports.py`), `CueDisplay` port + `Cue` value
(`output/application/ports.py`, `output/domain/cue.py` incl. text/bar layout), `GuidedCollection`
(`runtime/application/collection.py`); fakes `RecordingTakeWriter`, `ScriptedCueDisplay` in `tests/fakes.py`.
**Where**: as listed + `tests/runtime/test_collection.py`, `tests/output/test_cue.py`
**Depends on**: T1 · **Requirement**: COL-01..04, TAK-03
**Done when**:
- [x] Scripted frames (injected timestamps, L-005) through a full plan: faces offered only in CAPTURE, label =
      phase expression, largest face chosen (two faces, identity asserted — L-003), outcome COMPLETED
- [x] STOP from the display → STOPPED, no `add` after it; source `None` → SOURCE_ENDED
- [x] Worked example: a face at the frame corner goes through the thumbnail without error (L-001)
- [x] Quick gate passes (1047 passed); hints per COL-08 in `guidance.py`
**Tests**: unit · **Gate**: quick · **Commit**: `feat(runtime): guided expression collection loop`

### T3: Take folders, cue window, `vlts collect` + basic `list`
**What**: `TakeFolderWriter`, `read_takes`, `StoredTake` (`learning/adapters/takes.py`); `CueWindow`
(`output/adapters/hardware/cue_window.py`); `cli/collect.py` (`collect` group: record callback + `list`
rows/totals/abandoned/broken), registered in `cli/app.py`; README "Collect your own data".
**Where**: as listed + `tests/learning/test_takes.py`, `tests/test_cli_collect.py`
**Depends on**: T2 · **Requirement**: TAK-01..05, COL-01, COL-05..08, LST-01, LST-04, LST-05
**Done when**:
- [x] Writer on a tmp root: stored square = `pixel_square(FaceCropPolicy(2.5).crop_box(box))`; files per TAK-01, `take.json` last + rename (TAK-02), collision ids `-2`/`-3`
      against staged and final (TAK-04), `discard` removes staging and is idempotent
- [x] CLI with seams (fake source/detector/display): complete take → exit 0 + id printed; user stop → exit 0
      `take discarded`; Ctrl-C → 130; zero faces → exit 1; bad tag → exit 2 before the source opens; YuNet
      missing → exit 1 with the pull hint; nothing left in `.staging` in every discard case
- [x] `list`: rows sorted, totals, abandoned staging and broken folders reported, empty root message
- [x] `vlts --help` probe still green; Full gate passes (1075 passed, coverage 96.3 %)
- [x] `--expression` limits the plan; `--video` replaces the camera (CLI test with a stand-in video)
- [x] Dry take: synthetic video of a sample portrait (scratchpad), `--expression happy`, scratch root; `list` output
- [x] **Checkpoint 2**: owner command + dry-take `list` output sent to `vultus-master`
**Tests**: unit + integration · **Gate**: full · **Commit**: `feat(cli): vlts collect records tagged expression takes`

### T4: Split by take, coverage, collected dataset
**What**: `learning/domain/take_split.py` (`TakeKey`, `TakeSplit`, `take_rank`, `split_takes`, `tag_coverage`, `missing`);
`FaceCropper` port; `CollectedDataset` (+ `tags_of`, `face_px_of`, `take_of`); `list` gains per-tag counts,
split roles and the missing list.
**Where**: as listed + `tests/learning/test_take_split.py`, `tests/learning/test_takes.py`, `tests/test_cli_collect.py`
**Depends on**: T3 · **Requirement**: TSP-01..05, LST-02, LST-03
**Done when**:
- [x] Hypothesis: partition; every tag in ≥ 2 takes covered by test, every tag on ≥ 2 non-test takes by validation (boundaries 1/2/3
      takes, L-009); permutation-invariant; seed changes it; train non-empty or refused
- [x] Worked example: the protocol's 8 takes (glasses/no-glasses × near/far × 2) → every role covers every tag, 20 seeds
      (it caught the first greedy cover starving train of `far`; TSP-02 now prefers the take covering most tags)
- [x] `CollectedDataset` with a recording cropper: order (take, expression, NNNN), labels, tags; unreadable
      PNG → `DatasetError` naming the file
- [x] Quick gate passes
**Tests**: unit · **Gate**: quick · **Commit**: `feat(learning): split own takes by take with condition coverage`

### T5: One face-crop function, eye-line alignment, card v2
**What**: `face/domain/alignment.py` (`eye_angle`, `alignment_map`); `face/adapters/crop.py` (`FacePixels`);
classifier uses it and accepts `aligned`; card schema `/2` (`face_crop.alignment`, `calibration: null` for now),
`/1` still read.
**Where**: as listed + `src/vultus/learning/domain/model_card.py`, `src/vultus/face/adapters/expression.py`,
`tests/face/test_alignment.py`, `tests/face/test_crop.py`, `tests/learning/test_model_card.py`
**Depends on**: T4 · **Requirement**: CRP-01..04, CRD-01 (format)
**Done when**:
- [x] Unaligned `FacePixels` equals the M6 classifier's previous pixels exactly (golden from the pre-change
      code path on a synthetic frame); existing classifier tests unchanged and green
- [x] Aligned: a synthetic face with eyes tilted 20° is levelled (eye rows equal ±1 px after warp); level eyes →
      unaligned pixels ±1 grey level (CRP-02)
- [x] CRP-03 property: stored crop (via `TakeFolderWriter`) re-cropped ≈ frame crop (±1) for scales 1.0–1.5,
      both alignments, incl. a face at the frame corner (L-001)
- [x] Card: `/2` round trip; `/1` card from v0.1.0 (fixture JSON) read with `calibration None`; `/3` refused
- [x] Heavy: real model with an aligned v2 card loads and classifies; `FacePixels` aligned ≤ 0.5 ms/face
- [x] Full gate passes
- Deviation (found by the CRP-03 property, fixed at the source): `pixel_square` rounded halves to even, so a
  box shifted by an odd number of pixels (a stored crop's origin) could land one pixel off; it now rounds
  halves up with a 1e-6 px tie tolerance (float noise in recomputed centres). Measured on a smooth 720p
  frame: unaligned re-crops exact, aligned ≤ 1 grey level, downscaled (faces > 102 px) mean ≤ 1.5, max 10 —
  CRP-03 reworded to these bounds. Aligned crop median 0.27 ms/face (heavy). The card reader moved onto
  `JsonFields` (third JSON boundary).
**Tests**: unit + heavy · **Gate**: full · **Commit**: `feat(face): eye-line alignment and one shared face-crop function`

### T6: Calibration
**What**: `learning/domain/calibration.py` (`Calibration`, `fit_calibration`); card `calibration` section;
classifier applies it (CRD-02); `CalibratedScorer`; `vlts calibrate` (`cli/compare.py`).
**Where**: as listed + `tests/learning/test_calibration.py`, `tests/face/test_expression_adapter.py`,
`tests/test_cli_compare.py`
**Depends on**: T5 · **Requirement**: CAL-01..03, CRD-01, CRD-02
**Done when**:
- [x] Hypothesis: identity within 1e-6; valid probabilities for any finite bias/T; argmax unchanged by T alone
- [x] Fit: deterministic (two calls equal); on a synthetic set biased toward "neutral" the balanced accuracy
      rises and balanced NLL does not rise vs identity; absent class → bias 0; mean bias 0
- [x] Classifier with a calibrated card returns calibrated scores (shade ONNX, value asserted)
- [x] `vlts calibrate` on a tmp root + stand-in ONNX + tiny FER+ npz: writes copy + card `/2` with policy and
      calibration; `--no-fit` → `calibration null`; < 3 takes → exit 1
- [x] Full gate passes
- Precisions: `T` and `b` both minimise class-balanced NLL (T's grid holds 1.0, so a fit never scores worse
  than none on its own set — property-tested); `b` stays at sum 0 over present classes by projected descent;
  the new card names its test split `ferplus/test` (re-measured there), not the input card's.
**Tests**: unit + integration · **Gate**: full · **Commit**: `feat(learning): per-class calibration stored in the model card`

### T7: Crop study and the before/after table
**What**: grouped evaluation (`evaluate` per tag with/without and per face-size bucket) in
`learning/application/evaluation.py`; `vlts collect study`; `vlts compare` (Markdown tables, guardrail flag).
**Where**: as listed + `src/vultus/cli/{collect,compare}.py`, `tests/learning/test_use_cases.py`,
`tests/test_cli_compare.py`, `tests/test_cli_collect.py`
**Depends on**: T6 · **Requirement**: STU-01, STU-02, CMP-01..04
**Done when**:
- [x] Grouped evaluation: counts per group sum to the totals; empty group shown as `—`, never 0.0
- [x] `best_cell`: highest validation BA, ties → earlier grid cell (exact tie asserted)
- [x] `compare_table`: row order, Δ vs first row, `T`/`b` shown for calibrated rows, `guardrail` at exactly −2 pp not flagged, −2.01 pp flagged (L-009)
- [x] End-to-end with stand-in ONNX + tmp takes: both commands print the tables and the split
- [x] Full gate passes
- Placement: the pure pieces (grid, best cell, groups, guardrail) are `learning/domain/comparison.py`
  (tests `tests/learning/test_comparison.py`); the Markdown formatting is `cli/tables.py`
  (`tests/test_cli_tables.py`); `study` is registered on the `collect` group from `cli/compare.py`.
**Tests**: unit + integration · **Gate**: full · **Commit**: `feat(cli): crop study and before/after comparison on own takes`

### T8: Train with the owner's takes
**What**: `Concatenated` / `Repeated` dataset views (`learning/application/datasets.py`); `training_job` gains
`--collected`, `--collected-share`, `--crop-scale`, `--align/--no-align`, `--split-seed`; card records policy and
dataset string; README section on fine-tuning and the results table placeholder.
**Where**: as listed + `src/vultus/cli/learning.py`, `src/vultus/learning/application/training.py`,
`tests/test_cli_learning.py`, `tests/learning/test_datasets.py`
**Depends on**: T7 · **Requirement**: FTN-01..03
**Done when**:
- [x] `repeat_factor` at the worked example (share 0.2, 25 000 FER+, 2 000 own → k = 3) and at its floor (k ≥ 1)
- [x] `training_job` with a recording dataset: owner test takes never read (L-003 identity of what is read);
      validation = FER+ valid + validation takes; deterministic order
- [x] Share outside (0, 0.9] → exit 2
- [x] Heavy: 1-epoch CPU run on a tiny FER+ npz + tmp takes writes a `/2` card with the policy
- [x] Full gate passes
- Placement: the takes composition (`OwnTraining`, `with_own_takes`) lives in `cli/own_data.py` with the take
  helpers `calibrate`/`compare`/`study` share, so `cli/learning.py` only gains option wiring (design risk on
  its size). "Never read" is proven by corrupting the test takes' sidecars (`tests/test_cli_train_collected.py`).
**Tests**: unit + integration + heavy · **Gate**: full · **Commit**: `feat(learning): fine-tune on FER+ plus the owner's takes`

---

## Diagram-Definition Cross-Check

| Task | Depends On (body) | Diagram | Status |
| ---- | ----------------- | ------- | ------ |
| T1 | None | start of Phase 1 | ✅ |
| T2 | T1 | T1 → T2 | ✅ |
| T3 | T2 | T2 → T3 | ✅ |
| T4 | T3 | Phase 1 → T4 | ✅ |
| T5 | T4 | T4 → T5 | ✅ |
| T6 | T5 | T5 → T6 | ✅ |
| T7 | T6 | Phase 2 → T7 | ✅ |
| T8 | T7 | T7 → T8 | ✅ |

## Test Co-location Validation

| Task | Layer | Matrix requires | Task says | Status |
| ---- | ----- | --------------- | --------- | ------ |
| T1 | domain | unit | unit | ✅ |
| T2 | runtime app + output domain | unit | unit | ✅ |
| T3 | adapters + CLI (+ hardware: none) | unit + integration | unit + integration | ✅ |
| T4 | domain + adapter + CLI | unit + integration | unit (CLI `list` additions in `test_cli_collect.py`) | ✅ |
| T5 | domain + adapters + real model | unit + heavy | unit + heavy | ✅ |
| T6 | domain + adapter + CLI | unit + integration | unit + integration | ✅ |
| T7 | application + CLI | unit + integration | unit + integration | ✅ |
| T8 | application + CLI + torch | unit + integration + heavy | unit + integration + heavy | ✅ |

Granularity: each task is one cohesive slice (≤ 3 new modules + its wiring); T3 and T5 are the largest and
stay single commits because their tests need the whole slice to run (merge-backward rule).

**Tools**: no MCP; skills `tlc-spec-driven`, `codex-engenharia`. Sub-agents: none planned (8 tasks, inline);
the Verifier runs as a fresh sub-agent after T8 and the experiments.
