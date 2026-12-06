# M6 — Tasks

## Execution Protocol (MANDATORY -- do not skip)

Implement these tasks with the `tlc-spec-driven` skill: **activate it by name and follow its Execute flow and
Critical Rules.** If the skill cannot be activated, STOP and tell the user.

**Design**: `.specs/features/m6-expression/design.md` · **Status**: Done — T1..T8 committed (`12c06b0..c8d81ee`); Verifier fixes `c6308d6`, `c4afd86`, `4ddec8f`

---

## Test Coverage Matrix

> Guidelines found: `AGENTS.md` (Hypothesis first, hand-written fakes in `tests/fakes.py`, no mocks, `heavy`
> marker), `poe_tasks.toml` (coverage floor 87 %), `pytest.toml`, `.specs/STATE.md` AD-009/AD-010, confirmed
> lessons L-001/L-002/L-009.

| Code Layer | Required Test Type | Coverage Expectation | Location Pattern | Run Command |
| ---------- | ------------------ | -------------------- | ---------------- | ----------- |
| Domain (`face/domain`, `output/domain`) | unit, Hypothesis properties | every AC 1:1; exact boundaries (L-009); smallest accepted values | `tests/<context>/test_*.py` | `uv run poe check` |
| Adapters (`face/adapters/expression.py`, `output/adapters/jsonl.py`, `shared/adapters/onnx_runtime.py`) | contract suite (fake + real) + unit | every XPR/EVT AC; real ORT via the shade ONNX on the fast gate; worked example driven through the adapter (L-001) | `tests/<context>/test_*_contract.py`, `test_*.py` | `uv run poe check` |
| Real trained model | heavy | loads, CUDA provider, preprocessing contract, latency 3 faces | `tests/face/test_expression_heavy.py` | `VLTS_MODELS_DIR=D:\Projects\visao-computacional\vultus\models uv run poe heavy` |
| Runtime application | unit with fakes | WIR-01/05/07, SMO-05 through the stage | `tests/runtime/test_*.py` | `uv run poe check` |
| CLI composition | integration (`CliRunner`) + pure helpers (L-002) | every WIR/EVT CLI AC incl. exit codes, warning via `caplog` | `tests/test_cli_run_*.py` | `uv run poe check` |
| README | none | — | — | build gate only |

## Gate Check Commands

| Gate Level | When to Use | Command |
| ---------- | ----------- | ------- |
| Quick | every task | `uv run poe fix` then `uv run poe check` |
| Full | T3, T6, T7, T8 | Quick + `uv run poe coverage` (≥ 87 %) |
| Heavy | T3, T6 | `VLTS_MODELS_DIR=D:\Projects\visao-computacional\vultus\models uv run poe heavy` |

---

## Execution Plan

### Phase 1: Foundation
```
T1 → T2
```
### Phase 2: Core
```
T3 → T4 → T5
```
### Phase 3: Integration
```
T6 → T7 → T8
```

---

## Task Breakdown

### T1: Expression reading mapping + per-track smoother
**What**: `ExpressionPrediction.reading()`; `face/domain/smoothing.py` with `EXPRESSION_HALF_LIFE` and
`ExpressionSmoother` (design §1–2); exported from `face.domain`.
**Where**: `src/vultus/face/domain/{prediction,smoothing,__init__}.py`, `tests/face/test_smoothing.py`,
`tests/face/test_domain.py`
**Depends on**: None · **Requirement**: XPR-07, SMO-01..07
**Done when**:
- [x] Hypothesis: SMO-04 validity for arbitrary sequences; SMO-06 k-step = 1-step within 1e-6; SMO-02 weight
      exactly ½ at `Δt = half_life` (L-009); SMO-03 `Δt = 0` unchanged and `Δt < 0` restart; SMO-05 drop/keep;
      SMO-07 refusals; `half_life = 0` → latest prediction; keys ⊄ present refused
- [x] Quick gate passes
**Tests**: unit · **Gate**: quick · **Commit**: `feat(face): smooth expression readings per track over time`

### T2: `open_session` from a path
**What**: extract `open_session(path, *, name, hint, providers)` from `model_session`; `OnnxSession.get_outputs()`.
**Where**: `src/vultus/shared/adapters/onnx_runtime.py`, `tests/shared/test_onnx_runtime.py`
**Depends on**: T1 · **Requirement**: XPR-05, XPR-06
**Done when**:
- [x] unloadable file → `CorruptModelError` naming path and the given hint; CUDA-fallback warning asserted
      with `caplog` at `open_session`; `model_session` tests unchanged and green
- [x] Quick gate passes
**Tests**: unit · **Gate**: quick · **Commit**: `refactor(shared): open an ONNX session from any model path`

### T3: `OnnxExpressionClassifier` + crop geometry
**What**: `PixelSquare`, `pixel_square`, `replicate_crop` in `face/domain/geometry.py`;
`face/adapters/expression.py` (design §5); `ExpressionClassifier` contract suite on
`ConstantExpressionClassifier` and the real adapter over the shade ONNX + a card for it; heavy test on the
real model with latency report.
**Where**: `src/vultus/face/{domain/geometry.py,adapters/expression.py}`, `tests/face/test_geometry_crop.py`,
`tests/face/test_expression_classifier_contract.py`, `tests/face/test_expression_adapter.py`,
`tests/face/test_expression_heavy.py`, `tests/fakes.py` (recording ORT session)
**Depends on**: T2 · **Requirement**: XPR-01..06
**Done when**:
- [x] properties: crop is `side × side`, inside pixels equal the frame's, outside pixels equal the clamped
      nearest pixel; square fully outside the frame still valid
- [x] adapter: one `run` per call with batch `[N,1,48,48]` (recording session); N = 0 → no call; shade faces
      at the frame centre **and a corner** classified to their shades, in order (L-001); grey + `INTER_AREA` +
      `value_max` pinned by comparing the batch to an independently built expectation (L-010 candidate)
- [x] open: missing → `MissingModelError` ending `run: vlts train`; each XPR-03 reason → `CorruptModelError`
      naming the card path and the reason (SHA differing in one digit, L-009); unloadable → `CorruptModelError`
- [x] heavy: real model opens on CUDA, classifies 3 synthetic crops, median latency (preprocess + run, 720p
      frame, 3 faces) printed and ≤ 5 ms
- [x] Full + heavy gates pass
**Tests**: unit + contract + heavy · **Gate**: full + heavy · **Commit**: `feat(face): classify expressions with the exported ONNX model`

### T4: `ExpressionReader` + `FaceStage` readings
**What**: `runtime/application/expressions.py` (design §6), `ClassifierContractError` in runtime domain,
`FaceStage(..., reader=None)` attaches readings (design §7).
**Where**: `src/vultus/runtime/{application/expressions.py,application/faces.py,domain/…}`,
`tests/runtime/test_expression_reader.py`, `tests/runtime/test_face_stage.py`, `tests/fakes.py`
(`RecordingExpressionClassifier`: counts calls, scripted predictions)
**Depends on**: T3 · **Requirement**: WIR-01, WIR-07, SMO-05 (through the stage)
**Done when**:
- [x] one `classify` per frame with exactly the assigned faces in people order; stray faces not classified;
      zero faces → no call but vanished tracks dropped; wrong count → `ClassifierContractError`; the reading
      lands on the right `track_id` (identity, not count — L-003 candidate); readings are smoothed across frames
- [x] M4 face-stage tests unchanged and green
- [x] Quick gate passes
**Tests**: unit · **Gate**: quick · **Commit**: `feat(runtime): read each person's expression in the face stage`

### T5: JSONL event sink
**What**: `output/domain/events.py` (`EVENTS_SCHEMA`, `event_record`), `EventsError`,
`output/adapters/jsonl.py` (`JsonlEventSink`); `EventSink` contract suite on `RecordingEventSink` and
`JsonlEventSink`.
**Where**: `src/vultus/output/{domain/events.py,domain/errors.py,domain/__init__.py,adapters/jsonl.py}`,
`tests/output/test_events.py`, `tests/output/test_event_sink_contract.py`
**Depends on**: T4 · **Requirement**: EVT-01..04, EVT-06
**Done when**:
- [x] Hypothesis: any `SceneAnalysis` → record with exactly the EVT-02 keys, values round-trip within the
      stated rounding, only JSON scalars/lists/objects (EVT-03), `confidence` null iff `expression` null
- [x] contract: lines in emit order, one per emit (empty scene included); line readable from disk before
      `close` (EVT-04); `close` idempotent; unwritable path → `EventsError` with the EVT-06 text
- [x] Quick gate passes
**Tests**: unit + contract · **Gate**: quick · **Commit**: `feat(output): write the analysis timeline as JSON lines`

### T6: Expressions in `vlts run`
**What**: `--expressions/--no-expressions`, `--expression-model`; `expression_model_path`,
`expression_reader`, seam `open_expression_classifier`; `face_stage(reader=…)` (design §9).
**Where**: `src/vultus/cli/run.py`, `tests/test_cli_run_expressions.py`, `tests/test_cli_run_faces.py` (probe)
**Depends on**: T5 · **Requirement**: WIR-01..07
**Done when**:
- [x] pure helpers tested (default vs explicit path from `--models-dir`/`VLTS_MODELS_DIR`; on/off)
- [x] CLI on the golden image with stand-in face models + shade ONNX/card: window fake receives the expected
      reading on the person (WIR-01/02); missing → one warning via `caplog`, exit 0 (WIR-03); corrupt card →
      exit 1 and the source never opened (WIR-04); `--no-expressions`/`--no-faces`/`--no-detect` never open the
      model (WIR-05)
- [x] subprocess probe: `vlts --help` and `vlts run --help` import none of `onnxruntime`, `scipy`, `mediapipe`
- [x] heavy: `vlts run --source image` with the real model via `VLTS_MODELS_DIR` exits 0
- [x] Full + heavy gates pass
**Tests**: integration + unit · **Gate**: full + heavy · **Commit**: `feat(cli): read and show expressions in vlts run`

### T7: `--events` in `vlts run`
**What**: `--events PATH` option, `_check_options` parent check, sink on the run's `ExitStack`.
**Where**: `src/vultus/cli/run.py`, `tests/test_cli_run_events.py`
**Depends on**: T6 · **Requirement**: EVT-01, EVT-04, EVT-05, EVT-06
**Done when**:
- [x] golden video `--no-window --events out.jsonl`: one valid line per frame, `frame_index` 0..N−1, existing
      file overwritten; missing directory → exit 2 before anything opens; unwritable → exit 1 with the
      message; sink closed after an error mid-run (file complete up to that frame)
- [x] Full gate passes
**Tests**: integration · **Gate**: full · **Commit**: `feat(cli): write the event timeline with vlts run --events`

### T8: README usage + limits + events schema
**What**: "Usage" (USE-01), limits from the shipped card (USE-02), "Event timeline (JSONL)" with example line
and pandas one-liner (EVT-07); status section marks MVP v0.1.0 features.
**Where**: `README.md`
**Depends on**: T7 · **Requirement**: USE-01, USE-02, EVT-07
**Done when**:
- [x] `tests/test_readme.py`: parses every `vlts …` command in README code blocks, runs `<cmd> --help` via
      `CliRunner` and asserts each `--option` shown is listed (USE-01); numbers copied from the
      card JSON in the main checkout; vocabulary check: no "emotion/feeling/sentiment" outside the AD-001 note
- [x] Full gate passes
**Tests**: unit (README test) · **Gate**: full · **Commit**: `docs(readme): show the end-to-end flow and its limits`

---

## Phase Execution Map
```
Phase 1:  T1 ──→ T2
Phase 2:  T3 ──→ T4 ──→ T5
Phase 3:  T6 ──→ T7 ──→ T8
```
8 tasks → one batch, executed inline by the milestone master; fresh Verifier sub-agent after T8.

## Granularity Check
| Task | Scope | Status |
| ---- | ----- | ------ |
| T1 | 1 method + 1 domain class | ✅ |
| T2 | 1 function extracted | ✅ |
| T3 | 1 adapter + its 2 pure geometry helpers | ⚠️ cohesive (helpers exist only for this adapter) |
| T4 | 1 orchestration class + 1 constructor param | ✅ |
| T5 | 1 record builder + 1 adapter | ⚠️ cohesive (one schema, one writer) |
| T6 | 2 options + their helpers in one file | ✅ |
| T7 | 1 option in one file | ✅ |
| T8 | 1 doc | ✅ |

## Diagram-Definition Cross-Check
| Task | Depends on (body) | Diagram | Status |
| ---- | ----------------- | ------- | ------ |
| T1 | None | start | ✅ |
| T2 | T1 | T1 → T2 | ✅ |
| T3 | T2 | T2 → T3 (phase boundary) | ✅ |
| T4 | T3 | T3 → T4 | ✅ |
| T5 | T4 | T4 → T5 | ✅ |
| T6 | T5 | T5 → T6 (phase boundary) | ✅ |
| T7 | T6 | T6 → T7 | ✅ |
| T8 | T7 | T7 → T8 | ✅ |

## Test Co-location Validation
| Task | Layer | Matrix requires | Task says | Status |
| ---- | ----- | --------------- | --------- | ------ |
| T1 | domain | unit/Hypothesis | unit | ✅ |
| T2 | adapter (shared) | unit/contract | unit | ✅ |
| T3 | domain + adapter + real model | unit + contract + heavy | unit + contract + heavy | ✅ |
| T4 | runtime application | unit with fakes | unit | ✅ |
| T5 | domain + adapter | unit + contract | unit + contract | ✅ |
| T6 | CLI | integration + pure helpers | integration + unit | ✅ |
| T7 | CLI | integration | integration | ✅ |
| T8 | docs + README test | unit | unit | ✅ |
