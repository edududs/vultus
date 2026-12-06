# M2 — Person Detection & Models Pull Tasks

## Execution Protocol (MANDATORY -- do not skip)

Implement these tasks with the `tlc-spec-driven` skill: **activate it by name and follow its Execute flow and
Critical Rules.** Do not search for skill files by filesystem path. The skill is the source of truth for the full
flow (per-task cycle, sub-agent delegation, adequacy review, Verifier, discrimination sensor).

**If the skill cannot be activated, STOP and tell the user — do not proceed without it.**

---

**Design**: `.specs/features/m2-person-detection/design.md`
**Status**: Verified — PASS at iteration 3 of 3 (`validation.md`); fixes 1–6 after T7

---

## Test Coverage Matrix

> Generated from codebase, project guidelines, and spec. Guidelines found: `AGENTS.md`, `.specs/STATE.md`
> (AD-009, AD-010), `poe_tasks.toml`, `pytest.toml`, `.coveragerc` (floor 87 %, `*/adapters/hardware/*`,
> `*/adapters/torch/*` omitted).

| Code Layer | Required Test Type | Coverage Expectation | Location Pattern | Run Command |
| ---------- | ------------------ | -------------------- | ---------------- | ----------- |
| `*/domain` (value objects, pure functions) | unit, Hypothesis properties first | all branches; 1:1 to spec ACs; every listed edge case | `tests/<context>/test_*.py` | `uv run poe test` |
| `*/application` (use cases, ports) | unit with hand-written fakes (`tests/fakes.py`), no mocks | every AC path incl. failure/continue paths | `tests/<context>/test_*.py` | `uv run poe test` |
| `*/adapters` (files, download, ORT, YOLOX) | integration on tmp files, local opener, synthetic ONNX; contract class per port | happy + every error path in the spec; contract suite on fake + real | `tests/<context>/test_*.py` | `uv run poe test` |
| Real model / GPU / webcam | `@pytest.mark.heavy` | CUDA active, no detection on golden frames, PERF-01 | `tests/**/test_*heavy*.py` | `uv run poe heavy` |
| `cli/` composition root | pure decision functions + one CliRunner e2e per command (L-002) | every option→behaviour branch; exit codes 0/1/2 | `tests/test_cli_*.py` | `uv run poe test` |
| Architecture | guard + self-tests | every new rule can fail | `tests/test_architecture.py` | `uv run poe test` |
| Config (`pyproject.toml`, `uv.lock`) | none | build gate only | — | `uv sync` + `uv run poe check` |

## Gate Check Commands

| Gate Level | When to Use | Command |
| ---------- | ----------- | ------- |
| Quick | every task | `uv run poe fix` then `uv run poe check` (format check → lint → pyright strict → fast tests) |
| Full | tasks touching adapters/CLI | Quick + `uv run poe coverage` (≥ 87 %) |
| Heavy | T3, T5, T7 (GPU/model) | Full + `uv run poe heavy` (needs `vlts models pull`) |

Baseline: **523 fast / 53 heavy** tests at `e08ca49`. Every task ends with count ≥ previous (no silent deletions).

---

## Execution Plan

### Phase 1: Models pull (lane C waits on T2 — message the project master when T2 is committed)

```
T1 → T2
```

### Phase 2: GPU + detector

```
T3 → T4 → T5
```

### Phase 3: Pipeline

```
T6 → T7
```

---

## Task Breakdown

### T1: Shared download and hashing adapters

**What**: Move `sha256_of` to `shared/adapters/files.py`; extract `download_verified` (+ `Opener`, `Readable`,
`https_opener`, optional zip `member`) to `shared/adapters/download.py` raising `ModelDownloadError`; `ferplus.fetch`
and `model_store` delegate; the architecture guard permits `vultus.shared.adapters` from any adapters.
**Where**: `src/vultus/shared/adapters/{files,download}.py`, `shared/domain/errors.py` (+`ModelDownloadError`),
`learning/adapters/{ferplus,model_store,files}.py` (files.py deleted), `tests/test_architecture.py`,
`tests/shared/test_download.py`, `tests/learning/test_torch_trainer.py` (import)
**Depends on**: None
**Reuses**: `ferplus.fetch` loop, `sha256_of`
**Requirement**: MOD-02, MOD-04 (mechanism), MOD-06 (no partial file)

**Done when**:

- [ ] `download_verified`: success places the file; hash mismatch → `ModelDownloadError` naming expected + actual, nothing left in the dir; network `OSError` → `cannot download …`, nothing left; non-https refused; `member` extracts only that member; missing member / bad zip → error, nothing left (dir listing compared to the empty dir — L-004)
- [ ] the six existing `fetch` tests pass unchanged
- [ ] guard self-test: `vultus.shared.adapters.x` allowed from `vultus.tracking.adapters.y`; `vultus.face.adapters.x` still refused
- [ ] Gate: Full passes; test count ≥ 523 + new

**Tests**: integration (tmp dirs, local opener) · **Gate**: full
**Commit**: `refactor(shared): share verified downloads and file hashing across adapters`

---

### T2: `vlts models pull` and `vlts models list`

**What**: `ModelAsset.archive_member`; `ModelCatalogue`, `AssetStatus`, `UnknownModelError`, `MissingModelError`,
`pull_hint`; `ModelFiles` port + `pull_models` use case; `HttpsModelFiles` + `require_model`; `PERSON_DETECTOR` asset;
`cli/models.py` (`pull`, `list`, `--models-dir` / `VLTS_MODELS_DIR`), registered in `app.py`; README "Models" section.
**Where**: `shared/domain/{model_asset,models,errors}.py`, `shared/application/{ports,models}.py`,
`shared/adapters/model_files.py`, `tracking/adapters/models.py`, `cli/{models,app}.py`, `tests/shared/*`,
`tests/fakes.py` (+`InMemoryModelFiles`), `tests/test_cli_models.py`
**Depends on**: T1
**Requirement**: MOD-01..MOD-10

**Done when**:

- [ ] `archive_member` validation properties (Hypothesis: any safe relative path accepted; `..`, absolute, `\`, `C:` refused)
- [ ] catalogue: duplicate names refused; `select([])` = all in order; unknown → error listing known names
- [ ] `pull_models` with a fake: present → no fetch; missing/corrupt → fetch; one failure → others still fetched, outcome `FAILED` carries the reason (identity of the failed asset asserted — L-003)
- [ ] `HttpsModelFiles` with a local opener serving a synthetic zip: `MISSING → PRESENT`; corrupt file → `CORRUPT` → replaced; `require_model` missing → `MissingModelError` ending `run: vlts models pull <name>`
- [ ] CLI: `pull_lines`/`list_lines` cover every outcome line and exit code; CliRunner e2e: `models list` on an empty dir (`missing`), `models pull nope` → exit 2 listing names, `VLTS_MODELS_DIR` honoured
- [ ] manual: `uv run vlts models pull person-yolox-tiny` downloads and verifies; second run prints `present`
- [ ] Gate: Full passes
- [ ] **SendMessage `vultus-master`: T2 committed (hash), how M4 declares assets and uses `require_model`**

**Tests**: unit + integration + CLI e2e · **Gate**: full
**Commit**: `feat(models): pull and list pinned pretrained models`

---

### T3: ONNX Runtime GPU at runtime

**What**: `onnxruntime-gpu[cuda,cudnn]>=1.32` as a runtime dependency (out of `train`); `shared/adapters/onnx_runtime.py`
(`model_session`, `CUDA_FIRST`, `CPU_ONLY`, `OnnxSession`, cached `preload_dlls`, quiet ORT
logs, CPU-fallback warning); doctor `onnx runtime` + `models` lines; `tests/onnx_models.py` synthetic graph builder.
**Where**: `pyproject.toml`, `uv.lock`, `shared/adapters/onnx_runtime.py`, `cli/doctor.py`, `tests/onnx_models.py`,
`tests/shared/test_onnx_runtime.py`, `tests/test_cli_doctor.py`
**Depends on**: T2
**Requirement**: GPU-01..GPU-04 (incl. the doctor `inference` line: a real session on the person model; `runtime_summary` dropped — doctor's `onnx runtime` line already reports version + providers)

**Done when**:

- [ ] fast: CPU session on a synthetic model runs and reports `["CPUExecutionProvider"]`; a non-ONNX file → `CorruptModelError` with path + hint; CUDA asked on a machine/variant without it → exactly one warning (`caplog`)
- [ ] heavy: CUDA-first session on a synthetic model reports `CUDAExecutionProvider` first on the RTX 4050
- [ ] doctor: `models` line shows `person-yolox-tiny missing|present|corrupt` (fake `ModelFiles`); `onnx runtime` line keeps version + providers
- [ ] `uv sync` from the new lock works; `uv run vlts doctor` shows CUDA
- [ ] Gate: Heavy passes

**Tests**: integration + heavy · **Gate**: heavy
**Commit**: `feat(shared): run ONNX models on CUDA with a CPU fallback`

---

### T4: Pure detector pre/post-processing and provisional IDs

**What**: `tracking/domain/letterbox.py` (`Letterbox`, `letterbox_for`), `postprocess.py` (`detections_from`),
`provisional.py` (`provisional_tracks`).
**Where**: `src/vultus/tracking/domain/*`, `tests/tracking/test_{letterbox,postprocess,provisional}.py`
**Depends on**: T3 (order only)
**Requirement**: DET-01 (geometry), DET-02, DET-03, TRK-01, edge cases

**Done when**:

- [ ] Hypothesis: letterboxed size fits `S×S`, one side equals `S` (±1 rounding), aspect kept within rounding; `S×S` frame → scale 1
- [ ] Hypothesis: every returned detection lies in `[0, W]×[0, H]`, score ∈ `[0, 1]` ≥ threshold, sorted desc; rows with label ≠ 0, non-finite, inverted or fully-outside boxes are dropped; a worked example maps an input-space box back by `1/scale` exactly
- [ ] `provisional_tracks`: IDs `1..n` follow centre-x order (which box gets which ID asserted — L-003); ties by y
- [ ] Gate: Quick passes

**Tests**: unit (properties) · **Gate**: quick
**Commit**: `feat(tracking): letterbox, decode detections and number people per frame`

---

### T5: YOLOX person detector adapter

**What**: `tracking/adapters/yolox.py` (`YoloxPersonDetector`, `open_person_detector`) with buffer reuse;
`PersonDetectorContract` run on the fake, the adapter with a synthetic end2end-shaped ONNX (fast) and the pulled
model (heavy); heavy "no detection on golden frames" + PERF-01 benchmark (prints the median).
**Where**: `src/vultus/tracking/adapters/yolox.py`, `tests/tracking/test_person_detector_contract.py`,
`tests/tracking/test_yolox_heavy.py`, `tests/onnx_models.py` (+ end2end graph)
**Depends on**: T4
**Requirement**: DET-01..DET-06, PERF-01

**Done when**:

- [ ] fast: synthetic graph scripted with boxes in input space → `detect` on a 1280×720 frame returns them rescaled/clipped/filtered exactly (L-001: drives the real call site); same instance on a different frame size still correct; frame image unchanged (AD-012); canvas/input buffers are the same objects across same-size calls (DET-05)
- [ ] fast: missing model → `MissingModelError`; dynamic/non-square input → `CorruptModelError`
- [x] heavy: golden frames → `()`; PERF-01 median printed and ≤ 33 ms; measured value recorded in this file —
  **PERF-01 measured 2026-12-05: 13.03 ms** median of 50 warm `detect` calls (letterbox + CUDA inference + decoding),
  1280×720 noise frame, RTX 4050 Laptop, `person-yolox-tiny`
- [ ] Gate: Heavy passes

**Tests**: integration + contract + heavy · **Gate**: heavy
**Commit**: `feat(tracking): detect people with YOLOX on ONNX Runtime`

---

### T6: Person analysis in the runtime

**What**: `tracking/adapters/provisional.py:PerFrameTracker`; `runtime/application/analysis.py:PersonAnalysis`.
**Where**: those files, `tests/runtime/test_person_analysis.py`, `tests/tracking/test_provisional.py` (+adapter)
**Depends on**: T5
**Requirement**: TRK-01 (adapter), RUN-03 (analysis)

**Done when**:

- [ ] `PersonAnalysis` with `ScriptedPersonDetector` + `PerFrameTracker`: frame index/timestamp copied, one `PersonObservation` per detection with the tracker's ID and box, `face is None`; no detection → `people == ()`
- [ ] tracker receives the frame's timestamp (recording fake)
- [ ] Gate: Quick passes

**Tests**: unit · **Gate**: quick
**Commit**: `feat(runtime): analyse each frame for people`

---

### T7: People on screen in `vlts run` and doctor

**What**: `vlts run` options `--no-detect`, `--models-dir`; `person_analysis(detect, models_dir, asset, providers)`
(as built: replaces the planned `person_model_state`) opened before any source; missing model → one warning;
corrupt model → exit 1. `cli/options.py` holds `INTERRUPTED` and `ModelsDir` (breaks the `run` ↔ `models` import cycle).
**Where**: `src/vultus/cli/{run,doctor}.py`, `tests/test_cli_run.py`, `tests/test_cli_doctor.py`
**Depends on**: T6
**Requirement**: RUN-03..RUN-05, MOD-08 (run), GPU-04 (inference line)

**Done when**:

- [x] `person_analysis`: disabled (opens nothing) / missing (one warning ending with the pull hint) / corrupt (raises) / present (people) — each branch
- [ ] the pure `person_analysis(...)` factory, given an asset re-pinned to a synthetic model (`require_model` verifies hashes, so a synthetic file at the real asset's path reads `corrupt`), drives `vlts run`'s pipeline over the golden video into a `VideoFileSink`: recorded frames show the scripted box colour inside the box region and background elsewhere (L-004); CliRunner e2e with the real model is `heavy`
- [ ] e2e: empty models dir → warning + exit 0; garbage model file → `vlts: error: …run: vlts models pull…`, exit 1
- [x] manual heavy (in memory, nothing written): webcam 1280×720, 90 frames → a person in 90/90, analysis median 17.6 ms, loop ~21 FPS incl. camera start-up
- [ ] Gate: Heavy passes; `uv run poe coverage` ≥ 87 %

**Tests**: CLI unit + e2e + heavy · **Gate**: heavy
**Commit**: `feat(cli): draw detected people in vlts run`

---

## Phase Execution Map

```
Phase 1 → Phase 2 → Phase 3

Phase 1:  T1 ──→ T2   (notify project master)
Phase 2:  T3 ──→ T4 ──→ T5
Phase 3:  T6 ──→ T7
```

7 tasks → one batch, executed inline (no batch sub-agents); the Verifier runs as a fresh sub-agent after T7.

---

## Task Granularity Check

| Task | Scope | Status |
| ---- | ----- | ------ |
| T1 | one mechanism (verified download) moved + its two callers | ⚠️ cohesive (move + delegate) |
| T2 | one command group over one new port | ⚠️ cohesive, several small files (domain → app → adapter → cli of one feature); lane C needs it whole |
| T3 | one adapter + dependency + two doctor lines | ✅ |
| T4 | three pure functions, one module each | ✅ |
| T5 | one adapter + its contract | ✅ |
| T6 | one use case + one trivial adapter | ✅ |
| T7 | CLI wiring | ✅ |

## Diagram-Definition Cross-Check

| Task | Depends On (body) | Diagram | Status |
| ---- | ----------------- | ------- | ------ |
| T1 | None | start | ✅ |
| T2 | T1 | T1 → T2 | ✅ |
| T3 | T2 | Phase 1 → T3 | ✅ |
| T4 | T3 | T3 → T4 | ✅ |
| T5 | T4 | T4 → T5 | ✅ |
| T6 | T5 | Phase 2 → T6 | ✅ |
| T7 | T6 | T6 → T7 | ✅ |

## Test Co-location Validation

| Task | Layer | Matrix requires | Task says | Status |
| ---- | ----- | --------------- | --------- | ------ |
| T1 | adapters + guard | integration + guard self-test | integration | ✅ |
| T2 | domain + application + adapters + cli | properties + fakes + integration + CLI e2e | unit + integration + CLI e2e | ✅ |
| T3 | adapters + cli + config | integration + heavy + CLI | integration + heavy | ✅ |
| T4 | domain | unit properties | unit (properties) | ✅ |
| T5 | adapters | integration + contract + heavy | integration + contract + heavy | ✅ |
| T6 | application + adapter | unit with fakes | unit | ✅ |
| T7 | cli | CLI unit + e2e (+ heavy manual) | CLI unit + e2e + heavy | ✅ |

## Tools

- MCP: none (local tooling only) · Skills: `tlc-spec-driven`, `codex-engenharia` (every code task)
