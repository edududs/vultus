# M2 — Person Detection & Models Pull Validation

**Date**: 2026-12-05
**Spec**: `.specs/features/m2-person-detection/spec.md`
**Diff range**: `e08ca49..d717f6e`. The feature is `2ba6982` (docs), `ad4eec1` (refactor), `453b46f` (T1–T2), `b464637` (T3),
`d47f279` (T4), `7f61a1c` (T5), `7a84c57` (T6) and `3bae291` (T7). Fix round 1 is `b43de21`, `75166e6`, `641024e`, `a281241`
and `df08cf1`. Fix round 2 is `d717f6e`.
**Verifier**: independent sub-agent (author ≠ verifier)
**Iteration**: 3 of 3. Iteration 1 was FAIL (5 gaps), iteration 2 was FAIL (1 surviving mutant, R17).

**Verdict**: ✅ **PASS**. All 25 ACs are evidenced against their spec outcome, all gates are green, and all 20 mutants are killed.

---

## Gate Check

| Gate | Command | Result |
| ---- | ------- | ------ |
| Build | `uv run poe check` (format → lint → pyright strict → fast tests) | exit 0, **638 passed**, 58 deselected (heavy), 0 skipped |
| Coverage | `uv run poe coverage` | exit 0, **96.64 %** (≥ 87 %) |
| Heavy | `uv run poe heavy` (RTX 4050, pulled model) | exit 0, **58 passed** |
| PERF-01 | `uv run pytest -s tests/tracking/test_yolox_heavy.py` | 2 passed; **median 11.76 ms over 50 warm runs (5 warm-up), 1280×720**. Earlier runs: 12.03 ms and 11.55 ms; the budget is 33 ms |

Fast test count: 632 (iteration 1) → 637 (fix round 1) → 638 (fix round 2). No test was deleted or weakened. Remaining
uncovered new lines are defensive only: `onnx_runtime.py:75-76` (preload failure), `models.py:64-66` (Ctrl+C in pull),
`yolox.py:34`.

---

## Task Completion

| Task | Status | Commit |
| ---- | ------ | ------ |
| T1–T7 | ✅ Done | `ad4eec1`, `453b46f`, `b464637`, `d47f279`, `7f61a1c`, `7a84c57`, `3bae291` |
| Fix 1 DET-06 path in message | ✅ Done | `b43de21` |
| Fix 2 MOD-08 pull dir | ✅ Done | `75166e6` |
| Fix 3 GPU-03 warning / ORT quiet | ✅ Done | `df08cf1` |
| Fix 4 RUN-04 `--no-detect` wiring | ✅ Done | `641024e` |
| Fix 5 DET-03 boundary | ✅ Done | `a281241` |
| Fix 6 DET-06 path at the real call site | ✅ Done | `d717f6e` |

As built, `person_analysis` replaces the planned `person_model_state`. It was judged on its outcomes.

---

## Spec-Anchored Acceptance Criteria

### P1 Pull and list models

| AC | Spec-defined outcome | `file:line`: assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| MOD-01 | https only; SHA-256 verified; at `<dir>/<name>/<filename>`; prints `NAME: downloaded <path>` | `tests/shared/test_download.py:105` `raises(ModelDownloadError, match="non-https")`; `tests/shared/test_model_files.py:47` `read_bytes() == WEIGHTS`; `tests/test_cli_models.py:31-35` `lines == [..., "person: downloaded models/person/person.onnx", ...]` | ✅ |
| MOD-02 | mismatch: nothing at or beside the target; message has the model, expected and actual hash; exit 1 | `test_download.py:60-62` both hashes in message, `listing(target.parent) == []`; `:73-74` old target kept; `test_cli_models.py:44-45` `code == 1`, `"person: failed: …" in lines` | ✅ |
| MOD-03 | present → no download, `NAME: present <path>`; other hash → replaced | `tests/shared/test_pull_models.py:20-21`; `test_cli_models.py:34`; `test_model_files.py:68-73` | ✅ |
| MOD-04 | archive temp in the model dir, member only, verified, renamed; archive deleted on success and failure | `test_download.py:116-117`, `:125-128`, `:135-138`, `:144-147` `listing == ["m.onnx"]` / `[]` | ✅ |
| MOD-05 | unknown → exit 2 before download, lists known; none → all | `test_cli_models.py:92-95` `exit_code == 2`, names, dir empty; `:55-58` `fetched == []`; `tests/shared/test_model_catalogue.py:23` | ✅ |
| MOD-06 | others still pulled, exit 1 after all; network error leaves nothing | `test_pull_models.py:40-47`; `test_cli_models.py:44-46`; `test_download.py:80-83`, `:99-102` | ✅ |
| MOD-07 | name, status, licence, path per model; no network | `test_cli_models.py:71-74`; CLI e2e `:78-83` | ✅ |
| MOD-08 | `--models-dir` / `VLTS_MODELS_DIR` used by pull, list and run | pull `test_cli_models.py:116-121` `(exit_code, output) == (0, f"person-yolox-tiny: present {path}\n")`, `:124-131` via env; list `:78-83`, `:100-106`; run `tests/test_cli_run_people.py:91-97`, `:112-117` | ✅ |
| MOD-09 | missing → `MissingModelError`; other hash → `CorruptModelError`; both end with the hint | `test_model_files.py:85-88`, `:96-99` `endswith("run: vlts models pull detector")` | ✅ |
| MOD-10 | duplicate names → construction fails | `test_model_catalogue.py:18-19` `raises(InvalidValueError, match="unique")` | ✅ |

### P1 GPU with CPU fallback

| AC | Spec-defined outcome | `file:line`: assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| GPU-01 | `onnxruntime-gpu` ≥ 1.32 + CUDA 13/cuDNN 9 as runtime deps | `pyproject.toml:14` `"onnxruntime-gpu[cuda,cudnn]>=1.32"` in `dependencies`; `uv.lock:559` 1.32.0 (config: build gate only) | ✅ |
| GPU-02 | DLLs preloaded; `CUDAExecutionProvider` active (heavy) | `tests/shared/test_onnx_runtime.py:118` `runtime_preparation == ["severity 3", "preload"]`; heavy `test_cuda_is_really_active_on_the_gpu` `get_providers()[0] == CUDA` | ✅ |
| GPU-03 | CPU fallback; exactly one warning per session; ORT spew hidden | `test_onnx_runtime.py:114-116` `[(r.levelno, r.getMessage()) …] == [(WARNING, "model detector runs on the CPU: …")]`; `:117` session severity `3`; `:118` default logger severity `3`; `:29-39` CPU session, no warning | ✅ |
| GPU-04 | doctor: ORT version + providers, model statuses, real session providers | `tests/test_cli_doctor.py:83`, `:141`, `:151`, `:159`; heavy `:107-108` `"person-yolox-tiny present"`, `startswith("CUDAExecutionProvider")` | ✅ |

### P1 Detect people

| AC | Spec-defined outcome | `file:line`: assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| DET-01 | letterbox `s=min(S/H,S/W)`, top-left, pad 114, BGR, no normalisation, one run | `tests/tracking/test_letterbox.py:28`, `:36` `(0.325, 416, 234)`; `tests/tracking/test_yolox.py:91-95` single feed, BGR means `[10.0, 20.0, 30.0]`, pad `== 114`; `:104-105` portrait | ✅ |
| DET-02 | ÷ s, clip to frame, drop empty | `tests/tracking/test_postprocess.py:33-36`, `:43-45`, `:58`; property `:103-104`; `test_yolox.py:65-66` | ✅ |
| DET-03 | drop < 0.5 or label ≠ 0; score-descending; scores in [0,1] | `test_postprocess.py:51-52`, `:78`, `:72`; boundary `:120-123` `found.score == THRESHOLD` | ✅ |
| DET-04 | no person → `()` | `test_yolox.py:83`; heavy `tests/tracking/test_yolox_heavy.py:24` | ✅ |
| DET-05 | reuse buffers; never mutate frame | `test_yolox.py:117` `first is second is third`; `:118-119`; contract `test_person_detector_contract.py:51` | ✅ |
| DET-06 | missing → `MissingModelError`; not loadable / non-static input → `CorruptModelError` naming the path + hint | missing `test_yolox.py:135`; not loadable `test_onnx_runtime.py:48-49`; non-static input on the constructor `test_yolox.py:132-133` `startswith(f"model person-yolox-tiny at {MODEL} takes ")`, `endswith(hint)`; **through the real door** `test_yolox.py:141-151` `open_person_detector(tmp_path, CPU_ONLY, asset=…)` on a `(1, 3, "height", "width")` ONNX → `str(PERSON_DETECTOR.path_in(tmp_path)) in message`, `endswith(hint)` | ✅ |

### P1 People in `vlts run`

| AC | Spec-defined outcome | `file:line`: assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| TRK-01 | IDs 1..n by centre x, ties by y, box + score kept | `tests/tracking/test_provisional.py:19`, `:27`, `:33`, `:42-45` | ✅ |
| RUN-03 | one `PersonObservation` per track, no face; drawn | `tests/runtime/test_person_analysis.py:25-26`, `:42`; `test_cli_run_people.py:57`; e2e `:97-101` recorded box colour at the edge, background inside | ✅ |
| RUN-04 | missing → one warning + hint, no detection; `--no-detect` → no model opened | `test_cli_run_people.py:72-74`; e2e `:115-117`; `:60-63`; CLI wiring `:142-155` corrupt model + `--no-detect` → `exit_code == 0`, `stdout.startswith("frames: 30  ")`, `caplog.records == []` | ✅ |
| RUN-05 | corrupt → error + hint, exit 1, close what was opened | `test_cli_run_people.py:137-139` `exit_code == 1`, `stderr.startswith("vlts: error: model person-yolox-tiny")`, hint; nothing is open before `person_analysis` (`run.py:103-104`, before the `ExitStack`) | ✅ |

### P2 Performance

| AC | Spec-defined outcome | `file:line`: assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| PERF-01 | median over ≥ 30 warm runs after ≥ 5 warm-up, 1280×720; fail if > 33 ms | `test_yolox_heavy.py:17` `WARM_UP, RUNS = 5, 50`; `:41-42` `median <= 33.0` | ✅ **11.76 ms** |

**Status**: ✅ 25/25 ACs covered with spec-matched assertions; no spec-precision gaps remain.

---

## Edge Cases

- [x] Frame smaller than the input is upscaled: `test_letterbox.py:46`; e2e `test_cli_run_people.py:57`
- [x] Exactly S×S: `test_letterbox.py:42`; `test_yolox.py:77`
- [x] Zero rows → `()`: `test_postprocess.py:66`, `test_yolox.py:83`
- [x] `x1 ≥ x2` / non-finite rows dropped: `test_postprocess.py:53-57`, property `:87-106`
- [x] Size change mid-stream: `test_yolox.py:59-66`, `:108-119`
- [x] Interrupted download leaves nothing: `test_download.py:86-102`
- [x] Non-https URL refused: `tests/shared/test_model_asset.py:34`
- [x] Unsafe `archive_member` refused: `test_model_asset.py:64-69`
- [x] Archive without the member: `test_download.py:131-138`

---

## Discrimination Sensor (expanded tier), iteration 3, full set against `d717f6e`

Each mutation: copy the file to a scratch backup, edit it, run the **whole fast suite** (`pytest -x -m "not heavy" tests`),
restore from the backup. `src/` and `tests/` were clean after every restore; only this report and the lessons files differ.
No `git stash` was used. Z14 ran with `VLTS_MODELS_DIR` set to an empty dir (the clean-clone condition).

| # | File:line | Mutation | Result |
| - | --------- | -------- | ------ |
| Z01 | `shared/adapters/download.py:59` | skip the hash check | ✅ Killed |
| Z02 | `shared/adapters/download.py:74` | drop the temp cleanup | ✅ Killed |
| Z03 | `shared/adapters/model_files.py:27` | any file reads PRESENT | ✅ Killed |
| Z04 | `shared/application/models.py:35` | corrupt treated as present | ✅ Killed |
| Z05 | `shared/application/models.py:42` | stop after the first failure | ✅ Killed |
| Z06 | `tracking/domain/postprocess.py:41` | sort ascending | ✅ Killed |
| Z07 | `tracking/domain/postprocess.py:34` | `<` → `<=` threshold | ✅ Killed |
| Z08 | `tracking/adapters/yolox.py:70` | forget the padding refill | ✅ Killed |
| Z09 | `tracking/domain/letterbox.py:24` | `min` → `max` scale | ✅ Killed |
| Z10 | `cli/run.py:79` | `person_analysis` returns `empty_analysis` | ✅ Killed |
| Z11 | `shared/adapters/onnx_runtime.py:99` | drop the fallback warning | ✅ Killed |
| Z12 | `shared/adapters/onnx_runtime.py:81` | warn only when no provider at all | ✅ Killed |
| Z13 | `cli/models.py:61` | `pull` ignores `--models-dir` | ✅ Killed |
| Z14 | `cli/run.py:103` | `run()` ignores `--no-detect` (empty `VLTS_MODELS_DIR`) | ✅ Killed |
| Z15 | `tracking/adapters/yolox.py:78` | new input tensor per frame | ✅ Killed |
| Z16 | `shared/adapters/download.py:54` | keep the archive beside the model | ✅ Killed |
| Z17 | `tracking/adapters/yolox.py:89` | `open_person_detector` names `models_dir` instead of the file | ✅ Killed (`test_opening_a_model_with_dynamic_input_axes_names_its_file`), **was the iteration-2 survivor** |
| Z18 | `shared/adapters/onnx_runtime.py:92` | session severity 2 | ✅ Killed |
| Z19 | `cli/run.py:75` | `person_analysis` ignores `asset` | ✅ Killed |
| Z20 | `tracking/adapters/yolox.py:36` | drop the `isinstance(height, int)` guard (dynamic axes) | ✅ Killed (`test_a_model_without_a_static_square_input_…[shape0]`) |

**Result**: 20/20 killed. ✅ PASS.

---

## Code Quality

| Principle | Status |
| --------- | ------ |
| Minimum code / surgical changes / no scope creep | ✅ |
| Matches patterns (AD-003 layers, frozen slotted VOs, Protocol ports, fakes not mocks) | ✅ architecture guard green |
| Spec-anchored outcome check | ✅ |
| Per-layer coverage (domain 1:1, adapters happy+error, CLI option→behaviour + e2e) | ✅ |
| Every test maps to a requirement | ✅ |
| Guidelines: `AGENTS.md`, `tasks.md` test matrix | ✅ |

Non-blocking note: `test_onnx_runtime.py` imports the private `_prepare_runtime` to reset its `@cache` (the pyright ignore is
commented). It is acceptable for a test-only reset.

---

## Requirement Traceability Update

| Requirement | Status |
| ----------- | ------ |
| MOD-01..10 | ✅ Verified |
| GPU-01..04 | ✅ Verified |
| DET-01..06 | ✅ Verified |
| TRK-01, RUN-03..05 | ✅ Verified |
| PERF-01 | ✅ Verified, 11.76 ms |

---

## Summary

**Overall**: ✅ Ready.
**Spec-anchored check**: 25/25 ACs matched the spec outcome; 0 spec-precision gaps.
**Sensor**: 20/20 mutations killed.
**Gate**: check 638 passed · coverage 96.64 % · heavy 58 passed · PERF-01 11.76 ms.
**Fix history**: iteration 1 left 5 gaps (fixes 1–5), iteration 2 left 1 (fix 6), and iteration 3 is clean.
**Lessons**: this iteration had no new signal, so nothing was recorded. L-001 and L-002 were confirmed during M2. Both were
applied by the fix rounds, and the failures they target did not recur, so no penalty applies.
