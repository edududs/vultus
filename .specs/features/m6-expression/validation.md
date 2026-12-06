# M6 — Expression in the pipeline + JSONL timeline · Validation

**Date**: 2026-12-06
**Spec**: `.specs/features/m6-expression/spec.md`
**Diff range**: `9cf4fd9^..c8d81ee` (spec/design/tasks `9cf4fd9`; code `12c06b0..c8d81ee`, 8 commits), branch `m6-expression`
**Verifier**: independent sub-agent (author ≠ verifier), evidence-or-zero

**Current verdict (Iteration 2, range `9cf4fd9^..4ddec8f`)**: ✅ **PASS**. See "Iteration 2" at the end.

**Iteration 1 verdict**: ❌ **FAIL (one minor gap)**. 30/30 ACs have cited evidence and the implementation behaves as
specified. One discrimination mutant survived: `vlts run` closing the `--events` sink (EVT-04, last clause)
is not pinned by any test. Per the validate checklist, a surviving mutant is a fix task before "done". The fix is
one test, no production change.

---

## Task Completion

| Task | Commit | Status | Notes |
| ---- | ------ | ------ | ----- |
| T1 smoother + `reading()` | `12c06b0` | ✅ Done | — |
| T2 `open_session` | `1de36f8` | ✅ Done | — |
| T3 classifier + crop geometry | `f824dc0` | ✅ Done | — |
| T4 `ExpressionReader` + `FaceStage` | `ee3f6b4` | ✅ Done | — |
| T5 JSONL sink | `6ea0abd` | ✅ Done | — |
| T6 expressions in `vlts run` | `c135cee` | ✅ Done | — |
| T7 `--events` | `3d23afd` | ⚠️ Done, one weak assertion | "sink closed after an error mid-run" is asserted only through file content (see M20) |
| T8 README | `c8d81ee` | ⚠️ Done, Done-when partly unmet | `tests/test_readme.py` has **no** vocabulary check (the Done-when lists one). Checked manually below. |

The `tasks.md` checkboxes are all still unticked. This is bookkeeping only, because every task has its commit.

---

## Spec-Anchored Acceptance Criteria

### XPR (classifier)

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| XPR-01 | N faces → N predictions in order, **one** ORT run, input `float32 [N,1,side,side]`; N=0 → `[]`, no ORT call | `tests/face/test_expression_adapter.py:64-69`: `len(predictions) == 2`, `len(session.feeds) == 1`, `batch.dtype == np.float32`, `batch.shape == (2, 1, 48, 48)`; `:113-114`: `list(...classify(NOISE, [])) == []`, `session.feeds == []`; order: `:137-141` (real ORT, faces given out of paint order), `tests/face/test_expression_classifier_contract.py:150` `backward == forward[::-1]` | ✅ PASS |
| XPR-02 | square crop (centre, `scale × longer side`), replicate border, BT.601 `COLOR_BGR2GRAY`, `INTER_AREA` to `side`, × `value_max/255` | `test_expression_adapter.py:70-71`: `assert_array_equal(batch[i,0], expected_crop(...))` against an independent OpenCV `copyMakeBorder(BORDER_REPLICATE)` → BGR2GRAY → INTER_AREA pipeline (`:42-52`), for a centre **and a corner** face. Guard `:84-86`: RGB grey, linear resize and a clipped crop differ on this input. `value_max`: `:106` `assert_allclose(..., expected/255)`. Geometry: `tests/face/test_geometry_crop.py:233-234` (crop == OpenCV replicate, also for squares wholly outside), `:251-253`, `:257` `== PixelSquare(0, 10, 40)`, `:261` (1-px minimum) | ✅ PASS |
| XPR-03 | `CorruptModelError` naming the card path **and** the reason for: missing, not JSON, schema fail (incl. class list), SHA mismatch, `aligned: true`, border ≠ replicate, grey/resize other, unknown input/output tensors | `test_expression_adapter.py:167-195`, 10 parametrised cases (classes, schema, sha256 with **one digit** flipped, aligned, border, grey, resize, input name, output name, side), each checking all three: `message.startswith(f"expression model card {card path} cannot be used: ")`, `reason in message`, `message.endswith(HINT)`. `:198-218` missing / `{not json` / `[1, 2]`: `startswith(f"... {card_file} cannot be used: {reason}")` | ✅ PASS |
| XPR-04 | `MissingModelError`, message names path, ends `run: vlts train` | `test_expression_adapter.py:155`: `str(caught.value) == f"expression model is not at {model}; {HINT}"` (exact) | ✅ PASS |
| XPR-05 | unloadable file → `CorruptModelError` naming path | `test_expression_adapter.py:233-234`: `startswith(f"model ferplus-cnn at {model} cannot be loaded (")`, `endswith(HINT)`; `tests/shared/test_onnx_runtime.py:90-91` | ✅ PASS |
| XPR-06 | session via `shared.adapters.onnx_runtime`, CUDA first, one-line CPU-fallback warning | `test_onnx_runtime.py:168-171`: caplog `== [(WARNING, "model ferplus-cnn runs on the CPU: CUDA is unavailable (see vlts doctor)")]`, `opened == [(str(path), 3, list(CUDA_FIRST))]`; `test_expression_adapter.py:239` default `providers == CUDA_FIRST`; heavy `tests/face/test_expression_heavy.py:107` `caplog.records == []` on the real model (CUDA obtained) | ✅ PASS |
| XPR-07 | `reading() == ExpressionReading(top, confidence)` | `tests/face/test_domain.py:147`: `prediction.reading() == ExpressionReading(Expression.HAPPY, float(np.float32(0.6)))` | ✅ PASS |

### SMO (smoothing)

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| SMO-01 | first observation = prediction | `tests/face/test_smoothing.py:44` `assert_array_equal(scores, prediction.scores)` (Hypothesis) | ✅ PASS |
| SMO-02 | `s + α(p − s)`, `α = 1 − 2^(−Δt/h)`; `h = 0` → α = 1; exactly ½ at Δt = h | `:57` `assert_allclose(..., expected, atol=1e-6)` (Hypothesis over h, Δt); boundary `:67-68` `reading[HAPPY] == 0.5`, `reading[SAD] == 0.5` (exact equality, L-009); `h = 0`: `:106-107` | ✅ PASS |
| SMO-03 | Δt = 0 → unchanged; Δt < 0 → restart from p | `:84` `assert_allclose(..., first.scores, atol=1e-7)`; `:95` `assert_array_equal(..., second.scores)` at t0 − 0.001 | ✅ PASS |
| SMO-04 | always a valid prediction, sum within 1e-3 | `:123-124` `isinstance(reading, ExpressionPrediction)`, `abs(sum − 1) <= 1e-3` (Hypothesis, ≤ 40 steps, h ∈ [0, 5]) | ✅ PASS |
| SMO-05 | absent track_id → state dropped; present without face → state kept, `face: null`, no reading | domain `:133` `tracked == {2}`, `:135` restart equals SAD; `:143-148` `update(...) == {}`, `tracked == {1}`, the next weight is measured from the last observation. Through the stage: `tests/runtime/test_expression_reader.py:82-83` `left.face is None`, `smoother.tracked == {7}`; `:95-96` no call, `tracked == {3}` | ✅ PASS |
| SMO-06 | k observations of constant p up to t0+T == one at t0+T (1e-6) | `test_smoothing.py:183` `assert_allclose(many, one, atol=1e-6)` (Hypothesis, k = 1..31) | ✅ PASS |
| SMO-07 | negative / NaN / inf half-life → `InvalidValueError` | `:186-190` parametrised `[-1e-9, -1.0, nan, inf]` → `pytest.raises(InvalidValueError)` | ✅ PASS |

### WIR (wiring)

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| WIR-01 | one `classify` per frame with the assigned faces only; smoothed reading on each such person | `tests/runtime/test_expression_reader.py:45` `classifier.calls == [[LEFT_FACE, RIGHT_FACE]]` (stray face excluded, people order); `:56-57` reading lands on the right `track_id`; `:71` smoothed across frames `== ExpressionReading(HAPPY, 0.5)`; CLI `tests/test_cli_run_expressions.py:186-187` (window gets HAPPY, conf > 0.999), `:145` | ✅ PASS |
| WIR-02 | `"<expression> <NN>%"` above the face box in the track colour; nothing for a face-less person | `test_cli_run_expressions.py:233-234`: label-band pixels `== 0` with `--no-expressions`, `> 30*10` with the model. Text format (pre-M6, still in force): `tests/output/test_annotation.py:17-20` `== "happy 87%"` …; placement: `tests/output/test_annotate.py:78-79`; face-less → `face is None` (`test_expression_reader.py:82`) so nothing is drawn | ✅ PASS |
| WIR-03 | model missing → one warning `expression reading is off: … run: vlts train`, exit 0 | `test_cli_run_expressions.py:244-248` `code == 0`, caplog `== [f"expression reading is off: expression model is not at {model}; {HINT}"]` (exact, one record); helper `:109-111` | ✅ PASS |
| WIR-04 | corrupt model/card → `vlts: error: …`, exit 1, before opening the source | `:261-266` `code == 1`, `stderr.startswith("vlts: error: expression model card <path>")`, `endswith(HINT)`, `sources == []` | ✅ PASS |
| WIR-05 | `--no-expressions` / `--no-faces` / `--no-detect` / no person model → model never opened | `:278-279` parametrised over the three flags: `code == 0`, `opened == []` (with an unusable card, so opening it would exit 1); `:96-97`; `:162-163` (no YuNet). "No person model" goes through the same `people=analyze is not empty_analysis` predicate as `--no-detect` (`src/vultus/cli/run.py:92-101,223`) and has no test of its own | ✅ PASS |
| WIR-06 | `vlts --help`, `vlts run --help` import none of onnxruntime/scipy/mediapipe | `:315` subprocess probe `result.stdout.strip() == "[]"` | ✅ PASS |
| WIR-07 | works with any `Tracker`; keyed only by `track_id` | `test_expression_reader.py:112-115` arbitrary ids `{1001, 2}` → exact readings; `test_cli_run_expressions.py:299-301` real ByteTrack run: every reading non-null | ✅ PASS |

### EVT (timeline)

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| EVT-01 | one UTF-8 JSON object per analysed frame, `\n`-terminated, frame order, empty frames included | `tests/test_cli_run_events.py:177-178` `frame_index == list(range(30))`, schema set; `tests/output/test_event_sink_contract.py:48` records == emitted (incl. empty scene); `:93-95` `endswith(b"\n")`, `b"\r" not in`, `count(b"\n") == 3` | ✅ PASS |
| EVT-02 | exactly keys `schema/frame_index/timestamp/people`; person `track_id/box/face`; face `box/expression/confidence`; rounding 1e-3 / 1e-2 / 1e-4; `confidence` null **iff** `expression` null | `tests/output/test_events.py:194` `list(record) == [...]` (exact keys and order), `:195` `== "vultus.events/1"`, `:197` timestamp within 5e-4, `:202`, `:204` box within 5e-3, `:209`, `:213` `(None, None)`, `:215-216` value and confidence within 5e-5 (Hypothesis); exact worked line `:244-249` (rounding of 0.40049 / 110.004 / 100.996 / 0.871249); `:259-264` null pair. Every field of the conjunction is asserted | ✅ PASS |
| EVT-03 | only int/float/str/null and lists/objects of those (no landmarks/arrays) | `test_events.py:224-225` `only_json_values(record)` + `json.dumps(..., allow_nan=False)`; the Hypothesis scenes carry 478-point landmarks, which never reach the record | ✅ PASS |
| EVT-04 | line on disk when `emit` returns; `close` idempotent; `vlts run` closes the sink on normal exit, error, Ctrl+C | on disk: `test_event_sink_contract.py:102` (read before `close`); idempotent: `:52-55`; CLI: `test_cli_run_events.py:252-253` checks the exit code and that lines 0..2 are kept, **but that holds by line-flushing alone**. Mutant M20 (sink not closed) **survived** | ⚠️ PARTIAL: close-on-exit not evidenced |
| EVT-05 | missing directory → exit 2 before anything opens; existing file overwritten | `test_cli_run_events.py:205-208` `code == 2`, `"--events"` and `"does not exist"` in stderr, `opened == []`; overwrite `:171-177`, `test_event_sink_contract.py:113` | ✅ PASS |
| EVT-06 | unwritable → exit 1, `vlts: error: cannot write events to PATH: …` | `test_cli_run_events.py:217-218` `code == 1`, `stderr.startswith(f"vlts: error: cannot write events to {tmp_path}: ")`; `test_event_sink_contract.py:121` | ✅ PASS |
| EVT-07 | README: schema, example line, pandas one-liner, smoothed values (EMA, half-life 0.5 s, argmax + its score), versioning | Manual (README layer has no test per the matrix): `README.md:59-86`: example line `:66`, key table `:68-76` ("**smoothed**"), versioning `:71`, pandas `:80-85`; smoothing semantics `:53-57` ("half-life of 0.5 s", label = most likely of the smoothed scores, confidence = its smoothed score). The pandas snippet was not executed (pandas is not a project dependency) | ✅ PASS (manual) |

### USE (README)

| AC | Spec-defined outcome | `file:line` + assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| USE-01 | Usage shows `models pull` → `dataset ferplus` → `train` → `run --events` in order, plus `--expression-model` / `--no-expressions`; every command/option real, by a fast `--help` test | `tests/test_readme.py:45-49` order, `--events` and both options shown; `:58-60` each shown command `exit_code == 0` and each option found in its `--help` | ✅ PASS |
| USE-02 | limits: FER+ test accuracy and per-class recall from the shipped card (weak classes named), 48×48 grey unaligned, domain shift, landmarks CPU-only on Windows, expression ≠ feeling | Manual: `README.md:88-101`. Numbers checked against `D:/Projects/visao-computacional/vultus/models/expression/ferplus-cnn.json`: accuracy 0.8738→0.874, n = 3137, balanced 0.7786→0.779, recall happy .924 / surprise .907 / neutral .889 / angry .868 / sad .760 / fear .602 / disgust .500 (support 18), all matching; weak classes named (`:92`); `:93`, `:95`, `:97`, `:99` | ✅ PASS (manual) |

**Status**: 29/30 ACs fully evidenced. EVT-04 is partial: its close-on-exit clause has no discriminating assertion.
No ⚠️ spec-precision gaps: every AC names a precise outcome, and the assertions target it.

---

## Edge Cases

- [x] Face box at a frame corner → full square with replicated border: `test_expression_adapter.py:71` (CORNER row equals the OpenCV replicate expectation), `:137-141` (real ORT reads the corner face correctly), `test_geometry_crop.py:233-234` (squares wholly outside).
- [x] More faces than people → only assigned faces classified: `test_expression_reader.py:45` (STRAY_FACE excluded).
- [x] Classifier count ≠ face count → `VultusError`, exit 1: `test_expression_reader.py:102-103` `ClassifierContractError` (a `VultusError`) with `"returned 2 predictions for 1 faces"`. The exit 1 comes from the generic `except VultusError` in `run.py`, exercised by `test_cli_run_events.py:252` (`InvalidFrameError` → 1). No CLI test for this exact error.
- [x] Single image → raw prediction: SMO-01 (`test_smoothing.py:44`). The CLI image run (`test_cli_run_expressions.py:186-187`) reads HAPPY with confidence > 0.999.
- [x] Track-id swap → documented limit: `README.md:100-101`.

---

## Gate Check

| Gate | Command | Result |
| ---- | ------- | ------ |
| Build | `uv run poe check` | **exit 0**: ruff format (272 files OK), ruff check clean, pyright 0 errors, **961 passed, 74 deselected** (37 s) |
| Coverage | `uv run poe coverage` | **exit 0**: **96.55 %** total (floor 87 %). New files: `cli/run.py` 99 %, `face/adapters/expression.py` 99 %, `face/domain/geometry.py` 97 %, `output/adapters/jsonl.py` 92 % (`emit` OSError path `:29-30` uncovered), `shared/adapters/onnx_runtime.py` 96 %; the rest 100 % |
| Heavy | `VLTS_MODELS_DIR=D:/Projects/visao-computacional/vultus/models uv run poe heavy` | **exit 0**: **72 passed, 2 skipped**, 961 deselected (67 s), first run, no timeout. The 2 skips are pre-existing (`tests/face/real_models.py:32`, `VULTUS_FACE_IMAGE` not set) and not M6 |
| Latency | `pytest tests/face/test_expression_heavy.py -m heavy -s` | `expression: 3 faces, median 3.07 ms, p95 3.50 ms` (≤ 5 ms budget, real `ferplus-cnn.onnx`, CUDA, 720p frame, preprocessing included) |

- **Test integrity**: no test function removed in the range. 81 test functions were added and 2 test files touched
  (`tests/face/test_domain.py`: new `reading()` test; `tests/tracking/test_yolox.py`: `get_outputs` stub for the widened Protocol).
- **Architecture guard**: `tests/test_architecture.py`, 32 passed.
- **No `Any`**: no `typing.Any` in `src/`.
- **No artefacts**: no `.onnx/.pt/.pth`, images or video, and nothing under `data/ models/ runs/ outputs/` in `git diff --name-only 9cf4fd9^..c8d81ee`.
- **Vocabulary (AD-001)**: the only "emotion/feeling/sentiment" words in added lines are the README AD-001 note
  (`README.md:9-12`, `:99`). CLI help, log text and JSONL keys are clean. This was checked by hand, because no automated
  check exists (see T8).

---

## Discrimination Sensor

Expanded tier, 24 behaviour-level mutations. Each was applied to one file, the covering tests were run
(`-m "not heavy"`), and the file was restored with `git checkout -- <file>`. `git status --short` was confirmed
empty after every restore. No stash, reset or clean was used.

| # | File:line | Mutation | Killed by | Result |
| - | --------- | -------- | --------- | ------ |
| M1 | `face/domain/smoothing.py:72` | weight `1 − 2^(−Δt/h)` → `1 − e^(−Δt/h)` | `test_smoothing.py::test_a_later_observation_moves_the_state…` | ✅ Killed |
| M2 | `smoothing.py:69` | `timestamp < t0` → `<=` (Δt = 0 restarts) | `test_the_same_timestamp_leaves_the_state_unchanged` | ✅ Killed |
| M3 | `smoothing.py:57` | absent tracks' state never dropped | `test_a_track_missing_from_the_people_loses_its_state` | ✅ Killed |
| M4 | `smoothing.py:27` | negative half-life accepted | `test_a_negative_or_non_finite_half_life_is_refused[-1e-09]` | ✅ Killed |
| M5 | `face/domain/geometry.py:110` | border rows wrap (`% height`) instead of clamp | `test_a_crop_is_the_square_with_the_nearest_edge_pixel…` | ✅ Killed |
| M6 | `geometry.py:103` | square top-left `round` → `floor` | `test_a_pixel_square_has_the_rounded_side_and_stays_centred` | ✅ Killed |
| M7 | `face/adapters/expression.py:49` | `COLOR_BGR2GRAY` → `COLOR_RGB2GRAY` | `test_all_faces_of_a_frame_are_read_in_one_batched_call…` | ✅ Killed |
| M8 | `expression.py:50` | `INTER_AREA` → `INTER_LINEAR` | same | ✅ Killed |
| M9 | `expression.py:35` | `value_max/255` scale → `1.0` | `test_pixels_are_scaled_to_the_cards_value_range` | ✅ Killed |
| M10 | `expression.py:88` | border ≠ replicate no longer refused | `test_a_card_the_adapter_cannot_honour…[border]` | ✅ Killed |
| M11 | `expression.py:84` | SHA compared without its last digit | `…[sha256]` (one-digit flip) | ✅ Killed |
| M12 | `runtime/application/expressions.py:23` | one `classify` call per face instead of one batch | `test_the_faces_people_got_are_read_in_one_call_in_people_order` | ✅ Killed |
| M13 | `expressions.py:28` | predictions reversed against track ids | `test_each_reading_lands_on_the_person_whose_face_it_is` | ✅ Killed |
| M14 | `runtime/application/faces.py:45` | `present` = only people with a face | `test_a_person_without_a_face_…_keeps_their_state` | ✅ Killed |
| M15 | `output/domain/events.py:10` | `TIMESTAMP_DECIMALS` 3 → 2 | `test_a_record_has_exactly_the_schema_keys_and_round_trips…` | ✅ Killed |
| M16 | `events.py:40` | `confidence` `0.0` instead of `null` without a reading | same | ✅ Killed |
| M17 | `events.py:11` | `BOX_DECIMALS` 2 → 1 | same (the worked example alone would not kill it) | ✅ Killed |
| M18 | `output/adapters/jsonl.py:17` | line buffering removed | `test_each_line_is_on_disk_when_emit_returns` | ✅ Killed |
| M19 | `jsonl.py:17` | `newline="\n"` removed (CRLF on Windows) | `test_lines_are_utf8_json_objects_ending_in_a_newline` | ✅ Killed |
| **M20** | `cli/run.py:235` | `JsonlEventSink` no longer entered on the run's `ExitStack` (never closed) | none: `tests/test_cli_run_events.py`, `tests/test_cli_run_expressions.py`, `tests/test_cli_run.py`, 55 passed. Only an unraisable `ResourceWarning` appears | ❌ **Survived** |
| M21 | `run.py:130` | `--no-expressions` ignored | `test_no_expressions_opens_nothing` | ✅ Killed |
| M22 | `run.py:135` | missing-model warning demoted to debug | `test_a_missing_model_is_one_warning_and_no_reader` | ✅ Killed |
| M23 | `run.py:216` | `--events` directory check removed | `test_a_missing_directory_is_a_usage_error_before_anything_opens` | ✅ Killed |
| M24 | `run.py:158-165` | reader built before the YuNet check | `test_without_a_face_detector_the_expression_model_is_never_opened` | ✅ Killed |

**Sensor depth**: expanded (24 mutations across all new modules)
**Result**: 23/24 killed. One survivor (M20) → ❌

---

## Code Quality

| Principle | Status |
| --------- | ------ |
| Minimum code / no scope creep (no CLI half-life option, no per-class scores in JSONL, per Out of Scope) | ✅ |
| Surgical changes (the `open_session` extraction keeps `model_session`; `FaceStage` gains one optional parameter) | ✅ |
| Matches patterns (ports/adapters, vendor imports only in adapters/cli, lazy ORT import in the CLI seam, frozen slotted value objects) | ✅ |
| Spec-anchored outcome check | ✅ except EVT-04 close clause |
| Per-layer coverage expectation (domain 1:1 with Hypothesis and exact boundaries; adapter contract suites on fake + real; CLI happy/edge/error) | ✅ |
| Every test maps to an AC / edge case / Done-when | ✅ (helpers such as `test_predictions_for_tracks_not_present_are_refused` and the non-finite timestamp guard back the design's "keys ⊄ present refused") |
| Guidelines followed: `AGENTS.md`, `tasks.md` matrix, confirmed lessons L-001, L-002, L-009 (corner face driven through the adapter; pure CLI helpers; exact ½ boundary and one-digit SHA) | ✅ |

---

## Fix Plans

### Fix 1: Pin that `vlts run` closes the event sink on every way out (EVT-04), Minor

- **Root cause**: `tests/test_cli_run_events.py:237-253` asserts the exit code and the file content. Line
  buffering already guarantees that content, so removing the `closing(...)` wrapper (M20) goes unnoticed.
- **Fix task**: in `tests/test_cli_run_events.py`, monkeypatch `run_module.JsonlEventSink` with a recording
  subclass whose `close` sets a flag. Then assert `closed` for (a) a normal golden-video run, (b) the
  `InvalidFrameError` run (exit 1) and (c) the `KeyboardInterrupt` run (exit 130).
- **Done when**: re-applying M20 makes the new assertions fail; `uv run poe check` exits 0.

### Fix 2 (optional, Done-when debt): AD-001 vocabulary check in `tests/test_readme.py`, Cosmetic

- T8's Done-when promised "no emotion/feeling/sentiment outside the AD-001 note". Add a test that strips the
  "Expression, not feeling" section and the Limits bullet, then asserts none of the three words remain.

---

## Requirement Traceability Update (proposed; `spec.md` left untouched by the Verifier)

| Requirement | Previous | New |
| ----------- | -------- | --- |
| XPR-01..07 | Pending | ✅ Verified |
| SMO-01..07 | Pending | ✅ Verified |
| WIR-01..07 | Pending | ✅ Verified |
| EVT-01..03, EVT-05..07 | Pending | ✅ Verified |
| EVT-04 | Pending | ⚠️ Needs Fix 1 (behaviour correct, test not discriminating) |
| USE-01..02 | Pending | ✅ Verified |

---

## Summary

**Overall**: ❌ Not ready. One minor fix stands between this and PASS.

**Spec-anchored check**: 30/30 ACs evidenced, 29 fully, 1 partial (EVT-04 close clause); 0 spec-precision gaps
**Sensor**: 23/24 mutations killed; survivor M20 (`src/vultus/cli/run.py:235`)
**Gate**: check exit 0 (961 passed); coverage 96.55 %; heavy 72 passed / 2 pre-existing skips; latency median 3.07 ms (≤ 5 ms)

**What works**: one-call batched ONNX classification with card-exact preprocessing (pinned pixel-for-pixel
against an independent OpenCV pipeline, corner case included); strict card refusal for every listed reason; a
time-based EMA that is exact at its boundaries and frame-rate independent; identity-correct per-track readings
with drop/keep semantics; a JSONL timeline with exact keys, rounding and null rules, line-flushed with LF only; CLI
wiring, missing-model warning, usage/IO errors, lazy imports for `--help`; README limits that match the shipped card.

**Issues found**: Fix 1 (EVT-04 close-on-exit not pinned). Fix 2 is optional (README vocabulary test promised by T8).

**Next steps**: route Fix 1 to an implementer, then re-verify (M20 must be killed).

---

## Iteration 2 (re-verification after fix iteration 1)

**Date**: 2026-12-06 · **New commits**: `c6308d6`, `c4afd86`, `4ddec8f` (tests only, no `src/` change) ·
**Range now**: `9cf4fd9^..4ddec8f`

### Fixes checked

| Gap | Fix | Evidence | Result |
| --- | --- | -------- | ------ |
| Fix 1: EVT-04 close-on-exit (M20 survivor) | `c6308d6`: `tests/test_cli_run_events.py:149-167`, `test_the_run_closes_the_timeline_on_every_way_out`, parametrised over normal end (0), `InvalidFrameError` (1) and `KeyboardInterrupt` (130); a recording `JsonlEventSink` subclass; `assert code == exit_code`, `assert ClosingSink.closes == [events]` | M20 re-applied at `src/vultus/cli/run.py:235` (sink not entered on the `ExitStack`): **all 3 parametrisations fail** (3 failed, 6 passed) | ✅ Killed, EVT-04 now fully evidenced |
| Fix 2: AD-001 README vocabulary (T8 Done-when) | `c4afd86`: `tests/test_readme.py:63-74`: both AD-001 notes must be found (`len(notes) == 2`), then no `emotion\|feel\|sentiment` (case-insensitive) may remain outside them | Planted "emotion" in the Usage paragraph (`README.md:37`) → **fails**. Vacuity check: renamed the heading "## Expression, not feeling" → **fails** (`len(notes) == 2`) | ✅ Discriminating, not vacuous |
| Gap 3: `tasks.md` boxes | Uncommitted working tree: 24/24 Done-when boxes ticked; `spec.md` traceability set to Execute / Verified, "30 mapped, 0 unmapped" | Read in the diff | ✅ |

### Tolerance change (`4ddec8f`), checked for lost discrimination

`tests/face/test_geometry_crop.py:51-52` now allows `<= 0.5 + 1e-9` instead of `<= 0.5`. The extra `1e-9`
covers float error from building the box, and is about 10⁹ times smaller than any whole-pixel mistake. Each
mutation of `pixel_square` (`src/vultus/face/domain/geometry.py:103`) was run against all of `tests/face/`
(`-m "not heavy"`):

| # | Mutation | Failing tests | Result |
| - | -------- | ------------- | ------ |
| M6′ | `round` → `math.floor` (x and y) | `test_a_pixel_square_has_the_rounded_side_and_stays_centred`, `test_a_box_under_a_pixel_still_gives_a_one_pixel_square` | ✅ Killed |
| M25 | x off by one (`+ 1`) | 5: two adapter pixel-exact tests (`test_all_faces_…_in_one_batched_call…`, `test_pixels_are_scaled…`) + three geometry tests | ✅ Killed |
| M26 | y off by one (`- 1`) | the same 5 | ✅ Killed |
| M27 | `round` → `math.ceil` | `test_a_pixel_square_has_the_rounded_side_and_stays_centred` (Hypothesis property) | ✅ Killed |

The change keeps every one of these mutants killed. Only ceil relies on the property test alone; floor and the
off-by-ones are also killed by exact-value tests.

### Gates (Iteration 2)

| Gate | Result |
| ---- | ------ |
| `uv run poe check` | **exit 0**: 273 files formatted, ruff clean, pyright 0 errors, **965 passed, 74 deselected** (+4: 3 close-on-exit parametrisations + 1 README vocabulary test) |
| `uv run poe coverage` | **exit 0**: **96.55 %** (floor 87 %) |
| `poe heavy` | not re-run: no `src/` change and no heavy test touched since Iteration 1 (72 passed, 2 pre-existing skips; latency median 3.07 ms, p95 3.50 ms) |

### Sensor (cumulative)

Iteration 1: 24 mutations, 23 killed. Iteration 2: M20 re-applied and killed, two README plants killed, and
four `pixel_square` mutations killed. **Total: 30 mutations, 30 killed, 0 surviving.** Each file was restored
with `git checkout -- <file>`, and the tree matched the expected uncommitted set after every restore. No
stash, reset, clean or commit.

### Iteration 2 verdict: ✅ PASS

- Spec-anchored: **30/30 ACs fully evidenced**, 0 spec-precision gaps; EVT-04 closed by `c6308d6`.
- Sensor: no survivors.
- Gates green.
- Traceability: EVT-04 moves from "Needs Fix 1" to ✅ Verified. Every requirement is now Verified, matching the
  working-tree `spec.md`.
- No new signal, so no new lesson. L-014 (Iteration 1, M20) stays a candidate. This fix is the behaviour it
  prescribes, not a recurrence of the failure.
