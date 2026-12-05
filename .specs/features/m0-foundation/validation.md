# M0 — Foundation Validation

**Date**: 2026-12-05
**Spec**: `.specs/features/m0-foundation/spec.md` (+ `design.md`, `tasks.md`, `STATE.md` AD-001..AD-012, `brief.md`)
**Diff range**: `350f139..0ef2e4e` (task commits `6cd8583`, `92cf2d3`, `a6312d8`, `b7c8977`, `0fd0d87`, `7328469`, `a69e9a6` + follow-up `0ef2e4e`)
**Verifier**: independent sub-agent (author ≠ verifier)

**Verdict: ✅ PASS**. 27 of 27 in-scope ACs and 3 of 3 in-scope edge cases have evidence. REP-06 and the `git push` edge case belong to the project master and are out of scope here.

---

## Task Completion

| Task | Status | Evidence |
| ---- | ------ | -------- |
| T1 Tooling, skeleton, `vlts --version` | ✅ Done | `6cd8583` |
| T2 `BoundingBox` + errors | ✅ Done | `92cf2d3` |
| T3 `Frame`, `Expression`, scene types | ✅ Done | `a6312d8` |
| T4 Context domain types | ✅ Done | `b7c8977` |
| T5 Ports, fakes, conformance, smoke | ✅ Done | `0fd0d87` (+ `0ef2e4e` PRT-01 docstring/Protocol test) |
| T6 Architecture guard | ✅ Done | `7328469` |
| T7 AGENTS.md, CLAUDE.md, README | ✅ Done | `a69e9a6` |

The "Done when" checkboxes in `tasks.md` are still unticked. That is bookkeeping and does not affect the verdict.

---

## Spec-Anchored Acceptance Criteria

### P1: Quality gate (FND)

| ID | Spec-defined outcome | Evidence (command run by the Verifier / `file:line`) | Result |
| -- | -------------------- | ---------------------------------------------------- | ------ |
| FND-01 | `poe check` runs `ruff format --check` → `ruff check` → `pyright` → `pytest -m "not heavy"` in order and exits 0 | `poe_tasks.toml:27` `sequence = [{ref="lint"},{ref="types"},{ref="test"}]`, lint = `:7` `ruff format --check`, `ruff check`. On the committed tree the output showed `Poe =>` lines in that order: 79 files formatted, all ruff checks passed, pyright reported 0 errors, **159 passed**, and the command exited **0**. | ✅ PASS |
| FND-02 | `poe check` exits non-zero when any step fails | Scratch worktree, one fault per step: (a) format violation stopped at `ruff format --check`, **exit 1**. (b) E402/F401 stopped at `ruff check`, **exit 1**. (c) wrong return type gave a pyright error, **exit 1**. (d) a failing test gave `1 failed, 159 passed` and "Sequence aborted after failed subtask", **exit 1**. Each run stopped at the first failing step. | ✅ PASS |
| FND-03 | `poe fix` = `ruff format`, `ruff check --fix`, `pyright` | `poe_tasks.toml:23`. Scratch run on `X  =  [1,2]` printed `Poe => ruff format` (1 file reformatted), then `ruff check --fix`, then `pyright` (0 errors). The file was rewritten to `X = [1, 2]`; exit 0. | ✅ PASS |
| FND-04 | coverage below 87 % (excluding `*/adapters/hardware/*`) exits non-zero | `poe_tasks.toml:17` `--cov=vultus --cov-fail-under=87`, `.coveragerc` `omit = */adapters/hardware/*`. Scratch: adding an untested 142-statement module under `capture/domain` gave TOTAL **71.23 %**, "FAIL Required test coverage of 87% not reached", **exit 1**. Moving the same module under `capture/adapters/hardware/` gave TOTAL **99.72 %**, exit 0, so the omit works. | ✅ PASS |
| FND-05 | `poe hooks` sets `core.hooksPath=.githooks`; the pre-commit hook runs `uv run poe lint` | `poe_tasks.toml:29-31` `git config core.hooksPath .githooks`. Running it gave `core.hooksPath = .githooks`, and a second run kept the same value (idempotent). `.githooks/pre-commit` contains `#!/bin/sh`, `set -e`, `uv run poe lint` and is committed as mode **100755**. A scratch `git commit` with a lint violation was **blocked** (`Found 2 errors`, exit 1, HEAD unchanged). | ✅ PASS |
| FND-06 | ruff `select=["ALL"]`, `line-length=110`, every ignore commented; pyright `strict` | `ruff.toml:1` `line-length = 110`, `[lint] select = ["ALL"]`. Ignores `D, CPY, COM812, ISC001, FIX002` and per-file `tests/** = S101, PLR2004` each have a comment. `pyrightconfig.json` `"typeCheckingMode": "strict"`. The only inline suppression is `cli/app.py:10` `# noqa: FBT001 - Typer passes the flag value positionally`, which is commented. | ✅ PASS |

### P1: Shared kernel (KER)

| ID | Spec-defined outcome | `file:line` — assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| KER-01 | `x1>=x2` / `y1>=y2` / non-finite → `InvalidBoundingBoxError`, a `VultusError` | `tests/shared/test_bounding_box.py:22-24` `issubclass(InvalidBoundingBoxError, VultusError)`; `:27-30` `pytest.raises(InvalidBoundingBoxError): BoundingBox(max(a,b), y1, min(a,b), …)`; `:33-36` (y axis); `:39-44` NaN/±inf at every position; `:47-58` area underflow/overflow | ✅ PASS (see observation O2) |
| KER-02 | `iou` symmetric, in `[0,1]`, `a.iou(a)==1.0`, disjoint → `0.0` | `test_bounding_box.py:72-75` `a.iou(b) == b.iou(a)`, `0.0 <= a.iou(b) <= 1.0`; `:78-80` `box.iou(box) == 1.0`; `:83-91` disjoint/edge `== 0.0`; `:94-96` `== approx(1/7)` | ✅ PASS |
| KER-03 | `area == (x2-x1)*(y2-y1)` and `> 0` | `test_bounding_box.py:61-64` `box.area == (box.x2 - box.x1) * (box.y2 - box.y1)`; `box.area > 0` | ✅ PASS |
| KER-04 | `clip(w,h)` inside `[0,w]×[0,h]` or `None` when empty | `test_bounding_box.py:103-113` `(clipped is None) == (not overlaps)`, `0 <= clipped.x1 < clipped.x2 <= width`, exact `clipped == BoundingBox(max(x1,0), …, min(y2,h))`; `:116-126` outside → `[None]*4`; `:129-134` examples; `:137-143` invalid size raises `InvalidValueError` | ✅ PASS |
| KER-05 | `center == ((x1+x2)/2, (y1+y2)/2)` | `test_bounding_box.py:67-69` `box.center == ((box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2)` | ✅ PASS |
| KER-06 | `index<0`, negative/non-finite timestamp, image not `uint8 H×W×3` with `H,W≥1` → `InvalidFrameError` | `tests/shared/test_frame.py:28-31` (index ≤ −1); `:34-37` `[-1e-9, -1, nan, inf, -inf]`; `:40-55` float32, uint16, 2-D, 4-D, 1/4 channels, H=0, W=0; `:58-60` non-ndarray. All use `pytest.raises(InvalidFrameError)` | ✅ PASS |
| KER-07 | `width`/`height` == image `W`/`H` | `test_frame.py:21-25` `frame.width == pixels.shape[1]`, `frame.height == pixels.shape[0]` (Hypothesis) | ✅ PASS |
| KER-08 | `Expression` is a `StrEnum` with exactly the 7 members | `tests/shared/test_scene.py:25-35` `issubclass(Expression, StrEnum)`; `[m.value for m in Expression] == ["angry", …, "neutral"]` (exact list, in order) | ✅ PASS |

### P1: Ports (PRT)

| ID | Spec-defined outcome | `file:line` — assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| PRT-01 | 10 named ports exist as `typing.Protocol` in `<ctx>/application/ports.py`, each method documented | `tests/test_port_conformance.py:36-47` lists all 10. `:50-62` checks `is_protocol(port)`, at least one member, and `inspect.getdoc(member)` for every method and property, including `__len__`/`__getitem__`/`classes`. Locations checked by reading: `capture/…/ports.py` FrameSource; `output/…` FrameSink, EventSink; `tracking/…` PersonDetector, Tracker; `face/…` FaceDetector, FaceLandmarker, ExpressionClassifier; `learning/…` LabelledDataset; `runtime/…` PipelineRunner | ✅ PASS |
| PRT-02 | pyright accepts one hand-written fake per port, each assigned to a Protocol-annotated variable | `tests/test_port_conformance.py:73-97` assigns a 10-tuple annotated `tuple[FrameSource, …, PipelineRunner]` from the `tests/fakes.py` fakes. pyright strict reports 0 errors. **Probe**: changing `RecordingEventSink.emit` to take `Frame` gave a pyright error at `test_port_conformance.py:88` ("not assignable to declared type"), so the check catches a broken fake | ✅ PASS |
| PRT-03 | listed domain types exist with validated invariants (fields per design.md) | Fields match design.md exactly. Invariant tests: `test_scene.py:38-46` ExpressionReading; `:49-57` PersonObservation `track_id≥1`; `:60-89` SceneAnalysis (index, timestamp, duplicate ids); `tests/tracking/test_domain.py:16-41` Detection/Track; `tests/face/test_domain.py:30-62` Face, `:69-87` FaceLandmarks, `:93-141` ExpressionPrediction (argmax, earliest-wins tie `:110-114` `top is Expression.FEAR`, ±1e-3 boundary `:121-141`); `tests/learning/test_domain.py:15-37`; `tests/runtime/test_domain.py:11-34` (`fps == frames/duration_s`, `0.0` at zero); `tests/output/test_domain.py:4-5` `{CONTINUE, STOP}`. Smoke: `tests/test_smoke.py:69-85` (3 frames, sinks see `[0,1,2]` in order, `RunStats == (3, 0.5)`), `:88-101` (STOP after 2, runner closes nothing) | ✅ PASS |

### P1: Architecture guard (ARC)

| ID | Spec-defined outcome | `file:line` — assertion | Result |
| -- | -------------------- | ----------------------- | ------ |
| ARC-01 | vendor import in `domain/`/`application/` fails, naming file and import | `tests/test_architecture.py:138-145` + `:148-153` `assert not found, report(path, found)` (`:131-132` formats `"<file> imports <names>"`). Self-test `:184` `== ["cv2"]`, `:246-251`. **E2E probe**: `import typer` in `face/domain/face.py` failed with `vultus\face\domain\face.py imports typer` (two tests) | ✅ PASS |
| ARC-02 | domain importing another context's application/adapters fails | `:191-203` self-tests (other context's application, adapters, and domain; own `..application` / `..adapters`). **E2E probe**: `from vultus.face.application import ports` in `tracking/domain/detection.py` failed with `… imports vultus.face.application.ports` | ✅ PASS |
| ARC-03 | importing another context's adapters outside `cli/` fails | `:156-159`; self-tests `:254-262` (`== ["vultus.face.adapters.yunet"]`, plus the cli and own-context exemptions). **E2E probe**: `from vultus.face import adapters` in `tracking/adapters/__init__.py` failed with `… imports vultus.face.adapters` | ✅ PASS |
| ARC-04 | a synthetic bad source is reported (the checker cannot silently pass) | `:183-220` (core), `:237-243` (door: open for its own module only), `:246-251` (vendor), `:254-262` (adapters), `:265-271` (Any). Each asserts the violation list is non-empty or exact. Layout guard against a vacuous pass: `:141`, `:168-171` | ✅ PASS |
| ARC-05 | `typing.Any` anywhere in `src/` fails | `:162-165`; self-tests `:265-271` cover `from typing import Any`, alias, `typing_extensions`, `typing.Any`, `t.Any`, with negatives. **E2E probe**: `from typing import Any` in `cli/app.py` failed with `vultus\cli\app.py imports typing.Any` | ✅ PASS |

### P1: Repository (REP)

| ID | Spec-defined outcome | Evidence | Result |
| -- | -------------------- | -------- | ------ |
| REP-01 | MIT, holder `edududs`, 2026 | `LICENSE:1,3` `MIT License` / `Copyright (c) 2026 edududs`; `pyproject.toml` `authors = [{ name = "edududs" }]`, no email | ✅ PASS |
| REP-02 | `.gitignore` excludes data/, models/, runs/, outputs/, *.onnx, *.pt, *.pth, .venv/, caches | `.gitignore:10` `.venv/`; `:13-17` pytest/ruff/hypothesis caches, `.coverage`, `htmlcov/`; `:2` `__pycache__/`; `:20-26` data/models/runs/outputs/*.onnx/*.pt/*.pth | ✅ PASS |
| REP-03 | AGENTS.md states the non-negotiables; CLAUDE.md is only `@AGENTS.md` | `CLAUDE.md` bytes are exactly `@AGENTS.md\n`. `AGENTS.md`: layers `:16-26`, no `Any` `:30`, gate `:38`, commits `:40`, expression-not-emotion `:13-14`, no weights/datasets `:41-42`, specs/decisions `:7-9` | ✅ PASS |
| REP-04 | README covers what Vultus is, "expression, not feeling", status pre-MVP, dev setup | `README.md:5-7` what it is; `:9-12` principle; `:14-18` "Pre-MVP"; `:25-35` `uv sync`, `uv run poe check` | ✅ PASS |
| REP-05 | `vlts --version` prints `vultus <version>`, exit 0 | Ran `uv run vlts --version`: printed `vultus 0.1.0`, **EXIT=0**. Test: `tests/test_cli.py:9-18` `exited.value.code == 0`, `out == f"vultus {version('vultus')}\n"` | ✅ PASS |
| REP-06 | public repo `edududs/vultus`, `main` pushed | — | ⏭️ Out of scope for this verification (project master) |

**Status**: ✅ All 27 in-scope ACs covered and matched to the spec outcome. No spec-precision gaps.

---

## Edge Cases

- [x] `clip` of a box entirely outside the frame returns `None` and does not raise: `test_bounding_box.py:116-126` (right/below/left/above → `[None, None, None, None]`).
- [x] `iou` of boxes touching only at an edge is `0.0`: `test_bounding_box.py:83-91` (gap ≥ 0, including 0) and `:99-100` `BoundingBox(0,0,1,1).iou(BoundingBox(1,0,2,1)) == 0.0`.
- [x] A non-contiguous `Frame` image is accepted without a copy: `test_frame.py:63-70` `not view.flags.c_contiguous`, `frame.image is view`.
- [⏭️] `git push` failure: out of scope for this verification (project master).
- [x] Implicit dimension: `poe hooks` can be re-run safely. Verified by running it twice; the value stays `.githooks`.

---

## Gate Check

- **Gate command** (Build, tasks.md): `uv run poe check && uv run poe coverage`
- `uv run poe check`: **exit 0**. Format check passed (79 files), ruff passed, pyright reported 0 errors, pytest **159 passed, 0 failed, 0 skipped** (2.92 s).
- `uv run poe coverage`: **exit 0**. 159 passed, **TOTAL 99.72 %** (355 statements, 1 missed: `src/vultus/cli/app.py:25`, `del version`). Floor is 87 %.
- **Test count before feature**: 0 (no tests existed before `6cd8583`). **After**: 159. **Delta**: +159.
- **Skipped tests**: none. **Failures**: none.

---

## Discrimination Sensor

Scratch state: a throwaway `git worktree` at `HEAD` (`0ef2e4e`) with its own `uv sync`. Each mutant was applied alone, then the relevant test path was run with `pytest -x`, then the mutant was reverted. The worktree was removed afterwards. `git status --short` in the real repo was empty before this report was written.

| # | File:line | Mutation | Killed? (by) |
| - | --------- | -------- | ------------ |
| M1 | `src/vultus/shared/domain/geometry.py:13` | drop corner-ordering check `x1 < x2 and y1 < y2` | ✅ Killed, `test_clip_returns_the_part_inside_the_frame_or_none…` (8/8 Hypothesis seeds; see O2) |
| M2 | `geometry.py:13` | `area > 0` → `area >= 0` | ✅ Killed, `test_rejects_boxes_whose_area_is_not_a_finite_positive_float[corners0]` |
| M3 | `geometry.py:51` | iou empty-intersection `or` → `and` | ✅ Killed, `test_iou_is_symmetric_and_within_unit_interval` |
| M4 | `geometry.py:54` | drop iou clamp `min(1.0, …)` | ⚪ Equivalent mutant (survived; not a test weakness, see O1) |
| M5 | `geometry.py:61` | clip off-by-one `min(self.x2, width + 1)` | ✅ Killed, `test_clip_returns_the_part_inside…` |
| M6 | `src/vultus/shared/domain/frame.py:47` | Frame accepts `uint16` | ✅ Killed, `test_rejects_an_image_that_is_not_uint8…[pixels1]` |
| M7 | `frame.py:26` | index `< 0` → `< -1` | ✅ Killed, `test_rejects_a_negative_index` |
| M8 | `src/vultus/face/domain/prediction.py:40` | `.top` tie → latest wins | ✅ Killed, `test_prediction_of_normalised_scores_reads_top_as_argmax…` |
| M9 | `prediction.py:19` | sum tolerance 1e-3 → 1e-2 | ✅ Killed, `test_prediction_rejects_scores…[values0]` |
| M10 | `src/vultus/shared/domain/scene.py:47` | drop duplicate-`track_id` check | ✅ Killed, `test_scene_rejects_two_people_with_the_same_track_id` |
| M11 | `src/vultus/runtime/domain/stats.py:24` | fps guard `> 0` → `>= 0` | ✅ Killed, `test_fps_of_a_run_that_took_no_time_is_zero` |
| M12 | `src/vultus/tracking/domain/detection.py:28` | Track `track_id < 1` → `< 0` | ✅ Killed, `test_track_rejects_an_id_below_one` |
| M13 | `tests/test_architecture.py:113` | Any detector: attribute branch disabled | ✅ Killed, `test_any_guard_detects_every_spelling_of_typing_any` |
| M14 | `test_architecture.py:59` | runtime exception applied to every context/layer | ✅ Killed, `test_core_guard_detects_deliberate_violations` |
| M15 | `test_architecture.py:84` | adapter rule disabled | ✅ Killed, `test_adapter_guard_detects_cross_context_adapter_imports` |
| M16 | `test_architecture.py:24` | allow-list widened to `typer`, `cv2` | ✅ Killed, `test_core_guard_detects_deliberate_violations` |
| P1 | `tests/fakes.py:60` (static) | `RecordingEventSink.emit(analysis: Frame)` | ✅ Killed, pyright error at `test_port_conformance.py:88` |
| P2–P5 | arch E2E (see ARC table) | real vendor / cross-context / adapters / `Any` imports in `src/` | ✅ Killed, guard fails naming file and import |

**Sensor depth**: expanded (this is the foundation every lane builds on), with ≥5 mutants across all risky branches.
**Result**: 15/15 non-equivalent mutants killed, 1 equivalent, 0 real survivors, plus 5/5 static and E2E probes killed. ✅ PASS

---

## Code Quality

| Principle | Status |
| --------- | ------ |
| Minimum code / no scope creep | ✅ Only the accepted extra invariants were added. One defensive line is dead (O1) |
| Surgical changes | ✅ All files are within the T1–T7 `Where` lists |
| Matches patterns (design.md, BrazCar tooling) | ✅ |
| Spec-anchored outcome check | ✅ |
| Per-layer coverage expectation (tasks.md matrix) | ✅ Each domain invariant has accept and reject tests. Every arch rule has bad and good samples. Smoke covers the full loop and early `STOP` |
| Every test maps to an AC, edge case, or Done-when item | ✅ |
| Guidelines followed: `.specs/PROJECT.md` NFR-05, `STATE.md` AD-001..AD-012, `AGENTS.md` | ✅ No `Any`, no mocks, Hypothesis first, no vendor SDK outside `cli/` |

---

## Observations (non-blocking, no fix task required)

- **O1 — the iou clamp is dead code (M4 is equivalent).** IEEE rounding is monotone. That gives `iw ≤ min(wa, wb)` and `ih ≤ min(ha, hb)`, so `I ≤ min(A, B)`, so `fl(A+B) ≥ 2I`, so `fl(fl(A+B) − I) ≥ I`, so `I / union ≤ 1`. No test can kill M4, and a brute-force search of 3,000,000 adversarial near-identical box pairs found no IoU above 1. The clamp is one of the accepted extra invariants and costs nothing. It can stay as a belt-and-braces guard or be removed. Either way, it is not a gap.
- **O2 — KER-01 rejection tests do not cover the "both axes reversed" case directly.** With the ordering check removed (M1), `BoundingBox(10, 10, 0, 0)` is accepted, because the area is still positive, and all 9 `test_rejects_*` tests in `test_bounding_box.py` still pass. The KER-04 clip property kills M1 reliably (8 of 8 seeds), so the suite as a whole catches it. Hardening suggestion: add `BoundingBox(10, 10, 0, 0)` (x1 > x2 and y1 > y2) as an explicit rejection case to the KER-01 tests.
- **O3 — traceability bookkeeping.** `spec.md` still lists the requirement statuses as "Design / Pending", and the `tasks.md` Done-when boxes are unticked. The Verifier did not edit them because it was asked not to touch other specs. The project master should set FND, KER, PRT, ARC and REP-01..05 to ✅ Verified, and REP-06 after the push.

---

## Requirement Traceability Update (for the project master to apply)

| Requirement | Previous Status | New Status |
| ----------- | --------------- | ---------- |
| FND-01..06 | Pending | ✅ Verified |
| KER-01..08 | Pending | ✅ Verified |
| PRT-01..03 | Pending | ✅ Verified |
| ARC-01..05 | Pending | ✅ Verified |
| REP-01..05 | Pending | ✅ Verified |
| REP-06 | Pending | ⏭️ Project master (push) |

---

## Summary

**Overall**: ✅ Ready. M0 is verified, and the GitHub push is pending with the project master.

**Spec-anchored check**: 27/27 in-scope ACs matched the spec outcome, with 0 spec-precision gaps and 3/3 in-scope edge cases covered.
**Sensor**: 15/15 non-equivalent mutants killed, 1 equivalent (M4), 0 survivors, plus 5/5 static and E2E probes killed.
**Gate**: `poe check` exits 0 with 159 passed. `poe coverage` exits 0 at 99.72 % against an 87 % floor.

**Next steps**: The project master pushes `main` to `edududs/vultus` (REP-06) and updates the traceability statuses. Optionally, add the explicit both-axes-reversed rejection case from O2.

**Lessons**: none recorded. This was a clean PASS: no surviving non-equivalent mutant, no spec-precision gap, no failed AC.

---

## Post-verification (M0 master)

- **O2 addressed**: `tests/shared/test_bounding_box.py::test_rejects_corners_reversed_on_both_axes` added; the
  "drop the ordering check" mutant now fails it directly (checked in scratch state, reverted). Gate: 160 passed.
- **O1 kept**: the `iou` clamp stays as a documented guard (design: "result clamped to `[0, 1]`").
- **O3 addressed**: `spec.md` traceability and `tasks.md` status updated.
