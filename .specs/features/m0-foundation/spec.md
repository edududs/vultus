# M0 — Foundation Specification

## Problem Statement

Every later milestone (and the parallel sub-agent lanes A/B/C) needs the same ground: a working
quality gate, the shared domain kernel, the **ports (contracts)** each lane implements against, and
an architecture test that keeps lanes from leaking vendor SDKs into the core. Without M0 locked,
parallel lanes would invent incompatible types.

## Goals

- [ ] `uv run poe check` passes on a clean checkout and is the single gate every task uses.
- [ ] Shared kernel value objects exist with property-tested invariants.
- [ ] Every MVP port is declared as a `Protocol`, with a hand-written fake per port that pyright accepts.
- [ ] Architecture test rejects vendor imports outside `adapters/`.
- [ ] Public GitHub repo `edududs/vultus` exists with M0 pushed.

## Out of Scope

| Feature | Reason |
| ------- | ------ |
| Any vendor runtime dependency (cv2, onnxruntime, mediapipe, mss, torch) | Arrive with the milestone that needs them |
| `vlts doctor` | Moved to M1 — nothing to probe before cv2/onnxruntime exist |
| Real adapters | M1+ |
| CI | AD-009 |

---

## Assumptions & Open Questions

| Assumption / decision | Chosen default | Rationale | Confirmed? |
| --------------------- | -------------- | --------- | ---------- |
| Bounding-box coordinate system | Pixel floats, `x1 < x2`, `y1 < y2`, origin top-left, finite | Matches detector outputs; strict inequality makes empty boxes unrepresentable | n |
| Degenerate detector boxes | Adapters filter them; domain constructor raises | Fail fast at the boundary (AD-004) | n |
| Frame image format | `uint8` array `H×W×3`, BGR (OpenCV convention) | Every capture backend can produce it cheaply | n |
| Timestamp | Seconds as `float`, monotonic, ≥ 0, relative to source start | Simple, works for video and live | n |
| Expression classes | `angry, disgust, fear, happy, sad, surprise, neutral` | FER2013's 7; FER+ `contempt` mapping decided in M5 | n |
| LICENSE holder | `edududs` (GitHub handle) | Avoids putting a full name in a public file | n |
| Hook content | pre-commit runs `poe lint` (fast) only; full `poe check` is the task gate | Mirrors BrazCar; keeps commits fast | n |

**Open questions:** none.

---

## User Stories

### P1: Quality gate ⭐ MVP

**User Story**: As the builder (human or agent), I want one command that proves a change is clean so that every task has the same definition of done.

**Acceptance Criteria**:

1. WHEN `uv run poe check` runs on the committed tree THEN it SHALL run, in order, `ruff format --check`, `ruff check`, `pyright`, `pytest -m "not heavy"` and exit 0.
2. WHEN any of those steps fails THEN `poe check` SHALL exit non-zero.
3. WHEN `uv run poe fix` runs THEN it SHALL run `ruff format`, `ruff check --fix`, then `pyright`.
4. WHEN `uv run poe coverage` runs with line coverage of `src/vultus` (excluding `*/adapters/hardware/*`) below 87 % THEN it SHALL exit non-zero.
5. WHEN `uv run poe hooks` runs THEN git `core.hooksPath` SHALL be `.githooks` and `.githooks/pre-commit` SHALL run `uv run poe lint`.
6. ruff SHALL use `select = ["ALL"]`, `line-length = 110`, every ignore commented; pyright SHALL be `strict`.

**Independent Test**: fresh clone → `uv sync` → `uv run poe check` exits 0.

### P1: Shared kernel ⭐ MVP

**User Story**: As a lane implementer, I want validated core value objects so that all contexts speak the same types.

**Acceptance Criteria**:

1. WHEN a `BoundingBox(x1, y1, x2, y2)` is built with `x1 >= x2` or `y1 >= y2` or any non-finite value THEN it SHALL raise `InvalidBoundingBoxError` (a `VultusError`).
2. WHEN `a.iou(b)` is computed THEN it SHALL equal `b.iou(a)`, lie in `[0, 1]`, be `1.0` for `a.iou(a)`, and be `0.0` for non-overlapping boxes.
3. WHEN `box.area` is read THEN it SHALL equal `(x2 - x1) * (y2 - y1)` and be `> 0`.
4. WHEN `box.clip(width, height)` is called THEN it SHALL return a box fully inside `[0, width] × [0, height]`, or `None` when the intersection is empty.
5. WHEN `box.center` is read THEN it SHALL return `((x1 + x2) / 2, (y1 + y2) / 2)`.
6. WHEN a `Frame(index, timestamp, image)` is built with `index < 0`, a negative or non-finite `timestamp`, or an image that is not a `uint8` array of shape `H×W×3` with `H, W ≥ 1` THEN it SHALL raise `InvalidFrameError`.
7. WHEN `frame.width` / `frame.height` are read THEN they SHALL equal the image's `W` / `H`.
8. `Expression` SHALL be a `StrEnum` with exactly the 7 members listed in Assumptions.

**Independent Test**: `pytest tests/shared` — Hypothesis properties over generated boxes/frames.

### P1: Ports (contracts) ⭐ MVP

**User Story**: As the orchestrator, I want every MVP port declared up front so that lanes A/B/C build in parallel against fixed contracts.

**Acceptance Criteria**:

1. The 10 ports `FrameSource`, `FrameSink`, `EventSink`, `PersonDetector`, `Tracker`, `FaceDetector`, `FaceLandmarker`, `ExpressionClassifier`, `PipelineRunner`, `LabelledDataset` SHALL exist as `typing.Protocol` in their context's `application/ports.py`, each method with a docstring stating its contract.
2. WHEN pyright checks `tests/fakes.py` THEN one hand-written fake per port SHALL type-check as an implementation of that port (assigned to a variable annotated with the Protocol).
3. Domain types referenced by ports SHALL exist — shared: `BoundingBox`, `Frame`, `Expression`, `ExpressionReading`, `FaceObservation`, `PersonObservation`, `SceneAnalysis` (per-frame result consumed by `EventSink`; replaces the earlier `TrackEvent`); tracking: `Detection`, `Track`; face: `Face`, `FaceLandmarks`, `ExpressionPrediction`; learning: `LabelledSample`; output: `SinkSignal`; runtime: `RunStats` — with validated invariants (exact fields fixed in design.md).

**Independent Test**: `uv run pyright` passes with the fakes module; a smoke test feeds fakes through a trivial loop.

### P1: Architecture guard ⭐ MVP

**User Story**: As the owner, I want the layer rules enforced mechanically so that no sub-agent leaks a vendor SDK into the core.

**Acceptance Criteria**:

1. WHEN any module under `*/domain/` or `*/application/` imports a module outside stdlib, `numpy`, `vultus.*` domain/application THEN `tests/test_architecture.py` SHALL fail naming the file and import.
2. WHEN a module under a context's `domain/` imports another context's `application/` or `adapters/` THEN the test SHALL fail.
3. WHEN a module outside `vultus/cli/` imports any `*/adapters/*` module of another context THEN the test SHALL fail.
4. WHEN the checker is run against a synthetic bad source string (self-test) THEN it SHALL report the violation (the checker cannot silently pass).
5. WHEN `typing.Any` is imported anywhere in `src/` THEN the test SHALL fail.

**Independent Test**: `pytest tests/test_architecture.py`.

### P1: Repository & agent instructions ⭐ MVP

**User Story**: As a visitor or a fresh agent, I want the repo self-explanatory so that I can run it and follow the rules.

**Acceptance Criteria**:

1. `LICENSE` SHALL be MIT, holder `edududs`, year 2026.
2. `.gitignore` SHALL exclude `data/`, `models/`, `runs/`, `outputs/`, `*.onnx`, `*.pt`, `*.pth`, `.venv/`, caches.
3. `AGENTS.md` SHALL state the non-negotiable rules (layers, no `Any`, gate, commits, expression-not-emotion, no weights/datasets in git, where specs/decisions live); `CLAUDE.md` SHALL contain only `@AGENTS.md`.
4. `README.md` SHALL state what Vultus is, the "expression, not feeling" principle, status (pre-MVP), and dev setup (`uv sync`, `uv run poe check`).
5. WHEN `vlts --version` runs THEN it SHALL print `vultus <version>` and exit 0 (Typer entry point `vlts`).
6. WHEN M0 is complete THEN public repo `edududs/vultus` SHALL exist and `main` SHALL be pushed.

**Independent Test**: `uv run vlts --version`; `gh repo view edududs/vultus`.

---

## Edge Cases

- WHEN `clip` receives a box entirely outside the frame THEN it SHALL return `None` (not raise).
- WHEN `iou` is computed for boxes touching only at an edge THEN it SHALL be `0.0`.
- WHEN a `Frame` image is a non-contiguous view THEN it SHALL still be accepted (no copy forced).
- WHEN `git push` fails THEN M0 SHALL report the failure and leave the local commits intact.

Implicit dimensions: input validation → KER-01/06; failure states → push failure edge case;
idempotency → `poe hooks` re-runnable (sets the same value); auth/rate limits, data lifecycle,
state transitions → N/A (no I/O or stateful entities in M0); concurrency → N/A (immutable value
objects only); observability → N/A until M1 (logging config arrives with the first adapter);
external-dependency failure → GitHub push only.

---

## Requirement Traceability

| Requirement ID | Story | Phase | Status |
| -------------- | ----- | ----- | ------ |
| FND-01..06 | P1: Quality gate | T1 | Verified |
| KER-01..08 | P1: Shared kernel | T2, T3 | Verified |
| PRT-01..03 | P1: Ports | T4, T5 | Verified |
| ARC-01..05 | P1: Architecture guard | T6 | Verified |
| REP-01..06 | P1: Repository | T1, T7 (REP-06: project master) | Verified (REP-06 pending push) |

(IDs map 1:1 to the numbered acceptance criteria of each story.)

**Coverage:** 28 total, 27 mapped to tasks and verified (`validation.md`); REP-06 owned by the project master.

---

## Success Criteria

- [ ] Fresh clone → `uv sync && uv run poe check` → exit 0.
- [ ] `uv run poe coverage` ≥ 87 %.
- [ ] `gh repo view edududs/vultus` shows a public repo with the M0 commits.
