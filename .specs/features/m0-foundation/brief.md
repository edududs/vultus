# M0 — Milestone Master Brief

You are the **milestone master for M0 (Foundation)** of Vultus. The **project master** is the Claude
Code session named `vultus-master` (reach it with `SendMessage`; run `ListAgents` if the
name changed). The project owner (Eduardo) only wants genuinely new, non-deducible questions — route
everything else through the project master.

## Read first (in this order, nothing else up front)

1. `.specs/PROJECT.md` — vision, FR/NFR, roadmap, architecture rules.
2. `.specs/STATE.md` — active decisions AD-001..AD-011 (binding).
3. `.specs/features/m0-foundation/spec.md` — the confirmed M0 spec (source of truth for ACs).
4. This brief — project-master constraints below.

## Your job

Run tlc-spec-driven for M0: **Design → Tasks → Execute → Verifier**. You may spawn sub-agents
(workers, verifier). No user confirmation gates — the project master replaces them.

## Checkpoints with the project master (SendMessage, then wait for the reply)

1. **After `design.md` + `tasks.md` are written** — send a ≤10-line summary + paths. Do not execute
   before the project master answers `approved` (or applies changes).
2. **After the Verifier PASSes** — send verdict, commit range, `poe check` / `poe coverage` output
   summary. The project master reviews, creates the GitHub repo and pushes. **You do not push.**

Escalate earlier only if a decision would contradict an active AD or the spec.

## Constraints already decided by the project master (conform; don't re-litigate)

- **Reuse BrazCar tooling** (`D:\Projects\BrazCar\backend`): `ruff.toml`, `pyrightconfig.json`,
  `pytest.toml`, `poe_tasks.toml` (standalone file, poe reads it natively), `.githooks/pre-commit`,
  `tests/test_architecture.py` (AST import guard + self-test). Adapt: `target-version = "py313"`,
  `pythonVersion = "3.13"`, drop Django/async/Postgres bits, TC001–TC003 ignores not needed (no
  pydantic at runtime in M0). Coverage omit config in a separate `.coveragerc`.
- **Build**: `uv_build` backend, `requires-python = ">=3.13,<3.14"`; runtime deps in M0: `numpy`,
  `typer` only. Dev group: ruff, pyright, pytest, pytest-cov, hypothesis, poethepoet.
  `[project.scripts] vlts = "vultus.cli.app:main"`.
- **Shared kernel holds cross-context types** (contexts' domains may only import `shared` + own):
  `BoundingBox`, `Frame` (`eq=False`, image is `NDArray[np.uint8]` H×W×3 BGR), `Expression`
  (StrEnum, 7), `ExpressionReading(expression, confidence∈[0,1])`, and the per-frame result
  `SceneAnalysis(frame_index, timestamp, people: tuple[PersonObservation, ...])` with
  `PersonObservation(track_id ≥ 1, box, face: FaceObservation | None)` and
  `FaceObservation(box, expression: ExpressionReading | None)`. Optional-pair states are modelled as
  one optional value object, never two independent nullable fields.
- **Context domain types**: tracking → `Detection(box, score∈[0,1])`, `Track(track_id ≥ 1, box,
  score)`; face → `Face(box, score, keypoints: float32 (5,2))`, `FaceLandmarks(points: float32 (N,2)
  pixel coords)`, `ExpressionPrediction(scores: float32 (7,), sums to 1 ± 1e-3; .top, .confidence)`;
  learning → `LabelledSample(image: uint8 H×W or H×W×3, label: Expression)`.
- **Ports** (`application/ports.py`, `typing.Protocol`, docstring contract per method):
  - capture `FrameSource.read() -> Frame | None` (None = exhausted), `.close()`
  - output `FrameSink.show(frame, analysis) -> SinkSignal` (`CONTINUE`/`STOP`, enum in output
    domain), `.close()`; `EventSink.emit(analysis) -> None`, `.close()`
  - tracking `PersonDetector.detect(frame) -> Sequence[Detection]`;
    `Tracker.update(detections, timestamp) -> Sequence[Track]` (**added**: tracker must be swappable)
  - face `FaceDetector.detect(frame) -> Sequence[Face]`;
    `FaceLandmarker.landmarks(frame, face) -> FaceLandmarks | None`;
    `ExpressionClassifier.classify(frame, faces) -> Sequence[ExpressionPrediction]` (batch, same
    order/length; cropping/alignment is the adapter's job)
  - learning `LabelledDataset`: `__len__`, `__getitem__(int) -> LabelledSample`, `classes`
  - runtime `PipelineRunner.run(source, analyze: Callable[[Frame], SceneAnalysis], sinks) -> RunStats`
    (`RunStats(frames, duration_s)`, `.fps`)
- **Architecture-guard exceptions** (encode them in the test, with self-tests):
  - `runtime.application` may import other contexts' `application.ports` and `domain` (it is the
    orchestrating context). No other cross-context imports in core layers.
  - `cli/` is composition only: no `domain/` or `application/` packages inside it.
  - Vendor SDKs only under `*/adapters/`; `typing.Any` banned everywhere in `src/`.
  - Leave a `LIBRARY_DOORS` mechanism (empty in M0; `scipy` may enter via a door in M3).
- **Tasks**: keep ≤ 8, one atomic Conventional Commit each, gate `uv run poe check`. Suggested cut:
  T1 tooling + LICENSE + .gitignore + `vlts --version` (+ test, so pytest has something to run) ·
  T2 BoundingBox + errors (Hypothesis properties) · T3 Frame + Expression + scene types ·
  T4 context domain types · T5 all ports + `tests/fakes.py` (typed fakes) + smoke test ·
  T6 architecture guard · T7 AGENTS.md + CLAUDE.md (`@AGENTS.md`) + README ·
  (repo creation/push is the project master's).
- Commits: Conventional Commits, end each message with the attribution line from your session.
  Git identity is already configured globally.
