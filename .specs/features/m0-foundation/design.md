# M0 — Foundation Design

**Spec**: `.specs/features/m0-foundation/spec.md` · **Brief**: `brief.md` (project-master constraints, binding)
**Status**: Approved (project master, 2026-12-05)

Conforms to AD-001..AD-012. No AD is superseded. The two cross-milestone conventions marked **AD-012** in
Tech Decisions were recorded by the project master.

---

## Architecture Overview

```mermaid
graph LR
  subgraph shared[shared.domain]
    BB[BoundingBox] --- FR[Frame] --- EX[Expression / ExpressionReading] --- SC[SceneAnalysis]
  end
  CAP[capture.application.ports<br/>FrameSource] --> shared
  TRK[tracking.domain + ports<br/>Detection, Track / PersonDetector, Tracker] --> shared
  FACE[face.domain + ports<br/>Face, FaceLandmarks, ExpressionPrediction /<br/>FaceDetector, FaceLandmarker, ExpressionClassifier] --> shared
  LRN[learning.domain + ports<br/>LabelledSample / LabelledDataset] --> shared
  OUT[output.domain + ports<br/>SinkSignal / FrameSink, EventSink] --> shared
  RUN[runtime.domain + ports<br/>RunStats / PipelineRunner] --> shared
  RUN -. exception: ports + domain .-> CAP & OUT
  CLI[cli.app — composition root<br/>vlts --version] --> RUN
```

Every context is `domain/ · application/ · adapters/` (adapters empty in M0, but present so the
architecture guard is never vacuous). `cli/` holds only `app.py` (composition, no core packages).

```
src/vultus/
├── __init__.py            __version__ = importlib.metadata.version("vultus"); stdlib only
├── py.typed
├── shared/   domain/{errors,geometry,frame,expression,scene}.py · application/ · adapters/
├── capture/  domain/ · application/ports.py · adapters/
├── tracking/ domain/detection.py · application/ports.py · adapters/
├── face/     domain/{face,prediction}.py · application/ports.py · adapters/
├── learning/ domain/sample.py · application/ports.py · adapters/
├── runtime/  domain/stats.py · application/ports.py · adapters/
├── output/   domain/signal.py · application/ports.py · adapters/
└── cli/      __init__.py · app.py
tests/
├── __init__.py · fakes.py · test_cli.py · test_architecture.py · test_smoke.py · test_port_conformance.py
├── shared/   test_bounding_box.py · test_frame.py · test_scene.py
└── {tracking,face,learning,runtime,output}/test_domain.py
```

Each `domain/__init__.py` re-exports its public types (`from vultus.shared.domain import BoundingBox`);
`application/ports.py` is imported by module path.

---

## Code Reuse Analysis

| Component | Source | How to use |
| --------- | ------ | ---------- |
| `ruff.toml` | `D:\Projects\BrazCar\backend\ruff.toml` | Copy; `target-version = "py313"`; drop TC001–TC003 and Django/ninja per-file ignores; keep `D, CPY, COM812, ISC001, FIX002` with comments (CPY reason → "MIT LICENSE covers the repo; no per-file headers"). `tests/**` keeps `S101, PLR2004`. Any further ignore must be per-file and commented. |
| `pyrightconfig.json` | BrazCar | `include: ["src","tests"]`, strict, `pythonVersion: "3.13"`, venv `.venv`. |
| `pytest.toml` | BrazCar | Keep `minversion 9.0`, `testpaths`, `pythonpath ["."]`, `--strict-markers --strict-config`; markers: `heavy` only. Drop asyncio/Django. |
| `poe_tasks.toml` | BrazCar | Keep `format, lint, types, test, coverage, fix, check, hooks`; drop migrations/postgres/golden/openapi/serve/heavy-gate tasks. `coverage` = `pytest -m "not heavy" --cov=vultus --cov-report=term-missing:skip-covered --cov-fail-under=87`. |
| `.githooks/pre-commit` | `D:\Projects\BrazCar\.githooks\pre-commit` | Simplify to `#!/bin/sh` + `set -e` + `uv run poe lint` (single-package repo, no path filter). Committed with the executable bit (`git add --chmod=+x`). |
| `tests/test_architecture.py` | BrazCar `backend/tests/test_architecture.py` | Same AST approach (`ast.walk` + `importlib.util.resolve_name`, `sys.stdlib_module_names`), same `LIBRARY_DOORS` mechanism, same self-test style; rules adapted below. |
| `.coveragerc` | new | `[run] omit = */adapters/hardware/*`; `[report] exclude_also = ["^\s*\.\.\.$", "if TYPE_CHECKING:"]` (Protocol method bodies never execute). |

Existing repo files: `pyproject.toml` (uv init stub — rewritten), `.gitignore` (extended),
`.python-version` (3.13, kept), `README.md` (empty — written in T7), `src/vultus/__init__.py` (hello stub — replaced).

---

## Components

### Tooling (T1)

- **pyproject.toml**: `name="vultus"`, `version="0.1.0"`, description, `readme`, `license = "MIT"`,
  `license-files = ["LICENSE"]`, `authors = [{ name = "edududs" }]` (**no full name / email** — the stub
  carries both; spec chose the handle to keep personal data out of public files), `requires-python =
  ">=3.13,<3.14"`, `dependencies = ["numpy", "typer"]`, `[project.scripts] vlts = "vultus.cli.app:main"`,
  `[dependency-groups] dev = [ruff, pyright, pytest, pytest-cov, hypothesis, poethepoet]` (via `uv add`,
  lower bounds as uv writes them), build `uv_build>=0.11.19,<0.12`. `uv.lock` committed.
- **LICENSE**: MIT, `Copyright (c) 2026 edududs`.
- **.gitignore**: existing + `data/ models/ runs/ outputs/ *.onnx *.pt *.pth .venv/ .pytest_cache/
  .ruff_cache/ .hypothesis/ .coverage htmlcov/`.

### CLI (T1) — `src/vultus/cli/app.py`

- Typer app with an eager `--version` callback printing `vultus {__version__}` and exiting 0 (REP-05).
  `main() -> None` runs the app. Typer options declared with `Annotated[...]` (no B008). Bool-flag lint
  rules (FBT001/FBT002), if triggered, get a commented per-file ignore for `src/vultus/cli/**`.

### Shared kernel (T2, T3) — `vultus.shared.domain`

All hot-path types: `@dataclass(frozen=True, slots=True)`, validated in `__post_init__` (AD-004).
Types holding an ndarray use `eq=False` (identity equality; `==` on arrays is ambiguous).

| Type | Fields | Invariants (raise on violation) |
| ---- | ------ | ------------------------------- |
| `VultusError(Exception)` | — | root of all Vultus errors |
| `InvalidValueError(VultusError, ValueError)` | — | any domain invariant violation |
| `InvalidBoundingBoxError(InvalidValueError)` | — | KER-01 |
| `InvalidFrameError(InvalidValueError)` | — | KER-06 |
| `BoundingBox` | `x1, y1, x2, y2: float` | all finite; `x1 < x2`, `y1 < y2`; additionally `area` must be a finite float `> 0` (rejects overflow/underflow so KER-03 `area > 0` holds for every representable box) → `InvalidBoundingBoxError` |
| | `.width`, `.height`, `.area`, `.center -> tuple[float, float]` | KER-03, KER-05 |
| | `.iou(other) -> float` | `inter / (a.area + b.area - inter)`, intersection empty or edge-only → `0.0`; result clamped to `[0, 1]` (KER-02) |
| | `.clip(width: float, height: float) -> BoundingBox \| None` | intersection with `[0,w]×[0,h]`; `None` when empty or degenerate (edge case: fully outside → `None`, never raises); `width`/`height` not finite or `≤ 0` → `InvalidValueError` (fail fast) |
| `Frame` (`eq=False`) | `index: int`, `timestamp: float`, `image: NDArray[np.uint8]` | `index ≥ 0`; `timestamp` finite `≥ 0`; `image` is `np.ndarray`, `dtype == uint8`, `ndim == 3`, `shape[2] == 3`, `H, W ≥ 1` → `InvalidFrameError`. Non-contiguous views accepted, never copied. `.width`/`.height` (KER-07) |
| `Expression(StrEnum)` | `ANGRY="angry", DISGUST, FEAR, HAPPY, SAD, SURPRISE, NEUTRAL` | exactly 7, **declaration order = FER2013 index order = score index** (KER-08) |
| `ExpressionReading` | `expression: Expression`, `confidence: float` | `confidence` finite in `[0, 1]` |
| `FaceObservation` | `box: BoundingBox`, `expression: ExpressionReading \| None` | — |
| `PersonObservation` | `track_id: int`, `box: BoundingBox`, `face: FaceObservation \| None` | `track_id ≥ 1` |
| `SceneAnalysis` | `frame_index: int`, `timestamp: float`, `people: tuple[PersonObservation, ...]` | `frame_index ≥ 0`; `timestamp` finite `≥ 0`; `track_id`s unique within the scene |

Optional pairs are one optional value object (`face: FaceObservation | None`), never two nullable fields.

### Context domain types (T4)

| Context | Type | Fields | Invariants |
| ------- | ---- | ------ | ---------- |
| tracking | `Detection` | `box: BoundingBox`, `score: float` | score finite in `[0,1]` |
| tracking | `Track` | `track_id: int`, `box`, `score: float` | `track_id ≥ 1`; score finite in `[0,1]` |
| face | `Face` (`eq=False`) | `box`, `score: float`, `keypoints: NDArray[np.float32]` | score in `[0,1]`; keypoints `float32`, shape `(5, 2)`, all finite (pixel coords: eyes R/L, nose, mouth R/L) |
| face | `FaceLandmarks` (`eq=False`) | `points: NDArray[np.float32]` | `float32`, shape `(N, 2)`, `N ≥ 1`, all finite (pixel coords) |
| face | `ExpressionPrediction` (`eq=False`) | `scores: NDArray[np.float32]` | `float32`, shape `(7,)`, each finite in `[0,1]`, `|sum − 1| ≤ 1e-3`; `scores[i]` ↔ `tuple(Expression)[i]` |
| | | `.top -> Expression` | argmax; ties → earliest in declaration order |
| | | `.confidence -> float` | `float(scores.max())` |
| learning | `LabelledSample` (`eq=False`) | `image: NDArray[np.uint8]`, `label: Expression` | `uint8`; shape `H×W` or `H×W×3`, `H, W ≥ 1` |
| output | `SinkSignal(Enum)` | `CONTINUE`, `STOP` | — |
| runtime | `RunStats` | `frames: int`, `duration_s: float` | `frames ≥ 0`; `duration_s` finite `≥ 0`; `.fps` = `frames / duration_s`, `0.0` when `duration_s == 0` |

All violations raise `InvalidValueError` (from `shared`). Shared validation helpers (e.g. `require_unit_interval`,
`require_finite_non_negative`) live in `vultus.shared.domain` only if used by ≥ 2 types (Rule of Three applies
to anything beyond that).

> Spec PRT-03 lists `TrackEvent`; the brief replaced it with the per-frame `SceneAnalysis` consumed by
> `EventSink.emit`. Design follows the brief — no `TrackEvent` type. (Flagged to the project master.)

### Ports (T5) — `<context>/application/ports.py`, `typing.Protocol`, docstring contract per method

| Context | Port | Methods & contract |
| ------- | ---- | ------------------ |
| capture | `FrameSource` | `read() -> Frame \| None` — next frame; `None` = exhausted, and every later call returns `None`; `index` strictly increasing, `timestamp` non-decreasing. `close() -> None` — releases the device/file; idempotent. |
| output | `FrameSink` | `show(frame, analysis: SceneAnalysis) -> SinkSignal` — render/record one frame; `STOP` = the user asked to stop (e.g. window closed). `close()` idempotent. |
| output | `EventSink` | `emit(analysis: SceneAnalysis) -> None` — record one frame's analysis; `close()` flushes, idempotent. |
| tracking | `PersonDetector` | `detect(frame) -> Sequence[Detection]` — every person, boxes clipped to the frame; empty when none. |
| tracking | `Tracker` | `update(detections, timestamp: float) -> Sequence[Track]` — confirmed tracks after this step; a person keeps its `track_id` while tracked; ids never reused within one tracker. |
| face | `FaceDetector` | `detect(frame) -> Sequence[Face]` — every face, empty when none. |
| face | `FaceLandmarker` | `landmarks(frame, face) -> FaceLandmarks \| None` — `None` when no fit. |
| face | `ExpressionClassifier` | `classify(frame, faces: Sequence[Face]) -> Sequence[ExpressionPrediction]` — same length and order as `faces`; empty in → empty out; crop/alignment is the adapter's job. |
| learning | `LabelledDataset` | `__len__() -> int`; `__getitem__(index: int) -> LabelledSample` (`IndexError` outside `[0, len)`); `classes -> tuple[Expression, ...]` (property). |
| runtime | `PipelineRunner` | `run(source, analyze: Callable[[Frame], SceneAnalysis], *, frame_sinks: Sequence[FrameSink] = (), event_sinks: Sequence[EventSink] = ()) -> RunStats` — reads until `source` is exhausted or any frame sink returns `STOP`; every sink receives every analysed frame in order; **does not close** source/sinks (the composition root that opened them closes them). |

`PipelineRunner.run` splits the brief's `sinks` into two keyword-only sequences because the two sink
kinds have different methods (`show` vs `emit`); a single mixed sequence would need runtime type
dispatch on Protocols.

### Fakes & smoke (T5) — `tests/fakes.py`

One hand-written, fully typed fake per port (no mocks, AD-010): `ListFrameSource`, `RecordingFrameSink`
(optional `stop_after`), `RecordingEventSink`, `ScriptedPersonDetector`, `SequentialTracker`
(ids `1..n` per update order), `ScriptedFaceDetector`, `FixedFaceLandmarker`, `ConstantExpressionClassifier`,
`InMemoryLabelledDataset`, `SequentialPipelineRunner`. `tests/test_port_conformance.py` assigns each to a
variable annotated with its Protocol (pyright is the assertion, PRT-02) and checks basic port contracts
on the fake. `tests/test_smoke.py` wires source → detector → tracker → face → classifier → `SceneAnalysis`
→ runner → sinks and asserts the sinks saw every frame in order (and `STOP` ends the run early).
Contract test classes (AD-010) run against fakes **and** real adapters, so each port's contract suite is
written by the milestone that brings its first real adapter (M1+), reusing these fakes.

### Architecture guard (T6) — `tests/test_architecture.py`

`ROOT = "vultus"`, `CONTEXTS = (shared, capture, tracking, face, learning, runtime, output)`,
`LIBRARY_DOORS: dict[str, set[str]] = {}` (scipy may enter via a door in M3).

| Rule | Check | AC |
| ---- | ----- | -- |
| Core imports | modules under `<ctx>/domain` may import stdlib, `numpy`, own `domain`, `shared.domain`; under `<ctx>/application` additionally own `application` and `shared.application` | ARC-01, ARC-02 |
| Runtime exception | `runtime.application` may also import `<other>.application.ports` and `<other>.domain` | brief |
| Non-adapter modules | every module outside `*/adapters/` and outside `cli/` (incl. `vultus/__init__.py`, context `__init__`s) imports only stdlib, `numpy`, `vultus.*` → vendor SDKs only in adapters/cli | ARC-01, brief |
| Cross-context adapters | an import of `vultus.<ctx>.adapters…` from a module outside `vultus.cli` and outside `<ctx>` fails | ARC-03 |
| No `Any` | `from typing import Any`, `from typing_extensions import Any`, `typing.Any` / `typing_extensions.Any` attribute anywhere in `src/` fails | ARC-05 |
| Layout | every context has `domain/`, `application/`, `adapters/` (guard never vacuous); `cli/` has no `domain/`/`application/` package | brief |
| Self-tests | synthetic bad sources for every rule are reported; allowed sources (incl. runtime exception and a door) pass | ARC-04 |

Failures name the file and the offending import (ARC-01).

### Repository docs (T7)

- `AGENTS.md`: non-negotiable rules — layers & import rules (guard), no `Any`, gate `uv run poe check`,
  one Conventional Commit per task, no push (project master), "expression, never emotion/feeling",
  no weights/datasets/face images in git (NFR-04/06), where specs/decisions live (`.specs/`), toolchain (uv,
  ruff, pyright, poe), `uv run poe hooks` once per clone.
- `CLAUDE.md`: exactly `@AGENTS.md`.
- `README.md`: what Vultus is, *Imago animi vultus est*, the principle, status pre-MVP, dev setup, license.

---

## Error Handling Strategy

| Scenario | Handling | Impact |
| -------- | -------- | ------ |
| Invalid value object input | raise the specific `InvalidValueError` subclass in `__post_init__` with the offending value in the message | adapters must filter/convert at the boundary (fail fast) |
| `clip` fully outside / degenerate | return `None` | caller drops the box |
| `clip` with invalid frame size | raise `InvalidValueError` | programming error surfaces immediately |
| `LabelledDataset` index out of range | `IndexError` (sequence protocol) | `for` iteration works |
| `git push` failure | n/a in M0 (project master pushes) | — |

---

## Risks & Concerns

| Concern | Location | Impact | Mitigation |
| ------- | -------- | ------ | ---------- |
| Personal data in a public file | `pyproject.toml:6-8` (`authors` full name + email) | leaks name/email on push | T1 rewrites `authors` to `edududs`, no email |
| Float overflow/underflow in `area`/`iou` | `BoundingBox` | `area == 0` or `inf`, `iou` NaN | constructor rejects non-finite/zero area; `iou` clamped; Hypothesis strategies use realistic pixel bounds (`|v| ≤ 1e6`) |
| Arrays inside frozen dataclasses stay mutable | `Frame`, `Face`, `FaceLandmarks`, `ExpressionPrediction`, `LabelledSample` | silent mutation after validation | documented ownership convention (AD-012); no copy, no `setflags` (would break adapter buffer reuse, NFR-03) |
| Protocol bodies count as missed lines | `*/application/ports.py` | coverage drop | `.coveragerc` `exclude_also` for bare `...` |
| `poe` discovering `poe_tasks.toml` without `[tool.poe]` | repo root | gate not runnable | proven by BrazCar setup; T1 verifies `uv run poe check` runs |
| Hook executable bit on Windows | `.githooks/pre-commit` | hook silently skipped on Unix clones | `git add --chmod=+x` |

---

## Tech Decisions

| Decision | Choice | Rationale |
| -------- | ------ | --------- |
| Error hierarchy | `VultusError` → `InvalidValueError(…, ValueError)` → box/frame subclasses | one catch point; still a `ValueError` for idiomatic callers |
| `PipelineRunner.run` sinks | two keyword-only sequences `frame_sinks`, `event_sinks` | different methods per kind; no runtime Protocol dispatch |
| Resource lifecycle | runner never closes; the opener (composition root) closes (`contextlib.closing`) | single owner of each resource |
| **AD-012** Array ownership | value objects take ownership of passed arrays without copying; callers must not mutate them afterwards | AD-004 / NFR-03 (no per-frame copies); `setflags` would mutate the caller's buffer |
| **AD-012** Expression index order | `tuple(Expression)` order (FER2013 order) is the canonical class index for scores, datasets and exported models | M5 and M6 must agree without a mapping table |
| Fakes location | `tests/fakes.py` (brief) rather than `tests/fakes/` (spec PRT-02 wording) | single module suffices for 10 small fakes |
| Contract test suites | written with the first real adapter of each port (M1+) | AD-010 contract classes need a real adapter to be meaningful |
| Version source | `pyproject.toml` only; `__version__` via `importlib.metadata` | single source of truth |
