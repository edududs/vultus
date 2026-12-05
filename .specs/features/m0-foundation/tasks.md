# M0 — Foundation Tasks

## Execution Protocol (MANDATORY -- do not skip)

Implement these tasks with the `tlc-spec-driven` skill: **activate it by name and follow its Execute flow and Critical Rules.** Do not search for skill files by filesystem path. The skill is the source of truth for the full flow (per-task cycle, sub-agent delegation, adequacy review, Verifier, discrimination sensor).

**If the skill cannot be activated, STOP and tell the user — do not proceed without it.**

---

**Design**: `.specs/features/m0-foundation/design.md`
**Status**: Done — Verifier PASS (`validation.md`)

7 tasks → one batch → executed inline by the M0 master; fresh Verifier sub-agent after T7.

**Results**: T1 `6cd8583` · T2 `92cf2d3` · T3 `a6312d8` · T4 `b7c8977` · T5 `0fd0d87` · T6 `7328469` · T7 `a69e9a6`.
Follow-ups: `0ef2e4e` asserts PRT-01 at runtime (every port a documented Protocol; also loads the learning/runtime
ports modules, which were imported only under `TYPE_CHECKING`); after the Verifier, a direct test for boxes reversed
on both axes (Verifier O2). Deviation from the plan: `.gitattributes` (`eol=lf`) added in T1 so the hook script
keeps LF on Windows checkouts; shared `application/`/`adapters/` packages created in T4 instead of T5.
Planning artefacts (`.specs/**`) are committed first as `docs(specs): …` (not a task).

---

## Test Coverage Matrix

> Guidelines found: `.specs/PROJECT.md` (NFR-05: coverage ≥ 87 %, pyright strict, no `Any`), `.specs/STATE.md`
> AD-010 (Hypothesis first, hand-written fakes, no mocks, `heavy` marker), spec ACs. No tests exist yet;
> style follows BrazCar `backend/tests`.

| Code Layer | Required Test Type | Coverage Expectation | Location Pattern | Run Command |
| ---------- | ------------------ | -------------------- | ---------------- | ----------- |
| `shared/domain` value objects | unit (Hypothesis properties + examples) | 1:1 to KER-01..08; every invariant branch; every listed edge case (clip outside → `None`, edge-touch IoU 0, non-contiguous frame) | `tests/shared/test_*.py` | `uv run pytest tests/shared` |
| context `domain` types | unit (Hypothesis + examples) | every invariant accept/reject branch; `.top` tie rule, `.confidence`, `.fps` | `tests/<ctx>/test_domain.py` | `uv run pytest tests/<ctx>` |
| `application/ports.py` | static (pyright) + unit (conformance & smoke via fakes) | every port has a fake assigned to its Protocol type; smoke covers the full loop and early `STOP` | `tests/test_port_conformance.py`, `tests/test_smoke.py`, `tests/fakes.py` | `uv run poe check` |
| architecture rules | unit (AST + self-tests) | every rule has ≥ 1 detected bad sample and ≥ 1 accepted good sample | `tests/test_architecture.py` | `uv run pytest tests/test_architecture.py` |
| `cli` | unit (Typer `CliRunner`) | `--version` output + exit code | `tests/test_cli.py` | `uv run pytest tests/test_cli.py` |
| tooling / config / docs | none | gate only | — | `uv run poe check` |

## Gate Check Commands

| Gate Level | When to Use | Command |
| ---------- | ----------- | ------- |
| Quick | while iterating on a task | `uv run pytest <path>` |
| Full | **every task before commit** (spec: single gate) | `uv run poe check` |
| Build | after T7 (milestone close) | `uv run poe check && uv run poe coverage` |

---

## Execution Plan

### Phase 1: Tooling

```
T1
```

### Phase 2: Domain

```
T1 → T2 → T3 → T4
```

### Phase 3: Contracts & guard

```
T4 → T5 → T6
```

### Phase 4: Docs

```
T6 → T7
```

---

## Task Breakdown

### T1: Tooling, package skeleton and `vlts --version`

**What**: Quality gate + project metadata + Typer entry point.
**Where**: `pyproject.toml`, `uv.lock`, `ruff.toml`, `pyrightconfig.json`, `pytest.toml`, `.coveragerc`, `poe_tasks.toml`, `.githooks/pre-commit` (+x), `.gitignore`, `LICENSE`, `src/vultus/{__init__,py.typed}`, `src/vultus/cli/{__init__,app}.py`, `tests/{__init__,test_cli}.py`
**Depends on**: None
**Reuses**: BrazCar `ruff.toml`, `pyrightconfig.json`, `pytest.toml`, `poe_tasks.toml`, `.githooks/pre-commit` (adapted per design)
**Requirement**: FND-01..06, REP-01, REP-02, REP-05

**Tools**: MCP NONE · Skill `codex-engenharia`

**Done when**:

- [x] `uv sync` installs numpy, typer + dev group on Python 3.13; `authors` = `edududs`, no email
- [x] `uv run poe check` runs format-check → ruff → pyright → pytest and exits 0
- [x] `uv run vlts --version` prints `vultus 0.1.0`, exit 0; `test_cli.py` asserts it
- [x] `uv run poe hooks` sets `core.hooksPath=.githooks`; hook runs `uv run poe lint`; committed `100755`
- [x] `uv run poe coverage` runs with `--cov-fail-under=87`; `.coveragerc` omits `*/adapters/hardware/*`
- [x] Test count: 1+ pass

**Tests**: unit · **Gate**: full
**Commit**: `chore: bootstrap tooling, license and vlts --version`

---

### T2: `BoundingBox` + error hierarchy

**What**: `VultusError`, `InvalidValueError`, `InvalidBoundingBoxError`, `InvalidFrameError`; `BoundingBox` with `width/height/area/center/iou/clip`.
**Where**: `src/vultus/shared/{__init__,domain/__init__,domain/errors,domain/geometry}.py`, `tests/shared/{__init__,test_bounding_box}.py`
**Depends on**: T1
**Reuses**: —
**Requirement**: KER-01..05

**Tools**: MCP NONE · Skill `codex-engenharia`

**Done when**:

- [x] Properties (Hypothesis, `|v| ≤ 1e6`): invalid ordering / non-finite → `InvalidBoundingBoxError` (is a `VultusError`); `iou` symmetric, in `[0,1]`, `a.iou(a) == 1.0`, disjoint and edge-touching → `0.0`; `area == (x2-x1)*(y2-y1) > 0`; `center` formula; `clip` result inside `[0,w]×[0,h]` or `None`, fully outside → `None`
- [x] Example tests: underflowing area rejected; `clip` with non-positive / non-finite size raises
- [x] `uv run poe check` exits 0

**Tests**: unit · **Gate**: full
**Commit**: `feat(shared): add BoundingBox and domain error hierarchy`

---

### T3: `Frame`, `Expression`, `ExpressionReading`, scene types

**What**: `Frame`, `Expression` (StrEnum, 7, FER2013 order), `ExpressionReading`, `FaceObservation`, `PersonObservation`, `SceneAnalysis`.
**Where**: `src/vultus/shared/domain/{frame,expression,scene,__init__}.py`, `tests/shared/{test_frame,test_scene}.py`
**Depends on**: T2
**Reuses**: T2 errors + `BoundingBox`
**Requirement**: KER-06..08

**Tools**: MCP NONE · Skill `codex-engenharia`

**Done when**:

- [x] `Frame`: Hypothesis valid frames accepted with `width/height == W/H`; each rejection branch (negative index, negative/NaN/inf timestamp, wrong dtype, wrong ndim, channels ≠ 3, H or W = 0, non-ndarray) → `InvalidFrameError`; non-contiguous view accepted and not copied (`frame.image is view`)
- [x] `Expression` has exactly the 7 members, in order, lower-case values
- [x] `ExpressionReading` confidence out of `[0,1]`/non-finite rejected; `PersonObservation.track_id < 1` rejected; `SceneAnalysis` negative index / bad timestamp / duplicate `track_id` rejected
- [x] `uv run poe check` exits 0

**Tests**: unit · **Gate**: full
**Commit**: `feat(shared): add Frame, Expression and scene analysis types`

---

### T4: Context domain types

**What**: `Detection`, `Track` (tracking); `Face`, `FaceLandmarks`, `ExpressionPrediction` (face); `LabelledSample` (learning); `SinkSignal` (output); `RunStats` (runtime); each context gets `domain/ application/ adapters/` packages.
**Where**: `src/vultus/{tracking,face,learning,output,runtime,capture}/**/__init__.py`, `tracking/domain/detection.py`, `face/domain/{face,prediction}.py`, `learning/domain/sample.py`, `output/domain/signal.py`, `runtime/domain/stats.py`, `tests/{tracking,face,learning,output,runtime}/test_domain.py`
**Depends on**: T3
**Reuses**: shared errors / `BoundingBox` / `Expression`
**Requirement**: PRT-03

**Tools**: MCP NONE · Skill `codex-engenharia`

**Done when**:

- [x] Every invariant in design § Context domain types has an accept and a reject test
- [x] `ExpressionPrediction.top` = argmax with earliest-wins ties; `.confidence == float(max)`; sum tolerance `1e-3` boundary tested
- [x] `RunStats.fps` = `frames / duration_s`, `0.0` at zero duration
- [x] `uv run poe check` exits 0

**Tests**: unit · **Gate**: full
**Commit**: `feat(domain): add tracking, face, learning, output and runtime domain types`

---

### T5: Ports, typed fakes, conformance and smoke test

**What**: The 10 Protocols with docstring contracts; one fake per port; conformance + smoke tests.
**Where**: `src/vultus/{capture,output,tracking,face,learning,runtime}/application/ports.py`, `src/vultus/shared/{application,adapters}/__init__.py`, `tests/fakes.py`, `tests/test_port_conformance.py`, `tests/test_smoke.py`
**Depends on**: T4
**Reuses**: T2–T4 types
**Requirement**: PRT-01, PRT-02

**Tools**: MCP NONE · Skill `codex-engenharia`

**Done when**:

- [x] Every port in design § Ports exists as `typing.Protocol`, every method documented with its contract
- [x] Each fake is assigned to a Protocol-annotated variable; pyright strict passes
- [x] Smoke: N frames flow source → analyze → runner → sinks; sinks see N analyses in order; `stop_after=k` ends at k; `RunStats.frames` matches
- [x] `uv run poe check` exits 0

**Tests**: unit (+ pyright as static assertion) · **Gate**: full
**Commit**: `feat(ports): declare all MVP ports with typed fakes`

---

### T6: Architecture guard

**What**: AST import guard with layout checks, `LIBRARY_DOORS`, `Any` ban and self-tests.
**Where**: `tests/test_architecture.py`
**Depends on**: T5
**Reuses**: BrazCar `backend/tests/test_architecture.py`
**Requirement**: ARC-01..05

**Tools**: MCP NONE · Skill `codex-engenharia`

**Done when**:

- [x] Every rule in design § Architecture guard is enforced and passes on the current tree
- [x] Self-tests: vendor import in domain/application/non-adapter module, other context's application/adapters from domain, cross-context adapters import, `from typing import Any`, `typing.Any` attribute — all reported; runtime exception, own-layer, shared, numpy and a door-listed import accepted
- [x] Failure messages name file and import
- [x] `uv run poe check` exits 0

**Tests**: unit · **Gate**: full
**Commit**: `test(arch): enforce layer, vendor and Any rules`

---

### T7: AGENTS.md, CLAUDE.md, README

**What**: Agent rules, `@AGENTS.md` pointer, public README.
**Where**: `AGENTS.md`, `CLAUDE.md`, `README.md`
**Depends on**: T6
**Reuses**: PROJECT.md, STATE.md wording
**Requirement**: REP-03, REP-04

**Tools**: MCP NONE · Skill NONE

**Done when**:

- [x] AGENTS.md covers every item of REP-03; CLAUDE.md is exactly `@AGENTS.md`
- [x] README covers every item of REP-04; no "emotion/feeling/sentiment" except in the principle statement
- [x] `uv run poe check && uv run poe coverage` exit 0 (coverage ≥ 87 %)

**Tests**: none · **Gate**: build
**Commit**: `docs: add AGENTS.md, CLAUDE.md and README`

REP-06 (GitHub repo + push) belongs to the project master.

---

## Phase Execution Map

```
Phase 1 → Phase 2 → Phase 3 → Phase 4
T1 ──→ T2 ──→ T3 ──→ T4 ──→ T5 ──→ T6 ──→ T7
```

---

## Task Granularity Check

| Task | Scope | Status |
| ---- | ----- | ------ |
| T1 | tooling configs + 1-command CLI (one concern: the gate) | ⚠️ cohesive (brief cut) |
| T2 | 1 value object + its errors | ✅ |
| T3 | shared kernel types around `Frame` | ⚠️ cohesive (brief cut) |
| T4 | small domain types across 5 contexts | ⚠️ cohesive (brief cut) |
| T5 | ports + their fakes (co-located tests) | ⚠️ cohesive (brief cut) |
| T6 | 1 test module | ✅ |
| T7 | 3 doc files | ✅ |

## Diagram-Definition Cross-Check

| Task | Depends On (body) | Diagram | Status |
| ---- | ----------------- | ------- | ------ |
| T1 | None | — | ✅ |
| T2 | T1 | T1 → T2 | ✅ |
| T3 | T2 | T2 → T3 | ✅ |
| T4 | T3 | T3 → T4 | ✅ |
| T5 | T4 | T4 → T5 | ✅ |
| T6 | T5 | T5 → T6 | ✅ |
| T7 | T6 | T6 → T7 | ✅ |

## Test Co-location Validation

| Task | Layer | Matrix Requires | Task Says | Status |
| ---- | ----- | --------------- | --------- | ------ |
| T1 | cli + tooling | unit | unit | ✅ |
| T2 | shared/domain | unit | unit | ✅ |
| T3 | shared/domain | unit | unit | ✅ |
| T4 | context domain | unit | unit | ✅ |
| T5 | ports | static + unit | unit + pyright | ✅ |
| T6 | architecture | unit | unit | ✅ |
| T7 | docs | none | none | ✅ |

## Requirement Coverage

FND-01..06 → T1 · KER-01..05 → T2 · KER-06..08 → T3 · PRT-03 → T4 · PRT-01..02 → T5 · ARC-01..05 → T6 ·
REP-01, 02, 05 → T1 · REP-03, 04 → T7 · REP-06 → project master. **27/28 mapped** (+1 owned by project master).
