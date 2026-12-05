# Vultus — rules for agents

Non-negotiable. Details live in `.specs/` — read them on demand, not up front.

## Where things are

- `.specs/PROJECT.md` — vision, requirements (FR/NFR), roadmap, architecture.
- `.specs/STATE.md` — active decisions `AD-NNN` (binding) and the current handoff.
- `.specs/features/<milestone>/` — `spec.md` (acceptance criteria), `design.md`, `tasks.md`, `validation.md`.

## Vocabulary

Vultus reads **expressions**, never feelings. Code, UI, docs and commits say "expression" — never
"emotion", "feeling" or "sentiment" (AD-001).

## Architecture (AD-003, enforced by `tests/test_architecture.py`)

- Contexts `shared, capture, tracking, face, learning, runtime, output`, each `domain/ · application/ · adapters/`.
- `domain` imports only the stdlib, `numpy`, its own domain and `shared.domain`; `application` adds its own
  application (ports are `typing.Protocol` in `application/ports.py`).
- `runtime.application` alone may import other contexts' `application.ports` and `domain`.
- Vendor SDKs (cv2, onnxruntime, mediapipe, mss, torch, typer…) only in `*/adapters/` and `cli/`. A pure
  library the core needs enters through one module listed in `LIBRARY_DOORS`.
- `cli/` is the composition root: wiring only, no `domain/` or `application/`.
- Hot-path value objects: `@dataclass(frozen=True, slots=True)`, validated in `__post_init__`; arrays are
  owned, not copied (AD-004, AD-012).

## Code quality

- No `Any` anywhere in `src/` (the guard fails). Use precise types, `object` or `unknown`-style narrowing.
- Tests: Hypothesis properties first, hand-written fakes in `tests/fakes.py`, no mocks; GPU/model/camera
  tests carry `@pytest.mark.heavy` (AD-010).
- Tooling: `uv`, `ruff` (`ALL`, every ignore commented), `pyright` strict, `poe` tasks.

## Workflow

- Once per clone: `uv sync && uv run poe hooks`.
- Gate for every change: `uv run poe check` (format check → lint → types → fast tests) must exit 0.
  `uv run poe fix` formats and fixes first; `uv run poe coverage` must stay ≥ 87 %.
- One task = one Conventional Commit. Never push — the project master pushes.
- Never commit datasets, trained weights (`*.onnx`, `*.pt`, `*.pth`), face crops or frames: `data/`,
  `models/`, `runs/`, `outputs/` are ignored (AD-002, NFR-04).
