# M1 — Milestone Master Brief (Capture & display) · lane A

You are the **milestone master for M1**. Project master: session `vultus-master` (`SendMessage`;
`ListAgents` if the name changed). The owner is asked only genuinely new, non-deducible questions.

## Read first (on demand, in this order)

1. `AGENTS.md` (rules) · 2. `.specs/PROJECT.md` (FR-01..03, FR-11, NFR-01/02/04/08) ·
3. `.specs/STATE.md` decisions (binding) · 4. `.specs/features/m0-foundation/design.md` (ports, types,
fakes — your contracts) · 5. this brief.

## Your job

Run tlc-spec-driven **Specify → Design → Tasks → Execute → Verifier** for M1, in this worktree
(branch `m1-capture`). You may spawn sub-agents. No user confirmation gates.

**Checkpoints** (message `vultus-master`, wait for the reply):
1. After `spec.md` + `design.md` + `tasks.md` — ≤10-line summary + deviations. Don't execute before `approved`.
2. After the Verifier PASSes — verdict, commit range, gate/coverage summary. **Don't push or merge**; I merge
   `m1-capture` into `main` and push. Lane B (M5) runs in parallel on `m5-training`: expect me to resolve
   conflicts in `pyproject.toml`, `uv.lock`, `cli/app.py` — keep your edits there minimal and additive.

## Scope (from PROJECT.md — conform)

- `FrameSource` adapters: **webcam** (`cv2.VideoCapture`, pick a Windows backend that opens fast — verify
  DSHOW vs MSMF), **video file**, **still image** (served once, then `None`; the window keeps showing it until
  the user quits), **screen** (`mss`, `--monitor N`, full monitor in M1; region capture is R2).
- **Screen-capture exclusion (FR-02, AD-006)**: our output window must be invisible to capture —
  `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE=0x11)` via `ctypes` on the OpenCV window's HWND.
  Verify the HWND lookup approach (e.g. `FindWindowW` by window title) actually works with a HighGUI
  window; Windows-only, graceful no-op elsewhere (NFR-08). This is the riskiest item — spike it early.
- `FrameSink` adapters: **live window** (annotated frame + FPS overlay; `q`/Esc/window close → `STOP`) and
  **video writer** (`--record PATH`). Drawing of `SceneAnalysis` boxes/IDs can be minimal now (M2/M3/M6 fill
  it in) but the renderer must already draw whatever `SceneAnalysis` contains.
- **Sequential `PipelineRunner`** (AD-007: sequential in MVP; always process the latest frame, no unbounded
  buffering — NFR-02).
- CLI: `vlts run --source webcam|video|image|screen [--path P] [--camera N] [--monitor N] [--record P]`
  with an `analyze` that returns an empty `SceneAnalysis` for now; `vlts doctor` (FR-11: Python, numpy/cv2
  versions, cameras openable, monitors, ONNX Runtime providers if installed else "not installed").
- Contract test suites (AD-010) for `FrameSource` and `FrameSink`: one contract class run against the fakes
  and the real adapters (video/image/screen-capable where deterministic; webcam → `heavy`).
- **Synthetic golden video** generated in-repo by a test helper (moving shapes), never a binary of people.
- Hardware adapters (webcam, screen, window) live under `*/adapters/hardware/` (coverage omit, M0 `.coveragerc`).

## Constraints

- Deps: `opencv-python` (one OpenCV variant only — M2 will exclude `opencv-contrib-python` coming from
  `rtmlib`), `mss`. Permissive only (AD-002).
- Carry-overs from M0: contract classes start here; `cli/app.py` `del version` line disappears with real commands.
- Keep tasks ≤ ~8 if possible; one Conventional Commit per task; gate `uv run poe check`.
