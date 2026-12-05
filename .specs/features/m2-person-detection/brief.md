# M2 — Milestone Master Brief (Person detection + models pull) · lane A

You are the **milestone master for M2**. Project master: session `vultus-master` (`SendMessage`;
`ListAgents` if the name changed). The owner is asked only genuinely new, non-deducible questions.

## Read first (on demand, in this order)

1. `AGENTS.md` · 2. `.specs/PROJECT.md` (FR-04, FR-10, NFR-01/03/06/07) · 3. `.specs/STATE.md` decisions
(binding — note AD-002 override, AD-005 CUDA 13, AD-012) · 4. `.specs/features/m1-capture/design.md` (how
`vlts run` composes `analyze`, the renderer) · 5. `.specs/LESSONS.md` (M1 candidates — apply them) · 6. this brief.

## Your job

tlc-spec-driven **Specify → Design → Tasks → Execute → Verifier** in worktree `../vultus-m2`
(branch `m2-person`). Sub-agents allowed. No user confirmation gates. Lane C (M4) runs in parallel on
`m4-face`; lane B (M5) may merge into `main` meanwhile — I resolve `pyproject.toml`/`uv.lock`/`cli/*` conflicts,
keep your edits there additive.

**Checkpoints** (message `vultus-master`, wait for the reply):
1. After `spec.md` + `design.md` + `tasks.md` — ≤10-line summary + deviations + spike results. Don't execute
   before `approved`.
2. After the Verifier PASSes — verdict, commit range, gate/coverage/heavy, measured detector latency.
   **Don't push or merge.** Commits: Conventional, **no AI trailer or mention**.

## Scope

- **`vlts models pull [NAME…]` + `vlts models list` (FR-10)** — deliver this **first task first** and tell me
  when it is committed (lane C needs it; I may merge it early). Contract already on `main`:
  `vultus.shared.domain.ModelAsset(name, url, sha256, filename, license)`, `path_in(models_dir)`.
  Adapters declare their `ModelAsset`s; the catalogue is assembled in the `cli/` composition root.
  Download over https, verify SHA-256, atomic write (temp + rename), skip when present and valid, clear error on
  mismatch; models dir defaults to `models/` (gitignored), overridable. A missing model makes the adapter fail
  with a hint: `run: vlts models pull <name>`.
- **`PersonDetector` adapter (FR-04, AD-006)**: RTMDet/YOLOX ONNX (Apache-2.0, OpenMMLab URLs pinned by
  SHA-256) on ONNX Runtime **CUDA EP with CPU fallback**. Spike first: `rtmlib` (its `onnxruntime` /
  `opencv-contrib-python` pins are already neutralised by the `[tool.uv] override-dependencies` on `main`)
  **vs** a thin own adapter (letterbox + ORT session + NMS + rescale, pure numpy, tested) on the same ONNX —
  pick the one with less glue and full typing; report why.
- **ORT GPU**: promote `onnxruntime-gpu` to a runtime dependency (M5 has it in the `train` extra — keep the
  same version). CUDA 13 runtime/cuDNN come from NVIDIA pip wheels: verify which extras/`preload_dlls()` make
  `CUDAExecutionProvider` really active on this machine and that `vlts doctor` shows it.
- **Track IDs before M3**: `PersonObservation` needs `track_id ≥ 1`. Provide a provisional `Tracker` adapter
  (e.g. per-frame sequential IDs, clearly documented as replaced in M3) so boxes render now.
- Wire into `vlts run` (detector on by default once models exist; a flag to disable is your call).
- **Performance**: measure detector latency at 720p on the RTX 4050 (warm, median of N) and report it;
  detect-every-N / FP16 only if it is far over budget (R1 owns optimisation).
- Tests: contract suite for `PersonDetector` (fake + real adapter under `heavy`); pure pre/post-processing
  property-tested; no images of real people in the repo (synthetic frames → "no detections" etc.; real people
  only in heavy/manual webcam checks).

## Constraints

- Permissive only (AD-002); never commit weights. Tasks ≤ ~8; one commit per task; gate `uv run poe check`.
