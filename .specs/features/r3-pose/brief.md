# R3 — Milestone Master Brief (Body pose skeleton, 17 keypoints)

You are the **milestone master for R3**. Project master: session `vultus-master` (`SendMessage`;
`ListAgents` if the name changed). The owner is asked only genuinely new, non-deducible questions — route
any question or "please record a clip" request through me.

## Why

Roadmap R3 (`.specs/PROJECT.md`). After R4 the owner wants the skeleton drawn on each tracked person. AD-006
already names RTMPose as the later pose model.

## Read first (on demand)

1. `AGENTS.md` · 2. `.specs/STATE.md` (binding; AD-002, AD-003, AD-005, AD-006, AD-007, AD-012, AD-013) ·
3. `.specs/features/m2-person-detection/design.md` (own thin ORT adapter, OpenMMLab `end2end.onnx` zips,
`ModelAsset.archive_member`) · 4. `.specs/features/m6-expression/design.md` (per-person stage wiring, overlay,
JSONL) · 5. `.specs/LESSONS.md` (confirmed lessons are binding) · 6. this brief.

## Your job

tlc-spec-driven **Specify → Design → Tasks → Execute → Verifier** in worktree `../vultus-r3`
(branch `r3-pose`). Sub-agents allowed. **R6 (re-identification) runs in parallel** in `../vultus-r6`.

**Checkpoints** (message `vultus-master`, wait for the reply):
1. After `spec.md` + `design.md` + `tasks.md` — ≤10-line summary, deviations, model choice (name, size,
   licence, SHA-256, measured ms/person) and proposed AD amendments. Don't execute before `approved`.
2. After the Verifier PASSes **and** a real webcam/video check — verdict, commit range, gates, FPS with 1 and
   2 people at 720p (with and without `--pose`). **Don't push or merge.** Commits: Conventional, **no AI
   trailer or mention**.

## Scope

- **Pose stage**: top-down RTMPose (COCO 17 keypoints, body) on each tracked person's box, own thin ORT adapter
  (no `rtmlib`), model pinned as `ModelAsset` (`vlts models pull`), missing/corrupt policy as AD-007.
  Pick the variant by measured cost vs NFR-01 (floor 20 FPS, ≤3 people, 720p, RTX 4050); justify.
- **Opt-in or default?** Decide from the measured cost (AD-007 precedent: landmarks are opt-in). Flag `--pose/--no-pose`.
- **Overlay**: skeleton (limbs + joints) per person, keypoints under a confidence threshold not drawn; colour
  stays tied to the track as today.
- **Timeline**: each person gains `pose` (17 × [x, y, score], COCO order, frame pixels) in the JSONL. That is a
  key change → schema bump (AD-012 (4)). **Shared with R6**: the first of R3/R6 to merge opens
  `vultus.events/2`; the second extends `/2` additively before any release. Document the keys in the spec.
- **Small extra**: `--expression-model` also reads env `VLTS_EXPRESSION_MODEL` (the owner now runs the R4
  model `models/expression/r4-ft.onnx` every time).
- Tests: Hypothesis on pure parts (affine crop/decoding of SimCC or heatmap outputs, skeleton geometry),
  contract tests with a synthetic ONNX graph as in M2/M6, `heavy` tests on the real model.

## Facts

- Real models and data live in the **main checkout** (`D:\Projects\visao-computacional\vultus\models`):
  point at them (`--models-dir`, `VLTS_MODELS_DIR`); don't copy them into the worktree. Before ever removing a
  worktree, check `git status --ignored`.
- Never commit weights, frames or crops (AD-002, NFR-04). `vlts --help` must not import torch, onnxruntime,
  scipy or mediapipe (probe tests).
- Tasks ≤ ~8; one commit per task; gate `uv run poe check`; coverage ≥ 87 %.
