# R4 — Milestone Master Brief (Own expression data: collect, crop/alignment, calibration, fine-tune)

You are the **milestone master for R4**. Project master: session `vultus-master` (`SendMessage`;
`ListAgents` if the name changed). The owner is asked only genuinely new, non-deducible questions —
**but R4 needs the owner in front of the webcam**: route every "please record now" request through me.

## Why (owner's live run of v0.1.0, see STATE Handoff)

Happy is read well; the other expressions need exaggerated faces and "sad" is hard to reproduce. Live readings
were neutral 62 % / happy 26 % / surprise, angry, sad 3–5 % / fear, disgust never. FER+ test accuracy is 0.874
but the live domain (webcam, lighting, this face, our crop) differs.

## Read first (on demand)

1. `AGENTS.md` · 2. `.specs/STATE.md` (binding; AD-002, AD-005, AD-007, AD-008, AD-012) ·
3. `.specs/features/m5-training/design.md` (trainer, folder dataset, model card) ·
4. `.specs/features/m6-expression/design.md` (classifier adapter: crop, refuses `aligned=true`, smoothing) ·
5. `.specs/LESSONS.md` (confirmed lessons are binding) · 6. this brief.

## Your job

tlc-spec-driven **Specify → Design → Tasks → Execute → Verifier** in worktree `../vultus-r4`
(branch `r4-expression`). Sub-agents allowed. No other lane runs.

**Checkpoints** (message `vultus-master`, wait for the reply):
1. After `spec.md` + `design.md` + `tasks.md` — ≤10-line summary + deviations + the **recording protocol** you
   will ask the owner to follow (how many takes, seconds per expression, lighting/position variety, total
   minutes). Don't execute before `approved`.
2. **Recording request** — when `vlts collect` is committed and works, message me the exact command(s) for the
   owner; I relay them and tell you when the data exists. Keep building the rest meanwhile.
3. After the Verifier PASSes **and** the real experiments ran — verdict, commit range, gates, and the
   **before/after table** below. **Don't push or merge.** Commits: Conventional, **no AI trailer or mention**.

## Scope

- **`vlts collect` (guided)**: prompts each of the 7 expressions in turn (on-screen cue + countdown), captures
  faces via YuNet from the webcam, samples sparsely (avoid near-duplicate frames), and stores per face a crop
  with a **generous margin** plus a sidecar with the YuNet box and 5 keypoints relative to it — so any crop
  policy/alignment can be re-applied offline. Sessions/takes are recorded as such. Writes **only** where told
  (NFR-04: its purpose is writing face crops); the owner's output path is in the **main checkout**
  (`D:\Projects\visao-computacional\vultus\data\collect`) so removing the worktree can't delete it.
- **Splits by take, never by frame** (consecutive frames are near-identical → leakage). Hold out at least one
  whole take as the owner test set.
- **Crop/alignment study**: evaluate the *current* model on the owner test set under a small grid (crop scale
  e.g. 1.0–1.5; unaligned vs eye-line rotation from YuNet keypoints). Pick by balanced accuracy. If alignment
  wins, implement it in the M6 classifier adapter (lift the `aligned=true` refusal) and in training preprocessing.
- **Calibration**: per-class bias on log-probabilities (and/or temperature) fitted on a validation split, stored
  in the **model card** (additive field; bump the card schema if the meaning changes — AD-012) and applied by the
  classifier adapter, so "neutral" stops swallowing subtle expressions.
- **Fine-tune**: no PyTorch checkpoint is kept from M5 (only ONNX) — retrain on FER+ train + the owner's train
  takes (oversampled/weighted), or add checkpoint saving and fine-tune; your call, justify it. Seeded (NFR-07).
- **Smoothing half-life** (0.5 s) may be retuned only if the owner takes show it delays real changes — evidence.
- **Before/after table** (owner test take(s) and FER+ test): baseline v0.1.0 model + v0.1.0 crop → best crop →
  + calibration → fine-tuned. Balanced accuracy + per-class recall. Guardrail: FER+ test accuracy drops ≤ 2 pp,
  or say so honestly.

## Facts

- Real models and FER+ data live in the **main checkout** (`D:\Projects\visao-computacional\vultus\models`,
  `...\data`): point at them (`VLTS_MODELS_DIR`, `--path`); don't copy them into the worktree. Before ever
  removing a worktree, check `git status --ignored`.
- Never commit images, crops, `.npz`, weights (AD-002, NFR-04). `vlts --help` must not import torch,
  onnxruntime, scipy or mediapipe (probe tests).
- Tasks ≤ ~8; one commit per task; gate `uv run poe check`.
