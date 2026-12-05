# M5 — Milestone Master Brief (Expression training) · lane B

You are the **milestone master for M5**. Project master: session `vultus-master` (`SendMessage`;
`ListAgents` if the name changed). The owner is asked only genuinely new, non-deducible questions.

## Read first (on demand, in this order)

1. `AGENTS.md` · 2. `.specs/PROJECT.md` (FR-07, NFR-03/06/07) · 3. `.specs/STATE.md` decisions — especially
AD-002, AD-005, AD-008, AD-012 · 4. `.specs/features/m0-foundation/design.md` (`LabelledSample`,
`LabelledDataset`, `Expression`, `ExpressionPrediction`) · 5. this brief.

## Your job

Run tlc-spec-driven **Specify → Design → Tasks → Execute → Verifier** for M5, in this worktree
(branch `m5-training`). You may spawn sub-agents. No user confirmation gates.

**Checkpoints** (message `vultus-master`, wait for the reply):
1. After `spec.md` + `design.md` + `tasks.md` — ≤10-line summary + deviations. Don't execute before `approved`.
2. After the Verifier PASSes **and** a real training run finished — verdict, commit range, gate/coverage,
   and the test-set metrics. **Don't push or merge**; I merge `m5-training` and push. Lane A (M1) runs in
   parallel on `m1-capture`: keep edits to `pyproject.toml`, `uv.lock`, `cli/app.py` minimal and additive.

## Scope

- **Dataset (AD-008)**: FER2013 images from HF `AutumnQiu/fer2013` + Microsoft **FER+** labels
  (`microsoft/FERPlus`, `fer2013new.csv`, MIT). **Verify first** that the mirror's row order/split lines up
  with FER+ (FER+ rows follow the original `fer2013.csv` order: Training / PublicTest / PrivateTest); if it
  doesn't, fall back to the Kaggle CSV and say so at checkpoint 1. Label policy: FER+ majority vote over the 7
  classes; drop `contempt`, `unknown`, `NF` rows (document counts). Downloads land in `data/` (ignored);
  nothing is redistributed.
- A generic **image-folder dataset** (`<root>/<expression>/*.png`) implementing `LabelledDataset`, so R4's
  `collect` output trains with the same code (the "train your own" path is a first-class feature).
- **Training (AD-005)**: PyTorch only inside `learning/adapters`. Small CNN for 48×48 grayscale sized for a
  6 GB RTX 4050; seeded (NFR-07); augmentation as you see fit; class imbalance handled (disgust is rare).
  Target to beat: **≥ 80 % accuracy on the FER+ test split** (majority labels) — report it honestly if not met.
- **Evaluation**: accuracy, per-class precision/recall, confusion matrix (pure numpy in the domain — testable).
- **Export**: ONNX (`models/expression/<name>.onnx`, ignored) **plus a model card JSON next to it** that is
  the preprocessing contract M6 will obey: input shape, channel/colour, normalisation, class order
  (= `tuple(Expression)`, AD-012), expected face-crop policy (margin around the face box, alignment or not).
  Verify the exported ONNX gives the same top-1 as PyTorch on a sample batch (onnxruntime CPU is fine here).
- CLI: `vlts train …`, `vlts evaluate …` (exact flags are yours).
- Contract test suite for `LabelledDataset` (fake + image-folder adapter). Heavy marker for anything needing
  the real dataset, GPU or torch.

## Constraints / verified facts

- Torch is **not** a runtime dependency: put it in an optional extra (e.g. `train`) with a uv index for CUDA
  wheels. PyPI check (2026-12-05): torch 2.14.1 has Windows cp313 wheels for **cu126** and **cu130**. Prefer
  **cu126** unless you find that `onnxruntime-gpu` 1.32 targets CUDA 13 — torch and ORT should share one CUDA
  major so their DLLs don't clash (M2 will rely on ORT GPU).
- Never commit datasets, weights, `*.onnx`, `*.pt` (AD-002). Keep tasks ≤ ~8 if possible; one Conventional
  Commit per task; gate `uv run poe check`.
