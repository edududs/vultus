# M6 — Milestone Master Brief (Expression in the pipeline + JSONL) · lane B · closes MVP v0.1.0

You are the **milestone master for M6**. Project master: session `vultus-master` (`SendMessage`;
`ListAgents` if the name changed). The owner is asked only genuinely new, non-deducible questions.

## Read first (on demand, in this order)

1. `AGENTS.md` · 2. `.specs/PROJECT.md` (FR-08, FR-09, NFR-01/03/04) · 3. `.specs/STATE.md` decisions (binding —
AD-001 vocabulary, AD-004, AD-005, AD-007 stage defaults + missing-model policy, AD-012 incl. (3) model card) ·
4. `.specs/features/m5-training/design.md` (model card = your preprocessing contract) ·
5. `.specs/features/m4-face/design.md` (`face_stage`, `with_faces`, `FaceObservation`) ·
6. `.specs/features/m2-person-detection/design.md` (`model_session`, missing/corrupt errors) ·
7. `.specs/LESSONS.md` (confirmed lessons are binding) · 8. this brief.

## Your job

tlc-spec-driven **Specify → Design → Tasks → Execute → Verifier** in worktree `../vultus-m6`
(branch `m6-expression`). Sub-agents allowed. No user confirmation gates. Lane A (**M3 tracking**) runs in
parallel on `m3-tracking` and swaps the provisional tracker for ByteTrack: **wiring into `vlts run` is your
last task** — do everything else first; I tell you when M3 is on `main`. Keep `cli/*` edits additive.

**Checkpoints** (message `vultus-master`, wait for the reply):
1. After `spec.md` + `design.md` + `tasks.md` — ≤10-line summary + deviations. Don't execute before `approved`.
2. After the Verifier PASSes — verdict, commit range, gate/coverage/heavy, per-frame expression latency.
   **Don't push or merge.** Commits: Conventional, **no AI trailer or mention**. Before ever removing a
   worktree, check `git status --ignored`.

## Scope

- **`ExpressionClassifier` adapter (FR-08, AD-005)**: the exported ONNX on ORT through
  `shared.adapters.onnx_runtime.model_session` (CUDA first). It obeys the **model card JSON** next to the ONNX
  (`models/expression/<name>.json`): crop policy (square, 1.25 × max side, replicate border, not aligned),
  grey BT.601, `INTER_AREA` to 48×48, 0..255 float32, **one batched call for all faces of a frame**; class
  order = `tuple(Expression)` (AD-012) — verify the card's class list and refuse a mismatch. The model is
  trained locally (not in the `models pull` catalogue): `--expression-model PATH` (default
  `models/expression/ferplus-cnn.onnx`); missing → one warning whose hint is `run: vlts train` and the stage is
  skipped; corrupt/mismatched card → exit 1 (AD-007 policy). A real trained model is in the main checkout
  (`D:\Projects\visao-computacional\vultus\models\expression\`) for heavy tests — point at it, don't retrain.
- **`ExpressionPrediction → ExpressionReading`** mapping (deferred from M0) where it belongs.
- **Temporal smoothing per track (FR-08)**: pure, property-tested, time-based (e.g. EMA with a half-life in
  seconds, robust to dropped frames — NFR-02); state keyed by `track_id`, dropped when the track disappears;
  works with any `Tracker` (fake now, ByteTrack after M3).
- **Display**: the renderer shows the expression label + confidence for each person with a face.
- **JSONL timeline (FR-09)**: an `EventSink` adapter, `vlts run --events PATH`; per frame / per track: timestamp,
  frame index, track id, person box, face box, expression, confidence. Schema documented and versioned; stdlib
  `json` is fine for writing (pydantic only if you need validation — AD-004). No images ever (NFR-04).
- Vocabulary: **expression**, never emotion/feeling (AD-001) — in code, CLI output, JSONL keys and docs.
- **MVP close-out**: a README "Usage" section showing the end-to-end flow (`models pull` → `dataset ferplus`
  → `train` → `run --events`), honest about limits (FER+ accuracy per class, CPU-only landmarks).
- Tests: contract suites for `ExpressionClassifier` and `EventSink` (fakes + real; real model under `heavy`);
  synthetic crops only in the repo.

## Constraints

- Tasks ≤ ~8; one commit per task; gate `uv run poe check`.
