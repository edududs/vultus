# R6 — Milestone Master Brief (Re-identification: a person who leaves and comes back keeps their ID)

You are the **milestone master for R6**. Project master: session `vultus-master` (`SendMessage`;
`ListAgents` if the name changed). The owner is asked only genuinely new, non-deducible questions — route
any question or "please record a clip" request through me.

## Why (owner's live run, 2026-12-06: `runs/teste2.jsonl` in the main checkout, 297 s, 2 people)

- Owner left around 72 s and came back at 80 s: **ID 1 became ID 2**.
- In the last 25 s, with 3 people briefly, IDs **4–9** were born and died within seconds (fragmentation).
- ByteTrack forgets a lost track after `lost_seconds = 1.0` (`tracking/domain/bytetrack.py`) and has no
  appearance cue.

## Owner decision (AD-014, binding)

Memory **across runs**, but only on explicit opt-in: within one run the appearance memory lives in RAM; a
gallery file is written/read **only** with an explicit option (e.g. `--gallery PATH`), stores **embeddings
only — never crops or frames** — prints a notice when used, and there is a command to list/delete it. Without
the option nothing biometric touches the disk (NFR-04 amended).

## Read first (on demand)

1. `AGENTS.md` · 2. `.specs/STATE.md` (binding; AD-003, AD-005, AD-006, AD-012, AD-014) ·
3. `.specs/features/m3-tracking/design.md` (ByteTrack, IDs at confirmation, time-based) ·
4. `.specs/features/m4-face/design.md` (YuNet, per-person face) · 5. `.specs/LESSONS.md` · 6. this brief.

## Your job

tlc-spec-driven **Specify → Design → Tasks → Execute → Verifier** in worktree `../vultus-r6`
(branch `r6-reid`). Sub-agents allowed. **R3 (pose) runs in parallel** in `../vultus-r3`.

**Checkpoints** (message `vultus-master`, wait for the reply):
1. After `spec.md` + `design.md` + `tasks.md` — ≤10-line summary, deviations, model choice(s) (name,
   licence of weights **and** training data, SHA-256, measured ms/person), proposed AD amendments, and the
   **recording protocol** for the evaluation clips you need from the owner (I relay it). Don't execute
   before `approved`.
2. After the Verifier PASSes **and** the real clips ran — verdict, commit range, gates, ID metrics
   before/after (ID switches, fragmented IDs, correct re-entries, false merges between the two brothers)
   and FPS with 2 people at 720p. **Don't push or merge.** Commits: Conventional, **no AI trailer or mention**.

## Scope

- **Embedding**: your call with evidence. Clothing changes between days, so across runs a face embedding
  (e.g. OpenCV-zoo SFace via `cv2.FaceRecognizerSF`, pairs with YuNet's 5 keypoints) is the natural key;
  within a run a body-appearance embedding helps when the face is not visible. Two brothers look alike:
  **false merges are worse than a new ID** — threshold and gating must favour precision.
- **Within-run**: lost tracks keep a gallery entry for a configurable time; a new confirmed track that matches
  takes the old ID; also reduce fragmentation (re-link short-lived tracks).
- **Across runs (opt-in)**: gallery file schema-versioned; `vlts gallery list|delete` (or equivalent);
  optional human-chosen labels per identity if cheap (your call; justify).
- **Timeline/overlay**: if the meaning of `track_id` changes, that is a schema change (AD-012 (4)). **Shared
  with R3**: the first of R3/R6 to merge opens `vultus.events/2`; the second extends `/2` additively.
- Evaluation needs ground truth: a small recorded clip set (`vlts run --record`) with leave/return events,
  labelled by hand or by protocol. Never commit clips (NFR-04, AD-002).

## Facts

- Real models and data live in the **main checkout** (`D:\Projects\visao-computacional\vultus\models`,
  `...\data`, `...\runs`): point at them; don't copy them into the worktree. Before ever removing a worktree,
  check `git status --ignored`.
- Never commit weights, frames, crops or galleries. `vlts --help` must not import torch, onnxruntime, scipy or
  mediapipe (probe tests).
- Tasks ≤ ~8; one commit per task; gate `uv run poe check`; coverage ≥ 87 %.
