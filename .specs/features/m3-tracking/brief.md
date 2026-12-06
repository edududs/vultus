# M3 — Milestone Master Brief (Tracking) · lane A

You are the **milestone master for M3**. Project master: session `vultus-master` (`SendMessage`;
`ListAgents` if the name changed). The owner is asked only genuinely new, non-deducible questions.

## Read first (on demand, in this order)

1. `AGENTS.md` · 2. `.specs/PROJECT.md` (FR-05, NFR-01/02/07) · 3. `.specs/STATE.md` decisions (binding —
AD-003 guard + `LIBRARY_DOORS`, AD-004, AD-006, AD-007) · 4. `.specs/features/m2-person-detection/design.md`
(detector, `PersonAnalysis`, provisional tracker) · 5. `.specs/LESSONS.md` (confirmed lessons are binding;
read the candidates too) · 6. this brief.

## Your job

tlc-spec-driven **Specify → Design → Tasks → Execute → Verifier** in worktree `../vultus-m3`
(branch `m3-tracking`). Sub-agents allowed. No user confirmation gates. Lane C (M4) is finishing its
`vlts run` wiring on `m4-face` in parallel and will merge first or right after you — keep `cli/run.py` edits
small (swap the tracker, nothing else) and I resolve conflicts.

**Checkpoints** (message `vultus-master`, wait for the reply):
1. After `spec.md` + `design.md` + `tasks.md` — ≤10-line summary + deviations. Don't execute before `approved`.
2. After the Verifier PASSes — verdict, commit range, gate/coverage/heavy, tracker latency.
   **Don't push or merge.** Commits: Conventional, **no AI trailer or mention**. Before ever removing a
   worktree, check `git status --ignored` (ignored `data/`/`models/` are deleted with it).

## Scope

- **Own ByteTrack (FR-05, AD-006)** implementing the `Tracker` port (`update(detections, timestamp)`;
  confirmed tracks only; an ID is never reused):
  - Kalman filter, constant velocity — pure numpy in `tracking/domain`, property-tested (predict grows
    covariance, update shrinks it, a static target converges).
  - Two-stage association: high-score detections first, then low-score ones against the remaining tracks
    (ByteTrack's key idea); IoU cost; **Hungarian** via `scipy.optimize.linear_sum_assignment` admitted through
    one named module in `LIBRARY_DOORS` (scipy is BSD; first use of the door — update the guard's self-test).
  - Lifecycle: tentative → confirmed (after N hits) → lost (kept for a **time-based** buffer, since frames
    can be dropped — NFR-02) → removed. Thresholds are a frozen config with ByteTrack's published defaults
    unless measurement says otherwise.
- **Low-score detections**: ByteTrack needs them, but the YOLOX adapter drops scores < 0.5
  (`DEFAULT_SCORE_THRESHOLD`). Lower the detector threshold for the tracked path (e.g. 0.1) and let the tracker
  split high/low; boxes drawn are tracks, so low-score noise does not reach the screen unconfirmed.
- **Delete the provisional tracker** (`tracking/adapters/provisional.py`, `tracking/domain/provisional.py`)
  and their tests; `vlts run` uses the ByteTracker.
- Run the Tracker **contract suite** against the fake and the real ByteTracker.
- Scenario tests on synthetic detection sequences (no images): crossing people keep IDs, a brief occlusion
  keeps the ID, a long absence gets a new ID, a detection jitter does not spawn tracks.
- **Performance**: tracker update < 1 ms for ≤ 20 detections (warm median) — report it.

## Constraints

- `tracking/domain` stays numpy + stdlib; scipy only through its door. Tasks ≤ ~8; one commit per task;
  gate `uv run poe check`.
