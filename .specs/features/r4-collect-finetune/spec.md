# R4 — Own expression data: collect, crop/alignment, calibration, fine-tune · Specification

**Milestone**: R4 · **Requirements**: FR-07, FR-08 (quality), NFR-04, NFR-07 · **Brief**: `brief.md` + the owner's
condition-tag requirement (relayed by the project master, 2026-12-06)

## Problem Statement

v0.1.0 reads "happy" well on the owner's webcam but "neutral" swallows everything else (live: neutral 62 %,
happy 26 %, surprise/angry/sad 3–5 %, fear/disgust never), although FER+ test accuracy is 0.874. The live
domain (webcam, light, glasses, distance, this face, our crop) differs from FER+, and nothing measures it.
R4 records labelled faces of the owner under varied, tagged conditions, measures the current model on them,
and improves it in three steps — crop/alignment, calibration, fine-tune — each measured per condition.

## Goals

- [ ] `vlts collect` records one guided **take** (7 expressions, on-screen cue + countdown) with free-form
      condition tags; takes accumulate safely across sessions and days; `vlts collect list` shows what is missing.
- [ ] A deterministic, seeded split **by take** whose test set covers every main condition.
- [ ] A before/after table on the owner test takes and FER+ test — baseline → best crop → + calibration →
      fine-tuned → fine-tuned + recalibrated — with balanced accuracy, per-class recall, T and b of each
      calibrated row, and a per-condition breakdown.
- [ ] Owner-test balanced accuracy improves over baseline; FER+ test accuracy drops ≤ 2 pp (0.8738 → ≥ 0.8538),
      or the table says honestly that it did not.

## Out of Scope

| Feature | Reason |
| ------- | ------ |
| Retuning the 0.5 s smoothing half-life | Brief: only with evidence of delay. Takes are sampled sparsely and skip the transitions, so they carry no such evidence; kept at 0.5 s and said so in the report. |
| Colour or landmark-based (MediaPipe) models | The 48×48 grey CNN stays; only its crop, calibration and data change. |
| Multi-person collection | A take is the owner alone; with several faces the largest is kept. |
| Keeping a PyTorch checkpoint / warm-start fine-tuning | Design decision: retrain on FER+ + owner takes (seeded); see Assumptions. |
| Committing any crop, take, `.npz` or weight | AD-002, NFR-04. |
| A GUI for labelling or deleting faces | The owner deletes a bad take folder by hand; `list` re-reads the root. |

---

## Assumptions & Open Questions

| Assumption / decision | Chosen default | Rationale | Confirmed? |
| --------------------- | -------------- | --------- | ---------- |
| Command shape | `vlts collect` records a take; `vlts collect list` summarises the root | Owner's wording | y (owner) |
| Guided plan | `get-ready` 5 s, then per expression in `tuple(Expression)` order: cue 3 s (nothing kept) + capture 10 s | ~1.5 min per take; cue lets the owner change face before capture | n (checkpoint 1) |
| Face kept per frame | The largest YuNet face only; none → nothing kept that frame | Owner alone; a passer-by is never labelled | y (design) |
| Sparse sampling | Keep a face only if ≥ 0.25 s after the last kept face of the take **and** its 16×16 grey thumbnail differs from the last kept one by a mean absolute ≥ 2.0 grey levels | Consecutive frames are near-identical; both settings are options and recorded in the take | n (checkpoint 1) |
| Stored crop | Square, side `2.5 × max(w, h)` of the YuNet box, centred on it, replicate border, downscaled (area) to ≤ 256 px, lossless PNG, BGR | Generous: any crop scale ≤ 1.5 with any eye-line rotation fits inside (1.5·√2 < 2.5) | y (design) |
| Sidecar | One JSON per face: label, YuNet box + 5 keypoints in **stored-crop pixels**, the stored square in frame pixels, frame box, face size in frame pixels, score, frame index, seconds since capture start | Any crop/alignment can be re-applied offline; "far" is measurable | y (owner) |
| Take id | Local start time `YYYYMMDD-HHMMSS`, `-2`, `-3`… on collision | Unique, sortable, readable | y (design) |
| Interrupted take | Written under `<root>/.staging/<id>/`, moved to `<root>/<id>/` only when the plan completes; `q`/Esc/window closed/Ctrl-C/camera loss/error deletes the staging folder ("take discarded"). A hard kill leaves it; `list` reports it and readers ignore it | A take is ~1.5 min: discard is cheaper than reasoning about half takes; nothing half-written is ever read | y (owner: our call) |
| Tag syntax | Lower-case `[a-z0-9][a-z0-9-]{0,31}`; input is lower-cased, duplicates collapse, anything else → usage error | Free-form but safe as folder-free metadata and table keys | y (design) |
| Both sides of a condition | The protocol asks for an explicit tag on both sides (`glasses`/`no-glasses`); reports also give "with tag / without tag" | Owner wants "glasses vs none"; works either way | y (design) |
| Main tag | A tag present in ≥ 2 complete takes (test coverage) / ≥ 3 (validation coverage) | One take can be held out and one still trains | y (design) |
| Split rule | See TSP-01..05; take rank = SHA-256 of `"<seed>:<take id>"` | Deterministic, seeded, and a take's rank does not depend on the other takes, so adding takes moves few of them | y (design) |
| Crop study selection | Grid chosen on the **validation** takes, reported on validation and test | Picking on test and reporting test is optimistic (deviation from the brief's "pick on the test set") | n (checkpoint 1) |
| Grid | scale ∈ {1.0, 1.1, 1.25, 1.4, 1.5} × {unaligned, eye-line} = 10 cells | Brief range; 1.25 = v0.1.0 | y (brief) |
| Eye-line alignment | Rotate about the face-box centre so YuNet's two eye keypoints are level; bilinear, replicate border, at native resolution; then the usual grey + area resize | Same function at run time and offline | y (design) |
| Calibration | `p' = softmax(log p / T + b)`; `T` minimises class-balanced NLL with `b = 0` on the owner validation faces (grid 0.5–4 ∪ {1}); `b` (7, mean 0) minimises class-balanced NLL with L2 1e-3, deterministic gradient descent | Per-class bias attacks "neutral swallows the rest"; T only reshapes confidence | y (brief) |
| Card schema | Bump to `vultus.expression-model-card/2`: adds `calibration` (or `null`) and `face_crop.alignment`; `/1` cards still read (no calibration, unaligned) | Calibration changes what the scores mean (AD-012 (3)) — to be recorded by the project master | n (checkpoint 1) |
| Fine-tune strategy | Retrain from scratch on FER+ train + owner train takes, owner faces repeated so they are ≈ 20 % of each epoch (`--collected-share`), seeded; validation = FER+ valid + owner validation takes | M5 kept only ONNX; a retrain is one seeded run with the M5 recipe and no checkpoint plumbing | y (brief: our call) |
| Variant models | `vlts calibrate` writes `<out>.onnx` (a copy of the input weights) + `<out>.json` | A card sits next to its model (M6 rule); copies live in the ignored main-checkout `models/` | y (design) |
| Owner data root | `--root` (default `data/collect`); the owner's is `D:\Projects\visao-computacional\vultus\data\collect` | Main checkout survives worktree removal (brief) | y (brief) |

**Open questions:** none — all resolved or logged above.

---

## User Stories

### P1: Record a tagged take ⭐ MVP

**User Story**: As the owner, I want a guided recording that prompts each expression and stores my faces with
the conditions I name, so that I can build my own labelled set over several sessions.

**Acceptance Criteria** (COL / TAK):

1. **COL-01** WHEN `vlts collect --tag a --tag b` runs THEN it SHALL open the camera (`--camera`, default 0,
   1280×720 requested) and YuNet (`--models-dir`), and show a window with the live image, the current phase,
   the expression to show, the seconds left in the phase and the faces kept so far for it.
2. **COL-02** WHEN the plan runs THEN phases SHALL follow by frame timestamp: `get-ready` (`--start-delay`, 5 s),
   then for each expression in `tuple(Expression)` order `cue` (`--cue-seconds`, 3) and `capture`
   (`--capture-seconds`, 10); a frame at exactly a phase's end belongs to the next phase; after the last
   capture the take ends.
3. **COL-03** WHEN a frame is in a `capture` phase and YuNet finds faces THEN only the largest-box face SHALL be
   offered to the sampler, labelled with that phase's expression; frames in `get-ready`/`cue` keep nothing.
4. **COL-04** WHEN a face is offered THEN the sampler SHALL keep it iff it is the take's first kept face, or
   `t − t_last ≥ min_interval` **and** `mean|thumb − thumb_last| ≥ min_change` (16×16 grey thumbnail of the
   unit-scale face square); `t = min_interval` exactly and change `= min_change` exactly are kept (L-009).
5. **TAK-01** WHEN a face is kept THEN the take SHALL hold `<expression>/<NNNN>.png` (stored crop as in
   Assumptions) and `<expression>/<NNNN>.json` (sidecar as in Assumptions), `NNNN` counting from 0001 per take.
6. **TAK-02** WHEN the plan completes THEN `take.json` (schema `vultus.collect-take/1`: id, start/finish time,
   tags, camera index, frame resolution, plan seconds and order, sampler settings, stored-crop scale and max
   side, faces per expression, frames seen, frames with several faces, vultus version) SHALL be written last
   and the folder moved from `<root>/.staging/<id>` to `<root>/<id>`; the CLI prints the id and counts.
7. **TAK-03** WHEN the run stops before the plan completes (`q`, Esc, window closed, Ctrl-C, camera loss, any
   error) THEN the staging folder SHALL be deleted, the CLI SHALL print `take discarded`, and the exit code
   SHALL be 130 for Ctrl-C, 1 for an error, 0 for a user stop.
8. **TAK-04** WHEN takes already exist THEN a new take SHALL never write into or replace them: the id gets
   `-2`, `-3`… if `<root>/<id>` or `<root>/.staging/<id>` exists.
9. **TAK-05** WHEN a completed take kept zero faces THEN it SHALL be discarded as in TAK-03 with
   `no face was kept` (exit 1).
10. **COL-05** WHEN a tag is not `[a-z0-9][a-z0-9-]{0,31}` after lower-casing THEN the command SHALL exit 2
    naming it, before opening the camera; WHEN no tag is given THEN it SHALL warn that the split cannot
    cover conditions, and continue.
11. **COL-06** WHEN YuNet is not pulled THEN exit 1 with the `vlts models pull` hint, nothing written.
12. **COL-07** WHEN `--expression E` is given (repeatable) THEN the plan SHALL hold only those expressions, in
    `tuple(Expression)` order (a short smoke or redo take); WHEN `--video PATH` is given THEN frames SHALL come
    from that file instead of the camera (dry runs; `camera` is recorded as `null`, the file name in `source`).
13. **COL-08** The cue for each expression SHALL show a one-line hint; the capture hint SHALL be "start subtle,
    end strong" for every expression except neutral, whose hint is "relaxed face"; both are followed by
    " - move your head a little" (pose variety within a take).

**Independent Test**: fake frame source + fake detector through the use case and the real take writer in a
tmp root: one complete take with the expected files; one aborted take leaves nothing.

---

### P1: Know what is recorded and what is missing ⭐ MVP

**User Story**: As the owner, I want a summary of takes × tags × faces per expression and the split, so that I
know which conditions still need takes.

**Acceptance Criteria** (LST):

1. **LST-01** WHEN `vlts collect list --root R` runs THEN it SHALL print one row per complete take (id, tags,
   median face size in frame pixels, faces per expression, total) sorted by id, and a totals row.
2. **LST-02** It SHALL print, per tag, the number of takes and faces per expression; and the split role of
   each take (`test`/`validation`/`train`) under `--split-seed` (default 0).
3. **LST-03** It SHALL list what is missing: tags with fewer than 3 takes, expressions with fewer than 20
   faces in any take, and fewer than the 8-take training minimum.
4. **LST-04** WHEN `.staging` holds folders THEN it SHALL report them as abandoned (safe to delete), never
   count them; a take folder whose `take.json` is missing or unreadable SHALL be reported and skipped.
5. **LST-05** WHEN the root holds no complete take THEN it SHALL say so and exit 0.

---

### P1: Split by take, covering the conditions ⭐ MVP

**Acceptance Criteria** (TSP) — `split_takes(takes, seed)` over complete takes:

1. **TSP-01** Every take SHALL be in exactly one of test, validation, train; WHEN fewer than 3 takes exist
   THEN it SHALL refuse (`need at least 3 takes, have N`).
2. **TSP-02** While some tag present in ≥ 2 takes has no test take yet, take the rarest such tag (then by
   name) and add to test the take with it that carries the most such tags, the lowest rank on ties; test
   SHALL hold ≥ 1 take (lowest rank if no tag qualifies). Covering several tags with one take keeps takes
   for validation and train: on the protocol's 8 takes (glasses/no-glasses × near/far × 2, one light) every
   role covers every tag for any seed.
3. **TSP-03** Then, among the takes not in test, the same rule over the tags present in ≥ 2 of them fills
   validation; validation SHALL hold ≥ 1 take; the rest is train, which SHALL keep ≥ 1 take (else refuse).
4. **TSP-04** The result SHALL depend only on the set of (id, tags) and the seed — not on input order.
5. **TSP-05** Faces of one take SHALL never appear in two roles.

---

### P1: Measure the current model under other crops ⭐ MVP

**Acceptance Criteria** (CRP / STU):

1. **CRP-01** WHEN a face is prepared with policy (scale, aligned=false) THEN the pixels SHALL equal M6's crop
   (replicate square → BT.601 grey → area resize) — the run-time classifier and offline readers use the same
   function.
2. **CRP-02** WHEN aligned=true THEN the image SHALL be rotated about the face-box centre by the angle that
   makes the line from keypoint 0 to keypoint 1 horizontal, before the same square/grey/resize; a face whose
   eyes are already level SHALL give the unaligned pixels within ±1 grey level.
3. **CRP-03** WHEN a stored crop and its sidecar are prepared with any grid policy THEN the result SHALL equal
   preparing the original frame with that policy: exactly (unaligned) or within 1 grey level (aligned) when
   the stored crop kept every pixel (stored square ≤ 256 px, faces up to ~102 px); for larger faces, stored
   downscaled, within a mean absolute difference of 2 grey levels (two area resizes instead of one). Whole-
   pixel squares round halves up, so a whole-pixel shift of a box shifts its square alike.
4. **CRP-04** WHEN a card says `aligned: true` THEN the M6 classifier SHALL honour it instead of refusing it.
5. **STU-01** WHEN `vlts collect study --model M --root R` runs THEN it SHALL score M on the validation and test
   takes for each of the 10 grid cells and print balanced accuracy and accuracy per cell and split, and per
   cell the test balanced accuracy per tag (with / without) and per face size (< 64, 64–127, ≥ 128 px).
6. **STU-02** It SHALL name the best cell = highest validation balanced accuracy (ties → the earlier cell in
   grid order, which starts at v0.1.0's 1.25 unaligned).

---

### P1: Calibrate the scores ⭐ MVP

**Acceptance Criteria** (CAL / CRD):

1. **CAL-01** `Calibration(temperature, bias)` SHALL map probabilities to `softmax(log(max(p, 1e-12)) / T + b)`;
   `T = 1, b = 0` SHALL return the input (±1e-6); output rows SHALL be valid `ExpressionPrediction` scores.
2. **CAL-02** `fit_calibration(probabilities, labels)` SHALL be deterministic; on a set where adding a bias can
   move predictions toward under-predicted classes it SHALL not raise class-balanced NLL relative to the
   identity; classes absent from the labels get bias 0; bias has mean 0.
3. **CAL-03** WHEN `vlts calibrate --model IN --out OUT --root R [--crop-scale S] [--align] [--fit/--no-fit]`
   runs THEN it SHALL write `OUT.onnx` (byte copy of IN) and `OUT.json` with the crop policy given (default:
   IN's), the calibration fitted on the validation takes under that policy (or none with `--no-fit`), and
   `test` re-evaluated on FER+ test with that calibration (`--ferplus`, default `data/ferplus`).
4. **CRD-01** Cards written from now on SHALL use schema `vultus.expression-model-card/2` with
   `calibration: {temperature, bias[7], fitted_on, samples}` or `null`, and `face_crop.alignment`
   (`"none"`/`"eye-line"`); `/1` cards SHALL still be read (no calibration); any other schema refused.
5. **CRD-02** WHEN the classifier's card has a calibration THEN every prediction SHALL be the calibrated
   scores (smoothing then works on them).

---

### P1: Fine-tune with the owner's takes ⭐ MVP

**Acceptance Criteria** (FTN):

1. **FTN-01** WHEN `vlts train --collected R [--collected-share 0.2] [--crop-scale S] [--align] [--split-seed 0]`
   runs (FER+ source) THEN the train set SHALL be FER+ train + the owner **train** takes prepared with that
   crop policy, the owner faces repeated `k = max(1, round(share·N_fer / ((1 − share)·N_own)))` times (`round` to the
   nearest integer, an exact half to even);
   validation = FER+ valid + owner **validation** takes; test = FER+ test; owner test takes are never read.
2. **FTN-02** The card SHALL record the crop policy used and a dataset string naming the take ids and `k`.
3. **FTN-03** Same inputs and seed → same train/validation arrays (order and content) (NFR-07).

---

### P1: The before/after table ⭐ MVP

**Acceptance Criteria** (CMP):

1. **CMP-01** WHEN `vlts compare --model M1 --model M2 … --root R` runs THEN it SHALL print a Markdown table, one
   row per model in the given order, with owner-test balanced accuracy, accuracy, per-class recall (7) and FER+
   test accuracy, balanced accuracy and Δ accuracy vs the first row; each model is scored with its own card's
   crop policy and calibration, and each calibrated row shows its `T` and `b` (7 values).
4. **CMP-04** The reported experiment SHALL have five rows: v0.1.0 → best crop → + calibration → fine-tuned →
   fine-tuned + recalibrated; the last row's calibration SHALL be fitted on the validation takes with the
   fine-tuned model's own outputs — a calibration is never carried from one model to another.
2. **CMP-02** It SHALL print a second table: owner-test balanced accuracy per tag (with / without) per model,
   and the split (take ids per role) and seed used.
3. **CMP-03** WHEN a model's FER+ accuracy is more than 2 pp below the first row's THEN its row SHALL be
   flagged `guardrail`.

---

## Edge Cases

- WHEN the camera delivers no frame THEN the take is discarded (TAK-03), exit 1.
- WHEN the face box is at the frame edge THEN the stored crop uses the replicate border (as at run time).
- WHEN a stored PNG or sidecar is unreadable THEN readers SHALL fail naming the file (`DatasetError`), not skip
  silently.
- WHEN two faces are equally large THEN the first in YuNet order is kept.
- WHEN a phase's `capture` sees no face at all THEN that expression has 0 faces in the take; LST-03 flags it.
- WHEN `--collected-share` is outside (0, 0.9] THEN exit 2.

---

## Requirement Traceability

| Requirement ID | Story | Task | Status |
| -------------- | ----- | ---- | ------ |
| COL-01..08 | Record a take | T2, T3 | Pending |
| TAK-01..05 | Record a take | T1, T3 | Pending |
| LST-01..05 | List | T3, T4 | Pending |
| TSP-01..05 | Split | T4 | Pending |
| CRP-01..04 | Crops | T5 | Pending |
| STU-01..02 | Crop study | T7 | Pending |
| CAL-01..03 | Calibrate | T6 | Pending |
| CRD-01..02 | Card v2 | T5, T6 | Pending |
| FTN-01..03 | Fine-tune | T8 | Pending |
| CMP-01..04 | Table | T7 (+ experiments) | Pending |

**Coverage:** 40 total, 40 mapped to tasks, 0 unmapped.

---

## Success Criteria

- [ ] The owner records a take with one command and `list` shows it with its tags; an aborted take leaves no trace.
- [ ] The before/after table exists, built by one `vlts compare` call, with the split printed beside it.
- [ ] Owner-test balanced accuracy of the final row > baseline; FER+ guardrail met or honestly flagged.
