# STATE

> Keep this lean: only project-level decisions that every milestone must respect. Superseded entries
> stay (audit trail) but are marked; prefer amending scope over adding near-duplicate entries.

## Decisions

### AD-001
- **Decision**: Project is **Vultus** — package `vultus`, CLI `vlts`, MIT license, everything in English; the domain says "expression", never "emotion/feeling/sentiment".
- **Reason**: Identity + honesty: a face shows an expression; feelings are not observable.
- **Trade-off**: "Emotion recognition" is the more searchable term.
- **Scope**: all
- **Date**: 2026-12-05
- **Status**: active

### AD-002
- **Decision**: Runtime dependencies are permissive only (MIT/BSD/Apache); no Ultralytics/AGPL. Datasets and trained weights are never committed; pretrained models come via `vlts models pull` (URL + SHA-256).
- **Reason**: MIT repo must stay MIT; image rights of public datasets are unclear.
- **Trade-off**: Lose Ultralytics' DX; users must download/train locally.
- **Scope**: all dependencies, `models/`, `data/`
- **Date**: 2026-12-05
- **Status**: active

### AD-003
- **Decision**: DDD + hexagonal, context-first (`shared, capture, tracking, face, learning, runtime, output, cli`), each `domain/application/adapters`. Ports are `typing.Protocol`. Manual composition root in `cli/` (no DI container). An architecture test enforces import rules.
- **Reason**: Swappable vendors (1 adapter + config), testable core; ~10 ports don't justify a container.
- **Trade-off**: More files than a flat script.
- **Scope**: `src/vultus/**`
- **Date**: 2026-12-05
- **Status**: active

### AD-004
- **Decision**: Hot-path types are `@dataclass(frozen=True, slots=True)` validated in `__post_init__`; bulk numeric data (images, landmarks) are NumPy arrays. Pydantic only at boundaries (config, JSONL, CLI input).
- **Reason**: Per-object validation at 30 FPS × N faces × 478 points is too costly.
- **Trade-off**: Two modelling styles.
- **Scope**: all `domain/`
- **Date**: 2026-12-05
- **Status**: active

### AD-005
- **Decision**: All inference runs on ONNX Runtime (CUDA EP, CPU fallback). PyTorch is used only for training, inside `learning/adapters`.
- **Reason**: One fast, light runtime for every model; production-style export flow.
- **Trade-off**: Export step; torch still a (dev/train) dependency.
- **Scope**: `tracking`, `face`, `learning`
- **Date**: 2026-12-05
- **Status**: active

### AD-006
- **Decision**: Stack per stage — person: RTMDet/YOLOX via `rtmlib` (later RTMPose); tracking: own ByteTrack; face: YuNet (`cv2.FaceDetectorYN`); landmarks: MediaPipe Face Landmarker; expression: own CNN; screen: `mss` + `WDA_EXCLUDEFROMCAPTURE` on our window.
- **Reason**: Permissive, ONNX-friendly, fast on a 4050; own tracker is small and property-testable.
- **Trade-off**: Maintain own tracker.
- **Scope**: adapters of `capture`, `tracking`, `face`
- **Date**: 2026-12-05
- **Status**: active

### AD-007
- **Decision**: Performance: measure first, algorithmic tricks (detect every N frames, batching, FP16, buffer reuse) before concurrency; MVP runner is sequential behind the `PipelineRunner` port; threads/processes only when profiling shows the bottleneck.
- **Reason**: Optimise the real bottleneck, not a guessed one.
- **Trade-off**: MVP may run below target until R1.
- **Scope**: `runtime`
- **Date**: 2026-12-05
- **Status**: active

### AD-008
- **Decision**: Expression data: FER2013 images (HF `AutumnQiu/fer2013`) + Microsoft FER+ labels for training; synthetic FFER (CC BY 4.0) as a domain-shift experiment; own webcam set (`collect`) as real-world eval/fine-tune. No image is redistributed.
- **Reason**: Only legitimately obtainable, scriptable sources; request-only datasets are out.
- **Trade-off**: 48×48 grayscale, noisy in-the-wild data.
- **Scope**: `learning`
- **Date**: 2026-12-05
- **Status**: active

### AD-009
- **Decision**: Tooling: uv, ruff `select=["ALL"]` (line 110, documented ignores), pyright strict, poe tasks (`fix`, `check`, `test`, `coverage`, `hooks`), configs in separate files, local git pre-commit hook, **no CI**. Coverage floor 87 % (hardware adapters excluded).
- **Reason**: Owner's standard; no GitHub Actions cost on a repo that may go private.
- **Trade-off**: Gate relies on local hook discipline.
- **Scope**: repo
- **Date**: 2026-12-05
- **Status**: active

### AD-010
- **Decision**: Tests: Hypothesis properties first; one contract test class per port run against fakes and real adapters; hand-written fakes, no mocks; synthetic golden video generated in-repo; `heavy` marker for GPU/model/camera tests (excluded from the fast gate).
- **Reason**: Spec-anchored, deterministic, no binary fixtures of real people.
- **Trade-off**: Real-model behaviour only covered by `heavy` runs.
- **Scope**: `tests/**`
- **Date**: 2026-12-05
- **Status**: active

### AD-011
- **Decision**: Process: a **project master** session owns PROJECT/STATE and validates; each milestone gets its own **milestone master** chat that runs tlc-spec-driven (design → tasks → execute → verifier) and spawns its own sub-agents; checkpoints = design+tasks approval and post-Verifier review (via SendMessage). Parallel lanes use git worktrees. One Conventional Commit per task; only the project master pushes (authorized). The owner is asked only genuinely new, non-deducible questions. Continuity via `## Handoff` here + AI Memory.
- **Reason**: Owner learns in a separate chat; fresh focused context per milestone; sub-agents cannot spawn sub-agents, so masters must be sessions.
- **Trade-off**: —
- **Scope**: process
- **Date**: 2026-12-05
- **Status**: active

### AD-012
- **Decision**: Cross-context data conventions: (1) value objects take ownership of the ndarrays passed to them — no copy, no `setflags`; callers must not mutate them afterwards; (2) `tuple(Expression)` declaration order (FER2013 order) is the canonical class index for scores, datasets and exported models.
- **Reason**: NFR-03 buffer reuse without per-frame copies; M5 (training/export) and M6 (inference) must agree without a mapping table.
- **Trade-off**: Immutability of arrays is a convention, not enforced.
- **Scope**: all `domain/` types holding arrays; `face`, `learning`
- **Date**: 2026-12-05
- **Status**: active

## Handoff

- **Feature**: M0 done (pushed, main @ 5912516). Lanes running: A `m1-capture` (worktree `../vultus-m1`), B `m5-training` (worktree `../vultus-m5`)
- **Phase / Task**: M1 + M5 milestone masters — Specify
- **Completed**: M0
- **In-progress**: none in this session
- **Next step**: review M1/M5 checkpoint-1 messages; after M1 merges, open lane C (M4) and M2
- **Blockers**: none
- **Deferred (from M0)**: iou clamp is dead code (kept as guard); M6 may add `ExpressionPrediction → ExpressionReading` helper in face domain
- **Uncommitted files**: none
- **Branch**: main
