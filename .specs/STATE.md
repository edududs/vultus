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
- **Decision**: Runtime dependencies are permissive only (MIT/BSD/Apache); no Ultralytics/AGPL. Datasets and trained weights are never committed; pretrained models come via `vlts models pull` (URL + SHA-256), declared as `shared.domain.ModelAsset`. One OpenCV (`opencv-python`) and one ORT (`onnxruntime-gpu`): third-party pins on `opencv-contrib-python`/`onnxruntime` are dropped via `[tool.uv] override-dependencies` (never-true marker).
- **Reason**: MIT repo must stay MIT; image rights of public datasets are unclear.
- **Trade-off**: Lose Ultralytics' DX; users must download/train locally.
- **Scope**: all dependencies, `models/`, `data/`
- **Date**: 2026-12-05
- **Status**: active

### AD-003
- **Decision**: DDD + hexagonal, context-first (`shared, capture, tracking, face, learning, runtime, output, cli`), each `domain/application/adapters`. Ports are `typing.Protocol`. Manual composition root in `cli/` (no DI container). An architecture test enforces import rules; any context's adapters may import `vultus.shared.adapters` (shared infra: downloads, ORT session), other cross-context adapter imports stay forbidden (amended by M2). `LIBRARY_DOORS`: `tracking.domain.assignment` → `scipy` (Hungarian; M3).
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
- **Decision**: All inference runs on ONNX Runtime (CUDA EP, CPU fallback). PyTorch is used only for training, inside `learning/adapters`. Runtime dep `onnxruntime-gpu[cuda,cudnn]`; sessions are built in `shared.adapters.onnx_runtime` (calls `preload_dlls()`, else CUDA silently falls back to CPU). Exceptions named in AD-006: YuNet (OpenCV DNN) and MediaPipe (own runtime). One CUDA major for both: **CUDA 13** (`onnxruntime-gpu` 1.32 needs cu13 runtime/cuDNN → torch from the `cu130` index; amended 2026-12-05 by M5).
- **Reason**: One fast, light runtime for every model; production-style export flow.
- **Trade-off**: Export step; torch still a (dev/train) dependency.
- **Scope**: `tracking`, `face`, `learning`
- **Date**: 2026-12-05
- **Status**: active

### AD-006
- **Decision**: Stack per stage — person: YOLOX-tiny ONNX via an own thin ORT adapter (amended by M2: rtmlib returns no scores, is untyped, unverified downloads; later RTMPose); tracking: own ByteTrack (time-based Kalman/lost buffer, reports the matched detection box, IDs assigned at confirmation); face: YuNet (`cv2.FaceDetectorYN`); landmarks: MediaPipe Face Landmarker; expression: own CNN; screen: `mss` + `WDA_EXCLUDEFROMCAPTURE` on our window.
- **Reason**: Permissive, ONNX-friendly, fast on a 4050; own tracker is small and property-testable.
- **Trade-off**: Maintain own tracker.
- **Scope**: adapters of `capture`, `tracking`, `face`
- **Date**: 2026-12-05
- **Status**: active

### AD-007
- **Decision**: Performance: measure first, algorithmic tricks (detect every N frames, batching, FP16, buffer reuse) before concurrency; MVP runner is sequential behind the `PipelineRunner` port; threads/processes only when profiling shows the bottleneck. MVP defaults: face landmarks are opt-in (`--landmarks`; MediaPipe is CPU-only on Windows, ~10 ms/face). Missing model → warn with the pull hint and skip the stage; corrupt/mismatched model → exit 1.
- **Reason**: Optimise the real bottleneck, not a guessed one.
- **Trade-off**: MVP may run below target until R1.
- **Scope**: `runtime`
- **Date**: 2026-12-05
- **Status**: active

### AD-008
- **Decision**: Expression data: FER2013 images (HF `AutumnQiu/fer2013`) + Microsoft FER+ labels for training; synthetic FFER (CC BY 4.0) as a domain-shift experiment; own webcam set (`collect`) as real-world eval/fine-tune: tagged takes under the main checkout's `data/collect`, split **by take** with tag coverage (deterministic, seeded); owner test takes are never used for training, calibration or selection (R4). No image is redistributed.
- **Reason**: Only legitimately obtainable, scriptable sources; request-only datasets are out.
- **Trade-off**: 48×48 grayscale, noisy in-the-wild data.
- **Scope**: `learning`
- **Date**: 2026-12-05
- **Status**: active

### AD-009
- **Decision**: Tooling: uv, ruff `select=["ALL"]` (line 110, documented ignores), pyright strict, poe tasks (`fix`, `check`, `test`, `coverage`, `hooks`), configs in separate files, local git pre-commit hook, **no CI**. Coverage floor 87 % (`*/adapters/hardware/*` and `*/adapters/torch/*` excluded — covered by `heavy` tests, `poe heavy`). Commit messages carry no AI trailer/mention.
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
- **Decision**: Process: a **project master** session owns PROJECT/STATE and validates; each milestone gets its own **milestone master** chat that runs tlc-spec-driven (design → tasks → execute → verifier) and spawns its own sub-agents; checkpoints = design+tasks approval and post-Verifier review (via SendMessage). Parallel lanes use git worktrees. One Conventional Commit per task; only the project master pushes (authorized). The owner is asked only genuinely new, non-deducible questions. Continuity via the Handoff section here + AI Memory.
- **Reason**: Owner learns in a separate chat; fresh focused context per milestone; sub-agents cannot spawn sub-agents, so masters must be sessions.
- **Trade-off**: —
- **Scope**: process
- **Date**: 2026-12-05
- **Status**: active

### AD-012
- **Decision**: Cross-context data conventions: (1) value objects take ownership of the ndarrays passed to them — no copy, no `setflags`; callers must not mutate them afterwards; (2) `tuple(Expression)` declaration order (FER2013 order) is the canonical class index for scores, datasets and exported models; (3) every exported model ships a **model card JSON** (type in `learning.domain`) that is the preprocessing contract its inference adapter obeys (input shape/colour/range, crop policy incl. alignment, class order, calibration `T`/`b`; schema `vultus.expression-model-card/2`, `/1` still read — R4); (4) the JSONL timeline schema is versioned (`vultus.events/1`); any key or meaning change bumps it.
- **Reason**: NFR-03 buffer reuse without per-frame copies; M5 (training/export) and M6 (inference) must agree without a mapping table.
- **Trade-off**: Immutability of arrays is a convention, not enforced.
- **Scope**: all `domain/` types holding arrays; `face`, `learning`, `output`
- **Date**: 2026-12-05
- **Status**: active

## Handoff

- **Feature**: **v0.1.0 tagged** (MVP, main @ d98b5ba)
- **Phase / Task**: R4 (owner chose: collect + crop/alignment + calibration + fine-tune) — lane `r4-expression` (`../vultus-r4`)
- **Completed**: M0–M6. Owner live run (webcam, 10.7 min, 14 256 frames): 22.2 FPS mean (median frame 43 ms, p95 64 ms); one stable track ID throughout; face + expression in 95 % of frames; readings neutral 62 % / happy 26 % / surprise, angry, sad 3–5 % / fear, disgust never — owner: "happy" is good, others need exaggerated faces, "sad" hard to reproduce
- **In-progress**: none in this session
- **Next step**: R4 checkpoints; relay the recording protocol to the owner; then R1 (perf)
- **Blockers**: none
- **Deferred**: iou clamp is dead code (kept as guard); `vlts doctor` camera probe prints an OpenCV `[WARN] can't capture by index` on stderr (cosmetic); DPI scaling ≠ 100 % untested (documented in M1)
- **Uncommitted files**: none
- **Branch**: main
