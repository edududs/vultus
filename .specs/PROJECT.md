# Vultus — Project Specification

> *"Imago animi vultus est"* — the face is the image of the mind (Cicero).
> Latin distinguished *facies* (the face's shape) from *vultus* (the face as expression).

## Vision

Vultus is an open-source (MIT) computer-vision CLI (`vlts`) that watches a scene — webcam, video file,
image, or the whole screen — finds the people in it, follows each one with a stable ID, and, when a
face is turned to the camera, classifies the **facial expression** it shows. It is a learning-grade
but portfolio-quality project: DDD + hexagonal architecture, strict typing, property-based tests,
real-time on a laptop GPU (RTX 4050, 6 GB).

**Vultus reads expressions, never feelings.** A smile is what a face shows, not what a person feels.
Code, UI and docs say "expression", never "emotion" or "sentiment".

## Users

- **The author** — builds a reference CV project and studies CV/ML through it.
- **Visitors of the GitHub repo** — clone it, pull the models, train their own expression model, run it.

## Functional requirements (project level)

| ID | Requirement | Milestone |
|----|-------------|-----------|
| FR-01 | Read frames from webcam, video file, still image, or the screen (`--source webcam\|video\|image\|screen`). | M1 |
| FR-02 | When capturing the screen, the Vultus window SHALL be excluded from the capture (no mirror tunnel). | M1 |
| FR-03 | Show an annotated live window with FPS; optionally record the annotated video. | M1 |
| FR-04 | Detect every person in the frame and draw a bounding box. | M2 |
| FR-05 | Give each person a stable track ID while they remain in the scene (ByteTrack). | M3 |
| FR-06 | Detect faces and their landmarks for people facing the camera. | M4 |
| FR-07 | Train an expression classifier (7 classes) from a labelled image folder / public dataset; export to ONNX. | M5 |
| FR-08 | Classify each visible face's expression, smoothed over time per track; show it on screen. | M6 |
| FR-09 | Export a JSONL event timeline (per track: bbox, expression, confidence, timestamp). | M6 |
| FR-10 | `vlts models pull` downloads pretrained models from official sources and verifies SHA-256. | M2 |
| FR-11 | `vlts doctor` reports environment health (Python, GPU, ONNX Runtime providers, camera). | M1 |

## Non-functional requirements

| ID | Requirement |
|----|-------------|
| NFR-01 | **Performance**: target 30 FPS, floor 20 FPS sustained, 720p, ≤3 people, RTX 4050. Short dips to 15 FPS tolerated under heavy scenes. Frame budget 33 ms. |
| NFR-02 | **Latency**: always process the most recent frame; no unbounded queues; stale frames are dropped, never buffered. |
| NFR-03 | **Memory**: VRAM ≤ 4 GB at inference; no per-frame reallocation of large buffers in the hot path. |
| NFR-04 | **Privacy**: no face crop, frame or re-identification embedding is written to disk unless the user runs a command or option whose purpose is to write one (`--record`, `collect`, the re-ID gallery — AD-014). |
| NFR-05 | **Quality gate**: ruff `ALL`, pyright strict, coverage ≥ 87 % (hardware adapters excluded), no `Any`. |
| NFR-06 | **Licensing**: runtime dependencies permissive only (MIT / BSD / Apache). No AGPL/GPL. Datasets and trained weights are never committed. |
| NFR-07 | **Reproducibility**: models pinned by URL + SHA-256; training is seeded; goldens are synthetic and generated in-repo. |
| NFR-08 | **Platform**: Windows 11 is primary. Windows-only features (capture exclusion) degrade gracefully elsewhere. |
| NFR-09 | **Observability**: FPS overlay; structured logging; per-stage timings (P2, refinement R1). |

## Roadmap

Each milestone goes through tlc-spec-driven: Specify → (Design) → (Tasks) → Execute → Verifier.

### MVP (v0.1.0)

| # | Milestone | Delivers | Depends on |
|---|-----------|----------|------------|
| M0 | Foundation | Scaffold, tooling, shared kernel, all ports (contracts), arch test, GitHub repo | — |
| M1 | Capture & display | Webcam / video / image / screen sources, live window with FPS, video recording, `vlts doctor` | M0 |
| M2 | Person detection | ONNX person detector, boxes on screen, `vlts models pull` | M1 |
| M3 | Tracking | Own ByteTrack (Kalman + Hungarian), stable IDs | M2 |
| M4 | Face & landmarks | YuNet face detection, MediaPipe landmarks, face↔person association | M1 |
| M5 | Expression training | Dataset loader (FER2013 + FER+), CNN training, evaluation, ONNX export | M0 |
| M6 | Expression in pipeline | ONNX expression classifier, temporal smoothing, JSONL events | M3, M4, M5 |

Parallel lanes after M0: **A** M1→M2→M3 · **B** M5 · **C** M4 (after M1).

### Refinements → v1.0.0

| # | Refinement |
|---|------------|
| R1 | Performance: `vlts bench`, per-stage metrics, py-spy profiling, optimization (first if MVP < 20 FPS) |
| R2 | Screen capture by region (`--region x,y,w,h`) |
| R3 | Body pose skeleton (17 keypoints) |
| R4 | `vlts collect` (own webcam dataset) + fine-tuning + real-world evaluation |
| R5 | Synthetic FFER domain-shift experiment |
| R6 | Re-identification (person leaves and comes back) |
| R7 | README with demo GIF, ethics & limitations section |

### After 1.0.0

Hand landmarks · Facial Action Units (FACS) · approximate micro-expression spotting at 30 FPS.

## Architecture

DDD + hexagonal, **context-first**, each context split into `domain/ · application/ · adapters/`.

```
src/vultus/
├── shared/     kernel: BoundingBox, Frame, Timestamp, errors, model registry
├── capture/    where frames come from          (port: FrameSource)
├── tracking/   person detection + ByteTrack    (port: PersonDetector; Tracker is pure domain)
├── face/       faces, landmarks, expression    (ports: FaceDetector, FaceLandmarker, ExpressionClassifier)
├── learning/   datasets, training, eval, export (port: LabelledDataset; torch lives in adapters only)
├── runtime/    pipeline orchestration, FPS     (port: PipelineRunner)
├── output/     window, video, JSONL            (ports: FrameSink, EventSink)
└── cli/        Typer commands + composition root (inbound adapter)
```

**Rules** (enforced by `tests/test_architecture.py`):

- `domain` imports only stdlib, numpy, and its own context's / `shared` domain.
- `application` adds its own ports; never imports a vendor SDK.
- Vendor SDKs (cv2, onnxruntime, mediapipe, mss, torch, typer…) are imported **only in `adapters/`**.
- Only `cli/` (the composition root) wires adapters into use cases.

## Risks

| Risk | Mitigation |
|------|------------|
| `rtmlib` pulls CPU `onnxruntime` and both OpenCV variants → clobbers `onnxruntime-gpu` / `cv2` | uv `override-dependencies` to exclude them (M2 design) |
| `mediapipe` 1.x API differs from the 0.10 Tasks API widely documented | Verify via Context7/docs at M4 design; landmarker sits behind a port |
| FER2013 row order may not align with FER+ labels on the HF mirror | Verify at M5; fall back to Kaggle CSV |
| 30 FPS not reached with all stages | Detect every N frames + tracker prediction; batch face inference; R1 |
