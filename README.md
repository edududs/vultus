# Vultus

> *Imago animi vultus est* — the face is the image of the mind (Cicero).

Vultus is a computer-vision CLI, `vlts`, that watches a scene — webcam, video file, still image or the
whole screen — finds the people in it, follows each one with a stable ID and, when a face is turned to
the camera, classifies the **facial expression** it shows.

## Expression, not feeling

A smile is what a face shows, not what a person feels. Vultus reads expressions; it does not claim to
know anyone's emotions, and its code, output and docs never say it does.

## Status

Pre-MVP. The foundation is in place — tooling, the shared domain kernel and every port (contract) the
pipeline stages implement. Capture, person detection, tracking, faces and expression classification
arrive milestone by milestone (see `.specs/PROJECT.md`).

```console
$ uv run vlts --version
vultus 0.1.0
```

## Pretrained models

No weights live in this repository. `vlts models pull` downloads each pretrained model from its official
source, checks its SHA-256 and stores it under `models/` (`--models-dir` or `VLTS_MODELS_DIR` to change it).
Running it again downloads only what is missing or does not match.

```console
$ uv run vlts models pull
person-yolox-tiny: downloading https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip
person-yolox-tiny: downloaded models/person-yolox-tiny/yolox_tiny_humanart.onnx
$ uv run vlts models list
person-yolox-tiny  present  Apache-2.0  models/person-yolox-tiny/yolox_tiny_humanart.onnx
```

## Train the expression model

Vultus classifies seven expressions — angry, disgust, fear, happy, sad, surprise, neutral — with a small
CNN you train yourself. PyTorch is only needed for training; it lives in the `train` extra (CUDA 13 build,
the same CUDA as ONNX Runtime GPU).

```console
uv sync --extra train          # torch + onnx + onnxruntime-gpu + pyarrow
uv run vlts dataset ferplus    # download FER2013 + FER+ labels, verify SHA-256, write data/ferplus/
uv run vlts train              # ~10 min on an RTX 4050; writes models/expression/ferplus-cnn.{onnx,json}
uv run vlts evaluate --model models/expression/ferplus-cnn.onnx
```

- **Data**: FER2013 images from the Hugging Face mirror `AutumnQiu/fer2013`, labelled by Microsoft's
  [FER+](https://github.com/microsoft/FERPlus) crowd votes with the reference "majority" rule (single votes
  ignored, a class needs more than half of the rest; contempt, unknown and not-a-face are dropped). Splits:
  Training → train, PublicTest → validation (picks the best epoch), PrivateTest → test (read once, at the end).
  Every file is pinned by URL and SHA-256 and downloaded from its source; nothing is redistributed.
- **Your own faces**: lay images out as `<root>/<expression>/*.png` (folder names are the expressions
  above) and run `vlts train --source folder --path <root> [--val-path …] [--test-path …] --name mine`.
  Without `--val-path`, a seeded, stratified 10 % is held out (`--val-fraction`).
- **The model card** (`<name>.json`, next to `<name>.onnx`) is the contract every consumer obeys: input
  `faces` float32 `[N, 1, 48, 48]` grey pixels 0–255 (BT.601 from BGR, area resize; normalisation is inside
  the model), output `scores` `[N, 7]` probabilities in the order above, the face-crop policy (a square of
  1.25 × the face box's longer side, centred, borders replicated, not aligned), the model's SHA-256, how it
  was trained and its test metrics.
- Training is seeded (`--seed`): on CPU the same seed gives identical weights (tested). On GPU the run
  uses deterministic kernels; two default runs on the same RTX 4050 gave byte-identical models, but
  another GPU, driver or PyTorch build may not.
- Reference run (defaults, seed 0, RTX 4050 6 GB, ~10 min, ~1.9 GB VRAM): FER+ test accuracy 0.874,
  balanced accuracy 0.779 — recall is weakest on the rare classes (disgust 0.50 on 18 faces, fear 0.60).

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```console
uv sync               # create the environment (dev includes the train extra: torch)
uv run poe hooks      # once per clone: format check + lint before every commit
uv run poe check      # the gate: format check, lint, pyright strict, fast tests
uv run poe fix        # format, autofix, type check
uv run poe coverage   # fast tests with coverage (floor 87 %)
uv run poe heavy      # GPU / torch / real-dataset tests
```

Architecture: DDD + hexagonal, one package per context (`domain/ · application/ · adapters/`), vendor
SDKs only in adapters. Rules for contributors and agents are in [AGENTS.md](AGENTS.md).

Datasets and trained weights are never committed; models will be downloaded with `vlts models pull`.

## License

[MIT](LICENSE)
