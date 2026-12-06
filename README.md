# Vultus

> *Imago animi vultus est* — the face is the image of the mind (Cicero).

Vultus is a computer-vision CLI, `vlts`, that watches a scene — webcam, video file, still image or the
whole screen — finds the people in it, follows each one with a stable ID and, when a face is turned to
the camera, classifies the **facial expression** it shows.

## Expression, not feeling

A smile is what a face shows, not what a person feels. Vultus reads expressions; it does not claim to
know anyone's emotions, and its code, output and docs never say it does.

## Status

MVP (v0.1.0): the whole pipeline runs. People are detected (YOLOX-tiny) and tracked (ByteTrack), faces are
found (YuNet), their expression is read by a CNN you train yourself and steadied over time, and the result is
shown live, recorded, and written as a JSON-lines timeline.

```console
$ uv run vlts --version
vultus 0.1.0
```

## Usage

From a fresh clone to a timeline of expressions, in four commands:

```console
uv sync --extra train                          # environment, with PyTorch for training
uv run vlts models pull                        # person detector, face detector, face landmarker
uv run vlts dataset ferplus                    # FER2013 images + FER+ labels -> data/ferplus/
uv run vlts train                              # -> models/expression/ferplus-cnn.onnx + .json card
uv run vlts run --source webcam --events timeline.jsonl
```

`vlts run` opens a live window: each person gets a box and an ID, each visible face a box with its
expression and confidence (`happy 87%`). Press `q` or `Esc`, or close the window, to stop. Other sources and options:

```console
uv run vlts run --source video --path clip.mp4 --record annotated.mp4 --events clip.jsonl
uv run vlts run --source image --path photo.jpg
uv run vlts run --source screen --monitor 1 --no-window --events screen.jsonl
uv run vlts run --source webcam --landmarks                    # also fit face landmarks (slower)
uv run vlts run --source webcam --no-expressions               # faces only, no expression model
uv run vlts run --source webcam --expression-model models/expression/mine.onnx
```

- The expression model is looked for at `<models-dir>/expression/ferplus-cnn.onnx` (`--models-dir` or
  `VLTS_MODELS_DIR`), or wherever `--expression-model` points. Without one, `vlts run` warns
  (`run: vlts train`) and shows faces without expressions. A model whose card is missing or does not match
  it stops the run (exit 1): the card is how the faces must be prepared, and guessing would read garbage.
- Each person's expression is **smoothed over time**: an exponential moving average of the model's seven
  scores with a **half-life of 0.5 s**, measured in seconds rather than frames, so a slow or uneven frame rate
  does not change how fast it reacts. The label is the most likely expression of the smoothed scores and the
  confidence is that expression's smoothed score. A person whose face is not visible in a frame shows no
  expression in it; their history waits for the face to come back and is dropped when their track ends.

## Event timeline (JSONL)

`--events PATH` writes one JSON object per analysed frame (frames with nobody in them included), one per
line, UTF-8, flushed line by line, so an interrupted run keeps everything up to the last frame. An existing
file is replaced. Only numbers and labels are written, never an image or a crop.

```json
{"schema":"vultus.events/1","frame_index":12,"timestamp":0.4,"people":[{"track_id":3,"box":[100.0,60.0,150.0,110.0],"face":{"box":[110.0,70.0,140.0,100.0],"expression":"happy","confidence":0.8712}}]}
```

| Key | Meaning |
| --- | ------- |
| `schema` | `vultus.events/1`. Any change to a key or its meaning gets a new version. |
| `frame_index`, `timestamp` | The frame's index from 0 and its time in seconds since the source started (3 decimals). |
| `people[].track_id` | The person's tracking ID: stable while they are tracked, never reused in a run. |
| `people[].box`, `face.box` | `[x1, y1, x2, y2]` in frame pixels (2 decimals). |
| `people[].face` | `null` when no face of that person is visible in the frame. |
| `face.expression`, `face.confidence` | The **smoothed** reading shown on screen (see Usage): one of the seven expressions and its score (4 decimals); both `null` when expressions are off or no model is trained. |

One row per person per frame, with pandas:

```python
import pandas as pd

rows = pd.json_normalize(
    pd.read_json("timeline.jsonl", lines=True).to_dict("records"), "people", ["frame_index", "timestamp"]
)
```

## Limits

- **Accuracy**: the reference model reaches 0.874 accuracy on the FER+ test split (3137 faces, balanced
  accuracy 0.779). Recall per expression: happy 0.92, surprise 0.91, neutral 0.89, angry 0.87, sad 0.76,
  fear 0.60, disgust 0.50 (only 18 test faces). Fear and disgust are often read as something else.
- **Input**: the model sees a 48 × 48 grey square, 1.25 × the face box, not aligned to the eyes. It was
  trained on mostly frontal faces: turned or tilted faces and strong shadows read less reliably.
- **Domain shift**: FER2013 is web photos. A webcam's light, angle and resolution differ; expect lower
  accuracy than the test figure, and consider fine-tuning on your own faces (`vlts train --source folder`).
- **Landmarks** run on the CPU (MediaPipe has no GPU support on Windows), about 10 ms per face: they are off
  unless `--landmarks` is given.
- **Expression is not feeling**: a smile is what a face shows. Vultus never claims to know what anyone feels.
- **Tracking**: smoothing follows track IDs; if two people cross and the tracker swaps their IDs, their
  readings swap with them until they settle again.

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
  1.25 × the face box's longer side, centred, borders replicated; `alignment` `none` or `eye-line`), the
  model's SHA-256, how it was trained, its test metrics and an optional `calibration` (schema
  `vultus.expression-model-card/2`; `/1` cards from v0.1.0 are still read).
- Training is seeded (`--seed`): on CPU the same seed gives identical weights (tested). On GPU the run
  uses deterministic kernels; two default runs on the same RTX 4050 gave byte-identical models, but
  another GPU, driver or PyTorch build may not.
- Reference run (defaults, seed 0, RTX 4050 6 GB, ~10 min, ~1.9 GB VRAM): FER+ test accuracy 0.874,
  balanced accuracy 0.779 — recall is weakest on the rare classes (disgust 0.50 on 18 faces, fear 0.60).

## Collect your own expression data

FER+ is not your webcam, your light or your face. `vlts collect` records a **take**: a guided pass over the
seven expressions (5 s to get ready, then for each a 3 s cue and 10 s of capture) under conditions you name
with tags. Your faces are kept only every so often (≥ 0.25 s apart and visibly changed), each as a generous
crop (2.5 × the face box, ≤ 256 px, PNG) plus a JSON sidecar with YuNet's box and keypoints, so any crop or
alignment can be re-applied later.

```console
uv run vlts collect --tag glasses --tag near --tag day     # one take, ~1.5 min; q or Esc discards it
uv run vlts collect --tag no-glasses --tag far --tag lamp --camera 1
uv run vlts collect --tag dry --expression happy --video dry.mp4   # a short take from a recorded video
uv run vlts collect list                                   # takes x tags x faces per expression
```

- Takes accumulate under `--root` (default `data/collect`, ignored by git): `<root>/<YYYYMMDD-HHMMSS>/` holds
  `take.json` (tags, camera, resolution, settings, counts) and `<expression>/<NNNN>.png|json`. A new take
  never overwrites one (`-2`, `-3`… on the same second).
- A take is written to `<root>/.staging/` and moved into place only when it completes; stopping it (`q`,
  Esc, closing the window, Ctrl+C) or losing the camera deletes it. `list` reports leftovers of a hard kill.
- Tag both sides of a condition (`glasses` / `no-glasses`, `near` / `far`, `day` / `lamp`): the split by take
  holds out takes that cover each tag, and reports break accuracy down by tag.
- During capture, go from subtle to strong and move your head a little; for neutral, keep a relaxed face.

Measure on your takes. `study` scores one model under ten face crops (scale 1.0–1.5, with and without
levelling the eyes) and names the crop with the best validation balanced accuracy; `compare` puts models side
by side on your test takes and on FER+ test, broken down by tag and face size, and flags a model whose FER+
accuracy falls more than 2 points below the first one's (`guardrail`).

```console
uv run vlts collect study --model models/expression/ferplus-cnn.onnx
uv run vlts compare --model models/expression/ferplus-cnn.onnx --model models/expression/ferplus-cnn-cal.onnx
```

Calibrate a model to your takes: a temperature and a per-class bias, fitted on the validation takes of the
split by take, travel in the model card (schema `/2`) and apply to every prediction. The model file is copied
unchanged; the card's test metrics are FER+ test re-measured with the calibration.

```console
uv run vlts calibrate --model models/expression/ferplus-cnn.onnx --out models/expression/ferplus-cnn-cal
uv run vlts calibrate --model models/expression/ferplus-cnn.onnx --out models/expression/crop-14 --crop-scale 1.4 --align --no-fit
uv run vlts run --expression-model models/expression/ferplus-cnn-cal.onnx
```

Fine-tune on FER+ plus your train takes: your faces are repeated so they make about `--collected-share` of the
training set (default 0.2), validation adds your validation takes, the test takes are never read, and the card
records the crop used. A fine-tuned model is recalibrated with its own outputs — a calibration never moves from
one model to another.

```console
uv run vlts train --collected data/collect --crop-scale 1.4 --align --name ferplus-own
uv run vlts calibrate --model models/expression/ferplus-own.onnx --out models/expression/ferplus-own-cal
```

### Results on the owner's takes

Session A (9 takes, 2 352 faces, all daylight; split seed 0). Test is 2 takes, 529 faces: `105823` (far,
no glasses) and `110125` (near, glasses, another camera angle with other light and background). FER+ test has
3 137 faces. "Fine-tuned" is the v0.1.0 recipe (60 epochs, seed 0) retrained on FER+ train plus the 5 train
takes, which are repeated ×5.

| Row | Model | Crop | T | Owner-test BA | FER+ test acc | Δ FER+ | Guardrail |
|---|---|---|---|---|---|---|---|
| v0.1.0 | `ferplus-cnn` | 1.25, unaligned | — | 0.414 | 0.8738 | — | |
| best crop | `r4-crop10` | 1.0, unaligned | — | 0.484 | 0.8738 | +0.00 pp | |
| + calibration | `r4-crop10-cal` | 1.0, unaligned | 1.741 | 0.590 | 0.8030 | −7.08 pp | **fails** |
| fine-tuned | `r4-ft` | 1.0, unaligned | — | **0.860** | **0.8840** | +1.02 pp | |
| fine-tuned + recalibrated | `r4-ft-cal` | 1.0, unaligned | 0.853 | 0.824 | 0.8821 | +0.83 pp | |

- **Best crop:** the study picked scale 1.0, unaligned (validation BA 0.418, against 0.323 at v0.1.0's 1.25).
  Scale 1.0 is the edge of the grid, so a tighter crop might do better still.
- **Calibration on v0.1.0:** it moves predictions away from neutral and helps on your takes, but it costs FER+
  7 points, which fails the guardrail.
- **Fine-tuning** is what helps: +45 points of owner-test BA with no FER+ loss.
- **Recalibrating the fine-tuned model** gains on validation (0.890 → 0.895) and loses on test, which looks
  like overfitting to two validation takes.
- **Per take:** `r4-ft` scores 0.917 on `105823` and 0.805 on the other-angle take `110125` (domain shift).
- **Face size:** all but 4 test faces are 128 px or more, so the size breakdown says nothing yet.
- **Rounding:** the v0.1.0 row uses the half-up crop rounding (AD-013), at most 1 px from v0.1.0's own on exact
  ties.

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

Datasets and trained weights are never committed; pretrained models are downloaded with `vlts models pull`.

## License

[MIT](LICENSE)
