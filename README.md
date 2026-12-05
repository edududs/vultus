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

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```console
uv sync               # create the environment
uv run poe hooks      # once per clone: format check + lint before every commit
uv run poe check      # the gate: format check, lint, pyright strict, fast tests
uv run poe fix        # format, autofix, type check
uv run poe coverage   # fast tests with coverage (floor 87 %)
```

Architecture: DDD + hexagonal, one package per context (`domain/ · application/ · adapters/`), vendor
SDKs only in adapters. Rules for contributors and agents are in [AGENTS.md](AGENTS.md).

Datasets and trained weights are never committed; models will be downloaded with `vlts models pull`.

## License

[MIT](LICENSE)
