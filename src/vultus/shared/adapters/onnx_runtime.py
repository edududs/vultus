"""ONNX Runtime sessions for every model Vultus runs (AD-005): CUDA first, CPU when CUDA cannot load.

`get_available_providers()` lists CUDA even when its DLLs are missing, and the session then silently runs on
the CPU (M2 spike). So the CUDA 13 / cuDNN 9 DLLs are preloaded once, before the first session, and GPU use is
judged by the providers the session actually got. This module is the only place that calls `preload_dlls()`.
"""

import logging
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import onnxruntime  # pyright: ignore[reportMissingTypeStubs] - ships no stubs; typed by `_Runtime` below
from numpy.typing import NDArray

from vultus.shared.domain import CorruptModelError, ModelAsset, pull_hint

from .model_files import require_model

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"
CUDA_FIRST = (CUDA, CPU)
CPU_ONLY = (CPU,)
_ERRORS_ONLY = 3
"""ORT severity: errors and fatals. Its warnings about missing DLLs are replaced by our one warning."""

logger = logging.getLogger(__name__)


class OnnxInput(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def shape(self) -> Sequence[int | str | None]: ...


class OnnxSession(Protocol):
    """The slice of `onnxruntime.InferenceSession` Vultus uses."""

    def run(
        self, output_names: Sequence[str] | None, input_feed: Mapping[str, NDArray[np.float32]]
    ) -> Sequence[object]: ...
    def get_inputs(self) -> Sequence[OnnxInput]: ...
    def get_outputs(self) -> Sequence[OnnxInput]: ...
    def get_providers(self) -> list[str]: ...


class _Options(Protocol):
    log_severity_level: int


class _Runtime(Protocol):
    """The slice of the `onnxruntime` module Vultus uses."""

    __version__: str

    def set_default_logger_severity(self, level: int, /) -> None: ...
    def preload_dlls(self) -> None: ...
    def SessionOptions(self) -> _Options: ...  # noqa: N802 - the library's name
    def InferenceSession(  # noqa: N802 - the library's name
        self, path: str, sess_options: _Options, *, providers: list[str]
    ) -> OnnxSession: ...


ort = cast("_Runtime", onnxruntime)


@cache
def _prepare_runtime() -> None:
    """Once per process: quiet ORT's own logger and load the CUDA DLLs (from torch or the NVIDIA wheels)."""
    ort.set_default_logger_severity(_ERRORS_ONLY)
    try:
        ort.preload_dlls()
    except Exception:
        logger.debug("onnxruntime.preload_dlls() failed", exc_info=True)


def fallback_warning(name: str, requested: Sequence[str], active: Sequence[str]) -> str | None:
    """The warning to log when CUDA was asked for and the session did not get it (GPU-03), else `None`."""
    if CUDA in requested and (not active or active[0] != CUDA):
        return f"model {name} runs on the CPU: CUDA is unavailable (see vlts doctor)"
    return None


def open_session(path: Path, *, name: str, hint: str, providers: Sequence[str] = CUDA_FIRST) -> OnnxSession:
    """A session on the model file at `path`, already resolved and checked by the caller. A file ONNX Runtime
    cannot load raises `CorruptModelError` naming `name`, `path` and ending with `hint`."""
    if CUDA in providers:
        _prepare_runtime()
    options = ort.SessionOptions()
    options.log_severity_level = _ERRORS_ONLY
    try:
        session = ort.InferenceSession(str(path), options, providers=list(providers))
    except Exception as error:
        msg = f"model {name} at {path} cannot be loaded ({error}); {hint}"
        raise CorruptModelError(msg) from error
    if (warning := fallback_warning(name, providers, session.get_providers())) is not None:
        logger.warning(warning)
    return session


def model_session(asset: ModelAsset, models_dir: Path, providers: Sequence[str] = CUDA_FIRST) -> OnnxSession:
    """A session on the verified file of `asset` (`MissingModelError` / `CorruptModelError` otherwise)."""
    path = require_model(asset, models_dir)
    return open_session(path, name=asset.name, hint=pull_hint(asset.name), providers=providers)
