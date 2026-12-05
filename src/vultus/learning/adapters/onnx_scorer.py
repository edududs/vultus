from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import onnxruntime as ort  # pyright: ignore[reportMissingTypeStubs] - ships no stubs; typed by `_Session`
from numpy.typing import NDArray

from vultus.learning.application.errors import ModelLoadError
from vultus.learning.domain import ModelInterface

CPU = ("CPUExecutionProvider",)


class _Session(Protocol):
    """The slice of `onnxruntime.InferenceSession` this adapter uses."""

    def run(
        self, output_names: list[str], input_feed: Mapping[str, NDArray[np.float32]]
    ) -> Sequence[object]: ...


class OnnxExpressionScorer:
    """An exported expression model run by ONNX Runtime. M5 scores on CPU: the model is tiny and the CUDA
    execution provider is wired by M2 (AD-005)."""

    def __init__(
        self, path: Path, interface: ModelInterface | None = None, providers: Sequence[str] = CPU
    ) -> None:
        self._interface = interface or ModelInterface()
        if not path.is_file():
            msg = f"no model at {path}"
            raise ModelLoadError(msg)
        try:
            session = ort.InferenceSession(str(path), providers=list(providers))
        except Exception as error:
            msg = f"cannot load {path} as an ONNX model: {error}"
            raise ModelLoadError(msg) from error
        self._session = cast("_Session", session)

    def score(self, images: NDArray[np.uint8]) -> NDArray[np.float32]:
        faces = images.astype(np.float32)[:, np.newaxis, :, :]
        outputs = self._session.run([self._interface.output_name], {self._interface.input_name: faces})
        return np.asarray(outputs[0], dtype=np.float32)
