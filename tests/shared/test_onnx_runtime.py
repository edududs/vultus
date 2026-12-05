"""GPU-02, GPU-03, DET-06 (load): ONNX Runtime sessions on verified model files, CUDA first, CPU fallback."""

import logging
from pathlib import Path

import numpy as np
import pytest

from tests.onnx_models import end2end_detector, install
from vultus.shared.adapters.onnx_runtime import (
    CPU,
    CPU_ONLY,
    CUDA,
    CUDA_FIRST,
    fallback_warning,
    model_session,
)
from vultus.shared.domain import CorruptModelError, ModelAsset

ASSET = ModelAsset("detector", "https://example.org/d.zip", "a" * 64, "d.onnx", "Apache-2.0")
DETS = np.array([[10, 20, 30, 40, 0.9]], dtype=np.float32)
LABELS = np.array([0], dtype=np.int64)


def synthetic(models_dir: Path) -> ModelAsset:
    return install(ASSET, models_dir, end2end_detector(64, DETS, LABELS))


def test_a_cpu_session_runs_the_verified_model_on_the_cpu(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        session = model_session(synthetic(tmp_path), tmp_path, CPU_ONLY)

    assert session.get_providers() == [CPU]
    dets, labels = session.run(None, {"input": np.zeros((1, 3, 64, 64), np.float32)})
    np.testing.assert_array_equal(np.asarray(dets), DETS.reshape(1, 1, 5))
    np.testing.assert_array_equal(np.asarray(labels), LABELS.reshape(1, 1))
    assert caplog.records == []


def test_a_file_that_is_not_onnx_is_a_corrupt_model_with_the_pull_hint(tmp_path: Path) -> None:
    asset = install(ASSET, tmp_path, b"not an onnx model")

    with pytest.raises(CorruptModelError) as caught:
        model_session(asset, tmp_path, CPU_ONLY)

    assert str(asset.path_in(tmp_path)) in str(caught.value)
    assert str(caught.value).endswith("run: vlts models pull detector")


def test_cuda_asked_for_but_not_obtained_is_one_warning_naming_the_model() -> None:
    warning = fallback_warning("detector", CUDA_FIRST, [CPU])

    assert warning == "model detector runs on the CPU: CUDA is unavailable (see vlts doctor)"


@pytest.mark.parametrize(("requested", "active"), [(CUDA_FIRST, [CUDA, CPU]), (CPU_ONLY, [CPU])])
def test_no_warning_when_the_session_got_what_was_asked(
    requested: tuple[str, ...], active: list[str]
) -> None:
    assert fallback_warning("detector", requested, active) is None


@pytest.mark.heavy
def test_cuda_is_really_active_on_the_gpu(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        session = model_session(synthetic(tmp_path), tmp_path)

    assert session.get_providers()[0] == CUDA
    assert caplog.records == []
