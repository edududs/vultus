"""GPU-02, GPU-03, DET-06 (load): ONNX Runtime sessions on verified model files, CUDA first, CPU fallback."""

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import numpy as np
import pytest

from tests.onnx_models import end2end_detector, install
from vultus.shared.adapters.onnx_runtime import (
    CPU,
    CPU_ONLY,
    CUDA,
    CUDA_FIRST,
    _prepare_runtime,  # pyright: ignore[reportPrivateUsage] - re-armed around the stand-in runtime
    fallback_warning,
    model_session,
    open_session,
    ort,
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


def test_a_session_opens_on_any_model_path_and_names_its_tensors(tmp_path: Path) -> None:
    path = tmp_path / "anywhere" / "model.onnx"
    path.parent.mkdir()
    path.write_bytes(end2end_detector(64, DETS, LABELS))

    session = open_session(path, name="detector", hint="run: vlts train", providers=CPU_ONLY)

    assert session.get_providers() == [CPU]
    assert [node.name for node in session.get_inputs()] == ["input"]
    assert [node.name for node in session.get_outputs()] == ["dets", "labels"]


def test_an_unloadable_file_at_a_path_is_corrupt_with_the_callers_hint(tmp_path: Path) -> None:
    path = tmp_path / "expression.onnx"
    path.write_bytes(b"not an onnx model")

    with pytest.raises(CorruptModelError) as caught:
        open_session(path, name="ferplus-cnn", hint="run: vlts train", providers=CPU_ONLY)

    message = str(caught.value)
    assert message.startswith(f"model ferplus-cnn at {path} cannot be loaded (")
    assert message.endswith("; run: vlts train")


class Options(Protocol):
    log_severity_level: int


class CpuOnlySession:
    """What ORT hands back when CUDA is asked for but cannot load: a session on the CPU. Keeps what it got."""

    opened: list[tuple[str, int, list[str]]] = []  # noqa: RUF012 - test-local registry

    def __init__(self, path: str, sess_options: Options, *, providers: list[str]) -> None:
        CpuOnlySession.opened.append((path, sess_options.log_severity_level, providers))

    def get_providers(self) -> list[str]:
        return [CPU]


@pytest.fixture
def runtime_preparation(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Records the once-per-process preparation instead of loading the CUDA DLLs; re-armed around the test."""
    calls: list[str] = []

    def set_default_logger_severity(level: int) -> None:
        calls.append(f"severity {level}")

    monkeypatch.setattr(ort, "set_default_logger_severity", set_default_logger_severity)
    monkeypatch.setattr(ort, "preload_dlls", lambda: calls.append("preload"))
    _prepare_runtime.cache_clear()
    yield calls
    _prepare_runtime.cache_clear()


def test_a_session_that_falls_back_to_the_cpu_logs_one_warning_and_keeps_ort_quiet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runtime_preparation: list[str],
) -> None:
    CpuOnlySession.opened.clear()
    monkeypatch.setattr(ort, "InferenceSession", CpuOnlySession)
    asset = synthetic(tmp_path)

    with caplog.at_level(logging.WARNING):
        session = model_session(asset, tmp_path, CUDA_FIRST)

    assert session.get_providers() == [CPU]
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.WARNING, "model detector runs on the CPU: CUDA is unavailable (see vlts doctor)")
    ]
    assert CpuOnlySession.opened == [(str(asset.path_in(tmp_path)), 3, list(CUDA_FIRST))]  # errors only
    assert runtime_preparation == ["severity 3", "preload"]  # ORT's own logger: errors only


@pytest.mark.heavy
def test_cuda_is_really_active_on_the_gpu(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        session = model_session(synthetic(tmp_path), tmp_path)

    assert session.get_providers()[0] == CUDA
    assert caplog.records == []


def test_a_session_opened_by_path_that_falls_back_to_the_cpu_logs_the_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runtime_preparation: list[str],
) -> None:
    CpuOnlySession.opened.clear()
    monkeypatch.setattr(ort, "InferenceSession", CpuOnlySession)
    path = tmp_path / "ferplus-cnn.onnx"

    with caplog.at_level(logging.WARNING):
        open_session(path, name="ferplus-cnn", hint="run: vlts train")

    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.WARNING, "model ferplus-cnn runs on the CPU: CUDA is unavailable (see vlts doctor)")
    ]
    assert CpuOnlySession.opened == [(str(path), 3, list(CUDA_FIRST))]  # CUDA first by default
    assert runtime_preparation == ["severity 3", "preload"]
