"""`vlts doctor`: what Vultus can use on this machine (FR-11). A report, never a gate: always exits 0."""

import importlib
import importlib.metadata
import importlib.util
import platform
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import typer

from vultus.capture.adapters.hardware.probe import CameraInfo, MonitorInfo, monitors, openable_cameras
from vultus.cli.models import CATALOGUE
from vultus.cli.options import ModelsDir
from vultus.output.adapters.hardware.capture_exclusion import exclusion_support
from vultus.shared.adapters.model_files import DEFAULT_MODELS_DIR, HttpsModelFiles
from vultus.shared.application.ports import ModelFiles
from vultus.shared.domain import MissingModelError, ModelCatalogue, pull_hint
from vultus.tracking.adapters.models import PERSON_DETECTOR

if TYPE_CHECKING:
    from vultus.shared.adapters.onnx_runtime import OnnxSession

type Probe = tuple[str, Callable[[], str]]

LABEL_WIDTH = 20


def report(probes: Sequence[Probe]) -> list[str]:
    """One line per probe, in order. A probe that raises reads `error: ...`; the others still run."""
    lines: list[str] = []
    for label, probe in probes:
        try:
            value = probe()
        except Exception as error:  # noqa: BLE001 - a broken probe must not hide the rest of the report (DOC-02)
            value = f"error: {error}"
        lines.append(f"{label:<{LABEL_WIDTH}}{value}")
    return lines


def package_version(name: str) -> Callable[[], str]:
    return lambda: importlib.metadata.version(name)


def cameras_status(probe: Callable[[], Sequence[CameraInfo]] = openable_cameras) -> str:
    cameras = probe()
    return ", ".join(f"{camera.index} ({camera.width}x{camera.height})" for camera in cameras) or "none"


def monitors_status(probe: Callable[[], Sequence[MonitorInfo]] = monitors) -> str:
    return (
        ", ".join(
            f"{monitor.number}: {monitor.width}x{monitor.height} at ({monitor.left}, {monitor.top})"
            + (" primary" if monitor.primary else "")
            for monitor in probe()
        )
        or "none"
    )


def exclusion_status() -> str:
    reason = exclusion_support()
    return "available" if reason is None else f"unavailable: {reason}"


def onnx_runtime_status(module_name: str = "onnxruntime") -> str:
    """Version and execution providers (CUDA means the GPU is usable), or `not installed`."""
    if importlib.util.find_spec(module_name) is None:
        return "not installed"
    runtime = importlib.import_module(module_name)
    providers: list[object] = list(runtime.get_available_providers())
    return f"{runtime.__version__} ({', '.join(map(str, providers))})"


def models_status(catalogue: ModelCatalogue, files: ModelFiles) -> str:
    """Each catalogued model and whether it is present, missing or corrupt (GPU-04)."""
    return ", ".join(f"{asset.name} {files.status(asset).value}" for asset in catalogue.assets) or "none"


def inference_status(open_session: Callable[[], "OnnxSession"]) -> str:
    """The providers a real session on the person model uses, CUDA first when the GPU really works (GPU-04).

    `get_available_providers()` would list CUDA even when its DLLs cannot load (M2 spike)."""
    try:
        session = open_session()
    except MissingModelError:
        return f"not checked: {pull_hint(PERSON_DETECTOR.name)}"
    return ", ".join(session.get_providers())


def _person_session(models_dir: Path) -> "OnnxSession":
    from vultus.shared.adapters.onnx_runtime import model_session  # noqa: PLC0415 - ORT only when probed

    return model_session(PERSON_DETECTOR, models_dir)


def model_probes(models_dir: Path) -> tuple[Probe, ...]:
    return (
        ("models", lambda: models_status(CATALOGUE, HttpsModelFiles(models_dir))),
        ("inference", lambda: inference_status(lambda: _person_session(models_dir))),
    )


PROBES: tuple[Probe, ...] = (
    ("python", platform.python_version),
    ("vultus", package_version("vultus")),
    ("numpy", package_version("numpy")),
    ("opencv-python", package_version("opencv-python")),
    ("mss", package_version("mss")),
    ("opencv gui", cv2.currentUIFramework),
    ("cameras", cameras_status),
    ("monitors", monitors_status),
    ("capture exclusion", exclusion_status),
    ("onnx runtime", onnx_runtime_status),
)


def doctor(models_dir: ModelsDir = DEFAULT_MODELS_DIR) -> None:
    """Report Python, libraries, cameras, monitors, screen-capture exclusion, ONNX Runtime and models."""
    for line in report((*PROBES, *model_probes(models_dir))):
        typer.echo(line)
