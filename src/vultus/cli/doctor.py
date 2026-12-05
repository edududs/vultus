"""`vlts doctor`: what Vultus can use on this machine (FR-11). A report, never a gate: always exits 0."""

import importlib
import importlib.metadata
import importlib.util
import platform
from collections.abc import Callable, Sequence

import cv2
import typer

from vultus.capture.adapters.hardware.probe import CameraInfo, MonitorInfo, monitors, openable_cameras
from vultus.output.adapters.hardware.capture_exclusion import exclusion_support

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


def doctor() -> None:
    """Report Python, libraries, cameras, monitors, screen-capture exclusion and ONNX Runtime."""
    for line in report(PROBES):
        typer.echo(line)
