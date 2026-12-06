"""Layer rules (AD-003): the core of each context imports only the stdlib, numpy and the layers beneath
it; vendor SDKs live in `adapters/` (and the `cli/` composition root); `typing.Any` lives nowhere.

Every rule is a pure function over source text, so the self-tests below prove it can fail (ARC-04).
"""

import ast
import sys
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = "vultus"
PACKAGE = Path(__file__).resolve().parents[1] / "src" / ROOT
SHARED = "shared"
ORCHESTRATOR = "runtime"
"""The one context whose application may drive the others, through their ports and domain types."""
CLI = "cli"
CONTEXTS = (SHARED, "capture", "tracking", "face", "learning", ORCHESTRATOR, "output")
LAYERS = {"domain": ("domain",), "application": ("domain", "application")}
"""Each core layer and the layers of the same context (and of the shared kernel) it may import."""
CORE_LIBRARIES = frozenset({"numpy"})
LIBRARY_DOORS: dict[str, frozenset[str]] = {f"{ROOT}.tracking.domain.assignment": frozenset({"scipy"})}
"""Pure-computation libraries the core may use, each through one named module and nowhere else: `scipy` for
the tracker's Hungarian assignment (M3)."""


# --- Rules ------------------------------------------------------------------------------------------


def imported(source: str, module: str) -> Iterator[str]:
    """Every name `source` imports, absolute: `import a.b` -> `a.b`; `from a import b` -> `a.b`."""
    package = module.rsplit(".", 1)[0]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = resolve_name("." * node.level + base, package)
            yield from (f"{base}.{alias.name}" for alias in node.names)


def within(name: str, prefixes: set[str] | frozenset[str]) -> bool:
    return any(name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes)


def is_library(name: str, libraries: set[str] | frozenset[str]) -> bool:
    top = name.split(".", maxsplit=1)[0]
    return top in sys.stdlib_module_names or top in libraries


def core_violations(source: str, module: str, context: str, layer: str) -> list[str]:
    """ARC-01, ARC-02: a core layer imports the stdlib, numpy, a door, its own layers beneath and the
    shared kernel's. `runtime.application` may also import other contexts' ports and domain types."""
    permitted = {f"{ROOT}.{owner}.{beneath}" for owner in (context, SHARED) for beneath in LAYERS[layer]}
    if (context, layer) == (ORCHESTRATOR, "application"):
        permitted |= {
            f"{ROOT}.{other}.{part}" for other in CONTEXTS for part in ("domain", "application.ports")
        }
    libraries = CORE_LIBRARIES | LIBRARY_DOORS.get(module, frozenset())
    return [
        name
        for name in imported(source, module)
        if not is_library(name, libraries) and not within(name, permitted)
    ]


def vendor_violations(source: str, module: str) -> list[str]:
    """Outside `adapters/` and `cli/`, nothing but the stdlib, numpy, a door and Vultus itself."""
    libraries = CORE_LIBRARIES | LIBRARY_DOORS.get(module, frozenset())
    return [
        name
        for name in imported(source, module)
        if not is_library(name, libraries) and not within(name, {ROOT})
    ]


SHARED_ADAPTERS = f"{ROOT}.{SHARED}.adapters"
"""Shared infrastructure (verified downloads, hashing, the ONNX Runtime session): every adapter may use it
(AD-003 amendment, M2). The core layers still may not: `core_violations` refuses any adapter."""


def adapter_violations(source: str, module: str) -> list[str]:
    """ARC-03: only the composition root reaches into another context's adapters; the shared kernel's
    adapters are open to every adapter."""
    parts = module.split(".")
    if parts[1] == CLI:
        return []
    allowed = {f"{ROOT}.{parts[1]}.adapters", SHARED_ADAPTERS}
    return [
        name
        for name in imported(source, module)
        if name.startswith(f"{ROOT}.") and "adapters" in name.split(".")[2:3] and not within(name, allowed)
    ]


TYPING_MODULES = frozenset({"typing", "typing_extensions"})


def any_violations(source: str) -> list[str]:
    """ARC-05: `typing.Any` is never imported nor referenced, under any alias."""
    tree = ast.parse(source)
    aliases = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name in TYPING_MODULES
    }
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in TYPING_MODULES:
            found.extend(f"{node.module}.Any" for alias in node.names if alias.name == "Any")
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == "Any"
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
        ):
            found.append(f"{node.value.id}.Any")
    return found


# --- The tree ---------------------------------------------------------------------------------------


def modules() -> list[tuple[Path, str]]:
    return [
        (path, ".".join((ROOT, *path.relative_to(PACKAGE).with_suffix("").parts)))
        for path in sorted(PACKAGE.rglob("*.py"))
    ]


def report(path: Path, names: list[str]) -> str:
    return f"{path.relative_to(PACKAGE.parent)} imports {', '.join(names)}"


MODULES = modules()


@pytest.mark.parametrize(("context", "layer"), [(context, layer) for context in CONTEXTS for layer in LAYERS])
def test_core_layers_import_only_what_they_may(context: str, layer: str) -> None:
    directory = PACKAGE / context / layer
    assert directory.is_dir(), f"{directory} is missing: the guard would pass vacuously"
    for path in directory.rglob("*.py"):
        module = ".".join((ROOT, *path.relative_to(PACKAGE).with_suffix("").parts))
        found = core_violations(path.read_text(encoding="utf-8"), module, context, layer)
        assert not found, report(path, found)


def test_vendor_sdks_are_imported_only_in_adapters_and_the_cli() -> None:
    for path, module in MODULES:
        if module.split(".")[1] == CLI or "adapters" in module.split("."):
            continue
        found = vendor_violations(path.read_text(encoding="utf-8"), module)
        assert not found, report(path, found)


def test_only_the_cli_reaches_into_another_contexts_adapters() -> None:
    for path, module in MODULES:
        found = adapter_violations(path.read_text(encoding="utf-8"), module)
        assert not found, report(path, found)


def test_typing_any_is_used_nowhere() -> None:
    for path, _ in MODULES:
        found = any_violations(path.read_text(encoding="utf-8"))
        assert not found, report(path, found)


@pytest.mark.parametrize("context", CONTEXTS)
def test_every_context_has_domain_application_and_adapters(context: str) -> None:
    for layer in ("domain", "application", "adapters"):
        assert (PACKAGE / context / layer).is_dir(), f"{context}/{layer} is missing"


def test_cli_is_composition_only() -> None:
    """`cli` is not a context: no vocabulary, no rules, only wiring. A core there means it became one."""
    packages = {child.name for child in (PACKAGE / CLI).iterdir() if child.is_dir()}
    assert not packages & {"domain", "application"}


# --- Self-tests: the guard cannot silently pass (ARC-04) --------------------------------------------


def test_core_guard_detects_deliberate_violations() -> None:
    assert core_violations("import cv2", f"{ROOT}.face.domain.face", "face", "domain") == ["cv2"]
    assert core_violations(
        "import onnxruntime as ort", f"{ROOT}.face.application.ports", "face", "application"
    )
    assert core_violations("from torch import nn", f"{ROOT}.learning.domain.sample", "learning", "domain")
    assert core_violations("import scipy", f"{ROOT}.tracking.domain.detection", "tracking", "domain")
    # another context, or a layer above, from a domain (ARC-02)
    assert core_violations(
        f"from {ROOT}.face.application import ports", f"{ROOT}.tracking.domain.x", "tracking", "domain"
    )
    assert core_violations(
        f"from {ROOT}.face.adapters import yunet", f"{ROOT}.tracking.domain.x", "tracking", "domain"
    )
    assert core_violations(
        f"from {ROOT}.face.domain import Face", f"{ROOT}.tracking.domain.x", "tracking", "domain"
    )
    assert core_violations("from ..application import ports", f"{ROOT}.face.domain.face", "face", "domain")
    assert core_violations(
        "from ..adapters import yunet", f"{ROOT}.face.application.ports", "face", "application"
    )
    assert core_violations(f"from {ROOT}.cli import app", f"{ROOT}.shared.domain.frame", SHARED, "domain")
    # the orchestrator's exception is narrow: ports and domain only, application layer only
    assert core_violations(
        f"from {ROOT}.face.application.detect import x",
        f"{ROOT}.runtime.application.run",
        ORCHESTRATOR,
        "application",
    )
    assert core_violations(
        f"from {ROOT}.face.adapters import yunet",
        f"{ROOT}.runtime.application.run",
        ORCHESTRATOR,
        "application",
    )
    assert core_violations(
        f"from {ROOT}.face.domain import Face", f"{ROOT}.runtime.domain.stats", ORCHESTRATOR, "domain"
    )


def test_core_guard_accepts_the_allowed_imports() -> None:
    domain = (
        "import math\nimport numpy as np\nfrom numpy.typing import NDArray\nfrom .errors import VultusError\n"
        f"from {ROOT}.shared.domain import BoundingBox\nfrom {ROOT}.face import domain\n"
    )
    assert not core_violations(domain, f"{ROOT}.face.domain.face", "face", "domain")
    application = f"from ..domain import Face\nfrom . import ports\nfrom {ROOT}.shared.application import x\n"
    assert not core_violations(application, f"{ROOT}.face.application.use", "face", "application")
    orchestration = (
        f"from {ROOT}.capture.application.ports import FrameSource\nfrom {ROOT}.face.domain import Face\n"
    )
    assert not core_violations(orchestration, f"{ROOT}.runtime.application.run", ORCHESTRATOR, "application")


def test_a_library_door_opens_for_its_module_only(monkeypatch: pytest.MonkeyPatch) -> None:
    door = f"{ROOT}.tracking.domain.assignment"
    monkeypatch.setitem(LIBRARY_DOORS, door, frozenset({"scipy"}))
    source = "from scipy.optimize import linear_sum_assignment\n"

    assert not core_violations(source, door, "tracking", "domain")
    assert core_violations(source, f"{ROOT}.tracking.domain.detection", "tracking", "domain")


def test_vendor_guard_detects_sdks_outside_adapters() -> None:
    assert vendor_violations("import typer", f"{ROOT}.__init__") == ["typer"]
    assert vendor_violations("import mss", f"{ROOT}.capture.__init__") == ["mss"]
    assert not vendor_violations(
        "import importlib.metadata\nimport numpy\nfrom vultus import x", f"{ROOT}.__init__"
    )


def test_adapter_guard_detects_cross_context_adapter_imports() -> None:
    assert adapter_violations(f"from {ROOT}.face.adapters import yunet", f"{ROOT}.tracking.adapters.rtm") == [
        f"{ROOT}.face.adapters.yunet"
    ]
    assert adapter_violations(f"import {ROOT}.capture.adapters.webcam", f"{ROOT}.runtime.application.run")
    assert adapter_violations(f"from {ROOT}.output import adapters", f"{ROOT}.__init__")
    assert not adapter_violations(f"from {ROOT}.face.adapters import yunet", f"{ROOT}.cli.app")
    assert not adapter_violations("from .yunet import YuNet", f"{ROOT}.face.adapters.detector")
    assert not adapter_violations(f"from {ROOT}.face.adapters.yunet import YuNet", f"{ROOT}.face.adapters.x")


def test_every_adapter_may_use_the_shared_adapters_but_no_core_layer_may() -> None:
    shared = f"from {ROOT}.shared.adapters.download import download_verified"
    assert not adapter_violations(shared, f"{ROOT}.tracking.adapters.yolox")
    assert not adapter_violations(shared, f"{ROOT}.learning.adapters.ferplus")
    # only the shared kernel's adapters are open: another context's stay closed
    assert adapter_violations(f"from {ROOT}.face.adapters.yunet import YuNet", f"{ROOT}.tracking.adapters.y")
    assert adapter_violations(f"from {ROOT}.sharedx.adapters import y", f"{ROOT}.tracking.adapters.y")
    assert core_violations(shared, f"{ROOT}.tracking.domain.x", "tracking", "domain")
    assert core_violations(shared, f"{ROOT}.runtime.application.run", ORCHESTRATOR, "application")


def test_any_guard_detects_every_spelling_of_typing_any() -> None:
    assert any_violations("from typing import Any") == ["typing.Any"]
    assert any_violations("from typing import cast, Any as Anything") == ["typing.Any"]
    assert any_violations("from typing_extensions import Any") == ["typing_extensions.Any"]
    assert any_violations("import typing\nx: typing.Any") == ["typing.Any"]
    assert any_violations("import typing as t\nx: list[t.Any]") == ["t.Any"]
    assert not any_violations("from typing import Protocol\nimport typing\nx: typing.Protocol\nAny = 1")
