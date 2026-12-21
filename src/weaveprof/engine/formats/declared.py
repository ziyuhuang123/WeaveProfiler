"""Installed dependency metadata shared by `doctor` and `seal`.

Responsible for: naming the engine's core packages, reading packaging metadata
for `seal`, reporting the Python interpreter version, and evaluating known
high-risk Python/library version warnings.
Not responsible for: refusing runs or judging how the engine was installed.
"""

import sys
from collections.abc import Mapping
from importlib import metadata
from typing import Any

from packaging.markers import InvalidMarker, UndefinedComparison, UndefinedEnvironmentName
from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version

# Core runtime dependencies inspected objectively by `doctor`. Kept here in the
# descriptions layer so orchestration modules never name a frontend library.
CORE_PACKAGES: tuple[str, ...] = (
    "pydantic",
    "numpy",
    "tree-sitter",
    "tree-sitter-cpp",
    "matplotlib",
    "packaging",
)

# Known high-risk version floors on Python >= 3.14 (reported as warnings only).
PY314_FLOORS: tuple[tuple[str, str, str], ...] = (
    (
        "numpy",
        "2.3.5",
        "numpy {found} on Python {python} can return wrong array results (requires >=2.3.5)",
    ),
    (
        "matplotlib",
        "3.10.9",
        "matplotlib {found} on Python {python} can fail while drawing figures (requires >=3.10.9)",
    ),
)

NO_EXTRA = {"extra": ""}

UNREADABLE = (
    InvalidRequirement,
    InvalidMarker,
    UndefinedComparison,
    UndefinedEnvironmentName,
)


def python_version() -> str:
    """The interpreter running this engine, as three numbers."""
    return sys.version.split()[0]


def version_warnings(py_version: str, installed: Mapping[str, str | None]) -> list[str]:
    """Return warnings only for known high-risk Python >= 3.14 library combinations."""
    try:
        if Version(py_version) < Version("3.14"):
            return []
    except InvalidVersion:
        return []
    warnings: list[str] = []
    for name, floor, template in PY314_FLOORS:
        found = installed.get(name)
        if not found:
            continue
        try:
            if Version(found) < Version(floor):
                warnings.append(template.format(found=found, python=py_version))
        except InvalidVersion:
            continue
    return warnings


def dependencies(dist: metadata.Distribution) -> list[dict[str, Any]]:
    """Every dependency `dist` declares that applies on this interpreter.

    Retained as a lightweight metadata reader for `seal`. Optional extra
    dependencies are included only when installed.
    """
    extras = list(dist.metadata.get_all("Provides-Extra") or [])
    wants = [Requirement(raw) for raw in (dist.requires or [])]
    found: list[dict[str, Any]] = []
    for want in wants:
        optional = False
        if want.marker is not None and not want.marker.evaluate(NO_EXTRA):
            if not any(want.marker.evaluate({"extra": extra}) for extra in extras):
                continue
            optional = True
        try:
            have: str | None = metadata.version(want.name)
        except metadata.PackageNotFoundError:
            have = None
        if optional and have is None:
            continue
        ok = have is not None and want.specifier.contains(have, prereleases=True)
        found.append(
            {
                "name": want.name,
                "needed": str(want.specifier) or "any version",
                "found": have,
                "ok": ok,
                "tested": False,
                "optional": optional,
            }
        )
    return found
