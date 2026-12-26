"""Platforms: device descriptions, vendor implementations, and hardware detection (Spec 9).

Responsible for: loading device descriptions (built-in JSONs or user-supplied via
`WEAVEPROF_PLATFORM_FILE`), finding the vendor implementation, detecting local
devices with generic architecture fallback, and locating vendor tools.
Not responsible for: policy or presentation (handled by `doctor` and `pipeline`).
"""

import os
from importlib import resources
from pathlib import Path

from weaveprof.backends.amd.backend import Amd
from weaveprof.backends.ascend.backend import Ascend
from weaveprof.backends.base import Detection, Platform, Tool, Vendor
from weaveprof.backends.nvidia.backend import Nvidia
from weaveprof.backends.ppu.backend import Ppu

# Ppu first: its listing only claims ZW-M890P, so the generic SM89 fallback of the
# NVIDIA backend can never win on a machine whose listing names that device.
VENDORS: tuple[Vendor, ...] = (Ppu(), Amd(), Ascend(), Nvidia())
PLATFORM_FILE_ENV = "WEAVEPROF_PLATFORM_FILE"


def _descriptions():
    """Index packaged profiles by their stable, unqualified model names."""
    root = resources.files(__package__)
    profiles = {}
    for directory in root.iterdir():
        if not directory.is_dir() or directory.name.startswith("_"):
            continue
        for file in directory.iterdir():
            if not file.is_file() or not file.name.endswith(".json"):
                continue
            name = file.name.removesuffix(".json")
            if name in profiles:
                raise ValueError(f"duplicate device description {name!r}")
            profiles[name] = file
    return profiles


def load(name: str) -> Platform:
    """Load a built-in model without requiring the caller to know its vendor."""
    file = _descriptions().get(name)
    if file is None:
        raise ValueError(f"no device description named {name!r}")
    return Platform.model_validate_json(file.read_text(encoding="utf-8"), by_name=False)


def load_file(path: Path) -> Platform:
    """Load and validate a user-supplied device description JSON file."""
    platform = Platform.model_validate_json(path.read_text(encoding="utf-8"), by_name=False)
    vendor_of(platform)
    return platform


def known() -> tuple[str, ...]:
    """Sorted stems of all built-in device description JSON files."""
    return tuple(sorted(_descriptions()))


def vendor_of(platform: Platform) -> Vendor:
    """Return the Vendor implementation matching `platform.vendor`."""
    vendors = {vendor.name: vendor for vendor in VENDORS}
    if platform.vendor not in vendors:
        raise ValueError(
            f"device {platform.name!r} names vendor {platform.vendor!r}; known: {sorted(vendors)}"
        )
    return vendors[platform.vendor]


def detect() -> Detection:
    """Detect devices on this machine and match them to a Platform description.

    If `WEAVEPROF_PLATFORM_FILE` is set, that JSON description is loaded directly.
    Otherwise each vendor is queried in turn: an exact whole-word model match wins,
    and if none matches, the vendor's generic architecture fallback is tried.
    Never raises and never elevates privileges.
    """
    descriptions = tuple(load(name) for name in known())
    names = tuple(description.name for description in descriptions)
    custom = os.environ.get(PLATFORM_FILE_ENV)
    if custom:
        gpus: tuple = ()
        for vendor in VENDORS:
            found = tuple(vendor.gpus())
            if found:
                gpus = found
                break
        try:
            platform = load_file(Path(custom))
        except (OSError, ValueError) as error:
            return Detection(
                platform=None,
                why=f"failed to load {PLATFORM_FILE_ENV}={custom}: {error}",
                known=names,
                gpus=gpus,
            )
        return Detection(
            platform=platform,
            why=f"loaded from {PLATFORM_FILE_ENV}={custom}",
            known=names,
            gpus=gpus,
        )

    reasons = []
    for vendor in VENDORS:
        gpus = tuple(vendor.gpus())
        mine = tuple(d for d in descriptions if d.vendor == vendor.name)
        name, why = vendor.platform_name(gpus, mine)
        if gpus:
            if name is not None:
                matched = next((d for d in mine if d.name == name), None)
                if matched is not None:
                    override = getattr(vendor, "override_compute_units", None)
                    if callable(override):
                        updated, sms = override(matched, gpus)
                        if sms is not None and sms != matched.compute_units:
                            why = f"{why} ({sms} SMs from driver)"
                        matched = updated
                return Detection(platform=matched, why=why, known=names, gpus=gpus)
            if "are all in" in why:
                return Detection(platform=None, why=why, known=names, gpus=gpus)
            fallback, fb_why = vendor.fallback_platform(gpus)
            if fallback is not None:
                return Detection(platform=fallback, why=fb_why, known=names, gpus=gpus)
            return Detection(platform=None, why=f"{why}; {fb_why}", known=names, gpus=gpus)
        reasons.append(why)
    return Detection(platform=None, why="; ".join(reasons), known=names, gpus=())


def tools(preferred_vendor: str | None = None) -> tuple[Tool, ...]:
    """External tools required by the engine, one per role across vendors.

    When `preferred_vendor` names the detected platform's vendor, vendor-specific roles
    (`compiler`, `disassembler`, `collector`) come exclusively from that vendor so a
    missing collector is never masked by another vendor's tool on PATH.
    """
    if preferred_vendor:
        found: dict[str, Tool] = {}
        for vendor in VENDORS:
            if vendor.name == preferred_vendor:
                for tool in vendor.tools():
                    found[tool.role] = tool
        if "c_compiler" not in found or not found["c_compiler"].path:
            for vendor in VENDORS:
                for tool in vendor.tools():
                    if tool.role == "c_compiler" and tool.path:
                        found["c_compiler"] = tool
                        break
        return tuple(found.values())
    found = {}
    for vendor in VENDORS:
        for tool in vendor.tools():
            if tool.role not in found or (tool.path and not found[tool.role].path):
                found[tool.role] = tool
    return tuple(found.values())
