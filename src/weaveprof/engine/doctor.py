"""Orchestration: report objective facts about this machine (Spec 4.3, UI 3.4).

Responsible for: reporting the engine version and installed core dependencies,
detected GPUs and matching platform description, build tools, collector and
hardware mode availability, agent host registrations, sealing key presence,
and run directory disk usage.
Not responsible for: preparing the environment, running `sudo`, refusing runs,
writing configuration, or making permission decisions (Spec 5.3).

The report is a single compact JSON object printed on one line.
"""

import json
import os
import socket
import sys
from collections.abc import Mapping
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from weaveprof import backends
from weaveprof.backends.base import Detection, Tool
from weaveprof.engine import capture
from weaveprof.engine.formats import declared, paths
from weaveprof.engine.formats.vocab import HardwareMode
from weaveprof.integrations import hosts
from weaveprof.integrations.hosts.base import NAME, SKILL, Host

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

SCHEMA = 1
BUILD_ROLES = ("compiler", "disassembler", "c_compiler")
COLLECTOR = "collector"
OFF = "no hardware data is asked for"
NO_DESCRIPTION = "no device description matches this machine, so the modes cannot be told apart"
ACCESS_NOTE = (
    'mcp: "user" = wp is among this host\'s user-level MCP servers; null = it is not, at '
    "that level only (a host may hold one at other levels, which are not looked at). "
    "skill: whether wp's skill file is where this host would find it - the directory it "
    "reads user-level skills from, or, for a host that documents none, a directory of "
    "wp's own under that host's root which the file it always reads points at; null: "
    "this host has neither, so there is nowhere to look. "
    "key: where a seal is signed from and the bits it has now, never its contents."
)


def doctor() -> dict[str, Any]:
    """Collect objective environment facts. Never runs sudo or modifies files."""
    detection = backends.detect()
    vendor_name = detection.platform.vendor if detection.platform else None
    by_role = {tool.role: tool for tool in backends.tools(vendor_name)}
    return {
        "schema": SCHEMA,
        "host": socket.gethostname(),
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "engine": _engine(),
        "device": _device(detection),
        "build": {role: _tool(by_role.get(role)) for role in BUILD_ROLES},
        "hardware": _hardware(detection, by_role.get(COLLECTOR)),
        "access": _access(),
        "disk": _disk(),
    }


def line(facts: Mapping[str, Any]) -> str:
    """Serialize `facts` as a single compact JSON line."""
    return json.dumps(facts, separators=(",", ":"))


def _engine() -> dict[str, Any]:
    """Report Python, executable, weaveprof version (if installed), and core libraries."""
    try:
        own: str | None = metadata.version(NAME)
    except metadata.PackageNotFoundError:
        own = None
    packages: dict[str, str | None] = {}
    for name in declared.CORE_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    py = declared.python_version()
    return {
        NAME: own,
        "python": py,
        "executable": sys.executable,
        "dependencies": packages,
        "warnings": declared.version_warnings(py, packages),
    }


def _device(detection: Detection) -> dict[str, Any]:
    """Detected devices and matching platform description."""
    return {
        "platform": detection.platform.name if detection.platform else None,
        "compute_units": detection.platform.compute_units if detection.platform else None,
        "why": detection.why,
        "known": list(detection.known),
        "gpus": [
            {k: v for k, v in gpu.model_dump().items() if k != "processes_why" or v is not None}
            for gpu in detection.gpus
        ],
    }


def _hardware(detection: Detection, collector: Tool | None) -> dict[str, Any]:
    """Collector presence, root status, metric set support, and hardware mode availability.

    Never invokes `sudo`; checks modes via `capture.available(platform, mode)` and
    metric set support via `capture.check_metric_set(platform)`.
    """
    if detection.platform is None:
        unknown = {"available": None, "why": NO_DESCRIPTION}
        modes = {"trace": unknown, "direct": unknown, "sudo": unknown}
        metric_set: dict[str, Any] | None = None
    else:
        platform = detection.platform
        modes = {
            "trace": _mode(capture.available(platform, HardwareMode.OFF)),
            "direct": _mode(capture.available(platform, HardwareMode.DIRECT)),
            "sudo": _mode(capture.available(platform, HardwareMode.SUDO)),
        }
        metric_set = capture.check_metric_set(platform)
    return {
        "collector": _tool(collector),
        "is_root": os.geteuid() == 0,
        "off": {"available": True, "why": OFF},
        **modes,
        "metric_set": metric_set,
    }


def _mode(answer: tuple[bool, str]) -> dict[str, Any]:
    available, why = answer
    return {"available": available, "why": why}


def _tool(tool: Tool | None) -> dict[str, Any] | None:
    """One external program without its role key, or None if not applicable."""
    return None if tool is None else {"name": tool.name, "path": tool.path, "version": tool.version}


def _access() -> dict[str, Any]:
    """Agent host registrations and sealing key status."""
    hosts_seen = [_host(hosts.load(name)) for name in hosts.known()]
    return {
        "hosts": hosts_seen,
        "key": _key(),
        "note": ACCESS_NOTE,
    }


def _key() -> dict[str, Any]:
    """Where the sealing key lives, whether it is present, and its mode bits (never contents)."""
    where = paths.seal_key()
    try:
        present = where.is_file() and not where.is_symlink()
        mode = f"{where.stat().st_mode & 0o777:04o}" if present else None
    except OSError:
        present, mode = False, None
    return {"path": str(where), "present": present, "mode": mode}


def _host(host: Host) -> dict[str, Any]:
    """One agent host: config path, MCP registration, and skill presence."""
    root = hosts.root(host)
    config = root / host.config
    return {
        "name": host.name,
        "config": str(config),
        "config_exists": config.is_file(),
        "mcp": "user" if _registered(host, config) else None,
        "skill": _skill(host, root),
    }


def _skill(host: Host, root: Path) -> bool | None:
    """Whether wp's skill file is present where this host looks for it."""
    if host.skill_dir:
        return (root / host.skill_dir / SKILL).is_file()
    if host.instructions:
        return (root / SKILL).is_file()
    return None


def _registered(host: Host, config: Path) -> bool:
    """Whether wp is registered among this host's user-level MCP servers."""
    try:
        if host.format == "toml":
            with config.open("rb") as file:
                found = tomllib.load(file)
        else:
            found = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    servers = found.get(host.mcp_key) if isinstance(found, dict) else None
    return isinstance(servers, dict) and NAME in servers


def _disk() -> dict[str, Any]:
    """Default run directory usage and available space on its filesystem."""
    runs = paths.runs()
    nearest = next((one for one in (runs, *runs.parents) if one.is_dir()), Path(runs.root))
    try:
        space = os.statvfs(nearest)
        free_bytes: int | None = space.f_bavail * space.f_frsize
        free_inodes: int | None = space.f_favail
    except OSError:
        free_bytes, free_inodes = None, None
    held, unreadable = _tree_bytes(runs)
    return {
        "runs": str(runs),
        "exists": runs.is_dir(),
        "bytes": held,
        "unreadable_entries": unreadable,
        "free_bytes": free_bytes,
        "free_inodes": free_inodes,
    }


def _tree_bytes(top: Path) -> tuple[int, int]:
    """Total bytes under `top` and count of entries that could not be read."""
    total = unreadable = 0

    def unlistable(_error: OSError) -> None:
        nonlocal unreadable
        unreadable += 1

    for parent, _, names in os.walk(top, onerror=unlistable):
        for name in names:
            try:
                total += os.lstat(Path(parent) / name).st_size
            except OSError:
                unreadable += 1
    return total, unreadable
