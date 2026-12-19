"""The PPU vendor module (T-Head ZW-M890P): its listing, Asight collector and
`hgobjdump` reader. Device listing and board power reuse the NVIDIA backend,
whose management library and listing command this machine also exposes.
"""

import csv
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData, HardwareData, Instance, Op
from weaveprof.platforms.base import Gpu, Platform, Tool
from weaveprof.platforms.nvidia import (
    ASK_TIMEOUT_S,
    HW_DEVICES_ENV,
    NSYS_ENV,
    REPORT,
    Nvidia,
    _select_hardware_devices,
    _uuid,
    _version,
)

MODEL = "ZW-M890P"
DISASSEMBLER = "hgobjdump"
COLLECTOR = "asys"
KERNEL_TABLE = "HGPTI_ACTIVITY_KIND_KERNEL"
METRIC_REPORT = "ppu_metric_trace"
KERNEL_REPORT = "hggc_kern_exec_trace"
_WORDS = re.compile(r"[^0-9A-Za-z]+")
_ISA_LINE = re.compile(r"^\s*([0-9a-f]+):\s+(?:[0-9a-f]{2}\s+)+\t(.*)$")
_SECTION = re.compile(r"^Disassembly of section \.text\.kernel\.(\S+):")
_FUNC_RES = re.compile(r"^Func\s+\d+\s+(\S+)\s+RESOURCE INFO:")
_VREG = re.compile(r"^vreg_number:(\d+)")
_SHARED = re.compile(r"^shared_memory_size:(\d+)")
_STORE4 = re.compile(r"^vmem\.st\.b32x4\S*\s+vreg\[(\d+):(\d+)\]")
_STORE1 = re.compile(r"^vmem\.st\.b32(?:x2)?\S*\s+vreg(?:\[(\d+):(\d+)\]|(\d+))")
_BRANCH = re.compile(r"^s\.cbr\S*\s+(?:\S+,\s*)?(0x[0-9a-f]+)\s+<")
_CLOCK_READ = re.compile(r"^smem\.get\.time\b")
_SET_HELP = re.compile(r"^\s{2,}([a-z][a-z0-9_]*)\s{2,}\S")
_LOOKBACK = 32
_ANCHOR_TAGS = (0x40000000, 0x08000000, 0x10000000)


def _norm(text: str) -> str:
    return "".join(_WORDS.split(text)).lower()


def _collector() -> str | None:
    if override := os.environ.get(NSYS_ENV):
        return shutil.which(override)
    return shutil.which(COLLECTOR) or shutil.which("nsys")


def _mnemonic(opcode: str) -> str:
    """Opcode without operand-size qualifiers, keeping a trailing private (`.p`) marker."""
    parts = opcode.split(".")
    base = ".".join(parts[:3])
    if len(parts) > 3 and parts[-1] == "p":
        base += ".p"
    return base


def _ask(
    command: Sequence[str], timeout: int = ASK_TIMEOUT_S
) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None


class Ppu(Nvidia):
    name = "ppu"
    environment = (*Nvidia.environment, "ASIGHT_")
    collector_variables = (*Nvidia.collector_variables, "HGGC_INJECTION64_PATH", "ASIGHT_")

    def gpus(self) -> list[Gpu]:
        """Only this vendor's devices, so a machine of another vendor falls through."""
        return [g for g in super().gpus() if _norm(g.name) == _norm(MODEL)]

    def platform_name(
        self, gpus: Sequence[Gpu], descriptions: Sequence[Platform]
    ) -> tuple[str | None, str]:
        if not gpus:
            return None, f"no {MODEL} device is listed"
        models = sorted({g.name for g in gpus})
        keys = {_norm(m) for m in models}
        matched = [d.name for d in descriptions if _norm(d.name) in keys]
        if len(matched) == 1:
            return matched[0], f"the only description whose name is in {models}"
        if not matched:
            return None, f"no description's name is in {models}"
        return None, f"the names of {matched} are all in {models}"

    def fallback_platform(self, gpus: Sequence[Gpu]) -> tuple[Platform | None, str]:
        return None, f"no generic architecture fallback for {MODEL}"

    def tools(self) -> list[Tool]:
        found = []
        for tool in super().tools():
            if tool.role not in ("disassembler", "collector"):
                found.append(tool)
                continue
            name = DISASSEMBLER if tool.role == "disassembler" else COLLECTOR
            path = shutil.which(name) if tool.role == "disassembler" else _collector()
            # The collector lookup can resolve to the fallback executable: name what was
            # found, so a machine without this vendor's collector is not said to hold it.
            if path and tool.role == "collector":
                name = Path(path).name
            found.append(Tool(role=tool.role, name=name, path=path,
                              version=_version(path) if path else None))
        return found

    def power_sampler(self, env: Mapping[str, str] | None = None,
                      platform: Platform | None = None) -> Any:
        """Board power over the devices the run sees: it inherits the visible-devices
        variable from the calling environment when run.json does not set it."""
        return super().power_sampler({**os.environ, **(env or {})}, platform)

    def available(self, mode: HardwareMode, platform: Platform) -> tuple[bool, str]:
        found = _collector()
        if not found:
            return False, f"{COLLECTOR} is not on PATH"
        if mode == HardwareMode.OFF:
            return True, f"{COLLECTOR} at {found}"
        listed = _ask([found, "profile", "--ppu-metrics-device=help"])
        if listed is None:
            return False, f"{found} did not answer when asked which devices it can sample"
        if listed.returncode != 0:
            output = ((listed.stdout or "") + (listed.stderr or "")).strip()[:200]
            return False, f"{found} exited with status {listed.returncode}: {output}"
        return True, f"{COLLECTOR} at {found} can sample device metrics as this user"

    def check_metric_set(self, platform: Platform) -> dict[str, Any]:
        name = platform.metric_set
        found = _collector()
        if not found:
            return {"name": name, "supported": None, "why": f"{COLLECTOR} is not on PATH"}
        listed = _ask([found, "profile", "--ppu-metrics-set=help"])
        if listed is None or listed.returncode != 0:
            return {"name": name, "supported": None, "why": f"{found} did not list metric sets"}
        sets = tuple(m.group(1) for line in (listed.stdout or "").splitlines()
                     if (m := _SET_HELP.match(line)))
        if not sets:
            return {"name": name, "supported": None, "why": f"no metric sets parsed from {found}"}
        if name in sets:
            return {"name": name, "supported": True, "why": f"metric set {name!r} is supported"}
        return {"name": name, "supported": False,
                "why": f"metric set {name!r} is not supported (available: {', '.join(sets)})"}

    def collector_command(
        self, mode: HardwareMode, trace_only: bool, env: Mapping[str, str], raw_dir: Path,
        platform: Platform, devices: Sequence[tuple[int, str]] = (),
        freq_override_hz: int | None = None, output_dir: Path | None = None,
    ) -> list[str]:
        found = _collector()
        if not found:
            raise FileNotFoundError(f"{COLLECTOR} is not on PATH")
        command = [found, "profile"]
        if mode != HardwareMode.OFF:
            # The device service keeps the metric configuration of the session that started
            # it, so every collection of a hardware call must ask for the same metrics: a
            # trace-only collection without them would leave the recording one with none.
            target = _select_hardware_devices(devices or self.hardware_devices(env), env)
            if target:
                freq = self.effective_frequency_hz(platform, target, env, freq_override_hz)
                command += [
                    f"--ppu-metrics-device={','.join(str(i) for i, _ in target)}",
                    f"--ppu-metrics-set={platform.metric_set}",
                    f"--ppu-metrics-frequency={freq}",
                ]
        dest = output_dir if output_dir is not None else raw_dir
        return [
            *command, "--trace=hggc", "--sample=none", "--capture-range=hggcProfilerApi",
            "--capture-range-end=stop", "--wait=primary",
            f"--output={dest / f'{REPORT}-{secrets.token_hex(8)}'}",
        ]

    def read(
        self, raw_dir: Path, platform: Platform, visible_devices: str | None,
        devices: Sequence[tuple[int, str]] = (), frequency_hz: int | None = None,
        output_dir: Path | None = None,
    ) -> CaptureData:
        source_dir = output_dir if output_dir is not None else raw_dir
        reports = sorted(source_dir.glob(f"{REPORT}*.asysrep"))
        exports = sorted(source_dir.glob(f"{REPORT}*.sqlite"))
        if len(reports) > 1 or len(exports) > 1:
            raise ValueError(f"more than one collection in {source_dir}")
        if not reports and not exports:
            raise FileNotFoundError(f"no collection in {source_dir}")
        database = exports[0] if exports else reports[0].with_suffix(".sqlite")
        if not exports:
            done = _ask([_collector(), "export", f"--output={database}", str(reports[0])])
            if done is None or done.returncode != 0:
                raise RuntimeError(f"collector export failed: {done and done.stderr[-300:]}")
        kernels, names, mangled = _kernels(database)
        if visible_devices is not None:  # asys IDs are physical; the run reports ordinals
            scope = {**os.environ, HW_DEVICES_ENV: "all", self.devices_variable: visible_devices}
            order = {d: i for i, (d, _) in enumerate(self.hardware_devices(scope))}
            kernels["device"] = [order.get(int(d), int(d)) for d in kernels["device"]]
        hardware = (
            _hardware(reports[0], database, platform, devices, frequency_hz)
            if devices and reports else None
        )
        return CaptureData(
            "asight hggc trace", visible_devices, kernels, names, mangled, hardware,
            # Kernel activity timestamps are CLOCK_MONOTONIC ns, the board-power sampler's
            # own clock; the wall anchor is that clock's epoch offset.
            0, time.time_ns() - time.monotonic_ns(),
        )

    def read_binaries(self, files: Sequence[Path]) -> tuple[Instance, ...]:
        found = []
        for file in files:
            isa = _ask([DISASSEMBLER, "--dump-isa", str(file)])
            if isa is None or isa.returncode != 0:
                continue
            resources = _resources(_ask([DISASSEMBLER, "--dump-resource-usage=all", str(file)]))
            for name, body, addresses in _functions(isa.stdout):
                usage = resources.get(name)
                if usage is None:
                    raise ValueError(f"{file}: {DISASSEMBLER} does not list resources of {name}")
                registers, shared = usage
                mnemonics = [_mnemonic(text.split("\t", 1)[0]) for text in body]
                found.append(Instance(
                    file, name, None, registers, shared, dict(Counter(mnemonics)),
                    _tags(body), _code(body, addresses, mnemonics),
                ))
        return tuple(found)


def _functions(text: str) -> list[tuple[str, list[str], list[int]]]:
    found: list[tuple[str, list[str], list[int]]] = []
    for line in text.splitlines():
        if m := _SECTION.match(line):
            found.append((m.group(1), [], []))
        elif found and (m := _ISA_LINE.match(line)):
            found[-1][1].append(m.group(2).strip())
            found[-1][2].append(int(m.group(1), 16))
    return found


def _resources(done: subprocess.CompletedProcess | None) -> dict[str, tuple[int, int]]:
    found: dict[str, tuple[int, int]] = {}
    if done is None or done.returncode != 0:
        return found
    name, regs = None, None
    for line in done.stdout.splitlines():
        line = line.strip()
        if m := _FUNC_RES.match(line):
            name, regs = m.group(1), None
        elif name and (m := _VREG.match(line)):
            regs = int(m.group(1))
        elif name and regs is not None and (m := _SHARED.match(line)):
            found[name] = (regs, int(m.group(1)))
            name = None
    return found


def _literal(body: list[str], end: int, register: int) -> int | None:
    put = re.compile(rf"^v\.mov\.b32\s+vreg{register},\s*(0x[0-9a-f]+)$")
    for k in range(end - 1, max(-1, end - 1 - _LOOKBACK), -1):
        if m := put.match(body[k]):
            return int(m.group(1), 16) & 0xFFFF_FFFF
        if re.match(rf"^v\.\S+\s+vreg{register},", body[k]):
            return None
    return None


def _stored_regs(text: str) -> list[int]:
    if m := _STORE4.match(text):
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    if m := _STORE1.match(text):
        if m.group(3) is not None:
            return [int(m.group(3))]
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    return []


def _tags(body: list[str]) -> frozenset[int]:
    tags: set[int] = set()
    for i, text in enumerate(body):
        regs = _stored_regs(text)
        if not regs:
            continue
        if _STORE4.match(text):
            tag = _literal(body, i, regs[2])
            if tag is not None:
                tags.add(tag)
            continue
        for reg in regs:
            value = _literal(body, i, reg)
            if value in _ANCHOR_TAGS:
                tags.add(value)
    return frozenset(tags)


def _loop_spans(body: list[str], addresses: list[int]) -> list[tuple[int, int]]:
    spans = []
    for text, here in zip(body, addresses, strict=True):
        if (m := _BRANCH.match(text)) and (target := here + 8 + int(m.group(1), 16) * 8) <= here:
            spans.append((target, here))
    return spans


def _windows(body: list[str]) -> dict[int, int]:
    found: dict[int, int] = {}
    for i, text in enumerate(body):
        if not _STORE4.match(text):
            continue
        tag = _literal(body, i, _stored_regs(text)[2])
        if tag is None:
            continue
        clock = next((k for k in range(i - 1, max(-1, i - 1 - _LOOKBACK), -1)
                      if _CLOCK_READ.match(body[k])), None)
        if clock is None:
            continue
        for k in range(clock, min(len(body), i + 2)):
            found[k] = tag
    return found


def _code(body: list[str], addresses: list[int], mnemonics: list[str]) -> tuple[Op, ...]:
    spans = _loop_spans(body, addresses)
    probe_of = _windows(body)
    return tuple(
        Op(mnemonic=mnemonic, in_loop=any(first <= address <= last for first, last in spans),
           probe=probe_of.get(i))
        for i, (mnemonic, address) in enumerate(zip(mnemonics, addresses, strict=True))
    )


def _kernels(database: Path) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    dtype = np.dtype(
        [("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")]
    )
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if KERNEL_TABLE not in tables:
            return np.zeros(0, dtype), (), ()
        rows = db.execute(
            "SELECT k.globalPid, k.deviceId, k.start, k.end, m.value, d.value"
            f" FROM {KERNEL_TABLE} AS k JOIN StringIds AS m ON m.id = k.mangledName"
            " JOIN StringIds AS d ON d.id = k.demangledName ORDER BY k.start"
        ).fetchall()
    demangled = dict(zip((r[4] for r in rows), (r[5] for r in rows), strict=True))
    mangled = tuple(demangled)
    index = {name: i for i, name in enumerate(mangled)}
    kernels = np.zeros(len(rows), dtype)
    for i, (gpid, device, start, end, name, _) in enumerate(rows):
        kernels[i] = ((gpid >> 24) & 0xFFFFFF, device, start, end, index[name])
    return kernels, tuple(demangled[m] for m in mangled), mangled


def _stats_csv(report: Path, stem: str, rule: str) -> list[dict[str, str]]:
    found = _collector()
    if not found:
        return []
    with tempfile.TemporaryDirectory(prefix="weaveprof-stats-") as temp:
        done = _ask(
            [found, "stats", "--report", rule, "--format", "csv", f"--output={temp}/{stem}",
             str(report)],
            timeout=300,
        )
        if done is None or done.returncode != 0:
            return []
        path = Path(temp) / f"{stem}_{rule}.csv"
        if not path.is_file():
            return []
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))


def _hardware(
    report: Path, database: Path, platform: Platform,
    devices: Sequence[tuple[int, str]], frequency_hz: int | None,
) -> HardwareData | None:
    rows = _stats_csv(report, "metrics", METRIC_REPORT)
    if not rows:
        return None
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        first = db.execute(f"SELECT MIN(start) FROM {KERNEL_TABLE}").fetchone()
    kern = _stats_csv(report, "kernels", KERNEL_REPORT)
    if not kern or first is None or first[0] is None:
        return None
    try:
        offset = int(first[0]) - int(kern[0]["Kernel Start (ns)"])
    except (KeyError, TypeError, ValueError):
        return None
    by_device: dict[int, dict[int, dict[str, float]]] = {}
    for row in rows:
        try:
            index = int(row["Device ID"])
            at = int(row["Start (ns)"]) + offset
            value = float(row["Value"])
        except (KeyError, TypeError, ValueError):
            continue
        by_device.setdefault(index, {}).setdefault(at, {})[row["Name"]] = value
    dtype = np.dtype([("time", "<i8")] + [(c.name, "<f8") for c in platform.curves])
    samples: dict[int, np.ndarray] = {}
    for index, _ in devices:
        table_rows = by_device.get(index, {})
        times = sorted(table_rows)
        table = np.empty(len(times), dtype)
        table["time"] = times
        for curve in platform.curves:
            table[curve.name] = np.nan
            for i, at in enumerate(times):
                held = table_rows[at]
                if all(m in held for m in curve.metrics):
                    table[curve.name][i] = sum(held[m] for m in curve.metrics) * curve.scale
            if curve.unit == "mhz":
                finite = table[curve.name][np.isfinite(table[curve.name])]
                if len(finite) and float(np.median(finite)) > 1e5:
                    table[curve.name] /= 1e6
        samples[index] = table
    missing = tuple(
        c.name for c in platform.curves
        if any(not len(samples[i]) or bool(np.isnan(samples[i][c.name]).all()) for i, _ in devices)
    )
    actual = (frequency_hz if isinstance(frequency_hz, int) and frequency_hz > 0
              else platform.metric_frequency_hz)
    return HardwareData(
        f"asight device metrics {platform.metric_set}, {actual} Hz",
        actual, samples, {i: _uuid(u) for i, u in devices}, missing,
    )
