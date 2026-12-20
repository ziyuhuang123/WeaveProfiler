"""The PPU vendor module (T-Head ZW-M890P): its listing, Asight collector and
`hgobjdump` reader. Device listing and board power reuse the NVIDIA backend,
whose management library and listing command this machine also exposes.
"""

import csv
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from weaveprof.model import Op
from weaveprof.platforms.base import Platform
from weaveprof.platforms.nvidia import (
    ASK_TIMEOUT_S,
    NSYS_ENV,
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
_BRANCH = re.compile(r"^s\.cbr\S*\s+(?:\S+,\s*)?(-?0x[0-9a-f]+)\s+<([^>]*)>")
_LABEL = re.compile(r"^\s*([0-9a-f]+)\s+<([^>]+)>:")
# The ISA's branch displacement is a signed 32-bit count of 8-byte instructions.
_BRANCH_IMM_BITS = 32
_CLOCK_READ = re.compile(r"^smem\.get\.time\b")
_SET_HELP = re.compile(r"^\s{2,}([a-z][a-z0-9_]*)\s{2,}\S")
_VALUE_COLUMN = re.compile(
    r"^\s*value(?:\s*(?:\[\s*([A-Za-z]+)\s*\]|\(\s*([A-Za-z]+)\s*\)|"
    r"\s+([A-Za-z]+)))?\s*$",
    re.IGNORECASE,
)
_FREQUENCY_TO_MHZ = {"hz": 1e-6, "khz": 1e-3, "mhz": 1.0, "ghz": 1000.0}
_UNIT_COLUMNS = {"unit", "units", "valueunit", "metricunit"}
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
    command: Sequence[str], timeout: int = ASK_TIMEOUT_S, env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)
    except (OSError, subprocess.SubprocessError):
        return None


def _counter_list(platform: Platform) -> str:
    metrics = dict.fromkeys(m for curve in platform.curves for m in curve.metrics)
    if not metrics:
        raise ValueError("PPU sampling needs an explicit hardware metric list")
    return ",".join(metrics)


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


def _branch_labels(text: str) -> list[dict[str, int]]:
    """Per disassembled section: the address of every labeled basic block (and the
    function entry), so a branch's `<label>` annotation resolves to a real target."""
    found: list[dict[str, int]] = []
    for line in text.splitlines():
        if _SECTION.match(line):
            found.append({})
        elif found and (m := _LABEL.match(line)):
            found[-1][m.group(2)] = int(m.group(1), 16)
    return found


def _branch_target(operand: str, label: str, here: int, labels: Mapping[str, int]) -> int:
    """The real address a branch goes to: an absolute target annotation, a labeled
    basic block's address, or the PC-relative displacement. The immediate is signed
    (an explicit `-`, or two's complement in the ISA's 32-bit field); treating it as
    unsigned made every back-edge test mathematically false."""
    if re.fullmatch(r"0x[0-9a-f]+", label):
        return int(label, 16)
    if label in labels:
        return labels[label]
    # The signed literal first (an explicit `-` is part of the number), then wrapped into
    # the ISA's signed 32-bit field. Sign-extending the magnitude and negating afterwards
    # overflowed at the field's minimum: `-0x80000000` became +0x80000000, turning the
    # longest back-edge into a forward branch.
    value = int(operand, 16)
    field = 1 << _BRANCH_IMM_BITS
    value = (value + (field >> 1)) % field - (field >> 1)
    return here + 8 + value * 8


def _loop_spans(
    body: list[str], addresses: list[int], labels: Mapping[str, int] | None = None
) -> list[tuple[int, int]]:
    spans = []
    for text, here in zip(body, addresses, strict=True):
        if m := _BRANCH.match(text):
            target = _branch_target(m.group(1), m.group(2), here, labels or {})
            if target <= here:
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


def _code(
    body: list[str], addresses: list[int], mnemonics: list[str],
    labels: Mapping[str, int] | None = None,
) -> tuple[Op, ...]:
    spans = _loop_spans(body, addresses, labels)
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


def _metric_value(row: Mapping[str, str]) -> tuple[float, str | None]:
    """Read the one Value column, retaining a unit declared in its header."""
    columns = [(key, match) for key in row if (match := _VALUE_COLUMN.match(key))]
    if len(columns) != 1:
        raise ValueError("the metric report needs exactly one Value column")
    key, match = columns[0]
    return float(row[key]), next((unit for unit in match.groups() if unit), None)


def _frequency_scale_to_mhz(
    row: Mapping[str, str], name: str, column_unit: str | None
) -> float:
    """Convert only an explicitly declared frequency unit; never infer it from values."""
    declared = [column_unit] if column_unit else []
    declared += [
        value.strip()
        for key, value in row.items()
        if _norm(key) in _UNIT_COLUMNS and isinstance(value, str) and value.strip()
    ]
    if not declared:
        raise ValueError(
            f"{name}: the metric report does not declare a frequency unit "
            "(expected Hz, kHz, MHz, or GHz)"
        )
    scales = set()
    for unit in declared:
        scale = _FREQUENCY_TO_MHZ.get(unit.strip().lower())
        if scale is None:
            raise ValueError(
                f"{name}: unsupported frequency unit {unit!r}; expected Hz, kHz, MHz, or GHz"
            )
        scales.add(scale)
    if len(scales) != 1:
        raise ValueError(f"{name}: conflicting frequency units {declared!r}")
    return scales.pop()


def _dispatch_offset(
    database: Path, kern: Sequence[Mapping[str, str]],
    devices: Sequence[tuple[int, str]] = (),
    targets: Sequence[tuple[int, int]] = (),
    require_targets: bool = False,
) -> int:
    """The export-to-report time offset, matched dispatch by dispatch.

    Events are paired by `(device, pid, kernel name)` in start order within each group,
    and every matched pair must agree on one integer offset. No common dispatch, a
    group whose counts or names differ, or disagreeing offsets raise `ValueError`:
    the offset is never 'the DB's earliest start minus the report's first row', which
    pairs unrelated events whenever the two lists do not begin with the same launch.

    Same-source verification: the two views must describe the SAME capture, so every
    `(device, pid)` group of either side must be present and matched on the other. A
    report of another capture that happens to share a kernel name and one coincident
    dispatch is refused, not aligned through that one event: skipping a group the export
    does not know would let a same-named foreign report pass on a single coincidence.

    Target verification: `targets` are the run's own `(device, pid)` pairs. EVERY one
    must be present in BOTH the export and the report -- a non-empty device intersection
    (`target & verified`) is not enough, because a report of another process on the same
    device (pid 987 where the run was pid 123) shares the device yet is not this run's
    capture. When no target pairs are given, at least one of the run's devices must still
    be verified in both.

    `require_targets` declares a production capture (the run left `process-*` helper
    directories): an empty `targets` is then a lost identity, not a licence to fall back
    to the device intersection, so it is refused before any alignment is attempted.
    """
    if require_targets and not targets:
        raise ValueError("missing verified target (device, pid) identities")
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if KERNEL_TABLE not in tables:
            raise ValueError(f"{database} holds no kernel activity table")
        rows = db.execute(
            "SELECT k.globalPid, k.deviceId, k.start, m.value, d.value"
            f" FROM {KERNEL_TABLE} AS k JOIN StringIds AS m ON m.id = k.mangledName"
            " JOIN StringIds AS d ON d.id = k.demangledName ORDER BY k.start"
        ).fetchall()
    db_groups: dict[tuple[int, int], list[tuple[int, tuple[str, str]]]] = {}
    for gpid, device, start, mangled, demangled in rows:
        key = (int(device), (int(gpid) >> 24) & 0xFFFFFF)
        db_groups.setdefault(key, []).append((int(start), (mangled, demangled)))
    csv_groups: dict[tuple[int, int], list[tuple[int, str]]] = {}
    for row in kern:
        try:
            # The kernel report spells the device column `DevId`; the metric report
            # spells it `Device ID`. Both are the collector's physical index.
            device = row["DevId"] if "DevId" in row else row["Device ID"]
            key = (int(device), int(row["PID"]))
            at = int(row["Kernel Start (ns)"])
            name = row["Kernel Name"]
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                "the kernel execution report lacks Device ID (DevId) / PID / Kernel Name / "
                "Kernel Start (ns): dispatch-level alignment is impossible"
            ) from None
        csv_groups.setdefault(key, []).append((at, name))
    offsets: set[int] = set()
    matched = 0
    report_only = sorted(set(csv_groups) - set(db_groups))
    for key, events in csv_groups.items():
        mine = db_groups.get(key)
        if mine is None:
            continue
        if len(mine) != len(events):
            raise ValueError(
                f"device {key[0]} pid {key[1]}: {len(mine)} traced dispatches vs "
                f"{len(events)} reported ones: not the same capture"
            )
        traced_by_kernel: dict[tuple[str, str], list[int]] = {}
        for start, names in mine:
            traced_by_kernel.setdefault(names, []).append(start)
        reported_by_kernel: dict[str, list[int]] = {}
        for start, name in events:
            reported_by_kernel.setdefault(name, []).append(start)
        used = set()
        for name, reported in reported_by_kernel.items():
            candidates = [names for names in traced_by_kernel if name in names]
            if len(candidates) != 1:
                detail = "is ambiguous between traced kernels" if candidates else (
                    f"does not match the traced kernels {sorted(traced_by_kernel)}"
                )
                raise ValueError(
                    f"device {key[0]} pid {key[1]}: reported dispatch {name!r} {detail}"
                )
            names = candidates[0]
            if names in used:
                raise ValueError(
                    f"device {key[0]} pid {key[1]}: reported names both identify {names}"
                )
            used.add(names)
            traced = traced_by_kernel[names]
            if len(traced) != len(reported):
                raise ValueError(
                    f"device {key[0]} pid {key[1]} kernel {name!r}: {len(traced)} traced "
                    f"dispatches vs {len(reported)} reported ones: not the same capture"
                )
            for db_start, csv_start in zip(sorted(traced), sorted(reported), strict=True):
                offsets.add(db_start - csv_start)
                matched += 1
        if used != set(traced_by_kernel):
            raise ValueError(
                f"device {key[0]} pid {key[1]}: the report omits a traced kernel: "
                "not the same capture"
            )
    if not matched:
        raise ValueError(
            "no common (device, pid, kernel) dispatch between the export and the report"
        )
    export_only = sorted(set(db_groups) - set(csv_groups))
    if report_only or export_only:
        raise ValueError(
            "the export and the report do not hold the same device/process groups: "
            f"report-only {report_only}, export-only {export_only}: a same-named report "
            f"of another capture is not aligned through its {matched} coincident dispatch(es)"
        )
    if targets:
        wanted = {(int(device), int(pid)) for device, pid in targets}
        in_export, in_report = set(db_groups), set(csv_groups)
        if not wanted <= in_export or not wanted <= in_report:
            raise ValueError(
                f"the run's target (device, pid) groups {sorted(wanted)} are not all verified "
                f"in both views: missing from the export {sorted(wanted - in_export)}, "
                f"missing from the report {sorted(wanted - in_report)}: a report of another "
                "process (even on the same device) is not this run's capture"
            )
    elif devices:
        target = {int(index) for index, _ in devices}
        verified = {d for d, _ in db_groups} & {d for d, _ in csv_groups}
        if not target & verified:
            raise ValueError(
                f"none of the run's devices {sorted(target)} is verified in both the export "
                f"and the report (matched devices: {sorted(verified)}): the target process's "
                "device identity is missing, so the two views are not the same capture"
            )
    if len(offsets) != 1:
        raise ValueError(f"dispatch time offsets disagree: {sorted(offsets)}")
    return offsets.pop()
