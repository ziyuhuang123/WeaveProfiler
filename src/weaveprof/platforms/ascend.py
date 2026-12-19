"""The Ascend vendor: device listing, board power, sampled AI Core counters and
device-code inspection.

Responsible for: this vendor's collector command, reading one collection into kernel
windows and hardware curves on a single clock, listing the devices with only what could
really be read from them, and the board-power sensor around a run.
Not responsible for: policy or presentation (doctor, pipeline).

Two honesty rules run through the whole reader:

* every plotted point is a measurement that fell in the kernel's window, on its own
  sensor's own timestamp. Sensors of different rates are merged by timestamp, and a
  curve a sensor did not measure at that instant stays NaN - nothing is forward-filled,
  interpolated or resampled onto another sensor's grid;
* what could not be read is reported as unknown (`None`, `-1`, NaN or a `why`), never
  as a plausible-looking zero.
"""

import ctypes
import json
import math
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData, HardwareData, Instance, Op, PowerData
from weaveprof.platforms.base import Gpu, Platform, Tool, UnitGroup, UnitLimits

SMI = "npu-smi"
MSPROF_ENV = "WEAVEPROF_MSPROF"
HW_DEVICES_ENV = "WEAVEPROF_HW_DEVICES"
DCMI_LIB = "/usr/local/Ascend/driver/lib64/driver/libdcmi.so"
REPORT = "weaveprof"
# The AI Core sampler accepts 1..100 Hz; the memory sensors run on their own clock.
MAX_AIC_FREQ_HZ = 100
# The QoS event naming the AI Core data bus, whose bandwidth the collection samples
# every ~100 us. Which column carries it is declared by the collection itself.
QOS_EVENT = "AIC_DAT_QOS"
QOS_TABLE = "QosBwData"
# PipeUtilization's pipe registers, as the collector's own analysis divides them by
# task_cyc. The cube side collects no `ra` register in this metric set: its MAC busy
# cycles are the fp and int counters r416 + r417.
AIC_REGISTERS = (
    ("aic_mac", ("r416", "r417")), ("aic_scalar", ("r9",)), ("aic_mte2", ("rc",)),
)
AIV_REGISTERS = (
    ("aiv_vec", ("r8",)), ("aiv_scalar", ("r9",)), ("aiv_mte2", ("rc",)), ("aiv_mte3", ("rd",)),
)
# A MIX dispatch appears once per engine side; one launch is the union of its parts.
TASK_TYPES = ("AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV")
KERNEL = np.dtype(
    [("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")]
)
POWER_DTYPE = np.dtype([
    ("mono_ns", "<i8"), ("unix_ns", "<i8"), ("query_ns", "<i8"), ("sensor_ts_us", "<i8"),
    ("power_w", "<f8"), ("power_limit_w", "<f8"), ("limit_code", "<i1"), ("sensor_code", "<i1"),
])
POWER_MAX_ROWS = 200_000
POWER_INTERVAL_S = 0.02
# The CLI round trip is ~0.4 s, so a polled read cannot resolve one kernel: it is the
# fallback sensor, used for whole-run power only.
SMI_MIN_INTERVAL_S = 0.5
_TAG_END = 0x80000000
_UNKNOWN_DEVICE = -1


def _ask(command: Sequence[str], timeout: float = 30.0) -> str | None:
    """Run a read-only vendor command, returning its stdout, or None when unreadable."""
    try:
        done = subprocess.run(list(command), capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _msprof() -> str | None:
    override = os.environ.get(MSPROF_ENV)
    if override:
        return override if os.access(override, os.X_OK) else None
    return shutil.which("msprof")


def _ccec_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    home = os.environ.get("ASCEND_TOOLKIT_HOME")
    if home:
        candidate = Path(home) / "compiler" / "ccec_compiler" / "bin" / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _float(text: Any) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def _ints(text: str) -> list[int]:
    return [int(x) for x in re.split(r"[,\s]+", text or "") if x.strip().isdigit()]


@dataclass(frozen=True)
class DeviceIdentity:
    """One card's physical identity, shared by everything that names a device.

    A runtime ordinal is a per-process number: two runs restricted to different cards
    both call their first card 0, so a key built from it hands one run's power to
    another run's card. The physical card id is the key every sensor is matched on;
    the ordinal, the collector's own device number, the PCIe bus and the board serial
    travel with it so a reader can see which card a measurement came from.
    """

    runtime_ordinal: int
    physical_device_id: int
    collector_device_id: int
    pci_bus: str = ""
    serial: str = ""

    @property
    def uuid(self) -> str:
        if self.physical_device_id < 0:
            return f"ascend-unknown-{self.runtime_ordinal}"
        return f"ascend-{self.physical_device_id}"


def _device_identity(env: Mapping[str, str], ordinal: int) -> DeviceIdentity:
    """One runtime ordinal's physical card identity under the four-quadrant rule."""
    visible = _ints(env.get("ASCEND_VISIBLE_DEVICES", ""))
    selected = _ints(env.get("ASCEND_RT_VISIBLE_DEVICES", ""))
    if selected:
        logical = selected[ordinal] if 0 <= ordinal < len(selected) else _UNKNOWN_DEVICE
    else:
        logical = ordinal
    if visible:
        phys = visible[logical] if 0 <= logical < len(visible) else _UNKNOWN_DEVICE
    else:
        phys = logical if logical >= 0 else _UNKNOWN_DEVICE
    return DeviceIdentity(ordinal, phys, logical)


def _device_identities(
    env: Mapping[str, str], *, host_cards: Sequence[int] = ()
) -> list[DeviceIdentity]:
    """The cards a run can see, in runtime-ordinal order, with their physical ids.

    The same four-quadrant rule `wp_runonce_acl.c::physical_card()` applies, so the
    uuid the target records and the uuid a sensor is keyed on always name one card:
    with a container card list (`ASCEND_VISIBLE_DEVICES`), the selection
    (`ASCEND_RT_VISIBLE_DEVICES`) indexes it by position - `visible[selected[ordinal]]`,
    or `visible[ordinal]` when nothing selects; without a card list the selection names
    the physical cards themselves, and with neither variable the runtime ordinal is the
    physical card. Reading the two lists the other way round swaps the cards whenever
    the selection is not sorted (`1,0` over `4,7`). An index past either list gets `-1`,
    never card 0: attributing another card's work to this run is worse than saying the
    card is unknown. When neither variable is set and the caller passes the host's
    physical card ids (`host_cards`), every card on the host is enumerated so an
    arbitrary pre-selected runtime ordinal `n` resolves to `ascend-n` just as the C
    runtime does.
    """
    visible = _ints(env.get("ASCEND_VISIBLE_DEVICES", ""))
    selected = _ints(env.get("ASCEND_RT_VISIBLE_DEVICES", ""))
    if selected or visible:
        ordinals: Sequence[int] = range(len(selected) or len(visible))
    elif host_cards:
        ordinals = sorted({int(c) for c in host_cards if int(c) >= 0}) or [0]
    else:
        ordinals = (0,)
    return [_device_identity(env, ordinal) for ordinal in ordinals]


def _runtime_devices(env: Mapping[str, str]) -> list[tuple[int, int, str]]:
    """`(runtime ordinal, physical card id, physical uuid)` for the devices a run can see."""
    return [(d.runtime_ordinal, d.physical_device_id, d.uuid) for d in _device_identities(env)]


def _smi_devices() -> list[dict]:
    """Parse the device table into per-card rows (id, name, bus, power).

    A row is kept only when its card id and model name both parsed; a table that cannot
    be read yields no device rather than a made-up one.
    """
    text = _ask([SMI, "info"])
    if text is None:
        return []
    rows: list[dict] = []
    current: dict | None = None
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        head = cells[0].split()
        if len(head) == 2 and head[0].isdigit() and not head[1].isdigit():
            current = {"id": int(head[0]), "name": head[1], "power": _float(cells[2].split()[0])}
            rows.append(current)
        elif len(head) == 1 and head[0].isdigit() and current is not None:
            current["chip"] = int(head[0])
            current["bus"] = cells[1].split()[0] if cells[1] else ""
    return rows


def _smi_processes() -> dict[int, int] | None:
    """Per-card count of the processes the device table lists, or None when unreadable.

    "No running processes found in NPU n" is a definite zero. A card the section says
    nothing about is absent from the answer, so the caller reports an unknown count
    instead of an idle device.
    """
    text = _ask([SMI, "info"])
    if text is None:
        return None
    counts: dict[int, int] = {}
    section = False
    for line in text.splitlines():
        if "Process id" in line and "Process name" in line:
            section = True
            continue
        if not section:
            continue
        if idle := re.search(r"No running processes found in NPU\s+(\d+)", line):
            counts[int(idle.group(1))] = 0
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        head = cells[0].split()
        if len(head) >= 1 and head[0].isdigit() and cells[1].isdigit():
            card = int(head[0])
            counts[card] = counts.get(card, 0) + 1
    return counts or None


def _board_info(npu_id: int) -> dict[str, str]:
    """The board's own identity fields (serial number, PCIe bus), as key/value text."""
    text = _ask([SMI, "info", "-t", "board", "-i", str(npu_id)]) or ""
    out: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() and value.strip():
            out[key.strip()] = value.strip()
    return out


def _common(npu_id: int) -> dict[str, str]:
    text = _ask([SMI, "info", "-t", "common", "-i", str(npu_id)]) or ""
    out: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            out[key.strip()] = value.strip()
    return out


def _with_board_identity(identity: DeviceIdentity) -> DeviceIdentity:
    """The same identity carrying the PCIe bus and board serial the driver reports.

    These are facts about the card, never part of the key a measurement is matched on:
    an unreadable one stays empty rather than renaming the card or inventing a serial.
    """
    if identity.physical_device_id < 0:
        return identity
    board = _board_info(identity.physical_device_id)
    return replace(
        identity,
        pci_bus=board.get("PCIe Bus Info", ""),
        serial=board.get("Serial Number", ""),
    )


def _card_label(identity: DeviceIdentity) -> str:
    what = f"Ascend NPU {identity.physical_device_id}"
    if identity.pci_bus:
        tail = f", serial {identity.serial}" if identity.serial else ""
        what += f" ({identity.pci_bus}{tail})"
    return what


def _dcmi() -> Any | None:
    """The driver's read-only management library, or None when it is not installed."""
    try:
        lib = ctypes.CDLL(DCMI_LIB)
    except OSError:
        return None
    try:
        return lib if lib.dcmi_init() == 0 else None
    except (AttributeError, OSError):
        return None


class Ascend:
    name = "ascend"
    environment = ("ASCEND_",)
    devices_variable = "ASCEND_RT_VISIBLE_DEVICES"
    collector_variables = ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES")

    def gpus(self) -> list[Gpu]:
        """Every card of this vendor, with the identity and process count really read.

        This vendor exposes no UUID: the board's own serial number is the device's
        unique identity, and an unreadable one is reported as empty, never invented.
        """
        rows = _smi_devices()
        if not rows:
            return []
        counts = _smi_processes()
        found = []
        for row in rows:
            board = _board_info(row["id"])
            serial = board.get("Serial Number", "")
            pci = row.get("bus") or board.get("PCIe Bus Info", "")
            seen = counts.get(row["id"]) if counts is not None else None
            found.append(
                Gpu(
                    index=row["id"], name=row["name"], uuid=serial, pci=pci,
                    processes_seen=seen,
                    processes_why=(
                        None if seen is not None
                        else f"{SMI} info listed no process section for NPU {row['id']}"
                    ),
                )
            )
        return found

    def tools(self) -> list[Tool]:
        specs = (
            ("compiler", "ccec"), ("disassembler", "llvm-objdump"),
            ("c_compiler", os.environ.get("CC") or "cc"), ("collector", "msprof"),
        )
        out = []
        for role, name in specs:
            path = _msprof() if role == "collector" else (
                _ccec_tool(name) if role in ("compiler", "disassembler") else shutil.which(name)
            )
            out.append(Tool(role=role, name=name, path=path,
                            version=self.program_version(path) if path else None))
        return out

    def program_version(self, program: str) -> str | None:
        text = _ask([program, "--version"], timeout=15.0)
        if text is None:
            return None
        return next((ln.strip()[:200] for ln in text.splitlines() if ln.strip()), "") or None

    def platform_name(
        self, gpus: Sequence[Gpu], descriptions: Sequence[Platform]
    ) -> tuple[str | None, str]:
        if not gpus:
            found = shutil.which(SMI)
            return None, (
                f"{found} lists no device" if found
                else f"{SMI} is not on PATH: this machine has no device of this vendor"
            )
        names = {g.name for g in gpus}
        for desc in descriptions:
            if any(re.search(rf"\b{re.escape(desc.name)}\b", n) for n in names):
                return desc.name, f"the only description whose name is in {sorted(names)}"
        return None, f"no description's name is in {sorted(names)}"

    def fallback_platform(self, gpus: Sequence[Gpu]) -> tuple[Platform | None, str]:
        """The generic architecture of this vendor when no named description matches."""
        if not gpus:
            return None, "no Ascend NPU found"
        return Platform(
            name="Ascend dav-c220", vendor="ascend", archs=("dav-c220",), warp_size=1,
            compute_units=72, unit_name="AI Core", lane_group_name="Subcore", block_name="Block",
            unit_groups=(UnitGroup(name="AIC", count=24, start=0),
                         UnitGroup(name="AIV", count=48, start=24)),
            lane_names=("AIC", "AIV 0", "AIV 1"),
            kernel_engine_suffixes=("_mix_aic", "_mix_aiv"),
            hardware_resolution="time_series", runonce_backend="acl",
            main_instructions=(), sync_instructions=(), stack_instructions=(),
            metric_set="PipeUtilization", metric_frequency_hz=100,
            metric_frequency_secondary_hz=50, curves=(),
            unit=UnitLimits(threads=3, ctas=1, registers=65536, register_unit=256,
                            shared=262144, shared_unit=128, shared_reserved=0),
        ), "generic dav-c220 architecture"

    def override_compute_units(
        self, platform: Platform, gpus: Sequence[Gpu]
    ) -> tuple[Platform, int | None]:
        if not gpus:
            return platform, None
        if platform.unit_groups:
            # The driver's core count names the cube cores only. A description that
            # tiles the whole heterogeneous device already states the authoritative total.
            return platform, sum(g.count for g in platform.unit_groups)
        count = _common(gpus[0].index).get("Aicore Count")
        if count and count.isdigit():
            n = int(count)
            return platform.model_copy(update={"compute_units": n}), n
        return platform, None

    def available(self, mode: HardwareMode, platform: Platform) -> tuple[bool, str]:
        found = _msprof()
        if not found:
            return False, "msprof is not on PATH (source the toolkit's set_env.sh)"
        if mode == HardwareMode.SUDO:
            return False, "the collector does not use sudo; use --hardware direct"
        return True, f"msprof at {found}"

    def hardware_devices(self, env: Mapping[str, str]) -> list[tuple[int, str]]:
        host_cards = (
            [d["id"] for d in _smi_devices()]
            if not _ints(env.get("ASCEND_VISIBLE_DEVICES", ""))
            and not _ints(env.get("ASCEND_RT_VISIBLE_DEVICES", ""))
            else ()
        )
        return [
            (d.runtime_ordinal, d.uuid)
            for d in _device_identities(env, host_cards=host_cards)
        ]

    def power_scope(
        self, env: Mapping[str, str] | None = None, *, wide: bool = False
    ) -> dict[str, str]:
        scope = dict(env or {})
        if wide:
            scope.pop(self.devices_variable, None)
            scope[HW_DEVICES_ENV] = "all"
        return scope

    def collector_command(
        self, mode: HardwareMode, trace_only: bool, env: Mapping[str, str],
        raw_dir: Path, platform: Platform, devices: Sequence[tuple[int, str]] = (),
        freq_override_hz: int | None = None, output_dir: Path | None = None,
    ) -> list[str]:
        dest = output_dir if output_dir is not None else raw_dir
        hz = _sample_hz(platform, freq_override_hz)
        found = _msprof() or "msprof"
        # The collector splits --application on whitespace, so the harness argv is put
        # in a quoted script and the collector is handed one simple `bash <script>`.
        shim = (
            "import sys,os,shlex;"
            "d=sys.argv[1];hz=sys.argv[2];ms=sys.argv[3];mp=sys.argv[4];prog=sys.argv[5:];"
            "os.makedirs(d,exist_ok=True);"
            "s=os.path.join(d,'wp_app.sh');"
            "open(s,'w').write('#!/bin/bash\\nexec '+shlex.join(prog)+'\\n');"
            "os.chmod(s,0o755);"
            "a=['--output='+d,'--application=bash '+s];"
            "a+=['--aic-mode=task-based'] if ms=='-' else "
            "['--aic-mode=sample-based','--aic-freq='+hz,'--aic-metrics='+ms,"
            "'--sys-hardware-mem=on','--sys-hardware-mem-freq=100'];"
            "os.execvpe(mp,[mp]+a,os.environ)"
        )
        return [
            sys.executable, "-c", shim, str(dest), str(hz),
            "-" if trace_only else platform.metric_set, found,
        ]

    def check_metric_set(self, platform: Platform) -> dict[str, Any]:
        if not _msprof():
            return {"name": platform.metric_set, "supported": False, "why": "msprof not on PATH"}
        return {"name": platform.metric_set, "supported": True,
                "why": f"msprof --aic-metrics={platform.metric_set} --aic-mode=sample-based"}

    def effective_frequency_hz(
        self, platform: Platform, devices: Sequence[tuple[int, str]],
        env: Mapping[str, str], freq_override_hz: int | None = None,
    ) -> int:
        return _sample_hz(platform, freq_override_hz)

    def read(
        self, raw_dir: Path, platform: Platform, visible_devices: str | None,
        devices: Sequence[tuple[int, str]] = (), frequency_hz: int | None = None,
        output_dir: Path | None = None, targets: Sequence[tuple[str, int]] = (),
    ) -> CaptureData:
        # `targets` is accepted for call-signature compatibility with sibling branches
        # that name (kernel, device) pairs; this reader already bounds the traced range
        # by the run-once mark and attributes each dispatch by its own device ordinal.
        source = output_dir if output_dir is not None else raw_dir
        prof = sorted(source.glob("PROF_*"))
        if not prof:
            raise ValueError(f"no msprof collection in {source}")
        root = prof[-1]
        pid = _host_pid(root)
        session_unix_ns = _session_start_ns(root)
        # The collector follows the whole process, so the run-once mark says where the
        # traced range begins: warm-up dispatches before it are not part of the count.
        marks = sorted(raw_dir.parent.glob(f"mark.start.{pid}"))
        mark_ns = marks[0].stat().st_mtime_ns if marks else 0
        hz = _sample_hz(platform, frequency_hz)
        # The card's physical identity is the one the launch recorded from the same
        # mapping the power sampler uses - never the ordinal the collector happened to
        # number, which two runs on different cards both call 0.
        identity = {int(o): u for o, u in devices} or {
            o: u for o, _p, u in _runtime_devices(os.environ)
        }
        found, samples, uuids, labels, rates = [], {}, {}, [], []
        for dev_dir in sorted(root.glob("device_*")):
            ordinal = _ordinal_of(int(dev_dir.name.rsplit("_", 1)[-1]), visible_devices)
            if ordinal == _UNKNOWN_DEVICE:
                continue
            offset = _unix_offset_ns(dev_dir)
            tasks = _kernel_tasks(dev_dir)
            found.extend((ordinal, name, s + offset, e + offset) for name, s, e in tasks)
            rows, label, rate = _metric_rows(dev_dir, platform, hz, offset, tasks, session_unix_ns)
            if len(rows):
                samples[ordinal] = rows
                uuids[ordinal] = identity.get(
                    ordinal, _device_identity(os.environ, ordinal).uuid
                )
                labels.append(label)
                rates.append(rate)
        names = sorted({name for _o, name, _s, _e in found})
        index = {n: i for i, n in enumerate(names)}
        kernels = [
            (pid, ordinal, start - session_unix_ns, end - session_unix_ns, index[name])
            for ordinal, name, start, end in found if start >= mark_ns
        ]
        kern = np.array(kernels, dtype=KERNEL) if kernels else np.zeros(0, dtype=KERNEL)
        hardware = None
        if samples and platform.curves:
            missing = tuple(
                c.name for c in platform.curves
                if not any(
                    np.isfinite(arr[c.name]).any()
                    for arr in samples.values() if c.name in (arr.dtype.names or ())
                )
            )
            pmu_hz = next((r for r in rates if r), hz)
            hardware = HardwareData(
                f"msprof {platform.metric_set} (AIC/AIV PMU {pmu_hz} Hz) + "
                + "; ".join(dict.fromkeys(labels)),
                pmu_hz, samples, uuids, missing, resolution="time_series",
            )
        mono = time.monotonic_ns() - (time.time_ns() - session_unix_ns)
        return CaptureData(
            f"msprof {platform.metric_set}", visible_devices, kern, tuple(names), tuple(names),
            hardware, mono, session_unix_ns,
        )

    def read_binaries(self, files: Sequence[Path]) -> tuple[Instance, ...]:
        """One instance per compiled function, from that function's own bytes.

        Probe tags are scanned inside each function's `[st_value, st_value + st_size)`
        slice, never over the whole `.text`: a function that holds no probe must report
        none, or the structure check would believe every function was instrumented.
        Instruction counts and the code sequence come from the toolchain's own
        disassembler; a function it cannot decode gets empty ones, which the structure
        check reports as missing evidence rather than as a measured zero.

        This image exposes no per-thread register allocation and no on-chip memory
        reservation (`.ascend.meta` carries the kernel type and the MIX task ratio,
        `.ascend.stack.size.record` the stack size), so both resource fields are `None`
        - unmeasured - and never a `0` that would read as "measured zero".
        """
        objcopy = _ccec_tool("llvm-objcopy")
        objdump = _ccec_tool("llvm-objdump")
        found = []
        for file in files:
            with _device_elf_path(file, objcopy) as device:
                if device is None:
                    continue
                disasm = _disassemble(device, objdump)
                for name, body in _elf_functions(device.read_bytes()):
                    instructions, code = disasm.get(name, ({}, ()))
                    found.append(Instance(
                        file, name, "dav-c220", None, None, instructions,
                        _scan_tags(body), code,
                    ))
        return tuple(found)

    def power_sampler(
        self, env: Mapping[str, str] | None = None, platform: Platform | None = None
    ) -> "_PowerSampler":
        scope = dict(env or os.environ)
        identities = _device_identities(scope)
        if scope.get(HW_DEVICES_ENV, "first") == "all":
            visible = _ints(scope.get("ASCEND_VISIBLE_DEVICES", ""))
            selected = _ints(scope.get("ASCEND_RT_VISIBLE_DEVICES", ""))
            cards = visible or [d["id"] for d in _smi_devices()]
            # Every card of the scope, each keyed by its own physical identity and the
            # runtime ordinal the selection list really assigns it - never its position
            # in the card list, which swaps the cards under an unsorted selection.
            known = {d.physical_device_id: d for d in identities if d.physical_device_id >= 0}
            unscoped = not visible and not selected
            identities = [
                known.get(card)
                or (DeviceIdentity(card, card, card) if unscoped else DeviceIdentity(-1, card, -1))
                for card in cards
            ]
        elif len(identities) > 1 and scope.get(HW_DEVICES_ENV, "first") == "first":
            identities = identities[:1]
        identities = [_with_board_identity(d) for d in identities]
        devs = [(d.runtime_ordinal, d.physical_device_id, d.uuid) for d in identities]
        refresh = platform.power_min_refresh_ns if platform is not None else None
        return _PowerSampler(
            devs, interval_s=POWER_INTERVAL_S, min_refresh_ns=refresh,
            labels={d.uuid: _card_label(d) for d in identities},
        )


def _host_pid(root: Path) -> int:
    info = root / "host" / "info.json"
    try:
        return int(json.loads(info.read_text()).get("pid", 0))
    except (OSError, ValueError, TypeError):
        return 0


def _sample_hz(platform: Platform, override: int | None) -> int:
    hz = override or platform.metric_frequency_hz or MAX_AIC_FREQ_HZ
    return max(1, min(MAX_AIC_FREQ_HZ, int(hz)))


def _ordinal_of(dev_id: int, visible_devices: str | None) -> int:
    """The runtime ordinal of the device the collector numbered `dev_id`, or -1.

    The collector numbers devices by the visible-devices list the run was given; the
    runtime numbers the same devices 0..n-1. With no restriction the two agree. A
    device outside the list belongs to another run, so it is never attributed here.
    """
    ids = _ints(visible_devices or "")
    if not ids:
        return dev_id
    return ids.index(dev_id) if dev_id in ids else _UNKNOWN_DEVICE


def _query(path: Path, sql: str, args: Sequence[Any] = ()) -> list[tuple]:
    if not path.is_file():
        return []
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error:
        return []
    try:
        return con.execute(sql, args).fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()


def _start_info(dev_dir: Path) -> dict[str, Any]:
    files = [p for p in sorted(dev_dir.glob("start_info.*")) if not p.name.endswith(".done")]
    if not files:
        raise ValueError(f"no collection start marker in {dev_dir}")
    return json.loads(files[-1].read_text())


def _session_start_ns(root: Path) -> int:
    starts = []
    for dev_dir in sorted(root.glob("device_*")):
        try:
            starts.append(int(_start_info(dev_dir)["collectionTimeBegin"]) * 1000)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return min(starts) if starts else time.time_ns()


def _unix_offset_ns(dev_dir: Path) -> int:
    """The collection's own anchor: wall epoch minus the monotonic clock its rows use."""
    info = _start_info(dev_dir)
    return int(info["collectionTimeBegin"]) * 1000 - int(info["clockMonotonicRaw"])


def _kernel_tasks(dev_dir: Path) -> list[tuple[str, int, int]]:
    types = ",".join(f"'{t}'" for t in TASK_TYPES)
    rows = _query(
        dev_dir / "sqlite" / "ai_core_op_summary.db",
        "select g.op_name, t.task_id, min(t.start_time), max(t.start_time + t.duration_time) "
        "from task_time t join ge_summary g on g.task_id = t.task_id "
        f"where t.task_type in ({types}) group by g.op_name, t.task_id order by min(t.start_time)",
    )
    return [(str(n), int(s), int(e)) for n, _tid, s, e in rows]


def _boost_mhz(dev_dir: Path) -> float:
    for file in sorted(dev_dir.glob("info.json*")):
        if file.name.endswith(".done"):
            continue
        with suppress(OSError, ValueError):
            for dev in json.loads(file.read_text()).get("DeviceInfo", []):
                freq = _float(str(dev.get("aic_frequency", "")))
                if freq > 0:
                    return freq
    return float("nan")


def _pipe_samples(
    db: Path, registers: Sequence[tuple[str, tuple[str, ...]]], lo: int, hi: int, tick: int
) -> list[tuple[float, dict]]:
    """One row per sampling interval of one engine's counter database.

    The cores of an engine are read one after another inside each interval, so a row is
    the sum of their busy cycles over the sum of their total cycles: a device-wide ratio
    of real counters at the mean timestamp of the samples that fell in that interval.
    The clock is what those cores really counted (task_cyc per elapsed ns), not a
    nameplate; a core's first tick has no preceding interval and stays NaN.
    """
    if not db.is_file():
        return []
    span = "where timestamp between ? and ?"
    tables = [reg for _name, regs in registers for reg in regs]
    slot = {reg: i + 1 for i, reg in enumerate(tables)}
    cells: dict[tuple[int, int], list[float]] = {}
    for ts, core, v in _query(db, f"select timestamp, coreid, pmucount from task_cyc {span}",
                              (lo, hi)):
        # A counter this collection never sampled stays NaN: a zero here would read as
        # a measured 0% pipe utilisation, which is a different claim from "not collected".
        cells[(ts, core)] = [float(v)] + [float("nan")] * len(tables)
    for reg in tables:
        for ts, core, v in _query(db, f"select timestamp, coreid, pmucount from {reg} {span}",
                                  (lo, hi)):
            cell = cells.get((ts, core))
            if cell is not None:
                held = cell[slot[reg]]
                cell[slot[reg]] = float(v) if not math.isfinite(held) else held + float(v)
    groups: dict[int, dict] = {}
    intervals: list[tuple[int, int, float]] = []
    last: dict[int, int] = {}
    for (ts, core), cell in sorted(cells.items()):
        if cell[0] <= 0:
            continue
        b = int(ts // tick)
        g = groups.setdefault(b, {
            "cyc": 0.0, "n": 0, "ts": 0.0,
            "regs": [0.0] * len(tables), "seen": [True] * len(tables),
        })
        g["cyc"] += cell[0]
        g["n"] += 1
        g["ts"] += ts
        for i in range(len(tables)):
            if math.isfinite(cell[1 + i]):
                g["regs"][i] += cell[1 + i]
            else:
                g["seen"][i] = False
        if core in last and ts > last[core]:
            intervals.append((b, ts - last[core], cell[0]))
        last[core] = ts
    # A core's cycles-per-elapsed-ns is its clock only over one of its own sampling
    # intervals. At the window's edges the predecessor lies outside the read range, so
    # the elapsed time spans idle stretch the counter never counted: those ratios are
    # not a clock and are dropped rather than plotted as a near-zero endpoint.
    rates: dict[int, list[float]] = {}
    if intervals:
        typical = float(np.median([dt for _b, dt, _c in intervals]))
        for b, dt, cyc in intervals:
            if 0 < dt <= 1.5 * typical:
                rates.setdefault(b, []).append(cyc / dt * 1000.0)
    out = []
    for b, g in groups.items():
        # A ratio needs both sides really counted: a pipe register no core of this
        # interval reported leaves the ratio NaN, never a fabricated 0%.
        vals = {
            name: (
                sum(g["regs"][slot[reg] - 1] for reg in regs) / g["cyc"]
                if all(g["seen"][slot[reg] - 1] for reg in regs) else float("nan")
            )
            for name, regs in registers
        }
        vals["aicore_mhz"] = float(np.mean(rates[b])) if b in rates else float("nan")
        out.append((g["ts"] / g["n"], vals))
    return sorted(out)


def _aic_samples(dev_dir: Path, lo: int, hi: int, tick: int) -> list[tuple[float, dict]]:
    """The cube (AIC) engines' pipe ratios and clock."""
    return _pipe_samples(dev_dir / "sqlite" / "aicore.db", AIC_REGISTERS, lo, hi, tick)


def _aiv_samples(dev_dir: Path, lo: int, hi: int, tick: int) -> list[tuple[float, dict]]:
    """The vector (AIV) engines' pipe ratios and clock."""
    return _pipe_samples(dev_dir / "sqlite" / "ai_vector_core.db", AIV_REGISTERS, lo, hi, tick)


def _qos_column(dev_dir: Path) -> str | None:
    """The bandwidth column the collection's own `qosEvents` assigns to the AI Core bus.

    The event list is `index:NAME` in collection order and the table's columns are
    `bw1..bwN` in that same order, so the event's column follows from what this
    collection declared - never from a fixed column number. None when the event, the
    table or the column is not there.
    """
    sample, db = dev_dir / "sample.json", dev_dir / "sqlite" / "qos.db"
    if not sample.is_file() or not db.is_file():
        return None
    try:
        events = json.loads(sample.read_text()).get("qosEvents")
    except (OSError, ValueError):
        return None
    if not isinstance(events, str):
        return None
    index = None
    for position, item in enumerate(events.split(",")):
        key, sep, name = item.strip().partition(":")
        if not sep or name.strip() != QOS_EVENT:
            continue
        index = int(key) if key.strip().isdigit() else position
        break
    if index is None:
        return None
    column = f"bw{index + 1}"
    names = {row[1] for row in _query(db, f"pragma table_info({QOS_TABLE})")}
    return column if column in names else None


def _qos_samples(dev_dir: Path, lo: int, hi: int, column: str) -> list[tuple[float, dict]]:
    """The AI Core data bus bandwidth (GB/s) at each of the sensor's own timestamps.

    These rows are on the host's monotonic clock, the same one the dispatches and the
    AI Core counters use, so no clock shift applies to them.
    """
    rows = _query(
        dev_dir / "sqlite" / "qos.db",
        f"select timestamp, {column} from {QOS_TABLE} where timestamp between ? and ? "
        "order by timestamp",
        (lo, hi),
    )
    return [
        (float(ts), {"memory_bw_gbps": float(value) / 1000.0})
        for ts, value in rows if ts is not None and value is not None
    ]


def _hbm_samples(
    dev_dir: Path, lo: int, hi: int
) -> tuple[list[tuple[float, dict]], str | None]:
    """Read+write HBM bandwidth (GB/s) summed over the stacks at each real timestamp.

    The HBM sensor counts on the device's own clock; the collection's time table gives
    the constant offset onto the host clock the dispatches are on. Without that table
    the two clocks cannot be related, and a zero offset would place every sample tens
    of seconds away from the kernel it is claimed to measure: the samples are refused
    with a reason instead of shifted by a guessed zero.
    """
    clocks = _query(dev_dir / "sqlite" / "time.db", "select dev_mon, host_mon from Time")
    if not clocks:
        return [], "no device/host clock mapping table"
    shift = int(clocks[0][1] - clocks[0][0])
    rows = _query(
        dev_dir / "sqlite" / "hbm.db",
        "select timestamp, bandwidth, event_type from HBMbwData where timestamp between ? and ?",
        (lo - shift, hi - shift),
    )
    groups: dict[int, list[float]] = {}
    for ts, bw, event in rows:
        g = groups.setdefault(int(ts) + shift, [0.0, 0.0])
        g[0 if event == "read" else 1] += float(bw) / 1000.0
    return sorted((float(ts), {"memory_bw_gbps": g[0] + g[1]}) for ts, g in groups.items()), None


def _rate_hz(rows: Sequence[tuple[float, dict]]) -> int | None:
    """The rate these samples really arrived at, from their own distinct timestamps."""
    times = sorted({t for t, _v in rows})
    if len(times) < 2:
        return None
    period = float(np.median(np.diff(times)))
    return int(round(1e9 / period)) if period > 0 else None


def _bandwidth_samples(dev_dir: Path, lo: int, hi: int) -> tuple[list[tuple[float, dict]], str]:
    """The fastest bandwidth sensor that really delivered data in this window.

    The QoS sensor samples the AI Core data bus every ~100 us on the host's own clock.
    When its event or column is absent, or it recorded nothing but zeroes across the
    window, the HBM sensor's own slower samples are used instead - and the label says
    which sensor and rate ran, so a 100 Hz curve is never presented as a 10 kHz one.
    The HBM sensor counts on the device clock: without the collection's clock mapping
    its samples cannot be placed at all, and the curve is reported as not collected.
    """
    column = _qos_column(dev_dir)
    if column is not None:
        rows = _qos_samples(dev_dir, lo, hi, column)
        if any(v["memory_bw_gbps"] > 0 for _t, v in rows):
            rate = _rate_hz(rows)
            return rows, f"{QOS_EVENT} {rate} Hz ({column})" if rate else f"{QOS_EVENT} ({column})"
    rows, refused = _hbm_samples(dev_dir, lo, hi)
    why = "no QoS event/column" if column is None else "QoS samples all zero"
    if refused is not None:
        return [], f"HBM read+write not collected ({why}; {refused})"
    rate = _rate_hz(rows)
    return rows, f"HBM read+write {rate} Hz ({why})" if rate else f"HBM read+write ({why})"


def _metric_rows(
    dev_dir: Path, platform: Platform, hz: int, offset: int,
    tasks: Sequence[tuple[str, int, int]], session_ns: int,
) -> tuple[np.ndarray, str, int | None]:
    """Every sensor's own samples merged by timestamp, one row per real instant.

    A row carries only the curves its sensor measured at that instant; every other
    curve is NaN, so a reader connects each curve through its own measured points and
    nothing is invented between them. Coincident samples of one metric (the two engine
    families reporting on the same tick) are averaged, which is an average of real
    measurements at one instant, not a resampling.
    """
    dtype = np.dtype([("time", "<i8")] + [(c.name, "<f8") for c in platform.curves])
    if not tasks:
        return np.zeros(0, dtype=dtype), "no dispatch in the traced range", None
    lo = min(s for _n, s, _e in tasks)
    hi = max(e for _n, _s, e in tasks)
    tick = max(1, int(1e9 / hz))
    aic = _aic_samples(dev_dir, lo, hi, tick)
    aiv = _aiv_samples(dev_dir, lo, hi, tick)
    bandwidth, label = _bandwidth_samples(dev_dir, lo, hi)
    boost = _boost_mhz(dev_dir)
    # The two engine families report one tick microseconds apart: that is one instant
    # of one sampler, so their readings average into one row at the mean of their own
    # timestamps. Keying on each raw timestamp splits it in two and makes a 100 Hz
    # tick look like a kHz sensor.
    ticks: dict[int, list[float]] = {}
    tick_vals: dict[int, dict[str, list[float]]] = {}
    for ts, vals in [*aic, *aiv]:
        b = int(ts // tick)
        ticks.setdefault(b, []).append(ts)
        acc = tick_vals.setdefault(b, {})
        for name, value in vals.items():
            acc.setdefault(name, []).append(float(value))
    merged: dict[int, dict[str, list[float]]] = {}
    for b, acc in tick_vals.items():
        row = merged.setdefault(int(sum(ticks[b]) / len(ticks[b])), {})
        for name, values in acc.items():
            row.setdefault(name, []).extend(values)
    for ts, vals in bandwidth:
        row = merged.setdefault(int(ts), {})
        for name, value in vals.items():
            row.setdefault(name, []).append(float(value))
    rows = []
    for ts in sorted(merged):
        mean = {name: sum(v) / len(v) for name, v in merged[ts].items()}
        if "aicore_mhz" in mean and math.isfinite(boost):
            mean["aicore_max_mhz"] = boost
        values: list[Any] = [ts + offset - session_ns]
        for curve in platform.curves:
            present = [mean[m] for m in curve.metrics if m in mean]
            total = sum(present) if len(present) == len(curve.metrics) else float("nan")
            values.append(total * curve.scale if math.isfinite(total) else float("nan"))
        rows.append(tuple(values))
    return np.array(rows, dtype=dtype), label, _rate_hz([*aic, *aiv])


@contextmanager
def _device_elf_path(file: Path, objcopy: str | None):
    """The extracted device image as a real file, or None when it cannot be extracted.

    The disassembler needs a path, so the image stays on disk for the whole reading of
    one built file instead of being copied out and thrown away.
    """
    if objcopy is None:
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="weaveprof-dev-") as tmp:
        dest = Path(tmp) / "device.elf"
        done = subprocess.run(
            [objcopy, "-O", "binary", "--only-section=.aicore_binary", str(file), str(dest)],
            capture_output=True, text=True,
        )
        if done.returncode != 0 or not dest.is_file():
            yield None
            return
        yield dest if dest.read_bytes()[:4] == b"\x7fELF" else None


def _elf_sections(data: bytes) -> tuple[list[tuple], list[str]]:
    """Section headers and their names, in order, of a little-endian ELF64 image."""
    if len(data) < 64:
        return [], []
    shoff, = struct.unpack_from("<Q", data, 0x28)
    entsize, num, strndx = struct.unpack_from("<HHH", data, 0x3A)
    secs = [
        struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * entsize)
        for i in range(num) if shoff + i * entsize + 64 <= len(data)
    ]
    if strndx >= len(secs):
        return [], []
    sh = secs[strndx]
    names = data[sh[4]:sh[4] + sh[5]]
    return secs, [
        names[s[0]:names.find(b"\0", s[0])].decode(errors="replace") for s in secs
    ]


def _elf_functions(data: bytes) -> list[tuple[str, bytes]]:
    """Each function's own bytes, cut at the symbol table's real function bounds.

    A function is `[st_value, st_value + st_size)` inside `.text`; a symbol that names
    no range inside it is not a function body and is skipped. An image without a symbol
    table yields nothing: there is then no way to say which function holds a probe, and
    guessing one would hand every function the whole section's tags.
    """
    secs, names = _elf_sections(data)
    by = dict(zip(names, secs, strict=True))
    if not {".text", ".symtab", ".strtab"} <= by.keys():
        return []
    t = by[".text"]
    base, start, size = t[3], t[4], t[5]
    text = data[start:start + size]
    text_index = names.index(".text")
    st, ss = by[".symtab"], by[".strtab"]
    strings = data[ss[4]:ss[4] + ss[5]]
    blob = data[st[4]:st[4] + st[5]]
    es = st[9] or 24
    found: list[tuple[str, bytes]] = []
    for off in range(0, len(blob) - es + 1, es):
        st_name, st_info, _other, shndx, value, fsize = struct.unpack_from("<IBBHQQ", blob, off)
        if (st_info & 0xF) != 2 or shndx != text_index:  # STT_FUNC inside .text
            continue
        lo = value - base
        if fsize <= 0 or lo < 0 or lo + fsize > len(text):
            continue
        name = strings[st_name:strings.find(b"\0", st_name)].decode(errors="replace")
        if name:
            found.append((name, text[lo:lo + fsize]))
    return found


_FUNC_HEAD = re.compile(r"^([0-9a-f]+)\s+<(.+)>:\s*$")
_INSN_LINE = re.compile(r"^\s*([0-9a-f]+):\s+(.*)$")
_BRANCH_TARGET = re.compile(r"\b0x([0-9a-f]+)\b")


def _disassemble(
    device: Path, objdump: str | None
) -> dict[str, tuple[dict[str, int], tuple[Op, ...]]]:
    """Per-function instruction counts and code from the toolchain's own disassembler.

    A function the disassembler cannot decode gets no entry at all. Empty counts are
    the honest answer there, and the structure check reports that it had no instruction
    evidence instead of comparing two zeroes nobody measured.
    """
    if objdump is None:
        return {}
    done = subprocess.run([objdump, "-d", str(device)], capture_output=True, text=True)
    return _parse_disassembly(done.stdout) if done.returncode == 0 else {}


def _parse_disassembly(text: str) -> dict[str, tuple[dict[str, int], tuple[Op, ...]]]:
    """One function's mnemonics and code from `objdump -d` output, or nothing for it.

    The disassembler prints `<not available>` for every word of a target it has no
    decoder for; that is a missing decoder, not an empty function, so the function is
    left out rather than reported as zero instructions. The marker may follow the raw
    machine-code bytes in the second column, so both columns are checked: a `<not`
    mnemonic is never a measurement.
    """
    found: dict[str, tuple[dict[str, int], tuple[Op, ...]]] = {}
    name: str | None = None
    rows: list[tuple[int, str, str]] = []
    undecodable = False

    def keep() -> None:
        if name is None or undecodable or not rows:
            return
        counts: dict[str, int] = {}
        spans: list[tuple[int, int]] = []
        for addr, mnemonic, operands in rows:
            counts[mnemonic] = counts.get(mnemonic, 0) + 1
            target = _BRANCH_TARGET.search(operands) if mnemonic[:1] in "bj" else None
            if target is not None and int(target.group(1), 16) <= addr:
                spans.append((int(target.group(1), 16), addr))
        found[name] = (
            counts,
            tuple(
                Op(
                    mnemonic=mnemonic,
                    in_loop=any(lo <= addr <= hi for lo, hi in spans),
                    probe=None,
                )
                for addr, mnemonic, _operands in rows
            ),
        )

    for line in text.splitlines():
        if head := _FUNC_HEAD.match(line):
            keep()
            name, rows, undecodable = head.group(2), [], False
            continue
        if name is None or not (insn := _INSN_LINE.match(line)):
            continue
        fields = insn.group(2).split("\t")
        if (
            insn.group(2).lstrip().startswith("<")
            or len(fields) < 2
            or not fields[1].strip()
            or fields[1].strip().startswith("<")
            or "<not available>" in insn.group(2)
        ):
            undecodable = True
            continue
        mnemonic = fields[1].split()[0].split(".")[0]
        rows.append((int(insn.group(1), 16), mnemonic, fields[-1]))
    keep()
    return found


def _scan_tags(text: bytes) -> frozenset[int]:
    """Probe id literals from move-immediate instructions of ONE function's bytes.

    The move sub-opcode encodes the destination register, so every move low half is
    collected; extra constants are harmless (the check intersects with the plan tags).
    The caller passes one function's slice, never the whole `.text`: a tag found in
    another function is not this function's probe.
    """
    tags: set[int] = set()
    for off in range(0, len(text) - 3, 4):
        word = struct.unpack_from("<I", text, off)[0]
        if (word >> 24) == 0x07:
            imm = word & 0xFFFF
            tags.add(imm)
            tags.add(imm | _TAG_END)
    return frozenset(tags)


class _PowerSampler:
    """Board power around run 6, from the driver's management library when it is there.

    The library reads the current board power in well under a millisecond, so one
    kernel is resolved and the reading is an instant one (sensor code 1). Without it
    the CLI's real-time power field is polled instead: each read costs a fraction of a
    second, so those rows say how long their own query took and the aligner keeps them
    for whole-run power rather than pretending they resolve the kernel.
    """

    def __init__(
        self, devices: Sequence[tuple[int, int, str]], interval_s: float,
        min_refresh_ns: int | None = None, labels: Mapping[str, str] | None = None,
    ) -> None:
        self._devices = list(devices)
        self._labels = dict(labels or {})
        self._min_refresh_ns = min_refresh_ns if (min_refresh_ns or 0) > 0 else None
        self._dcmi = _dcmi() if self._devices else None
        self.interval_s = (
            interval_s if self._dcmi is not None else max(interval_s, SMI_MIN_INTERVAL_S)
        )
        self._source = (
            "DCMI instant board power" if self._dcmi is not None
            else "npu-smi real-time board power (polled)"
        )
        self.why: str | None = None if self._devices else "not available: no device in scope"
        self._rows: dict[str, list] = {uuid: [] for _o, _p, uuid in self._devices}
        self._truncated: set[str] = set()
        self._stop, self._ready = threading.Event(), threading.Event()
        self._thread: threading.Thread | None = None
        self._began: int | None = None
        self._ended: int | None = None
        self._error: Exception | None = None

    def start(self) -> None:
        if self.why is not None or self._thread is not None or self._stop.is_set():
            return
        self._began = time.monotonic_ns()
        if not self._devices:
            self._ready.set()
            return
        self._thread = threading.Thread(target=self._poll, name="weaveprof-power", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=10.0):
            self._stop.set()
            self.why = "not available: power sensor initialization timed out"
        elif self._error is not None:
            self._stop.set()
            self.why = f"not available: {type(self._error).__name__}: {self._error}"

    def _power_w(self, phys: int) -> float:
        if phys < 0:
            return float("nan")
        if self._dcmi is not None:
            value = ctypes.c_int()
            if self._dcmi.dcmi_get_device_power_info(phys, 0, ctypes.byref(value)) == 0:
                return value.value / 10.0
            return float("nan")
        return _float(_common(phys).get("NPU Real-time Power(W)", ""))

    def _poll(self) -> None:
        try:
            while not self._stop.is_set():
                began = time.monotonic_ns()
                for _o, phys, uuid in self._devices:
                    if self._stop.is_set():
                        break
                    rows = self._rows[uuid]
                    if len(rows) >= POWER_MAX_ROWS:
                        self._truncated.add(uuid)
                        continue
                    m0, u0 = time.monotonic_ns(), time.time_ns()
                    power = self._power_w(phys)
                    m1, u1 = time.monotonic_ns(), time.time_ns()
                    if self._stop.is_set():
                        break
                    rows.append((
                        (m0 + m1) // 2, (u0 + u1) // 2, max(0, m1 - m0),
                        0, power, float("nan"), 0, 1,
                    ))
                # The sensor is ready once one whole pass really read every device,
                # not when the worker ends: start() waits for the first readings.
                self._ready.set()
                self._stop.wait(max(0.0, self.interval_s - (time.monotonic_ns() - began) / 1e9))
        except Exception as error:  # noqa: BLE001 - an optional sensor never fails a run
            self._error = error
        finally:
            self._ready.set()

    def stop(self) -> PowerData | None:
        if self._ended is None:
            self._ended = time.monotonic_ns()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(15.0, self.interval_s * 10))
            if self._thread.is_alive():
                self.why = "not available: power sampler thread did not stop in time"
                return None
            self._thread = None
        err = self._error
        err_msg = f"{type(err).__name__}: {err}" if err is not None else None
        if err_msg and self.why is None:
            self.why = f"not available: {err_msg}"
        samples, names, sources, kinds, refresh = {}, {}, {}, {}, {}
        for _o, phys, uuid in self._devices:
            rows = self._rows.get(uuid, [])
            if not rows:
                continue
            arr = np.array(rows, dtype=POWER_DTYPE)
            ok = np.isfinite(arr["power_w"]) & (arr["power_w"] > 0)
            if not ok.any():
                continue
            samples[uuid], names[uuid] = arr, self._labels.get(uuid, f"Ascend NPU {phys}")
            codes = {int(c) for c in arr["sensor_code"][ok].tolist() if int(c) in (1, 2)}
            if codes == {1}:
                kinds[uuid] = "instant"
                sources[uuid] = (
                    f"{self._source} (instant reading"
                    + (
                        f", >={self._min_refresh_ns / 1e6:.0f} ms refresh)"
                        if self._min_refresh_ns is not None else ", refresh period unverified)"
                    )
                )
                if self._min_refresh_ns is not None:
                    refresh[uuid] = int(self._min_refresh_ns)
            elif codes == {2}:
                kinds[uuid] = "average"
                sources[uuid] = f"{self._source} (averaged reading)"
            else:
                kinds[uuid] = "mixed"
                sources[uuid] = f"{self._source} (mixed instant/average readings)"
        if not samples:
            self.why = self.why or f"not available: {self._source} returned no readable samples"
            return None
        cap = (
            (self._began, self._ended)
            if self._began is not None and self._ended is not None else None
        )
        note = "board sensor readings without interpolation; curves need a verified refresh period"
        if self._truncated:
            note += (
                f"; row capacity {POWER_MAX_ROWS} reached for "
                f"{', '.join(sorted(self._truncated))}: sampling stopped early"
            )
        return PowerData(
            self._source, self.interval_s, samples, names, sources, kinds, refresh,
            capture_window_mono_ns=cap, complete=(err is None and not self._truncated),
            truncated_uuids=frozenset(self._truncated), error=err_msg, note=note,
        )

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(15.0, self.interval_s * 10))
            self._thread = None
