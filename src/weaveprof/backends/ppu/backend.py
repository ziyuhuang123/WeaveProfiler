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

from weaveprof.backends.base import Gpu, Platform, TimerCalibration, Tool
from weaveprof.backends.nvidia.backend import (
    ASK_TIMEOUT_S,
    HW_DEVICES_ENV,
    NSYS_ENV,
    REPORT,
    Nvidia,
    _select_hardware_devices,
    _uuid,
    _version,
)
from weaveprof.engine.formats.vocab import HardwareMode
from weaveprof.engine.model import CaptureData, HardwareData, Instance, Op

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
_GPM_STATE = re.compile(
    r"\s*PPU\s+([0-9]{1,6})\s+GPM\s+(stream|sample)\s+state:\s*(Enabled|Disabled)\.?\s*",
    re.IGNORECASE,
)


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


def _gpm_status() -> dict[str, Any]:
    """Read physical GPM state. A stream can contend for counters even as root.

    The collector's device help and counter-list validation do not reserve the PMU.
    Neither GPM flag identifies a counter owner or proves that collection will fail.
    """
    program = shutil.which("ppu-smi") or shutil.which("/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi")
    if not program:
        return {"devices": [], "why": "GPM state unknown (ppu-smi not found)"}
    states: dict[int, dict[str, bool | None]] = {}
    for kind, flag in (("stream", "-g"), ("sample", "--get-sample-state")):
        try:
            done = _ask([program, "gpm", flag], timeout=3)
        except UnicodeError:
            continue
        if done is None or done.returncode:
            continue
        for line in (done.stdout or "").splitlines():
            match = _GPM_STATE.fullmatch(line)
            if not match or match[2].lower() != kind:
                continue
            index = int(match[1])
            row = states.setdefault(index, {})
            value = match[3].lower() == "enabled"
            row[kind] = value if row.get(kind, value) == value else None
    devices = [
        {"index": i, "stream": row.get("stream"), "sample": row.get("sample")}
        for i, row in sorted(states.items())
    ]
    enabled = [str(d["index"]) for d in devices if d["stream"] or d["sample"]]
    if enabled:
        why = (
            f"GPM enabled on physical PPU {','.join(enabled)}. GPM may contend with Asight "
            "for counters. Check ppu-smi gpm -g and --get-sample-state. Only with exclusive "
            "access and authorization, pause originally enabled streams with "
            "ppu-smi gpm -i <ids> -s 0 and restore those same streams with -s 1 on exit."
        )
    elif not devices or any(None in d.values() for d in devices):
        why = "GPM state unknown or incomplete. Check ppu-smi gpm -g and --get-sample-state."
    else:
        why = "GPM disabled on reported devices. Counter ownership is unknown."
    return {"devices": devices, "why": why}


class Ppu(Nvidia):
    name = "ppu"
    # The allocation wrapper may already have restored board state by readout time.
    # Do not attribute this failure to a post-run snapshot of a shared machine.
    missing_metrics_hint = (
        "Check hardware.metric_set.gpm in weaveprof doctor before retrying. "
        "GPM can compete for Asight counters even as root. Query the physical PPUs "
        "with ppu-smi gpm -g and ppu-smi gpm --get-sample-state."
    )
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

    def power_scope(
        self, env: Mapping[str, str] | None = None, *, wide: bool = False
    ) -> dict[str, str]:
        """Inherit the caller's device scope for a direct run, never for a wide one.

        A wide scope must stay wide after it reaches the NVML sampler: merging the
        parent environment there would put its visible-devices restriction back.
        """
        scope = dict(env or {}) if wide else {**os.environ, **(env or {})}
        return super().power_scope(scope, wide=wide)

    def power_sampler(self, env: Mapping[str, str] | None = None,
                      platform: Platform | None = None) -> Any:
        return super().power_sampler(env, platform)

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
        return True, f"{COLLECTOR} at {found} listed devices. Counter access is untested."

    def check_metric_set(self, platform: Platform) -> dict[str, Any]:
        # Keep support independent of transient counter contention.
        return {**self._metric_support(platform), "gpm": _gpm_status()}

    def _metric_support(self, platform: Platform) -> dict[str, Any]:
        name = platform.metric_set
        found = _collector()
        if not found:
            return {"name": name, "supported": None, "why": f"{COLLECTOR} is not on PATH"}
        if name == "none":
            metrics = _counter_list(platform)
            check = _ask([found, "profile", "--check-ppu-metrics-list=" + metrics])
            if check is None:
                return {"name": name, "supported": None, "why": "counter list check unavailable"}
            ok = check.returncode == 0 and bool(re.search(r"\bPASS\b", check.stdout or ""))
            return {"name": name, "supported": ok,
                    "why": "counter list accepted" if ok else "counter list was not confirmed"}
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
                if platform.metric_set == "none":
                    command.append("--ppu-metrics-list=" + _counter_list(platform))
        dest = output_dir if output_dir is not None else raw_dir
        return [
            *command, "--trace=hggc", "--sample=none", "--capture-range=hggcProfilerApi",
            "--capture-range-end=stop", "--wait=primary",
            f"--output={dest / f'{REPORT}-{secrets.token_hex(8)}'}",
        ]

    def read(
        self, raw_dir: Path, platform: Platform, visible_devices: str | None,
        devices: Sequence[tuple[int, str]] = (), frequency_hz: int | None = None,
        output_dir: Path | None = None, targets: Sequence[tuple[str, int]] = (),
    ) -> CaptureData:
        # process-* helper directories make this a production capture: without verified
        # (device, pid) identities the alignment would degrade to a device intersection.
        require_targets = any(raw_dir.parent.glob("process-*"))
        if require_targets and not targets:
            raise ValueError(
                f"{raw_dir.parent}: the run's target processes left no verified (device, pid) "
                "identity, so a device-only intersection cannot prove the capture is this run's"
            )
        source_dir = output_dir if output_dir is not None else raw_dir
        reports = sorted(source_dir.glob(f"{REPORT}*.asysrep"))
        exports = sorted(source_dir.glob(f"{REPORT}*.sqlite"))
        if len(reports) > 1 or len(exports) > 1:
            raise ValueError(f"more than one collection in {source_dir}")
        if not reports and not exports:
            raise FileNotFoundError(f"no collection in {source_dir}")
        if reports and exports and reports[0].stem != exports[0].stem:
            raise ValueError(
                f"{source_dir}: {reports[0].name} and {exports[0].name} are not the same "
                "collection: the report and its export must share one stem"
            )
        database = exports[0] if exports else reports[0].with_suffix(".sqlite")
        if not exports:
            done = _ask([_collector(), "export", f"--output={database}", str(reports[0])])
            if done is None or done.returncode != 0:
                raise RuntimeError(f"collector export failed: {done and done.stderr[-300:]}")
        kernels, names, mangled = _kernels(database)
        if visible_devices is not None:  # asys IDs are physical; the run reports ordinals
            scope = {**os.environ, HW_DEVICES_ENV: "all", self.devices_variable: visible_devices}
            order = {d: i for i, (d, _) in enumerate(self.hardware_devices(scope))}
            # A physical ID outside the run's visible map is isolated as -1: it can never
            # collide with a reported ordinal (>= 0) in launch attribution. Falling back
            # to the raw ID would map an unseen device onto ordinal 0's work.
            kernels["device"] = [order.get(int(d), -1) for d in kernels["device"]]
        hardware = (
            _hardware(
                reports[0], database, platform, devices, frequency_hz,
                self._target_dispatch_groups(devices, targets),
                require_targets,
            )
            if devices and reports else None
        )
        return CaptureData(
            "asight hggc trace", visible_devices, kernels, names, mangled, hardware,
            # Kernel activity timestamps are CLOCK_MONOTONIC ns, the board-power sampler's
            # own clock; the wall anchor is that clock's epoch offset.
            0, time.time_ns() - time.monotonic_ns(),
        )

    def _target_dispatch_groups(
        self, devices: Sequence[tuple[int, str]], targets: Sequence[tuple[str, int]],
    ) -> tuple[tuple[int, int], ...]:
        """The run's own `(physical device, pid)` pairs for dispatch-level verification.

        Each target `(UUID, pid)` is resolved to the collector's physical device index by
        normalized UUID -- first among the sampled `devices`, then against the machine's
        full listing (a `WEAVEPROF_HW_DEVICES=first` call samples one card but may run on
        several). A target whose card cannot be resolved is refused, never dropped: an
        unverifiable process identity must not silently weaken the same-capture check.
        """
        if not targets:
            return ()
        index_of = {_uuid(u): i for i, u in devices}
        if any(_uuid(u) not in index_of for u, _ in targets):
            scope = {**os.environ, HW_DEVICES_ENV: "all"}
            scope.pop(self.devices_variable, None)
            for i, u in self.hardware_devices(scope):
                index_of.setdefault(_uuid(u), i)
        pairs = []
        for u, pid in targets:
            key = _uuid(u)
            if key not in index_of:
                raise ValueError(
                    f"the run's process {pid} reports GPU {u!r}, which is not a device of "
                    "this machine: its dispatch identity cannot be verified against the capture"
                )
            pairs.append((index_of[key], int(pid)))
        return tuple(pairs)

    def read_binaries(self, files: Sequence[Path]) -> tuple[Instance, ...]:
        found = []
        for file in files:
            isa = _ask([DISASSEMBLER, "--dump-isa", str(file)])
            if isa is None or isa.returncode != 0:
                continue
            resources = _resources(_ask([DISASSEMBLER, "--dump-resource-usage=all", str(file)]))
            sections, label_maps = _functions(isa.stdout), _branch_labels(isa.stdout)
            for (name, body, addresses), labels in zip(sections, label_maps, strict=True):
                usage = resources.get(name)
                if usage is None:
                    raise ValueError(f"{file}: {DISASSEMBLER} does not list resources of {name}")
                registers, shared = usage
                mnemonics = [_mnemonic(text.split("\t", 1)[0]) for text in body]
                found.append(Instance(
                    file, name, None, registers, shared, dict(Counter(mnemonics)),
                    _tags(body), _code(body, addresses, mnemonics, labels),
                ))
        return tuple(found)

    def calibrate_timer_domains(
        self,
        platform: Platform,
        env: Mapping[str, str] | None = None,
        *,
        work_dir: Path | None = None,
    ) -> TimerCalibration | None:
        """Measure the constant offset between the two wall-timer domains of EACH card.

        The zeros of a device's dies belong to that device: two cards of the same model
        need not share them, so the probe is run once per target device, restricted to
        that physical device, and every answer is kept under its GPU UUID. A small probe
        kernel elects one representative CTA per domain (by SM id); the two exchange
        `_CALIBRATION_ROUNDS` atomic ping-pong handshakes, each giving the pair's
        wall-timer readings `(t0_a, t1, t0_b)`. The intersection of the rounds' feasible
        offset intervals gives `offset[1]`, with error at most half its width.

        Returns None -- honestly uncalibrated, for the gate to refuse -- when this
        machine has no such device or the probe cannot be built. A card whose own run
        fails, whose readings are not causal, or whose probe does not self-report the
        SAME physical UUID it was restricted to (the runtime-API identity loop) is left
        OUT of `by_uuid`: the gate then refuses that card's cross-domain timeline, and no
        other card's offsets are borrowed for it. Never a guess from the records.

        The probe is built and run inside `work_dir` (the caller's isolated working
        directory) when given, never in a shared system temporary directory.
        """
        if len(platform.timer_domains) != 2 or not self.gpus():
            return None
        try:
            # The caller's own visible-devices restriction names the card the run uses.
            # `env` is run.json's overlay alone: reading it without the parent environment
            # falls back to the machine's FIRST card whenever run.json sets no env, so the
            # probe would measure another card's zeros and key them under another UUID.
            devices = self.hardware_devices({**os.environ, **(env or {})})
        except Exception:  # noqa: BLE001 - uncalibrated, never guessed
            return None
        arch = next((a for a in platform.archs if a.startswith("sm_")), None)
        compiler = shutil.which("nvcc")
        if not devices or arch is None or compiler is None:
            return None
        units0 = platform.timer_domains[0].units
        units1 = platform.timer_domains[1].units
        parent = Path(work_dir) if work_dir is not None else None
        with tempfile.TemporaryDirectory(prefix="weaveprof-calibrate-", dir=parent) as temp:
            source, binary = Path(temp) / "probe.cu", Path(temp) / "probe"
            source.write_text(_CALIBRATION_PROBE, encoding="utf-8")
            built = _ask(
                [compiler, "-O2", f"-arch={arch}", str(source), "-o", str(binary)], timeout=300
            )
            if built is None or built.returncode != 0:
                return None
            by_uuid: dict[str, TimerCalibration] = {}
            for index, uuid in devices:
                run_env = {**os.environ, **(env or {}), self.devices_variable: str(index)}
                done = _ask(
                    [str(binary), ",".join(map(str, units0)), ",".join(map(str, units1))],
                    timeout=120, env=run_env,
                )
                if done is None or done.returncode != 0:
                    continue
                card = _card_calibration(done.stdout, platform, units0, units1, uuid)
                if card is not None:
                    by_uuid[uuid] = card
        if not by_uuid:
            return None
        if len(by_uuid) == 1:
            only = next(iter(by_uuid.values()))
            return TimerCalibration(
                dict(only.offsets_ticks), only.uncertainty_ns, only.source,
                representative_units=only.representative_units, by_uuid=by_uuid,
            )
        # Several cards: no single offset is true of all of them, so the single-card view
        # stays empty and every reader must go through `by_uuid`.
        return TimerCalibration(
            {}, 0,
            f"atomic ping-pong handshake on {len(by_uuid)} devices, one measurement per GPU "
            "UUID: see by_uuid (the cards' offsets are their own, never shared)",
            by_uuid=by_uuid,
        )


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


def _hardware(
    report: Path, database: Path, platform: Platform,
    devices: Sequence[tuple[int, str]], frequency_hz: int | None,
    targets: Sequence[tuple[int, int]] = (),
    require_targets: bool = False,
) -> HardwareData | None:
    rows = _stats_csv(report, "metrics", METRIC_REPORT)
    if not rows:
        return None
    kern = _stats_csv(report, "kernels", KERNEL_REPORT)
    if not kern:
        return None
    offset = _dispatch_offset(database, kern, devices, targets, require_targets)
    frequency_metrics = {
        metric for curve in platform.curves if curve.unit == "mhz" for metric in curve.metrics
    }
    fractions = {
        metric for curve in platform.curves if curve.unit == "pct" and curve.scale == 100.0
        for metric in curve.metrics
    }
    explicit = platform.metric_set == "none"
    requested = {metric for curve in platform.curves for metric in curve.metrics}
    by_device: dict[int, dict[int, dict[str, float]]] = {}
    for row in rows:
        try:
            index = int(row["Device ID"])
            at = int(row["Start (ns)"]) + offset
            value, column_unit = _metric_value(row)
            name = row["Name"]
        except (KeyError, TypeError, ValueError):
            continue
        if name not in requested:
            continue
        if name in fractions and not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} outside the declared [0, 1] range: {value}")
        if name in frequency_metrics:
            value *= _frequency_scale_to_mhz(row, name, column_unit)
        by_device.setdefault(index, {}).setdefault(at, {})[name] = value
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
            # The explicit PM group is sampled atomically. A finite counter at a
            # different timestamp cannot supply a missing value inside the launch.
            if explicit and (not len(table) or not np.isfinite(table[curve.name]).all()):
                raise ValueError(
                    f"PPU counter collection incomplete on device {index}: {curve.name}"
                )
        samples[index] = table
    missing = tuple(
        c.name for c in platform.curves
        if any(not len(samples[i]) or bool(np.isnan(samples[i][c.name]).all()) for i, _ in devices)
    )
    actual = (frequency_hz if isinstance(frequency_hz, int) and frequency_hz > 0
              else platform.metric_frequency_hz)
    description = "PM counters" if explicit else platform.metric_set
    return HardwareData(
        f"asight device metrics {description}, requested {actual} Hz",
        actual, samples, {i: _uuid(u) for i, u in devices}, missing,
    )


_CALIBRATION_ROUNDS = 16


def _pingpong_offset(
    rounds: Sequence[tuple[int, int, int]], timer_hz: int
) -> tuple[int, int] | None:
    """`(offset[1], uncertainty_ns)` from the handshake's raw wall-timer tick triples.

    Each round is `(t0_a, t1, t0_b)`: domain 0 reads before sending and after receiving,
    domain 1 reads in between. The two clocks are NOT comparable as they stand -- domain
    1's timer reads `d` ticks off domain 0's -- so causality constrains the offset, not
    the raw readings: `a_i <= t_i - d <= b_i`, i.e. `t_i - b_i <= d <= t_i - a_i`. A round
    is usable when its own readings are ordered (`b_i >= a_i`); a legal offset may sit
    far outside `[a_i, b_i]` (a one-way handshake delay smaller than the offset).

    The offset must satisfy EVERY round at once, so the feasible intervals are
    intersected: `lower = max(t_i - b_i)`, `upper = min(t_i - a_i)`. An empty intersection
    (`lower > upper`) means the rounds contradict each other -- drift, or an offset that
    is not constant -- and the calibration is refused. Otherwise the midpoint
    `(lower + upper) // 2` is the offset and `max(offset - lower, upper - offset)` its
    error in ticks, converted to ns at the wall timer's tick rate and rounded UP.
    None when no rounds were given, a reading is not an integer tick count, a round's own
    readings are unordered, or the intersection is empty -- never a guess.
    """
    if not len(rounds):
        return None
    lower: int | None = None
    upper: int | None = None
    for triple in rounds:
        if len(triple) != 3 or not all(
            isinstance(v, int) and not isinstance(v, bool) for v in triple
        ):
            return None
        a, t, b = triple
        if b < a:
            return None
        lo, hi = t - b, t - a
        lower = lo if lower is None else max(lower, lo)
        upper = hi if upper is None else min(upper, hi)
    if lower is None or upper is None or lower > upper:
        return None
    offset = (lower + upper) // 2
    uncertainty_ticks = max(offset - lower, upper - offset)
    uncertainty_ns = (uncertainty_ticks * 1_000_000_000 + timer_hz - 1) // timer_hz
    return offset, uncertainty_ns


def _card_calibration(
    stdout: str, platform: Platform, units0: Sequence[int], units1: Sequence[int], uuid: str
) -> TimerCalibration | None:
    """One card's measurement from its own probe run, or None when that run says nothing
    usable: a FAULT, a missing representative, the wrong number of rounds, a representative
    outside its domain, rounds whose feasible intervals do not intersect, or a probe that
    does not self-report the SAME physical UUID it was meant to measure. The UUID closes
    the identity loop (`expected == probe_reported`): a missing or mismatched self-report
    refuses this card's calibration rather than attributing a measurement to the wrong card."""
    try:
        parsed = _parse_probe(stdout)
    except ValueError:
        return None
    if parsed is None:
        return None
    rounds, smids, reported = parsed
    if reported is None or not _uuid(uuid) or _uuid(reported) != _uuid(uuid):
        return None
    if (
        len(rounds) != _CALIBRATION_ROUNDS
        or smids[0] not in units0 or smids[1] not in units1
    ):
        return None
    measured = _pingpong_offset(rounds, platform.timer_hz)
    if measured is None:
        return None
    offset, uncertainty_ns = measured
    return TimerCalibration(
        {0: 0, 1: offset}, uncertainty_ns,
        f"atomic ping-pong handshake, {_CALIBRATION_ROUNDS} rounds, feasible-interval "
        f"midpoint (SM {smids[0]} <-> SM {smids[1]}) on GPU {uuid}",
        representative_units=(smids[0], smids[1]),
    )


def _parse_probe(
    text: str,
) -> tuple[list[tuple[int, int, int]], tuple[int, int], str | None] | None:
    """The probe's `UUID x`, `SM a b` and `ROUND t0_a t1 t0_b` lines; None on a FAULT or no
    SM line. The UUID is the device's own runtime self-report, or None when the probe never
    prints one (a legacy or silent probe whose card identity is then unproven)."""
    rounds: list[tuple[int, int, int]] = []
    smids: tuple[int, int] | None = None
    uuid: str | None = None
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "FAULT":
            return None
        if parts[0] == "UUID" and len(parts) == 2:
            uuid = parts[1]
        elif parts[0] == "SM" and len(parts) == 3:
            smids = (int(parts[1]), int(parts[2]))
        elif parts[0] == "ROUND" and len(parts) == 4:
            rounds.append((int(parts[1]), int(parts[2]), int(parts[3])))
    if smids is None:
        return None
    return rounds, smids, uuid


# The cross-domain calibration microkernel. One thread per CTA; each CTA reads its SM id
# and the first CTA of each domain (elected by atomicCAS) becomes that domain's
# representative. The two exchange ROUNDS handshakes through a global flag: domain 0
# reads its wall timer before sending and after the reply arrives, domain 1 reads it
# between. Every spin is bounded so a missing representative faults instead of hanging.
# The wall timer read is the same one the recorder's anchors use (%globaltimer), so the
# measured offset is in the anchors' own ticks.
#
# The flag carries a MONOTONIC round tag, never a recycled state: round r is announced
# with `2*r+1` and answered with `2*r+2`, so the sequence is 1,2,3,4,... and the value 0
# exists only before the first request. A three-state handshake that returns to 0 between
# rounds loses a round deterministically: domain 0 can write 0 and then the next round's
# 1 before domain 1 ever observed the 0, and domain 1 then waits for a state that already
# came and went until it faults. Every read and write of the flag is atomic, and each
# side fences system-wide before publishing (release) and after observing (acquire), so
# the wall-timer readings written to `out` are visible to the other domain and the host.
_CALIBRATION_PROBE = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define ROUNDS 16

__device__ __forceinline__ uint64_t wall_ticks() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint64_t cycles() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t));
    return t;
}

__device__ __forceinline__ int in_units(uint32_t sm, const uint32_t* units, int n) {
    for (int i = 0; i < n; ++i) if (units[i] == sm) return 1;
    return 0;
}

/* Acquire: spin on an atomic read until the wanted round tag is published, then fence
 * so everything the other domain wrote before its release is visible here. */
__device__ __forceinline__ int wait_flag(int* flag, int want, int* fault) {
    uint64_t start = cycles();
    while (atomicAdd(flag, 0) != want) {
        if (cycles() - start > (1ULL << 31)) { *fault = 1; return 0; }
    }
    __threadfence_system();
    return 1;
}

/* Release: publish this round's tag only after the readings it stands for are visible. */
__device__ __forceinline__ void post_flag(int* flag, int tag) {
    __threadfence_system();
    atomicExch(flag, tag);
}

__global__ void pingpong(const uint32_t* u0, int n0, const uint32_t* u1, int n1,
                         int* elect, unsigned long long* out, int* fault) {
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    int side = in_units(sm, u0, n0) ? 0 : in_units(sm, u1, n1) ? 1 : -1;
    if (side < 0) return;
    if (atomicCAS(&elect[side], 0, 1) != 0) return;
    out[3 * ROUNDS + side] = sm;
    int* flag = &elect[2];
    if (side == 0) {
        for (int r = 0; r < ROUNDS; ++r) {
            uint64_t a = wall_ticks();
            out[3 * r] = a;
            post_flag(flag, 2 * r + 1);          /* request of round r */
            if (!wait_flag(flag, 2 * r + 2, fault)) return;   /* reply of round r */
            uint64_t b = wall_ticks();
            out[3 * r + 2] = b;
        }
    } else {
        for (int r = 0; r < ROUNDS; ++r) {
            if (!wait_flag(flag, 2 * r + 1, fault)) return;
            out[3 * r + 1] = wall_ticks();
            post_flag(flag, 2 * r + 2);
        }
    }
    __threadfence_system();
}

static int fault(const char* what) { printf("FAULT %s\n", what); return 1; }

#define CK(x) do { cudaError_t e = (x); \
    if (e != cudaSuccess) return fault(cudaGetErrorString(e)); } while (0)

static int parse_units(const char* text, uint32_t* units, int cap) {
    int n = 0;
    while (*text && n < cap) {
        char* end;
        long v = strtol(text, &end, 10);
        if (end == text || v < 0) return -1;
        units[n++] = (uint32_t)v;
        text = end;
        while (*text == ' ') ++text;
        if (*text == ',') ++text;
        else if (*text) return -1;
    }
    return n;
}

int main(int argc, char** argv) {
    if (argc != 3) return fault("usage: probe <units0-csv> <units1-csv>");
    uint32_t u0[4096], u1[4096];
    int n0 = parse_units(argv[1], u0, 4096), n1 = parse_units(argv[2], u1, 4096);
    if (n0 <= 0 || n1 <= 0) return fault("bad unit lists");
    int *elect, *fault_d;
    unsigned long long* out;
    uint32_t *d0, *d1;
    CK(cudaMalloc(&elect, 3 * sizeof(int)));
    CK(cudaMalloc(&fault_d, sizeof(int)));
    CK(cudaMalloc(&out, (3 * ROUNDS + 2) * sizeof(unsigned long long)));
    CK(cudaMalloc(&d0, n0 * sizeof(uint32_t)));
    CK(cudaMalloc(&d1, n1 * sizeof(uint32_t)));
    CK(cudaMemset(elect, 0, 3 * sizeof(int)));
    CK(cudaMemset(fault_d, 0, sizeof(int)));
    CK(cudaMemcpy(d0, u0, n0 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d1, u1, n1 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    pingpong<<<8 * (n0 + n1), 1>>>(d0, n0, d1, n1, elect, out, fault_d);
    CK(cudaDeviceSynchronize());
    int h_elect[3], h_fault = 0;
    unsigned long long h_out[3 * ROUNDS + 2];
    CK(cudaMemcpy(h_elect, elect, sizeof h_elect, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_fault, fault_d, sizeof h_fault, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_out, out, sizeof h_out, cudaMemcpyDeviceToHost));
    if (h_fault || h_elect[0] != 1 || h_elect[1] != 1)
        return fault("no representative on both domains");
    /* Self-report the physical UUID of the device this probe actually ran on (the
     * visibility restriction makes it the current device), so the caller can prove the
     * measurement belongs to the card it was meant for -- expected == reported. */
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    char uuid[33];
    for (int i = 0; i < 16; ++i)
        snprintf(uuid + 2 * i, 3, "%02x", (unsigned char)prop.uuid.bytes[i]);
    uuid[32] = '\0';
    printf("UUID %s\n", uuid);
    printf("SM %llu %llu\n", h_out[3 * ROUNDS], h_out[3 * ROUNDS + 1]);
    for (int r = 0; r < ROUNDS; ++r)
        printf("ROUND %llu %llu %llu\n", h_out[3 * r], h_out[3 * r + 1], h_out[3 * r + 2]);
    return 0;
}
"""
