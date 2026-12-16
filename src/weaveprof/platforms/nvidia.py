"""The NVIDIA vendor module.

Responsible for: collecting CUDA traces and GPU hardware metrics with `nsys`,
reading kernel windows and metric curves from its SQLite export, inspecting
compiled binaries with `cuobjdump`, discovering local GPUs via `nvidia-smi`
(with generic architecture fallback via `compute_cap` and `libcuda.so.1`), and
locating vendor tools (`nvcc`, `cuobjdump`, `nsys`, and the C compiler).
Not responsible for: deciding whether to elevate (the caller passes `HardwareMode`)
or choosing GPUs (read from `CUDA_VISIBLE_DEVICES` inside the run).
"""

import ctypes
import math
import os
import pwd
import re
import secrets
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof import runonce
from weaveprof.formats.feedback import Problem, Rejected
from weaveprof.formats.records import TAG_CLOCK, TAG_CLOSE, TAG_OPEN
from weaveprof.formats.vocab import Action, Check, HardwareMode
from weaveprof.model import CaptureData, HardwareData, Instance, Op, PowerData
from weaveprof.platforms.base import Gpu, HardwareCurve, Platform, Tool, UnitLimits

REPORT = "collect"  # report stem in raw_dir: collect-<hex>.nsys-rep / .sqlite
SUDO = "/usr/bin/sudo"  # preferred system sudo (avoids wrapper scripts on PATH)
NSYS_ENV = "WEAVEPROF_NSYS"
HW_ENV_PREFIX = "WEAVEPROF_HW_"
HW_FREQ_ENV = "WEAVEPROF_HW_FREQ_HZ"
HW_DEVICES_ENV = "WEAVEPROF_HW_DEVICES"
SMI = "nvidia-smi"
POWER_LIB = "libnvidia-ml.so.1"
POWER_INTERVAL_S = 0.1
POWER_SOURCE = "NVML nvmlDeviceGetPowerUsage (driver board power average, ~1 s)"
POWER_NOTE = "driver board-power average (~1 s documented); poll interval is not sensor resolution"
POWER_DTYPE = np.dtype([("mono_ns", "<i8"), ("unix_ns", "<i8"), ("power_w", "<f8"),
                        ("power_limit_w", "<f8")])
ASK_TIMEOUT_S = 25
VERSION = re.compile(r"\d+(?:\.\d+)+")
TOOLS = (("compiler", "nvcc"), ("disassembler", "cuobjdump"), ("collector", "nsys"))
WORDS = re.compile(r"[^0-9A-Za-z]+")
_CU_ATTR_MULTIPROCESSOR_COUNT = 16

KERNEL = np.dtype(
    [("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")]
)
_METRIC_ROW = np.dtype(
    [("type_id", "<i8"), ("timestamp", "<i8"), ("metric_id", "<i8"), ("value", "<f8")]
)

_DEFAULT_CURVES = (
    HardwareCurve(
        name="tensor_active_pct",
        metrics=("Tensor Active [Throughput %]",),
        scale=1.0,
        label="Tensor Active %",
        short="Tensor Active",
    ),
    HardwareCurve(
        name="sm_active_pct",
        metrics=("SMs Active [Throughput %]",),
        label="Active SMs %",
        short="Active SMs",
    ),
    HardwareCurve(
        name="memory_bw_pct",
        metrics=("DRAM Read Bandwidth [Throughput %]", "DRAM Write Bandwidth [Throughput %]"),
        label="HBM / DRAM Bandwidth (R+W) %",
        short="HBM BW",
    ),
    HardwareCurve(
        name="link_tx_pct",
        metrics=(
            "NVLink TX Requests User Data [Throughput %]",
            "NVLink TX Responses User Data [Throughput %]",
        ),
        label="NVLink TX (Egress) %",
        short="NVLink TX",
    ),
    HardwareCurve(
        name="link_rx_pct",
        metrics=(
            "NVLink RX Requests User Data [Throughput %]",
            "NVLink RX Responses User Data [Throughput %]",
        ),
        label="NVLink RX (Ingress) %",
        short="NVLink RX",
    ),
)

_AMPERE_MAIN = ("HMMA", "IMMA", "DMMA", "LDGSTS")
_ADA_MAIN = ("HMMA", "IMMA", "DMMA", "QMMA", "LDGSTS")
_HOPPER_MAIN = (
    "HGMMA", "QGMMA", "IGMMA", "BGMMA", "HMMA", "IMMA", "DMMA",
    "UTMALDG", "UTMASTG", "UTMAREDG", "UBLKCP", "UBLKRED", "LDGSTS",
)
_BLACKWELL_MAIN = ("UTCQMMA", "UTCMMA", "UTCHMMA", "UTCIMMA", "UTCBGMMA", *_HOPPER_MAIN, "UTCCP")
_STD_SYNC = ("SYNCS", "BAR")
_BLACKWELL_SYNC = ("SYNCS", "BAR", "UTCBAR", "UCGABAR_ARV", "UCGABAR_WAIT")
_STD_STACK = ("LDL", "STL")


def _template(
    name: str, archs: tuple[str, ...], default_sms: int, main: tuple[str, ...],
    sync: tuple[str, ...], metric_set: str, frequency_hz: int,
    threads: int, ctas: int, shared: int,
) -> Platform:
    return Platform(
        name=name, vendor="nvidia", archs=archs, warp_size=32, compute_units=default_sms,
        main_instructions=main, sync_instructions=sync, stack_instructions=_STD_STACK,
        unit=UnitLimits(
            threads=threads, ctas=ctas, registers=65536, register_unit=256,
            shared=shared, shared_unit=128, shared_reserved=1024,
        ),
        metric_set=metric_set,
        metric_frequency_hz=frequency_hz,
        metric_frequency_secondary_hz=20000,
        curves=_DEFAULT_CURVES,
    )


_BW_ARCHS = ("sm_100a", "sm_100f", "sm_100")


def _blackwell(name: str, archs: tuple[str, ...], metric_set: str = "gb10x") -> Platform:
    return _template(
        name, archs, 148, _BLACKWELL_MAIN, _BLACKWELL_SYNC, metric_set, 100000, 2048, 32, 233472
    )


_GENERIC_ARCHS: dict[str, Platform] = {
    "8.0": _template(
        "SM80", ("sm_80",), 108, _AMPERE_MAIN, _STD_SYNC, "ga100", 100000, 2048, 32, 167936
    ),
    "8.6": _template(
        "SM86", ("sm_86",), 82, _AMPERE_MAIN, _STD_SYNC, "ga10x", 100000, 1536, 16, 102400
    ),
    "8.7": _template(
        "SM87", ("sm_87",), 16, _AMPERE_MAIN, _STD_SYNC, "ga10x", 100000, 1536, 16, 102400
    ),
    "8.9": _template(
        "SM89", ("sm_89",), 142, _ADA_MAIN, _STD_SYNC, "ad10x", 100000, 1536, 24, 102400
    ),
    "9.0": _template(
        "SM90", ("sm_90a", "sm_90"), 132, _HOPPER_MAIN, _STD_SYNC, "gh100", 100000, 2048, 32, 233472
    ),
    "10.0": _blackwell("SM100", _BW_ARCHS),
    "10.1": _blackwell("SM101", _BW_ARCHS),
    "10.3": _blackwell("SM103", ("sm_103a", "sm_103", *_BW_ARCHS), metric_set="gb11x"),
}


def _parse_positive_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value > 0 else None


def _select_hardware_devices(
    devices: Sequence[tuple[int, str]], env: Mapping[str, str]
) -> list[tuple[int, str]]:
    """Apply `WEAVEPROF_HW_DEVICES=first|all` (default `first`) to resolved visible devices."""
    choice = (env.get(HW_DEVICES_ENV) or "first").strip().lower()
    if choice != "all" and devices:
        return [devices[0]]
    return list(devices)


def _local_tmp_dir() -> str | None:
    """Prefer local `/tmp` for nsys scratch files so exports do not stall on shared NFS."""
    local = Path("/tmp")
    return str(local) if local.is_dir() and os.access(local, os.W_OK | os.X_OK) else None


class Nvidia:
    name = "nvidia"
    # Passed through the runner's allow-list; secret-like names are still filtered out.
    environment = ("CUDA_", "NVIDIA_", NSYS_ENV, HW_ENV_PREFIX)
    devices_variable = "CUDA_VISIBLE_DEVICES"
    # Collector-injected variables preserved when restoring environment under sudo.
    collector_variables = (
        "LD_PRELOAD",
        "CUDA_INJECTION64_PATH",
        "NSYS_",
        "CUPTI_",
        "QUADD_",
        "TRACE_START_IMMEDIATELY",
    )

    def effective_frequency_hz(
        self,
        platform: Platform,
        devices: Sequence[tuple[int, str]],
        env: Mapping[str, str],
        freq_override_hz: int | None = None,
    ) -> int | None:
        """Compute actual PMU sampling frequency (Hz) from override, env, and device budget.

        Returns `None` when no devices are selected for hardware sampling.
        """
        target = _select_hardware_devices(devices, env)
        if not target:
            return None
        if (
            isinstance(freq_override_hz, int)
            and not isinstance(freq_override_hz, bool)
            and freq_override_hz > 0
        ):
            return freq_override_hz
        if (from_env := _parse_positive_int(env.get(HW_FREQ_ENV))) is not None:
            return from_env
        if len(target) == 1:
            return platform.metric_frequency_hz
        budget = max(
            platform.metric_frequency_secondary_hz, platform.metric_frequency_hz // len(target)
        )
        return min(platform.metric_frequency_hz, budget)

    def collector_command(
        self,
        mode: HardwareMode,
        trace_only: bool,
        env: Mapping[str, str],
        raw_dir: Path,
        platform: Platform,
        devices: Sequence[tuple[int, str]] = (),
        freq_override_hz: int | None = None,
        output_dir: Path | None = None,
    ) -> list[str]:
        """Build the `nsys profile` command line for one run."""
        nsys = _nsys()
        command = [nsys, "profile"]
        if mode != HardwareMode.OFF and not trace_only:
            target = _select_hardware_devices(devices, env)
            if target:
                freq_hz = self.effective_frequency_hz(platform, target, env, freq_override_hz)
                if mode == HardwareMode.SUDO and os.geteuid() != 0:
                    command = [_sudo(), "-n", nsys, "profile", f"--run-as={_user()}"]
                command += [
                    f"--gpu-metrics-devices={','.join(str(index) for index, _ in target)}",
                    f"--gpu-metrics-set={platform.metric_set}",
                    f"--gpu-metrics-frequency={freq_hz}",
                ]
        dest = output_dir if output_dir is not None else raw_dir
        return [
            *command,
            "--trace=cuda",
            "--sample=none",
            "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--wait=primary",
            f"--output={dest / f'{REPORT}-{secrets.token_hex(8)}'}",
        ]

    def hardware_devices(self, env: Mapping[str, str]) -> list[tuple[int, str]]:
        """Visible GPUs as `(physical_index, uuid)` pairs from `CUDA_VISIBLE_DEVICES`,
        respecting `WEAVEPROF_HW_DEVICES=first|all`."""
        listed = subprocess.run(
            [SMI, "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        every = [
            (int(i), u.strip())
            for i, u in (row.split(",") for row in listed.splitlines() if row.strip())
        ]
        visible = env.get(self.devices_variable)
        if visible is None:
            return _select_hardware_devices(every, env)
        found = []
        for token in (t.strip() for t in visible.split(",") if t.strip()):
            if token.isdigit():
                match = [d for d in every if d[0] == int(token)]
            else:
                match = [d for d in every if _uuid(d[1]).startswith(_uuid(token))]
            if len(match) != 1:
                raise ValueError(
                    f"{self.devices_variable} names {token!r}: not one GPU of this machine"
                )
            found.append(match[0])
        return _select_hardware_devices(found, env)

    def read(
        self,
        raw_dir: Path,
        platform: Platform,
        visible_devices: str | None,
        devices: Sequence[tuple[int, str]] = (),
        frequency_hz: int | None = None,
        output_dir: Path | None = None,
    ) -> CaptureData:
        source_dir = output_dir if output_dir is not None else raw_dir
        reports = sorted(source_dir.glob(f"{REPORT}*.nsys-rep"))
        exports = sorted(source_dir.glob(f"{REPORT}*.sqlite"))
        if len(reports) > 1 or len(exports) > 1:
            raise ValueError(f"more than one collection in {source_dir}")
        if not reports and not exports:
            raise _no_collection(source_dir)
        database = exports[0] if exports else reports[0].with_suffix(".sqlite")
        if not exports:
            with tempfile.TemporaryDirectory(
                prefix="weaveprof-nsys-export-", dir=_local_tmp_dir()
            ) as export_tmp:
                os.chmod(export_tmp, 0o700)
                subprocess.run(
                    [
                        _nsys(),
                        "export",
                        "--type=sqlite",
                        f"--output={database}",
                        str(database.with_suffix(".nsys-rep")),
                    ],
                    check=True,
                    capture_output=True,
                    env={**os.environ, "TMPDIR": export_tmp},
                )
        kernels, names, mangled = _kernels(database)
        hardware = _hardware(database, platform, devices, frequency_hz) if devices else None
        session_mono, session_unix = _session_start(database)
        return CaptureData(
            "nsys cuda trace", visible_devices, kernels, names, mangled, hardware,
            session_mono, session_unix,
        )

    def power_sampler(self) -> Any:
        """Board-level power sampler via NVML (stdlib ctypes; unavailable never raises)."""
        return _PowerSampler()

    def available(self, mode: HardwareMode, platform: Platform) -> tuple[bool, str]:
        """Check whether `nsys` (and `sudo`, if needed) can run in `mode`. Never calls `sudo`."""
        found = _find_nsys()
        if not found:
            override = os.environ.get(NSYS_ENV)
            if override:
                return False, f"{NSYS_ENV}={override!r} is not executable"
            return False, "nsys is not on PATH"
        if mode == HardwareMode.OFF:
            return True, f"nsys at {found}"
        if mode == HardwareMode.SUDO and os.geteuid() != 0:
            sudo = _find_sudo()
            if not sudo:
                return False, "sudo is not available"
            return True, f"{sudo} and {found} are available"
        if mode in (HardwareMode.DIRECT, HardwareMode.SUDO):
            return _probe_direct(found)
        return False, f"unknown hardware mode {mode}"

    def gpus(self) -> list[Gpu]:
        """List NVIDIA GPUs and visible compute process counts; never raises."""
        listed = _ask([SMI, "--query-gpu=index,name,uuid,pci.bus_id", "--format=csv,noheader"])
        if listed is None:
            return []
        apps = _ask([SMI, "--query-compute-apps=gpu_uuid", "--format=csv,noheader"]) or ""
        seen = Counter(line.strip() for line in apps.splitlines() if line.strip())
        found = []
        for row in listed.splitlines():
            fields = [field.strip() for field in row.split(",")]
            if len(fields) != 4 or not fields[0].isdigit():
                continue
            index, name, uuid, pci = fields
            found.append(
                Gpu(index=int(index), name=name, uuid=uuid, pci=pci, processes_seen=seen[uuid])
            )
        return found

    def platform_name(
        self, gpus: Sequence[Gpu], descriptions: Sequence[Platform]
    ) -> tuple[str | None, str]:
        """Match `gpus` to one description by whole-word model name."""
        if not gpus:
            found = shutil.which(SMI)
            return None, (
                f"{found} lists no device"
                if found
                else f"{SMI} is not on PATH: this machine has no device of this vendor"
            )
        models = sorted({gpu.name for gpu in gpus})
        words = [{w.lower() for w in WORDS.split(model) if w} for model in models]
        matched = [d.name for d in descriptions if all(d.name.lower() in w for w in words)]
        if len(matched) == 1:
            return matched[0], f"the only description whose name is in {models}"
        if not matched:
            return None, f"no description's name is in {models}"
        return None, f"the names of {matched} are all in {models}"

    def fallback_platform(self, gpus: Sequence[Gpu]) -> tuple[Platform | None, str]:
        """Build a generic architecture Platform from `compute_cap` and CUDA driver SM count."""
        if not gpus:
            return None, "no NVIDIA GPU detected"
        raw = _ask([SMI, "--query-gpu=compute_cap", "--format=csv,noheader"])
        if not raw:
            return None, "nvidia-smi did not report compute_cap"
        caps = sorted({line.strip() for line in raw.splitlines() if line.strip()})
        if len(caps) != 1:
            return None, f"cannot use generic fallback for mixed compute capabilities {caps}"
        cap = caps[0]
        template = _GENERIC_ARCHS.get(cap)
        if template is None:
            return None, f"no generic architecture template for compute capability {cap}"
        sms = _sm_count(gpus[0].pci)
        if sms is not None:
            platform = template.model_copy(update={"compute_units": sms})
            why = (
                f"generic {platform.name} fallback "
                f"(compute capability {cap}, {sms} SMs from driver)"
            )
            return platform, why
        why = (
            f"generic {template.name} fallback "
            f"(compute capability {cap}, default {template.compute_units} SMs)"
        )
        return template, why

    def override_compute_units(
        self, platform: Platform, gpus: Sequence[Gpu]
    ) -> tuple[Platform, int | None]:
        """Read live SM count from the CUDA driver and override `platform.compute_units`."""
        if not gpus:
            return platform, None
        sms = _sm_count(gpus[0].pci)
        if isinstance(sms, int) and not isinstance(sms, bool) and sms > 0:
            updated = (
                platform
                if sms == platform.compute_units
                else platform.model_copy(update={"compute_units": sms})
            )
            return updated, sms
        return platform, None

    def check_metric_set(self, platform: Platform) -> dict[str, Any]:
        """Check whether `nsys profile --gpu-metrics-set=help` lists `platform.metric_set`."""
        name = platform.metric_set
        found = _find_nsys()
        if not found:
            override = os.environ.get(NSYS_ENV)
            if override:
                return {
                    "name": name,
                    "supported": None,
                    "why": f"{NSYS_ENV}={override!r} is not executable",
                }
            return {"name": name, "supported": None, "why": "nsys is not on PATH"}
        try:
            with tempfile.TemporaryDirectory(prefix="weaveprof-") as temp:
                listed = subprocess.run(
                    [found, "profile", "--gpu-metrics-set=help"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=ASK_TIMEOUT_S,
                    env={**os.environ, "TMPDIR": temp},
                )
        except subprocess.TimeoutExpired:
            return {
                "name": name,
                "supported": None,
                "why": (
                    f"{found} did not answer in {ASK_TIMEOUT_S} seconds when listing "
                    "GPU metric sets"
                ),
            }
        except (OSError, UnicodeError, subprocess.SubprocessError) as error:
            return {
                "name": name,
                "supported": None,
                "why": f"failed to run {found}: {error}",
            }
        if listed.returncode != 0:
            detail = (listed.stderr or listed.stdout or "").strip()[:200]
            return {
                "name": name,
                "supported": None,
                "why": f"{found} exited with status {listed.returncode}: {detail}",
            }
        available_sets = _parse_metric_sets(
            (listed.stdout or "") + "\n" + (listed.stderr or "")
        )
        if not available_sets:
            return {
                "name": name,
                "supported": None,
                "why": (
                    f"could not parse available metric sets from {found} "
                    "(--gpu-metrics-set=help)"
                ),
            }
        if name in available_sets:
            return {
                "name": name,
                "supported": True,
                "why": f"metric set {name!r} is supported by {found}",
            }
        preview = ", ".join(available_sets[:12])
        extra = f", ... ({len(available_sets)} total)" if len(available_sets) > 12 else ""
        return {
            "name": name,
            "supported": False,
            "why": (
                f"metric set {name!r} is not supported by {found} "
                f"(--gpu-metrics-set=help; available: {preview}{extra})"
            ),
        }

    def tools(self) -> list[Tool]:
        """Locate `nvcc`, `cuobjdump`, `nsys`, and the C compiler; never raises."""
        found = []
        for role, name in TOOLS:
            path = _find_nsys() if role == "collector" else shutil.which(name)
            found.append(
                Tool(role=role, name=name, path=path, version=_version(path) if path else None)
            )
        helper = runonce.c_compiler()
        found.append(
            Tool(
                role="c_compiler",
                name=Path(helper).name if helper else runonce.c_compilers()[0],
                path=helper,
                version=_version(helper) if helper else None,
            )
        )
        return found

    def program_version(self, program: str) -> str | None:
        return _version(program)

    def read_binaries(self, files: Sequence[Path]) -> tuple[Instance, ...]:
        """Read SASS, register/shared-memory usage, instructions, and probe tags via `cuobjdump`."""
        found = []
        for file in files:
            sass = _cuobjdump("-sass", file)
            if sass is None:
                continue
            resources = _resources(_cuobjdump("-res-usage", file) or "")
            for arch, name, body, addresses in _functions(sass):
                usage = _lookup_resources(resources, arch, name)
                if usage is None:
                    raise ValueError(f"{file}: cuobjdump -res-usage does not list {name}")
                registers, shared = usage
                mnemonics = _mnemonics(body)
                found.append(
                    Instance(
                        file,
                        name,
                        arch,
                        registers,
                        shared,
                        dict(Counter(mnemonics)),
                        _tags(body),
                        _code(body, addresses, mnemonics),
                    )
                )
        return tuple(found)


# SASS disassembly patterns for probe stores, anchors, loops, and resource usage.
_PROBE_STORE = re.compile(r"^STG\.E\.EF\.128\s.*,\s*R(\d+)$")
_ANCHOR_STORE = re.compile(r"^ST\.E\.128\s.*,\s*R(\d+)$")
_ANCHOR_TAGS = (TAG_OPEN, TAG_CLOSE)
_PAIR_GAP = 4
_LOOKBACK = 32
_INSTRUCTION = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s*(.*?)\s*;\s*(?:/\*[^*]*\*/)?\s*$")
_PREDICATE = re.compile(r"^@!?U?P\w+\s+")
_CLOCK = re.compile(r"^CS2R(?:\.\S+)?\s+R\d+,\s*SR_CLOCKLO$")
_BRANCH = re.compile(r"^(?:BRA|JMP)(?:\.\S+)?\s+(?:!?U?P\d+,\s*)?(0x[0-9a-f]+)$")
_FUNCTION = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
_ARCH_HEADER = re.compile(r"\barch\s*=\s*(sm_\w+)")
_CODE_FOR = re.compile(r"\bcode\s+for\s+(sm_\w+)")
_ARCH_BASE = re.compile(r"^(sm_\d+)")
_USAGE = re.compile(r"\bREG:(\d+)\b.*\bSHARED:(\d+)\b")


_METRIC_SET_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_METRIC_ALERT_LINE = re.compile(r"^(?:WARNING|ERROR|FATAL)\s*:", re.IGNORECASE)
_METRIC_NEGATIVE_WORD = re.compile(
    r"\b(?:unsupported|unavailable|not\s+supported|deprecated)\b",
    re.IGNORECASE,
)
_METRIC_ROW_NEGATION = re.compile(
    r"\b(?:not\s+supported|unsupported|unavailable)\b",
    re.IGNORECASE,
)
_METRIC_OPT_PREFIX = r"(?:--gpu-metrics-set(?:\s*=\s*[^\s:]+)?\s*:\s*)?"
_METRIC_POSITIVE_HEADER = re.compile(
    rf"^{_METRIC_OPT_PREFIX}\b(?:possible|available|supported|valid)\s+"
    r"(?:values|metric\s+sets?)\b",
    re.IGNORECASE,
)
_METRIC_TABLE_HEADER = re.compile(r"^(?:alias|name)\s+description\b", re.IGNORECASE)
_INLINE_METRIC_SETS = re.compile(
    rf"^{_METRIC_OPT_PREFIX}\b(?:possible|available|supported|valid)\s+"
    r"(?:values|metric\s+sets?)(?:\s+for\s+\S+)?\s*(?:are\s*:?|:\s*)(.+)$",
    re.IGNORECASE,
)
_INLINE_NEGATION_SPLIT = re.compile(
    r"\b(?:not|except|excluding|unsupported|unavailable|deprecated)\b",
    re.IGNORECASE,
)
_SKIP_METRIC_LEADING = frozenset(
    {
        "alias",
        "and",
        "available",
        "deprecated",
        "description",
        "error",
        "except",
        "excluding",
        "fatal",
        "help",
        "info",
        "invalid",
        "metric",
        "name",
        "not",
        "note",
        "notice",
        "option",
        "options",
        "or",
        "possible",
        "supported",
        "unavailable",
        "unsupported",
        "usage",
        "valid",
        "value",
        "values",
        "warning",
    }
)


def _extract_inline_metric_sets(tail: str) -> list[str]:
    """Extract affirmative identifier tokens from an inline enumeration string."""
    cleaned = re.sub(r"\([^)]*\)", " ", tail)
    cleaned = cleaned.split(";", 1)[0]
    cleaned = _INLINE_NEGATION_SPLIT.split(cleaned, maxsplit=1)[0]
    return [part for part in re.split(r"[\s,]+", cleaned) if part]


def _parse_metric_sets(output: str) -> tuple[str, ...]:
    """Extract whole-token metric set identifiers from `nsys profile --gpu-metrics-set=help`."""
    found: list[str] = []
    seen: set[str] = set()

    def add(token: str) -> None:
        clean = token.strip().strip("'\"`.,;:")
        if not clean or clean in seen:
            return
        if not _METRIC_SET_TOKEN.match(clean):
            return
        if clean.lower() in _SKIP_METRIC_LEADING or set(clean) <= {"-", "_", "."}:
            return
        seen.add(clean)
        found.append(clean)

    in_negative_section = False
    saw_blank = False
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            saw_blank = True
            continue
        after_blank = saw_blank
        saw_blank = False
        if set(line) <= {"-", "=", "_", " ", "\t"}:
            continue
        if _METRIC_ALERT_LINE.match(line):
            if line.endswith(":") and _METRIC_NEGATIVE_WORD.search(line):
                in_negative_section = True
            continue
        head_before_colon = line.split(":", 1)[0] if ":" in line else line
        if _METRIC_NEGATIVE_WORD.search(head_before_colon):
            if line.endswith(":"):
                in_negative_section = True
            continue
        if _METRIC_POSITIVE_HEADER.match(line):
            in_negative_section = False
        elif (
            in_negative_section
            and after_blank
            and not raw[:1].isspace()
            and not line.startswith("--")
            and (line.endswith(":") or _METRIC_TABLE_HEADER.match(line))
        ):
            in_negative_section = False
        if inline := _INLINE_METRIC_SETS.match(line):
            tail = inline.group(1).strip()
            if tail and not tail.endswith(":"):
                for part in _extract_inline_metric_sets(tail):
                    add(part)
                continue
        if in_negative_section:
            continue
        if line.startswith("--"):
            if not line.lower().startswith("--gpu-metrics-set") and line.endswith(":"):
                in_negative_section = True
            continue
        head_word = re.split(r"[\s:]+", line, maxsplit=1)[0].lower()
        if head_word in _SKIP_METRIC_LEADING:
            continue
        if "," in line:
            parts = [p.strip().strip("'\"`.,;:") for p in line.split(",") if p.strip()]
            if len(parts) >= 2 and all(_METRIC_SET_TOKEN.match(p) for p in parts):
                for part in parts:
                    add(part)
                continue
        body = re.sub(r"^\[\d+\]\s*", "", line)
        if m := re.match(
            r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:$|\s*:\s+\S|\t|\s{2,}|\s+-\s+)",
            body,
        ):
            rest = body[len(m.group(1)) :]
            if not _METRIC_ROW_NEGATION.search(rest):
                add(m.group(1))
        elif raw[:1].isspace():
            if m := re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\b", body):
                token = m.group(1)
                rest = body[len(token) :]
                if any(ch.isdigit() or ch in "_-" for ch in token) and not (
                    _METRIC_ROW_NEGATION.search(rest)
                ):
                    add(token)
    return tuple(found)


def _probe_direct(nsys: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="weaveprof-") as temp:
        try:
            listed = subprocess.run(
                [nsys, "profile", "--gpu-metrics-devices=help"],
                capture_output=True,
                text=True,
                timeout=ASK_TIMEOUT_S,
                env={**os.environ, "TMPDIR": temp},
            )
        except subprocess.TimeoutExpired:
            return False, (
                f"{nsys} did not answer in {ASK_TIMEOUT_S} seconds when asked which "
                "devices it can sample"
            )
        except OSError as error:
            return False, f"failed to run {nsys}: {error}"
    output = listed.stdout + listed.stderr
    if "Insufficient privilege" in output:
        return False, (
            "this user may not read the GPU performance counters (ERR_NVGPUCTRPERM): "
            "the driver keeps them for administrators"
        )
    if listed.returncode != 0:
        detail = (listed.stderr or listed.stdout).strip()[:200]
        return False, f"{nsys} exited with status {listed.returncode}: {detail}"
    return True, f"nsys at {nsys} can sample GPU metrics as this user"


def _sm_count(pci: str | None = None) -> int | None:
    """Query physical SM count from `libcuda.so.1` without creating a CUDA context."""
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        if libcuda.cuInit(0) != 0:
            return None
        dev = ctypes.c_int()
        rc = -1
        if pci and hasattr(libcuda, "cuDeviceGetByPCIBusId"):
            rc = libcuda.cuDeviceGetByPCIBusId(ctypes.byref(dev), pci.encode("ascii"))
        if rc != 0 and libcuda.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return None
        count = ctypes.c_int()
        if libcuda.cuDeviceGetAttribute(ctypes.byref(count), _CU_ATTR_MULTIPROCESSOR_COUNT, dev):
            return None
        return count.value if count.value > 0 else None
    except (OSError, AttributeError, ValueError):
        return None


def _version(program: str) -> str | None:
    printed = _ask([program, "--version"])
    found = VERSION.search(printed or "")
    return found.group() if found else None


def _ask(command: Sequence[str]) -> str | None:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=ASK_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _cuobjdump(option: str, file: Path) -> str | None:
    done = subprocess.run(["cuobjdump", option, str(file)], capture_output=True, text=True)
    if done.returncode and "does not contain device code" in done.stderr:
        return None
    if done.returncode:
        raise RuntimeError(f"cuobjdump {option} {file} failed: {done.stderr.strip()[-500:]}")
    return done.stdout


def _arch_base(arch: str | None) -> str | None:
    m = _ARCH_BASE.match(arch) if arch else None
    return m.group(1) if m else None


def _update_arch(line: str, arch: str | None, from_header: bool) -> tuple[str | None, bool, bool]:
    """Update active arch from a cuobjdump line; keep suffixed `arch = sm_100f` over `code for`."""
    if m := _ARCH_HEADER.search(line):
        return m.group(1), True, True
    if m := _CODE_FOR.search(line):
        code_arch = m.group(1)
        keep = bool(
            from_header
            and arch
            and _arch_base(code_arch) == _arch_base(arch)
            and len(arch) > len(code_arch)
        )
        return (arch if keep else code_arch), False, True
    return arch, from_header, False


def _lookup_resources(
    resources: Mapping[tuple[str | None, str], tuple[int, int]],
    arch: str | None,
    name: str,
) -> tuple[int, int] | None:
    """Resolve (registers, shared): exact (arch, name), unique same-base arch, else (None, name)."""
    if (arch, name) in resources:
        return resources[(arch, name)]
    if arch is not None:
        base = _arch_base(arch)
        if base is not None:
            matches = [
                (res_arch, val)
                for (res_arch, res_name), val in resources.items()
                if res_name == name and res_arch is not None and _arch_base(res_arch) == base
            ]
            if len(matches) == 1:
                return matches[0][1]
            if len(matches) > 1:
                archs = ", ".join(sorted(a for a, _ in matches if a is not None))
                raise ValueError(
                    f"ambiguous cuobjdump -res-usage for {name} ({arch}): matches {archs}"
                )
    return resources.get((None, name))


def _functions(sass: str) -> list[tuple[str | None, str, list[str], list[int]]]:
    """Return `(arch, name, instructions, addresses)` per function in SASS output."""
    found: list[tuple[str | None, str, list[str], list[int]]] = []
    arch: str | None = None
    from_header = False
    for line in sass.splitlines():
        arch, from_header, matched_arch = _update_arch(line, arch, from_header)
        if matched_arch:
            continue
        if m := _FUNCTION.match(line):
            found.append((arch, m.group(1), [], []))
        elif found and (m := _INSTRUCTION.match(line)):
            found[-1][2].append(_PREDICATE.sub("", m.group(2)))
            found[-1][3].append(int(m.group(1), 16))
    return found


def _resources(text: str) -> dict[tuple[str | None, str], tuple[int, int]]:
    """Return `(registers, static_shared_bytes)` per `(arch, function)`."""
    found: dict[tuple[str | None, str], tuple[int, int]] = {}
    arch: str | None = None
    from_header = False
    name: str | None = None
    for line in text.splitlines():
        arch, from_header, matched_arch = _update_arch(line, arch, from_header)
        if matched_arch:
            continue
        if line.strip().startswith("Function "):
            name = line.strip().removeprefix("Function ").rstrip(":").strip()
        elif name and (m := _USAGE.search(line)):
            found[(arch, name)] = (int(m.group(1)), int(m.group(2)))
            name = None
    return found


def _tags(body: list[str]) -> frozenset[int]:
    """Extract probe and entry/exit anchor tag literals from a function's SASS."""
    tags = set()
    plain: list[tuple[int, int | None]] = []
    for i, text in enumerate(body):
        if store := _PROBE_STORE.match(text):
            tag = _literal(body, i, f"R{int(store.group(1)) + 2}")
            if tag is not None:
                tags.add(tag)
        elif store := _ANCHOR_STORE.match(text):
            plain.append((i, _literal(body, i, f"R{int(store.group(1)) + 2}")))
    for (i, tag), (j, then) in zip(plain, plain[1:], strict=False):
        if j - i <= _PAIR_GAP:
            if tag in _ANCHOR_TAGS and then == TAG_CLOCK:
                tags.add(tag)
            elif tag == TAG_CLOCK and then in _ANCHOR_TAGS:
                tags.add(then)
    return frozenset(tags)


def _literal(body: list[str], end: int, register: str, depth: int = 0) -> int | None:
    """Resolve the last immediate literal loaded into `register` before index `end`."""
    put = re.compile(
        rf"^(?:IMAD\.MOV\.U32|MOV32I|MOV|UMOV)\s+{register},\s*(?:RZ,\s*RZ,\s*)?(-?0x[0-9a-f]+)$"
    )
    copied = re.compile(
        rf"^(?:IMAD\.MOV\.U32|IMAD\.U32|MOV)\s+{register},\s*(?:RZ,\s*RZ,\s*)?(UR\d+)$"
    )
    for k in range(end - 1, max(-1, end - 1 - _LOOKBACK), -1):
        before = body[k]
        if m := put.match(before):
            return int(m.group(1), 16) & 0xFFFF_FFFF
        if (m := copied.match(before)) and depth == 0:
            return _literal(body, k, m.group(1), depth + 1)
        operands = before.split(None, 1)
        if (
            len(operands) == 2
            and not before.startswith("ST")
            and operands[1].startswith(f"{register},")
        ):
            return None
    return None


def _mnemonics(body: list[str]) -> list[str]:
    return [text.split(maxsplit=1)[0].split(".")[0] for text in body]


def _code(body: list[str], addresses: list[int], mnemonics: list[str]) -> tuple[Op, ...]:
    """Build per-instruction metadata: mnemonic, backward-branch loop membership, and probe tag."""
    spans = _loop_spans(body, addresses)
    probe_of = _windows(body)
    return tuple(
        Op(
            mnemonic=mnemonic,
            in_loop=any(first <= address <= last for first, last in spans),
            probe=probe_of.get(i),
        )
        for i, (mnemonic, address) in enumerate(zip(mnemonics, addresses, strict=True))
    )


def _loop_spans(body: list[str], addresses: list[int]) -> list[tuple[int, int]]:
    """Conservative address spans covered by backward branches."""
    spans = []
    for text, here in zip(body, addresses, strict=True):
        if (jump := _BRANCH.match(text)) and (target := int(jump.group(1), 16)) <= here:
            spans.append((target, here))
    return spans


def _windows(body: list[str]) -> dict[int, int]:
    """Map instruction index -> probe tag for instructions between clock read and store+1."""
    found: dict[int, int] = {}
    for i, text in enumerate(body):
        store = _PROBE_STORE.match(text)
        if not store:
            continue
        tag = _literal(body, i, f"R{int(store.group(1)) + 2}")
        if tag is None:
            continue
        clock = next(
            (k for k in range(i - 1, max(-1, i - 1 - _LOOKBACK), -1) if _CLOCK.match(body[k])),
            None,
        )
        if clock is None:
            continue
        for k in range(clock, min(len(body), i + 2)):
            found[k] = tag
    return found


def _user() -> str:
    return pwd.getpwuid(os.getuid()).pw_name


def _uuid(text: str) -> str:
    """Normalize a GPU UUID to lowercase hex without prefix or dashes."""
    return text.strip().removeprefix("GPU-").replace("-", "").lower()


def _hardware(
    database: Path,
    platform: Platform,
    devices: Sequence[tuple[int, str]],
    frequency_hz: int | None = None,
) -> HardwareData | None:
    """Read GPU metric time series into structured arrays preserving 64-bit integer timestamps."""
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"GPU_METRICS", "TARGET_INFO_GPU_METRICS"} <= tables:
            return None
        listed = db.execute(
            "SELECT DISTINCT typeId, metricId, metricName FROM TARGET_INFO_GPU_METRICS"
        ).fetchall()
        rows = db.execute(
            "SELECT typeId, timestamp, metricId, value FROM GPU_METRICS ORDER BY typeId, timestamp"
        ).fetchall()
    data = np.array(rows, dtype=_METRIC_ROW)
    held: dict[int, set[str]] = {}
    for type_id, _, name in listed:
        held.setdefault(int(type_id), set()).add(name)
    sources = sorted(
        t for t, names in held.items() if any(set(c.metrics) <= names for c in platform.curves)
    )
    if len(devices) == 1 and len(sources) == 1:
        by_device = {devices[0][0]: sources[0]}
    else:
        by_device = {t & 0xFF: t for t in sources}
        if len(by_device) != len(sources) or set(by_device) != {i for i, _ in devices}:
            raise ValueError(
                f"the GPU metrics' sources {[hex(t) for t in sources]} are not one per device "
                f"asked for, {[i for i, _ in devices]}"
            )
    ids_by_type: dict[tuple[int, str], int] = {
        (int(type_id), name): int(metric) for type_id, metric, name in listed
    }
    dtype = np.dtype([("time", "<i8")] + [(c.name, "<f8") for c in platform.curves])
    samples: dict[int, np.ndarray] = {}
    for index, _ in devices:
        type_id = by_device[index]
        mine = data[data["type_id"] == type_id]
        times = np.unique(mine["timestamp"])
        table = np.empty(len(times), dtype)
        table["time"] = times
        at = np.searchsorted(times, mine["timestamp"])
        device_have = {
            c.name for c in platform.curves if all((type_id, m) in ids_by_type for m in c.metrics)
        }
        for curve in platform.curves:
            table[curve.name] = np.nan
            if curve.name not in device_have or not len(times):
                continue
            total = np.zeros(len(times), dtype=np.float64)
            valid = np.ones(len(times), dtype=bool)
            for metric in curve.metrics:
                metric_id = ids_by_type[(type_id, metric)]
                pick = mine["metric_id"] == metric_id
                seen = np.zeros(len(times), dtype=bool)
                if np.any(pick):
                    idx_at = at[pick]
                    seen[idx_at] = True
                    np.add.at(total, idx_at, mine["value"][pick])
                valid &= seen
            if np.any(valid):
                table[curve.name][valid] = total[valid] * curve.scale
        samples[index] = table
    missing = tuple(
        c.name
        for c in platform.curves
        if any(
            not all((by_device[idx], m) in ids_by_type for m in c.metrics)
            or (len(samples[idx]) > 0 and bool(np.isnan(samples[idx][c.name]).all()))
            for idx, _ in devices
        )
    )
    actual_hz = (
        frequency_hz
        if isinstance(frequency_hz, int) and not isinstance(frequency_hz, bool) and frequency_hz > 0
        else platform.metric_frequency_hz
    )
    return HardwareData(
        f"nsys gpu metrics {platform.metric_set}, {actual_hz} Hz",
        actual_hz,
        samples,
        {index: _uuid(uuid) for index, uuid in devices},
        missing,
    )


def _no_collection(raw_dir: Path) -> Rejected:
    """Report a missing collector report while preserving the directory listing before cleanup."""
    held = sorted(p.name for p in raw_dir.iterdir()) if raw_dir.is_dir() else []
    problem = Problem(
        check=Check.ENVIRONMENT,
        what=(
            f"the collector left no report in {raw_dir}: nothing there matches "
            f"{REPORT}*.nsys-rep or {REPORT}*.sqlite"
        ),
        measured={
            "raw_dir": str(raw_dir),
            "looked_for": [f"{REPORT}*.nsys-rep", f"{REPORT}*.sqlite"],
            "held": held,
            "raw_dir_kept": False,
        },
        action=Action.NONE,
        who="user",
    )
    return Rejected(
        [problem],
        "Read what the collector printed for this run, and check whether it ran at all, "
        "whether the capture range was reached, and whether it could write into that "
        "directory; the directory itself is removed on the way out, so what it held is "
        "in `measured`.",
    )


def _find_nsys() -> str | None:
    if override := os.environ.get(NSYS_ENV):
        return shutil.which(override)
    return shutil.which("nsys")


def _nsys() -> str:
    found = _find_nsys()
    if not found:
        override = os.environ.get(NSYS_ENV)
        if override:
            raise FileNotFoundError(f"{NSYS_ENV}={override!r} is not executable")
        raise FileNotFoundError("nsys is not on PATH")
    return found


def _find_sudo() -> str | None:
    return shutil.which(SUDO) or shutil.which("sudo")


def _sudo() -> str:
    found = _find_sudo()
    if not found:
        raise FileNotFoundError("sudo is not available")
    return found


def _kernels(database: Path) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Read kernel launches from nsys's SQLite export (PID is in globalPid bits 24..47)."""
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            return np.zeros(0, KERNEL), (), ()
        rows = db.execute(
            "SELECT k.globalPid, k.deviceId, k.start, k.end, m.value, d.value"
            " FROM CUPTI_ACTIVITY_KIND_KERNEL AS k"
            " JOIN StringIds AS m ON m.id = k.mangledName"
            " JOIN StringIds AS d ON d.id = k.demangledName"
            " ORDER BY k.start"
        ).fetchall()
    demangled = dict(zip((row[4] for row in rows), (row[5] for row in rows), strict=True))
    mangled = tuple(demangled)
    index = {name: i for i, name in enumerate(mangled)}
    kernels = np.zeros(len(rows), KERNEL)
    for i, (gpid, device, start, end, name, _) in enumerate(rows):
        kernels[i] = ((gpid >> 24) & 0xFFFFFF, device, start, end, index[name])
    return kernels, tuple(demangled[m] for m in mangled), mangled

def _session_start(database: Path) -> tuple[int | None, int | None]:
    """Collector session `(monotonic_ns, utc_ns)` anchor from nsys metadata, or `(None, None)`."""
    try:
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
            found = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='TARGET_INFO_SESSION_START_TIME'"
            ).fetchone()
            row = found and db.execute(
                "SELECT utcEpochNs, systemClockNs FROM TARGET_INFO_SESSION_START_TIME LIMIT 1"
            ).fetchone()
    except sqlite3.Error:
        return None, None
    if row and len(row) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in row):
        return row[1], row[0]
    return None, None


def _mw(lib: Any, name: str, handle: Any) -> float:
    fn = getattr(lib, name, None)
    if fn is None:
        return float("nan")
    value = ctypes.c_uint()
    try:
        return value.value / 1000.0 if fn(handle, ctypes.byref(value)) == 0 else float("nan")
    except Exception:  # noqa: BLE001 - failed query is a missing sample field
        return float("nan")


class _PowerSampler:
    """Poll NVML board power usage/limit on a background thread for one run."""

    def __init__(self) -> None:
        self.source, self.interval_s = POWER_SOURCE, POWER_INTERVAL_S
        self.why: str | None = None
        self._lib: Any = None
        self._devices: list[dict[str, Any]] = []
        self._rows: dict[str, list[tuple[int, int, float, float]]] = {}
        self._stop, self._thread, self._closed = threading.Event(), None, False
        try:
            self._open()
        except Exception as error:  # noqa: BLE001 - optional sensor never fails a run
            self.why = f"not available: {type(error).__name__}: {error}"
            self._shutdown()

    def _open(self) -> None:
        lib = ctypes.CDLL(POWER_LIB)
        rc = lib.nvmlInit_v2() if hasattr(lib, "nvmlInit_v2") else lib.nvmlInit()
        if rc != 0:
            raise RuntimeError(f"nvmlInit returned {rc}")
        self._lib = lib
        count = ctypes.c_uint()
        count_fn = getattr(lib, "nvmlDeviceGetCount_v2", None) or lib.nvmlDeviceGetCount
        rc = count_fn(ctypes.byref(count))
        if rc != 0 or count.value == 0:
            raise RuntimeError(f"no readable devices (rc={rc}, count={count.value})")
        by_index = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or (
            lib.nvmlDeviceGetHandleByIndex
        )
        for index in range(count.value):
            handle = ctypes.c_void_p()
            if by_index(index, ctypes.byref(handle)) != 0 or not handle.value:
                continue
            uuid_buf, name_buf = ctypes.create_string_buffer(96), ctypes.create_string_buffer(96)
            if lib.nvmlDeviceGetUUID(handle, uuid_buf, 96) != 0:
                continue
            name = name_buf.value if lib.nvmlDeviceGetName(handle, name_buf, 96) == 0 else b"GPU"
            uuid = uuid_buf.value.decode("utf-8", "replace")
            self._devices.append({
                "uuid": uuid, "name": name.decode("utf-8", "replace").strip(),
                "handle": handle, "limit_kind": "unavailable",
            })
            self._rows[uuid] = []
        if not self._devices:
            raise RuntimeError("NVML reported no usable GPU devices")

    def start(self) -> None:
        if self.why is None and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="weaveprof-power", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            began = time.monotonic_ns()
            for device in self._devices:
                mono, unix = time.monotonic_ns(), time.time_ns()
                power = _mw(self._lib, "nvmlDeviceGetPowerUsage", device["handle"])
                limit = _mw(self._lib, "nvmlDeviceGetEnforcedPowerLimit", device["handle"])
                if math.isfinite(limit):
                    device["limit_kind"] = "enforced"
                else:
                    limit = _mw(self._lib, "nvmlDeviceGetPowerManagementLimit", device["handle"])
                    if math.isfinite(limit):
                        device["limit_kind"] = "management"
                self._rows[device["uuid"]].append((mono, unix, power, limit))
            self._stop.wait(max(0.0, self.interval_s - (time.monotonic_ns() - began) / 1e9))

    def stop(self) -> PowerData | None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=max(2.0, self.interval_s * 4))
            if self._thread.is_alive():
                self.why = "not available: power sampler thread did not stop; NVML left open"
                return None
            self._thread = None
        try:
            samples, names, kinds = {}, {}, {}
            for device in self._devices:
                rows = self._rows.get(device["uuid"], [])
                if rows:
                    array = np.array(rows, dtype=POWER_DTYPE)
                    if np.isfinite(array["power_w"]).any():
                        samples[device["uuid"]], names[device["uuid"]] = array, device["name"]
                        kinds[device["uuid"]] = device["limit_kind"]
            if not samples and self.why is None:
                self.why = "not available: the power sensor returned no readable samples"
            return (
                PowerData(self.source, self.interval_s, samples, names, kinds, POWER_NOTE)
                if samples else None
            )
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        if not self._closed:
            self._closed = True
            if self._lib is not None:
                try:
                    self._lib.nvmlShutdown()
                except Exception:  # noqa: BLE001 - shutdown failure does not invalidate samples
                    pass
                self._lib = None
