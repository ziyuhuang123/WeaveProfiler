"""The NVIDIA vendor module.

Responsible for: collecting CUDA traces and GPU hardware metrics with `nsys`,
reading kernel windows and metric curves from its SQLite export, inspecting
compiled binaries with `cuobjdump`, discovering local GPUs via `nvidia-smi`
(with generic architecture fallback via `compute_cap` and `libcuda.so.1`), and
locating vendor tools (`nvcc`, `cuobjdump`, `nsys`, and the C compiler).
Not responsible for: deciding whether to elevate (the caller passes `HardwareMode`)
or choosing GPUs (read from `CUDA_VISIBLE_DEVICES` inside the run).
"""

import contextlib
import ctypes
import hashlib
import json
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
from weaveprof.backends.base import (
    Gpu,
    HardwareCurve,
    Platform,
    PowerSampler,
    RuntimeEvidence,
    RuntimeExpectation,
    Tool,
    UnitLimits,
    Vendor,
    VerifiedManifest,
)
from weaveprof.engine.formats.feedback import Problem, Rejected
from weaveprof.engine.formats.records import TAG_CLOCK, TAG_CLOSE, TAG_OPEN
from weaveprof.engine.formats.vocab import Action, Check, HardwareMode
from weaveprof.engine.model import CaptureData, HardwareData, Instance, Op, PowerData

REPORT = "collect"  # report stem in raw_dir: collect-<hex>.nsys-rep / .sqlite
SUDO = "/usr/bin/sudo"  # preferred system sudo (avoids wrapper scripts on PATH)
NSYS_ENV = "WEAVEPROF_NSYS"
HW_ENV_PREFIX = "WEAVEPROF_HW_"
HW_FREQ_ENV = "WEAVEPROF_HW_FREQ_HZ"
HW_DEVICES_ENV = "WEAVEPROF_HW_DEVICES"
SMI = "nvidia-smi"
ASK_TIMEOUT_S = 60  # 8-GPU servers can take 20-35s for nsys --gpu-metrics-devices=help
VERSION = re.compile(r"\d+(?:\.\d+)+")
TOOLS = (("compiler", "nvcc"), ("disassembler", "cuobjdump"), ("collector", "nsys"))
WORDS = re.compile(r"[^0-9A-Za-z]+")
_CU_ATTR_MULTIPROCESSOR_COUNT = 16

KERNEL = np.dtype(
    [("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")]
)
GEOMETRY = np.dtype(
    [("pid", "<i8"), ("start", "<i8"), ("end", "<i8")]
    + [(f"{axis}_{i}", "<i8") for axis in ("grid", "block") for i in "xyz"]
    + [("shared", "<i8")]
)
_GEOMETRY_COLUMNS = (
    "globalPid", "start", "end", "gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ",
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
    HardwareCurve(
        name="sm_clock_mhz",
        metrics=("GPC Clock Frequency [MHz]",),
        unit="mhz",
        label="SM Clock (MHz)",
        short="SM Clock",
    ),
)

# Derived columns added next to the collected curves when the boost SM clock is known
CLOCK_CURVE = "sm_clock_mhz"
CLOCK_MAX_CURVE = "sm_clock_max_mhz"
EFFECTIVE_TENSOR_CURVE = "effective_tensor_pct"
TENSOR_CURVE = "tensor_active_pct"
_NVML_LIB = "libnvidia-ml.so.1"
_NVML_CLOCK_SM = 1
_NVML_FI_DEV_POWER_INSTANT = 186
NVML_TIMEOUT_S = 2.0
_HZ_AS_MHZ_MEDIAN = 1e5  # a "MHz" metric whose median exceeds this is stored in Hz
POWER_INTERVAL_S = 0.02
# 180k rows hold one hour at the 20 ms NVML cadence: a long Run-6 kernel plus its warmup
# must not truncate the board-power series before the run ends.
POWER_MAX_ROWS = 180_000
POWER_DTYPE = np.dtype([
    ("mono_ns", "<i8"), ("unix_ns", "<i8"), ("query_ns", "<i8"), ("sensor_ts_us", "<i8"),
    ("power_w", "<f8"), ("power_limit_w", "<f8"), ("limit_code", "<i1"), ("sensor_code", "<i1"),
])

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
        name, archs, 148, _BLACKWELL_MAIN, _BLACKWELL_SYNC, metric_set, 200000, 2048, 32, 233472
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
        "SM90", ("sm_90a", "sm_90"), 132, _HOPPER_MAIN, _STD_SYNC, "gh100", 200000, 2048, 32, 233472
    ),
    "10.0": _blackwell("SM100", _BW_ARCHS),
    "10.1": _blackwell("SM101", _BW_ARCHS),
    "10.3": _blackwell("SM103", ("sm_103a", "sm_103", *_BW_ARCHS), metric_set="gb11x").model_copy(
        update={"power_min_refresh_ns": 90_000_000}
    ),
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


class Nvidia(Vendor):
    """The vendor implementation for this machine's devices.

    Inherits the protocol's default `calibrate_timer_domains` (None): these devices
    declare one wall timer, so there is no cross-domain offset to measure here.
    """

    name = "nvidia"
    runonce_backend = "cuda"
    reference_curves = ("sm_clock_max_mhz",)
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
        targets: Sequence[tuple[str, int]] = (),
    ) -> CaptureData:
        # `targets` (the run's (UUID, pid) processes) needs no dispatch-level alignment
        # here: this backend's hardware axis is the session clock, not matched dispatches.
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
            session_mono, session_unix, launch_geometry=_launch_geometry(database),
        )

    def power_scope(
        self, env: Mapping[str, str] | None = None, *, wide: bool = False
    ) -> dict[str, str]:
        """Environment for board-power sampling.

        Under sudo the collector restores the target's environment, so the GPU that runs
        need not be the one run.json names: dropping the visibility restriction and asking
        for every device makes discovery cover all physical GPUs.
        """
        scope = dict(env or {})
        if not wide:
            return scope
        scope.pop(self.devices_variable, None)
        scope[HW_DEVICES_ENV] = "all"
        return scope

    def power_sampler(
        self, env: Mapping[str, str] | None = None, platform: Platform | None = None
    ) -> PowerSampler:
        """Board-level NVML power sampler respecting `env` device scope and MIG limits.

        Power is attributed to a run by the physical GPU UUID its helper reports, and this
        sampler starts before the run has chosen a device: sampling only the first visible
        GPU would leave a run on any other GPU of the machine unmatched. So every visible
        GPU is sampled unless the caller pinned the scope itself, by `WEAVEPROF_HW_DEVICES`
        or by a device variable naming exactly one GPU.
        """
        min_ref = platform.power_min_refresh_ns if platform is not None else None
        scope = dict(env or {})
        visible = scope.get(self.devices_variable)
        pinned = visible is not None and len([t for t in visible.split(",") if t.strip()]) == 1
        if not scope.get(HW_DEVICES_ENV) and not pinned:
            scope[HW_DEVICES_ENV] = "all"
        try:
            devs = self.hardware_devices(scope)
        except Exception as error:  # noqa: BLE001
            return _PowerSampler(set(), min_refresh_ns=min_ref, fail_why=f"discovery: {error}")
        non_mig = [u for _, u in devs if not u.strip().upper().startswith("MIG-")]
        if devs and not non_mig:
            return _PowerSampler(
                set(), min_refresh_ns=min_ref,
                fail_why="board-level power cannot be attributed to MIG instances",
            )
        want = {_uuid(u) for u in non_mig if _uuid(u)}
        if not want:
            return _PowerSampler(set(), min_refresh_ns=min_ref, fail_why="no target GPU UUIDs")
        return _PowerSampler(want, min_refresh_ns=min_ref)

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

    def runtime_evidence(self, expect: RuntimeExpectation) -> RuntimeEvidence | None:
        """Load and verify one run's per-device manifests, scoped by (run_id, pid, gpu_uuid)."""
        return _load_runtime(expect)

    def read_binaries(
        self, files: Sequence[Path], *, evidence: RuntimeEvidence | None = None
    ) -> tuple[Instance, ...]:
        """Read SASS, register/shared-memory usage, instructions, and probe tags.

        A compiled file is read with `cuobjdump`; a disassembled-text build (`.sass`) is read
        as it stands. When the copy also holds an injection plan, the instrumented instance
        comes from `evidence` - what the injector really installed and measured - and never
        from the build-time text it started from. Reading such a copy without evidence is
        refused: structure and occupancy must not judge a binary nobody saw.
        """
        found: list[Instance] = []
        for file in files:
            text = file.suffix == ".sass"
            if text and (not file.is_file() or file.is_symlink()):
                continue
            sass = file.read_text("utf-8", "replace") if text else _cuobjdump("-sass", file)
            if sass is None:
                continue
            resources = _resources(sass if text else (_cuobjdump("-res-usage", file) or ""))
            plan_dir = _plan_dir(file) if text else None
            if plan_dir is not None and (
                evidence is None or not evidence.manifests or evidence.plan_dir != plan_dir
            ):
                raise _runtime_refusal(
                    "the instrumented copy holds an injection plan but no verified "
                    "post-instrumentation evidence was loaded for it",
                    {"plan_dir": str(plan_dir)},
                )
            for arch, name, body, addresses in _functions(sass):
                usage = _lookup_resources(resources, arch, name)
                if usage is None:
                    if text:
                        raise Rejected(
                            [Problem(
                                check=Check.INPUT,
                                what=f"{file.name} lists no REG/SHARED usage for {name}; "
                                "disassemble with `cuobjdump -sass -res-usage` so the "
                                "original build's resources are stated, not guessed",
                                action=Action.NONE, who="user",
                            )],
                            "Ask the user for a disassembly that carries resource usage.",
                        )
                    raise ValueError(f"{file}: cuobjdump -res-usage does not list {name}")
                registers, shared = usage
                mnemonics = _mnemonics(body)
                installed = (
                    _installed_instance(file, arch, name, body, registers, shared, evidence)
                    if plan_dir is not None
                    else None
                )
                if installed is not None:
                    found.append(installed)
                    continue
                found.append(
                    Instance(
                        file,
                        name,
                        arch,
                        registers,
                        shared,
                        dict(Counter(mnemonics)),
                        frozenset() if text else _tags(body),
                        _code(body, addresses, mnemonics),
                    )
                )
        return tuple(found)


# The runtime injector's contract: the plan it read, the manifest it wrote, and the identity
# the engine handed the run. Spelled here as this vendor's own names; a test holds them equal
# to the frontend's and the target-process helper's, the way `records.bin` is held equal.
PLAN_FILE = ".wp_sass_plan.tsv"
RUNTIME_PREFIX = ".wp_sass_runtime."
RUN_ID_ENV = "WP_SASS_RUN_ID"
PLAN_DIGEST_ENV = "WP_SASS_PLAN_DIGEST"
FUNC_DIGEST_ENV, EXPECTED_SM_ENV = "WP_SASS_FUNC_DIGEST", "WP_SASS_EXPECTED_SM"
TOOL_SHA_ENV = "WP_SASS_TOOL_SHA256"
_RUNTIME_INTS = (
    "pid", "sm", "orig_instrs", "inst_instrs", "first_pc", "last_pc",
    "orig_regs", "inst_regs", "orig_shared", "inst_shared", "orig_local", "inst_local",
    "local_bytes_delta", "orig_stl", "inst_stl", "orig_ldl", "inst_ldl",
    "launch_ordinal", "launch_token", "inserted_open", "inserted_close", "clear_seq",
)
_RUNTIME_STRS = (
    "run_id", "gpu_uuid", "function", "plan_digest", "func_digest", "inst_func_digest",
    "tool_so_sha256",
)
_RUNTIME_LISTS = ("orig_counts", "inst_counts", "inst_mnemonics", "inst_loop_spans",
                  "installed_sites", "installed_tags", "committed_clear_seqs")


def _runtime_refusal(
    what: str, measured: dict[str, Any], chk: Check = Check.ENVIRONMENT
) -> Rejected:
    return Rejected(
        [Problem(check=chk, what=what, action=Action.NONE, who="user", measured=measured)],
        "Tell the user the runtime injector left no verifiable post-instrumentation evidence: "
        "structure and occupancy cannot judge an unknown resource state, and it is not a pass.",
    )


def _plan_dir(file: Path) -> Path | None:
    """The copy root an injection plan sits in, at most two levels above a nested source."""
    for folder in (file.parent, file.parent.parent):
        if (folder / PLAN_FILE).is_file():
            return folder
    return None


def _plan_lines(plan_dir: Path) -> tuple[list[str], str] | None:
    """Every raw plan byte is hashed; CR bytes and empty lines are never normalized away."""
    try:
        raw = (plan_dir / PLAN_FILE).read_bytes()
        rows = raw.split(b"\n")
        if rows[-1] == b"":
            rows.pop()
        if not raw or b"\r" in raw or any(not row for row in rows):
            return None
        return [row.decode("utf-8") for row in rows], hashlib.sha256(raw).hexdigest()
    except (OSError, UnicodeDecodeError, IndexError):
        return None


def _plan_meta(plan_dir: Path) -> tuple[str, int, str, str] | None:
    parsed = _plan_lines(plan_dir)
    if parsed is None:
        return None
    lines, digest = parsed
    head = lines[0].split("\t")
    if len(head) != 8 or head[0] != "#meta" or sum(ln.startswith("#") for ln in lines) != 1:
        return None
    try:
        return head[2], int(head[7]), head[6], digest
    except ValueError:
        return None


def _plan_sites(plan_dir: Path) -> list[dict[str, Any]]:
    """The sites the plan declares, in the manifest's shape: exactly these must be installed."""
    parsed = _plan_lines(plan_dir)
    if parsed is None:
        raise _runtime_refusal("the injection plan is not strict LF text without empty lines", {})
    rows: list[dict[str, Any]] = []
    for ln in parsed[0]:
        if ln.startswith("#"):
            continue
        f = ln.split("\t")
        try:
            if len(f) != 5:
                raise ValueError(ln)
            rows.append({"pc": int(f[1], 16), "after": f[2] == "1", "tag": int(f[3], 16),
                         "guarded": f[4] == "1"})
        except ValueError as err:
            raise _runtime_refusal(
                "the injection plan carries a malformed site row", {"row": ln}) from err
    return rows


def _arch_number(arch: str | None) -> int:
    m = re.match(r"^sm_(\d+)", arch or "")
    return int(m.group(1)) if m else -1


def _load_runtime(expect: RuntimeExpectation) -> RuntimeEvidence:
    """One run's manifests, each scoped by (run_id, pid, gpu_uuid) and matched to the plan.

    A file left by another run, process or device is never read: the name is built from this
    run's own identity, and every field the injector wrote is matched against what the engine
    handed the run and against the plan in the copy it read.
    """
    env = expect.run_env
    run_id = str(env.get(RUN_ID_ENV) or "")
    want_plan = str(env.get(PLAN_DIGEST_ENV) or "")
    want_func = str(env.get(FUNC_DIGEST_ENV) or "")
    want_tool = str(env.get(TOOL_SHA_ENV) or "")
    try:
        want_sm = int(str(env.get(EXPECTED_SM_ENV) or ""))
    except ValueError:
        want_sm = 0
    meta = _plan_meta(expect.plan_dir)
    complete = all((run_id, want_plan, want_func, want_tool, want_sm))
    if not complete or meta is None or not expect.targets:
        raise _runtime_refusal(
            "the run was handed no complete runtime identity: a run id, a plan digest, a tool "
            "hash, an injection plan and at least one process are all required to scope evidence",
            {"plan_dir": str(expect.plan_dir), "run_id": run_id, "targets": len(expect.targets)},
        )
    function, sm, func_digest, plan_digest = meta
    if (plan_digest, func_digest, sm) != (want_plan, want_func, want_sm):
        raise _runtime_refusal(
            "the plan in the instrumented copy is not the plan this run was handed",
            {"expected": [want_plan, want_func, want_sm],
             "found": [plan_digest, func_digest, sm]},
        )
    planned = sorted((s["pc"], s["after"], s["tag"], s["guarded"])
                     for s in _plan_sites(expect.plan_dir))
    manifests = []
    for pid, uuid in expect.targets:
        name = f"{RUNTIME_PREFIX}{run_id}.{pid}.{uuid}.json"
        want = {
            "run_id": run_id, "pid": pid, "gpu_uuid": uuid, "function": function, "sm": sm,
            "plan_digest": plan_digest, "func_digest": func_digest, "tool_so_sha256": want_tool,
        }
        one = _verified_manifest(expect.plan_dir / name, name, want)
        got = sorted((s["pc"], s["after"], s["tag"], s["guarded"])
                     for s in one.fields["installed_sites"])
        if got != planned:
            raise _runtime_refusal(
                f"{name} installed sites that are not exactly the plan's sites",
                {"manifest": name, "installed": got, "planned": planned}, Check.STRUCTURE)
        manifests.append(one)
    return RuntimeEvidence(expect.plan_dir, tuple(manifests))


def _verified_manifest(path: Path, name: str, want: Mapping[str, Any]) -> VerifiedManifest:
    if path.is_symlink() or not path.is_file():
        raise _runtime_refusal(
            f"the runtime injector wrote no manifest for this run's process: {name}",
            {"manifest": name},
        )
    raw = path.read_bytes()
    try:
        fields = json.loads(raw)
    except ValueError:
        fields = None
    if not isinstance(fields, dict):
        raise _runtime_refusal(f"{name} is not a readable JSON object", {"manifest": name})
    missing = sorted(
        k for k in (
            *_RUNTIME_STRS, *_RUNTIME_INTS, *_RUNTIME_LISTS,
            "inst_binary_observed", "launch_committed",
        )
        if k not in fields
    )
    if missing:
        raise _runtime_refusal(
            f"{name} omits required post-instrumentation evidence",
            {"manifest": name, "missing": missing},
        )
    bad = sorted(
        k for k in _RUNTIME_INTS
        if not isinstance(fields[k], int) or isinstance(fields[k], bool)
    ) + sorted(k for k in _RUNTIME_STRS if not isinstance(fields[k], str) or not fields[k])
    if bad:
        raise _runtime_refusal(
            f"{name} carries fields of the wrong type or empty", {"manifest": name, "fields": bad}
        )
    wrong = {k: {"expected": v, "found": fields[k]} for k, v in want.items() if fields[k] != v}
    if wrong:
        raise _runtime_refusal(
            f"{name} belongs to another run, process, device, plan or binary",
            {"manifest": name, "mismatch": wrong},
        )
    _check_counts(name, fields)
    return VerifiedManifest(
        name, "sha256:" + hashlib.sha256(raw).hexdigest(),
        int(fields["pid"]), str(fields["gpu_uuid"]), fields,
    )


def _check_counts(name: str, f: Mapping[str, Any]) -> None:
    """The evidence must agree with itself before any of it is used.

    Every number here is one the injector wrote. A local-memory byte delta is checked as a
    byte difference and reported as bytes; it is never turned into an instruction count.
    """
    n, o = int(f["inst_instrs"]), int(f["orig_instrs"])
    counts_ok = all(
        isinstance(f[k], dict)
        and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in f[k].values())
        for k in ("orig_counts", "inst_counts")
    )
    spans, sites, tags = f["inst_loop_spans"], f["installed_sites"], f["installed_tags"]
    spans_ok = isinstance(spans, list) and all(
        isinstance(s, list) and len(s) == 2 and all(isinstance(i, int) for i in s)
        and 0 <= s[0] <= s[1] < n
        for s in spans
    )
    sites_ok = isinstance(sites, list) and all(
        isinstance(s, dict) and {"pc", "after", "tag", "guarded"} <= set(s)
        and isinstance(s["pc"], int) and isinstance(s["tag"], int)
        and isinstance(s["after"], bool) and isinstance(s["guarded"], bool)
        for s in sites
    )
    tags_ok = isinstance(tags, list) and all(isinstance(t, int) for t in tags)
    seqs = f["committed_clear_seqs"]
    seqs_ok = (isinstance(seqs, list) and bool(seqs)
               and all(isinstance(s, int) and not isinstance(s, bool) and s > 0 for s in seqs)
               and seqs == sorted(set(seqs)) and seqs[-1] == f["clear_seq"])
    checks = {
        "positive_instruction_counts": n > 0 and o > 0,
        "mnemonics_cover_every_instruction": (
            isinstance(f["inst_mnemonics"], list) and len(f["inst_mnemonics"]) == n
            and all(isinstance(m, str) and m for m in f["inst_mnemonics"])
        ),
        "counts_are_nonnegative_integers": counts_ok,
        "histogram_is_exactly_the_instruction_sequence": (
            counts_ok and isinstance(f["inst_mnemonics"], list)
            and dict(Counter(f["inst_mnemonics"])) == f["inst_counts"]
        ),
        "counts_sum_to_instruction_totals": (
            counts_ok and sum(f["inst_counts"].values()) == n
            and sum(f["orig_counts"].values()) == o
        ),
        "stack_counts_match_the_histogram": (
            counts_ok and all(
                f["inst_counts"].get(k.upper(), 0) == f[f"inst_{k}"]
                and f["orig_counts"].get(k.upper(), 0) == f[f"orig_{k}"]
                for k in ("stl", "ldl")
            )
        ),
        "local_bytes_delta_is_the_byte_difference": (
            f["local_bytes_delta"] == f["inst_local"] - f["orig_local"]
        ),
        "loop_spans_index_the_instruction_sequence": spans_ok,
        "installed_sites_are_well_formed": sites_ok,
        "installed_tags_cover_every_site_and_both_anchors": (
            tags_ok and sites_ok and {s["tag"] for s in sites} | {TAG_OPEN, TAG_CLOSE} <= set(tags)
        ),
        "binary_observation_is_a_json_boolean": isinstance(f["inst_binary_observed"], bool),
        "the_target_launch_was_committed": (
            f["launch_committed"] is True and f["launch_ordinal"] >= 1
            and f["launch_token"] > 0
        ),
        "every_commit_is_a_positive_ordered_clear_sequence": seqs_ok and f["clear_seq"] >= 1,
        "the_open_and_close_calls_were_actually_inserted": (
            f["inserted_open"] == 1 and f["inserted_close"] >= 1
        ),
    }
    failed = sorted(k for k, ok in checks.items() if not ok)
    if failed:
        raise _runtime_refusal(
            f"{name} does not agree with itself, so it cannot prove what was installed",
            {"manifest": name, "failed": failed}, Check.STRUCTURE,
        )


def _one_view(evidence: RuntimeEvidence) -> Mapping[str, Any]:
    """The instrumented view every device of this run agreed on, or a refusal.

    Two devices installing different code or different resources leave no one instrumented
    kernel to judge; picking either would measure a kernel the other never ran.
    """
    keys = (
        "orig_instrs", "inst_instrs", "orig_regs", "inst_regs", "orig_shared", "inst_shared",
        "orig_local", "inst_local", "orig_counts", "inst_counts", "inst_mnemonics",
        "inst_loop_spans", "installed_tags", "inst_binary_observed", "inst_func_digest",
        "inserted_open", "inserted_close",
    )
    first = evidence.manifests[0].fields
    for one in evidence.manifests[1:]:
        diff = [k for k in keys if one.fields[k] != first[k]]
        if diff:
            raise _runtime_refusal(
                "the devices of this run installed different instrumented code or resources",
                {"disagreeing": diff, "devices": [m.gpu_uuid for m in evidence.manifests]},
                Check.STRUCTURE,
            )
    return first


def _installed_instance(
    file: Path, arch: str | None, name: str, body: list[str], registers: int, shared: int,
    evidence: RuntimeEvidence,
) -> Instance | None:
    """The instrumented instance of the function the injector reported, or None.

    None for the text's other architectures: they hold no probes and never ran, so they keep
    the build-time reading. For the one that ran, every number comes from the manifest, and
    the text is used only to prove it is the original binary the injector started from.
    """
    first = evidence.manifests[0].fields
    if name != first["function"] or _arch_number(arch) != int(first["sm"]):
        return None
    view = _one_view(evidence)
    orig_shared = int(view["orig_shared"])
    sm_num = _arch_number(arch) or 0
    # On sm_80+, cuobjdump -res-usage SHARED includes CUDA's 1024 B reserved block SMEM
    # when static shared memory is used, whereas the runtime attribute reports user bytes.
    shared_ok = shared == orig_shared or (
        sm_num >= 80 and orig_shared > 0 and shared == orig_shared + 1024
    )
    if (
        int(view["orig_instrs"]) != len(body)
        or int(view["orig_regs"]) != registers
        or not shared_ok
    ):
        raise _runtime_refusal(
            f"{file.name}: the disassembled text is not the original binary the injector "
            "verified, so it cannot stand in for the original build",
            {"text_instructions": len(body), "manifest_instructions": view["orig_instrs"],
             "text_registers": registers, "manifest_registers": view["orig_regs"],
             "text_shared": shared, "manifest_shared": view["orig_shared"]},
            Check.STRUCTURE,
        )
    spans = view["inst_loop_spans"]
    code = tuple(
        Op(mnemonic=m, in_loop=any(lo <= i <= hi for lo, hi in spans), probe=None)
        for i, m in enumerate(view["inst_mnemonics"])
    )
    return Instance(
        file, name, arch, int(view["inst_regs"]), int(view["inst_shared"]),
        dict(view["inst_counts"]), frozenset(view["installed_tags"]), code,
    )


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
            if curve.unit == "mhz":
                _normalize_mhz(table[curve.name])
        samples[index] = table
    samples = _with_effective_tensor(samples, platform, devices)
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


def _normalize_mhz(column: np.ndarray) -> None:
    """Convert a clock column stored in Hz (despite its "[MHz]" metric name) to MHz in place."""
    finite = column[np.isfinite(column) & (column > 0)]
    if len(finite) and float(np.median(finite)) > _HZ_AS_MHZ_MEDIAN:
        column /= 1e6


def _with_effective_tensor(
    samples: dict[int, np.ndarray], platform: Platform, devices: Sequence[tuple[int, str]]
) -> dict[int, np.ndarray]:
    """Add the boost SM clock and `tensor active x clock / boost clock` columns when both the
    SM clock curve and the boost clock are known; otherwise return the samples unchanged."""
    names = {c.name for c in platform.curves}
    if CLOCK_CURVE not in names or TENSOR_CURVE not in names or not samples:
        return samples
    if not any(
        (np.isfinite(t[CLOCK_CURVE]) & (t[CLOCK_CURVE] > 0)).any()
        for t in samples.values() if len(t)
    ):
        return samples
    boost = _sm_max_clocks_mhz([uuid for _, uuid in devices])
    if not boost:
        return samples
    out: dict[int, np.ndarray] = {}
    for index, uuid in devices:
        table = samples[index]
        extra = np.empty(len(table), np.dtype(
            table.dtype.descr + [(CLOCK_MAX_CURVE, "<f8"), (EFFECTIVE_TENSOR_CURVE, "<f8")]
        ))
        for name in table.dtype.names or ():
            extra[name] = table[name]
        f_max = boost.get(_uuid(uuid), float("nan"))
        clk = table[CLOCK_CURVE]
        extra[CLOCK_MAX_CURVE] = np.where(~np.isnan(clk), f_max, np.nan)
        eff = np.full(len(table), np.nan, dtype=np.float64)
        if np.isfinite(f_max) and f_max > 0:
            ten = table[TENSOR_CURVE]
            ok = np.isfinite(clk) & (clk > 0) & np.isfinite(ten) & (ten >= 0)
            eff[ok] = ten[ok] * clk[ok] / f_max
        extra[EFFECTIVE_TENSOR_CURVE] = eff
        out[index] = extra
    return out


def _sm_max_clocks_mhz(
    uuids: Sequence[str], timeout_s: float = NVML_TIMEOUT_S
) -> dict[str, float]:
    """Boost SM clock (MHz) per normalized UUID, isolated behind a bounded daemon thread.

    Optional: an absent library, hung driver call, or failed query yields `{}` cleanly.
    """
    want = {_uuid(u) for u in uuids if _uuid(u)}
    if not want:
        return {}
    box: dict[str, dict[str, float]] = {}

    def _worker() -> None:
        box["out"] = _query_sm_max_clocks_mhz(want)

    worker = threading.Thread(target=_worker, name="weaveprof-nvml-clock", daemon=True)
    worker.start()
    worker.join(timeout=max(0.01, float(timeout_s)))
    return {} if worker.is_alive() else box.get("out", {})


def _query_sm_max_clocks_mhz(want: set[str]) -> dict[str, float]:
    try:
        lib = ctypes.CDLL(_NVML_LIB)
    except OSError:
        return {}
    init = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
    if init is None:
        return {}
    init.argtypes, init.restype = [], ctypes.c_int
    if init() != 0:
        return {}
    found: dict[str, float] = {}
    try:
        get_count = getattr(lib, "nvmlDeviceGetCount_v2", None) or lib.nvmlDeviceGetCount
        get_count.argtypes, get_count.restype = [ctypes.POINTER(ctypes.c_uint)], ctypes.c_int
        by_index = (
            getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or lib.nvmlDeviceGetHandleByIndex
        )
        by_index.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        by_index.restype = ctypes.c_int
        lib.nvmlDeviceGetUUID.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
        lib.nvmlDeviceGetUUID.restype = ctypes.c_int
        lib.nvmlDeviceGetMaxClockInfo.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint),
        ]
        lib.nvmlDeviceGetMaxClockInfo.restype = ctypes.c_int
        count = ctypes.c_uint()
        if get_count(ctypes.byref(count)) != 0:
            return {}
        for i in range(count.value):
            if want <= found.keys():
                break
            handle, text = ctypes.c_void_p(), ctypes.create_string_buffer(96)
            if by_index(ctypes.c_uint(i), ctypes.byref(handle)) != 0:
                continue
            if lib.nvmlDeviceGetUUID(handle, text, ctypes.c_uint(96)) != 0:
                continue
            key = _uuid(text.value.decode(errors="replace"))
            mhz = ctypes.c_uint()
            if key in want and lib.nvmlDeviceGetMaxClockInfo(
                handle, ctypes.c_int(_NVML_CLOCK_SM), ctypes.byref(mhz)
            ) == 0 and mhz.value > 0:
                found[key] = float(mhz.value)
    except Exception:  # noqa: BLE001 - an optional reference clock never fails a capture
        return found
    finally:
        with contextlib.suppress(Exception):
            lib.nvmlShutdown.argtypes, lib.nvmlShutdown.restype = [], ctypes.c_int
            lib.nvmlShutdown()
    return found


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


def _launch_geometry(database: Path) -> np.ndarray | None:
    """Grid, block and shared memory of every traced launch, or None when not reported.

    An export without these columns reports nothing, not a guess."""
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            return None
        held = {row[1] for row in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        # Hopper exports sharedMemoryExecuted as the 32-KiB execution configuration, not the
        # launch's dynamic allocation. Prefer the field with the recorder's exact semantics.
        shared = next(
            (c for c in ("dynamicSharedMemory", "sharedMemoryExecuted") if c in held), None
        )
        if not set(_GEOMETRY_COLUMNS) <= held or shared is None:
            return None
        rows = db.execute(
            f"SELECT {', '.join(_GEOMETRY_COLUMNS)}, {shared} "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
        ).fetchall()
    table = np.zeros(len(rows), GEOMETRY)
    for i, row in enumerate(rows):
        table[i] = ((int(row[0]) >> 24) & 0xFFFFFF, *row[1:])
    return table


def _session_start(database: Path) -> tuple[int | None, int | None]:
    """Collector session `(monotonic_ns, utc_ns)` anchor from nsys metadata, or `(None, None)`."""
    try:
        with contextlib.closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as db:
            found = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='TARGET_INFO_SESSION_START_TIME'"
            ).fetchone()
            row = found and db.execute(
                "SELECT systemClockNs, utcEpochNs FROM TARGET_INFO_SESSION_START_TIME LIMIT 1"
            ).fetchone()
        if not row or row[0] is None or row[1] is None:
            return None, None
        return int(row[0]), int(row[1])
    except (sqlite3.Error, TypeError, ValueError, OverflowError):
        return None, None


class _NvmlValue(ctypes.Union):
    _fields_ = [
        ("dVal", ctypes.c_double), ("uiVal", ctypes.c_uint), ("ulVal", ctypes.c_ulong),
        ("ullVal", ctypes.c_ulonglong), ("sllVal", ctypes.c_longlong), ("siVal", ctypes.c_int),
    ]


class _NvmlFieldValue(ctypes.Structure):
    _fields_ = [
        ("fieldId", ctypes.c_uint), ("scopeId", ctypes.c_uint), ("timestamp", ctypes.c_longlong),
        ("latencyUsec", ctypes.c_longlong), ("valueType", ctypes.c_int),
        ("nvmlReturn", ctypes.c_int), ("value", _NvmlValue),
    ]


def _mw_query(fn: Any, handle: ctypes.c_void_p) -> float:
    mw = ctypes.c_uint()
    ok = fn is not None and fn(handle, ctypes.byref(mw)) == 0 and mw.value > 0
    return float(mw.value) / 1000.0 if ok else float("nan")


def _bind_cint(lib: Any, sym: str, argtypes: list[Any]) -> Any:
    if (fn := getattr(lib, sym, None)) is not None:
        fn.argtypes, fn.restype = argtypes, ctypes.c_int
    return fn


class _PowerSampler:
    """Poll NVML instant (field 186) or averaged board power inside a bounded daemon thread."""

    def __init__(
        self, want_uuids: set[str], *, min_refresh_ns: int | None = None,
        fail_why: str | None = None, driver_timeout_s: float = NVML_TIMEOUT_S,
    ) -> None:
        self.interval_s, self.driver_timeout_s = POWER_INTERVAL_S, driver_timeout_s
        self.why: str | None = f"not available: {fail_why}" if fail_why else None
        self._want_uuids, self._min_refresh_ns = set(want_uuids), min_refresh_ns
        self._lib, self._thread, self._thread_error = None, None, None
        self._fns, self._devices, self._rows, self._truncated = {}, [], {}, set()
        self._ready, self._stop = threading.Event(), threading.Event()
        self._began_mono_ns = self._ended_mono_ns = None

    def _open(self, want_uuids: set[str]) -> None:
        if not want_uuids:
            raise RuntimeError("target GPU UUID set is empty")
        lib = ctypes.CDLL(_NVML_LIB)
        init = _bind_cint(lib, "nvmlInit_v2", []) or _bind_cint(lib, "nvmlInit", [])
        if init is None or (rc := init()) != 0:
            raise RuntimeError("nvmlInit missing" if init is None else f"nvmlInit returned {rc}")
        self._lib = lib
        _bind_cint(lib, "nvmlShutdown", [])
        u_ptr = ctypes.POINTER(ctypes.c_uint)
        get_count = (
            _bind_cint(lib, "nvmlDeviceGetCount_v2", [u_ptr])
            or _bind_cint(lib, "nvmlDeviceGetCount", [u_ptr])
        )
        h_args = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        by_idx = (
            _bind_cint(lib, "nvmlDeviceGetHandleByIndex_v2", h_args)
            or _bind_cint(lib, "nvmlDeviceGetHandleByIndex", h_args)
        )
        for sym in ("nvmlDeviceGetUUID", "nvmlDeviceGetName"):
            if (fn := _bind_cint(lib, sym, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint])):
                self._fns[sym] = fn
        for sym in (
            "nvmlDeviceGetPowerUsage", "nvmlDeviceGetEnforcedPowerLimit",
            "nvmlDeviceGetPowerManagementLimit",
        ):
            if (fn := _bind_cint(lib, sym, [ctypes.c_void_p, u_ptr])) is not None:
                self._fns[sym] = fn
        fv_args = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_NvmlFieldValue)]
        if (fv_fn := _bind_cint(lib, "nvmlDeviceGetFieldValues", fv_args)) is not None:
            self._fns["fields"] = fv_fn
        count = ctypes.c_uint()
        if get_count is None or (rc := get_count(ctypes.byref(count))) != 0 or count.value == 0:
            raise RuntimeError(f"no readable devices (count={count.value})")
        get_uuid, get_name = self._fns.get("nvmlDeviceGetUUID"), self._fns.get("nvmlDeviceGetName")
        if get_uuid is None or by_idx is None:
            raise RuntimeError("nvmlDeviceGetUUID symbol missing")
        for idx in range(count.value):
            if self._stop.is_set() or {_uuid(d["uuid"]) for d in self._devices} >= want_uuids:
                break
            handle = ctypes.c_void_p()
            ubuf, nbuf = ctypes.create_string_buffer(96), ctypes.create_string_buffer(96)
            if by_idx(ctypes.c_uint(idx), ctypes.byref(handle)) != 0 or not handle.value:
                continue
            if get_uuid(handle, ubuf, ctypes.c_uint(96)) != 0:
                continue
            uuid = ubuf.value.decode("utf-8", "replace").strip()
            if _uuid(uuid) not in want_uuids:
                continue
            has_n = get_name and get_name(handle, nbuf, ctypes.c_uint(96)) == 0
            name = (nbuf.value if has_n else b"GPU").decode("utf-8", "replace").strip()
            self._devices.append({"uuid": uuid, "name": name, "handle": handle})
            self._rows[uuid] = []
        if not self._devices:
            raise RuntimeError("no target GPU matched NVML devices")

    def start(self) -> None:
        if self.why is not None or self._thread is not None or self._stop.is_set():
            return
        self._thread = threading.Thread(target=self._run, name="weaveprof-power", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=max(0.01, float(self.driver_timeout_s))):
            self._stop.set()
            self.why = "not available: power sensor initialization timed out"

    def _read_power(self, handle: ctypes.c_void_p, fv: _NvmlFieldValue) -> tuple[float, int, int]:
        if (fv_fn := self._fns.get("fields")) is not None:
            fv.fieldId, fv.scopeId, fv.timestamp = _NVML_FI_DEV_POWER_INSTANT, 0, 0
            ok = fv_fn(handle, 1, ctypes.byref(fv)) == 0 and fv.nvmlReturn == 0
            if ok and fv.valueType == 1 and fv.value.uiVal > 0:
                return float(fv.value.uiVal) / 1000.0, 1, int(fv.timestamp)
        if self._stop.is_set():
            return float("nan"), 0, 0
        w = _mw_query(self._fns.get("nvmlDeviceGetPowerUsage"), handle)
        return (w, 2, 0) if math.isfinite(w) else (float("nan"), 0, 0)

    def _run(self) -> None:
        fv = _NvmlFieldValue()
        try:
            try:
                self._open(self._want_uuids)
                self._began_mono_ns = time.monotonic_ns()
            except Exception as error:  # noqa: BLE001
                if self.why is None:
                    self.why = f"not available: {type(error).__name__}: {error}"
                return
            finally:
                self._ready.set()
            while not self._stop.is_set():
                began = time.monotonic_ns()
                for dev in self._devices:
                    if self._stop.is_set():
                        break
                    rows = self._rows[dev["uuid"]]
                    if len(rows) >= POWER_MAX_ROWS:
                        self._truncated.add(dev["uuid"])
                        continue
                    m0, u0 = time.monotonic_ns(), time.time_ns()
                    power, scode, sts_us = self._read_power(dev["handle"], fv)
                    m1, u1 = time.monotonic_ns(), time.time_ns()
                    if self._stop.is_set():
                        break
                    enf_fn = self._fns.get("nvmlDeviceGetEnforcedPowerLimit")
                    limit = _mw_query(enf_fn, dev["handle"])
                    lcode = 1 if math.isfinite(limit) else 0
                    if lcode == 0 and not self._stop.is_set():
                        mgmt_fn = self._fns.get("nvmlDeviceGetPowerManagementLimit")
                        limit = _mw_query(mgmt_fn, dev["handle"])
                        lcode = 2 if math.isfinite(limit) else 0
                    if self._stop.is_set():
                        break
                    rows.append((
                        (m0 + m1) // 2, (u0 + u1) // 2, max(0, m1 - m0),
                        sts_us, power, limit, lcode, scode,
                    ))
                self._stop.wait(max(0.0, self.interval_s - (time.monotonic_ns() - began) / 1e9))
        except Exception as error:  # noqa: BLE001
            self._thread_error = error
        finally:
            self._ready.set()
            lib, self._lib = self._lib, None
            if lib is not None:
                with contextlib.suppress(Exception):
                    lib.nvmlShutdown()

    def stop(self) -> PowerData | None:
        if self._ended_mono_ns is None:
            self._ended_mono_ns = time.monotonic_ns()
        self._stop.set()
        if self._thread is not None:
            wait_s = max(0.01, float(self.driver_timeout_s), self.interval_s * 10)
            self._thread.join(timeout=wait_s)
            if self._thread.is_alive():
                self.why = "not available: power sampler thread did not stop in time"
                return None
            self._thread = None
        err = self._thread_error
        err_msg = f"{type(err).__name__}: {err}" if err is not None else None
        if err_msg and self.why is None:
            self.why = f"not available: {err_msg}"
        samples, names, sources, kinds, refresh = {}, {}, {}, {}, {}
        min_ref = self._min_refresh_ns if (self._min_refresh_ns or 0) > 0 else None
        for dev in self._devices:
            u, rows = dev["uuid"], self._rows.get(dev["uuid"], [])
            if not rows:
                continue
            arr = np.array(rows, dtype=POWER_DTYPE)
            ok = np.isfinite(arr["power_w"]) & (arr["power_w"] > 0)
            if not ok.any():
                continue
            samples[u], names[u] = arr, dev["name"]
            codes = {int(c) for c in arr["sensor_code"][ok].tolist() if int(c) in (1, 2)}
            if codes == {1}:
                kinds[u] = "instant"
                if min_ref is not None:
                    refresh[u] = int(min_ref)
                    sources[u] = (
                        f"NVML instant board power (field 186, >={min_ref / 1e6:.0f} ms refresh)"
                    )
                else:
                    sources[u] = "NVML instant board power (field 186, refresh period unverified)"
            elif codes == {2}:
                kinds[u] = "average"
                sources[u] = "NVML board power average (nvmlDeviceGetPowerUsage)"
            else:
                kinds[u] = "mixed"
                sources[u] = "NVML mixed instant/average board power"
        if not samples:
            if self.why is None:
                self.why = "not available: the power sensor returned no readable samples"
            return None
        uniq_src = set(sources.values())
        top_src = next(iter(uniq_src)) if len(uniq_src) == 1 else "NVML per-GPU board power"
        cap_win = (
            (self._began_mono_ns, self._ended_mono_ns)
            if self._began_mono_ns is not None and self._ended_mono_ns is not None else None
        )
        note = "board sensor readings without interpolation; curves require verified refresh period"
        return PowerData(
            top_src, self.interval_s, samples, names, sources, kinds, refresh,
            capture_window_mono_ns=cap_win, complete=(err is None),
            truncated_uuids=frozenset(self._truncated), error=err_msg, note=note,
        )

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0.01, float(self.driver_timeout_s)))
