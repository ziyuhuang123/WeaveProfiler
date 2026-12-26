# ruff: noqa: E501,E301,E302,E303,E305,E701,E702
"""AMD vendor module: rocprofv3 traces/PMCs, llvm-objdump inspection, rocm-smi, hwmon power."""
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from weaveprof import runonce
from weaveprof.backends.base import Gpu, Tool, Vendor
from weaveprof.engine.formats import paths
from weaveprof.engine.formats.feedback import Problem, Rejected
from weaveprof.engine.formats.records import TAG_CLOCK, TAG_CLOSE, TAG_END, TAG_OPEN
from weaveprof.engine.formats.vocab import Action, Check, HardwareMode
from weaveprof.engine.model import CaptureData, CapturePlan, HardwareData, Instance, Op, PowerData

SMI, ROCPROF, ROCPROF_ENV = "rocm-smi", "rocprofv3", "WEAVEPROF_ROCPROF"
BUNDLER, OBJDUMP, READELF = ("/opt/rocm/llvm/bin/clang-offload-bundler", "/opt/rocm/llvm/bin/llvm-objdump", "/opt/rocm/llvm/bin/llvm-readelf")
# Basic counters only: adding the derived FETCH_SIZE/WRITE_SIZE expressions on top of this
# set returns EXCEEDS_HW_LIMIT, and rocprofv3 hangs on them. `_sum` folds every instance
# into one record, which keeps a read at ~40 us instead of ~110 us.
PMC_COUNTERS = ("SQ_VALU_MFMA_BUSY_CYCLES", "SQ_BUSY_CU_CYCLES", "GRBM_GUI_ACTIVE", "TCC_EA0_RDREQ_sum", "TCC_EA0_WRREQ_sum", "TCC_BUBBLE_sum")
# GRBM_GUI_ACTIVE is counted once per XCC, so its sum runs that many times fast.
XCC_PER_DEVICE = 4
# Measured with a register-operand MFMA burn: SQ_BUSY_CU_CYCLES / (gui * cu) saturates at
# 99.5/99.6/99.7% for 4/8/16 waves per CU, so it is a per-CU counter. The MFMA counter on
# the same windows reaches 237/272/278%, i.e. it sums the matrix pipe of each of the four
# SIMDs a CU has, and only becomes a 0-100% duty cycle once divided by that width.
SIMD_PER_CU = 4
CLOCK_CURVE, CLOCK_MAX_CURVE = "sm_clock_mhz", "sm_clock_max_mhz"
DCS_SOURCE = Path(__file__).with_name("wp_rocm_dcs.cpp")
DCS_INTERVAL_US, DCS_MAX_ROWS, DCS_BUILD_TIMEOUT_S = 50, 200_000, 300
DCS_GLOB, DCS_RETRY_US = "dcs_*.csv", 200
# Linux CAP_PERFMON is bit 38: the device-counting service requires it in the process's
# effective set (even root in a container that dropped bit 38 cannot arm DCS).
CAP_SYS_ADMIN, CAP_PERFMON, PROC_STATUS = 1 << 21, 1 << 38, Path("/proc/self/status")
TOOL_LIB_ENV, HIPCC, ROCM_ROOT = "ROCP_TOOL_LIBRARIES", "hipcc", "/opt/rocm"
HBM_PEAK_BPS, HW_DEVICES_ENV, ASK_TIMEOUT_S = 3684e9, "WEAVEPROF_HW_DEVICES", 60
HW_FREQ_ENV = "WEAVEPROF_HW_FREQ_HZ"
# 180k rows hold 90 s at the 0.5 ms hwmon cadence: a long Run-6 kernel plus its warmup must
# not truncate the board-power series before the run ends.
POWER_INTERVAL_S, POWER_MAX_ROWS = 0.0005, 180_000
VERSION, WORDS = re.compile(r"\d+(?:\.\d+)+"), re.compile(r"[^0-9A-Za-z]+")
KERNEL = np.dtype([("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")])
DISPATCH = np.dtype([
    ("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"),
    ("dispatch_id", "<i8"), ("correlation_id", "<i8"),
])
POWER_DTYPE = np.dtype([("mono_ns", "<i8"), ("unix_ns", "<i8"), ("query_ns", "<i8"), ("sensor_ts_us", "<i8"), ("power_w", "<f8"), ("power_limit_w", "<f8"), ("limit_code", "<i1"), ("sensor_code", "<i1")])
_FAMILIES = {"v_mfma": "v_mfma_", "global_load": "global_load", "buffer_load": "buffer_load"}
_TOOLS = (("compiler", "hipcc"), ("disassembler", "llvm-objdump"), ("collector", ROCPROF))
_ADDR, _FUNC = re.compile(r"//\s*([0-9a-fA-F]+):"), re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:$")
_IMM = re.compile(r"^(?:v_mov\w*|s_mov\w*)\s+\S+,\s*(-?(?:0x[0-9a-fA-F]+|\d+))\b")
_STORE = re.compile(r"global_store_dwordx4\s+v\[\d+:\d+\],\s*v\[(\d+):(\d+)\]")
_CLOCK = re.compile(r"^s_memtime\b")

def _norm_uuid(text): return (text or "").strip().removeprefix("0x").removeprefix("GPU-").replace("-", "").lower()

def _run(command):
    try: return subprocess.run(command, capture_output=True, text=True, timeout=ASK_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError): return None

def _ask(command): done = _run(command); return done.stdout if done and done.returncode == 0 else None

def _find_tool(name, fallback=None): return shutil.which(name) or (fallback if fallback and Path(fallback).is_file() else None)

def _find_rocprof(): override = os.environ.get(ROCPROF_ENV); return shutil.which(override) if override else _find_tool(ROCPROF)

def _version(program): found = VERSION.search(_ask([program, "--version"]) or ""); return found.group() if found else None

def _select(devices, env): return list(devices) if (env.get(HW_DEVICES_ENV) or "first").strip().lower() == "all" else list(devices[:1])

def _smi_cards():
    found = shutil.which(SMI)
    if not found: return None
    raw = _ask([found, "--showproductname", "--showuniqueid", "--showbus", "--showpower", "--showid", "--json"])
    try: parsed = json.loads(raw or "")
    except ValueError: return None
    if not isinstance(parsed, dict): return None
    cards = []
    for key, row in parsed.items():
        m, node = re.fullmatch(r"card(\d+)", str(key)), str((row or {}).get("Node ID", ""))
        if not m or not isinstance(row, dict): continue
        uuid, name = _norm_uuid(str(row.get("Unique ID", ""))), str(row.get("Card Series") or row.get("Card Model") or "").strip()
        if uuid and name: cards.append({"index": int(m.group(1)), "name": name, "uuid": uuid, "pci": str(row.get("PCI Bus", "")).strip(), "node": int(node) if node.isdigit() else None})
    return sorted(cards, key=lambda c: c["index"])

def _hwmon_path(card):
    pci = str(card.get("pci") or "").strip().lower()
    if not pci: return None
    for hwmon in sorted((Path("/sys/bus/pci/devices") / pci).glob("hwmon/hwmon*")):
        for name in ("power1_input", "power1_average"):
            if (hwmon / name).is_file():
                cap = hwmon / "power1_cap"
                return hwmon / name, (cap if cap.is_file() else None)
    return None

def _read_uint(path):
    try: value = int(path.read_text(encoding="ascii").strip())
    except (OSError, ValueError): return None
    return value / 1e6 if value > 0 else None

def _cu_count(card):
    if not card or card.get("node") is None: return None
    try:
        props = Path(f"/sys/class/kfd/kfd/topology/nodes/{card['node']}/properties").read_text()
        fields = dict(line.split(None, 1) for line in props.splitlines() if len(line.split()) == 2)
        simd, per = int(fields.get("simd_count", 0)), int(fields.get("simd_per_cu", 0))
    except (OSError, ValueError): return None
    return simd // per if simd > 0 and per > 0 else None

def _boost_of(platform):
    return next((c.boost_max_mhz for c in platform.curves if c.name == CLOCK_CURVE and c.boost_max_mhz), None)

def _rocm_root():
    return Path(os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or ROCM_ROOT)

_SMI_BANNER = re.compile(r"=+(?:\s*(?:ROCm System Management Interface|GPUs Indexed by PID|End of ROCm SMI Log)\s*=+)?")
_SMI_PID = re.compile(r"PID\s+(\d+)\s+is using\s+(\d+)\s+DRM device")
_SMI_EMPTY = "No KFD PIDs currently running"

def _processes_seen(drm_root=None):
    """Real read-only count of processes per GPU uuid, or None when not uniquely confirmable.

    Parses `rocm-smi --showpidgpus`, whose DRM index is the ordinal of the physical
    render node: the per-XCC partition nodes (`amdgpu_xcp_*`) share the render-node
    namespace but are not GPUs, so they are skipped before numbering. Every non-empty line
    must be consumed — a PID header, its index lines (a long list wraps over several), the
    tool's own banners, or its explicit empty statement. Unknown text, an index that maps
    to no known card, or a PID whose indices never arrived leave the count unknown (None),
    never a guessed zero.

    A PID header DECLARES how many DRM devices it uses; the count is confirmed only when
    exactly that many UNIQUE indices arrived. The check runs before a new PID header, before
    a banner, and at EOF, so a header followed by too few index lines (or a banner that
    closes the log early) returns None rather than a partial count or a false zero."""
    found, cards = shutil.which(SMI), (_smi_cards() or [])
    if not found or not cards: return None
    text = _ask([found, "--showpidgpus"])
    if not text: return None
    by_pci = {str(c["pci"]).strip().lower(): c["uuid"] for c in cards}
    root = Path(drm_root) if drm_root is not None else Path("/sys/class/drm")
    physical = []
    for render in root.glob("renderD*"):
        m = re.fullmatch(r"renderD(\d+)", render.name)
        if not m: continue
        try: pci = Path(os.path.realpath(render / "device")).name.lower()
        except OSError: continue
        if pci in by_pci: physical.append((int(m.group(1)), by_pci[pci]))
    drm_uuid = {i: uuid for i, (_, uuid) in enumerate(sorted(physical))}
    counts = {c["uuid"]: 0 for c in cards}
    section = False
    declared = None            # the open PID's declared device count (None: no open section)
    seen_idx = set()           # unique DRM indices received for the open PID

    def complete():
        # An open PID section is confirmed only once every declared index arrived, uniquely.
        return declared is None or len(seen_idx) == declared

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped: continue
        if m := _SMI_PID.search(stripped):
            if not complete(): return None  # a new PID before the previous one's indices arrived
            section = True
            n = int(m.group(2))
            declared, seen_idx = (n if n > 0 else None), set()
            continue
        if stripped == _SMI_EMPTY:
            if not complete(): return None
            section, declared, seen_idx = True, None, set()
            continue
        if declared is not None and re.fullmatch(r"[0-9\s]+", stripped):
            for token in stripped.split():
                idx = int(token)
                uuid = drm_uuid.get(idx)
                if uuid is None: return None
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    counts[uuid] += 1
            continue  # a wrapped list keeps arriving over several lines
        if _SMI_BANNER.fullmatch(stripped):
            if not complete(): return None  # the banner closed the log before every index arrived
            declared, seen_idx = None, set()
            continue
        return None  # unknown non-empty output: the count cannot be confirmed
    if not complete(): return None  # EOF with a PID whose declared indices never all arrived
    return counts if section else None

def _agent_card(agent, by_node):
    """Resolve only a complete rocprof agent ID. A missing ID must never become node 0."""
    match = re.fullmatch(r"(?:Agent\s+)?([0-9]+)", agent)
    return by_node.get(int(match[1])) if match else None

def _trace_pid(path):
    """The real process PID from a rocprofv3 `<pid>_kernel_trace.csv` filename, or -1."""
    m = re.match(r"(\d+)_", Path(path).name)
    return int(m.group(1)) if m else -1

def _has_cap_perfmon() -> bool:
    """Whether this process satisfies Linux perfmon_capable(): CAP_PERFMON (bit 38) or CAP_SYS_ADMIN (bit 21).

    An unreadable or keyless `/proc/self/status` fails open so non-Linux hosts leave the
    decision to the collector's own probe."""
    try: text = PROC_STATUS.read_text(encoding="ascii", errors="replace")
    except OSError: return True
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if not sep or key.strip() != "CapEff": continue
        try: return bool(int(value.strip(), 16) & (CAP_PERFMON | CAP_SYS_ADMIN))
        except ValueError: return True
    return True

def _dcs_library():
    """Build the periodic device-counter tool once per source revision, or None if it cannot be.

    None is an ordinary answer: a machine without the profiler SDK falls back to the
    collector's own per-dispatch counters rather than losing hardware metrics entirely."""
    root = _rocm_root()
    compiler = _find_tool(HIPCC, str(root / "bin" / HIPCC))
    if compiler is None or not DCS_SOURCE.is_file(): return None
    if not (root / "include" / "rocprofiler-sdk" / "device_counting_service.h").is_file(): return None
    digest = hashlib.sha256(DCS_SOURCE.read_bytes()).hexdigest()[:16]
    target = paths.engine_dir() / "tools" / f"libwp_rocm_dcs-{digest}.so"
    if target.is_file(): return target
    partial = target.with_name(f".{target.name}.{os.getpid()}")
    command = [compiler, "-O2", "-std=c++17", "-fPIC", "-shared", str(DCS_SOURCE), "-o", str(partial), f"-I{root / 'include'}", f"-L{root / 'lib'}", "-lrocprofiler-sdk", f"-Wl,-rpath,{root / 'lib'}"]
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(command, capture_output=True, text=True, timeout=DCS_BUILD_TIMEOUT_S)
        if done.returncode != 0: return None
        os.replace(partial, target)
    except (OSError, subprocess.SubprocessError): return None
    finally:
        partial.unlink(missing_ok=True)
    return target

def _dcs_pid(path):
    """The process that wrote `dcs_<pid>_<pci>.csv`, or None when the name does not say."""
    m = re.fullmatch(r"dcs_(\d+)_.+\.csv", Path(path).name)
    return int(m.group(1)) if m else None

def _dcs_series(path):
    """`(counter names, agent metadata, rows)` from the tool's file, one row per window:
    `(begin_ns, end_ns, deltas, sclk_mhz, read_begin_ns, read_end_ns)`.

    `begin_ns`/`end_ns` are the window the deltas belong to on THIS device's own clock
    bracket; `read_begin_ns`/`read_end_ns` are its SDK call, and `sclk_mhz` the CU clock
    sampled inside that call (NaN when no sensor answered). A row whose brackets do not
    nest is not a measurement and is dropped."""
    try: text = path.read_text(encoding="ascii", errors="replace")
    except OSError: return None
    names, meta, rows = [], {}, []
    for line in text.splitlines():
        if line.startswith("# counters"): names = line.split()[2:]
        elif line.startswith("# agent"):
            for token in line.split()[2:]:
                key, _, value = token.partition("=")
                if key: meta[key] = value
        elif line.startswith("S "):
            parts = line.split()
            if len(parts) != 8 + len(names): continue
            try:
                begin, end = int(parts[2]), int(parts[3])
                read_begin, read_end = int(parts[5]), int(parts[6])
                sclk, values = float(parts[7]), [float(v) for v in parts[8:]]
            except ValueError: continue
            if end > begin and begin <= read_begin <= read_end <= end:
                rows.append((begin, end, values, sclk, read_begin, read_end))
    return (names, meta, rows) if names and rows else None

def _dcs_hardware(path, platform, devices, frequency_hz, parsed=None):
    """One device's sampled time series as `HardwareData`, or None when unattributable.

    The series is bound to a requested device strictly by the real PCI/BDF the tool wrote
    in its header: a PCI that is not a known card is rejected rather than adopted onto the
    single requested device. Each window's CU clock is the SCLK the tool sampled inside
    that window; nothing here reads a sensor afterwards, so a window with no synchronous
    SCLK reports NaN instead of a clock it never measured. `frequency_hz` is the REQUESTED
    rate: the rate actually observed inside a kernel window is measured at alignment."""
    parsed = _dcs_series(path) if parsed is None else parsed
    if parsed is None or not devices: return None
    names, meta, rows = parsed
    by_pci = {str(c["pci"]).strip().lower(): c for c in (_smi_cards() or [])}
    card = by_pci.get(str(meta.get("pci", "")).strip().lower())
    if card is None: return None  # cannot confirm the sampled device's identity: reject
    wanted = _norm_uuid(card["uuid"])
    index = next((i for i, u in devices if _norm_uuid(u) == wanted), None)
    if index is None: return None
    cu = int(meta.get("cu") or 0) or platform.compute_units
    xcc = int(meta.get("xcc") or 0) or XCC_PER_DEVICE
    boost = _boost_of(platform)
    curves = tuple(c.name for c in platform.curves)
    cols = curves + ((CLOCK_MAX_CURVE,) if boost else ())
    # Keep each window's own counter bracket and the instant its SCLK was sampled, so a later
    # alignment can tell a fully in-kernel window from one that straddles the kernel boundary.
    dtype = np.dtype(
        [("time", "<i8")] + [(n, "<f8") for n in cols]
        + [("counter_window_begin_ns", "<i8"), ("counter_window_end_ns", "<i8"),
           ("sclk_sample_ns", "<i8")]
    )
    table = []
    for begin, end, values, sclk, read_begin, read_end in rows:
        vals = _rates(dict(zip(names, values, strict=False)), end - begin, cu, xcc, boost, sclk)
        extra = (float(boost),) if boost else ()
        table.append((
            (begin + end) // 2, *(vals.get(n, float("nan")) for n in curves), *extra,
            begin, end, (read_begin + read_end) // 2,
        ))
    samples = np.array(table, dtype=dtype)
    missing = tuple(n for n in curves if not np.isfinite(samples[n]).any())
    hz = frequency_hz if isinstance(frequency_hz, int) and frequency_hz > 0 else platform.metric_frequency_hz
    source = f"rocprofiler-sdk device counting service ({', '.join(names)})"
    return HardwareData(source, hz, {index: samples}, {index: wanted}, missing, resolution="time_series")

def _dcs_merge(paths, platform, devices, frequency_hz, target_pids=None, target_pairs=None):
    """Merge the per-device isolated series (`dcs_<pid>_<pci>.csv`) into one HardwareData.

    A series is adopted only for a process the kernel trace really holds (`target_pids`):
    another process's windows on the same card are not this run's measurement. When
    `target_pairs` is given, attribution is the JOINT `(pid, physical_device)` pair the kernel
    trace observed: checking the PID set and the device set apart would adopt PID 100's series
    on GPU B just because PID 100 ran somewhere and GPU B was requested. Two processes'
    windows on one device must also be disjoint in time — overlapping or repeated observations
    of one card cannot both be true, so that device is isolated (no curve) rather than blindly
    concatenated. The adopted device-level observation scope is recorded in `metadata`."""
    per_device, uuids, hzs, sources = {}, {}, [], []
    for path in paths:
        pid = _dcs_pid(path)
        if target_pids is not None and (pid is None or pid not in target_pids): continue
        parsed = _dcs_series(path)
        if parsed is None: continue
        windows = [(row[0], row[1]) for row in parsed[2]]
        if len(set(windows)) != len(windows): continue  # one file repeats a window: refuse it
        hw = _dcs_hardware(path, platform, devices, frequency_hz, parsed=parsed)
        if hw is None: continue
        for index, array in hw.samples.items():
            uuid = _norm_uuid(hw.uuids.get(index))
            if target_pairs is not None and (pid is None or (pid, uuid) not in target_pairs):
                continue  # this (pid, device) pair is not one the kernel trace observed
            per_device.setdefault(index, []).append((pid, array, windows, hw))
    samples, observed = {}, []
    for index, parts in per_device.items():
        ordered = sorted((w for _, _, ws, _ in parts for w in ws))
        if any(b < prev_end for (_, prev_end), (b, _) in zip(ordered, ordered[1:], strict=False)):
            continue  # overlapping windows on one device: isolate it, never splice
        array = parts[0][1] if len(parts) == 1 else np.concatenate([p[1] for p in parts])
        samples[index] = np.sort(array, order="time", kind="stable")
        uuids.update(parts[0][3].uuids)
        hzs.append(parts[0][3].frequency_hz); sources.append(parts[0][3].source)
        for pid, _, _, hw in parts:
            observed.append({"pid": pid, "uuid": hw.uuids.get(index)})
    if not samples: return None
    curves = tuple(c.name for c in platform.curves)
    missing = tuple(n for n in curves if not any(np.isfinite(a[n]).any() for a in samples.values()))
    hz = max(hzs) if hzs else (frequency_hz if isinstance(frequency_hz, int) and frequency_hz > 0 else platform.metric_frequency_hz)
    metadata = {
        "observation_scope": "(pid, physical_device, measurement_window)",
        "observed": sorted(observed, key=lambda o: (o["pid"] or 0, str(o["uuid"]))),
    }
    return HardwareData(sources[0], hz, samples, uuids, missing, resolution="time_series", metadata=metadata)

class Amd(Vendor):
    name, devices_variable, runonce_backend = "amd", "HIP_VISIBLE_DEVICES", "hip"
    environment = ("HIP_", "ROCM_", "HSA_", "GPU_", "WEAVEPROF_HW_", "WEAVEPROF_ROCPROF", "WP_DCS_")
    collector_variables = ("LD_PRELOAD", "ROCPROF_", "ROCPROFV3_", "ROCP_TOOL_LIBRARIES", "WP_DCS_")
    reference_curves = (CLOCK_MAX_CURVE,)

    def gpus(self):
        seen = _processes_seen()
        return [Gpu(index=c["index"], name=c["name"], uuid=c["uuid"], pci=c["pci"], processes_seen=(seen.get(c["uuid"]) if seen else None)) for c in (_smi_cards() or [])]

    def platform_name(self, gpus, descriptions):
        if not gpus:
            found = shutil.which(SMI)
            return None, (f"{found} lists no device" if found else f"{SMI} is not on PATH: this machine has no device of this vendor")
        models = sorted({gpu.name for gpu in gpus})
        words = [{w.lower() for w in WORDS.split(model) if w} for model in models]
        matched = [d.name for d in descriptions if all(d.name.lower() in w for w in words)]
        if len(matched) == 1: return matched[0], f"the only description whose name is in {models}"
        return (None, f"no description's name is in {models}" if not matched else f"the names of {matched} are all in {models}")

    def fallback_platform(self, gpus):
        return (None, "no AMD GPU detected") if not gpus else (None, f"no generic AMD platform description for {sorted({g.name for g in gpus})}")

    def override_compute_units(self, platform, gpus):
        cards = {c["uuid"]: c for c in (_smi_cards() or [])}
        count = _cu_count(cards.get(_norm_uuid(gpus[0].uuid))) if gpus else None
        if isinstance(count, int) and count > 0:
            return (platform if count == platform.compute_units else platform.model_copy(update={"compute_units": count})), count
        return platform, None

    def _visible_cards(self, cards, visible):
        """Resolve the complete runtime order before applying a hardware sampling policy."""
        if visible is None: return cards  # _smi_cards returns physical index order
        ordered = []
        for token in (t.strip() for t in visible.split(",") if t.strip()):
            if token.isdigit():
                matches = [c for c in cards if c["index"] == int(token)]
            else:
                uuid = _norm_uuid(token)
                matches = [c for c in cards if uuid and (
                    c["uuid"].startswith(uuid) or uuid.startswith(c["uuid"])
                )]
            if len(matches) != 1 or matches[0] in ordered:
                raise ValueError(f"{self.devices_variable} names {token!r}: not one GPU")
            ordered.append(matches[0])
        return ordered

    def hardware_devices(self, env):
        cards = _smi_cards()
        if cards is None: raise ValueError(f"{SMI} is not on PATH")
        visible = self._visible_cards(cards, env.get(self.devices_variable))
        return _select([(c["index"], c["uuid"]) for c in visible], env)

    def effective_frequency_hz(self, platform, devices, env, freq_override_hz=None):
        """Requested rate shared by launch metadata and DCS, before whole-us quantization."""
        target = _select(devices, env)
        if not target: return None
        if isinstance(freq_override_hz, int) and not isinstance(freq_override_hz, bool) and freq_override_hz > 0:
            return freq_override_hz
        try: configured = int(env.get(HW_FREQ_ENV, ""))
        except (TypeError, ValueError): configured = 0
        if configured > 0: return configured
        primary = platform.metric_frequency_hz
        return min(primary, max(platform.metric_frequency_secondary_hz, primary // len(target)))

    def available(self, mode, platform):
        found = _find_rocprof()
        if not found:
            override = os.environ.get(ROCPROF_ENV)
            return False, (f"{ROCPROF_ENV}={override!r} is not executable" if override else f"{ROCPROF} is not on PATH")
        if mode == HardwareMode.OFF: return True, f"{found} can trace kernel launches"
        return True, f"{found} can collect kernel traces and per-dispatch counters without root"

    def check_metric_set(self, platform):
        found = _find_rocprof()
        if not found: return {"name": platform.metric_set, "supported": None, "why": f"{ROCPROF} is not on PATH"}
        # A real read-only probe: the collector must actually list the counters this set
        # needs. An unanswerable probe is unknown, never a hardcoded True (P1).
        listed = _ask([found, "--list-avail"])
        if listed is None: return {"name": platform.metric_set, "supported": None, "why": f"{found} --list-avail did not answer"}
        available = {line.split(":", 1)[1].strip() for line in listed.splitlines() if line.strip().startswith("Counter_Name") and ":" in line}
        missing = sorted(set(PMC_COUNTERS) - available)
        if missing: return {"name": platform.metric_set, "supported": False, "why": f"{found} does not list {', '.join(missing)}"}
        return {"name": platform.metric_set, "supported": True, "why": f"{platform.name} PMCs listed by {found}"}

    def _dcs_plan(self, env, devices, output_dir, frequency):
        """One-shot DCS sampling plan, or None to fall back to per-dispatch PMCs (P0-6).

        Validates that this process holds CAP_PERFMON, that the tool can be built, that
        EVERY requested device (including `WEAVEPROF_HW_DEVICES=all`) is coverable by its real
        PCI, and that output is isolated per process/device. None means the caller must keep
        `--pmc`: there is never a no-metric hole where `--pmc` is dropped but no DCS
        environment is armed."""
        if frequency is None or output_dir is None: return None
        # Without CAP_PERFMON the service would arm and then report unusable counters, so the
        # six-counter per-dispatch fallback is the honest measurement here.
        if not _has_cap_perfmon(): return None
        library = _dcs_library()
        if library is None: return None
        cards = {c["uuid"]: c for c in (_smi_cards() or [])}
        pcis = []
        for _, uuid in devices:
            card = cards.get(_norm_uuid(uuid))
            pci = str((card or {}).get("pci") or "").strip().lower()
            if not pci: return None  # a requested device is not coverable: fall back to PMC
            pcis.append(pci)
        prior = env.get(TOOL_LIB_ENV)
        return {
            TOOL_LIB_ENV: f"{prior}:{library}" if prior else str(library),
            "WP_DCS_OUT_DIR": str(output_dir),
            "WP_DCS_PCI": ",".join(pcis),
            "WP_DCS_INTERVAL_US": str(max(1, 1_000_000 // frequency)),
            "WP_DCS_RETRY_INTERVAL_US": str(DCS_RETRY_US),
            "WP_DCS_MAX_ROWS": str(DCS_MAX_ROWS),
            "WP_DCS_COUNTERS": ",".join(PMC_COUNTERS),
        }

    def capture_plan(self, mode, trace_only, env, raw_dir, platform, devices=(), freq_override_hz=None, output_dir=None):
        """The one immutable collection decision (P0-4): `_dcs_plan` is called ONCE, and
        both halves — the command's `--pmc` choice and the tool environment — are read from
        that same result, so they can never disagree about whether the tool is armed."""
        rocprof = _find_rocprof()
        if not rocprof: raise FileNotFoundError(f"{ROCPROF} is not on PATH")
        dest = output_dir if output_dir is not None else raw_dir
        frequency = None
        if mode != HardwareMode.OFF and not trace_only:
            frequency = self.effective_frequency_hz(platform, devices, env, freq_override_hz)
        dcs = self._dcs_plan(env, devices, output_dir, frequency)
        command = [rocprof, "--kernel-trace", "--mangled-kernels", "--marker-trace", "--selected-regions", "-d", str(dest), "-f", "csv"]
        # Dispatch counting and device counting cannot both own the same agent, so the
        # periodic tool replaces --pmc only when this same plan arms it in the environment.
        if mode != HardwareMode.OFF and not trace_only and dcs is None:
            command += ["--pmc", *PMC_COUNTERS]
        interval = int(dcs["WP_DCS_INTERVAL_US"]) * 1000 if dcs and "WP_DCS_INTERVAL_US" in dcs else None
        return CapturePlan(
            tuple(command) + ("--",), dict(dcs or {}), tuple(devices), mode, frequency,
            str(dest), configured_interval_ns=interval,
        )

    def collector_command(self, mode, trace_only, env, raw_dir, platform, devices=(), freq_override_hz=None, output_dir=None):
        return list(self.capture_plan(mode, trace_only, env, raw_dir, platform, devices, freq_override_hz=freq_override_hz, output_dir=output_dir).command)

    def collector_environment(self, mode, trace_only, env, raw_dir, platform, devices=(), output_dir=None, freq_override_hz=None):
        return dict(self.capture_plan(mode, trace_only, env, raw_dir, platform, devices, freq_override_hz=freq_override_hz, output_dir=output_dir).environment)

    def read(self, raw_dir, platform, visible_devices, devices=(), frequency_hz=None, output_dir=None, targets: Sequence[tuple[str, int]] = ()):
        # `targets` is accepted for signature parity with capture.read() on the PPU branch;
        # this backend selects its series from the kernel trace's own (pid, device) pairs.
        source = output_dir if output_dir is not None else raw_dir
        trace_files = sorted(source.rglob("*_kernel_trace.csv"))
        if not trace_files:
            held = sorted(str(p.relative_to(source)) for p in source.rglob("*"))[:40]
            problem = Problem(check=Check.ENVIRONMENT, what=f"the collector left no kernel trace in {source}: expected *_kernel_trace.csv; held: " + ", ".join(held), measured={"raw_dir": str(source), "held": held, "raw_dir_kept": False}, action=Action.NONE, who="user")
            raise Rejected([problem], "Check if rocprofv3 ran and whether markers were reached.")
        cards = _smi_cards() or []
        # Timing runs have no sampled devices. Even on a metrics run, "first" must not
        # hide the other visible GPUs or change their runtime ordinals.
        try: visible = self._visible_cards(cards, visible_devices)
        except ValueError: visible = []  # never infer a different order from the sampled subset
        node_counts = Counter(c.get("node") for c in cards)
        by_node = {c["node"]: c for c in visible if c.get("node") is not None and node_counts[c["node"]] == 1}
        ordinals = {c["index"]: i for i, c in enumerate(visible)}
        # The real process PID comes from the `<pid>_kernel_trace.csv` filename (the kernel
        # trace itself carries no Process_Id), never from Thread_Id (P0-2).
        rows = [(file_pid, row) for tf in trace_files for file_pid in (_trace_pid(tf),) for row in _csv_rows([tf])]
        names, index_of, keys, marked = [], {}, [], set()
        pid_device_pairs = set()  # joint (pid, physical uuid) the kernel trace really observed
        kernels = np.zeros(len(rows), KERNEL)
        dispatch_ids = np.zeros(len(rows), DISPATCH)
        for i, (file_pid, row) in enumerate(rows):
            agent = str(row.get("Agent_Id", "")).strip()
            card = _agent_card(agent, by_node)
            ordinal = ordinals[card["index"]] if card is not None else -1
            pid_raw = str(row.get("Process_Id", "")).strip()
            pid = int(pid_raw) if pid_raw.lstrip("-").isdigit() else file_pid
            if card is not None: pid_device_pairs.add((pid, _norm_uuid(card["uuid"])))
            sym = str(row.get("Kernel_Name", "")).strip()
            if sym not in index_of: index_of[sym] = len(names); names.append(sym)
            start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
            kernels[i] = (pid, ordinal, start, end, index_of[sym])
            dispatch_id, correlation_id = int(row["Dispatch_Id"]), int(row["Correlation_Id"])
            dispatch_ids[i] = (pid, ordinal, start, end, dispatch_id, correlation_id)
            key = (agent, dispatch_id, correlation_id, pid)
            keys.append((*key, start, end)); marked.add(key)
        if len(kernels):
            order = np.argsort(kernels["start"], kind="stable")
            kernels, dispatch_ids = kernels[order], dispatch_ids[order]
        counters = sorted(source.rglob("*_counter_collection.csv"))
        dcs_paths = sorted(source.rglob(DCS_GLOB))
        # Only the processes the kernel trace really holds may contribute a sampled series.
        target_pids = {pid for pid in (_trace_pid(tf) for tf in trace_files) if pid > 0}
        hardware = _dcs_merge(
            dcs_paths, platform, devices, frequency_hz, target_pids,
            target_pairs=pid_device_pairs,
        )
        if hardware is None and devices and counters:
            hardware = _hardware(list(_csv_rows(counters)), keys, marked, platform, devices, by_node, frequency_hz)
        return CaptureData("rocprofv3 kernel trace", visible_devices, kernels, tuple(names), tuple(names), hardware, 0, time.time_ns() - time.monotonic_ns(), dispatch_ids)

    def tools(self):
        found = []
        for role, name in _TOOLS:
            path = _find_rocprof() if role == "collector" else _find_tool(name, OBJDUMP if name == "llvm-objdump" else None)
            found.append(Tool(role=role, name=name, path=path, version=_version(path) if path else None))
        helper = runonce.c_compiler()
        found.append(Tool(role="c_compiler", name=Path(helper).name if helper else runonce.c_compilers()[0], path=helper, version=_version(helper) if helper else None))
        return found

    def program_version(self, program): return _version(program)

    def read_binaries(self, files):
        out = []
        for file in files:
            for meta, funcs in _hip_functions(file):
                name = str(meta.get("symbol") or meta.get("name"))
                short = str(meta.get("name") or name.removesuffix(".kd"))
                ins = funcs.get(short) or funcs.get(name) or []
                addrs, bodies = [a for a, _, _ in ins], [b for _, b, _ in ins]
                mns = [_mnemonic(b) for b in bodies]; counts = dict(Counter(mns))
                for fam, prefix in _FAMILIES.items():
                    total = sum(n for m, n in counts.items() if m.startswith(prefix))
                    if total: counts[fam] = total
                out.append(Instance(file, name, meta.get("arch"), int(meta.get("vgpr_count") or 0), int(meta.get("group_segment_fixed_size") or 0), counts, _tags(bodies), _code(bodies, addrs, mns, [raw for _, _, raw in ins], short)))
        return tuple(out)

    def power_scope(self, env=None, *, wide=False):
        """Device scope for board-power sampling: the caller's env, or every physical GPU
        when `wide` (under sudo the target process may run on a different GPU)."""
        scope = dict(env or {})
        if not wide:
            for key in (self.devices_variable, HW_DEVICES_ENV):
                if key in os.environ: scope.setdefault(key, os.environ[key])
            return scope
        scope.pop(self.devices_variable, None)
        scope[HW_DEVICES_ENV] = "all"
        return scope

    def power_sampler(self, env=None, platform=None):
        # Board power starts before the target picks a GPU. Cover every visible UUID
        # unless explicitly pinned. A wide scope has already dropped parent visibility.
        scope = dict(os.environ if env is None else env)
        if not scope.get(HW_DEVICES_ENV): scope[HW_DEVICES_ENV] = "all"
        min_ref = platform.power_min_refresh_ns if platform is not None else None
        try: devices = self.hardware_devices(scope)
        except Exception as error:  # noqa: BLE001
            return _PowerSampler({}, min_refresh_ns=min_ref, fail_why=f"discovery: {error}")
        by_uuid = {c["uuid"]: c for c in (_smi_cards() or [])}
        targets = {u: by_uuid[u] for _, u in devices if u in by_uuid}
        if len(targets) != len(devices): return _PowerSampler({}, min_refresh_ns=min_ref, fail_why="no matching hwmon card")
        return _PowerSampler(targets, min_refresh_ns=min_ref)

def _csv_rows(paths):
    for path in paths:
        with path.open(newline="", encoding="utf-8", errors="replace") as handle:
            yield from csv.DictReader(handle)

def _rates(counters, duration_ns, cu, xcc, boost, sclk_mhz=None):
    """One window's counters as the description's curves.

    GRBM accumulates over every XCC, so one CU-cycle is `grbm / xcc`. SQ_BUSY_CU_CYCLES
    accumulates over CUs and gives `sum / cu / gui`; SQ_VALU_MFMA_BUSY_CYCLES accumulates
    over the SIMDs of each CU and needs the extra SIMD_PER_CU divisor (see the burn
    measurement above). `grbm / xcc / duration` is an activity-cycle rate, NOT a clock: an
    idle window deflates it, so it is never substituted for one. The only CU clock this
    module reports is `sclk_mhz`, the SCLK sensor sampled synchronously INSIDE the window
    by the periodic tool; without it the clock is NaN (unavailable), and so is Effective
    MFMA, which scales by that clock. A snapshot read after the run is not a measurement
    of any past window and is never used.
    HBM bytes follow the vendor's own request-size expressions: a read is 128 bytes when it
    is a bubble and 64 otherwise, a write is 64."""
    nan = float("nan")
    grbm, mfma, busy = counters.get("GRBM_GUI_ACTIVE"), counters.get("SQ_VALU_MFMA_BUSY_CYCLES"), counters.get("SQ_BUSY_CU_CYCLES")
    gui = grbm / xcc if grbm is not None and xcc > 0 else None
    ok = gui is not None and gui > 0 and cu > 0 and duration_ns > 0
    tensor = mfma / cu / SIMD_PER_CU / gui * 100.0 if ok and mfma is not None else nan
    clock = sclk_mhz if sclk_mhz is not None and math.isfinite(sclk_mhz) and sclk_mhz > 0 else nan
    read, write, bubble = counters.get("TCC_EA0_RDREQ_sum"), counters.get("TCC_EA0_WRREQ_sum"), counters.get("TCC_BUBBLE_sum")
    traffic_ok = read is not None and write is not None and bubble is not None and duration_ns > 0
    traffic = bubble * 128.0 + (read - bubble) * 64.0 + write * 64.0 if traffic_ok else None
    effective = tensor * clock / boost if boost and ok and mfma is not None and clock == clock else nan
    return {
        "tensor_active_pct": tensor,
        "effective_mfma_pct": effective,
        "sm_active_pct": busy / cu / gui * 100.0 if ok and busy is not None else nan,
        "memory_bw_pct": traffic * 1e9 / duration_ns / HBM_PEAK_BPS * 100.0 if traffic_ok else nan,
        CLOCK_CURVE: clock,
    }

def _hardware(rows, dispatch_keys, marked, platform, devices, by_node, frequency_hz):
    entries = {}
    for row in rows:
        # The dispatch association key carries the process identity (P0-2): two processes
        # reusing the same (agent, dispatch, correlation) must never share counter rows.
        key = (str(row.get("Agent_Id", "")).strip(), int(row.get("Dispatch_Id", -1)), int(row.get("Correlation_Id", -1)), int(row.get("Process_Id", -1)))
        if key not in marked: continue
        entry = entries.setdefault(key, {"start": int(row.get("Start_Timestamp", 0)), "end": int(row.get("End_Timestamp", 0)), "c": {}})
        try: entry["c"][str(row.get("Counter_Name", "")).strip()] = float(row["Counter_Value"])
        except (KeyError, TypeError, ValueError): continue
    curves = tuple(c.name for c in platform.curves)
    boost = _boost_of(platform)
    cols = curves + ((CLOCK_MAX_CURVE,) if boost else ())
    # Each aggregate carries its own dispatch identity (pid, start, end, dispatch and
    # correlation id) so alignment can bind it to exactly one dispatch instead of
    # averaging whatever falls inside the window (P0-4).
    identity = [("pid", "<i8"), ("end_time", "<i8"), ("dispatch_id", "<i8"), ("correlation_id", "<i8")]
    dtype = np.dtype([("time", "<i8")] + [(n, "<f8") for n in cols] + identity)
    samples, uuids = {}, {}
    for index, uuid in devices:
        wanted, table = _norm_uuid(uuid), []
        for key in dispatch_keys:
            if (base := key[:4]) not in marked or base not in entries: continue
            card = _agent_card(key[0], by_node)
            # An agent that is not a known card is refused even when only one device was
            # requested: a single target is not evidence that an unknown agent is it.
            if card is None or card["uuid"] != wanted: continue
            entry = entries[base]
            # A per-dispatch aggregate has no synchronous frequency source, so its CU clock
            # is honestly unavailable rather than a post-hoc sensor snapshot.
            vals = _rates(entry["c"], max(0, entry["end"] - entry["start"]), platform.compute_units, XCC_PER_DEVICE, boost, None)
            extra = (float(boost),) if boost else ()
            table.append((entry["start"], *(vals.get(n, float("nan")) for n in curves), *extra, base[3], entry["end"], base[1], base[2]))
        table.sort(key=lambda r: r[0]); samples[index] = np.array(table, dtype=dtype) if table else np.zeros(0, dtype=dtype)
        uuids[index] = wanted
    missing = tuple(n for n in curves if not any(len(a) and np.isfinite(a[n]).any() for a in samples.values()))
    hz = frequency_hz if isinstance(frequency_hz, int) and frequency_hz > 0 else platform.metric_frequency_hz
    return HardwareData(f"rocprofv3 per-dispatch counters ({', '.join(PMC_COUNTERS)})", hz, samples, uuids, missing, resolution="per_dispatch")

def _hip_functions(file):
    bundler, objdump, readelf = _find_tool("clang-offload-bundler", BUNDLER), _find_tool("llvm-objdump", OBJDUMP), _find_tool("llvm-readelf", READELF)
    if not (bundler and objdump and readelf): return []
    with tempfile.TemporaryDirectory(prefix="weaveprof-hip-") as tmp:
        tmp_path, fat = Path(tmp), Path(tmp) / "fat.bin"
        done = _run([_find_tool("objcopy") or "objcopy", "--dump-section", f".hip_fatbin={fat}", str(file)])
        if not done or done.returncode != 0 or not fat.is_file(): return []
        listed = _run([bundler, "--type=o", "--list", f"--input={fat}"])
        found = []
        for number, target in enumerate([ln.strip() for ln in (listed.stdout if listed else "").splitlines() if "amdgcn" in ln]):
            arch, obj = target.rsplit("--", 1)[-1], tmp_path / f"dev-{number}.o"
            done = _run([bundler, "--type=o", "--unbundle", f"--targets={target}", f"--input={fat}", f"--output={obj}"])
            if not done or done.returncode != 0 or not obj.is_file(): continue
            notes, dis = _run([readelf, "--notes", str(obj)]), _run([objdump, "-d", f"--mcpu={arch}", str(obj)])
            if not notes or not dis or notes.returncode or dis.returncode: continue
            disasm = _disasm(dis.stdout)
            found += [(dict(meta, arch=arch), disasm) for meta in _metadata(notes.stdout)]
        return found

def _metadata(text):
    out = []
    for block in re.split(r"(?m)^\s*-\s+\.agpr_count:", text)[1:]:
        first, _, block = block.partition("\n"); meta = {"agpr_count": int(first.strip())}
        for key in ("name", "symbol"):
            if m := re.search(rf"^\s*\.{key}:\s*(\S+)", block, re.M): meta[key] = m.group(1)
        for key in ("vgpr_count", "group_segment_fixed_size"):
            if m := re.search(rf"^\s*\.{key}:\s*(\d+)", block, re.M): meta[key] = int(m.group(1))
        if meta.get("name") or meta.get("symbol"): out.append(meta)
    return out

def _disasm(text):
    funcs, current, last = {}, None, 0
    for raw in text.splitlines():
        if m := _FUNC.match(raw.strip()): current = funcs.setdefault(m.group(1), [])
        elif current is not None and raw.startswith("\t"):
            body = raw.split("//", 1)[0].strip()
            if body:
                addr_m = _ADDR.search(raw); last = int(addr_m.group(1), 16) if addr_m else last + 4
                current.append((last, body, raw))
    return funcs

def _mnemonic(text):
    token = text.split(None, 1)[0] if text.strip() else ""
    return "scratch_load" if token.startswith("scratch_load") else ("scratch_store" if token.startswith("scratch_store") else token)

def _literal(body, end, reg, depth=0):
    put = re.compile(rf"^(?:v_mov\w*|s_mov\w*)\s+{re.escape(reg)},\s*(\S+)$")
    for k in range(end - 1, max(-1, end - 2000), -1):
        m = put.match(body[k])
        if not m: continue
        src = m.group(1).strip()
        if re.fullmatch(r"-?(?:0x[0-9a-fA-F]+|\d+)", src): return int(src, 0) & 0xFFFF_FFFF
        ref = re.fullmatch(r"([sv])(\d+)", src)
        if depth < 2 and ref: return _literal(body, k, ref.group(1) + ref.group(2), depth + 1)
        return None
    return None

def _tags(body):
    tags, anchors = set(), set()
    for i, text in enumerate(body):
        if m := _STORE.search(text):
            tag = _literal(body, i, f"v{int(m.group(1)) + 2}")
            if tag is not None and 0 < (tag & ~TAG_END) < TAG_CLOSE: tags.add(tag)
        if imm := _IMM.match(text):
            value = int(imm.group(1), 0) & 0xFFFF_FFFF
            if value in (TAG_OPEN, TAG_CLOSE, TAG_CLOCK): anchors.add(value)
    return frozenset(tags | (anchors & {TAG_OPEN, TAG_CLOSE} if TAG_CLOCK in anchors else set()))

def _code(body, addrs, mns, raws, name):
    spans, base = [], (addrs[0] if addrs else 0)
    for raw, here in zip(raws, addrs, strict=True):
        if "s_cbranch" in raw or "s_branch" in raw:
            ref = re.search(r"<[^>]+>", raw)
            m = re.match(rf"<{re.escape(name)}(?:\+0x([0-9a-fA-F]+))?>", ref.group(0)) if ref else None
            if m:
                target = base + (int(m.group(1), 16) if m.group(1) else 0)
                if target <= here: spans.append((target, here))
    windows = {}
    for i, text in enumerate(body):
        m = _STORE.search(text)
        if not m: continue
        clock = next((k for k in range(i - 1, max(-1, i - 40), -1) if _CLOCK.match(body[k])), None)
        tag = _literal(body, i, f"v{int(m.group(1)) + 2}")
        if tag is not None and clock is not None:
            for k in range(clock, min(len(body), i + 2)): windows[k] = tag
    return tuple(Op(mnemonic=mn, in_loop=any(lo <= a <= hi for lo, hi in spans), probe=windows.get(i)) for i, (mn, a) in enumerate(zip(mns, addrs, strict=True)))

class _PowerSampler:
    def __init__(self, cards, *, min_refresh_ns=None, fail_why=None):
        # Every lifecycle field exists before any early return, so stop()/close() stay safe
        # even when no hwmon sensor was found (P1).
        self._thread, self._stop, self._ready = None, threading.Event(), threading.Event()
        self._began_mono_ns = self._ended_mono_ns = self._error = None
        self._truncated = False
        self.interval_s, self.why = POWER_INTERVAL_S, (f"not available: {fail_why}" if fail_why else None)
        self._min_refresh_ns, self._targets = min_refresh_ns, {}
        if self.why is None and not cards: self.why = "not available: no target GPU matched hwmon devices"
        for uuid, card in (cards.items() if self.why is None else ()):
            hw = _hwmon_path(card)
            if hw is None: self.why, self._targets = f"not available: no PCI hwmon power sensor for {uuid}", {}; return
            self._targets[uuid] = {"name": card.get("name") or "AMD GPU", "power": hw[0], "cap": hw[1], "rows": []}

    def start(self):
        if self.why is None and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="weaveprof-amd-power", daemon=True)
            self._thread.start(); self._ready.wait(timeout=2.0)

    def _run(self):
        try:
            self._began_mono_ns = time.monotonic_ns(); self._ready.set()
            while not self._stop.is_set():
                began = time.monotonic_ns()
                for target in self._targets.values():
                    if self._stop.is_set(): break
                    rows = target["rows"]
                    if len(rows) >= POWER_MAX_ROWS: self._truncated = True; continue
                    m0, u0 = time.monotonic_ns(), time.time_ns()
                    power = _read_uint(target["power"])
                    cap = _read_uint(target["cap"]) if target["cap"] is not None else None
                    m1, u1 = time.monotonic_ns(), time.time_ns()
                    rows.append(((m0 + m1) // 2, (u0 + u1) // 2, max(0, m1 - m0), 0, power if power is not None else float("nan"), cap if cap is not None else float("nan"), 1 if cap is not None else 0, 1 if power is not None else 0))
                self._stop.wait(max(0.0, self.interval_s - (time.monotonic_ns() - began) / 1e9))
        except Exception as error:  # noqa: BLE001
            self._error = error
        finally: self._ready.set()

    def stop(self):
        if self._ended_mono_ns is None: self._ended_mono_ns = time.monotonic_ns()
        self._stop.set()
        if self._thread is not None: self._thread.join(timeout=2.0); self._thread = None
        err = f"{type(self._error).__name__}: {self._error}" if self._error else None
        samples, names, sources, kinds, refresh = {}, {}, {}, {}, {}
        min_ref = self._min_refresh_ns if (self._min_refresh_ns or 0) > 0 else None
        for uuid, target in self._targets.items():
            if not target["rows"]: continue
            arr = np.array(target["rows"], dtype=POWER_DTYPE)
            if not (np.isfinite(arr["power_w"]) & (arr["power_w"] > 0)).any(): continue
            label = "power1_input" if target["power"].name == "power1_input" else "power1_average"
            # power1_average is a true average sensor, never labelled "instant" (P1).
            kind = "instant" if label == "power1_input" else "average"
            samples[uuid], names[uuid], kinds[uuid] = arr, target["name"], kind
            if min_ref is not None: refresh[uuid] = int(min_ref); sources[uuid] = f"AMD hwmon {label} (>={min_ref / 1e6:.2f} ms refresh)"
            else: sources[uuid] = f"AMD hwmon {label} (refresh period unverified)"
        if not samples:
            if self.why is None: self.why = "not available: the power sensor returned no readable samples"
            return None
        uniq = set(sources.values())
        win = (self._began_mono_ns, self._ended_mono_ns) if self._began_mono_ns is not None and self._ended_mono_ns is not None else None
        note = "board sensor readings without interpolation; curves require verified refresh period"
        if self._truncated: note += f"; truncated at POWER_MAX_ROWS={POWER_MAX_ROWS} (incomplete)"
        return PowerData(next(iter(uniq)) if len(uniq) == 1 else "AMD PCI hwmon board power", self.interval_s, samples, names, sources, kinds, refresh, capture_window_mono_ns=win, complete=(self._error is None and not self._truncated), error=err, note=note)

    def close(self):
        self._stop.set()
        if self._thread is not None: self._thread.join(timeout=2.0)
