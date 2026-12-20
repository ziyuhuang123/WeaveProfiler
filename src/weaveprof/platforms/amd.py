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
from pathlib import Path

import numpy as np

from weaveprof import runonce
from weaveprof.formats import paths
from weaveprof.model import HardwareData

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
DCS_SOURCE = Path(runonce.__file__).with_name("wp_rocm_dcs.cpp")
DCS_INTERVAL_US, DCS_MAX_ROWS, DCS_BUILD_TIMEOUT_S = 50, 200_000, 300
DCS_GLOB, DCS_RETRY_US = "dcs_*.csv", 200
TOOL_LIB_ENV, HIPCC, ROCM_ROOT = "ROCP_TOOL_LIBRARIES", "hipcc", "/opt/rocm"
HBM_PEAK_BPS, HW_DEVICES_ENV, ASK_TIMEOUT_S = 3684e9, "WEAVEPROF_HW_DEVICES", 60
HW_FREQ_ENV = "WEAVEPROF_HW_FREQ_HZ"
POWER_INTERVAL_S, POWER_MAX_ROWS = 0.0005, 30_000
VERSION, WORDS = re.compile(r"\d+(?:\.\d+)+"), re.compile(r"[^0-9A-Za-z]+")
KERNEL = np.dtype([("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")])
DISPATCH = np.dtype([("pid", "<i8"), ("start", "<i8"), ("end", "<i8"), ("dispatch_id", "<i8"), ("correlation_id", "<i8")])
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

def _device_ordinal(card, visible, devices):
    """Visible ordinal of a traced agent's card, or -1 when it cannot be uniquely attributed.

    Never falls back to ordinal 0 for an unknown agent: a dispatch that cannot be bound to
    a requested device is isolated (-1) so it is never handed another device's work."""
    if card is None: return -1
    if visible and card["index"] in visible: return visible.index(card["index"])
    hits = [j for j, (_, u) in enumerate(devices) if _norm_uuid(u) == _norm_uuid(card["uuid"])]
    return hits[0] if len(hits) == 1 else -1

def _trace_pid(path):
    """The real process PID from a rocprofv3 `<pid>_kernel_trace.csv` filename, or -1."""
    m = re.match(r"(\d+)_", Path(path).name)
    return int(m.group(1)) if m else -1

def _dcs_frequency(env, platform, freq_override_hz=None):
    for candidate in (freq_override_hz, env.get(HW_FREQ_ENV), platform.metric_frequency_hz):
        try:
            value = int(candidate)
            if value > 0: return value
        except (TypeError, ValueError): continue
    return platform.metric_frequency_hz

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
