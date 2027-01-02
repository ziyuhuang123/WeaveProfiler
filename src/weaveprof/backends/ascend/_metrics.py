"""Ascend msprof SQLite, BIU Perf, BIU Instr, QoS, HBM, and LowPower metrics reader."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from contextlib import suppress
from operator import itemgetter
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.backends.ascend import biu as ascend_biu
from weaveprof.backends.ascend._devices import _float, _ints
from weaveprof.backends.base import Platform
from weaveprof.engine.formats import artifacts, records

MAX_AIC_FREQ_HZ = 100
LEGACY_QOS_EVENTS = ("AIC_DAT_QOS",)
QOS_EVENTS_950 = ("AIC_DAT_QOS", "AIV_INS_QOS")
QOS_TABLE = "QosBwData"
BIU_INSTR_BIN_NS = 10_000  # 10 us output bins (100 kHz) for BiuInstrStatus activity curves.
BIU_INSTR_GROUPS = 6  # Fixed hardware BIU monitor groups on Ascend 950DT (3 per die).
MAX_QOS_LAG_NS = 600_000
_MAX_CLOCK_MHZ = 5000.0
_MAX_DOMAIN_DRIFT_NS = 3_600_000_000_000  # 1 hour max capture span for timestamp-domain check.
AIC_REGISTERS = (
    ("aic_mac", ("r416", "r417")), ("aic_scalar", ("r9",)), ("aic_mte2", ("rc",)),
)
AIV_REGISTERS = (
    ("aiv_vec", ("r8",)), ("aiv_scalar", ("r9",)), ("aiv_mte2", ("rc",)), ("aiv_mte3", ("rd",)),
)
TASK_TYPES = ("AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV")
_UNKNOWN_DEVICE = -1


def _host_pid(root: Path) -> int:
    info = root / "host" / "info.json"
    try:
        return int(json.loads(info.read_text(encoding="utf-8")).get("pid", 0))
    except (OSError, ValueError, TypeError):
        return 0


def _biu_cycles(hz: int, ref_mhz: float = 1800.0) -> int:
    cyc = int(round((ref_mhz * 1e6) / max(1, int(hz))))
    return max(300, min(ascend_biu.MAX_SAFE_PERIOD_CYCLES, cyc))


def _sample_hz(platform: Platform, override: int | None) -> int:
    if platform.metric_set == "BiuPerf":
        hz = override or platform.metric_frequency_hz or 3_000_000
        return max(440_000, min(6_000_000, int(hz)))
    if platform.metric_set == "BiuInstr":
        return int(1e9 // BIU_INSTR_BIN_NS)
    hz = override or platform.metric_frequency_hz or MAX_AIC_FREQ_HZ
    return max(1, min(MAX_AIC_FREQ_HZ, int(hz)))


def _ordinal_of(dev_id: int, visible_devices: str | None) -> int:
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
    return json.loads(files[-1].read_text(encoding="utf-8"))


def _session_start_ns(root: Path) -> int:
    starts = []
    for dev_dir in sorted(root.glob("device_*")):
        try:
            starts.append(int(_start_info(dev_dir)["collectionTimeBegin"]) * 1000)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return min(starts) if starts else time.time_ns()


def _unix_offset_ns(dev_dir: Path) -> int:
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
    if rows:
        return [(str(n), int(s), int(e)) for n, _tid, s, e in rows]
    t_rows = _query(
        dev_dir / "sqlite" / "ascend_task.db",
        "select host_task_type, task_id, min(start_time), max(start_time + duration) "
        "from AscendTask where duration > 0 and device_task_type in "
        f"({types}) group by host_task_type, task_id order by min(start_time)",
    )
    return [(str(n), int(s), int(e)) for n, _tid, s, e in t_rows]


def _boost_mhz(dev_dir: Path) -> float:
    for file in sorted(dev_dir.glob("info.json*")):
        if file.name.endswith(".done"):
            continue
        with suppress(OSError, ValueError):
            for dev in json.loads(file.read_text(encoding="utf-8")).get("DeviceInfo", []):
                freq = _float(str(dev.get("aic_frequency", "")))
                if freq > 0:
                    return freq
    return float("nan")


def _pipe_samples(
    db: Path, registers: Sequence[tuple[str, tuple[str, ...]]], lo: int, hi: int, tick: int
) -> list[tuple[float, dict]]:
    if not db.is_file():
        return []
    span = "where timestamp between ? and ?"
    tables = [reg for _name, regs in registers for reg in regs]
    slot = {reg: i + 1 for i, reg in enumerate(tables)}
    cells: dict[tuple[int, int], list[float]] = {}
    for ts, core, v in _query(
        db, f"select timestamp, coreid, pmucount from task_cyc {span}", (lo, hi)
    ):
        cells[(ts, core)] = [float(v)] + [float("nan")] * len(tables)
    for reg in tables:
        for ts, core, v in _query(
            db, f"select timestamp, coreid, pmucount from {reg} {span}", (lo, hi)
        ):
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
    rates: dict[int, list[float]] = {}
    if intervals:
        typical = float(np.median([dt for _b, dt, _c in intervals]))
        for b, dt, cyc in intervals:
            if 0 < dt <= 1.5 * typical:
                rates.setdefault(b, []).append(cyc / dt * 1000.0)
    out = []
    for b, g in groups.items():
        vals = {
            name: (
                sum(g["regs"][slot[reg] - 1] for reg in regs) / g["cyc"]
                if all(g["seen"][slot[reg] - 1] for reg in regs)
                else float("nan")
            )
            for name, regs in registers
        }
        vals["aicore_mhz"] = float(np.mean(rates[b])) if b in rates else float("nan")
        out.append((g["ts"] / g["n"], vals))
    return sorted(out)


def _qos_column_info(
    dev_dir: Path, *, events_order: Sequence[str] = LEGACY_QOS_EVENTS
) -> tuple[str, str] | None:
    sample, db = dev_dir / "sample.json", dev_dir / "sqlite" / "qos.db"
    if not sample.is_file() or not db.is_file():
        return None
    try:
        events = json.loads(sample.read_text(encoding="utf-8")).get("qosEvents")
    except (OSError, ValueError):
        return None
    if not isinstance(events, str):
        return None
    names = {row[1] for row in _query(db, f"pragma table_info({QOS_TABLE})")}
    parsed: list[tuple[int, str]] = []
    for position, item in enumerate(events.split(",")):
        key, sep, name = item.strip().partition(":")
        if not sep:
            continue
        idx = int(key) if key.strip().isdigit() else position
        parsed.append((idx, name.strip()))
    for wanted in events_order:
        for idx, name in parsed:
            if name == wanted:
                col = f"bw{idx + 1}"
                if col in names:
                    return col, wanted
    return None


def _qos_column(dev_dir: Path) -> str | None:
    info = _qos_column_info(dev_dir)
    return info[0] if info is not None else None


def _query_qos_series(
    dev_dir: Path, column: str, q_lo: int, q_hi: int, *, multi_die: bool = False
) -> list[tuple[int, float]]:
    """Read QoS bandwidth (MB/s), verifying unique die_id rows when summing across dies."""
    db = dev_dir / "sqlite" / "qos.db"
    if not multi_die:
        rows = _query(
            db,
            f"select timestamp, {column} from {QOS_TABLE} "
            "where timestamp between ? and ? order by timestamp",
            (q_lo, q_hi),
        )
        return [(int(ts), float(v)) for ts, v in rows if ts is not None and v is not None]
    cols = {r[1] for r in _query(db, f"pragma table_info({QOS_TABLE})")}
    if "die_id" not in cols:
        return []  # Multi-die QoS requires die_id column.
    rows = _query(
        db,
        f"select timestamp, die_id, {column} from {QOS_TABLE} "
        "where timestamp between ? and ? order by timestamp, die_id",
        (q_lo, q_hi),
    )
    by_ts: dict[int, dict[int, float]] = {}
    for ts, die, v in rows:
        if ts is None or die is None or v is None:
            continue
        bucket = by_ts.setdefault(int(ts), {})
        if int(die) in bucket:
            return []  # Refuse ambiguous duplicate die_id rows at the same timestamp.
        bucket[int(die)] = float(v)
    return [(ts, sum(dies.values())) for ts, dies in sorted(by_ts.items()) if dies.keys() == {0, 1}]


def _qos_expected_period_ns(dev_dir: Path, *, default_hz: int = 10_000) -> int:
    """Return configured QoS sampling period (ns) from sample.json or the platform default."""
    sample = dev_dir / "sample.json"
    with suppress(OSError, ValueError):
        raw = json.loads(sample.read_text(encoding="utf-8"))
        for key in ("sysHardwareMemFreq", "hw_mem_freq", "qos_freq", "qosFrequency"):
            val = raw.get(key)
            if isinstance(val, (int, float)) and val > 0:
                return max(1, int(round(1e9 / float(val))))
    return max(1, int(round(1e9 / max(1, default_hz))))


def _calibrate_qos_lag_ns(
    dev_dir: Path, column: str, tasks: Sequence[tuple[str, int, int]] = (), *,
    multi_die: bool = False,
) -> int:
    """Estimate STARS QoS sliding-window lag from a verified descending edge after task end."""
    if not tasks:
        return 0
    end_ns = max(e for _n, _s, e in tasks)
    vals = _query_qos_series(
        dev_dir, column, end_ns - 200_000, end_ns + 900_000, multi_die=multi_die
    )
    if len(vals) < 4:
        return 0
    peak = max(v for _ts, v in vals)
    if peak <= 0:
        return 0
    thresh = 0.5 * peak
    diffs = np.diff([ts for ts, _v in vals])
    pos = diffs[diffs > 0]
    if not len(pos):
        return 0
    period = min(float(np.median(pos)), float(_qos_expected_period_ns(dev_dir)))
    max_step = int(round(period * 1.5))
    crossings: list[int] = []
    active_run = 0
    for i, (ts, v) in enumerate(vals):
        if i > 0 and (ts - vals[i - 1][0]) > max_step:
            active_run = 0
        if v >= thresh:
            active_run += 1
            continue
        prev_ok = i > 0 and ts > end_ns and (ts - vals[i - 1][0]) <= max_step
        next_ok = (
            i + 1 < len(vals)
            and vals[i + 1][1] < thresh
            and (vals[i + 1][0] - ts) <= max_step
        )
        if active_run >= 2 and prev_ok and next_ok and vals[i - active_run][0] <= end_ns:
            lag = int(((vals[i - 1][0] + ts) // 2) - end_ns)
            if 0 <= lag <= MAX_QOS_LAG_NS:
                crossings.append(lag)
        active_run = 0
    return crossings[0] if len(crossings) == 1 else 0


def _qos_samples(
    dev_dir: Path, lo: int, hi: int, column: str, *, lag_ns: int = 0, multi_die: bool = False
) -> list[tuple[float, dict]]:
    vals = _query_qos_series(
        dev_dir, column, lo + lag_ns, hi + lag_ns, multi_die=multi_die
    )
    return [(float(ts - lag_ns), {"memory_bw_gbps": value / 1000.0}) for ts, value in vals]


def _hbm_samples(
    dev_dir: Path, lo: int, hi: int, *, prefer_epoch: bool = False
) -> tuple[list[tuple[float, dict]], str | None]:
    clocks = (
        [] if prefer_epoch
        else _query(dev_dir / "sqlite" / "time.db", "select dev_mon, host_mon from Time")
    )
    if clocks:
        shift = int(clocks[0][1] - clocks[0][0])
        q_lo, q_hi = lo - shift, hi - shift
        add_shift = shift
    else:
        bounds = _query(dev_dir / "sqlite" / "hbm.db", "select min(timestamp) from HBMbwData")
        if not bounds or bounds[0][0] is None:
            return [], "no device/host clock mapping table"
        hmin = float(bounds[0][0])
        try:
            info = _start_info(dev_dir)
            begin_ns = int(info["collectionTimeBegin"]) * 1000
            mono_ns = int(info["clockMonotonicRaw"])
        except (OSError, ValueError, KeyError, TypeError):
            return [], "no device/host clock mapping table"
        # Fail closed unless HBM timestamps are verified in the Unix-epoch ns domain.
        hbm_ok = abs(hmin - begin_ns) <= _MAX_DOMAIN_DRIFT_NS
        mono_ok = abs(lo - mono_ns) <= _MAX_DOMAIN_DRIFT_NS
        if hbm_ok and mono_ok:
            unix_off = begin_ns - mono_ns
            q_lo, q_hi = lo + unix_off, hi + unix_off
            add_shift = -unix_off
        else:
            return [], "unverified HBM timestamp domain (missing time.db)"
    rows = _query(
        dev_dir / "sqlite" / "hbm.db",
        "select timestamp, bandwidth, event_type from HBMbwData where timestamp between ? and ?",
        (q_lo, q_hi),
    )
    groups: dict[int, list[float]] = {}
    for ts, bw, event in rows:
        g = groups.setdefault(int(ts) + add_shift, [0.0, 0.0])
        g[0 if event == "read" else 1] += float(bw) / 1000.0
    return sorted((float(ts), {"memory_bw_gbps": g[0] + g[1]}) for ts, g in groups.items()), None


def _lowpower_clock_samples(dev_dir: Path, lo: int, hi: int) -> list[tuple[float, dict]]:
    """Read real AI Core clock (MHz) from lowpower.db with schema, domain, and unit validation."""
    db = dev_dir / "sqlite" / "lowpower.db"
    cols = {r[1] for r in _query(db, "pragma table_info(LowPower)")}
    if not {"timestamp", "die_id", "data7_hard"} <= cols:
        return []
    try:
        mono0 = int(_start_info(dev_dir)["clockMonotonicRaw"])
    except (OSError, ValueError, KeyError, TypeError):
        return []
    rows = _query(
        db,
        "select timestamp, data7_hard from LowPower "
        "where die_id = 0 and timestamp between ? and ? order by timestamp",
        (lo, hi),
    )
    out: list[tuple[float, dict]] = []
    for ts, mhz in rows:
        if ts is None or mhz is None:
            continue
        ts_f, mhz_f = float(ts), float(mhz)
        if abs(ts_f - mono0) > _MAX_DOMAIN_DRIFT_NS:
            return []
        if 100.0 <= mhz_f <= _MAX_CLOCK_MHZ:
            out.append((ts_f, {"aicore_mhz": mhz_f}))
    return out


def _hwts_freq_hz(dev_dir: Path) -> float | None:
    """Read verified positive hwts_frequency (Hz) from info.json*; return None if absent."""
    for file in sorted(dev_dir.glob("info.json*")):
        if file.name.endswith(".done"):
            continue
        with suppress(OSError, ValueError):
            for dev in json.loads(file.read_text(encoding="utf-8")).get("DeviceInfo", []):
                rf = _float(str(dev.get("hwts_frequency", "")))
                if rf > 0:
                    return rf * 1e6 if rf < 1e5 else rf
    return None


def _biu_instr_clock_anchor(dev_dir: Path) -> tuple[float, float] | None:
    """Return independently synchronized `(dev_cntvct, host_mon_ns)` for BiuInstrStatus."""
    anchor = _biu_clock_anchor(dev_dir)
    if anchor is not None:
        return float(anchor[0]), float(anchor[1])
    dev_starts = [p for p in sorted(dev_dir.glob("dev_start.log*")) if not p.name.endswith(".done")]
    host_starts = [
        p for p in sorted(dev_dir.glob("host_start.log*")) if not p.name.endswith(".done")
    ]
    if not dev_starts or not host_starts or dev_starts[-1].suffix != host_starts[-1].suffix:
        return None
    m_dev = re.search(r"cntvct:\s*(\d+)", dev_starts[-1].read_text(errors="replace"))
    m_host = re.search(
        r"clock_monotonic_raw:\s*(\d+)", host_starts[-1].read_text(errors="replace")
    )
    if not m_dev or not m_host:
        return None
    return float(m_dev.group(1)), float(m_host.group(1))


def _union_intervals(spans: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _audit_biu_instr_window(
    start: int, end: int,
    cube_by_grp: dict[int, list[tuple[float, float]]],
    aiv_by_grp: dict[int, list[tuple[float, float]]],
    expected_groups: int,
) -> str | None:
    """Fail-closed per-dispatch BIU Instr completeness and truncation check."""
    dur = float(max(1, end - start))
    s0, e0 = float(start), float(end)
    clip = lambda m: {  # noqa: E731
        g: c for g, sp in m.items()
        if (c := [(max(s0, s), min(e0, e)) for s, e in sp if e > start and s < end])
    }
    win_cube, win_aiv = clip(cube_by_grp), clip(aiv_by_grp)
    if not win_cube and not win_aiv:
        return "empty BiuInstrStatus dispatch window"
    max_all = max(e for sp in (*win_cube.values(), *win_aiv.values()) for _, e in sp)
    if dur >= 100_000.0 and end - max_all > max(50_000.0, 0.20 * dur):
        return f"BIU Instr stream truncated {(end - max_all) / 1000.0:.1f} us before dispatch end"
    if expected_groups > 0 and set(win_cube) != set(range(expected_groups)):
        return f"invalid BIU Instr CUBE groups: {sorted(win_cube)} (need 0..{expected_groups - 1})"
    if win_cube:
        grp_ends = {gid: max(e for _, e in sp) for gid, sp in win_cube.items()}
        latest_cube = max(grp_ends.values())
        cut_m = max(50_000.0, 0.15 * dur)
        for gid, ge in sorted(grp_ends.items()):
            if latest_cube - ge > cut_m:
                busy = sum(
                    max(0.0, min(e, ge) - max(s, ge - BIU_INSTR_BIN_NS)) for s, e in win_cube[gid]
                )
                if busy / BIU_INSTR_BIN_NS > 0.25:
                    dt_us = (latest_cube - ge) / 1000.0
                    return f"BIU Instr CUBE group {gid} truncated {dt_us:.1f} us early"
        if win_aiv:
            latest_aiv = max(e for sp in win_aiv.values() for _, e in sp)
            if latest_aiv - latest_cube > cut_m:
                busy = sum(
                    max(0.0, min(e, latest_cube) - max(s, latest_cube - BIU_INSTR_BIN_NS))
                    for sp in win_cube.values() for s, e in sp
                )
                if busy / (BIU_INSTR_BIN_NS * len(win_cube)) > 0.25:
                    return (
                        f"BIU Instr CUBE ring buffer truncated "
                        f"{(latest_aiv - latest_cube) / 1000.0:.1f} us before active AIV end"
                    )
    return None


def _read_biu_instr_db(
    dev_dir: Path, lo: int, hi: int, tasks: Sequence[tuple[str, int, int]],
    *, expected_groups: int = BIU_INSTR_GROUPS,
) -> tuple[list[tuple[float, dict]], str | None, int, list[tuple[int, int, str | None]]]:
    """Decode BiuInstrStatus using independent clock anchors and fail-closed per-dispatch checks."""
    bpath = dev_dir / "sqlite" / "biu_perf.db"
    if not bpath.is_file():
        return [], "missing biu_perf.db", 0, []
    hwts_hz = _hwts_freq_hz(dev_dir)
    if hwts_hz is None or hwts_hz <= 0:
        return [], "missing or invalid hwts_frequency in info.json", 0, []
    anchor = _biu_instr_clock_anchor(dev_dir)
    if anchor is None:
        return [], "unverified BIU clock alignment (missing time.db or host/dev start logs)", 0, []
    cnt0, mono0 = anchor
    scale_ns = 1e9 / hwts_hz
    margin_ticks = 50_000.0 / scale_ns
    c_lo = cnt0 + (lo - mono0) / scale_ns - margin_ticks
    c_hi = cnt0 + (hi - mono0) / scale_ns + margin_ticks
    rows = _query(
        bpath,
        "select group_id, core_type, instruction, timestamp, duration from BiuInstrStatus "
        "where timestamp <= ? and (timestamp + duration) >= ?",
        (c_hi, c_lo),
    )
    if not rows:
        return [], "empty BiuInstrStatus window", 0, []

    cube_raw: dict[int, list[tuple[float, float]]] = {}
    aiv_raw: dict[int, list[tuple[float, float]]] = {}
    for gid, ctype, instr, ts, dur in rows:
        ct = str(ctype).lower()
        ins = str(instr).upper()
        s_ns = mono0 + (float(ts) - cnt0) * scale_ns
        e_ns = s_ns + float(dur) * scale_ns
        if e_ns <= lo or s_ns >= hi or e_ns <= s_ns:
            continue
        if ct == "aic" and ins == "CUBE":
            cube_raw.setdefault(int(gid), []).append((s_ns, e_ns))
        elif ct in ("aiv0", "aiv1") and ins in ("MTE3", "VEC", "MTE2"):
            aiv_raw.setdefault(int(gid), []).append((s_ns, e_ns))

    cube_by_grp = {g: _union_intervals(sp) for g, sp in cube_raw.items()}
    aiv_by_grp = {g: _union_intervals(sp) for g, sp in aiv_raw.items()}
    if not cube_by_grp:
        return [], "no AIC CUBE records in BiuInstrStatus", 0, []

    ordered_tasks = sorted(tasks, key=itemgetter(1))
    for i in range(1, len(ordered_tasks)):
        if ordered_tasks[i][1] < ordered_tasks[i - 1][2]:
            return [], "overlapping dispatch windows cannot be attributed in BiuInstrStatus", 0, []
    checks = [
        (s, e, _audit_biu_instr_window(s, e, cube_by_grp, aiv_by_grp, expected_groups))
        for _n, s, e in ordered_tasks
    ]
    # Bin independently per [start, end) dispatch so sibling launches cannot contaminate bins.
    out: list[tuple[float, dict]] = []
    for _n, d_lo, d_hi in ordered_tasks:
        span_ns = max(1, d_hi - d_lo)
        n_bins = max(1, int(math.ceil(span_ns / BIU_INSTR_BIN_NS)))
        cube_bins = np.zeros(n_bins, dtype=np.float64)
        active_grps = 0
        for spans in cube_by_grp.values():
            hit = False
            for s_ns, e_ns in spans:
                cs, ce = max(float(d_lo), s_ns), min(float(d_hi), e_ns)
                if ce <= cs:
                    continue
                hit = True
                b0 = max(0, int((cs - d_lo) // BIU_INSTR_BIN_NS))
                b1 = min(n_bins - 1, int((ce - d_lo - 1e-9) // BIU_INSTR_BIN_NS))
                for b in range(b0, b1 + 1):
                    lo_b = float(d_lo + b * BIU_INSTR_BIN_NS)
                    end_b = min(float(d_hi), lo_b + BIU_INSTR_BIN_NS)
                    ov = min(ce, end_b) - max(cs, lo_b)
                    if ov > 0 and end_b > lo_b:
                        cube_bins[b] += ov / (end_b - lo_b)
            if hit:
                active_grps += 1
        denom = float(expected_groups if expected_groups > 0 else max(1, active_grps))
        for b in range(n_bins):
            lo_b = float(d_lo + b * BIU_INSTR_BIN_NS)
            end_b = min(float(d_hi), lo_b + BIU_INSTR_BIN_NS)
            out.append(((lo_b + end_b) * 0.5, {"aic_mac": min(1.0, float(cube_bins[b] / denom))}))
    return out, None, len(cube_by_grp), checks


def _rate_hz(rows: Sequence[tuple[float, dict]]) -> int | None:
    times = sorted({t for t, _v in rows})
    if len(times) < 2:
        return None
    period = float(np.median(np.diff(times)))
    return int(round(1e9 / period)) if period > 0 else None


def _bandwidth_samples(
    dev_dir: Path, lo: int, hi: int, *,
    platform: Platform | None = None,
    tasks: Sequence[tuple[str, int, int]] = (),
) -> tuple[list[tuple[float, dict]], str]:
    is_biu_instr = platform is not None and platform.metric_set == "BiuInstr"
    order = QOS_EVENTS_950 if is_biu_instr else LEGACY_QOS_EVENTS
    info = _qos_column_info(dev_dir, events_order=order)
    if info is not None:
        column, event_name = info
        lag_ns = (
            _calibrate_qos_lag_ns(dev_dir, column, tasks, multi_die=True)
            if is_biu_instr else 0
        )
        rows = _qos_samples(dev_dir, lo, hi, column, lag_ns=lag_ns, multi_die=is_biu_instr)
        if any(v["memory_bw_gbps"] > 0 for _t, v in rows):
            rate = _rate_hz(rows)
            lag_s = f", lag -{lag_ns / 1000.0:.1f}us" if lag_ns > 0 else ""
            detail = f"({column}{lag_s})"
            base = f"{event_name} {rate} Hz {detail}" if rate else f"{event_name} {detail}"
            return rows, base
    rows, refused = _hbm_samples(dev_dir, lo, hi, prefer_epoch=is_biu_instr)
    why = "no QoS event/column" if info is None else "QoS samples all zero"
    if refused is not None:
        return [], f"HBM read+write not collected ({why}; {refused})"
    rate = _rate_hz(rows)
    return rows, f"HBM read+write {rate} Hz ({why})" if rate else f"HBM read+write ({why})"


def _pack_merged_rows(
    merged: dict[int, dict[str, list[float]]],
    platform: Platform,
    boost: float,
    offset: int,
    session_ns: int,
    dtype: np.dtype,
) -> np.ndarray:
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
    return np.array(rows, dtype=dtype)


def _metric_rows_pmu(
    dev_dir: Path, platform: Platform, hz: int, offset: int,
    tasks: Sequence[tuple[str, int, int]], session_ns: int,
) -> tuple[np.ndarray, str, int | None, bool]:
    dtype = np.dtype([("time", "<i8")] + [(c.name, "<f8") for c in platform.curves])
    if not tasks:
        return np.zeros(0, dtype=dtype), "no dispatch in the traced range", None, False
    lo, hi = min(s for _n, s, _e in tasks), max(e for _n, _s, e in tasks)
    tick = max(1, int(1e9 / hz))
    aic = _pipe_samples(dev_dir / "sqlite" / "aicore.db", AIC_REGISTERS, lo, hi, tick)
    aiv = _pipe_samples(dev_dir / "sqlite" / "ai_vector_core.db", AIV_REGISTERS, lo, hi, tick)
    bandwidth, label = _bandwidth_samples(dev_dir, lo, hi)
    boost = _boost_mhz(dev_dir)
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
    pmu_rates = [r for r in (_rate_hz(aic), _rate_hz(aiv)) if r]
    return (
        _pack_merged_rows(merged, platform, boost, offset, session_ns, dtype),
        label, max(pmu_rates) if pmu_rates else None, False,
    )


def _biu_clock_anchor(dev_dir: Path) -> tuple[int, int] | None:
    rows = _query(dev_dir / "sqlite" / "time.db", "select dev_cntvct, host_mon from Time")
    if rows and rows[0][0] and rows[0][1]:
        return int(rows[0][0]), int(rows[0][1])
    return None


def _recorded_origin(run: Path, pid: int) -> tuple[int, bool] | None:
    """Get the first entry tick and MIX flag from this process's single-device recorder."""
    proc = run / f"process-{pid}"
    path = proc / artifacts.RECORDS
    if pid <= 0 or proc.is_symlink() or path.is_symlink() or not path.is_file():
        return None
    trailer = records.buffer_bytes(0, 0)
    with suppress(OSError, ValueError):
        raw = np.memmap(path, dtype=np.uint8, mode="r")
        if len(raw) <= trailer:
            return None
        dims = np.frombuffer(raw, "<u4", count=6, offset=len(raw) - trailer)
        segments = math.prod(map(int, dims))  # one lane per segment on Ascend
        slots = (len(raw) - trailer) // (max(1, segments) * records.RECORD.itemsize)
        log2 = slots.bit_length() - 1
        if log2 < 2 or records.buffer_bytes(log2, segments) != len(raw):
            return None
        buf = records.split(raw, log2, segments)
        live = buf.state == records.STATE_CLOSED
        if buf.mixed_launch or not live.any() or (buf.state[~live] != 0).any():
            return None
        entry, clock = buf.records[live, 1], buf.records[live, 2]
        if (
            np.all(entry["tag"] == records.TAG_OPEN)
            and np.all(clock["tag"] == records.TAG_CLOCK)
            and np.all(clock["clock"] > 0)
            and np.all(entry["clock"] == clock["clock"] * ascend_biu.CNTVCT_TICK_NS)
        ):
            return int(clock["clock"].min()), buf.block[0] > 1
    return None


def _biu_launch_error(
    biu: dict, platform: Platform, mixed: bool, start: int, end: int,
    coverage: dict, error: str | None,
) -> str | None:
    """Validate one candidate without certifying or rejecting any sibling launch."""
    if mixed and not error:
        for group in platform.unit_groups:
            seen = coverage.get(group.name, {}).get("sampled", 0)
            if seen != group.count:
                error = f"missing MIX streams: {seen}/{group.count} {group.name}"
                break
    if error:
        kind = "invalid" if "all-zero" in error else "overflowed/truncated"
        return f"BIU Perf {kind} recorded launch: {error}"
    # Also check the actual binned series in each active family. A short
    # dispatch may have too few raw intervals for a percentage check.
    duration = max(0, end - start)
    period_ns = max(1.0, 1e9 / max(int(biu["nominal_hz"]), 1))
    for rows in (biu["aic_rows"], biu["aiv_rows"]):
        if not rows:
            continue
        first = bisect_left(rows, start, key=itemgetter(0))
        stop = bisect_right(rows, end, key=itemgetter(0))
        if first == stop or (
            duration >= 10.0 * period_ns and rows[stop - 1][0] - rows[first][0] < 0.70 * duration
        ):
            cycles = biu["period_cycles"]
            return f"BIU Perf buffer overflowed/truncated recorded launch at {cycles} cyc"
    return None


def read_metric_rows(
    dev_dir: Path, platform: Platform, hz: int, offset: int,
    tasks: Sequence[tuple[str, int, int]], session_ns: int,
    *, recorded_origin: tuple[int, bool] | None = None,
    window_quality: list[tuple[int, int, str | None]] | None = None,
) -> tuple[np.ndarray, str, int | None, bool]:
    """Decode BIU or fall back to PMU/QoS/HBM. Defer multi-task checks to the launch resolver."""
    dtype = np.dtype([("time", "<i8")] + [(c.name, "<f8") for c in platform.curves])
    if not tasks:
        return np.zeros(0, dtype=dtype), "no dispatch in the traced range", None, False
    if platform.metric_set == "BiuInstr":
        lo, hi = min(s for _n, s, _e in tasks), max(e for _n, _s, e in tasks)
        boost = _boost_mhz(dev_dir)
        cube_rows, err, n_groups, checks = _read_biu_instr_db(dev_dir, lo, hi, tasks)
        if err is None and checks:
            if window_quality is not None and len(tasks) > 1:
                window_quality.extend(checks)
            elif reason := next((e for _, _, e in checks if e), None):
                err = reason
        if err is not None:
            arr, lbl, rate, _ = _metric_rows_pmu(dev_dir, platform, hz, offset, tasks, session_ns)
            return arr, f"{lbl} ({err})", rate, False
        bandwidth, bw_label = _bandwidth_samples(dev_dir, lo, hi, platform=platform, tasks=tasks)
        clocks = _lowpower_clock_samples(dev_dir, lo, hi)
        merged: dict[int, dict[str, list[float]]] = {}
        for ts, vals in [*cube_rows, *clocks, *bandwidth]:
            row = merged.setdefault(int(ts), {})
            for name, value in vals.items():
                row.setdefault(name, []).append(float(value))
        arr = _pack_merged_rows(merged, platform, boost, offset, session_ns, dtype)
        lbl = f"BIU Instr ({n_groups}/{BIU_INSTR_GROUPS} groups, 10 us bins); {bw_label}"
        return arr, lbl, int(1e9 // BIU_INSTR_BIN_NS), True
    anchor = _biu_clock_anchor(dev_dir) if ascend_biu.has_biu_data(dev_dir) else None
    if anchor is None:
        return _metric_rows_pmu(dev_dir, platform, hz, offset, tasks, session_ns)
    lo, hi = min(s for _n, s, _e in tasks), max(e for _n, _s, e in tasks)
    boost = _boost_mhz(dev_dir)
    ref_mhz = boost if math.isfinite(boost) and boost > 0 else 1800.0
    tick, mixed = recorded_origin or (None, False)
    biu = ascend_biu.read_biu_perf(
        dev_dir, anchor[0], anchor[1], lo, hi, ref_mhz=ref_mhz,
        task_windows=[(s, e) for _n, s, e in tasks], recorded_tick=tick,
    )
    if biu:
        audits = biu.get("window_coverage") or [
            (s, e, biu.get("coverage", {}), biu.get("coverage_error")) for _, s, e in tasks
        ]
        checks = [
            (s, e, _biu_launch_error(biu, platform, mixed, s, e, coverage, error))
            for s, e, coverage, error in audits
        ]
        if window_quality is not None and len(tasks) > 1 and biu.get("window_coverage"):
            window_quality.extend(checks)
        elif reason := next((err for _, _, err in checks if err), None):
            arr, lbl, rate, _ = _metric_rows_pmu(dev_dir, platform, hz, offset, tasks, session_ns)
            return arr, f"{lbl} ({reason})", rate, False
    if biu is None or (not biu["aic_rows"] and not biu["aiv_rows"]):
        arr, lbl, rate, _ = _metric_rows_pmu(dev_dir, platform, hz, offset, tasks, session_ns)
        return arr, f"{lbl} (BIU Perf had no unambiguous recorded-launch samples)", rate, False
    bandwidth, bw_label = _bandwidth_samples(dev_dir, lo, hi)
    merged: dict[int, dict[str, list[float]]] = {}
    for ts, vals in [*biu["aic_rows"], *biu["aiv_rows"], *biu["clock_rows"], *bandwidth]:
        row = merged.setdefault(int(ts), {})
        for name, value in vals.items():
            row.setdefault(name, []).append(float(value))
    arr = _pack_merged_rows(merged, platform, boost, offset, session_ns, dtype)
    origin = "; shared CNTVCT" if tick is not None else ""
    if len(tasks) > 1:
        lbl = f"BIU Perf {biu['period_cycles']} cyc (per-launch coverage{origin}); {bw_label}"
        return arr, lbl, int(biu["nominal_hz"]), True
    cov_parts: list[str] = []
    for fam, cov_k, seen_k in (
        ("AIC", "aic_cores_covered", "aic_streams_seen"),
        ("AIV", "aiv_cores_covered", "aiv_streams_seen"),
    ):
        cov_n = int(biu.get(cov_k, 0))
        seen_n = int(biu.get(seen_k, cov_n))
        if cov_n or seen_n:
            cov_parts.append(f"{cov_n}/{seen_n} {fam}" if seen_n != cov_n else f"{cov_n} {fam}")
    cov = ", ".join(cov_parts) or "0 cores"
    quality = ", ".join(
        f"{name} min {item['min_valid_pct']:.2f}%" for name, item in biu.get("coverage", {}).items()
    )
    if quality:
        quality = f"; {quality}, {biu['dropped_intervals']} discarded intervals"
    lbl = f"BIU Perf {biu['period_cycles']} cyc ({cov}{origin}{quality}); {bw_label}"
    return arr, lbl, int(biu["nominal_hz"]), True
