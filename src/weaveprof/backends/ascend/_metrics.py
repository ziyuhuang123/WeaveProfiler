"""Ascend msprof SQLite + BIU Perf metrics reader (up to 6 MHz BIU, QoS, HBM & PMU)."""

from __future__ import annotations

import json
import math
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
QOS_EVENT = "AIC_DAT_QOS"
QOS_TABLE = "QosBwData"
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


def _qos_column(dev_dir: Path) -> str | None:
    sample, db = dev_dir / "sample.json", dev_dir / "sqlite" / "qos.db"
    if not sample.is_file() or not db.is_file():
        return None
    try:
        events = json.loads(sample.read_text(encoding="utf-8")).get("qosEvents")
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
    rows = _query(
        dev_dir / "sqlite" / "qos.db",
        f"select timestamp, {column} from {QOS_TABLE} where timestamp between ? and ? "
        "order by timestamp",
        (lo, hi),
    )
    return [
        (float(ts), {"memory_bw_gbps": float(value) / 1000.0})
        for ts, value in rows
        if ts is not None and value is not None
    ]


def _hbm_samples(dev_dir: Path, lo: int, hi: int) -> tuple[list[tuple[float, dict]], str | None]:
    """Merge per-channel msprof MiB/s readings into decimal GB/s on the host clock."""
    clocks = _query(dev_dir / "sqlite" / "time.db", "select dev_mon, host_mon from Time")
    if not clocks:
        return [], "no device/host clock mapping table"
    shift = int(clocks[0][1] - clocks[0][0])
    db = dev_dir / "sqlite" / "hbm.db"
    has_id = any(r[1].lower() == "hbmid" for r in _query(db, "pragma table_info(HBMbwData)"))
    channels: set[int] = set()
    if has_id:
        # A short requested interval may be missing an entire channel.
        ids = _query(db, "select distinct hbmid from HBMbwData where hbmid is not null")
        channels = {r[0] for r in ids}
    extra = ", hbmid" if has_id else ""
    rows = _query(
        db,
        f"select timestamp, bandwidth, event_type{extra} from HBMbwData "
        "where timestamp between ? and ?",
        (lo - shift, hi - shift),
    )
    groups: dict[int, dict] = {}
    bad: set[int] = set()
    for row in rows:
        try:
            ts = int(row[0]) + shift
        except (TypeError, ValueError, OverflowError):
            continue
        sample = groups.setdefault(ts, {})
        try:
            bw = float(row[1])
        except (TypeError, ValueError, OverflowError):
            bad.add(ts)
            continue
        event = row[2]
        if not math.isfinite(bw) or bw < 0 or event not in ("read", "write"):
            bad.add(ts)
            continue
        if has_id:
            channel = row[3]
            if channel not in channels:
                bad.add(ts)
                continue
            key = (channel, event)
            if key in sample and sample[key] != bw:
                bad.add(ts)
            else:
                sample[key] = bw
        else:
            # Legacy schemas do not identify channels. Equal values can be independent.
            sample[event] = sample.get(event, 0.0) + bw
    result = []
    for ts, sample in groups.items():
        if ts in bad:
            continue
        if len(sample) != (2 * len(channels) if has_id else 2):
            continue
        # 32 bytes per original counter tick / elapsed ns corroborates this scale.
        total = sum(sample.values()) * (2**20 / 1e9)
        if not math.isfinite(total):
            continue
        result.append((float(ts), {"memory_bw_gbps": total}))
    if not result:
        return [], "no complete valid HBM samples"
    return sorted(result, key=itemgetter(0)), None


def _rate_hz(rows: Sequence[tuple[float, dict]]) -> int | None:
    times = sorted({t for t, _v in rows})
    if len(times) < 2:
        return None
    period = float(np.median(np.diff(times)))
    return int(round(1e9 / period)) if period > 0 else None


def _bandwidth_samples(dev_dir: Path, lo: int, hi: int) -> tuple[list[tuple[float, dict]], str]:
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
