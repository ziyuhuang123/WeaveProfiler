"""Ascend BIU Perf (`--instr-profiling=on`) high-frequency binary decoder.

Responsible for: decoding raw `device_*/data/instr.group_<g>_{aic,aiv0,aiv1}.0.slice_<k>`
binary streams with 32-byte header resynchronization, enforcing 12-bit counter wrap and
single-interval validity guards, correcting `<200 ppm` host/device crystal drift across
long multi-launch captures, and aggregating chip-wide MHz compute utilization plus
20 kHz inferred AI Core clock (MHz).

Why direct binary decoding instead of CANN's `biu_perf.db`:
* Hardware zero-pads each kernel burst in `instr.group_<g>_aic.*` to a 256-byte DMA
  boundary, and `256 % 96 = 64 != 0`. CANN's `BiuCoreParser` chunks linearly by 96 B,
  which corrupts 2 of every 3 kernels in multi-launch captures.
* Scanning the verified 32-byte packet header (`w[1]==0, w[2]==freq, w[3]==0, w[6]==3,
  w[7]==0`) recovers 100% of all bursts in vectorized NumPy.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Hardware constants for Ascend 910B (dav-c220) BIU Perf.
CNTVCT_TICK_NS = 20  # 50 MHz system counter (exact same clock as get_sys_cnt()).
MAX_SAFE_PERIOD_CYCLES = 4095  # 12-bit busy-cycle counters.
CLOCK_WINDOW_US = 50.0  # 50 us window -> 0.04% (0.72 MHz) tick-quantization floor.
_FLUX_MASK = 0xFFFFFF  # 24-bit cumulative byte counters in FlowBean.
_CYCLE_MASK = 0xFFF  # 12-bit cumulative busy-cycle counters in CyclesBean.

_FILE_RE = re.compile(r"^instr\.group_(\d+)_(aic|aiv0|aiv1)\.\d+\.slice_(\d+)$")


@dataclass(frozen=True)
class BiuCoreTrace:
    """Validated single-interval BIU Perf series for one physical core."""

    core_type: str
    physical_id: int
    group_id: int
    host_ns: np.ndarray
    dt_ticks: np.ndarray
    seq: np.ndarray
    cube_pct: np.ndarray
    mte2_pct: np.ndarray
    mte1_pct: np.ndarray
    mte3_pct: np.ndarray
    vector_pct: np.ndarray
    scalar_pct: np.ndarray
    rd_gbps: np.ndarray | None
    wr_gbps: np.ndarray | None
    clock_times_ns: np.ndarray
    clock_mhz: np.ndarray
    total_records: int
    valid_intervals: int
    dropped_intervals: int


def _decode_cycles_vec(raw32: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorized decode of N x 32-byte CyclesBean (`ttttttttttH`)."""
    t = raw32[:, :30].reshape(-1, 10, 3).astype(np.uint64)
    lo12 = t[:, :, 0] | ((t[:, :, 1] & 0x0F) << 8)
    hi12 = (t[:, :, 1] >> 4) | (t[:, :, 2] << 4)
    f = np.empty((len(raw32), 20), dtype=np.uint64)
    f[:, 0::2] = lo12
    f[:, 1::2] = hi12
    f20 = raw32[:, 30].astype(np.uint64) | (raw32[:, 31].astype(np.uint64) << 8)
    ts = f[:, 7] | (f[:, 8] << 12) | (f[:, 14] << 24) | (f[:, 15] << 36) | (f20 << 48)
    return {
        "vector": f[:, 0], "scalar": f[:, 1], "cube": f[:, 2],
        "mte1": f[:, 3], "mte2": f[:, 4], "mte3": f[:, 5], "ts": ts,
    }


def _decode_flow_vec(raw32: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorized decode of N x 32-byte FlowBean (`HHTTTTTTQH`)."""
    b = raw32.astype(np.uint64)
    t24 = b[:, 4:22].reshape(-1, 6, 3)
    vals24 = t24[:, :, 0] | (t24[:, :, 1] << 8) | (t24[:, :, 2] << 16)
    ts = np.frombuffer(np.ascontiguousarray(raw32[:, 22:30]), dtype="<u8")
    return {"flux_rd": vals24[:, 2], "flux_wr": vals24[:, 3], "ts": ts}


def _biu_period_cycles(dev_dir: Path) -> int | None:
    """Read `instr_profiling_freq` from `sample.json`, if present and positive."""
    sample = dev_dir / "sample.json"
    if sample.is_file():
        try:
            data = json.loads(sample.read_text(encoding="utf-8"))
            raw = data.get("instr_profiling_freq") or data.get("instrProfilingFreq")
            if raw is not None and int(raw) > 0:
                return int(raw)
        except (OSError, ValueError, TypeError):
            pass
    return None


def _detect_period_from_header(blob: bytes) -> int | None:
    """Fallback: read the cycle period from the first valid 32-byte BIU packet header."""
    n32 = min(len(blob) // 32, 256)
    if n32 == 0:
        return None
    u32 = np.frombuffer(blob[: n32 * 32], dtype="<u4").reshape(n32, 8)
    cand = u32[(u32[:, 1] == 0) & (u32[:, 3] == 0) & (u32[:, 6] == 3) & (u32[:, 7] == 0)]
    if len(cand):
        val = int(cand[0, 2])
        if 300 <= val <= 30000:
            return val
    return None


def _segment_raw_bursts(
    seq_all: np.ndarray, ts_all: np.ndarray, host_all: np.ndarray
) -> list[tuple[int, int, int, int]]:
    """Segment one core's raw stream into contiguous chronological bursts `(i0, i1, s_ns, e_ns)`."""
    valid = np.flatnonzero(ts_all > 0)
    if len(valid) < 2:
        return []
    bursts: list[tuple[int, int, int, int]] = []
    start_pos = 0
    for k in range(1, len(valid)):
        p_prev, p_cur = int(valid[k - 1]), int(valid[k])
        seq_reset = int(seq_all[p_cur]) <= int(seq_all[p_prev])
        ts_gap = int(ts_all[p_cur]) > int(ts_all[p_prev]) and (
            int(ts_all[p_cur]) - int(ts_all[p_prev]) > 50_000
        )
        if seq_reset or ts_gap:
            if k - start_pos >= 2:
                i0, i1 = int(valid[start_pos]), int(valid[k - 1]) + 1
                bursts.append((i0, i1, int(host_all[i0]), int(host_all[i1 - 1])))
            start_pos = k
    if len(valid) - start_pos >= 2:
        i0, i1 = int(valid[start_pos]), int(valid[-1]) + 1
        bursts.append((i0, i1, int(host_all[i0]), int(host_all[i1 - 1])))
    return bursts


def _assign_bursts_uniquely(
    bursts: Sequence[tuple[int, int, int, int]],
    windows: Sequence[tuple[int, int]],
    host_mon: int,
) -> dict[int, tuple[int, int, int]]:
    """Assign each raw burst to at most one launch window, chronologically and unambiguously.

    Returns `{win_idx: (i0, i1, drift_ns)}` with a unique assignment for each burst.
    Drift accumulates during the (potentially very long) gap between launches.
    """
    if not bursts or not windows:
        return {}
    cands: list[tuple[int, int, int, int]] = []
    for w_i, (w_lo, w_hi) in enumerate(windows):
        lim = max(250_000, int(abs(w_lo - host_mon) * 200e-6))
        min_dur = int(0.8 * max(1, w_hi - w_lo))
        for b_i, (_i0, _i1, b_s, b_e) in enumerate(bursts):
            drift = int(w_lo) - int(b_s)
            if (b_e >= w_lo and b_s <= w_hi) or ((b_e - b_s) >= min_dur and abs(drift) <= lim):
                cands.append((abs(drift), w_i, b_i, drift))
    cands.sort(key=lambda item: (item[0], item[1], item[2]))
    burst_hits: dict[int, int] = {}
    win_hits: dict[int, int] = {}
    for _dist, w_i, b_i, _drift in cands:
        burst_hits[b_i] = burst_hits.get(b_i, 0) + 1
        win_hits[w_i] = win_hits.get(w_i, 0) + 1
    chosen: dict[int, tuple[int, int]] = {}  # w_i -> (b_i, drift)
    used_b: set[int] = set()
    for _dist, w_i, b_i, drift in cands:
        if w_i in chosen or b_i in used_b:
            continue
        if any(
            (ow < w_i and ob >= b_i) or (ow > w_i and ob <= b_i)
            for ow, (ob, _od) in chosen.items()
        ):
            continue
        chosen[w_i] = (b_i, drift)
        used_b.add(b_i)
    if len(chosen) < len(windows) or len(burst_hits) != len(windows):
        chosen = {
            w_i: (b_i, dr) for w_i, (b_i, dr) in chosen.items()
            if burst_hits[b_i] == 1 and win_hits[w_i] == 1
        }
    if not chosen:
        return {}

    # Require consistent clock drift across launches when multiple windows matched.
    full_drifts = [
        drift
        for w_i, (b_i, drift) in chosen.items()
        if (bursts[b_i][3] - bursts[b_i][2]) >= int(0.8 * max(1, windows[w_i][1] - windows[w_i][0]))
    ]
    shared_drift = int(round(float(np.median(full_drifts)))) if full_drifts else 0

    assigned: dict[int, tuple[int, int, int]] = {}
    for w_i, (b_i, drift) in chosen.items():
        w_lo, w_hi = windows[w_i]
        i0, i1, b_s, b_e = bursts[b_i]
        max_drift = max(250_000, int(abs(w_lo - host_mon) * 200e-6))
        task_dur = max(1, w_hi - w_lo)
        burst_dur = max(0, b_e - b_s)
        if full_drifts:
            if abs(drift - shared_drift) > max(50_000, int(0.05 * max_drift)):
                continue
            # The median is a consistency check, not a correction. At 20 ppm two
            # calls 30 s apart need offsets differing by 600 us. Applying their
            # average would clip 300 us from opposite ends of the two calls.
            use_drift = drift if (
                abs(drift) <= max_drift and burst_dur >= int(0.8 * task_dur)
            ) else 0
        else:
            use_drift = 0
        assigned[w_i] = (i0, i1, use_drift)
    return assigned


def _decode_assigned_burst(
    seq_all: np.ndarray, ts_all: np.ndarray, host_all: np.ndarray,
    cy_all: dict[str, np.ndarray], fl_all: dict[str, np.ndarray] | None,
    freq: int, ref_mhz: float, i0: int, i1: int, drift_ns: int, lo_ns: int, hi_ns: int,
) -> dict[str, Any] | None:
    """Decode one uniquely assigned burst slice `[i0:i1]` for launch `[lo_ns, hi_ns]`."""
    seq, ts = seq_all[i0:i1], ts_all[i0:i1]
    h_ns = host_all[i0:i1] + int(drift_ns)
    cy = {k: v[i0:i1] for k, v in cy_all.items()}
    fl = {k: v[i0:i1] for k, v in fl_all.items()} if fl_all is not None else None
    expected_ticks = (freq * 50.0) / max(ref_mhz, 500.0)
    dt_ticks = ts[1:].astype(np.int64) - ts[:-1].astype(np.int64)
    consec = (
        (seq[1:] == seq[:-1] + 1) & (ts[1:] > 0) & (ts[:-1] > 0)
        & (dt_ticks > 0) & (dt_ticks <= max(4.0, 3.0 * expected_ticks))
    )
    keys = ("vector", "scalar", "cube", "mte1", "mte2", "mte3")
    deltas = {k: ((cy[k][1:] - cy[k][:-1]) & _CYCLE_MASK).astype(np.int64) for k in keys}
    in_bounds = np.ones(len(dt_ticks), dtype=bool)
    for k in keys:
        in_bounds &= deltas[k] <= freq
    valid = consec & in_bounds
    t_end = h_ns[1:]
    in_win = (t_end >= lo_ns) & (t_end <= hi_ns)
    keep_iv = valid & in_win
    dropped = int((in_win & ~valid).sum())
    if not keep_iv.any():
        return None
    k_step = max(5, int(round(CLOCK_WINDOW_US * max(ref_mhz, 500.0) / freq)))
    clk_t, clk_f, run_start = [], [], -1
    for pos, ok_flag in enumerate((consec & in_win).tolist() + [False]):
        if ok_flag:
            if run_start < 0:
                run_start = pos
        elif run_start >= 0:
            for s in range(run_start, pos - k_step + 1, k_step):
                dt_k = int(ts[s + k_step]) - int(ts[s])
                if dt_k > 0:
                    mhz = (50.0 * k_step * freq) / float(dt_k)
                    if 100.0 <= mhz <= 4000.0:
                        clk_t.append(int((h_ns[s] + h_ns[s + k_step]) // 2))
                        clk_f.append(mhz)
            run_start = -1
    scale = 100.0 / float(freq)
    rd_gbps = wr_gbps = None
    if fl is not None:
        drd = ((fl["flux_rd"][1:] - fl["flux_rd"][:-1]) & _FLUX_MASK).astype(np.float64)[keep_iv]
        dwr = ((fl["flux_wr"][1:] - fl["flux_wr"][:-1]) & _FLUX_MASK).astype(np.float64)[keep_iv]
        dt_ns_v = dt_ticks[keep_iv].astype(np.float64) * CNTVCT_TICK_NS
        rd_gbps, wr_gbps = drd / dt_ns_v, dwr / dt_ns_v
    return {
        "host_ns": t_end[keep_iv], "dt_ticks": dt_ticks[keep_iv], "seq": seq[1:][keep_iv],
        "cube_pct": deltas["cube"][keep_iv].astype(np.float64) * scale,
        "mte2_pct": deltas["mte2"][keep_iv].astype(np.float64) * scale,
        "mte1_pct": deltas["mte1"][keep_iv].astype(np.float64) * scale,
        "mte3_pct": deltas["mte3"][keep_iv].astype(np.float64) * scale,
        "vector_pct": deltas["vector"][keep_iv].astype(np.float64) * scale,
        "scalar_pct": deltas["scalar"][keep_iv].astype(np.float64) * scale,
        "rd_gbps": rd_gbps, "wr_gbps": wr_gbps,
        "clock_times_ns": np.asarray(clk_t, dtype=np.int64),
        "clock_mhz": np.asarray(clk_f, dtype=np.float64), "dropped": dropped,
    }


def _decode_stream(
    paths: Sequence[Path] | bytes, core_type: str, group_id: int, freq: int,
    dev_cntvct: int, host_mon: int, ref_mhz: float, task_windows: Sequence[tuple[int, int]],
    *, shared_clock: bool = False, recorded_ns: int | None = None,
) -> BiuCoreTrace | None:
    """Decode one physical core's slices and assign bursts uniquely across launches."""
    if freq <= 0 or freq > MAX_SAFE_PERIOD_CYCLES or not task_windows:
        return None
    is_aic = core_type == "aic"
    stride32 = 3 if is_aic else 2
    blob = paths if isinstance(paths, bytes) else b"".join(p.read_bytes() for p in paths)
    n32 = len(blob) // 32
    if n32 < stride32:
        return None
    u32 = np.frombuffer(blob[: n32 * 32], dtype="<u4").reshape(n32, 8)
    cand = np.flatnonzero(
        (u32[:, 1] == 0) & (u32[:, 2] == freq) & (u32[:, 3] == 0)
        & (u32[:, 6] == 3) & (u32[:, 7] == 0)
    )
    keep, nxt = [], 0
    for idx in cand.tolist():
        if idx >= nxt and idx + stride32 <= n32:
            keep.append(idx)
            nxt = idx + stride32
    if len(keep) < 2:
        return None
    keep_arr = np.asarray(keep, dtype=np.int64)
    raw = np.frombuffer(blob[: n32 * 32], dtype=np.uint8).reshape(n32, 32)
    seq_all = u32[keep_arr, 0].astype(np.uint64)
    if is_aic:
        b1, b2 = raw[keep_arr + 1], raw[keep_arr + 2]
        fl_all = _decode_flow_vec(
            np.concatenate([b1[:, :8], b1[:, 16:24], b2[:, :8], b2[:, 16:24]], axis=1)
        )
        cy_all = _decode_cycles_vec(
            np.concatenate([b1[:, 8:16], b1[:, 24:32], b2[:, 8:16], b2[:, 24:32]], axis=1)
        )
        ts_all = fl_all["ts"]
    else:
        fl_all, cy_all = None, _decode_cycles_vec(raw[keep_arr + 1])
        ts_all = cy_all["ts"]
    host_all = int(host_mon) + (ts_all.astype(np.int64) - int(dev_cntvct)) * CNTVCT_TICK_NS
    bursts = _segment_raw_bursts(seq_all, ts_all, host_all)
    sorted_wins = sorted((int(lo), int(hi)) for lo, hi in task_windows)
    assigned = _assign_bursts_uniquely(bursts, sorted_wins, int(host_mon))
    if shared_clock:
        # BIU can start before kernel entry. Moving each core's first sample to
        # entry would destroy real cross-core phase differences on this clock.
        # Keep the one-to-one assignment above. Test each candidate against
        # the recorder using *only its own burst*, never a neighbour's samples.
        assigned = {
            idx: (start, end, sorted_wins[idx][0] - recorded_ns if recorded_ns is not None else 0)
            for idx, (start, end, _) in assigned.items()
        }
    parts = [
        part for w_i, (w_lo, w_hi) in enumerate(sorted_wins)
        if (m := assigned.get(w_i)) is not None
        and (part := _decode_assigned_burst(
            seq_all, ts_all, host_all, cy_all, fl_all, freq, ref_mhz, *m, w_lo, w_hi
        )) is not None
    ]
    if not parts:
        return None
    phys_id = (
        25 + 2 * group_id if core_type == "aiv0"
        else (26 + 2 * group_id if core_type == "aiv1" else group_id)
    )
    host_cat = np.concatenate([p["host_ns"] for p in parts])
    cat = lambda k: np.concatenate([p[k] for p in parts])  # noqa: E731
    return BiuCoreTrace(
        core_type=core_type, physical_id=phys_id, group_id=group_id, host_ns=host_cat,
        dt_ticks=cat("dt_ticks"), seq=cat("seq"), cube_pct=cat("cube_pct"),
        mte2_pct=cat("mte2_pct"), mte1_pct=cat("mte1_pct"), mte3_pct=cat("mte3_pct"),
        vector_pct=cat("vector_pct"), scalar_pct=cat("scalar_pct"),
        rd_gbps=cat("rd_gbps") if is_aic else None, wr_gbps=cat("wr_gbps") if is_aic else None,
        clock_times_ns=cat("clock_times_ns"), clock_mhz=cat("clock_mhz"),
        total_records=len(keep), valid_intervals=len(host_cat),
        dropped_intervals=sum(p["dropped"] for p in parts),
    )


def has_biu_data(dev_dir: Path) -> bool:
    """True when `device_*/data/` holds raw BIU Perf `instr.group_*` slices."""
    data_dir = dev_dir / "data"
    if not data_dir.is_dir():
        return False
    return any(_FILE_RE.match(p.name) for p in data_dir.iterdir() if p.is_file())


def _recorded_coverage(
    traces: Sequence[BiuCoreTrace], seen: int, window: tuple[int, int], period_ns: float,
    *, ordered: bool,
) -> dict[str, int | float]:
    """Measure valid time per stream before a surviving core can mask missing peers.

    Count intervals, including idle intervals, in the recorded launch only. A hole
    is time with no valid pair of consecutive packets, independent of the counter
    values. Per-stream times avoid mistaking tick quantization at bin edges for loss.
    """
    lo, hi = window
    duration = max(1, hi - lo)
    sampled, min_valid, max_gap = 0, duration, 0
    for tr in traces:
        # Avoid rescanning the entire high-rate series for every launch.
        if ordered:
            mask = slice(*tr.host_ns.searchsorted([lo, hi], side="right"))
        else:
            mask = (tr.host_ns > lo) & (tr.host_ns <= hi)
        ends = tr.host_ns[mask]
        if not ends.size:
            continue
        starts = np.maximum(lo, ends - tr.dt_ticks[mask] * CNTVCT_TICK_NS)
        sampled += 1
        min_valid = min(min_valid, int((ends - starts).sum()))
        max_gap = max(
            max_gap, int(starts[0]) - lo, hi - int(ends[-1]),
            int((starts[1:] - ends[:-1]).max(initial=0)),
        )
    if sampled < seen:
        min_valid, max_gap = 0, duration
    # Allow several lost packets on short tasks. On long tasks enforce both
    # cumulative loss and consecutive missing time, including either boundary.
    slack = 8 * period_ns
    return {
        "sampled": sampled, "seen": seen, "min_valid_pct": 100.0 * min_valid / duration,
        "max_gap_ns": max_gap,
        "ok": sampled == seen and duration - min_valid <= max(slack, 0.10 * duration)
        and max_gap <= max(slack, 0.02 * duration),
    }


def read_biu_perf(
    dev_dir: Path,
    dev_cntvct: int,
    host_mon: int,
    lo_ns: int,
    hi_ns: int,
    ref_mhz: float = 1800.0,
    task_windows: Sequence[tuple[int, int]] | None = None,
    *, recorded_tick: int | None = None,
) -> dict[str, Any] | None:
    """Decode BIU streams and audit each launch before merging the samples."""
    data_dir = dev_dir / "data"
    if not data_dir.is_dir():
        return None
    grouped: dict[tuple[str, int], list[tuple[int, Path]]] = {}
    for p in data_dir.iterdir():
        if not p.is_file():
            continue
        m = _FILE_RE.match(p.name)
        if not m:
            continue
        gid, ctype, sidx = int(m.group(1)), m.group(2), int(m.group(3))
        grouped.setdefault((ctype, gid), []).append((sidx, p))
    if not grouped:
        return None

    freq = _biu_period_cycles(dev_dir)
    windows = sorted((int(w[0]), int(w[1])) for w in (task_windows or [(lo_ns, hi_ns)]))
    recorded_ns = None
    if recorded_tick is not None and len(windows) == 1:
        # align_hardware subtracts the dispatch start. Express the shared device
        # clock on that axis, with t=0 at the first recorder entry on any core.
        dev_cntvct, host_mon = recorded_tick, windows[0][0]
    elif recorded_tick is not None:
        # Keep the independent time.db anchor for assigning bursts. The recorder
        # tick has no launch ordinal and cannot be used to select a task here.
        recorded_ns = host_mon + (recorded_tick - dev_cntvct) * CNTVCT_TICK_NS
    aic_traces: list[BiuCoreTrace] = []
    aiv_traces: list[BiuCoreTrace] = []
    aic_streams_seen = sum(1 for ctype, _gid in grouped if ctype == "aic")
    aiv_streams_seen = sum(1 for ctype, _gid in grouped if ctype != "aic")
    zero_streams = 0
    for (ctype, gid), items in sorted(grouped.items()):
        blob = b"".join(p.read_bytes() for _idx, p in sorted(items))
        if not np.frombuffer(blob, dtype=np.uint8).any():
            zero_streams += 1
            continue
        if freq is None:
            freq = _detect_period_from_header(blob)
        if freq is None or freq <= 0 or freq > MAX_SAFE_PERIOD_CYCLES:
            continue
        tr = _decode_stream(
            blob, ctype, gid, freq, dev_cntvct, host_mon, ref_mhz, windows,
            shared_clock=recorded_tick is not None, recorded_ns=recorded_ns,
        )
        if tr is None:
            continue
        if ctype == "aic":
            aic_traces.append(tr)
        else:
            aiv_traces.append(tr)

    if zero_streams == len(grouped):
        return {
            "coverage_error": f"all-zero BIU data in all {zero_streams} raw streams",
            "period_cycles": freq, "nominal_hz": 0,
            "aic_rows": [], "aiv_rows": [], "clock_rows": [],
            "aic_cores_covered": 0, "aiv_cores_covered": 0,
            "aic_streams_seen": aic_streams_seen, "aiv_streams_seen": aiv_streams_seen,
            "aic_physical_ids": [], "dropped_intervals": 0,
        }
    if freq is None or (not aic_traces and not aiv_traces):
        return None

    bin_ns = max(100, int(round(freq * 1e3 / max(ref_mhz, 500.0))))
    nominal_hz = int(round(max(ref_mhz, 500.0) * 1e6 / freq))
    origin_ns = min(w[0] for w in windows)

    def _aggregate_family(
        traces: Sequence[BiuCoreTrace], fields: Sequence[tuple[str, str]]
    ) -> list[tuple[float, dict[str, float]]]:
        """Average each physical core once per bin, then combine across cores."""
        if not traces:
            return []
        per_bin_t: dict[int, list[float]] = {}
        per_bin_v: dict[int, dict[str, list[float]]] = {}
        for tr in traces:
            bins = (tr.host_ns - origin_ns) // bin_ns
            uniq_b, inv = np.unique(bins, return_inverse=True)
            cnt = np.bincount(inv, minlength=len(uniq_b)).astype(np.float64)
            t_core = np.bincount(inv, weights=tr.host_ns.astype(np.float64), minlength=len(uniq_b))
            t_core /= cnt
            col_core = {
                out_key: (
                    np.bincount(inv, weights=getattr(tr, attr), minlength=len(uniq_b)) / cnt
                )
                for out_key, attr in fields
            }
            for idx_b, b_val in enumerate(uniq_b.tolist()):
                per_bin_t.setdefault(b_val, []).append(float(t_core[idx_b]))
                bucket = per_bin_v.setdefault(b_val, {k: [] for k, _ in fields})
                for out_key, _ in fields:
                    bucket[out_key].append(float(col_core[out_key][idx_b]))
        rows: list[tuple[float, dict[str, float]]] = []
        for b_val in sorted(per_bin_t):
            vals_out = {
                out_key: (
                    float(sum(per_bin_v[b_val][out_key]))
                    if out_key.endswith("_gbps")
                    else float(np.mean(per_bin_v[b_val][out_key])) / 100.0
                )
                for out_key, _ in fields
            }
            rows.append((float(np.mean(per_bin_t[b_val])), vals_out))
        return rows

    aic_rows = _aggregate_family(
        aic_traces,
        (("aic_mac", "cube_pct"), ("aic_mte2", "mte2_pct"), ("aic_mte1", "mte1_pct"),
         ("aic_scalar", "scalar_pct"), ("aic_rd_gbps", "rd_gbps"), ("aic_wr_gbps", "wr_gbps")),
    )
    aiv_rows = _aggregate_family(
        aiv_traces,
        (("aiv_vec", "vector_pct"), ("aiv_mte2", "mte2_pct"),
         ("aiv_mte3", "mte3_pct"), ("aiv_scalar", "scalar_pct")),
    )

    clock_rows: list[tuple[float, dict[str, float]]] = []
    clk_bin_ns = int(round(CLOCK_WINDOW_US * 1000.0))
    clk_buckets: dict[int, tuple[list[float], list[float]]] = {}
    for tr in aic_traces:
        for t_ns, mhz in zip(tr.clock_times_ns.tolist(), tr.clock_mhz.tolist(), strict=True):
            b = (t_ns - origin_ns) // clk_bin_ns
            ts_l, fs_l = clk_buckets.setdefault(b, ([], []))
            ts_l.append(float(t_ns))
            fs_l.append(float(mhz))
    for b in sorted(clk_buckets):
        ts_l, fs_l = clk_buckets[b]
        if fs_l:
            clock_rows.append((float(np.mean(ts_l)), {"aicore_mhz": float(np.median(fs_l))}))

    ordered = len(windows) > 1 and all(
        np.all(tr.host_ns[1:] >= tr.host_ns[:-1]) for tr in (*aic_traces, *aiv_traces)
    )
    window_coverage = []
    latest_end = windows[0][0]
    for idx, window in enumerate(windows):
        coverage = {
            name: _recorded_coverage(traces, seen, window, 1e9 / nominal_hz, ordered=ordered)
            for name, traces, seen in (
                ("AIC", aic_traces, aic_streams_seen), ("AIV", aiv_traces, aiv_streams_seen)
            ) if seen
        }
        errors = [
            f"{name} {info['sampled']}/{info['seen']} streams, "
            f"min valid {info['min_valid_pct']:.2f}%, max gap {info['max_gap_ns']} ns"
            for name, info in coverage.items() if not info["ok"]
        ]
        if zero_streams:
            errors.append(f"{zero_streams} all-zero raw streams")
        # A sampled time series has no task ID with which to separate concurrent dispatches.
        if window[0] < latest_end or (idx + 1 < len(windows) and windows[idx + 1][0] < window[1]):
            errors.append("overlapping launch windows")
        latest_end = max(latest_end, window[1])
        window_coverage.append((*window, coverage, "; ".join(errors) or None))
    # Callers without a resolved launch must not treat a good sibling as proof
    # of coverage. Keep the original single-launch fields conservative.
    coverage = {
        name: min(
            (cov[name] for _, _, cov, _ in window_coverage),
            key=lambda c: (c["sampled"], c["ok"], c["min_valid_pct"]),
        )
        for name in window_coverage[0][2]
    }
    return {
        "period_cycles": freq, "nominal_hz": nominal_hz,
        "window_coverage": window_coverage, "coverage": coverage,
        "coverage_error": next((err for _, _, _, err in window_coverage if err), None),
        "aic_rows": aic_rows, "aiv_rows": aiv_rows, "clock_rows": clock_rows,
        "aic_cores_covered": coverage.get("AIC", {}).get("sampled", 0),
        "aiv_cores_covered": coverage.get("AIV", {}).get("sampled", 0),
        "aic_streams_seen": aic_streams_seen, "aiv_streams_seen": aiv_streams_seen,
        "aic_physical_ids": [tr.physical_id for tr in aic_traces],
        "dropped_intervals": sum(tr.dropped_intervals for tr in [*aic_traces, *aiv_traces]),
    }
