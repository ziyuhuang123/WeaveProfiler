"""Placing collector samples on the records' own axis.

Responsible for: hardware-metric alignment and its tolerance, board-power alignment and
its verified whole-run trace, and per-region hardware weighting.
Not responsible for: collecting samples (platforms) or judging them (checks).
"""

import math
from typing import Any

import numpy as np

from weaveprof.decode._timeline import (
    _at_most,
)
from weaveprof.model import (
    Timeline,
)

ALIGN_LIMIT_PCT = 1.0  # high-confidence relative duration mismatch limit (%)


ALIGN_RELAXED_LIMIT_PCT = 3.0  # upper relative cap for short-kernel joint tolerance (%)


ALIGN_ABS_FLOOR_NS = 5_000.0  # minimum absolute boundary slack (ns) for short kernels


ALIGN_PERIOD_FACTOR = 1.5  # sample-period multiplier for joint boundary slack


_HARDWARE_METADATA = frozenset({
    "time", "pid", "end_time", "dispatch_id", "correlation_id",
    "counter_window_begin_ns", "counter_window_end_ns", "sclk_sample_ns", "kernel_overlap_ratio",
})


_PAIR_KEY = np.dtype([("cta", "<i8"), ("slot", "<u4"), ("rank", "<i8")])


_INTERVAL = np.dtype([("segment", "<i8"), ("start", "<f8"), ("end", "<f8")])


def _sample_period_ns(samples: np.ndarray) -> float | None:
    """Median positive timestamp spacing (ns) across hardware samples, or None."""
    if len(samples) < 2:
        return None
    times = np.sort(samples["time"].astype(np.int64))
    diffs = np.diff(times)
    positive = diffs[diffs > 0]
    return float(np.median(positive)) if len(positive) else None


def _observed_frequency_hz(times: np.ndarray, resolution: str) -> int | None:
    """The sampling rate actually observed INSIDE the kernel window (Hz), or None.

    This is the reciprocal of the median positive spacing of the in-window samples, and
    it is a different quantity from the requested rate: idle stretches, retry windows and
    the kernel's own length all move it. Reporting one number for both is what makes
    "41 samples over 4.2 ms" look inconsistent with a kHz label, so they are named apart.
    A per-dispatch aggregate has no sampling rate at all, and one sample has no interval.
    """
    if resolution == "per_dispatch" or len(times) < 2:
        return None
    ordered = np.sort(np.asarray(times, dtype=np.int64))
    diffs = np.diff(ordered)
    positive = diffs[diffs > 0]
    if not len(positive):
        return None
    return int(round(1e9 / float(np.median(positive))))


POWER_MIN_SAMPLES = 2


POWER_CLOCK_SKEW_LIMIT_NS = 1_000_000


POWER_SKEW_FLOOR_NS = 50_000


POWER_MAX_QUERY_NS = 5_000_000


_LIMIT_CODE_NAMES = {1: "enforced", 2: "management"}


def _limit_kind_of(codes: np.ndarray) -> str:
    kinds = {_LIMIT_CODE_NAMES[int(c)] for c in codes.tolist() if int(c) in _LIMIT_CODE_NAMES}
    return next(iter(kinds)) if len(kinds) == 1 else ("mixed" if kinds else "unavailable")


def _select_verified_power_indices(
    q_begin: np.ndarray, q_end: np.ndarray, power_w: np.ndarray, order: np.ndarray, min_ref: int
) -> np.ndarray | None:
    """Return independent in-window refresh anchors spaced by `q_begin(b) - q_end(a) >= min_ref`."""
    if min_ref <= 0:
        return None
    w_round = np.round(power_w[order], 3)
    anchors: list[int] = []
    for j in range(1, len(order)):
        if w_round[j] != w_round[j - 1]:
            idx = int(order[j])
            if not anchors or int(q_begin[idx]) - int(q_end[anchors[-1]]) >= min_ref:
                anchors.append(idx)
    return np.array(anchors, dtype=np.int64) if len(anchors) >= POWER_MIN_SAMPLES else None


def _build_run_power_trace(
    t_ns: np.ndarray, power_w: np.ndarray, limit_w: np.ndarray
) -> dict[str, Any] | None:
    """Lossless step-change Run-6 board-power trace in exact integer nanoseconds."""
    n = len(t_ns)
    if n < 2:
        return None
    t0, t_last = int(t_ns[0]), int(t_ns[-1])
    dur_ns = t_last - t0
    if dur_ns <= 0 or not (t0 <= 0 <= t_last):
        return None
    kept = [0]
    prev_w = float(power_w[0])
    prev_l = float(limit_w[0]) if math.isfinite(float(limit_w[0])) else None
    for i in range(1, n - 1):
        cur_w = float(power_w[i])
        cur_l = float(limit_w[i]) if math.isfinite(float(limit_w[i])) else None
        if cur_w != prev_w or cur_l != prev_l:
            kept.append(i)
            prev_w, prev_l = cur_w, cur_l
    kept.append(n - 1)
    return {
        "verified": True,
        "time_ns": [int(t_ns[i]) - t0 for i in kept],
        "power_w": [float(power_w[i]) for i in kept],
        "limit_w": [
            float(limit_w[i]) if math.isfinite(float(limit_w[i])) else None for i in kept
        ],
        "kernel_at_ns": int(-t0),
        "duration_ns": int(dur_ns),
        "canonical_samples": int(n),
    }


def align_power(
    timeline: Timeline | None, window_ns: tuple[int, int] | None, samples: np.ndarray | None, *,
    source: str, interval_s: float, session_start_mono_ns: int | None,
    session_start_unix_ns: int | None, min_refresh_ns: int | None = None,
    capture_window_mono_ns: tuple[int, int] | None = None, sampling_complete: bool = True,
    truncated: bool = False, sampling_error: str | None = None,
    timeline_last_ns: float | None = None, max_query_ns: int = POWER_MAX_QUERY_NS,
    align_limit_pct: float = ALIGN_LIMIT_PCT, gpu_uuid: str | None = None,
    sensor_kind: str | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Align board-power samples to the kernel window with verified in-window sensor refreshes."""
    safe_iv = (
        float(interval_s)
        if isinstance(interval_s, (int, float)) and math.isfinite(interval_s) and interval_s > 0
        else None
    )
    max_q, lim_pct = int(max_query_ns), float(align_limit_pct)
    min_ref = int(min_refresh_ns) if min_refresh_ns is not None else None
    block: dict[str, Any] = {
        "available": False, "source": source, "sample_interval_s": safe_iv,
        "sampling_complete": bool(sampling_complete), "truncated": bool(truncated),
        "max_query_ns": max_q, "align_limit_pct": lim_pct, "min_refresh_ns": min_ref,
    }
    if gpu_uuid is not None:
        block["gpu_uuid"] = gpu_uuid
    if sensor_kind:
        block["sensor_kind"] = sensor_kind
    if window_ns is not None:
        block["kernel_window_ns"] = [int(window_ns[0]), int(window_ns[1])]
    if sampling_error:
        block["thread_error"] = sampling_error
    if not sampling_complete or truncated:
        reason = sampling_error or "sample buffer reached capacity before run finished"
        return None, block | {"why": f"no power curve: incomplete power sampling ({reason})"}
    if window_ns is None:
        return None, block | {"why": "no power curve: profiled launch not in collector trace"}
    if session_start_mono_ns is None or session_start_unix_ns is None:
        return None, block | {"why": "no power curve: collector has no session clock anchor"}
    names = set(samples.dtype.names or ()) if samples is not None else set()
    if samples is None or not len(samples) or not {"mono_ns", "unix_ns", "power_w"} <= names:
        return None, block | {"why": "no power curve: no valid power samples for this GPU"}
    start, end = int(window_ns[0]), int(window_ns[1])
    span = float(end - start)
    if timeline_last_ns is not None:
        last = float(timeline_last_ns)
    else:
        last = float(timeline.warps["end"].max()) if (timeline and len(timeline.warps)) else 0.0
    if not (math.isfinite(span) and span > 0.0 and math.isfinite(last) and last > 0.0):
        return None, block | {"why": "no power curve: degenerate kernel or timeline window"}
    error = abs(last - span) / span * 100.0
    block.update(
        alignment_error_pct=round(error, 3), kernel_window_ns=[start, end], timeline_last_ns=last,
        session_start_mono_ns=int(session_start_mono_ns),
        session_start_unix_ns=int(session_start_unix_ns),
    )
    raw_mono = samples["mono_ns"].astype(np.int64)
    has_query, has_scode = "query_ns" in names, "sensor_code" in names
    if capture_window_mono_ns is not None and not has_query:
        return None, block | {"why": "no power curve: query_ns required for capture-window bound"}
    q_ns = samples["query_ns"].astype(np.int64) if has_query else np.zeros(len(samples), "<i8")
    q_lo, q_hi = q_ns // 2, (q_ns + 1) // 2
    in_cap = np.ones(len(samples), dtype=bool)
    if capture_window_mono_ns is not None:
        c0, c1 = int(capture_window_mono_ns[0]), int(capture_window_mono_ns[1])
        in_cap = (raw_mono - q_lo >= c0) & (raw_mono + q_hi <= c1)
    if not in_cap.any():
        return None, block | {"why": "no power curve: no samples inside Run-6 capture window"}
    t_ns = raw_mono - (int(session_start_mono_ns) + start)
    t_utc = samples["unix_ns"].astype(np.int64) - (int(session_start_unix_ns) + start)
    skew = int(np.max(np.abs(t_utc[in_cap] - t_ns[in_cap])))
    skew_limit = int(min(POWER_CLOCK_SKEW_LIMIT_NS, max(POWER_SKEW_FLOOR_NS, 0.25 * span)))
    block.update(clock_mapping_skew_ns=skew, clock_skew_limit_ns=skew_limit)
    if skew > skew_limit:
        return None, block | {"why": f"no power curve: clock skew {skew} > {skew_limit} ns"}
    power_w = samples["power_w"].astype(np.float64)
    raw_lim = (
        samples["power_limit_w"].astype(np.float64) if "power_limit_w" in names
        else np.full(len(samples), np.nan)
    )
    limit_w = np.where(np.isfinite(raw_lim) & (raw_lim > 0.0), raw_lim, np.nan)
    codes = samples["limit_code"] if "limit_code" in names else np.zeros(len(samples), dtype="<i1")
    scodes = samples["sensor_code"] if has_scode else np.zeros(len(samples), dtype="<i1")
    valid_idx = np.flatnonzero(
        in_cap & np.isfinite(power_w) & (power_w > 0.0) & (q_ns >= 0) & (q_ns <= max_q)
    )
    if not len(valid_idx):
        return None, block | {"why": "no power curve: no positive in-bounds power readings"}
    raw_scodes = {int(c) for c in scodes[valid_idx].tolist()} if has_scode else set()
    if len(raw_scodes) > 1 or (raw_scodes - {1, 2}):
        kind = "mixed" if raw_scodes <= {1, 2} else "unknown"
        return None, block | {"sensor_kind": kind, "why": "no power curve: invalid sensor mode"}
    if raw_scodes in ({1}, {2}):
        block["sensor_kind"] = "instant" if raw_scodes == {1} else "average"
    sorted_idx = valid_idx[np.argsort(t_ns[valid_idx], kind="stable")]
    _, uniq_pos = np.unique(t_ns[sorted_idx], return_index=True)
    canon = sorted_idx[uniq_pos]
    fin_lim = limit_w[canon][np.isfinite(limit_w[canon])]
    run_pw: dict[str, Any] = {
        "scope": "run6_process", "peak_w": round(float(np.max(power_w[canon])), 2),
        "mean_w": round(float(np.mean(power_w[canon])), 2),
        "limit_w": round(float(np.median(fin_lim)), 2) if len(fin_lim) else None,
        "limit_kind": _limit_kind_of(codes[canon]), "samples": int(len(canon)),
        "first_sample_ns": int(t_ns[canon[0]]), "last_sample_ns": int(t_ns[canon[-1]]),
    }
    if error <= max(lim_pct, ALIGN_RELAXED_LIMIT_PCT) and raw_scodes in ({1}, {2}):
        run_trace = _build_run_power_trace(t_ns[canon], power_w[canon], limit_w[canon])
        if run_trace is not None:
            run_trace["launch_alignment_confidence"] = "ok" if error <= lim_pct else "low"
            run_pw["trace"] = run_trace
    block["run_power_w"] = run_pw
    if not (error <= lim_pct):
        why = f"no power curve: window mismatch {error:.2f}% exceeds {lim_pct:g}%"
        return None, block | {"alignment_confidence": "rejected", "why": why}
    if raw_scodes == {2}:
        why = "no power curve: averaged sensor spans pre-kernel activity; run_power_w only"
        return None, block | {"why": why}
    if not has_query or raw_scodes != {1}:
        return None, block | {"why": "no power curve: instant sensor_code and query_ns required"}
    if min_ref is None or min_ref <= 0:
        return None, block | {"why": "no power curve: verified positive refresh period required"}
    end_bound, q_begin, q_end = min(span, last), t_ns - q_lo, t_ns + q_hi
    order = canon[(q_begin[canon] >= 0) & (q_end[canon] <= end_bound)]
    block["polled_samples_in_window"] = int(len(order))
    if len(order) < POWER_MIN_SAMPLES:
        why = f"no power curve: {len(order)} sample(s) in window; need {POWER_MIN_SAMPLES}"
        return None, block | {"samples_in_window": 0, "why": why}
    verified = _select_verified_power_indices(q_begin, q_end, power_w, order, min_ref)
    if verified is None:
        why = "no power curve: <2 verified sensor refreshes inside kernel window"
        return None, block | {"samples_in_window": 0, "why": why}
    kept = np.zeros(
        len(order), dtype=[("time", "<i8"), ("power_w", "<f8"), ("power_limit_w", "<f8")]
    )
    kept["time"], kept["power_w"], kept["power_limit_w"] = (
        t_ns[order], power_w[order], limit_w[order],
    )
    block.update(
        available=True, alignment_confidence="ok", limit_kind=_limit_kind_of(codes[order]),
        samples_in_window=int(len(order)), verified_refreshes=int(len(verified)),
        verified_refresh_indices=[int(i) for i in verified.tolist()],
        accepted_sample_indices=[int(i) for i in order.tolist()],
        first_verified_ns=int(t_ns[verified[0]]),
        first_sample_ns=int(kept["time"][0]), last_sample_ns=int(kept["time"][-1]),
    )
    return kept, block


def _curve_stats(values: np.ndarray) -> dict[str, float] | None:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return None
    mean, peak = round(float(np.mean(finite)), 1), round(float(np.max(finite)), 1)
    # A mean of these samples lies at or below the largest of them (rounding keeps the
    # order). Not bounded by 100: what a curve counts as full scale is the device
    # description's business, not this module's.
    _at_most(mean, peak, "a curve's mean is above its own peak")
    return {"mean": mean, "peak": peak}
