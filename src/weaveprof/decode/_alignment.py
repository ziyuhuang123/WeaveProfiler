"""Placing collector samples on the records' own axis.

Responsible for: hardware-metric alignment and its tolerance, board-power alignment and
its verified whole-run trace, and per-region hardware weighting.
Not responsible for: collecting samples (platforms) or judging them (checks).
"""

import math
from collections.abc import Collection
from typing import Any

import numpy as np

from weaveprof.decode._timeline import (
    _at_least,
    _at_most,
)
from weaveprof.model import (
    Timeline,
)

ALIGN_LIMIT_PCT = 1.0  # high-confidence relative duration mismatch limit (%)


ALIGN_RELAXED_LIMIT_PCT = 3.0  # upper relative cap for short-kernel joint tolerance (%)


ALIGN_ABS_FLOOR_NS = 5_000.0  # minimum absolute boundary slack (ns) for short kernels


ALIGN_PERIOD_FACTOR = 1.5  # sample-period multiplier for joint boundary slack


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


_PER_DISPATCH_IDENTITY = ("device", "dispatch_id")


# Columns that name a row, never a metric: a finite pid or end_time is not a
# measurement of the kernel, and must not make an all-NaN capture look sampled.
_HARDWARE_METADATA = frozenset({"time", "pid", "end_time", "dispatch_id", "correlation_id"})


_PER_DISPATCH_METADATA = _HARDWARE_METADATA | {"device"}


def _metric_columns(
    names: tuple[str, ...], reference_columns: Collection[str]
) -> tuple[list[str], list[str], tuple[str, ...]]:
    """Separate real metric curves from row-identity metadata and static references."""
    curve_names = [name for name in names if name not in _PER_DISPATCH_METADATA]
    ref_set = set(reference_columns)
    sampled_names = [name for name in curve_names if name not in ref_set]
    ref_in_curves = tuple(name for name in curve_names if name in ref_set)
    return curve_names, sampled_names, ref_in_curves


def _align_per_dispatch(
    window_ns: tuple[int, int] | None,
    samples: np.ndarray | None,
    block: dict[str, Any],
    *,
    reference_columns: Collection[str] = (),
    expected_dispatch_id: int | None = None,
    expected_device: int | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Place the per-dispatch rows that really belong to the profiled launch.

    A per-dispatch collector reports each launch's utilization as a single summary row,
    not a high-frequency time series. Only rows inside the target window are this
    launch's: a row outside it measures another launch and is refused, never moved onto
    this kernel's axis. Rows that carry `device` or `dispatch_id` columns must both agree
    internally and match an independent expected identity supplied by the caller - a
    unique but unverified or wrong identity is still another launch. Reference columns
    and row-identity metadata never satisfy the finite-measurement check. What is kept
    stays discrete; nothing is interpolated into a fake curve.
    """
    block["resolution"] = "per_dispatch"
    if samples is None or not len(samples):
        block["why"] = "no per-dispatch hardware metrics for this GPU"
        return None, block
    if window_ns is None:
        block["why"] = "the profiled launch is not in the collector's trace"
        return None, block
    start, end = int(window_ns[0]), int(window_ns[1])
    times = np.asarray(samples["time"], dtype=np.int64)
    inside = (times >= start) & (times <= end)
    block["samples_total"] = int(len(times))
    block["samples_out_of_window"] = int((~inside).sum())
    if not inside.any():
        block["why"] = (
            f"not collected: none of the {len(times)} per-dispatch rows falls in the "
            f"kernel's window ({start} to {end} ns on the collector's clock)"
        )
        block["samples_in_window"] = 0
        block["not_collected"] = True
        return None, block
    kept = samples[inside]
    names = samples.dtype.names or ()
    expected = {"device": expected_device, "dispatch_id": expected_dispatch_id}
    present_values: dict[str, int] = {}
    for column in _PER_DISPATCH_IDENTITY:
        want = expected[column]
        if column not in names:
            if want is not None:
                block["why"] = (
                    f"the rows in the window carry no {column} column to verify "
                    f"the profiled launch's {want}: the launch is not identified"
                )
                block["alignment_confidence"] = "rejected"
                return None, block
            continue
        values = sorted({int(v) for v in kept[column].tolist()})
        if len(values) != 1:
            block["why"] = (
                f"ambiguous per-dispatch identity: the {len(values)} rows in the window "
                f"name different {column} values {values}: the launch is not identified"
            )
            block["alignment_confidence"] = "rejected"
            return None, block
        block[column] = values[0]
        present_values[column] = values[0]
        if want is not None and values[0] != want:
            block["why"] = (
                f"the rows in the window name {column} {values[0]}, not the profiled "
                f"launch's {want}: another launch's metrics are never placed on this kernel"
            )
            block["alignment_confidence"] = "rejected"
            return None, block
    for column, value in present_values.items():
        if expected[column] is None:
            block["why"] = (
                f"the rows in the window carry {column} {value}, but no independent "
                f"target launch {column} was supplied to verify it: the launch is not identified"
            )
            block["alignment_confidence"] = "rejected"
            return None, block
    aligned = kept.copy()
    aligned["time"] = times[inside] - start
    curve_names, sampled_names, ref_in_curves = _metric_columns(names, reference_columns)
    if ref_in_curves:
        block["_reference_curves"] = ref_in_curves
    if not sampled_names or not any(np.isfinite(aligned[n]).any() for n in sampled_names):
        block["why"] = "not collected: per-dispatch metric values are all NaN"
        block["not_collected"] = True
        return None, block
    block.update(
        available=True,
        samples_in_window=int(len(aligned)),
        alignment_confidence="ok",
        curves={n: _curve_stats(aligned[n]) for n in curve_names},
    )
    return aligned, block


def align_hardware(
    timeline: Timeline,
    window_ns: tuple[int, int] | None,
    samples: np.ndarray | None,
    source: str,
    *,
    reference_columns: Collection[str] = (),
    resolution: str = "time_series",
    expected_dispatch_id: int | None = None,
    expected_device: int | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """One GPU's hardware samples on the records' time axis (ns from the first warp's
    start), within the kernel's window, and summary.json's `hardware` part for it.

    The records' clock is the GPU's global timer; the samples and the kernel's launch are
    on the collector's clock. The two differ by a constant: the kernel's start on the
    collector's clock is taken as the first warp's start. Samples are sliced to the
    intersection `[0, min(span, last)]` of the collector kernel window and the recorded
    software span (falling back to `[0, span]` only if the intersection holds no sample),
    so trailing post-kernel spillover samples are excluded identically to the overview
    figure. The sliced window is checked for at least one finite curve value first (so
    empty or all-NaN captures report `not_collected=True` rather than looking like pure
    alignment skew), then duration agreement is checked against `ALIGN_LIMIT_PCT` (1%,
    `confidence="ok"`) or the short-kernel joint tolerance (`<= ALIGN_RELAXED_LIMIT_PCT`
    and `<= max(ALIGN_PERIOD_FACTOR * sample_period, ALIGN_ABS_FLOOR_NS)`,
    `confidence="low"`). Nothing is stretched, only moved. When the caller knows the
    profiled launch's dispatch id or device, rows naming a different one are rejected
    (`confidence="rejected"`) rather than placed on this kernel's axis.
    """
    block: dict[str, Any] = {"available": False, "source": source}
    if resolution == "per_dispatch":
        return _align_per_dispatch(
            window_ns, samples, block,
            reference_columns=reference_columns,
            expected_dispatch_id=expected_dispatch_id,
            expected_device=expected_device,
        )
    if samples is None:
        block["why"] = "no hardware samples for this GPU"
        return None, block
    if window_ns is None:
        block["why"] = "the profiled launch is not in the collector's trace"
        return None, block
    start, end = window_ns
    span = float(end - start)
    last = float(timeline.warps["end"].max()) if len(timeline.warps) else 0.0
    delta_ns = last - span
    abs_err_ns = abs(delta_ns)
    error = abs_err_ns / span * 100.0 if span > 0.0 else float("inf")
    mismatch_pct = round(error, 3)
    period_ns = _sample_period_ns(samples)
    block["alignment_error_pct"] = mismatch_pct
    block["window_duration_mismatch_pct"] = mismatch_pct
    block["duration_delta_ns"] = round(delta_ns, 1)
    block["sample_period_ns"] = round(period_ns, 1) if period_ns is not None else None

    t = samples["time"] - start
    end_bound = min(span, last) if last > 0.0 else span
    inside = (t >= 0) & (t <= end_bound)
    if not inside.any() and end_bound < span:
        end_bound = span
        inside = (t >= 0) & (t <= span)
    if not inside.any():  # PR 14c, S3: one of four GPUs had none in its window
        if len(t) and t.min() < 0 < t.max():  # on both sides: the sampling stopped in between
            where = (
                f"samples lie both before and after it ({int(t.min())} to {int(t.max())} ns from "
                "the kernel's start): the sampling had a gap over this stretch"
            )
        elif len(t):
            where = f"its {len(t)} samples lie from {int(t.min())} to {int(t.max())} ns from it"
        else:
            where = "this GPU has no sample at all"
        block["why"] = (
            f"not collected: no sample falls in the kernel's window (0 to {int(span)} ns): {where}"
        )
        block["samples_in_window"] = 0
        block["not_collected"] = True  # treated the same as a GPU with no metrics at all (code 2)
        return None, block
    for column, expected in (
        ("dispatch_id", expected_dispatch_id), ("device", expected_device),
    ):
        if expected is None:
            continue
        if column not in (samples.dtype.names or ()):
            block["alignment_confidence"] = "rejected"
            block["why"] = (
                f"the samples in the window carry no {column} column to verify "
                f"the profiled launch's {expected}: the launch is not identified"
            )
            return None, block
        values = sorted({int(v) for v in samples[column][inside].tolist()})
        if len(values) != 1 or values[0] != expected:
            block["alignment_confidence"] = "rejected"
            block["why"] = (
                f"the samples in the window name {column} {values}, not the profiled "
                f"launch's {expected}: another launch's metrics are never placed on this kernel"
            )
            return None, block
    curve_names, sampled_names, ref_in_curves = _metric_columns(
        samples.dtype.names or (), reference_columns
    )
    if ref_in_curves:
        block["_reference_curves"] = ref_in_curves
    if not sampled_names or not any(
        np.isfinite(samples[name][inside]).any() for name in sampled_names
    ):
        n_in = int(inside.sum())
        block["why"] = (
            f"not collected: {n_in} samples fall in the kernel's window "
            f"(0 to {int(end_bound)} ns), but all curve values are NaN/non-finite"
        )
        block["samples_in_window"] = n_in
        block["not_collected"] = True
        return None, block

    abs_tol_ns = max(ALIGN_PERIOD_FACTOR * (period_ns or 0.0), ALIGN_ABS_FLOOR_NS)
    if error <= ALIGN_LIMIT_PCT:
        confidence = "ok"
    elif error <= ALIGN_RELAXED_LIMIT_PCT and abs_err_ns <= abs_tol_ns:
        confidence = "low"
    else:
        block["alignment_confidence"] = "rejected"
        if error > ALIGN_RELAXED_LIMIT_PCT:
            block["why"] = (
                f"the records' window and the kernel's duration differ by {error:.2f}% "
                f"({delta_ns:+.0f} ns) of the kernel's duration, more than "
                f"{ALIGN_RELAXED_LIMIT_PCT:g}%: the curves are not placed"
            )
        else:
            block["why"] = (
                f"the records' window and the kernel's duration differ by {error:.2f}% "
                f"({delta_ns:+.0f} ns), exceeding both {ALIGN_LIMIT_PCT:g}% and the "
                f"{abs_tol_ns:.0f} ns sampling-period tolerance: the curves are not placed"
            )
        return None, block

    aligned = samples[inside].copy()
    aligned["time"] = t[inside]
    block.update(
        available=True,
        samples_in_window=int(inside.sum()),
        alignment_confidence=confidence,
    )
    if confidence == "low":
        block["alignment_note"] = (
            f"window duration mismatch ({error:.2f}%, {delta_ns:+.0f} ns) exceeded "
            f"{ALIGN_LIMIT_PCT:g}% but stayed within the short-kernel sampling tolerance "
            f"(<= {abs_tol_ns:.0f} ns and <= {ALIGN_RELAXED_LIMIT_PCT:g}%)"
        )
    block["curves"] = {name: _curve_stats(aligned[name]) for name in curve_names}
    block["curve_sampling"] = {
        name: _curve_sampling(aligned["time"], aligned[name]) for name in curve_names
    }
    return aligned, block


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


def region_hardware(timeline: Timeline, aligned: np.ndarray) -> dict[str, dict[str, Any]]:
    """Per region: each curve's mean while the region ran (question 3 of Spec 1).

    The curves are the whole GPU's; a region runs on some warps at a time. So each
    sample is weighted by the share of the region's warps that are inside it at that
    moment: weight = warps inside now / warps that ever run it. A region that no
    sample falls in gets None."""
    found = {}
    times = aligned["time"]
    curves = [name for name in aligned.dtype.names if name != "time"]
    for ref in timeline.refs:
        span = timeline.spans[ref]
        warps = len(np.unique(span["segment"]))
        if not warps:
            found[ref] = {name: None for name in curves}
            continue
        starts, ends = np.sort(span["start"]), np.sort(span["end"])
        inside = np.searchsorted(starts, times, "right") - np.searchsorted(ends, times, "right")
        weight = inside / warps
        row = {}
        for name in curves:
            value = aligned[name]
            ok = ~np.isnan(value) & (weight > 0)
            total = weight[ok].sum()
            if not total:
                row[name] = None
                continue
            at = float((weight[ok] * value[ok]).sum() / total)
            # Weights are counts of warps inside the region, so this is an average of
            # the samples it took, and an average lies between the least and the most.
            _at_least(at, float(value[ok].min()), f"a region's {name} is below every sample", ref)
            _at_most(at, float(value[ok].max()), f"a region's {name} is above every sample", ref)
            row[name] = round(at, 1)
        found[ref] = row
    return found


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


def _curve_sampling(times: np.ndarray, values: np.ndarray) -> dict[str, Any]:
    """How many points of this curve are real measurements, and the period they came at.

    Sensors of different rates share one timestamp grid, so a curve's own rate is the
    spacing of its own finite points - never the grid's, which is the fastest sensor's.
    """
    ok = np.isfinite(values)
    found: dict[str, Any] = {"samples": int(ok.sum())}
    if int(ok.sum()) >= 2:
        period = float(np.median(np.diff(np.sort(times[ok].astype(np.int64)))))
        if period > 0:
            found["period_ns"] = round(period, 1)
            found["rate_hz"] = int(round(1e9 / period))
    return found
