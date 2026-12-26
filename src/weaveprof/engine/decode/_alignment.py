"""Placing collector samples on the records' own axis.

Responsible for: hardware-metric alignment and its tolerance, board-power alignment and
its verified whole-run trace, and per-region hardware weighting.
Not responsible for: collecting samples (backends) or judging them (checks).
"""

import math
from collections.abc import Collection
from typing import Any, Literal

import numpy as np

from weaveprof.engine.decode._timeline import (
    _at_least,
    _at_most,
)
from weaveprof.engine.model import (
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
    """Row frequency of the merged in-window table (Hz), or None.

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


def align_hardware(
    timeline: Timeline,
    window_ns: tuple[int, int] | None,
    samples: np.ndarray | None,
    source: str,
    *,
    reference_columns: Collection[str] = (),
    resolution: Literal["time_series", "per_dispatch"] = "time_series",
    dispatch_pid: int | None = None,
    dispatch_identity: tuple[int, int] | None = None,
    requested_frequency_hz: int | None = None,
    decoupled: bool = False,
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
    `confidence="low"`). Nothing is stretched, only moved.

    `decoupled` marks a SEPARATE pass: confidence is never "ok", the joint relative AND
    absolute tolerance applies, and the window is the intersection only, never widened.
    """
    block: dict[str, Any] = {
        "available": False,
        "source": source,
        "resolution": resolution,
    }
    if decoupled:
        block["decoupled"], block["same_execution"] = True, False
    if requested_frequency_hz is not None:
        block["requested_frequency_hz"] = int(requested_frequency_hz)
    if samples is None:
        block["why"] = "no hardware samples for this GPU"
        return None, block
    if window_ns is None:
        block["why"] = "the profiled launch is not in the collector's trace"
        return None, block
    if "pid" in (samples.dtype.names or ()):
        pids = np.unique(samples["pid"])
        if dispatch_pid is None:
            if len(pids) != 1 or int(pids[0]) <= 0:
                block["why"] = "hardware samples do not have one unambiguous process identity"
                block["not_collected"] = True
                return None, block
            dispatch_pid = int(pids[0])
        samples = samples[samples["pid"] == int(dispatch_pid)]
        block["dispatch_pid"] = int(dispatch_pid)
        if not len(samples):
            block["why"] = f"not collected: no hardware samples belong to PID {dispatch_pid}"
            block["samples_in_window"] = 0
            block["not_collected"] = True
            return None, block
    start, end = window_ns
    span = float(end - start)
    last = float(timeline.warps["end"].max()) if len(timeline.warps) else 0.0
    delta_ns = last - span
    abs_err_ns = abs(delta_ns)
    error = abs_err_ns / span * 100.0 if span > 0.0 else float("inf")
    mismatch_pct = round(error, 3)
    period_ns = None if resolution == "per_dispatch" else _sample_period_ns(samples)
    block["alignment_error_pct"] = mismatch_pct
    block["window_duration_mismatch_pct"] = mismatch_pct
    block["duration_delta_ns"] = round(delta_ns, 1)
    block["sample_period_ns"] = round(period_ns, 1) if period_ns is not None else None

    t = samples["time"] - start
    end_bound = min(span, last) if last > 0.0 else span
    names = samples.dtype.names or ()
    if resolution == "per_dispatch":
        # The aggregate must be THIS dispatch, not merely one that fits the window: the
        # kernel trace's own dispatch_id/correlation_id are verified, and a conflict or an
        # ambiguity is `not_collected` rather than a neighbour's counters.
        if "dispatch_id" not in names or "correlation_id" not in names:
            block["why"] = (
                "not collected: the per-dispatch aggregates carry no dispatch_id/"
                "correlation_id to verify against the kernel trace"
            )
            block["not_collected"] = True
            return None, block
        if dispatch_identity is None:
            block["why"] = (
                "not collected: the profiled launch has no unambiguous dispatch_id/"
                "correlation_id in the kernel trace"
            )
            block["not_collected"] = True
            return None, block
        want_dispatch, want_correlation = (int(v) for v in dispatch_identity)
        block["dispatch_id"], block["correlation_id"] = want_dispatch, want_correlation
        inside = samples["time"] == start
        if "end_time" in names:
            inside &= samples["end_time"] == end
        same_id = (samples["dispatch_id"] == want_dispatch) & (
            samples["correlation_id"] == want_correlation
        )
        if bool((inside & ~same_id).any()):
            block["why"] = (
                "not collected: an aggregate inside the profiled window "
                f"[{start}, {end}] carries another dispatch identity (expected "
                f"dispatch_id={want_dispatch}, correlation_id={want_correlation})"
            )
            block["samples_in_window"] = int(inside.sum())
            block["not_collected"] = True
            return None, block
        if bool((same_id & ~inside).any()):
            block["why"] = (
                f"not collected: the aggregate with dispatch_id={want_dispatch}, "
                f"correlation_id={want_correlation} covers a different window than the "
                f"kernel trace's [{start}, {end}]"
            )
            block["not_collected"] = True
            return None, block
        inside &= same_id
    else:
        inside = (t >= 0) & (t <= end_bound)
        if not decoupled and not inside.any() and end_bound < span:
            end_bound = span
            inside = (t >= 0) & (t <= span)
    if not inside.any():  # PR 14c, S3: one of four GPUs had none in its window
        if resolution == "per_dispatch":
            block["why"] = (
                "not collected: no per-dispatch aggregate exactly matches the profiled "
                f"PID/dispatch window [{start}, {end}]"
            )
        else:
            if len(t) and t.min() < 0 < t.max():  # sampling stopped over this stretch
                where = (
                    f"samples lie both before and after it ({int(t.min())} to {int(t.max())} ns "
                    "from the kernel's start): the sampling had a gap over this stretch"
                )
            elif len(t):
                where = f"its {len(t)} samples lie from {int(t.min())} to {int(t.max())} ns from it"
            else:
                where = "this GPU has no sample at all"
            block["why"] = (
                f"not collected: no sample falls in the kernel's window (0 to {int(span)} ns): "
                f"{where}"
            )
        block["samples_in_window"] = 0
        block["not_collected"] = True  # treated the same as a GPU with no metrics at all (code 2)
        return None, block
    if resolution == "per_dispatch" and int(inside.sum()) != 1:
        block["why"] = (
            "per-dispatch hardware identity is ambiguous: "
            f"{int(inside.sum())} aggregates exactly match PID/window [{start}, {end}]"
        )
        block["samples_in_window"] = int(inside.sum())
        block["not_collected"] = True
        return None, block
    curve_names = [
        name for name in (samples.dtype.names or ()) if name not in _HARDWARE_METADATA
    ]
    ref_set = set(reference_columns)
    sampled_names = [name for name in curve_names if name not in ref_set]
    if ref_in_curves := tuple(name for name in curve_names if name in ref_set):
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
    joint = error <= ALIGN_RELAXED_LIMIT_PCT and abs_err_ns <= abs_tol_ns
    if error <= ALIGN_LIMIT_PCT and not decoupled:
        confidence = "ok"
    elif joint:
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
    if resolution == "per_dispatch":
        # Exactly one dispatch was identified above. Repeat only that dispatch's aggregate
        # across its interval; never average a neighbour into a synthetic time series.
        band = np.zeros(2, dtype=aligned.dtype)
        band["time"] = [0.0, float(end_bound)]
        for name in curve_names:
            value = float(aligned[name][0])
            band[name] = value if np.isfinite(value) else np.nan
        aligned = band
    aligned = aligned[["time", *curve_names]]
    block.update(
        available=True,
        samples_in_window=int(inside.sum()),
        alignment_confidence=confidence,
    )
    block["merged_row_frequency_hz"] = _observed_frequency_hz(aligned["time"], resolution)
    if confidence == "low":
        block["alignment_note"] = (
            f"window duration mismatch ({error:.2f}%, {delta_ns:+.0f} ns) exceeded "
            f"{ALIGN_LIMIT_PCT:g}% but stayed within the short-kernel sampling tolerance "
            f"(<= {abs_tol_ns:.0f} ns and <= {ALIGN_RELAXED_LIMIT_PCT:g}%)"
        )
        if decoupled:
            block["alignment_note"] += (
                "; the curves come from a separate decoupled pass (run6-hw), not from the "
                "recorded execution: local phase correlation across executions is not proved"
            )
    pure = None
    if resolution == "time_series" and {
        "counter_window_begin_ns", "counter_window_end_ns"
    } <= set(names):
        # Each counter window owns a bracket; a window whose bracket straddles the kernel's
        # edge only partially measured the kernel. Record every window's bracket, its SCLK
        # sample instant and its overlap ratio, flag the boundary-crossing ones, and keep them
        # out of the pure in-kernel mean (they still ride along in `aligned` for the figure).
        w_begin = samples["counter_window_begin_ns"][inside]
        w_end = samples["counter_window_end_ns"][inside]
        sclk_ns = (
            samples["sclk_sample_ns"][inside]
            if "sclk_sample_ns" in names
            else np.full(int(inside.sum()), -1, dtype=np.int64)
        )
        width = w_end - w_begin
        overlap = np.clip(np.minimum(w_end, end) - np.maximum(w_begin, start), 0, None)
        ratio = np.divide(
            overlap, width, out=np.zeros_like(overlap, dtype=float), where=width > 0
        )
        fully = (w_begin >= start) & (w_end <= end) & (width > 0)
        block["counter_windows"] = [
            {
                "counter_window_begin_ns": int(b),
                "counter_window_end_ns": int(e),
                "sclk_sample_ns": int(s),
                "kernel_overlap_ratio": round(float(r), 6),
                "boundary_crossing": bool(not f),
            }
            for b, e, s, r, f in zip(w_begin, w_end, sclk_ns, ratio, fully, strict=True)
        ]
        block["boundary_windows_excluded"] = int((~fully).sum())
        pure = fully
        if not pure.any():
            # No window is purely in-kernel: the pure statistic stays empty rather than
            # falling back to the crossing windows, which would contradict the exclusion
            # count. Their rough estimate is reported separately, clearly labelled.
            block["curves"] = {
                name: _curve_stats(aligned[name][pure]) or {"mean": None, "peak": None}
                for name in curve_names
            }
            block["boundary_inclusive_curves"] = {
                name: _curve_stats(aligned[name]) for name in curve_names
            }
            block["boundary_note"] = (
                "every in-window counter window crosses the kernel boundary: no sample is "
                "purely in-kernel, so `curves` holds empty statistics (mean/peak None); the "
                "rough estimate over the boundary-crossing windows is kept separately in "
                "`boundary_inclusive_curves`"
            )
        else:
            block["curves"] = {name: _curve_stats(aligned[name][pure]) for name in curve_names}
    else:
        block["curves"] = {name: _curve_stats(aligned[name]) for name in curve_names}
    block["curve_sampling"] = {
        name: _curve_sampling(aligned["time"], aligned[name], resolution) for name in curve_names
    }
    # Staggered counters add rows, not observations of any one metric. A single
    # observed rate is meaningful only when all measurable non-reference tracks agree.
    rates = {
        rate for name in sampled_names
        if (rate := block["curve_sampling"][name].get("rate_hz")) is not None
    }
    block["observed_kernel_frequency_hz"] = next(iter(rates)) if len(rates) == 1 else None
    if pure is not None and not pure.all():
        # Keep the original values for display. The mask follows indexing/slicing
        # and prevents the region statistics from reintroducing partial windows.
        aligned = np.ma.array(aligned, mask=~pure)
    return aligned, block


def _curve_sampling(
    times: np.ndarray, values: np.ndarray, resolution: str = "time_series"
) -> dict[str, Any]:
    """Count finite points of one curve and compute its own median sampling period/rate."""
    ok = np.isfinite(values)
    if resolution == "per_dispatch":
        return {"samples": 1 if ok.any() else 0}
    found: dict[str, Any] = {"samples": int(ok.sum())}
    if int(ok.sum()) >= 2:
        spacing = np.diff(np.sort(times[ok].astype(np.int64)))
        if (spacing > 0).any():
            period = float(np.median(spacing[spacing > 0]))
            found["period_ns"] = round(period, 1)
            found["rate_hz"] = int(round(1e9 / period))
    return found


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
    sensor_kind: str | None = None, decoupled: bool = False,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Align board-power samples to the kernel window with verified in-window sensor refreshes.

    `decoupled` marks a separate pass: joint rel+abs tolerance, never "ok" confidence."""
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
    if decoupled:
        block["decoupled"], block["same_execution"] = True, False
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
    spacing = np.diff(np.sort(raw_mono))
    period_ns = float(np.median(spacing[spacing > 0])) if (spacing > 0).any() else 0.0
    abs_tol_ns = max(ALIGN_PERIOD_FACTOR * period_ns, ALIGN_ABS_FLOOR_NS)
    joint = error <= ALIGN_RELAXED_LIMIT_PCT and abs(last - span) <= abs_tol_ns
    block["run_power_w"] = run_pw
    if not (joint if decoupled else error <= lim_pct):  # a separate pass needs BOTH tolerances
        why = (
            f"no power curve: window mismatch {error:.2f}% exceeds {lim_pct:g}%"
            if not decoupled
            else f"no power curve: decoupled window mismatch {error:.2f}% "
            f"({last - span:+.0f} ns) fails the joint tolerance "
            f"(<= {ALIGN_RELAXED_LIMIT_PCT:g}% and <= {abs_tol_ns:.0f} ns)"
        )
        return None, block | {"alignment_confidence": "rejected", "why": why}
    if error <= max(lim_pct, ALIGN_RELAXED_LIMIT_PCT) and raw_scodes in ({1}, {2}):
        run_trace = _build_run_power_trace(t_ns[canon], power_w[canon], limit_w[canon])
        if run_trace is not None:
            run_trace["launch_alignment_confidence"] = (
                "ok" if error <= lim_pct and not decoupled else "low"
            )
            run_pw["trace"] = run_trace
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
        available=True, limit_kind=_limit_kind_of(codes[order]),
        alignment_confidence="low" if decoupled else "ok",
        samples_in_window=int(len(order)), verified_refreshes=int(len(verified)),
        verified_refresh_indices=[int(i) for i in verified.tolist()],
        accepted_sample_indices=[int(i) for i in order.tolist()],
        first_verified_ns=int(t_ns[verified[0]]),
        first_sample_ns=int(kept["time"][0]), last_sample_ns=int(kept["time"][-1]),
    )
    return kept, block


def region_hardware(
    timeline: Timeline,
    aligned: np.ndarray,
    resolution: str = "time_series",
) -> dict[str, dict[str, Any]]:
    """Per region: each curve's mean while the region ran (question 3 of Spec 1).

    The curves are the whole GPU's; a region runs on some warps at a time. So each
    sample is weighted by the share of the region's warps that are inside it at that
    moment: weight = warps inside now / warps that ever run it. A region that no
    sample falls in gets None. A whole-dispatch aggregate has no region-level time
    resolution, so it is reported as unavailable rather than copied onto every region."""
    found = {}
    if np.ma.isMaskedArray(aligned):
        aligned = aligned.data[~np.ma.getmaskarray(aligned["time"])]
    times = aligned["time"]
    curves = [name for name in aligned.dtype.names if name != "time"]
    if resolution == "per_dispatch":
        return {ref: dict.fromkeys(curves) for ref in timeline.refs}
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
            ok = np.isfinite(value) & (weight > 0)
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
