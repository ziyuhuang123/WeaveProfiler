"""The enlarged warp views: Panel C/D rendering and micro-zoom selection.

Responsible for: drawing a warp panel (rows, bars, wait bands, async strips, zoom box),
building Panel D for one CTA, and deciding which steady-state window to enlarge.
Not responsible for: choosing which SM/CTA the caller asked for (the package does that).
"""

import bisect
from collections.abc import Sequence

import numpy as np

from weaveprof.export._async import (
    _analyze_async_ops,
    _AsyncAnalysis,
    _is_explicit_idle,
    _merge_rail_spans,
    _reconstruct_async_strips,
)
from weaveprof.export._panel_b import (
    Panel,
    _accumulate_intervals,
    _executions,
)
from weaveprof.export._typography import (
    _build_warp_rows,
    _format_duration_us,
    _format_span_us,
)
from weaveprof.formats.probe import ProbeSpec, expand_warp_roles
from weaveprof.model import (
    Timeline,
)

ZOOM_TRIGGER_DELTA_PX = 32.0


ZOOM_SUBPHASE_CRUSH_PX = 6.0  # zoom when repeated sub-phases are crushed below 6 px


ZOOM_CRUSHED_MIN_ITERS = 6  # require >= 6 repeated iterations before slicing crushed sub-phases


ZOOM_CAP_ITERS = 32


ZOOM_SINGLE_CTA_CAP_THRESHOLD = 48


def _one_cta_zoom(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: np.ndarray,
    sm: int,
    cta: int,
    zoom_span: tuple[float, float],
    reason: str,
    selection: str,
    async_analysis: "_AsyncAnalysis | None" = None,
    unit_name: str = "SM",
) -> Panel:
    """Panel D: isolated single-CTA micro-zoom over `[z0, z1]`."""
    n = timeline.warps_per_cta
    cta_set = {int(cta)}
    analysis = async_analysis or _analyze_async_ops(timeline, probe, cta_set)
    row_of_seg = {cta * n + w: w for w in range(n)}
    bars, ticks = _executions(timeline, probe, row_of_seg, outermost_only=False)
    cta_active_rows: set[int] = set(bars["row"].tolist()) if len(bars) else set()
    if len(ticks):
        cta_active_rows.update(ticks["row"].tolist())
    cta_active_rows.update(
        iss.prod_warp for iss in analysis.issues if iss.cta == int(cta)
    )
    z0, z1 = zoom_span
    if len(bars):
        keep_b = (bars["end"] > z0) & (bars["start"] < z1)
        bars = bars[keep_b].copy()
        bars["start"] = np.maximum(bars["start"], z0)
        bars["end"] = np.minimum(bars["end"], z1)
    if len(ticks):
        ticks = ticks[(ticks["time"] >= z0) & (ticks["time"] <= z1)]

    main_rows = set(bars["row"][bars["kind"] >= 0].tolist()) if len(bars) else set()
    strips = _reconstruct_async_strips(
        timeline, row_of_seg, main_rows, clip_span=zoom_span, analysis=analysis, probe=probe,
    )
    explicit = expand_warp_roles(probe.warp_roles, warps_per_cta=n)
    rows_list, row_roles_list, unobs_set, _ = _build_warp_rows(
        timeline, probe, [cta], explicit, bars, strips,
        row_offset=0, cta_prefix=None, active_rows=cta_active_rows,
    )
    window_drawn_rows: set[int] = set(bars["row"].tolist()) if len(bars) else set()
    if len(ticks):
        window_drawn_rows.update(ticks["row"].tolist())
    window_drawn_rows.update(
        s.row for s in strips if s.issues or any(d > 0 for _, _, d in s.segments)
    )

    cta_s_us, cta_e_us, cta_dur_us = z0, z1, 0.0
    if len(ctas):
        m = ctas["cta"] == cta
        if m.any():
            cta_s_us = float(ctas["start"][m][0]) / 1e3
            cta_e_us = float(ctas["end"][m][0]) / 1e3
            cta_dur_us = cta_e_us - cta_s_us
    is_sub_cta = cta_dur_us > 0.0 and (z1 - z0) < 0.85 * cta_dur_us
    rs, re_ = max(z0, cta_s_us), min(z1, cta_e_us)
    rail_raw_d: list[tuple[int, float, float]] = []
    if re_ > rs:
        bad_w = analysis.invalid_local_by_cta.get(int(cta), frozenset())
        valid_ws = set(analysis.valid_local_by_cta.get(int(cta), ()))
        for (_op, c_x), (pws, _cws) in analysis.xwarp_by_op_cta.items():
            if c_x == int(cta):
                valid_ws.update(pws - bad_w)
        rail_raw_d.extend((w, rs, re_) for w in sorted(valid_ws))
    rail_spans_d = _merge_rail_spans(rail_raw_d)
    window_drawn_rows.update(r for r, _, _ in rail_spans_d)
    idle_in_window_set = {
        w for w in range(n)
        if w not in unobs_set
        and w not in window_drawn_rows
        and not (w in explicit and _is_explicit_idle(explicit[w]))
    }

    title = (
        f"(D) Micro-Zoom: CTA {cta} on {unit_name} {sm} "
        f"({_format_span_us(z0, z1)} · {reason})"
    )
    x_label = (
        f"Zoomed time (µs) — sub-CTA slice of {_format_duration_us(cta_dur_us)} CTA {cta}"
        if is_sub_cta
        else "Zoomed time (µs) — isolated single-CTA detail"
    )
    return Panel(
        title=title, rows=tuple(rows_list), bars=bars, ticks=ticks, span=zoom_span, kind="zoom",
        async_strips=strips, y_label=f"{unit_name} {sm} zoom", x_label=x_label,
        zoom_span=zoom_span, zoom_cta=int(cta), zoom_reason=reason, zoom_selection=selection,
        unobserved_rows=frozenset(unobs_set), idle_in_window_rows=frozenset(idle_in_window_set),
        n_slots=1, slot_size=0, panel_sm=int(sm), cta_count=1, row_roles=tuple(row_roles_list),
        async_rail_spans=rail_spans_d,
    )


def _steady_state_interval(
    ctas: np.ndarray, window: tuple[float, float]
) -> tuple[float, float] | None:
    """Detect steady-state concurrency plateau `[lo, hi]` (µs): >=85% peak over >=25% span."""
    x0, x1 = window
    x_span = x1 - x0
    if len(ctas) < 4 or x_span <= 0.0:
        return None
    n_bins = 100
    occ = np.zeros((1, n_bins), dtype=np.float64)
    _accumulate_intervals(
        occ, np.zeros(len(ctas), dtype=np.int64), ctas["start"] / 1e3, ctas["end"] / 1e3, x0, x_span
    )
    conc = occ[0] / max(x_span / n_bins, 1e-12)
    peak = float(conc.max())
    if peak <= 0.0:
        return None
    in_plat = conc >= (0.85 * peak)
    if len(in_plat) >= 3:
        bridged = in_plat.copy()
        bridged[1:-1] |= in_plat[:-2] & in_plat[2:]
        in_plat = bridged
    best_lo, best_hi, cur_lo = -1, -1, -1
    for i, flag in enumerate(in_plat.tolist()):
        if flag:
            if cur_lo < 0:
                cur_lo = i
            if (i - cur_lo) > (best_hi - best_lo):
                best_lo, best_hi = cur_lo, i
        else:
            cur_lo = -1
    if best_lo < 0:
        return None
    plat_lo, plat_hi = x0 + (best_lo / n_bins) * x_span, x0 + ((best_hi + 1) / n_bins) * x_span
    return (plat_lo, plat_hi) if (plat_hi - plat_lo) >= 0.25 * x_span else None


def _cap_to_iters(
    cta_id: int,
    c_end: float,
    its: Sequence[float],
    wait_spans_us: Sequence[tuple[float, float]],
    window: tuple[float, float],
    *,
    identified_iters: bool = True,
    is_persistent: bool = True,
    base_label: str | None = None,
    max_iters: int = ZOOM_CAP_ITERS,
    prefer_steady: bool = False,
    anchor_time: float | None = None,
) -> tuple[int, tuple[float, float], str, str]:
    """Slice a bounded-iteration window anchored on interior peak wait or steady-state midpoint."""
    n_it = len(its)
    cap = max(2, min(n_it, int(max_iters)))
    in_loop_waits = [(s, e) for s, e in wait_spans_us if e > s and its[0] <= s <= its[-1]]
    chosen_wait: tuple[float, float] | None = None
    if in_loop_waits and not prefer_steady and anchor_time is None:
        global_best = max(in_loop_waits, key=lambda item: (item[1] - item[0], -item[0]))
        chosen_wait = global_best
        if n_it >= 64:
            i_lo, i_hi = its[max(1, n_it // 10)], its[min(n_it - 1, (n_it * 9) // 10)]
            interior = [w for w in in_loop_waits if i_lo <= w[0] <= i_hi]
            if interior:
                int_best = max(interior, key=lambda item: (item[1] - item[0], -item[0]))
                if (int_best[1] - int_best[0]) >= 0.5 * (global_best[1] - global_best[0]):
                    chosen_wait = int_best

    if chosen_wait is not None:
        anchor = bisect.bisect_left(its, chosen_wait[0])
        if is_persistent:
            reason = (
                f"persistent-kernel peak-wait {cap}-iter window"
                if identified_iters
                else "persistent-kernel peak-wait window"
            )
        else:
            prefix = base_label or "peak-wait CTA"
            reason = (
                f"{prefix}, sub-CTA {cap}-iter slice"
                if identified_iters
                else f"{prefix}, sub-CTA dense slice"
            )
        selection = "peak_wait_window"
    elif anchor_time is not None:
        anchor = bisect.bisect_left(its, anchor_time)
        if is_persistent:
            reason = (
                f"persistent-kernel crushed-subphase {cap}-iter window"
                if identified_iters
                else "persistent-kernel crushed-subphase window"
            )
        else:
            prefix = base_label or "selected CTA"
            reason = (
                f"{prefix}, sub-CTA {cap}-iter slice"
                if identified_iters
                else f"{prefix}, sub-CTA dense slice"
            )
        selection = "crushed_subphase_window"
    else:
        anchor = n_it // 2
        if is_persistent:
            reason = (
                f"persistent-kernel steady-state {cap}-iter window"
                if identified_iters
                else "persistent-kernel steady-state window"
            )
        else:
            prefix = base_label or "selected CTA"
            reason = (
                f"{prefix}, sub-CTA {cap}-iter slice"
                if identified_iters
                else f"{prefix}, sub-CTA dense slice"
            )
        selection = "steady_state_window"

    half = cap // 2
    lo = max(0, min(anchor - half, n_it - cap))
    stop = min(n_it, lo + cap)
    sub = its[lo:stop]
    gaps = [sub[i] - sub[i - 1] for i in range(1, len(sub)) if sub[i] > sub[i - 1]]
    med_gap = sorted(gaps)[len(gaps) // 2] if gaps else 0.0
    z0 = max(window[0], sub[0])
    if stop < n_it and its[stop] > sub[-1]:
        z1_raw = min(c_end, its[stop])
        tail_gap = max(0.0, its[stop] - sub[-1])
    else:
        z1_raw = min(c_end, sub[-1] + med_gap)
        tail_gap = med_gap
    z1 = min(window[1], z1_raw)
    if z1 <= z0:
        z1 = min(window[1], max(c_end, z0 + max(med_gap, 1e-6)))
    raw_pad = (z1 - z0) * 0.025
    pos_gaps = [g for g in (med_gap, tail_gap) if g > 0.0]
    gap_ref = min(pos_gaps) if pos_gaps else 0.0
    pad = min(raw_pad, 0.25 * gap_ref) if identified_iters and gap_ref > 0.0 else raw_pad
    z0_out = max(window[0], z0 - pad)
    z1_out = min(window[1], z1 + pad)
    if lo > 0:
        prev_gap = max(0.0, its[lo] - its[lo - 1])
        z0_out = max(z0_out, its[lo] - 0.25 * prev_gap)
    if stop < n_it and its[stop] > sub[-1]:
        next_end = its[stop + 1] if (stop + 1) < n_it else c_end
        z1_out = min(z1_out, its[stop] + 0.25 * max(0.0, next_end - its[stop]))
    if z1_out <= z0_out:
        z0_out, z1_out = max(window[0], z0), min(window[1], max(z1, z0 + 1e-6))
    return cta_id, (z0_out, z1_out), reason, selection
