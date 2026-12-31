"""The enlarged warp views: Panel C/D rendering and micro-zoom selection.

Responsible for: drawing a warp panel (rows, bars, wait bands, async strips, zoom box),
building Panel D for one CTA, and deciding which steady-state window to enlarge.
Not responsible for: choosing which SM/CTA the caller asked for (the package does that).
"""

import bisect
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from weaveprof.engine.export._async import (
    _analyze_async_ops,
    _AsyncAnalysis,
    _dedup_times,
    _is_explicit_idle,
    _merge_rail_spans,
    _merged_intervals_us,
    _reconstruct_async_strips,
)
from weaveprof.engine.export._colors import (
    ASYNC_PIN_COLOR,
    ASYNC_RAIL_BG,
    ASYNC_RAIL_EDGE,
    UNOBSERVED_BG,
    ZOOM_ACCENT,
    _depth_color,
    _hex_to_rgb_u8,
)
from weaveprof.engine.export._panel_b import (
    PANEL_C_DENSE_BINS,
    PANEL_C_DENSE_MAX_MED_PX,
    PANEL_C_DENSE_MIN_BARS,
    PANEL_C_FOLD_THRESHOLD,
    WAIT,
    Panel,
    _accumulate_intervals,
    _aggregate_dense_row_ribbon,
    _draw_zoom_box,
    _eff_xlim,
    _executions,
    _places,
    _ribbon_target_height_px,
)
from weaveprof.engine.export._typography import (
    _build_warp_rows,
    _format_binned_row_ranges,
    _format_duration_us,
    _format_span_us,
    _median_gap_px,
    _select_warp_yticks,
)
from weaveprof.engine.formats.probe import ProbeSpec, expand_warp_roles
from weaveprof.engine.model import (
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
    block_name: str = "CTA",
    lane_names: Sequence[str] = (),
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
        lane_names=lane_names,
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
        f"(D) Micro-Zoom: {block_name} {cta} on {unit_name} {sm} "
        f"({_format_span_us(z0, z1)} · {reason})"
    )
    x_label = (
        f"Zoomed time (µs) — sub-{block_name} slice of {_format_duration_us(cta_dur_us)} "
        f"{block_name} {cta}"
        if is_sub_cta
        else f"Zoomed time (µs) — isolated single-{block_name} detail"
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


def _pick_micro_zoom_window(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: np.ndarray,
    sm: int,
    default_cta: int | None,
    window: tuple[float, float],
    zoom_window: tuple[float, float] | None = None,
    plot_width_px: float = 2400.0,
) -> tuple[tuple[int, tuple[float, float], str, str] | None, str | None]:
    """Deterministically choose `(cta_id, (z0, z1), reason, selection)` for Panel D."""
    on_sm = ctas[ctas["sm"] == sm]
    x_span = window[1] - window[0]
    if zoom_window is not None and float(zoom_window[1]) > float(zoom_window[0]):
        cta_id = (
            default_cta if default_cta is not None else (int(on_sm["cta"][0]) if len(on_sm) else 0)
        )
        span_z = (float(zoom_window[0]), float(zoom_window[1]))
        return (cta_id, span_z, "explicit window", "explicit"), None
    if not len(on_sm) or x_span <= 0.0:
        return None, "no CTAs on representative SM"

    wpc = max(1, timeline.warps_per_cta)
    sm_ctas = {int(c) for c in on_sm["cta"].tolist()}
    waiting_refs = {
        i for i, ref in enumerate(timeline.refs)
        if ref.startswith("/regions/") and ref.rsplit("/", 1)[1].isdigit()
        and int(ref.rsplit("/", 1)[1]) < len(probe.regions)
        and probe.regions[int(ref.rsplit("/", 1)[1])].waiting
    }

    async_cwo: dict[tuple[int, int, str], list[float]] = {}
    for op_ref, arr in sorted(timeline.issues.items()):
        if not len(arr):
            continue
        sub = arr[np.isin(arr["segment"] // wpc, list(sm_ctas))]
        for seg, t_ns in zip(sub["segment"].tolist(), sub["time"].tolist(), strict=True):
            async_cwo.setdefault((seg // wpc, seg % wpc, op_ref), []).append(float(t_ns) / 1e3)

    nonwait_cwr: dict[tuple[int, int, int], list[float]] = {}
    all_cwr: dict[tuple[int, int, int], list[float]] = {}
    all_cw: dict[tuple[int, int], list[float]] = {}
    waits_cw: dict[tuple[int, int], list[tuple[float, float]]] = {}
    phase_spans_cwr: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
    wait_spans_cwo: dict[tuple[int, int, str], list[tuple[float, float]]] = {}
    if len(timeline.nested):
        sub_n = timeline.nested[np.isin(timeline.nested["segment"] // wpc, list(sm_ctas))]
        for ref_i, seg, s_ns, e_ns in zip(
            sub_n["ref"].tolist(), sub_n["segment"].tolist(),
            sub_n["start"].tolist(), sub_n["end"].tolist(), strict=True,
        ):
            c_id, w_id, s_us, e_us = seg // wpc, seg % wpc, float(s_ns) / 1e3, float(e_ns) / 1e3
            all_cwr.setdefault((c_id, w_id, ref_i), []).append(s_us)
            all_cw.setdefault((c_id, w_id), []).append(s_us)
            if e_us > s_us:
                phase_spans_cwr.setdefault((c_id, w_id, ref_i), []).append((s_us, e_us))
            if ref_i in waiting_refs:
                waits_cw.setdefault((c_id, w_id), []).append((s_us, e_us))
            else:
                nonwait_cwr.setdefault((c_id, w_id, ref_i), []).append(s_us)

    for ref, arr in timeline.spans.items():
        if "/wait/" not in ref or not len(arr):
            continue
        sub_w = arr[np.isin(arr["segment"] // wpc, list(sm_ctas))]
        for seg, s_ns, e_ns in zip(
            sub_w["segment"].tolist(), sub_w["start"].tolist(), sub_w["end"].tolist(), strict=True
        ):
            s_us, e_us = float(s_ns) / 1e3, float(e_ns) / 1e3
            waits_cw.setdefault((seg // wpc, seg % wpc), []).append((s_us, e_us))
            if e_us > s_us:
                wait_spans_cwo.setdefault((seg // wpc, seg % wpc, ref), []).append((s_us, e_us))

    def _cta_waits(c_id: int) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for w_id in range(wpc):
            if (ivs := waits_cw.get((c_id, w_id))):
                out.extend(_merged_intervals_us(ivs))
        return out

    delta_px = min(
        _median_gap_px(async_cwo, x_span, plot_width_px),
        _median_gap_px(nonwait_cwr if nonwait_cwr else all_cwr, x_span, plot_width_px),
    )
    if delta_px == math.inf:
        delta_px = _median_gap_px(all_cw, x_span, plot_width_px)

    # Adaptive dedup gap preserves real 10 ns iterations while removing sub-ns duplicates.
    dedup_gap = min(0.001, max(1e-6, x_span * 1e-5))
    px_per_us = plot_width_px / x_span
    crushed_by_cta: dict[
        int, list[tuple[float, tuple[float, ...], tuple[tuple[float, float], ...]]]
    ] = {}
    for (c_id, _w, _key), ivs in (*phase_spans_cwr.items(), *wait_spans_cwo.items()):
        if len(ivs) < ZOOM_CRUSHED_MIN_ITERS:
            continue
        ordered_ivs = tuple(sorted(ivs))
        uniq_starts = _dedup_times([s for s, _ in ordered_ivs], dedup_gap)
        if len(uniq_starts) < ZOOM_CRUSHED_MIN_ITERS:
            continue
        med_px = float(np.median([e - s for s, e in ordered_ivs])) * px_per_us
        if med_px < ZOOM_SUBPHASE_CRUSH_PX:
            crushed_ivs = tuple(
                (s, e) for s, e in ordered_ivs if (e - s) * px_per_us < ZOOM_SUBPHASE_CRUSH_PX
            )
            crushed_starts = _dedup_times([s for s, _ in crushed_ivs], dedup_gap)
            if len(crushed_starts) >= 2:
                crushed_by_cta.setdefault(c_id, []).append((med_px, crushed_starts, crushed_ivs))
    crushed_subphase = bool(crushed_by_cta)

    med_cta_frac = float(np.median((on_sm["end"] - on_sm["start"]) / 1e3)) / x_span
    places = int(_places(on_sm["start"], on_sm["end"]).max()) + 1
    folded = (places * wpc) > PANEL_C_FOLD_THRESHOLD
    dense_multi = (len(on_sm) >= 4) and (med_cta_frac < 0.25)
    high_conc = folded or ((places >= 3) and (med_cta_frac < 0.45))
    crushed_only = (
        delta_px >= ZOOM_TRIGGER_DELTA_PX
        and not dense_multi
        and not high_conc
        and crushed_subphase
    )
    if (
        delta_px >= ZOOM_TRIGGER_DELTA_PX
        and not dense_multi
        and not high_conc
        and not crushed_subphase
    ):
        return None, f"uncrowded (delta_px={delta_px:.1f} >= {ZOOM_TRIGGER_DELTA_PX:.0f})"

    def _pick_stream(c_id: int) -> tuple[tuple[float, ...], bool]:
        c_async = {
            (w, op): _dedup_times(ts, dedup_gap)
            for (cc, w, op), ts in async_cwo.items() if cc == c_id and ts
        }
        if c_async:
            bk = max(sorted(c_async), key=lambda k: (len(c_async[k]), -k[0]))
            if len(c_async[bk]) >= 6:
                return c_async[bk], True
        src = nonwait_cwr if any(cc == c_id for cc, _, _ in nonwait_cwr) else all_cwr
        c_stg = {
            (w, r): _dedup_times(ts, dedup_gap)
            for (cc, w, r), ts in src.items()
            if cc == c_id and ts
        }
        if c_stg:
            bk = max(sorted(c_stg), key=lambda k: (len(c_stg[k]), -k[0], -k[1]))
            if len(c_stg[bk]) >= 6:
                return c_stg[bk], True
        c_w = {
            w: _dedup_times(ts, dedup_gap) for (cc, w), ts in all_cw.items() if cc == c_id and ts
        }
        if c_w:
            return c_w[max(sorted(c_w), key=lambda w: (len(c_w[w]), -w))], False
        if c_async:
            return c_async[max(sorted(c_async), key=lambda k: (len(c_async[k]), -k[0]))], False
        return (), False

    streams = {c_id: _pick_stream(c_id) for c_id in sm_ctas}
    min_pts = 1 if folded else (2 if dense_multi else 6)

    def _collect_cands(min_dur: float) -> list[tuple[int, float, float, tuple[float, ...], bool]]:
        out = []
        for row_c in on_sm:
            cid = int(row_c["cta"])
            has_crushed = cid in crushed_by_cta
            if crushed_only and not has_crushed:
                continue
            cs, ce = float(row_c["start"]) / 1e3, float(row_c["end"]) / 1e3
            its, ident = streams.get(cid, ((), False))
            eff_min = (
                1
                if folded
                else (2 if (len(on_sm) >= 4 and (ce - cs) < 0.25 * x_span) else min_pts)
            )
            if (ce - cs) > min_dur and (
                len(its) >= eff_min or folded or (crushed_only and has_crushed)
            ):
                out.append((cid, cs, ce, its, ident))
        return out

    def _slice_crushed_window(
        c_id: int,
        c_e: float,
        its: tuple[float, ...],
        is_ident: bool,
        *,
        is_persistent: bool,
        base_label: str,
    ) -> tuple[int, tuple[float, float], str, str]:
        groups = sorted(
            crushed_by_cta[c_id],
            key=lambda g: (g[0], -len(g[1]), g[1][0]),
        )

        def _overlaps_crushed(span_z: tuple[float, float]) -> bool:
            z0, z1 = span_z
            for _px, _starts, ivs in groups:
                hit_starts = _dedup_times([s for s, e in ivs if e > z0 and s < z1], dedup_gap)
                if len(hit_starts) >= 2:
                    return True
            return False

        waits = _cta_waits(c_id)
        if len(its) >= ZOOM_CRUSHED_MIN_ITERS:
            k_slice = min(3, max(2, len(its) // 6))
            cand = _cap_to_iters(
                c_id, c_e, its, waits, window,
                identified_iters=is_ident, is_persistent=is_persistent,
                base_label=base_label, max_iters=k_slice, prefer_steady=True,
            )
            if _overlaps_crushed(cand[1]):
                return cand
            _px, c_starts, _ivs = groups[0]
            cand2 = _cap_to_iters(
                c_id, c_e, its, waits, window,
                identified_iters=is_ident, is_persistent=is_persistent,
                base_label=base_label, max_iters=k_slice, prefer_steady=True,
                anchor_time=c_starts[len(c_starts) // 2],
            )
            if _overlaps_crushed(cand2[1]):
                return cand2
        _px, c_starts, _ivs = groups[0]
        k_crushed = min(3, max(2, len(c_starts) // 6))
        return _cap_to_iters(
            c_id, c_e, c_starts, waits, window,
            identified_iters=True, is_persistent=is_persistent,
            base_label=base_label, max_iters=k_crushed, prefer_steady=True,
            anchor_time=c_starts[len(c_starts) // 2],
        )

    def _still_crushed_at_full_cta(c_id: int, c_s: float, c_e: float) -> bool:
        if c_id not in crushed_by_cta:
            return False
        cta_span = max(c_e - c_s, 1e-9)
        min_px = min(g[0] for g in crushed_by_cta[c_id])
        return (min_px * (x_span / cta_span)) < ZOOM_SUBPHASE_CRUSH_PX

    cands = _collect_cands(0.4) or _collect_cands(0.0)
    if not cands:
        return None, "no candidate CTA with sufficient events"

    if len(cands) >= 2:
        plateau = _steady_state_interval(ctas, window)
        steady_cands = []
        if plateau is not None:
            p_lo, p_hi = plateau
            p_dur = p_hi - p_lo
            if len(cands) >= 6 and p_dur > 0.40 * x_span:
                c_lo, c_hi = p_lo + 0.05 * p_dur, p_hi - 0.05 * p_dur
            else:
                c_lo, c_hi = p_lo, p_hi
            steady_cands = [
                it for it in cands
                if max(0.0, min(it[2], c_hi) - max(it[1], c_lo)) >= 0.85 * max(it[2] - it[1], 1e-9)
            ]
        pool = steady_cands if steady_cands else cands
        mid_t = float(np.median([0.5 * (s + e) for _, s, e, _, _ in pool]))
        w_ratios = {
            cid: sum(e - s for s, e in _cta_waits(cid)) / max((ce - cs) * wpc, 1e-9)
            for cid, cs, ce, _, _ in pool
        }
        if max(w_ratios.values()) > 0.005:
            chosen = max(
                pool, key=lambda it: (w_ratios[it[0]], -abs(0.5 * (it[1] + it[2]) - mid_t), -it[0])
            )
            reason, selection = "peak-wait CTA", "peak_wait"
        else:
            ordered = sorted(pool, key=lambda it: (it[2] - it[1], it[0]))
            chosen = ordered[len(ordered) // 2]
            reason = "steady-state p50 CTA" if steady_cands else "median-duration CTA"
            selection = "steady_state_p50" if steady_cands else "median_duration"

        c_id, c_s, c_e, its, is_ident = chosen
        if crushed_only and c_id in crushed_by_cta and (
            (c_e - c_s) > 0.75 * x_span or _still_crushed_at_full_cta(c_id, c_s, c_e)
        ):
            return _slice_crushed_window(
                c_id, c_e, its, is_ident, is_persistent=False, base_label=reason
            ), None
        if len(its) > ZOOM_SINGLE_CTA_CAP_THRESHOLD or (
            (c_e - c_s) > 0.75 * x_span and len(its) > ZOOM_CAP_ITERS
        ):
            return _cap_to_iters(
                c_id, c_e, its, _cta_waits(c_id), window,
                identified_iters=is_ident, is_persistent=False, base_label=reason,
            ), None
        if (c_e - c_s) > 0.75 * x_span and not folded:
            return None, "selected CTA spans >75% of kernel without enough iterations to slice"
        pad = min(0.05, (c_e - c_s) * 0.04) if (c_e - c_s) < 1.0 else max(0.05, (c_e - c_s) * 0.04)
        span_c = (max(window[0], c_s - pad), min(window[1], c_e + pad))
        return (c_id, span_c, reason, selection), None

    c_id, c_s, c_e, its, is_ident = cands[0]
    is_persistent = len(on_sm) == 1 and (c_e - c_s) >= 0.70 * x_span
    if crushed_only and c_id in crushed_by_cta and (
        (c_e - c_s) > 0.70 * x_span or _still_crushed_at_full_cta(c_id, c_s, c_e)
    ):
        return _slice_crushed_window(
            c_id, c_e, its, is_ident, is_persistent=is_persistent, base_label="selected CTA"
        ), None
    if len(its) > ZOOM_SINGLE_CTA_CAP_THRESHOLD:
        return _cap_to_iters(
            c_id, c_e, its, _cta_waits(c_id), window,
            identified_iters=is_ident, is_persistent=is_persistent, base_label="selected CTA",
        ), None
    if (c_e - c_s) <= 0.70 * x_span:
        pad = min(0.05, (c_e - c_s) * 0.04) if (c_e - c_s) < 1.0 else max(0.05, (c_e - c_s) * 0.04)
        span_c = (max(window[0], c_s - pad), min(window[1], c_e + pad))
        return (c_id, span_c, "active CTA window", "active_cta"), None
    burst = (its[-1] - its[0]) if its else 0.0
    if 0.0 < burst <= 0.65 * x_span:
        pad = burst * 0.04
        span_b = (max(window[0], its[0] - pad), min(window[1], its[-1] + pad))
        return (c_id, span_b, "dense burst window", "dense_burst"), None
    if len(its) > ZOOM_CAP_ITERS:
        return _cap_to_iters(
            c_id, c_e, its, _cta_waits(c_id), window,
            identified_iters=is_ident, is_persistent=is_persistent, base_label="selected CTA",
        ), None
    return None, "single CTA already fills window without >32 iterations"


def _draw_tile_separators(
    ax: Any,
    panel: Panel,
    probe: ProbeSpec,
    bars: np.ndarray,
    dense_rows: set[int],
    px_per_us: float,
    *,
    is_zoom: bool,
    has_sub_strip: Callable[[int], bool],
) -> None:
    """Draw crisp anti-fusion white dividers between adjacent unfolded tiles."""
    from matplotlib.collections import LineCollection

    x0_ax, x1_ax = panel.span
    top_bars = bars[(bars["level"] == 0) & (bars["kind"] >= 0)]
    t_sep_wide: list[list[tuple[float, float]]] = []
    t_sep_med: list[list[tuple[float, float]]] = []
    t_sep_compact: list[list[tuple[float, float]]] = []
    for row_id in np.unique(top_bars["row"]).tolist() if len(top_bars) else ():
        if row_id in dense_rows:
            continue
        sub_t = top_bars[top_bars["row"] == row_id]
        if len(sub_t) < 2:
            continue
        ord_t = np.argsort(sub_t["start"], kind="mergesort")
        s_arr = sub_t["start"][ord_t].tolist()
        e_arr = sub_t["end"][ord_t].tolist()
        k_arr = sub_t["kind"][ord_t].tolist()
        clipped = [
            (max(x0_ax, s), min(x1_ax, e), k)
            for s, e, k in zip(s_arr, e_arr, k_arr, strict=True)
            if min(x1_ax, e) > max(x0_ax, s)
            and (
                (min(x1_ax, e) - max(x0_ax, s)) * px_per_us >= 1.2
                or not bool(probe.regions[int(k)].waiting)
            )
        ]
        if len(clipped) < 2:
            continue
        has_s = has_sub_strip(row_id)
        h, yc = (0.42, row_id - 0.18) if has_s else (0.72, float(row_id))
        y_lo, y_hi = yc - h / 2.0, yc + h / 2.0
        last_x = -math.inf
        for (ps, pe, pk), (ns, ne, nk) in zip(clipped, clipped[1:], strict=False):
            gap_px = (ns - pe) * px_per_us
            if not (-1e-6 <= gap_px < 2.2):
                continue
            if pk != nk and not is_zoom:
                continue
            local_px = min(pe - ps, ne - ns) * px_per_us
            if local_px < 3.4:
                continue
            x_cut = min(max(0.5 * (pe + ns), x0_ax), x1_ax)
            if local_px >= 12.0:
                min_gap, bkt = 6.0, t_sep_wide
            elif local_px >= 5.5:
                min_gap, bkt = 4.2, t_sep_med
            else:
                min_gap, bkt = 3.4, t_sep_compact
            if (x_cut - last_x) * px_per_us >= min_gap:
                bkt.append([(x_cut, y_lo), (x_cut, y_hi)])
                last_x = x_cut
    if t_sep_wide:
        ax.add_collection(LineCollection(
            t_sep_wide, colors="#FFFFFF",
            linewidths=1.55 if is_zoom else 1.35, zorder=2.085,
        ))
    if t_sep_med:
        ax.add_collection(LineCollection(
            t_sep_med, colors="#FFFFFF",
            linewidths=1.05 if is_zoom else 0.90, zorder=2.085,
        ))
    if t_sep_compact:
        ax.add_collection(LineCollection(
            t_sep_compact, colors="#FFFFFF",
            linewidths=0.65, alpha=0.88, zorder=2.085,
        ))


def _draw_folded_envelopes(
    ax: Any,
    panel: Panel,
    px_per_us: float,
    *,
    has_sub_strip: Callable[[int], bool],
) -> None:
    """Draw folded Panel C CTA capsule outlines and anti-fusion wave separators."""
    from matplotlib.collections import LineCollection

    x0_ax, x1_ax = panel.span
    by_row_env: dict[int, list[tuple[float, float]]] = {}
    capsule_segs_by_row: dict[int, list[tuple[float, float]]] = {}
    for row_r, _cid, c_s, c_e in panel.cta_envelopes:
        a_c, b_c = max(x0_ax, c_s), min(x1_ax, c_e)
        if b_c <= a_c:
            continue
        by_row_env.setdefault(row_r, []).append((a_c, b_c))
        if (b_c - a_c) * px_per_us >= 6.0:
            capsule_segs_by_row.setdefault(row_r, []).append((a_c, b_c - a_c))

    for row_r, segs_r in capsule_segs_by_row.items():
        has_s = has_sub_strip(row_r)
        eh, ey = (0.46, row_r - 0.17) if has_s else (0.74, float(row_r))
        ax.broken_barh(
            segs_r, (ey - eh / 2.0, eh),
            facecolors="none", edgecolors="#334155", linewidth=0.68, zorder=3.55,
        )

    sep_wide: list[list[tuple[float, float]]] = []
    sep_narrow: list[list[tuple[float, float]]] = []
    sep_dense: list[list[tuple[float, float]]] = []
    for row_r, env_list in by_row_env.items():
        if len(env_list) < 2:
            continue
        env_list.sort(key=lambda iv: (iv[0], iv[1]))
        has_s = has_sub_strip(row_r)
        eh, ey = (0.46, row_r - 0.17) if has_s else (0.74, float(row_r))
        y_lo, y_hi = ey - eh / 2.0 - 0.02, ey + eh / 2.0 + (0.005 if has_s else 0.02)
        last_x = -math.inf
        for (prev_s, prev_e), (next_s, next_e) in zip(env_list, env_list[1:], strict=False):
            if (next_s - prev_e) * px_per_us >= 6.0:
                continue
            x_cut = min(max(0.5 * (prev_e + next_s), x0_ax), x1_ax)
            local_px = min(prev_e - prev_s, next_e - next_s) * px_per_us
            if local_px >= 10.0:
                min_gap_px, bucket = 6.0, sep_wide
            elif local_px >= 4.5:
                min_gap_px, bucket = 4.0, sep_narrow
            else:
                min_gap_px, bucket = 3.0, sep_dense
            if (x_cut - last_x) * px_per_us >= min_gap_px:
                bucket.append([(x_cut, y_lo), (x_cut, y_hi)])
                last_x = x_cut
    if sep_wide:
        ax.add_collection(LineCollection(
            sep_wide, colors="#FFFFFF", linewidths=2.0, zorder=3.65,
        ))
        ax.add_collection(LineCollection(
            sep_wide, colors="#0F172A", linewidths=0.95, zorder=3.75,
        ))
    if sep_narrow:
        ax.add_collection(LineCollection(
            sep_narrow, colors="#FFFFFF", linewidths=1.1, zorder=3.65,
        ))
        ax.add_collection(LineCollection(
            sep_narrow, colors="#0F172A", linewidths=0.65, zorder=3.75,
        ))
    if sep_dense:
        ax.add_collection(LineCollection(
            sep_dense, colors="#0F172A", linewidths=0.50, alpha=0.75, zorder=3.75,
        ))


def _draw_warp_panel(
    ax: Any, panel: Panel, probe: ProbeSpec, colours: list[tuple[float, float, float]],
    *, is_zoom: bool, yt_fs: float, plot_w_px: float,
    xlim_span: tuple[float, float] | None = None,
    save_dpi: float | None = None,
    allow_ribbons: bool = True,
) -> None:
    """Shared renderer for Panel C (unfolded warps or folded CTA/lane tracks) and Panel D."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle

    n_rows = len(panel.rows)
    strip_by_row = {s.row: s for s in panel.async_strips}
    rail_rows_all = {r for r, _, _ in panel.async_rail_spans}
    bars = panel.bars
    main_bar_rows_draw = set(bars["row"][bars["kind"] >= 0].tolist()) if len(bars) else set()
    x0_ax, x1_ax = panel.span
    x_span = max(x1_ax - x0_ax, 1e-9)
    eff_xlim = _eff_xlim(panel.span, xlim_span)
    disp_span = max(eff_xlim[1] - eff_xlim[0], 1e-9)
    px_per_us = plot_w_px / disp_span
    # The full-core activity union row (extreme-concurrency serial chain) sits above row 0 and
    # widens the y-span, so ribbon pixel budgets must divide by the real span, not the row count.
    core_row_y, core_row_h = -1.25, 0.62
    top_ylim = -1.9 if panel.core_activity else -0.5
    ylim_span = max(n_rows, 1) - 0.5 - top_ylim

    def _has_sub_strip(row_id: int) -> bool:
        st = strip_by_row.get(row_id)
        if st is not None:
            return not st.pure_async
        return row_id in rail_rows_all and row_id in main_bar_rows_draw

    # 0a. Pale grey backdrop strictly for unobserved warp rows (explicit idle stays white);
    #     Panel D probed-but-idle-in-window rows stay pure white with a subtle dashed centerline.
    if panel.unobserved_rows and x1_ax > x0_ax:
        for r in sorted(panel.unobserved_rows):
            ax.add_patch(Rectangle(
                (x0_ax, r - 0.46), x1_ax - x0_ax, 0.92,
                facecolor=UNOBSERVED_BG, edgecolor="none", zorder=0.3,
            ))
    if is_zoom and panel.idle_in_window_rows and x1_ax > x0_ax:
        for r in sorted(panel.idle_in_window_rows):
            ax.plot(
                [x0_ax, x1_ax], [r, r], color="#CBD5E1",
                linestyle=(0, (3, 3)), linewidth=0.85, zorder=0.8,
            )

    # 0b. Subtle gridlines & slot dividers (or CTA envelopes on folded Panel C)
    if n_rows <= 32:
        for r in range(n_rows):
            ax.axhline(r + 0.5, color="#F1F5F9", linewidth=0.45, zorder=0.5)
    if not panel.folded and panel.n_slots >= 2 and panel.slot_size > 0:
        for slot_idx in range(1, panel.n_slots):
            ax.axhline(
                slot_idx * panel.slot_size - 0.5, color="#94A3B8", linewidth=0.95, zorder=1.2
            )
    if panel.folded and panel.cta_envelopes:
        for row_r, _cid, c_s, c_e in panel.cta_envelopes:
            a_c, b_c = max(x0_ax, c_s), min(x1_ax, c_e)
            if b_c > a_c:
                has_s = _has_sub_strip(row_r)
                eh, ey = (0.46, row_r - 0.17) if has_s else (0.74, float(row_r))
                ax.broken_barh(
                    [(a_c, b_c - a_c)], (ey - eh / 2.0, eh),
                    facecolors="#F1F5F9", edgecolors="none", linewidth=0.0, zorder=1.1,
                )

    # 0c. Full-core activity union row above the serial chain's real warp rows. It carries the
    #     busy time of CTAs that span the representative chain and can never be gap-filled into
    #     the warp rows, so the core's whole life is never left blank. A crisp divider separates
    #     it from the W00..W{n-1} rows below; Panel D still magnifies only the representative CTA.
    if panel.core_activity and x1_ax > x0_ax:
        core_by_col: dict[Any, list[tuple[float, float]]] = {}
        for c_s, c_e, c_k in panel.core_activity:
            a_c, b_c = max(x0_ax, c_s), min(x1_ax, c_e)
            if b_c <= a_c:
                continue
            col = colours[c_k] if 0 <= c_k < len(colours) else "#64748B"
            core_by_col.setdefault(col, []).append((a_c, b_c - a_c))
        for col, segs_c in core_by_col.items():
            ax.broken_barh(
                segs_c, (core_row_y - core_row_h / 2.0, core_row_h),
                facecolors=col, edgecolors="none", linewidth=0.0, zorder=2.0,
            )
        ax.axhline(-0.62, color="#94A3B8", linewidth=1.0, zorder=1.3)

    # 1. Main region bars (zero `///` hatching) + async WAIT sub-bars
    row_tot_dur: dict[int, float] = {}
    dense_rows: set[int] = set()  # rows whose raw bars are replaced by aggregated runs
    ribbon_rows: set[int] = set()  # subset of dense_rows that actually painted a ribbon
    if not is_zoom and not panel.folded and len(bars):
        pos_b = bars[bars["kind"] >= 0]
        for r_i, d_i in zip(
            pos_b["row"].tolist(), (pos_b["end"] - pos_b["start"]).tolist(), strict=True
        ):
            row_tot_dur[r_i] = row_tot_dur.get(r_i, 0.0) + max(0.0, d_i)
        if allow_ribbons and panel.zoom_span is not None and len(pos_b):
            gap_tol = 1.5 / max(px_per_us, 1e-6)
            for row_id in np.unique(pos_b["row"]).tolist():
                sub_r = pos_b[pos_b["row"] == row_id]
                if len(sub_r) < PANEL_C_DENSE_MIN_BARS:
                    continue
                durs_r = np.maximum(0.0, sub_r["end"] - sub_r["start"])
                widths_r = durs_r * px_per_us
                med_px = float(np.median(widths_r))
                tot_w = float(widths_r.sum())
                wide_thresh = 2.0 * PANEL_C_DENSE_MAX_MED_PX
                wide_share = (
                    float(widths_r[widths_r >= wide_thresh].sum()) / tot_w
                    if tot_w > 0.0
                    else 0.0
                )
                if med_px >= PANEL_C_DENSE_MAX_MED_PX or wide_share > 0.5:
                    continue
                has_s = _has_sub_strip(row_id)
                h, yc = (0.42, row_id - 0.18) if has_s else (0.72, float(row_id))
                sparse_runs, ribbons = _aggregate_dense_row_ribbon(
                    sub_r, colours, n_bins=PANEL_C_DENSE_BINS, gap_tol=gap_tol,
                    height_px=_ribbon_target_height_px(ax, h, ylim_span, save_dpi=save_dpi),
                )
                if not sparse_runs and not ribbons:
                    continue
                dense_rows.add(row_id)
                if ribbons:
                    ribbon_rows.add(row_id)
                yrange = (yc - h / 2.0, h)
                by_kind: dict[int, list[tuple[float, float]]] = {}
                for a_r, c_r, k_r in sparse_runs:
                    by_kind.setdefault(k_r, []).append((a_r, c_r - a_r))
                for k_r, segs_k in by_kind.items():
                    ax.broken_barh(
                        segs_k, yrange, facecolors=colours[k_r],
                        edgecolors="none", linewidth=0.0, zorder=2.0,
                    )
                    if probe.regions[k_r].waiting and h >= 0.30 and n_rows <= 24:
                        wide_segs = [(s, d) for s, d in segs_k if d * px_per_us >= 4.0]
                        if wide_segs:
                            ax.broken_barh(
                                wide_segs, (yc + h / 2.0 - 0.06, 0.06),
                                facecolors="#A87E45", edgecolors="none", linewidth=0.0, zorder=2.05,
                            )
                for seg_s, seg_e, rgba in ribbons:
                    ax.imshow(
                        rgba,
                        aspect="auto",
                        interpolation="nearest",
                        extent=(seg_s, seg_e, yc + h / 2.0, yc - h / 2.0),
                        zorder=2.0,
                    )

    if len(bars):
        # Pre-index sorted level-0 bar starts per row so sliver/sparse widening never overwrites a
        # subsequent stage on the same row or pulls off-window events into view.
        nonwait_starts_by_row: dict[int, np.ndarray] = {}
        any_starts_by_row: dict[int, np.ndarray] = {}
        if not panel.folded:
            lvl0_pos = bars[(bars["level"] == 0) & (bars["kind"] >= 0)]
            if len(lvl0_pos):
                for r_all in np.unique(lvl0_pos["row"]).tolist():
                    any_starts_by_row[int(r_all)] = np.sort(
                        lvl0_pos["start"][lvl0_pos["row"] == r_all]
                    )
                nw_mask = np.array(
                    [not bool(probe.regions[int(k)].waiting) for k in lvl0_pos["kind"].tolist()],
                    dtype=bool,
                )
                lvl0_nw = lvl0_pos[nw_mask]
                for r_nw in np.unique(lvl0_nw["row"]).tolist():
                    s_nw = lvl0_nw["start"][lvl0_nw["row"] == r_nw]
                    nonwait_starts_by_row[int(r_nw)] = np.sort(s_nw)

        def _row_cap_ends(
            row_i: int, ends_arr: np.ndarray, *, nonwait_only: bool
        ) -> np.ndarray:
            src_map = nonwait_starts_by_row if nonwait_only else any_starts_by_row
            s_sorted = src_map.get(row_i)
            if s_sorted is None or not len(s_sorted):
                return np.full(len(ends_arr), x1_ax, dtype=np.float64)
            nxt_idx = np.searchsorted(s_sorted, ends_arr, side="left")
            nxt_pos = np.minimum(nxt_idx, len(s_sorted) - 1)
            nxt_cap = np.where(nxt_idx < len(s_sorted), s_sorted[nxt_pos], x1_ax)
            return np.minimum(x1_ax, np.maximum(ends_arr, nxt_cap))

        for level in np.unique(bars["level"]):
            for kind in np.unique(bars["kind"][(bars["level"] == level) & (bars["kind"] >= 0)]):
                these = bars[(bars["level"] == level) & (bars["kind"] == kind)]
                is_wait = bool(probe.regions[kind].waiting)
                z_base = 2.0 + 0.1 * int(level) + (0.0 if is_wait else 0.015)
                edge_col = "#9C7A4C" if is_wait else "#334155"
                for row_id in np.unique(these["row"]).tolist():
                    if row_id in dense_rows:
                        continue
                    sub = these[these["row"] == row_id]
                    has_s = _has_sub_strip(row_id)
                    if panel.folded:
                        h, yc = (0.42, row_id - 0.16) if has_s else (0.64, float(row_id))
                    elif has_s:
                        h, yc = max(0.16, 0.42 - 0.08 * int(level)), row_id - 0.18
                    else:
                        h, yc = max(0.24, 0.72 - 0.14 * int(level)), float(row_id)
                    starts, ends = sub["start"], sub["end"]
                    durs = ends - starts
                    yrange = (yc - h / 2.0, h)
                    vis = (durs > 0.0) & (starts < x1_ax) & (ends > x0_ax)
                    n_vis = max(1, int(vis.sum()))
                    pitch_px = plot_w_px / n_vis
                    min_sliver = (
                        (not panel.folded)
                        and int(level) == 0
                        and (not is_wait)
                        and pitch_px >= 4.0
                    )
                    if min_sliver and vis.any():
                        cap_nw = _row_cap_ends(int(row_id), ends, nonwait_only=True)
                        min_us = 1.35 / max(px_per_us, 1e-6)
                        eff_ends = np.where(
                            vis, np.maximum(ends, np.minimum(starts + min_us, cap_nw)), ends
                        )
                        eff_durs = eff_ends - starts
                    else:
                        eff_durs = durs
                    if is_zoom:
                        wide = (eff_durs * px_per_us) >= 6.0
                        if wide.any():
                            ax.broken_barh(
                                list(zip(starts[wide], eff_durs[wide], strict=True)), yrange,
                                facecolors=colours[kind], edgecolors=edge_col,
                                linewidth=0.45 if is_wait else 0.35, zorder=z_base,
                            )
                        if (~wide).any():
                            ax.broken_barh(
                                list(zip(starts[~wide], eff_durs[~wide], strict=True)), yrange,
                                facecolors=colours[kind], edgecolors="none",
                                linewidth=0.0, zorder=z_base,
                            )
                    else:
                        sparse = (
                            not panel.folded
                            and int(level) == 0
                            and row_tot_dur.get(row_id, x_span) < 0.01 * x_span
                        )
                        if sparse and vis.any():
                            cap_any = _row_cap_ends(int(row_id), ends, nonwait_only=False)
                            sp_us = 3.2 / max(px_per_us, 1e-6)
                            cur_ends = starts + eff_durs
                            sp_ends = np.where(
                                vis,
                                np.maximum(cur_ends, np.minimum(starts + sp_us, cap_any)),
                                cur_ends,
                            )
                            draw_durs = sp_ends - starts
                        else:
                            draw_durs = eff_durs
                        ax.broken_barh(
                            list(zip(starts, draw_durs, strict=True)), yrange,
                            facecolors=colours[kind],
                            edgecolors=edge_col if sparse else "none",
                            linewidth=0.55 if sparse else 0.0, zorder=z_base,
                        )
                    if is_wait and h >= 0.30 and (is_zoom or n_rows <= 24):
                        wide_w = (durs * px_per_us) >= 4.0
                        if wide_w.any():
                            ax.broken_barh(
                                list(zip(starts[wide_w], durs[wide_w], strict=True)),
                                (yc + h / 2.0 - 0.06, 0.06), facecolors="#A87E45",
                                edgecolors="none", linewidth=0.0, zorder=z_base + 0.05,
                            )

        # 1a. Crisp per-tile anti-fusion white dividers on unfolded rows (Panel C & Panel D)
        if not panel.folded and x1_ax > x0_ax:
            _draw_tile_separators(
                ax, panel, probe, bars, dense_rows, px_per_us,
                is_zoom=is_zoom, has_sub_strip=_has_sub_strip,
            )

        waits = bars[bars["kind"] == WAIT]
        if len(waits):
            for row_id in np.unique(waits["row"]).tolist():
                sub = waits[waits["row"] == row_id]
                has_s = _has_sub_strip(row_id)
                if panel.folded:
                    wh, wy = (0.42, row_id - 0.16) if has_s else (0.64, float(row_id))
                elif has_s:
                    wh, wy = 0.42, row_id - 0.18
                else:
                    wh, wy = 0.72, float(row_id)
                ax.broken_barh(
                    list(zip(sub["start"], sub["end"] - sub["start"], strict=True)),
                    (wy - wh / 2.0, wh), facecolors="#475569", edgecolors="none",
                    linewidth=0.0, zorder=3.0,
                )

    # 1b. Foreground CTA capsule outlines & anti-fusion wave separators on folded Panel C
    if panel.folded and panel.cta_envelopes:
        _draw_folded_envelopes(ax, panel, px_per_us, has_sub_strip=_has_sub_strip)

    # 2. Lower async depth strip + adaptive LOD indigo ▼ issue pins
    pin_stems, pin_x, pin_y, tick_segs = [], [], [], []
    min_pin_gap = disp_span * ((10.5 if is_zoom else 26.0) / max(plot_w_px, 400.0))
    min_tick_gap = disp_span * (3.0 / max(plot_w_px, 400.0))

    if panel.async_rail_spans and x1_ax > x0_ax:
        rail_by_row: dict[int, list[tuple[float, float]]] = {}
        for r, s0, s1 in panel.async_rail_spans:
            a, b = max(x0_ax, s0), min(x1_ax, s1)
            if b > a:
                rail_by_row.setdefault(r, []).append((a, b - a))
        for r, spans_r in rail_by_row.items():
            st = strip_by_row.get(r)
            pure_r = st.pure_async if st is not None else r not in main_bar_rows_draw
            y_top_r, y_bot_r = (r - 0.36, r + 0.36) if pure_r else (r + 0.07, r + 0.39)
            ax.broken_barh(
                spans_r, (y_top_r, y_bot_r - y_top_r),
                facecolors=ASYNC_RAIL_BG, edgecolors=ASYNC_RAIL_EDGE, lw=0.35, zorder=1.5,
            )

    for strip in panel.async_strips:
        r = strip.row
        y_top, y_bot = (r - 0.36, r + 0.36) if strip.pure_async else (r + 0.07, r + 0.39)
        sub_h = y_bot - y_top
        if any(d > 0 for _, _, d in strip.segments):
            by_col: dict[str, list[tuple[float, float]]] = {}
            for s0, s1, d in strip.segments:
                a, b = max(x0_ax, s0), min(x1_ax, s1)
                if b <= a or d <= 0:
                    continue
                col = _depth_color(d)
                by_col.setdefault(col, []).append((a, b - a))
                if is_zoom and (b - a) * px_per_us >= (18.0 + (7.0 if d >= 10 else 0.0)):
                    rr, gg, bb = _hex_to_rgb_u8(col)
                    t_col = (
                        "#FFFFFF" if (0.299 * rr + 0.587 * gg + 0.114 * bb) < 145.0 else "#0F172A"
                    )
                    ax.text(
                        0.5 * (a + b), 0.5 * (y_top + y_bot), str(d), ha="center", va="center",
                        fontsize=7.5 if strip.pure_async else 6.5, fontweight="bold",
                        color=t_col, zorder=4.8, clip_on=True,
                    )
            for col, spans in by_col.items():
                ax.broken_barh(spans, (y_top, sub_h), facecolors=col, linewidth=0.0, zorder=2.5)

        ts_all = strip.issues
        if ts_all:
            gaps = sorted(ts_all[i] - ts_all[i - 1] for i in range(1, len(ts_all)))
            med_gap = gaps[len(gaps) // 2] if gaps else x_span
            dense = (len(ts_all) > (120 if is_zoom else 40)) or (med_gap < min_pin_gap)
            stem_top = y_top if strip.pure_async else (y_top - 0.04)
            marker_y = y_top + (0.02 if strip.pure_async else -0.02)
            last_pin_t, last_tick_t, placed = -math.inf, -math.inf, 0
            cap = 120 if is_zoom else 45
            for idx_t, tv in enumerate(ts_all):
                is_head = idx_t == 0 or (tv - ts_all[idx_t - 1]) > max(2.2 * med_gap, min_pin_gap)
                can_pin = (tv - last_pin_t) >= min_pin_gap * 0.92
                if placed < cap and can_pin and ((not dense) or is_zoom or is_head):
                    pin_stems.append([(tv, stem_top), (tv, y_bot)])
                    pin_x.append(tv)
                    pin_y.append(marker_y)
                    last_pin_t = last_tick_t = tv
                    placed += 1
                elif (tv - last_tick_t) >= min_tick_gap:
                    tick_segs.append([(tv, y_top), (tv, y_top + sub_h * 0.48)])
                    last_tick_t = tv

    if tick_segs:
        ax.add_collection(LineCollection(
            tick_segs, colors=ASYNC_PIN_COLOR, linewidths=0.45, alpha=0.60, zorder=3.8
        ))
    if pin_stems:
        ax.add_collection(LineCollection(
            pin_stems, colors=ASYNC_PIN_COLOR, linewidths=0.70, alpha=0.88, zorder=4.2
        ))
        ax.scatter(
            pin_x, pin_y, marker="v", s=28 if is_zoom else 18, color=ASYNC_PIN_COLOR,
            edgecolors="#FFFFFF", linewidths=0.45, zorder=4.5, clip_on=True,
        )

    # 3. Kernel-end hairline & bold halo zoom highlight box (slot-focused when folded!)
    if not is_zoom and panel.span[1] > panel.span[0]:
        ax.axvline(
            panel.span[1], color="#64748B", linestyle="--", linewidth=0.8, alpha=0.75, zorder=3
        )
    if not is_zoom and panel.zoom_span is not None and n_rows > 0:
        z0, z1 = panel.zoom_span
        sel_env = next(
            ((sp, cs, ce) for sp, cid, cs, ce in panel.cta_envelopes if cid == panel.zoom_cta),
            None,
        )
        if panel.folded and sel_env is not None:
            sel_slot, sel_cs, sel_ce = sel_env
            for zv in (z0, z1):
                ax.axvline(
                    zv, color=ZOOM_ACCENT, linestyle="--", linewidth=0.9, alpha=0.55, zorder=4.5
                )
            box_s, box_e = max(z0, sel_cs), min(z1, sel_ce)
            if box_e > box_s:
                _draw_zoom_box(ax, box_s, box_e, sel_slot - 0.44, 0.88, lw=1.85, fill=True)
        elif not panel.folded and panel.n_slots >= 2 and panel.slot_size > 0 and sel_env:
            sel_slot, sel_cs, sel_ce = sel_env
            for zv in (z0, z1):
                ax.axvline(zv, color=ZOOM_ACCENT, ls="--", lw=0.85, alpha=0.45, zorder=4.5)
            box_s, box_e = max(z0, sel_cs), min(z1, sel_ce)
            if box_e > box_s:
                _draw_zoom_box(
                    ax, box_s, box_e, sel_slot * panel.slot_size - 0.46, panel.slot_size - 0.08,
                    lw=1.75, fill=False,
                )
        else:
            _draw_zoom_box(ax, z0, z1, -0.5, n_rows, lw=1.55, fill=False)

    ax.set_ylim(max(n_rows, 1) - 0.5, top_ylim)
    t_locs, t_lbls = _select_warp_yticks(
        panel.rows, panel.row_roles, n_slots=panel.n_slots, slot_size=panel.slot_size
    )
    if panel.core_activity and panel.core_activity_label:
        t_locs = [core_row_y, *t_locs]
        t_lbls = [panel.core_activity_label, *t_lbls]
    if t_locs:
        ax.set_yticks(t_locs, t_lbls, fontsize=yt_fs)
    else:
        ax.set_yticks([])
    ax.set_xlim(*eff_xlim)
    ax.tick_params(axis="x", labelsize=8.3, colors="#334155")
    ax.tick_params(axis="y", colors="#334155")
    ax.set_ylabel(panel.y_label, fontsize=9.1, fontweight="bold", color="#1E293B")
    x_label_text = panel.x_label
    if not is_zoom and not panel.folded and ribbon_rows:
        binned_rng = _format_binned_row_ranges(sorted(ribbon_rows), panel.rows)
        binned_note = f"stage-share ribbon on {binned_rng} (raw events in D)"
        x_label_text = f"{x_label_text} · {binned_note}" if x_label_text else binned_note
    ax.set_xlabel(x_label_text, fontsize=8.8, fontweight="bold", color="#1E293B")
    for s in ("top", "right"):
        ax.spines[s].set_color("#E2E8F0")
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#94A3B8")
    ax.set_title(
        panel.title, loc="center", fontsize=10.4, fontweight="bold",
        color=ZOOM_ACCENT if is_zoom else "#0F172A", pad=6,
    )
