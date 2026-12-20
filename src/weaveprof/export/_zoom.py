"""The enlarged warp views: Panel C/D rendering and micro-zoom selection.

Responsible for: drawing a warp panel (rows, bars, wait bands, async strips, zoom box),
building Panel D for one CTA, and deciding which steady-state window to enlarge.
Not responsible for: choosing which SM/CTA the caller asked for (the package does that).
"""

import bisect
import math
from collections.abc import Sequence

import numpy as np

from weaveprof.export._async import (
    _analyze_async_ops,
    _AsyncAnalysis,
    _dedup_times,
    _is_explicit_idle,
    _merge_rail_spans,
    _merged_intervals_us,
    _reconstruct_async_strips,
)
from weaveprof.export._panel_b import (
    PANEL_C_FOLD_THRESHOLD,
    Panel,
    _accumulate_intervals,
    _executions,
    _places,
)
from weaveprof.export._typography import (
    _build_warp_rows,
    _format_duration_us,
    _format_span_us,
    _median_gap_px,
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
