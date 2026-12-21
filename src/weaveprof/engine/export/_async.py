"""Async issue/wait analysis and in-flight depth strips.

Responsible for: pairing issues with waits, rejecting causally impossible pairs,
computing per-warp in-flight depth segments, and reconstructing the strip/rail data.
Not responsible for: drawing the strips, or choosing which CTA to show.
"""

from collections import namedtuple
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from weaveprof.engine.formats.probe import ProbeSpec
from weaveprof.engine.model import (
    CROSS_WARP_JITTER_NS,
    Timeline,
    async_pair_causal,
    local_async_ctas,
)


@dataclass(frozen=True)
class AsyncStrip:
    """In-flight async depth ribbon + issue pin timestamps for one warp/slot row."""

    row: int
    segments: tuple[tuple[float, float, int], ...]
    issues: tuple[float, ...]
    avg_depth: float
    max_depth: int
    op_count: int
    pure_async: bool = False


# --- Async depth reconstruction ----------------------------------------------


def _compute_depth_segments(
    intervals: Sequence[tuple[float, float]],
) -> tuple[list[tuple[float, float, int]], float, int]:
    events: list[tuple[float, int]] = []
    for s, e in intervals:
        if e > s:
            events.append((s, 1))
            events.append((e, -1))
    if not events:
        return [], 0.0, 0
    events.sort(key=lambda x: (x[0], x[1]))
    segs: list[tuple[float, float, int]] = []
    depth, prev_t = 0, events[0][0]
    weighted, active_dur, max_d = 0.0, 0.0, 0
    i, n_ev = 0, len(events)
    while i < n_ev:
        t = events[i][0]
        if t > prev_t and depth > 0:
            dt = t - prev_t
            if segs and segs[-1][2] == depth and abs(segs[-1][1] - prev_t) < 1e-9:
                segs[-1] = (segs[-1][0], t, depth)
            else:
                segs.append((prev_t, t, depth))
            weighted += dt * depth
            active_dur += dt
            max_d = max(max_d, depth)
        while i < n_ev and events[i][0] == t:
            depth += events[i][1]
            i += 1
        prev_t = t
    return segs, (weighted / active_dur) if active_dur > 0.0 else 0.0, max_d


def _merge_cta_depth_segments(
    per_cta_segs: Sequence[Sequence[tuple[float, float, int]]],
) -> list[tuple[float, float, int]]:
    events: list[tuple[float, int, int]] = []
    for segs in per_cta_segs:
        for s, e, d in segs:
            if e > s and d > 0:
                events.append((s, 1, d))
                events.append((e, -1, d))
    if not events:
        return []
    events.sort(key=lambda x: (x[0], x[1]))
    out: list[tuple[float, float, int]] = []
    active: dict[int, int] = {}
    prev_t = events[0][0]
    i, n_ev = 0, len(events)
    while i < n_ev:
        t = events[i][0]
        if t > prev_t and active:
            cur_max = max(active)
            if out and out[-1][2] == cur_max and abs(out[-1][1] - prev_t) < 1e-9:
                out[-1] = (out[-1][0], t, cur_max)
            else:
                out.append((prev_t, t, cur_max))
        while i < n_ev and events[i][0] == t:
            _, kind, d = events[i]
            if kind == 1:
                active[d] = active.get(d, 0) + 1
            else:
                rem = active.get(d, 0) - 1
                if rem <= 0:
                    active.pop(d, None)
                else:
                    active[d] = rem
            i += 1
        prev_t = t
    return out


def _dedup_times(times: Sequence[float], min_gap_us: float = 0.001) -> tuple[float, ...]:
    if not times:
        return ()
    ordered = sorted(times)
    out = [ordered[0]]
    for t in ordered[1:]:
        if (t - out[-1]) >= min_gap_us:
            out.append(t)
    return tuple(out)


def _async_op_name(probe: ProbeSpec, op_ref: str) -> str:
    tail = op_ref.rsplit("/", 1)[-1]
    if op_ref.startswith("/async/") and tail.isdigit() and int(tail) < len(probe.async_ops):
        return probe.async_ops[int(tail)].name
    return tail or "async"


_PairedIssue = namedtuple(
    "_PairedIssue",
    "op_ref cta pseg t_us max_we has_cross prod_warp cons_warps",
)


@dataclass(frozen=True)
class _AsyncAnalysis:
    op_order: tuple[str, ...]
    op_names: Mapping[str, str]
    issues: tuple[_PairedIssue, ...]
    valid_xwarp_ctas: Mapping[str, frozenset[int]]
    xwarp_by_op_cta: Mapping[tuple[str, int], tuple[frozenset[int], frozenset[int]]]
    valid_local_by_cta: Mapping[int, frozenset[int]]
    invalid_local_by_cta: Mapping[int, frozenset[int]]
    valid_all_ctas: frozenset[int]
    invalid_any_ctas: frozenset[int]
    local_op_ctas: frozenset[tuple[str, int]] = frozenset()

    def xwarp_ops_for(
        self, ctas: set[int]
    ) -> list[tuple[str, str, tuple[int, ...], tuple[int, ...]]]:
        prod_by_op: dict[str, set[int]] = {}
        cons_by_op: dict[str, set[int]] = {}
        for (op_ref, cta), (pw, cw) in self.xwarp_by_op_cta.items():
            if cta in ctas:
                prod_by_op.setdefault(op_ref, set()).update(pw)
                cons_by_op.setdefault(op_ref, set()).update(cw)
        return [
            (r, self.op_names[r], tuple(sorted(prod_by_op[r])), tuple(sorted(cons_by_op[r])))
            for r in self.op_order
            if r in prod_by_op
        ]


def _analyze_async_ops(
    timeline: Timeline, probe: ProbeSpec, target_ctas: set[int]
) -> _AsyncAnalysis:
    """Single-pass per-(op, CTA, slot, k) pairing reused across layout, Panel C, and Panel D."""
    all_ops = set(timeline.issues) | {
        ref.split("/wait/", 1)[0] for ref in timeline.spans if "/wait/" in ref
    }
    if not target_ctas or not all_ops:
        return _AsyncAnalysis((), {}, (), {}, {}, {}, {}, frozenset(), frozenset())
    wpc = max(1, timeline.warps_per_cta)
    target_list = list(target_ctas)
    op_order = tuple(sorted(
        all_ops,
        key=lambda r: (int(t), r) if (t := r.rsplit("/", 1)[-1]).isdigit() else (10**9, r),
    ))
    op_names = {ref: _async_op_name(probe, ref) for ref in op_order}
    paired_all: list[_PairedIssue] = []
    valid_xwarp: dict[str, set[int]] = {}
    xwarp_warps: dict[tuple[str, int], tuple[set[int], set[int]]] = {}
    valid_local: dict[int, set[int]] = {}
    invalid_local: dict[int, set[int]] = {}
    valid_any: set[int] = set()
    invalid_any: set[int] = set()
    local_op_ctas_all: set[tuple[str, int]] = set()

    for op_ref in op_order:
        iss_arr = timeline.issues.get(op_ref)
        keep_i = (
            np.isin(iss_arr["segment"] // wpc, target_list)
            if (iss_arr is not None and len(iss_arr))
            else np.zeros(0, bool)
        )
        wait_parts = [
            arr for ref, arr in timeline.spans.items() if ref.startswith(op_ref + "/wait/")
        ]
        waits_all = (
            np.concatenate(wait_parts) if wait_parts else np.zeros(0, dtype=np.dtype([]))
        )
        keep_w = (
            np.isin(waits_all["segment"] // wpc, target_list)
            if len(waits_all)
            else np.zeros(0, bool)
        )
        if not keep_i.any():
            if keep_w.any():
                for seg in np.unique(waits_all["segment"][keep_w]).tolist():
                    cta_b = int(seg) // wpc
                    invalid_any.add(cta_b)
                    invalid_local.setdefault(cta_b, set()).add(int(seg) % wpc)
            continue
        assert iss_arr is not None
        sub_i = iss_arr[keep_i]
        sub_i = sub_i[np.lexsort((sub_i["time"], sub_i["slot"], sub_i["segment"] // wpc))]

        # Pairing and causality stay in the raw ns the records were decoded in, the same
        # unit and the same jitter slack decode's statistics use: converting to µs first
        # splits a pair that sits exactly on the 64 ns boundary between the two answers.
        issues_by_cs: dict[tuple[int, int], list[tuple[int, float]]] = {}
        issue_slots_by_cta: dict[int, dict[int, int]] = {}
        for seg, t_ns, slot in zip(
            sub_i["segment"].tolist(), sub_i["time"].tolist(), sub_i["slot"].tolist(), strict=True
        ):
            seg_i, cta, slot_i = int(seg), int(seg) // wpc, int(slot)
            issues_by_cs.setdefault((cta, slot_i), []).append((seg_i, float(t_ns)))
            sc_i = issue_slots_by_cta.setdefault(cta, {})
            sc_i[slot_i] = sc_i.get(slot_i, 0) + 1

        cons_info: dict[tuple[int, int, int], tuple[float, bool, set[int]]] = {}
        cons_local: dict[tuple[int, int, int, int], float] = {}
        local_ctas: frozenset[int] = frozenset()
        if keep_w.any():
            sub_w = waits_all[keep_w]
            sub_w = sub_w[np.lexsort((sub_w["start"], sub_w["segment"]))]
            waits_by_cws: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
            wait_slots_by_cta_seg: dict[int, dict[int, dict[int, int]]] = {}
            for seg, s_ns, e_ns, slot in zip(
                sub_w["segment"].tolist(), sub_w["start"].tolist(),
                sub_w["end"].tolist(), sub_w["slot"].tolist(), strict=True,
            ):
                cta, seg_i, slot_i = int(seg) // wpc, int(seg), int(slot)
                waits_by_cws.setdefault((cta, seg_i, slot_i), []).append(
                    (float(s_ns), float(e_ns))
                )
                ws_map = wait_slots_by_cta_seg.setdefault(cta, {}).setdefault(seg_i, {})
                ws_map[slot_i] = ws_map.get(slot_i, 0) + 1
            # Mode 1: per-warp private async queues (shared L4 predicate with decode.py).
            local_ctas = local_async_ctas(sub_w, sub_i, wpc)
            local_op_ctas_all.update((op_ref, c_l) for c_l in local_ctas)
            # Mode 2: CTA-shared / cross-warp async pairing (single producer or broadcast).
            valid_ctas = {
                cta
                for cta, seg_slots in wait_slots_by_cta_seg.items()
                if cta not in local_ctas
                and seg_slots
                and (i_slots := issue_slots_by_cta.get(cta))
                and all(ws_map == i_slots for ws_map in seg_slots.values())
            }
            causal_bad: set[int] = set()
            for (cta, wseg, slot), wlist in waits_by_cws.items():
                if cta not in valid_ctas or (cta, slot) not in issues_by_cs:
                    continue
                ilist = issues_by_cs[(cta, slot)]
                for k, (ws, we) in enumerate(wlist):
                    if k >= len(ilist) or not async_pair_causal(
                        ilist[k][1], ws, we, wseg == ilist[k][0],
                        jitter_ns=CROSS_WARP_JITTER_NS,
                    ):
                        causal_bad.add(cta)
                        break
            valid_ctas -= causal_bad
            for bad_c, seg_slots in wait_slots_by_cta_seg.items():
                if bad_c not in valid_ctas and bad_c not in local_ctas:
                    invalid_any.add(bad_c)
                    for bad_seg in seg_slots:
                        invalid_local.setdefault(bad_c, set()).add(bad_seg % wpc)
            for (cta, wseg, slot), wlist in waits_by_cws.items():
                if cta in local_ctas:
                    for k, (_ws, we) in enumerate(wlist):
                        cons_local[(cta, wseg, slot, k)] = we / 1e3
                    continue
                if cta not in valid_ctas or (cta, slot) not in issues_by_cs:
                    continue
                ilist = issues_by_cs[(cta, slot)]
                for k, (_ws, we) in enumerate(wlist):
                    pseg, _i_t = ilist[k]
                    key, is_cross, we_us = (cta, slot, k), (wseg != pseg), we / 1e3
                    if (prev := cons_info.get(key)) is None:
                        cons_info[key] = (we_us, is_cross, {wseg % wpc})
                    else:
                        prev[2].add(wseg % wpc)
                        cons_info[key] = (max(prev[0], we_us), prev[1] or is_cross, prev[2])

        loc_rank: dict[tuple[int, int, int], int] = {}
        for (cta, slot), ilist in issues_by_cs.items():
            is_loc = cta in local_ctas
            for k, (pseg, i_t) in enumerate(ilist):
                pw = pseg % wpc
                if is_loc:
                    kl = loc_rank.get((cta, pseg, slot), 0)
                    loc_rank[(cta, pseg, slot)] = kl + 1
                    we_l = cons_local.get((cta, pseg, slot, kl))
                    info = (we_l, False, {pw}) if we_l is not None else None
                else:
                    info = cons_info.get((cta, slot, k))
                if info is not None:
                    valid_any.add(cta)
                    if info[1]:
                        valid_xwarp.setdefault(op_ref, set()).add(cta)
                        xp, xc = xwarp_warps.setdefault((op_ref, cta), (set(), set()))
                        xp.add(pw)
                        xc.update(info[2])
                    else:
                        valid_local.setdefault(cta, set()).add(pw)
                else:
                    invalid_any.add(cta)
                    invalid_local.setdefault(cta, set()).add(pw)
                paired_all.append(_PairedIssue(
                    op_ref, cta, pseg, i_t / 1e3,
                    info[0] if info is not None else None,
                    info[1] if info is not None else False,
                    pw, tuple(sorted(info[2])) if info is not None else (),
                ))
    valid_local_clean = {
        c: frozenset(rem)
        for c, ws in valid_local.items()
        if (rem := ws - invalid_local.get(c, set()))
    }
    return _AsyncAnalysis(
        op_order,
        op_names,
        tuple(paired_all),
        {k: frozenset(v) for k, v in valid_xwarp.items()},
        {k: (frozenset(p), frozenset(c)) for k, (p, c) in xwarp_warps.items()},
        valid_local_clean,
        {k: frozenset(v) for k, v in invalid_local.items()},
        frozenset(valid_any - invalid_any),
        frozenset(invalid_any),
        frozenset(local_op_ctas_all),
    )


def _merge_rail_spans(
    spans: Sequence[tuple[int, float, float]],
) -> tuple[tuple[int, float, float], ...]:
    by_row: dict[int, list[tuple[float, float]]] = {}
    for r, s0, s1 in spans:
        if s1 > s0:
            by_row.setdefault(r, []).append((s0, s1))
    return tuple(
        (r, s0, s1)
        for r in sorted(by_row)
        for s0, s1 in _merged_intervals_us(by_row[r])
    )


def _reconstruct_async_strips(
    timeline: Timeline, row_of_segment: Mapping[int, int], main_bar_rows: set[int],
    clip_span: tuple[float, float] | None = None,
    analysis: _AsyncAnalysis | None = None, probe: ProbeSpec | None = None,
    invalid_ctas: frozenset[int] = frozenset(),
) -> tuple[AsyncStrip, ...]:
    """Reconstruct per-row async depth ribbons & issue pins with per-(op, CTA, slot, k) dedup."""
    if not row_of_segment or not timeline.issues:
        return ()
    wpc = max(1, timeline.warps_per_cta)
    target_ctas = {seg // wpc for seg in row_of_segment}
    if analysis is None:
        p_ref = probe if probe is not None else ProbeSpec.model_construct(async_ops=())
        analysis = _analyze_async_ops(timeline, p_ref, target_ctas)
    row_issues: dict[int, list[float]] = {}
    row_ops: dict[int, int] = {}
    row_cta_ivs: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
    invalid_row_ctas: set[tuple[int, int]] = set()
    for cta_b, ws_b in analysis.invalid_local_by_cta.items():
        if cta_b in target_ctas:
            for w_b in ws_b:
                if (r_b := row_of_segment.get(cta_b * wpc + w_b)) is not None:
                    invalid_row_ctas.add((r_b, cta_b))
    for iss in analysis.issues:
        if iss.cta not in target_ctas:
            continue
        r = row_of_segment.get(iss.pseg)
        if r is None:
            continue
        if clip_span is None or (clip_span[0] - 1e-6) <= iss.t_us <= (clip_span[1] + 1e-6):
            row_issues.setdefault(r, []).append(iss.t_us)
            row_ops[r] = row_ops.get(r, 0) + 1
        if iss.max_we is None:
            invalid_row_ctas.add((r, iss.cta))
        elif iss.max_we > iss.t_us:
            scope_id = iss.pseg if (iss.op_ref, iss.cta) in analysis.local_op_ctas else -1
            row_cta_ivs.setdefault((r, iss.cta, scope_id), []).append((iss.t_us, iss.max_we))

    row_cta_segs: dict[int, list[list[tuple[float, float, int]]]] = {}
    for (r, cta, _scope), ivs in row_cta_ivs.items():
        if (r, cta) in invalid_row_ctas or cta in invalid_ctas:
            continue
        segs_r, _, _ = _compute_depth_segments(ivs)
        if segs_r:
            row_cta_segs.setdefault(r, []).append(segs_r)

    strips: list[AsyncStrip] = []
    for r in sorted(set(row_cta_segs) | set(row_issues)):
        merged = _merge_cta_depth_segments(row_cta_segs.get(r, ()))
        if clip_span is not None:
            z0, z1 = clip_span
            merged = [
                (max(z0, a), min(z1, b), d)
                for a, b, d in merged
                if min(z1, b) > max(z0, a) + 1e-9
            ]
        weighted = sum((b - a) * d for a, b, d in merged)
        active_dur = sum(b - a for a, b, _ in merged)
        dedup_iss = _dedup_times(row_issues.get(r, ()), min_gap_us=0.001)
        if merged or dedup_iss:
            strips.append(
                AsyncStrip(
                    row=r,
                    segments=tuple(merged),
                    issues=dedup_iss,
                    avg_depth=(weighted / active_dur) if active_dur > 0.0 else 0.0,
                    max_depth=max((d for _, _, d in merged), default=0),
                    op_count=max(row_ops.get(r, 0), len(dedup_iss)),
                    pure_async=r not in main_bar_rows,
                )
            )
    return tuple(strips)


# --- Panel C & Panel D: representative SM, Fold-and-Focus & micro-zoom -------


def _merged_intervals_us(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    valid = sorted((float(s), float(e)) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: list[tuple[float, float]] = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def _is_explicit_idle(role: str) -> bool:
    low = role.strip().lower()
    return low == "idle" or low.endswith("_idle") or low.startswith("idle_")


def _async_wait_ops_by_warp(timeline: Timeline, ctas_list: Sequence[int]) -> dict[int, str]:
    """Map warp index -> async op name for warps that execute `/wait/` spans."""
    wpc = max(1, timeline.warps_per_cta)
    cta_set = set(ctas_list)
    found: dict[int, str] = {}
    for ref, arr in timeline.spans.items():
        if "/wait/" not in ref or not len(arr):
            continue
        op_name = ref.split("/wait/", 1)[0].rsplit("/", 1)[-1] or "async"
        for seg in np.unique(arr["segment"]).tolist():
            if (seg // wpc) in cta_set:
                found.setdefault(seg % wpc, op_name)
    return found
