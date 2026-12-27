"""Whether the decoded timeline is good enough to read a bottleneck from.

Responsible for: the diagnostic-quality grade and the reasons behind it.
Not responsible for: computing the metrics it grades.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from weaveprof.engine.decode._statistics import (
    _region,
    _warp_list,
)
from weaveprof.engine.decode._timeline import (
    _Facts,
)
from weaveprof.engine.formats.probe import (
    WarpRoleState,
    expand_warp_roles,
)
from weaveprof.engine.model import (
    bimodal_empty_stats,
    warp_anchor_sets,
)


def _phase_statistics(
    facts: _Facts,
    wpc: int,
    seg_time_map: dict[int, float],
    record_lanes: Callable[..., None],
) -> tuple[list[dict[str, Any]], float]:
    t = facts.timeline
    table = t.nested
    length = np.maximum(0.0, table["end"] - table["start"]) if len(table) else np.zeros(0)
    inner = np.zeros(len(table))
    has_parent = table["parent"] >= 0 if len(table) else np.zeros(0, bool)
    child_dur_by_pair: dict[tuple[int, int], float] = {}
    if has_parent.any():
        np.add.at(inner, table["parent"][has_parent], length[has_parent])
        for p_r, c_r, dur in zip(
            table["ref"][table["parent"][has_parent]].tolist(),
            table["ref"][has_parent].tolist(),
            length[has_parent].tolist(),
            strict=True,
        ):
            key = (p_r, c_r)
            child_dur_by_pair[key] = child_dur_by_pair.get(key, 0.0) + dur

    phase_stats: list[dict[str, Any]] = []
    max_phase_exec_total_pct = 0.0
    for idx, ref in enumerate(t.refs):
        region, span = _region(facts, ref), t.spans[ref]
        count = len(span)
        mine = table["ref"] == idx
        durs = length[mine]
        inc_ns = float(durs.sum())
        exc_ns = float((durs - inner[mine]).sum())
        has_children = bool(inner[mine].sum() > 0.0)

        exec_segs, inv_seg = np.unique(span["segment"], return_inverse=True)
        n_exec_segs = len(exec_segs)
        exec_lanes = (
            sorted({int(w) for w in np.unique(span["segment"] % wpc).tolist()}) if count else []
        )
        exec_seg_time = sum(seg_time_map.get(s, 0.0) for s in exec_segs.tolist())
        exec_total_pct = (100.0 * inc_ns / exec_seg_time) if exec_seg_time > 0.0 else 0.0
        max_phase_exec_total_pct = max(max_phase_exec_total_pct, exec_total_pct)
        record_lanes(span["segment"], is_wait=region.waiting)

        # Per-lane exclusive duration, child presence, and executing warp time so each role
        # computes its own dominant phase share without cross-role dilution.
        lane_exc_ns: dict[int, float] = {}
        lane_has_child: dict[int, bool] = {}
        lane_seg_time: dict[int, float] = {}
        if count:
            mine_lanes = (table["segment"][mine] % wpc).astype(np.int64)
            exc_by_lane = np.bincount(mine_lanes, weights=durs - inner[mine], minlength=wpc)
            inn_by_lane = np.bincount(mine_lanes, weights=inner[mine], minlength=wpc)
            for wl in exec_lanes:
                lane_exc_ns[wl] = float(exc_by_lane[wl])
                lane_has_child[wl] = bool(inn_by_lane[wl] > 0.0)
            for s in exec_segs.tolist():
                wl = s % wpc
                lane_seg_time[wl] = lane_seg_time.get(wl, 0.0) + seg_time_map.get(s, 0.0)

        best_empty: dict[str, Any] | None = None
        if count >= 2:
            uniq_c, inv_c = np.unique(span["segment"] // wpc, return_inverse=True)
            scopes: list[tuple[str, np.ndarray]] = []
            if len(uniq_c) >= 2:
                scopes.append(("cta", np.bincount(inv_c.ravel(), weights=durs)))
            if n_exec_segs >= 2:
                scopes.append(("warp", np.bincount(inv_seg.ravel(), weights=durs)))
            if count > n_exec_segs:
                scopes.append(("execution", durs))
            for scope_name, vals in scopes:
                st = bimodal_empty_stats(vals)
                if st and (
                    best_empty is None or float(st["empty_fraction"]) > best_empty["empty_fraction"]
                ):
                    best_empty = {"scope": scope_name, **st}

        direct_children = [
            (c_r, dur) for (p_r, c_r), dur in child_dur_by_pair.items() if p_r == idx
        ]
        top_child_idx, top_child_dur = (
            max(direct_children, key=lambda item: item[1])
            if direct_children and inc_ns > 0.0
            else (-1, 0.0)
        )
        phase_stats.append(
            {
                "index": idx,
                "ref": ref,
                "name": region.name,
                "count": count,
                "exec_lanes": exec_lanes,
                "inclusive_ns": inc_ns,
                "has_children": has_children,
                "lane_exc_ns": lane_exc_ns,
                "lane_has_child": lane_has_child,
                "lane_seg_time": lane_seg_time,
                "self_ratio": (exc_ns / inc_ns) if inc_ns > 0.0 else 1.0,
                "top_child_idx": top_child_idx,
                "max_child_share": (top_child_dur / inc_ns) if inc_ns > 0.0 else 0.0,
                "empty_branch": best_empty,
            }
        )

    return phase_stats, max_phase_exec_total_pct


def _overall_grade(
    signals: list[dict[str, Any]],
    unobserved_frac: float,
    missing_frac: float,
    events_per_warp: float,
) -> str:
    critical_kinds = {s["kind"] for s in signals if s["severity"] == "critical"}
    warning_kinds = {s["kind"] for s in signals if s["severity"] == "warning"}
    if (
        len(critical_kinds) >= 2
        or unobserved_frac >= 0.50
        or missing_frac >= 0.50
        or ("low_granularity_shell" in critical_kinds and events_per_warp <= 1.5)
    ):
        return "F"
    if len(critical_kinds) == 1 or len(warning_kinds) >= 3:
        return "C"
    if len(warning_kinds) >= 1:
        return "B"
    return "A"


def _diagnostic_quality(facts: _Facts) -> dict[str, Any]:
    """Multi-dimensional evaluation of probe diagnostic informativeness (separate from validity).

    Evaluates six independent signals across roles and phases rather than raw event
    density alone: low-granularity outer shells, single-phase exclusive monopoly,
    redundant parent-child wrappers, unobserved warp lanes, bimodal empty branches,
    and missing waiting/async visibility.
    """
    t = facts.timeline
    started_warps = len(t.warps)
    if started_warps == 0:
        return {
            "grade": "F",
            "events_per_warp": 0.0,
            "unobserved_warps": [],
            "missing_warps": [],
            "per_role": {},
            "signals": [
                {
                    "kind": "no_warps_recorded",
                    "severity": "critical",
                    "message": "no warp anchors were recorded in this timeline",
                    "measured": {"started_warps": 0},
                }
            ],
            "warnings": ["no_warps_recorded"],
        }

    wpc = max(int(t.warps_per_cta), 1)
    explicit = expand_warp_roles(facts.probe.warp_roles, warps_per_cta=wpc)
    w_lanes = t.warps["warp"].astype(np.int64)
    seg_time_map = dict(zip(t.warps["segment"].tolist(), facts.warp_time.tolist(), strict=True))
    observed_set, unreliable_set = warp_anchor_sets(t.warps)
    observed_lanes = sorted(observed_set)
    kernel_window_ns = float(t.warps["end"].max())

    lane_events = [0] * wpc
    lane_has_wait = [False] * wpc
    lane_max_ep = [0.0] * wpc
    total_events = 0
    max_ep_global = 0.0

    def _record_lanes(segments: np.ndarray, *, is_wait: bool) -> None:
        nonlocal total_events, max_ep_global
        cnt = len(segments)
        if not cnt:
            return
        total_events += cnt
        lanes = (segments % wpc).astype(np.int64)
        for wl in np.unique(lanes).tolist():
            mask = lanes == wl
            w_cnt = int(mask.sum())
            lane_events[wl] += w_cnt
            if is_wait:
                lane_has_wait[wl] = True
            ep = w_cnt / int(len(np.unique(segments[mask])))
            lane_max_ep[wl] = max(lane_max_ep[wl], ep)
            max_ep_global = max(max_ep_global, ep)

    phase_stats, max_phase_exec_total_pct = _phase_statistics(
        facts, wpc, seg_time_map, _record_lanes
    )

    # Async issues do NOT mark a producer lane as having wait probes; only waits do.
    for rows in t.issues.values():
        _record_lanes(rows["segment"], is_wait=False)
    for span_ref, rows in t.spans.items():
        if "/wait/" in span_ref:
            _record_lanes(rows["segment"], is_wait=True)

    events_per_warp = round(total_events / started_warps, 2)
    active_lanes = {w for w in observed_lanes if lane_events[w] > 0}
    unprobed_lanes = [
        w for w in observed_lanes if w not in active_lanes and explicit.get(w) != WarpRoleState.IDLE
    ]
    missing_warps = [w for w in unprobed_lanes if w in unreliable_set]
    unobserved_warps = [w for w in unprobed_lanes if w not in unreliable_set]
    missing_frac = len(missing_warps) / len(observed_lanes) if observed_lanes else 0.0
    unobserved_frac = len(unobserved_warps) / len(observed_lanes) if observed_lanes else 0.0

    redundant_parents = [
        p
        for p in phase_stats
        if p["has_children"]
        and p["inclusive_ns"] > 0.0
        and p["self_ratio"] < 0.02
        and p["max_child_share"] >= 0.90
    ]
    empty_branch_phases = [
        p
        for p in phase_stats
        if p["empty_branch"] is not None and float(p["empty_branch"]["empty_fraction"]) >= 0.25
    ]
    has_any_wait_or_async = any(r.waiting for r in facts.probe.regions) or bool(
        facts.probe.async_ops
    )
    missing_wait = (
        not has_any_wait_or_async
        and bool(t.refs)
        and total_events > 0
        and (
            kernel_window_ns >= 10_000.0
            or max_ep_global >= 4.0
            or max_phase_exec_total_pct >= 50.0
        )
    )

    def _role_row(
        grade: str,
        warps: list[int],
        *,
        epw: float = 0.0,
        dom_name: str | None = None,
        dom_self_pct: float | None = None,
        repeated: bool = False,
        has_wait: bool = False,
        unobserved: bool = False,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "grade": grade,
            "warps": _warp_list(warps),
            "events_per_warp": epw,
            "dominant_phase": dom_name,
            "dominant_self_pct": round(dom_self_pct, 1) if dom_self_pct is not None else None,
            "has_repeated_inner_work": repeated,
            "has_wait_probes": has_wait,
            "unobserved": unobserved,
            "warnings": warnings if warnings is not None else [],
        }

    # Per-role diagnostics so high-frequency warps cannot mask coarse or blind roles.
    per_role: dict[str, dict[str, Any]] = {}
    shell_roles: list[str] = []
    active_role_names: list[str] = []
    monopoly_hits: list[tuple[str, float, list[int]]] = []
    redundant_refs = {p["ref"] for p in redundant_parents}
    empty_by_ref = {p["ref"]: p for p in empty_branch_phases}
    unobs_set = set(unobserved_warps)
    miss_set = set(missing_warps)

    for role_name in dict.fromkeys(facts.group_of_warp.values()):
        role_warps = [
            w for w, g in facts.group_of_warp.items() if g == role_name and w in observed_set
        ]
        if not role_warps:
            continue
        unobs_w = [w for w in role_warps if w in unobs_set]
        miss_w = [w for w in role_warps if w in miss_set]
        idle_w = [
            w for w in role_warps if w not in active_lanes and explicit.get(w) == WarpRoleState.IDLE
        ]
        act_w = [w for w in role_warps if w in active_lanes]

        if not act_w:
            if miss_w and not unobs_w:
                per_role[role_name] = _role_row("F", miss_w, warnings=["missing_warps"])
            elif unobs_w and not miss_w:
                per_role[role_name] = _role_row(
                    "F", unobs_w, unobserved=True, warnings=["unobserved_warps"]
                )
            elif idle_w and not unobs_w and not miss_w:
                per_role[role_name] = _role_row("A", idle_w)
            else:
                for tag, lanes_sub, is_u in (
                    ("unobserved", unobs_w, True),
                    ("missing", miss_w, False),
                ):
                    if lanes_sub:
                        k = tag if tag not in per_role else f"{role_name}:{tag}"
                        per_role[k] = _role_row(
                            "F", lanes_sub, unobserved=is_u, warnings=[f"{tag}_warps"]
                        )
            continue
        for tag, lanes_sub, is_u in (("unobserved", unobs_w, True), ("missing", miss_w, False)):
            if lanes_sub:
                k = tag if tag not in per_role else f"{role_name}:{tag}"
                per_role[k] = _role_row(
                    "F", lanes_sub, unobserved=is_u, warnings=[f"{tag}_warps"]
                )
        role_warps = act_w

        role_seg_count = int(np.isin(w_lanes, role_warps).sum())
        role_epw = (
            round(sum(lane_events[w] for w in role_warps) / role_seg_count, 2)
            if role_seg_count
            else 0.0
        )
        role_set = set(role_warps)
        role_phases = [p for p in phase_stats if p["count"] > 0 and set(p["exec_lanes"]) & role_set]

        active_role_names.append(role_name)
        role_repeated = max((lane_max_ep[w] for w in role_warps), default=0.0) > 2.0
        role_wait = any(lane_has_wait[w] for w in role_warps)

        # Evaluate exclusive self% strictly on this role's executing lanes.
        role_entries: list[tuple[dict[str, Any], float, bool]] = []
        for p in role_phases:
            r_exc = sum(p["lane_exc_ns"].get(w, 0.0) for w in role_warps)
            r_time = sum(p["lane_seg_time"].get(w, 0.0) for w in role_warps)
            r_pct = (100.0 * r_exc / r_time) if r_time > 0.0 else 0.0
            r_has_child = any(p["lane_has_child"].get(w, False) for w in role_warps)
            role_entries.append((p, r_pct, r_has_child))
        leaf_entries = [(p, pct) for p, pct, hc in role_entries if not hc] or [
            (p, pct) for p, pct, _ in role_entries
        ]
        dom_entry = max(leaf_entries, key=lambda item: item[1], default=None)

        role_warnings: list[str] = []
        score = 100
        if role_epw <= 2.0 and not role_repeated:
            shell_roles.append(role_name)
            role_warnings.append("low_granularity_shell")
            score -= 45
        role_monopolies = [(p, pct) for p, pct, hc in role_entries if not hc and pct >= 90.0]
        if role_monopolies:
            role_warnings.append("single_phase_monopoly")
            score -= 40 if max(pct for _, pct in role_monopolies) >= 95.0 else 25
            for p, pct in role_monopolies:
                hit_lanes = [w for w in role_warps if w in p["lane_seg_time"]]
                monopoly_hits.append((p["name"], pct, hit_lanes))
        if any(p["ref"] in redundant_refs for p in role_phases):
            role_warnings.append("parent_child_redundant")
            score -= 20
        role_empties = [p for p in role_phases if p["ref"] in empty_by_ref]
        if role_empties:
            role_warnings.append("empty_branch_candidate")
            top_e = max(float(p["empty_branch"]["empty_fraction"]) for p in role_empties)
            score -= 25 if top_e >= 0.50 else 10
        if missing_wait and not role_wait:
            role_warnings.append("missing_wait_probes")
            score -= 10
        role_grade = "A" if score >= 85 else "B" if score >= 65 else "C" if score >= 40 else "F"
        per_role[role_name] = _role_row(
            role_grade,
            role_warps,
            epw=role_epw,
            dom_name=dom_entry[0]["name"] if dom_entry is not None else None,
            dom_self_pct=dom_entry[1] if dom_entry is not None else None,
            repeated=role_repeated,
            has_wait=role_wait,
            warnings=role_warnings,
        )

    signals: list[dict[str, Any]] = []

    def _sig(kind: str, severity: str, message: str, **measured: Any) -> None:
        signals.append(
            {"kind": kind, "severity": severity, "message": message, "measured": measured}
        )

    if shell_roles or (
        events_per_warp <= 2.0
        and not any(r["has_repeated_inner_work"] for r in per_role.values())
    ):
        all_shells = bool(active_role_names) and len(shell_roles) == len(active_role_names)
        _sig(
            "low_granularity_shell",
            "critical" if (all_shells or events_per_warp <= 2.0) else "warning",
            f"outer-shell granularity detected (events_per_warp={events_per_warp}, "
            f"shell roles={shell_roles or ['all']})",
            events_per_warp=events_per_warp,
            shell_roles=shell_roles,
            active_roles=len(active_role_names),
        )

    if monopoly_hits:
        by_name_m: dict[str, float] = {}
        monopoly_lanes: set[int] = set()
        for name, pct, hit_lanes in monopoly_hits:
            by_name_m[name] = max(by_name_m.get(name, 0.0), pct)
            monopoly_lanes.update(hit_lanes)
        top_name, top_pct = max(by_name_m.items(), key=lambda item: item[1])
        lane_share = len(monopoly_lanes) / len(active_lanes) if active_lanes else 0.0
        _sig(
            "single_phase_monopoly",
            "critical" if (top_pct >= 95.0 and lane_share >= 0.5) else "warning",
            f"phase {top_name!r} accounts for {top_pct:.1f}% exclusive "
            "time on its executing warps with no inner sub-phase breakdown",
            phases=[{"name": n, "self_pct": round(pct, 1)} for n, pct in by_name_m.items()],
            active_lane_fraction=round(lane_share, 3),
        )

    if redundant_parents:
        # Take the union of phase indices across multi-level nesting so intermediate
        # layers are never double-counted into event_share > 1.0.
        redundant_phase_idxs: set[int] = set()
        pairs_info = []
        for p in redundant_parents:
            redundant_phase_idxs.add(p["index"])
            c_idx = p["top_child_idx"]
            c_stat = phase_stats[c_idx] if 0 <= c_idx < len(phase_stats) else None
            if c_stat is not None:
                redundant_phase_idxs.add(c_idx)
            pairs_info.append(
                {
                    "parent": p["name"],
                    "child": c_stat["name"] if c_stat is not None else None,
                    "parent_self_ratio": round(p["self_ratio"], 4),
                    "child_share": round(p["max_child_share"], 4),
                }
            )
        redundant_ev = sum(phase_stats[i]["count"] for i in redundant_phase_idxs)
        ev_share = redundant_ev / total_events if total_events > 0 else 0.0
        _sig(
            "parent_child_redundant",
            "critical" if ev_share >= 0.80 else "warning",
            "nested parent region has < 2% self time and is dominated by a single child region",
            pairs=pairs_info,
            event_share=round(ev_share, 4),
        )

    if unobserved_warps:
        _sig(
            "unobserved_warps",
            "critical" if unobserved_frac >= 0.25 else "warning",
            f"{len(unobserved_warps)} of {len(observed_lanes)} started warp lanes "
            f"({unobserved_frac * 100:.1f}%) have anchors but 0 region or async probes",
            unobserved_warps=unobserved_warps,
            observed_warps=len(observed_lanes),
            unobserved_fraction=round(unobserved_frac, 4),
        )

    if missing_warps:
        _sig(
            "missing_warps",
            "critical" if missing_frac >= 0.25 else "warning",
            f"{len(missing_warps)} of {len(observed_lanes)} started warp lanes "
            f"({missing_frac * 100:.1f}%) have unreliable anchors and 0 region or async probes",
            missing_warps=missing_warps,
            observed_warps=len(observed_lanes),
            missing_fraction=round(missing_frac, 4),
        )

    if empty_branch_phases:
        top_e = max(empty_branch_phases, key=lambda p: float(p["empty_branch"]["empty_fraction"]))
        max_frac = float(top_e["empty_branch"]["empty_fraction"])
        _sig(
            "empty_branch_candidate",
            "critical" if max_frac >= 0.50 else "warning",
            f"phase {top_e['name']!r} shows a bimodal short empty-path cluster "
            f"({max_frac * 100:.1f}% of executing {top_e['empty_branch']['scope']}s)",
            phases=[
                {
                    "name": p["name"],
                    "scope": p["empty_branch"]["scope"],
                    "empty_fraction": round(float(p["empty_branch"]["empty_fraction"]), 4),
                    "short_median_ns": p["empty_branch"]["short_median_ns"],
                    "long_median_ns": p["empty_branch"]["long_median_ns"],
                }
                for p in empty_branch_phases
            ],
        )

    if missing_wait:
        _sig(
            "missing_wait_probes",
            "warning",
            "kernel has substantial active execution but 0 waiting regions and 0 async "
            "operations declared in probe.json",
            waiting_regions=0,
            async_ops=0,
            kernel_window_us=round(kernel_window_ns / 1e3, 3),
        )

    grade = _overall_grade(signals, unobserved_frac, missing_frac, events_per_warp)

    return {
        "grade": grade,
        "events_per_warp": events_per_warp,
        "unobserved_warps": unobserved_warps,
        "missing_warps": missing_warps,
        "per_role": per_role,
        "signals": signals,
        "warnings": list(dict.fromkeys(s["kind"] for s in signals)),
    }
