"""The software metrics of the summary.

Responsible for: grouping warps by the regions they executed, and the per-region,
per-phase, per-async-operation, per-consumer and per-SM rows of the summary.
Not responsible for: the record layout, or the diagnostic-quality verdict.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from weaveprof.engine.decode._alignment import (
    _INTERVAL,
    _PAIR_KEY,
    region_hardware,
)
from weaveprof.engine.decode._timeline import (
    _CROSS_WARP_JITTER_NS,
    ISSUE,
    _async_scope,
    _at_least,
    _at_most,
    _beyond_issues,
    _counts,
    _exactly,
    _Facts,
    _key,
    _many,
    _rank_within,
    _waits_of,
)
from weaveprof.engine.formats.probe import (
    ProbeSpec,
    WarpRoleState,
    expand_warp_roles,
    resolve_warp_roles,
)
from weaveprof.engine.frontends.base import SiteKind
from weaveprof.engine.model import (
    RATE_OTHERS,
    Timeline,
    async_pair_causal,
    bimodal_empty_stats,
    local_async_ctas,
    warp_anchor_sets,
)


def _async_op_name(probe: ProbeSpec, op_ref: str) -> str:
    parts = op_ref.strip("/").split("/")
    if len(parts) >= 2 and parts[0] == "async" and parts[1].isdigit():
        idx = int(parts[1])
        if idx < len(probe.async_ops):
            return probe.async_ops[idx].name
    return op_ref


def _groups(timeline: Timeline, probe: ProbeSpec) -> dict[int, str]:
    """Warp number in the CTA -> group name.

    Shares `resolve_warp_roles` (with active async issues, async waits, and observed
    warp anchors) so `summary.json` stays aligned with the overview figure and Perfetto
    tracks, keeping wait-only warps distinct from unobserved `(no phase)` warps and
    disambiguating name collisions across distinct execution sets (UI 4.2 `groups`).
    """
    wpc = timeline.warps_per_cta
    explicit = expand_warp_roles(probe.warp_roles, warps_per_cta=wpc)
    if wpc <= 0:
        return {}
    observed_warps, unreliable_warps = warp_anchor_sets(timeline.warps)
    executed: dict[int, list[int]] = {w: [] for w in range(wpc)}
    durations: dict[tuple[int, int], float] = {}
    for ref in timeline.refs:
        parts = ref.strip("/").split("/")
        if len(parts) < 2 or parts[0] != "regions" or not parts[1].isdigit():
            continue
        reg_idx = int(parts[1])
        rows = timeline.spans.get(ref)
        if rows is None or not len(rows):
            continue
        warps_arr = (rows["segment"] % wpc).astype(np.int64)
        counts = np.bincount(warps_arr, minlength=wpc)
        dur_sums = np.bincount(
            warps_arr, weights=np.maximum(0.0, rows["end"] - rows["start"]), minlength=wpc
        )
        for w in range(wpc):
            if counts[w] > 0:
                executed[w].append(reg_idx)
                durations[(w, reg_idx)] = float(dur_sums[w])

    active_issues: dict[int, str] = {}
    for op_ref, rows in sorted(timeline.issues.items()):
        if len(rows):
            op_name = _async_op_name(probe, op_ref)
            for w in np.unique(rows["segment"] % wpc).tolist():
                active_issues.setdefault(int(w), op_name)

    active_waits: dict[int, str] = {}
    for span_ref, rows in sorted(timeline.spans.items()):
        if "/wait/" in span_ref and len(rows):
            op_name = _async_op_name(probe, span_ref.split("/wait/")[0])
            for w in np.unique(rows["segment"] % wpc).tolist():
                active_waits.setdefault(int(w), op_name)

    by_key: dict[tuple[str, Any], list[int]] = {}
    for warp, reg_list in executed.items():
        if warp in explicit:
            key: tuple[str, Any] = ("explicit", explicit[warp])
        elif reg_list:
            key = ("executed", frozenset(reg_list))
        elif warp in active_issues:
            key = ("async_issue", active_issues[warp])
        elif warp in active_waits:
            key = ("async_wait", active_waits[warp])
        else:
            key = ("unobserved", warp in observed_warps and warp not in unreliable_warps)
        by_key.setdefault(key, []).append(warp)

    # Aggregate durations per non-explicit group so warps sharing an execution set resolve
    # identically through the shared `resolve_warp_roles` function.
    group_durations = dict(durations)
    for (kind, _payload), warps in by_key.items():
        if kind != "executed" or len(warps) <= 1:
            continue
        for reg_idx in executed[warps[0]]:
            total_dur = sum(durations.get((w, reg_idx), 0.0) for w in warps)
            for w in warps:
                group_durations[(w, reg_idx)] = total_dur

    resolved = resolve_warp_roles(
        probe,
        wpc,
        executed,
        region_durations=group_durations,
        active_issue_warps=active_issues,
        active_wait_warps=active_waits,
        observed_warps=observed_warps,
        unreliable_warps=unreliable_warps,
    )

    names: dict[int, str] = {}
    for (kind, payload), warps in by_key.items():
        if kind == "explicit":
            name = str(payload)
        elif kind == "unobserved":
            name = "(no phase)" if payload else resolved.get(warps[0], WarpRoleState.MISSING.value)
        else:
            role_name = resolved.get(warps[0], "")
            name = role_name if role_name else f"warps {_warp_list(warps)}"
        names |= {warp: name for warp in warps}
    # Two groups with the same name but different definitions keep apart: add their warps.
    shared = [n for n in set(names.values()) if sum(names[w[0]] == n for w in by_key.values()) > 1]
    for warps in by_key.values():
        if names[warps[0]] in shared:
            names |= {warp: f"{names[warp]} (warps {_warp_list(warps)})" for warp in warps}
    return names


def _warp_list(warps) -> str:
    """[0, 1, 2, 5] -> "0-2,5"."""
    warps, parts, i = sorted(int(w) for w in warps), [], 0
    while i < len(warps):
        j = i
        while j + 1 < len(warps) and warps[j + 1] == warps[j] + 1:
            j += 1
        parts.append(str(warps[i]) if i == j else f"{warps[i]}-{warps[j]}")
        i = j + 1
    return ",".join(parts)


def _us(values: np.ndarray, q: float) -> float | None:
    return round(float(np.percentile(values, q)) / 1e3, 3) if len(values) else None


def _time_of(facts: _Facts, segments: np.ndarray) -> float:
    rows = np.isin(facts.timeline.warps["segment"], segments)
    return float(facts.warp_time[rows].sum())


def _kernel_window(facts: _Facts) -> list[float]:
    """From the earliest entry anchor to the latest exit, on the global timer."""
    end = facts.timeline.warps["end"]
    return [0.0, round(float(end.max()) / 1e3, 3) if len(end) else 0.0]


def _partial(facts: _Facts) -> dict | None:
    """When warps filled their segments: what the other numbers cover. A full warp's records
    stop where its segment filled, so the window, the regions' counts and times, the groups'
    shares and the SMs' busy time count only what came before: they are lower bounds."""
    w = facts.timeline.warps
    full = w["lost"] > 0
    if not full.any():
        return None
    _at_most(int(full.sum()), len(w), "more warps filled their segments than there are warps")
    _at_least(int(w["lost"].sum()), 0, "a negative number of records was lost")
    return {
        "full_warps": int(full.sum()),
        "lost_records": int(w["lost"].sum()),
        "covers": "only what each full warp recorded before its segment filled: the window, "
        "counts, times and shares here are lower bounds",
    }


def _rate_rows(facts: _Facts) -> dict:
    """How each warp's cycles became ns: the median rate, and how many warps got their
    rate from each source. Warps of the last two sources have an unreliable time line."""
    w = facts.timeline.warps
    measured = w["rate_from"] <= RATE_OTHERS
    names = ("own_anchors", "sm_fit", "other_warps", "none")
    by_source = {n: int((w["rate_from"] == i).sum()) for i, n in enumerate(names)}
    unreliable = int((w["rate_from"] >= RATE_OTHERS).sum())
    # Every warp got its rate from exactly one of the four, and the unreliable ones
    # are two of those four.
    _exactly(sum(by_source.values()), len(w), "the warps counted by rate source do not add up")
    _at_most(unreliable, len(w), "more warps have an unreliable rate than there are warps")
    return {
        "ns_per_cycle": round(float(np.median(w["rate"][measured])), 4) if measured.any() else None,
        "warps_by_source": by_source,
        "unreliable_warps": unreliable,
    }


def _group_rows(facts: _Facts) -> list[dict]:
    t = facts.timeline
    table = t.nested
    top = table["parent"] == -1
    waiting_refs = [i for i, ref in enumerate(t.refs) if _region(facts, ref).waiting]
    waiting = np.isin(table["ref"], waiting_refs)
    waits = [s for ref, s in t.spans.items() if "/wait/" in ref]
    # Everything that counts as waiting, as intervals: waiting regions and waits on async
    # operations. They overlap (a wait inside a waiting region, one wait point shared by two
    # operations, waiting regions inside one another): a union per warp counts each ns once.
    spans = [table[waiting][["segment", "start", "end"]]] + [
        w[["segment", "start", "end"]] for w in waits
    ]
    rows = []
    for name in dict.fromkeys(facts.group_of_warp.values()):
        warps = [w for w, g in facts.group_of_warp.items() if g == name]
        mine = np.isin(t.warps["warp"], warps)
        segments, total = t.warps["segment"][mine], facts.warp_time[mine].sum()
        in_group = np.isin(table["segment"], segments)
        length = table["end"] - table["start"]
        covered = length[top & in_group].sum()
        joined = np.concatenate([x[np.isin(x["segment"], segments)] for x in spans])
        waited = _union_length(joined)
        any_wait = bool(len(joined))
        # When one of these fires nothing writes summary.json, so the message is all
        # the next reader gets: it carries what they would otherwise have to derive
        # from the file that was never written -- how many warps the whole is summed
        # over, and how long the parts are on their own.
        here = f"{name}, {_many(int(mine.sum()), 'warp')}"
        if any_wait:
            apart = float(np.maximum(0.0, joined["end"] - joined["start"]).sum())
            waiting_here = f"{here}, {_many(len(joined), 'waiting interval')}"
            # A union is never longer than what went into it, and each warp's waiting
            # lies between its own anchors, so a group cannot wait longer than it ran.
            _at_most(
                waited,
                apart,
                "the union of a group's waiting is longer than that waiting itself",
                waiting_here,
            )
            _at_most(
                waited,
                total,
                "a group waited longer than its warps ran",
                f"{waiting_here} adding up to {apart:.6g} on their own",
            )
            # And the other way: a union holds any one of its intervals, so it cannot
            # be shorter than the longest one each warp contributed. The only floor
            # among these bounds; everything else here is a ceiling.
            _at_least(
                waited,
                _longest_each(joined),
                "a group's waiting is shorter than the longest single wait in it",
                waiting_here,
            )
        # Regions nest but do not cross (UI 2.4 rule 7), so the top-level ones of one
        # warp do not overlap: their lengths cannot add up to more than the warp ran.
        _at_most(covered, total, "a group's phases cover more time than its warps ran", here)
        rows.append(
            {
                "name": name,
                "warps": _warp_list(warps),
                "ctas": int(len(np.unique(t.warps["cta"][mine]))),
                "covered_pct": _pct(covered, total),
                "denominator_ns": float(total),
                "waiting_union_ns": waited if any_wait else None,
                "waiting_pct": _pct(waited, total) if any_wait else None,
            }
        )
    return rows


def _warp_totals(facts: _Facts, phases: list[dict], groups: list[dict]) -> dict:
    """Combine additive durations. Each warp belongs to exactly one group."""
    compute = [
        row["exclusive_ns"] for row in phases
        if row["category"] == "compute" and not row["waiting"] and row["count"]
    ]
    waits = [g["waiting_union_ns"] for g in groups if g["waiting_union_ns"] is not None]
    return {
        "total_ns": float(facts.warp_time.sum()),
        "compute_exclusive_ns": round(sum(compute), 3) if compute else None,
        "waiting_union_ns": round(float(sum(waits)), 3) if waits else None,
    }


def _pct(part: float, whole: float) -> float | None:
    """`part` as a percentage of `whole`, or None when there is no whole to divide by.

    None, not 0.0: "nothing of it was covered" and "there is nothing to measure
    it against" are different facts, and a reader cannot tell a 0.0 apart from
    either. `waiting_pct` already said None for "there was no waiting"; the rest
    of the summary now says it the same way.
    """
    return round(100 * float(part) / float(whole), 1) if whole else None


def _union_length(spans: np.ndarray) -> float:
    """Total length of the union of intervals, taken per warp (segment).

    Per warp: sort by start, sweep once keeping the furthest end reached. One
    running maximum serves every warp at once -- lift each warp's ends above the
    one before, take the running maximum, put it back down -- so the sweep is a
    handful of array operations rather than a loop over warps.

    The step that holds the warps apart spans the data: `max(end) - min(start) + 1`.
    `max(end) + 1` is only wider than the data when nothing starts before zero,
    which was an unwritten precondition of this function. Breaking it made the
    answer up to 97% short, and ceiling-only bounds could not catch an error
    that comes out too small. Warp boundaries are reset explicitly as well, so
    the answer rests on the sort order and nothing else -- in particular not on
    that step being wider than the data by any particular margin.
    """
    if not len(spans):
        return 0.0
    order = np.lexsort((spans["start"], spans["segment"]))
    seg = spans["segment"][order]
    first, last = spans["start"][order], spans["end"][order]
    opens = np.concatenate([[True], seg[1:] != seg[:-1]])  # where each warp's run starts
    step = float(last.max()) - float(first.min()) + 1.0
    lift = np.cumsum(opens) * step
    # `np.add`, not `last + lift`, and that is the whole reason it is written this
    # way. The `+` operator goes through numpy's temporary-elision hook, which on an
    # affected interpreter writes the sum into `last` -- and `last` is read again on
    # the last line, which is exactly the shape that made this function answer the
    # correct union plus its own internal offsets. A ufunc call does not go through
    # that hook: `np.maximum(a, b)` was measured clean at every dtype on both sides
    # of the threshold while `a + b` was not. Keeping `last` out of an operator WHILE
    # IT IS STILL NEEDED costs nothing and needs no bound on how large the arrays get.
    # Not "out of operators": the last line below still subtracts from `last`, and
    # still writes into it on an affected numpy -- harmlessly, because that is the
    # last read. The rule is about the order, not about the operator.
    reach = np.maximum.accumulate(np.add(last, lift)) - lift  # furthest end in this warp
    # What this warp reached before this interval; a warp's first interval reaches
    # back to nothing. Explicit, rather than relying on the lift to separate them.
    before = np.concatenate([[-np.inf], reach[:-1]])
    before[opens] = -np.inf
    return float(np.maximum(0.0, last - np.maximum(first, before)).sum())


def _longest_each(spans: np.ndarray) -> float:
    """Per warp, its longest single interval, added up over the warps.

    A union contains any one of the intervals that went into it, so this is a floor
    under `_union_length`. Ceiling-only bounds let a result that comes out too small
    walk past; this floor catches under-counting directly.
    """
    if not len(spans):
        return 0.0
    order = np.argsort(spans["segment"], kind="stable")
    seg = spans["segment"][order]
    length = np.maximum(0.0, spans["end"][order] - spans["start"][order])
    starts = np.nonzero(np.concatenate([[True], seg[1:] != seg[:-1]]))[0]
    return float(np.maximum.reduceat(length, starts).sum())


def _region(facts: _Facts, ref: str):
    return facts.probe.regions[int(ref.rsplit("/", 1)[1])]


def _phase_rows(facts: _Facts) -> list[dict]:
    t, rows = facts.timeline, []
    hardware_by_region = (
        region_hardware(t, facts.hardware, facts.hardware_resolution)
        if facts.hardware is not None
        else {}
    )
    table = t.nested
    length = table["end"] - table["start"]
    inner = np.zeros(len(table))
    has_parent = table["parent"] >= 0
    np.add.at(inner, table["parent"][has_parent], length[has_parent])
    total_ctas = int(len(np.unique(t.warps["cta"]))) if len(t.warps) else 0
    for index, ref in enumerate(t.refs):
        region, span = _region(facts, ref), t.spans[ref]
        mine = table["ref"] == index
        warps = span["segment"] % t.warps_per_cta
        executed_by = np.unique(warps)
        scope_segments = t.warps["segment"][np.isin(t.warps["warp"], executed_by)]
        total = _time_of(facts, scope_segments)
        durations = length[mine]
        inclusive_ns = float(durations.sum())
        exclusive_ns = float((durations - inner[mine]).sum())
        where = f"{region.name}/{region.role}" if region.role else region.name
        where = f"{where}, {_many(len(span), 'execution')} by warps {_warp_list(executed_by)}"
        # One region's executions do not overlap inside one warp, and what nests inside
        # an execution lies within it, so neither can outgrow the warps that ran them.
        _at_most(inclusive_ns, total, "a phase ran longer than the warps that ran it", where)
        _at_most(
            inner[mine].sum(),
            inclusive_ns,
            "the phases nested inside a phase last longer than it does",
            where,
        )
        ctas = int(len(np.unique(span["segment"] // t.warps_per_cta)))
        _at_most(
            ctas,
            total_ctas,
            "a phase ran on more CTAs than ever started",
            where,
        )
        exec_segs, inv_seg = np.unique(span["segment"], return_inverse=True)
        n_exec_segs = int(len(exec_segs))
        n_scope_segs = int(len(scope_segments))
        _at_most(
            n_exec_segs,
            n_scope_segs,
            "a phase ran on more warp segments than started on its lanes",
            where,
        )
        effective_segs = n_exec_segs
        if n_exec_segs >= 2:
            seg_totals = np.bincount(inv_seg.ravel(), weights=durations)
            empty_info = bimodal_empty_stats(seg_totals)
            if empty_info is not None:
                effective_segs = int((seg_totals > float(empty_info["threshold_ns"])).sum())
        _at_most(
            effective_segs,
            n_scope_segs,
            "effective warp segments exceed lane segment count",
            where,
        )
        active_path_fraction = round(effective_segs / n_scope_segs, 4) if n_scope_segs else 0.0
        denominator_scope = (
            f"all {_many(n_scope_segs, 'recorded warp segment')} on lanes "
            f"{_warp_list(executed_by)} across {_many(total_ctas, 'started CTA')} "
            f"({_many(n_exec_segs, 'segment')} executed this phase)"
            if len(executed_by)
            else "no executing warp segments"
        )
        by_warp = {str(int(w)): int((warps == w).sum()) for w in executed_by}
        _exactly(sum(by_warp.values()), len(span), "a phase's counts per warp do not add up", where)
        begin, end = (
            _site(facts, ref, kind) for kind in (SiteKind.REGION_BEGIN, SiteKind.REGION_END)
        )
        rows.append(
            {
                "name": region.name,
                "role": region.role,
                "category": region.category,
                "waiting": region.waiting,
                "warps": _warp_list(executed_by),
                "ctas": ctas,
                "executing_ctas": ctas,
                "total_ctas": total_ctas,
                "executing_warps": n_exec_segs,
                "active_path_fraction": active_path_fraction,
                "call_sites": _call_sites(facts, begin),
                "first_line": _echo(begin, SiteKind.REGION_BEGIN, ref),
                "last_line": _echo(end, SiteKind.REGION_END, ref),
                "count": int(len(span)),
                "count_by_warp": by_warp,
                "inclusive_ns": round(inclusive_ns, 3),
                "exclusive_ns": round(exclusive_ns, 3),
                "denominator_ns": round(total, 3),
                "denominator_scope": denominator_scope,
                "total_pct": _pct(inclusive_ns, total),
                "self_pct": _pct(exclusive_ns, total),
                "mean_us": round(float(durations.mean()) / 1e3, 3) if len(durations) else None,
                "p50_us": _us(durations, 50),
                "p99_us": _us(durations, 99),
                "unpaired": t.unpaired[ref],
                "flags": _phase_flags(facts.flags, ref, region.name),
            }
        )
        if facts.hardware is not None:  # the whole GPU's curves, weighted by this region
            rows[-1]["hardware"] = hardware_by_region[ref]
    return rows


def _phase_flags(
    flags: Sequence[Mapping[str, Any]], ref: str, name: str
) -> list[dict[str, Any]]:
    """Select spill flags belonging to a phase by declaration pointer or phase name."""
    matched: list[dict[str, Any]] = []
    qualified = f"probe.json:{ref}"
    for flag in flags:
        decl = flag.get("declaration")
        if decl in (qualified, ref):
            matched.append(dict(flag))
        elif decl is None and flag.get("phase") == name:
            matched.append(dict(flag))
        elif isinstance(decl, str) and not decl.startswith(("probe.json:/", "/")) and decl == name:
            matched.append(dict(flag))
    return matched


def _site(facts: _Facts, ref: str, kind: SiteKind):
    return next(
        s for s in facts.plan.sites if any(m.ref == ref and m.kind == kind for m in s.marks)
    )


def _echo(site, kind: SiteKind, ref: str) -> str:
    text = next(m.text for m in site.marks if m.ref == ref and m.kind == kind)
    return f"{site.line}: {text}"


def _call_sites(facts: _Facts, site) -> int:
    """How many call sites the function holding the region has; the kernel's
    entry is launched, which counts as one."""
    for scope in facts.plan.scopes:
        if scope.file == site.file and scope.lines[0] <= site.line <= scope.lines[1]:
            return 1 if scope.is_kernel_entry else scope.called_from
    return 0


def _async_rows(facts: _Facts) -> list[dict]:
    t, rows = facts.timeline, []
    for index, op in enumerate(facts.probe.async_ops):
        ref = f"/async/{index}"
        issue = t.issues.get(ref, np.zeros(0, ISSUE))
        issuers = np.unique(issue["segment"] % t.warps_per_cta)
        consumers: dict[str, list[np.ndarray]] = {}
        for wait_ref, span in t.spans.items():
            if wait_ref.startswith(ref + "/wait/"):
                for warp in np.unique(span["segment"] % t.warps_per_cta):
                    group = facts.group_of_warp[int(warp)]
                    consumers.setdefault(group, []).append(
                        span[span["segment"] % t.warps_per_cta == warp]
                    )
        all_waits = _waits_of(t.spans, ref)
        local_ctas = local_async_ctas(all_waits, issue, t.warps_per_cta)
        rows.append(
            {
                "name": op.name,
                "issued_by": ",".join(dict.fromkeys(facts.group_of_warp[int(w)] for w in issuers))
                or None,
                "issued": int(len(issue)),
                "consumers": [
                    _consumer(facts, group, np.concatenate(spans), issue, ref, local_ctas)
                    for group, spans in consumers.items()
                ],
            }
        )
    return rows


def _consumer(
    facts: _Facts,
    group: str,
    waits: np.ndarray,
    issue: np.ndarray,
    ref: str,
    local_ctas: frozenset[int] = frozenset(),
) -> dict:
    """Waits of one group on one operation. A wait pairs with the issue of the
    same slot (all slots are 0 when none is given, which is pairing by order)
    in its pairing scope: per-warp for CTAs in `local_ctas`, per-CTA otherwise."""
    t = facts.timeline
    waits = waits[np.lexsort((waits["start"], waits["segment"]))]
    scope_i = _async_scope(issue["segment"], t.warps_per_cta, local_ctas)
    scope_w = _async_scope(waits["segment"], t.warps_per_cta, local_ctas)
    unpaired = int(_beyond_issues(waits, issue, t.warps_per_cta, local_ctas).sum())
    # In flight at a wait: issues so far in its scope, minus prior waits in this warp.
    rank = _rank_within(waits["segment"])
    so_far = _count_before(scope_i, issue["time"], scope_w, waits["start"])
    in_flight = so_far - rank
    # It means something only if each waiting warp waits for every issue of its scope; when
    # warps take turns (pingpong) it would grow without end, so it is left out.
    uniq_w_segs, inv_w = np.unique(waits["segment"], return_inverse=True)
    per_warp = np.bincount(inv_w.ravel())
    issues_of = _counts(scope_i, _async_scope(uniq_w_segs, t.warps_per_cta, local_ctas))
    every = bool(len(waits)) and bool((per_warp >= issues_of).all())
    duration = waits["end"] - waits["start"]
    total = _time_of(facts, uniq_w_segs)
    # One warp's waits on one operation do not overlap each other.
    _at_most(duration.sum(), total, "a group waited on one operation longer than it ran", group)
    in_flight_block: dict[str, Any] | None = None
    if every:
        clamped = 0
        neg = in_flight < 0
        if neg.any():
            # Cross-warp anchors read a 32 ns quantized global timer, so two different
            # warps' calibrated timestamps can differ by up to two timer steps around a
            # tick boundary. Same-warp issues share one clock basis with the wait and
            # receive zero jitter slack; only cross-warp issues (`issue["segment"] !=
            # waits["segment"]`) are allowed within `_CROSS_WARP_JITTER_NS`.
            waits_plus = waits["start"] + _CROSS_WARP_JITTER_NS
            scope_with_jitter = _count_before(scope_i, issue["time"], scope_w, waits_plus)
            same_exact = _count_before(
                issue["segment"], issue["time"], waits["segment"], waits["start"]
            )
            same_with_jitter = _count_before(
                issue["segment"], issue["time"], waits["segment"], waits_plus
            )
            in_flight_jitter = (scope_with_jitter - (same_with_jitter - same_exact)) - rank
            _at_least(
                in_flight_jitter.min(),
                0,
                "fewer than none of an operation were in flight",
                group,
            )
            clamped = int(neg.sum())
            in_flight = np.maximum(in_flight, 0)
        mean_at_wait = round(float(in_flight.mean()), 2)
        depth, causal_ok = _reconstructed_depth_stats(
            waits,
            issue,
            t.warps_per_cta,
            total,
            group,
            local_ctas=local_ctas,
            clamped=clamped,
        )
        if causal_ok:
            in_flight_block = {
                "mean": mean_at_wait,
                "max": int(in_flight.max()),
                "mean_in_flight_at_wait_begin": mean_at_wait,
                "mean_depth_while_active": depth[0] if depth is not None else None,
                "mean_depth_over_full_window": depth[1] if depth is not None else None,
            }
            if depth is not None:
                in_flight_block["depth_note"] = (
                    "reconstructed from issue-to-wait_end software probe timestamps; "
                    "reflects observed spans, not hardware completion time"
                )
            if clamped:
                verb = "was" if clamped == 1 else "were"
                in_flight_block["clamped_waits"] = clamped
                in_flight_block["calibration_note"] = (
                    f"{_many(clamped, 'wait')} had a slight negative in-flight count within the "
                    f"{int(_CROSS_WARP_JITTER_NS)} ns cross-warp global timer quantization window "
                    f"and {verb} clamped to 0"
                )
    return {
        "group": group,
        "waits": int(len(waits)),
        "unpaired": unpaired + _unpaired_waits(t, ref),
        "in_flight": in_flight_block,
        "exposed_wait": {
            "share_of_group_pct": _pct(duration.sum(), total),
            "mean_us": round(float(duration.mean()) / 1e3, 3) if len(duration) else None,
            "p99_us": _us(duration, 99),
        },
    }


def _reconstructed_depth_stats(
    waits: np.ndarray,
    issue: np.ndarray,
    warps_per_cta: int,
    total_warp_ns: float,
    group: str,
    *,
    local_ctas: frozenset[int] = frozenset(),
    clamped: int = 0,
) -> tuple[tuple[float, float] | None, bool]:
    """Time-weighted reconstructed in-flight depth while active and over the full warp window.

    Returns `(stats_or_None, same_warp_causal_ok)`. Pairs each consumer warp's k-th wait on
    `(scope, slot)` with the k-th issue on `(scope, slot)` where `scope` is per-warp for CTAs
    in `local_ctas` and per-CTA otherwise. Returns `(None, False)` on same-warp causal violation
    (`issue_time > wait_start` or `wait_end <= issue_time`), and `(None, True)` on non-bijective
    slot pairing.
    """
    if not len(waits) or not len(issue):
        return None, True
    i_major_raw = _async_scope(issue["segment"], warps_per_cta, local_ctas)
    issue_order = np.lexsort((issue["time"], issue["slot"], i_major_raw))
    i_major = i_major_raw[issue_order]
    i_slot = issue["slot"][issue_order]
    i_time = issue["time"][issue_order]
    i_seg = issue["segment"][issue_order]
    i_rank = _rank_within(_key(i_major, i_slot))

    i_keys = np.empty(len(issue), _PAIR_KEY)
    i_keys["cta"], i_keys["slot"], i_keys["rank"] = i_major, i_slot, i_rank

    w_major = _async_scope(waits["segment"], warps_per_cta, local_ctas)
    w_slot = waits["slot"]
    w_rank = _rank_within(_key(waits["segment"], w_slot))
    w_keys = np.empty(len(waits), _PAIR_KEY)
    w_keys["cta"], w_keys["slot"], w_keys["rank"] = w_major, w_slot, w_rank

    pos = np.searchsorted(i_keys, w_keys)
    valid = (pos < len(i_keys)) & (i_keys[np.minimum(pos, len(i_keys) - 1)] == w_keys)
    if valid.any():
        v_pos = pos[valid]
        v_starts = i_time[v_pos]
        v_ends = waits["end"][valid]
        v_same = waits["segment"][valid] == i_seg[v_pos]
        causal = async_pair_causal(v_starts, waits["start"][valid], v_ends, v_same)
        if (v_same & ~causal).any():
            return None, False
        if ((~v_same) & ~causal).any():
            return None, bool(clamped)
    if not valid.all():
        return None, True
    uniq_segs, inv_segs = np.unique(waits["segment"], return_inverse=True)
    expected = _counts(i_major_raw, _async_scope(uniq_segs, warps_per_cta, local_ctas))
    if not (np.bincount(inv_segs.ravel()) == expected).all():
        return None, True
    starts = i_time[pos]
    ends = waits["end"]
    segs = waits["segment"]
    positive = ends > starts
    if not positive.any():
        return (0.0, 0.0), True
    paired = np.empty(int(positive.sum()), _INTERVAL)
    paired["segment"] = segs[positive]
    paired["start"] = starts[positive]
    paired["end"] = ends[positive]
    weighted_ns = float((paired["end"] - paired["start"]).sum())
    active_ns = _union_length(paired)
    if active_ns > 0.0:
        _at_least(
            weighted_ns,
            active_ns,
            "time-weighted async depth integral is below its active duration",
            group,
        )
    mean_active = round(weighted_ns / active_ns, 2) if active_ns > 0.0 else 0.0
    mean_full = round(weighted_ns / total_warp_ns, 2) if total_warp_ns > 0.0 else 0.0
    return (mean_active, mean_full), True


def _count_before(major: np.ndarray, time: np.ndarray, at_major: np.ndarray, at: np.ndarray):
    """For each (at_major, at): how many (major, time) have the same major and a time
    not after it. Sorted together, without packing the two into one float."""
    n = len(major)
    kind = np.concatenate([np.zeros(n), np.ones(len(at_major))])  # at equal times, issues first
    order = np.lexsort((kind, np.concatenate([time, at]), np.concatenate([major, at_major])))
    is_issue = order < n
    issues_so_far = np.cumsum(is_issue)
    keys = np.concatenate([major, at_major])[order]
    first = np.concatenate([[True], keys[1:] != keys[:-1]])
    group_start = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    before_group = np.where(group_start > 0, issues_so_far[group_start - 1], 0)
    counted = np.empty(len(at_major), np.int64)
    counted[order[~is_issue] - n] = (issues_so_far - before_group)[~is_issue]
    return counted


def _unpaired_waits(t: Timeline, ref: str) -> int:
    return sum(n for r, n in t.unpaired.items() if r.startswith(ref + "/wait/"))


def _sm_rows(facts: _Facts) -> dict:
    """Per SM: the share of the kernel's window with a CTA on it, and the most
    CTAs on it at once."""
    w = facts.timeline.warps
    if not len(w):
        return {"busy_pct": None, "ctas_per_sm": None}
    order, starts = np.argsort(w["cta"], kind="stable"), _starts(w["cta"])
    start = np.minimum.reduceat(w["start"][order], starts)  # one CTA: its first warp in,
    end = np.maximum.reduceat(w["end"][order], starts)  # its last warp out
    sm = w["sm"][order][starts]
    window = float(w["end"].max())
    busy, most = [], []
    for one in np.unique(sm):
        s, e = start[sm == one], end[sm == one]
        events = np.concatenate(
            [np.stack([s, np.ones_like(s)], 1), np.stack([e, -np.ones_like(e)], 1)]
        )
        events = events[np.lexsort((events[:, 1], events[:, 0]))]
        level = np.cumsum(events[:, 1])
        with_a_cta = float(np.diff(events[:, 0])[level[:-1] > 0].sum())
        # The CTAs of one SM run between the first warp in and the last warp out, so
        # the time it had one on it lies inside the kernel's window.
        _at_most(
            with_a_cta,
            window,
            "an SM had a CTA on it for longer than the kernel ran",
            f"SM {int(one)}",
        )
        busy.append(with_a_cta)
        most.append(int(level.max()))
    # Dividing by one positive window keeps the order, so these are the three shares.
    return {
        "busy_pct": {
            "min": _pct(min(busy), window),
            "median": _pct(float(np.median(busy)), window),
            "max": _pct(max(busy), window),
        },
        "ctas_per_sm": {"min": min(most), "max": max(most)},
    }


def _starts(keys: np.ndarray) -> np.ndarray:
    """Where each run of equal keys begins, once sorted."""
    ordered = np.sort(keys, kind="stable")
    return np.concatenate([[0], np.nonzero(ordered[1:] != ordered[:-1])[0] + 1])
