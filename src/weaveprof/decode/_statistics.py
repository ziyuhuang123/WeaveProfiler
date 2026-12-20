"""The software metrics of the summary.

Responsible for: grouping warps by the regions they executed, and the per-region,
per-phase, per-async-operation, per-consumer and per-SM rows of the summary.
Not responsible for: the record layout, or the diagnostic-quality verdict.
"""

from typing import Any

import numpy as np

from weaveprof.decode._timeline import (
    _at_least,
    _at_most,
    _exactly,
    _Facts,
    _many,
)
from weaveprof.formats.probe import (
    ProbeSpec,
    WarpRoleState,
    expand_warp_roles,
    resolve_warp_roles,
)
from weaveprof.model import (
    RATE_OTHERS,
    Timeline,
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
        mine_waiting = [x[np.isin(x["segment"], segments)] for x in spans]
        waited = _union_length(np.concatenate(mine_waiting)) if spans else 0.0
        any_wait = any(len(x) for x in mine_waiting)
        # When one of these fires nothing writes summary.json, so the message is all
        # the next reader gets: it carries what they would otherwise have to derive
        # from the file that was never written -- how many warps the whole is summed
        # over, and how long the parts are on their own.
        here = f"{name}, {_many(int(mine.sum()), 'warp')}"
        if any_wait:
            joined = np.concatenate(mine_waiting)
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
                "waiting_pct": _pct(waited, total) if any_wait else None,
            }
        )
    return rows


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
