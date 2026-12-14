"""Capability: turn the decoded timeline into files a person looks at.

Responsible for: the overview figure and the Perfetto trace, one module per
format; and the one choice both share: which SMs and CTAs are shown in
detail. Sharing it guarantees that the SM enlarged in the figure is in the
trace too.
Not responsible for: any number in the summary (decode); reading records
(decode).

Adding an output format is adding a module here.

    figure  overview.png: one static picture, to get the gist (Spec 4.1 item 7)
    trace   the Perfetto file, to look closely (Spec 4.1 item 8, UI 4.5)

What is shown in detail (UI 4.2, "what the figure shows"): the SM whose
busy time is the median of all SMs, and on it the CTA whose duration is the
median of the CTAs that ran there. For now on the first GPU only: how
several GPUs are shown is decided with the merged timeline (after the
pause in Spec 10).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from weaveprof.formats.probe import ProbeSpec, expand_warp_roles, resolve_warp_roles
from weaveprof.model import Timeline


@dataclass(frozen=True)
class Selection:
    """Which SMs and CTAs are shown in detail. None: the engine chooses."""

    sms: tuple[int, ...] | None
    ctas: tuple[int, ...] | None


def select(timelines: Sequence[Timeline], asked: Selection) -> Selection:
    """Settle what is shown in detail: what was asked for, otherwise what fits.

    Not everything fits: one kernel can write more than ten million records.
    When an SM or CTA is not explicitly requested, prefer CTAs (and their SMs)
    that executed the largest number of distinct declared regions before taking
    the median busy time or duration. This avoids picking a cluster follower CTA
    whose specialized warps are idle; when every CTA covers the same number of
    regions, the selection matches the plain median over all SMs and CTAs.
    """
    timeline = timelines[0] if timelines else None
    ctas = cta_spans(timeline) if timeline is not None else np.zeros(0, CTA)
    if not len(ctas):
        return asked
    coverage = _cta_region_coverage(timeline, ctas["cta"])
    best = ctas[coverage == int(coverage.max())]
    cand_sms = np.unique(best["sm"])
    if asked.sms:
        sm = asked.sms[0]
    else:
        busy = [_union(ctas[ctas["sm"] == s]) for s in cand_sms]
        sm = int(cand_sms[np.argsort(busy, kind="stable")[len(cand_sms) // 2]])
    if asked.ctas:
        return Selection((sm,), asked.ctas)
    on_sm_mask = ctas["sm"] == sm
    on_sm = ctas[on_sm_mask]
    if not len(on_sm):
        return Selection((sm,), None)
    on_sm_cov = coverage[on_sm_mask]
    on_sm = on_sm[on_sm_cov == int(on_sm_cov.max())]
    duration = on_sm["end"] - on_sm["start"]
    cta = int(on_sm["cta"][np.argsort(duration, kind="stable")[len(on_sm) // 2]])
    return Selection((sm,), (cta,))


def _cta_region_coverage(timeline: Timeline, cta_ids: np.ndarray) -> np.ndarray:
    """For each CTA in sorted `cta_ids`: how many distinct declared regions it executed."""
    counts = np.zeros(len(cta_ids), dtype=np.int64)
    if not len(cta_ids) or not timeline.refs:
        return counts
    n = timeline.warps_per_cta
    for ref in timeline.refs:
        rows = timeline.spans.get(ref)
        if rows is None or not len(rows):
            continue
        ran = np.unique(rows["segment"] // n)
        at = np.searchsorted(cta_ids, ran)
        valid = (at < len(cta_ids)) & (cta_ids[np.minimum(at, len(cta_ids) - 1)] == ran)
        counts[at[valid]] += 1
    return counts


# One row per CTA that started: its number, its SM, its first warp in, its last warp out (ns).
CTA = np.dtype([("cta", "<i8"), ("sm", "<i8"), ("start", "<f8"), ("end", "<f8")])


def cta_spans(timeline: Timeline) -> np.ndarray:
    """Each CTA of the timeline, from its warps."""
    w = timeline.warps
    ctas, first = np.unique(w["cta"], return_index=True)
    at = np.searchsorted(ctas, w["cta"])
    out = np.zeros(len(ctas), CTA)
    out["cta"], out["sm"] = ctas, w["sm"][first]
    out["start"], out["end"] = np.inf, -np.inf
    np.minimum.at(out["start"], at, w["start"])
    np.maximum.at(out["end"], at, w["end"])
    return out


def _union(spans: np.ndarray) -> float:
    """Time covered by at least one of these intervals."""
    order = np.argsort(spans["start"])
    start, end = spans["start"][order], spans["end"][order]
    reach = np.maximum.accumulate(end)
    before = np.concatenate([[-np.inf], reach[:-1]])
    return float(np.maximum(0.0, end - np.maximum(start, before)).sum())


def warp_roles_of(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: Sequence[int] | None = None,
) -> dict[int, str]:
    """Resolve display role names for each warp lane of `timeline` (optionally scoped to `ctas`).

    Delegates to the shared three-tier resolver in `formats.probe` so figure panels
    and Perfetto track names stay strictly consistent (Spec 9).
    """
    wpc = timeline.warps_per_cta
    if wpc <= 0:
        return {}
    cta_filter = np.asarray(list(ctas), dtype=np.int64) if ctas is not None else None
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
        if cta_filter is not None:
            rows = rows[np.isin(rows["segment"] // wpc, cta_filter)]
            if not len(rows):
                continue
        warps = (rows["segment"] % wpc).astype(np.int64)
        durs = np.maximum(0.0, rows["end"] - rows["start"])
        counts = np.bincount(warps, minlength=wpc)
        dur_sums = np.bincount(warps, weights=durs, minlength=wpc)
        for w in range(wpc):
            if counts[w] > 0:
                executed[w].append(reg_idx)
                durations[(w, reg_idx)] = float(dur_sums[w])

    active_issues: dict[int, str] = {}
    for op_ref, rows in sorted(timeline.issues.items()):
        if not len(rows):
            continue
        if cta_filter is not None:
            rows = rows[np.isin(rows["segment"] // wpc, cta_filter)]
            if not len(rows):
                continue
        parts = op_ref.strip("/").split("/")
        if len(parts) >= 2 and parts[0] == "async" and parts[1].isdigit():
            idx = int(parts[1])
            op_name = probe.async_ops[idx].name if idx < len(probe.async_ops) else op_ref
        else:
            op_name = op_ref
        for w in np.unique(rows["segment"] % wpc).tolist():
            active_issues.setdefault(int(w), op_name)

    return resolve_warp_roles(
        probe,
        wpc,
        executed,
        region_durations=durations,
        active_issue_warps=active_issues,
    )


def warp_roles_by_cta(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: Sequence[int] | None = None,
) -> dict[int, dict[int, str]]:
    """Resolve display role names per `(cta, warp)` in a single vectorized pass.

    Preserves distinct roles across heterogeneous CTAs (e.g. cluster leaders vs
    followers or per-CTA specialized phases) while reusing the shared three-tier
    `resolve_warp_roles` rules in O(events) without per-CTA array scans.
    """
    wpc = timeline.warps_per_cta
    if wpc <= 0:
        return {}
    # Validate explicit warp_roles bounds against warps_per_cta even if no CTAs ran.
    expand_warp_roles(probe.warp_roles, warps_per_cta=wpc)
    if ctas is not None:
        target_ctas = sorted({int(c) for c in ctas})
        cta_filter: np.ndarray | None = np.asarray(target_ctas, dtype=np.int64)
    elif len(timeline.warps):
        target_ctas = [int(c) for c in np.unique(timeline.warps["cta"]).tolist()]
        cta_filter = None
    else:
        return {}
    if not target_ctas:
        return {}

    exec_by_cta: dict[int, dict[int, list[int]]] = {
        c: {w: [] for w in range(wpc)} for c in target_ctas
    }
    dur_by_cta: dict[int, dict[tuple[int, int], float]] = {c: {} for c in target_ctas}
    iss_by_cta: dict[int, dict[int, str]] = {c: {} for c in target_ctas}

    for ref in timeline.refs:
        parts = ref.strip("/").split("/")
        if len(parts) < 2 or parts[0] != "regions" or not parts[1].isdigit():
            continue
        reg_idx = int(parts[1])
        rows = timeline.spans.get(ref)
        if rows is None or not len(rows):
            continue
        if cta_filter is not None:
            rows = rows[np.isin(rows["segment"] // wpc, cta_filter)]
            if not len(rows):
                continue
        segs, inv = np.unique(rows["segment"], return_inverse=True)
        durs = np.maximum(0.0, rows["end"] - rows["start"])
        dur_sums = np.bincount(inv, weights=durs)
        for seg, dur in zip(segs.tolist(), dur_sums.tolist(), strict=True):
            c_id, w = int(seg) // wpc, int(seg) % wpc
            if c_id in exec_by_cta:
                exec_by_cta[c_id][w].append(reg_idx)
                dur_by_cta[c_id][(w, reg_idx)] = float(dur)

    for op_ref, rows in sorted(timeline.issues.items()):
        if not len(rows):
            continue
        if cta_filter is not None:
            rows = rows[np.isin(rows["segment"] // wpc, cta_filter)]
            if not len(rows):
                continue
        parts = op_ref.strip("/").split("/")
        if len(parts) >= 2 and parts[0] == "async" and parts[1].isdigit():
            idx = int(parts[1])
            op_name = probe.async_ops[idx].name if idx < len(probe.async_ops) else op_ref
        else:
            op_name = op_ref
        for seg in np.unique(rows["segment"]).tolist():
            c_id, w = int(seg) // wpc, int(seg) % wpc
            if c_id in iss_by_cta:
                iss_by_cta[c_id].setdefault(w, op_name)

    return {
        c_id: resolve_warp_roles(
            probe,
            wpc,
            exec_by_cta[c_id],
            region_durations=dur_by_cta[c_id],
            active_issue_warps=iss_by_cta[c_id],
        )
        for c_id in target_ctas
    }
