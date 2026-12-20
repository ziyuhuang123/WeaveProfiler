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
median of the CTAs that ran there, chosen from the mainstream representative
group with the widest effective (non-empty-path) region and warp coverage.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from weaveprof.engine.formats.probe import ProbeSpec, expand_warp_roles, resolve_warp_roles
from weaveprof.engine.model import RATE_OTHERS, Timeline, bimodal_empty_stats, warp_anchor_sets


@dataclass(frozen=True)
class Selection:
    """Which SMs and CTAs are shown in detail. None: the engine chooses."""

    sms: tuple[int, ...] | None
    ctas: tuple[int, ...] | None


@dataclass(frozen=True)
class CtaFeatures:
    """Per-CTA structural and timing features used for representative selection."""

    cta: int
    sm: int
    duration: float
    active_warp_mask: int
    active_warp_count: int
    effective_regions: frozenset[str]
    empty_path_regions: frozenset[str]
    event_count: int
    wait_ratio: float
    reliable: bool


def cta_features(timeline: Timeline) -> tuple[CtaFeatures, ...]:
    """Extract per-CTA coverage, bimodal empty-path, active-warp, and timing features."""
    ctas = cta_spans(timeline)
    n_ctas = len(ctas)
    if not n_ctas:
        return ()
    cta_ids = ctas["cta"]
    wpc = max(int(timeline.warps_per_cta), 1)

    w = timeline.warps
    w_at = np.searchsorted(cta_ids, w["cta"])
    w_dur = np.maximum(0.0, w["end"] - w["start"])
    cta_warp_time = np.bincount(w_at, weights=w_dur, minlength=n_ctas)
    bad_warp = (w["lost"] > 0) | (~w["closed"]) | (w["rate_from"] >= RATE_OTHERS)
    bad_per_cta = np.bincount(w_at, weights=bad_warp.astype(np.int64), minlength=n_ctas)

    cta_event_count = np.zeros(n_ctas, dtype=np.int64)
    cta_wait_ns = np.zeros(n_ctas, dtype=np.float64)
    effective_regs: list[set[str]] = [set() for _ in range(n_ctas)]
    empty_regs: list[set[str]] = [set() for _ in range(n_ctas)]
    active_masks = [0] * n_ctas

    def _cta_pos(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        at = np.searchsorted(cta_ids, ids)
        valid = (at < n_ctas) & (cta_ids[np.minimum(at, n_ctas - 1)] == ids)
        return at, valid

    def _mark_active(segs: np.ndarray) -> None:
        if not len(segs):
            return
        at, valid = _cta_pos(segs // wpc)
        for ci, seg in zip(at[valid].tolist(), segs[valid].tolist(), strict=True):
            active_masks[ci] |= 1 << (seg % wpc)

    for ref in timeline.refs:
        rows = timeline.spans.get(ref)
        if rows is None or not len(rows):
            continue
        durs = np.maximum(0.0, rows["end"] - rows["start"])
        uniq_ctas, inv_c = np.unique(rows["segment"] // wpc, return_inverse=True)
        cta_totals = np.bincount(inv_c, weights=durs)
        cta_counts = np.bincount(inv_c)
        cta_stats = bimodal_empty_stats(cta_totals)
        cta_cutoff = float(cta_stats["threshold_ns"]) if cta_stats is not None else None

        at_c, valid_c = _cta_pos(uniq_ctas)
        empty_cta_set: set[int] = set()
        for local_i in np.nonzero(valid_c)[0].tolist():
            ci = int(at_c[local_i])
            cta_event_count[ci] += int(cta_counts[local_i])
            if cta_cutoff is not None and float(cta_totals[local_i]) <= cta_cutoff:
                empty_regs[ci].add(ref)
                empty_cta_set.add(int(uniq_ctas[local_i]))
            else:
                effective_regs[ci].add(ref)

        # Exclude empty-path CTAs and empty-path warp segments from active_warp_mask.
        uniq_segs, inv_s = np.unique(rows["segment"], return_inverse=True)
        seg_totals = np.bincount(inv_s, weights=durs)
        seg_stats = bimodal_empty_stats(seg_totals)
        keep = np.ones(len(uniq_segs), dtype=bool)
        if empty_cta_set:
            keep &= ~np.isin(uniq_segs // wpc, list(empty_cta_set))
        if seg_stats is not None:
            keep &= seg_totals > float(seg_stats["threshold_ns"])
        _mark_active(uniq_segs[keep])

    for rows in timeline.issues.values():
        if len(rows):
            _mark_active(np.unique(rows["segment"]))
    for span_ref, rows in timeline.spans.items():
        if "/wait/" not in span_ref or not len(rows):
            continue
        at_w, valid_w = _cta_pos(rows["segment"] // wpc)
        if valid_w.any():
            np.add.at(
                cta_wait_ns,
                at_w[valid_w],
                np.maximum(0.0, rows["end"][valid_w] - rows["start"][valid_w]),
            )
        _mark_active(np.unique(rows["segment"]))

    return tuple(
        CtaFeatures(
            cta=int(ctas["cta"][i]),
            sm=int(ctas["sm"][i]),
            duration=max(0.0, float(ctas["end"][i] - ctas["start"][i])),
            active_warp_mask=active_masks[i],
            active_warp_count=active_masks[i].bit_count(),
            effective_regions=frozenset(effective_regs[i]),
            empty_path_regions=frozenset(empty_regs[i]),
            event_count=int(cta_event_count[i]),
            wait_ratio=(
                min(1.0, float(cta_wait_ns[i]) / float(cta_warp_time[i]))
                if cta_warp_time[i] > 0.0
                else 0.0
            ),
            reliable=bool(bad_per_cta[i] == 0),
        )
        for i in range(n_ctas)
    )


def _best_candidates(pool: Sequence[CtaFeatures]) -> list[CtaFeatures]:
    """Filter CTAs to the mainstream reliable group with widest effective coverage."""
    if not pool:
        return []
    reliable = [f for f in pool if f.reliable]
    work = reliable if reliable else list(pool)
    best_score = max((len(f.effective_regions), f.active_warp_count) for f in work)
    best = [f for f in work if (len(f.effective_regions), f.active_warp_count) == best_score]
    if len(best) >= 5:
        durs = np.array([f.duration for f in best], dtype=np.float64)
        q1, q3 = np.percentile(durs, [25.0, 75.0])
        iqr = float(q3 - q1)
        med = float(np.median(durs))
        if iqr > 0.0:
            lo, hi = float(q1) - 3.0 * iqr, float(q3) + 3.0 * iqr
            trimmed = [f for f in best if lo <= f.duration <= hi]
        elif med > 0.0:
            trimmed = [f for f in best if 0.2 * med <= f.duration <= 5.0 * med]
        else:
            trimmed = best
        if trimmed:
            best = trimmed
    return best


def _median_cta(candidates: Sequence[CtaFeatures]) -> int:
    """Pick the median-duration CTA, breaking exact duration ties by typical wait/count."""
    if len(candidates) == 1:
        return candidates[0].cta
    med_wait = float(np.median([f.wait_ratio for f in candidates]))
    med_cnt = float(np.median([f.event_count for f in candidates]))
    ordered = sorted(
        candidates,
        key=lambda f: (
            f.duration,
            abs(f.wait_ratio - med_wait),
            abs(f.event_count - med_cnt),
            f.cta,
        ),
    )
    return ordered[len(ordered) // 2].cta


def select(timelines: Sequence[Timeline], asked: Selection) -> Selection:
    """Settle what is shown in detail: what was asked for, otherwise what fits.

    When `asked.ctas` is given without `asked.sms`, looks up each requested CTA's
    physical SM from the timeline so SM and CTA stay consistent.

    When an SM or CTA is not explicitly requested, extracts per-CTA features, detects
    bimodal empty-path regions (e.g. a cluster follower entering an empty conditional
    envelope), scores CTAs by effective region coverage and active warp count, trims
    extreme outliers, and picks the median busy SM and median-duration CTA within the
    representative group.
    """
    timeline = timelines[0] if timelines else None
    ctas = cta_spans(timeline) if timeline is not None else np.zeros(0, CTA)
    if not len(ctas):
        return asked
    if asked.ctas and not asked.sms:
        by_cta = {int(row["cta"]): int(row["sm"]) for row in ctas}
        found_sms = tuple(dict.fromkeys(by_cta[c] for c in asked.ctas if c in by_cta))
        return Selection(found_sms or None, asked.ctas)

    features = cta_features(timeline)
    best = _best_candidates(features)
    cand_sms = np.unique([f.sm for f in best])
    if asked.sms:
        sm = asked.sms[0]
    else:
        busy = [_union(ctas[ctas["sm"] == s]) for s in cand_sms]
        sm = int(cand_sms[np.argsort(busy, kind="stable")[len(cand_sms) // 2]])
    if asked.ctas:
        return Selection((sm,), asked.ctas)
    # Keep final CTA selection inside the globally filtered candidate set so
    # trimmed outliers can never be re-admitted on the chosen SM.
    on_sm_best = [f for f in best if f.sm == sm]
    if not on_sm_best:
        on_sm = [f for f in features if f.sm == sm]
        if not on_sm:
            return Selection((sm,), None)
        on_sm_best = _best_candidates(on_sm)
    return Selection((sm,), (_median_cta(on_sm_best),))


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


def _async_op_name(probe: ProbeSpec, op_ref: str) -> str:
    parts = op_ref.strip("/").split("/")
    if len(parts) >= 2 and parts[0] == "async" and parts[1].isdigit():
        idx = int(parts[1])
        if idx < len(probe.async_ops):
            return probe.async_ops[idx].name
    return op_ref


def _resolve_role_buckets(
    timeline: Timeline,
    probe: ProbeSpec,
    buckets: Sequence[int],
    *,
    per_cta: bool,
    cta_filter: np.ndarray | None,
) -> dict[int, dict[int, str]]:
    """Collect per-bucket (whole or per-CTA) role inputs and resolve via `formats.probe`."""
    wpc = timeline.warps_per_cta
    obs: dict[int, set[int]] = {k: set() for k in buckets}
    unrel: dict[int, set[int]] = {k: set() for k in buckets}
    exe: dict[int, dict[int, list[int]]] = {k: {w: [] for w in range(wpc)} for k in buckets}
    dur: dict[int, dict[tuple[int, int], float]] = {k: {} for k in buckets}
    iss: dict[int, dict[int, str]] = {k: {} for k in buckets}
    waits: dict[int, dict[int, str]] = {k: {} for k in buckets}

    wrows = timeline.warps
    if cta_filter is not None and len(wrows):
        wrows = wrows[np.isin(wrows["cta"], cta_filter)]
    if len(wrows):
        if not per_cta:
            obs[0], unrel[0] = warp_anchor_sets(wrows)
        else:
            rel: dict[int, set[int]] = {k: set() for k in buckets}
            for c_id, w_lane, rfrom in zip(
                wrows["cta"].tolist(),
                wrows["warp"].tolist(),
                wrows["rate_from"].tolist(),
                strict=True,
            ):
                if c_id in obs:
                    obs[c_id].add(w_lane)
                    if rfrom < RATE_OTHERS:
                        rel[c_id].add(w_lane)
            for k in buckets:
                unrel[k] = obs[k] - rel[k]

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
        dur_sums = np.bincount(inv, weights=np.maximum(0.0, rows["end"] - rows["start"]))
        for seg, d in zip(segs.tolist(), dur_sums.tolist(), strict=True):
            c_id, w = seg // wpc, seg % wpc
            k = c_id if per_cta else 0
            if k in exe:
                key_d = (w, reg_idx)
                if key_d not in dur[k]:
                    exe[k][w].append(reg_idx)
                dur[k][key_d] = dur[k].get(key_d, 0.0) + float(d)

    async_sources = [
        (iss, _async_op_name(probe, op_ref), rows)
        for op_ref, rows in sorted(timeline.issues.items())
    ] + [
        (waits, _async_op_name(probe, span_ref.split("/wait/")[0]), rows)
        for span_ref, rows in sorted(timeline.spans.items())
        if "/wait/" in span_ref
    ]
    for target, op_name, rows in async_sources:
        if not len(rows):
            continue
        if cta_filter is not None:
            rows = rows[np.isin(rows["segment"] // wpc, cta_filter)]
            if not len(rows):
                continue
        for seg in np.unique(rows["segment"]).tolist():
            c_id, w = seg // wpc, seg % wpc
            k = c_id if per_cta else 0
            if k in target:
                target[k].setdefault(w, op_name)

    return {
        k: resolve_warp_roles(
            probe,
            wpc,
            exe[k],
            region_durations=dur[k],
            active_issue_warps=iss[k],
            active_wait_warps=waits[k],
            observed_warps=obs[k],
            unreliable_warps=unrel[k],
        )
        for k in buckets
    }


def warp_roles_of(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: Sequence[int] | None = None,
) -> dict[int, str]:
    """Resolve display role names for each warp lane of `timeline` (optionally scoped to `ctas`)."""
    if timeline.warps_per_cta <= 0:
        return {}
    cta_filter = np.asarray(list(ctas), dtype=np.int64) if ctas is not None else None
    return _resolve_role_buckets(timeline, probe, (0,), per_cta=False, cta_filter=cta_filter)[0]


def warp_roles_by_cta(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: Sequence[int] | None = None,
) -> dict[int, dict[int, str]]:
    """Resolve display role names per `(cta, warp)` in a single vectorized pass."""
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
    return _resolve_role_buckets(
        timeline, probe, target_ctas, per_cta=True, cta_filter=cta_filter
    )
