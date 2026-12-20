"""Panel data model, the interval/dominant-stage engine, and Panel B.

Responsible for: the `Panel`/overview dataclasses and bar/tick primitives every panel
shares, the exact continuous-interval aggregation behind Panel B's raster, Panel B's
smoothing and rendering, folded-CTA and dense-row bar aggregation, and the multi-GPU
overview (data and rendering).
Not responsible for: warp-level views (see `_zoom`) or hardware curves (see `_power`).
"""

import bisect
import math
import re
from collections import Counter, namedtuple
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from weaveprof.export._async import (
    AsyncStrip,
    _merged_intervals_us,
)
from weaveprof.export._colors import (
    _region_family,
)
from weaveprof.formats.probe import ProbeSpec, expand_warp_roles
from weaveprof.model import (
    CaptureData,
    Timeline,
)

BAR = np.dtype(
    [("row", "<i8"), ("start", "<f8"), ("end", "<f8"), ("kind", "<i8"), ("level", "<i8")]
)


WAIT = -1


TICK = np.dtype([("row", "<i8"), ("time", "<f8")])


PANEL_B_IMG_W = 2000


PANEL_B_COARSE_BINS = 160


PANEL_B_FLICKER_THRESHOLD = 0.14


PANEL_B_WAIT_DOM_RATIO = 3.0  # wait overrides active work only when wait > 3x work (>75%)


PANEL_B_MAX_SUBLANES = 8  # stack per-SM concurrent CTA sub-lanes up to 8 solid rows/SM


PANEL_C_FOLD_THRESHOLD = 24  # above this many warp rows Panel C stops drawing every warp


PANEL_C_PER_CTA_MAX = 16  # concurrent CTAs summarised as 1 row each; beyond it, one real CTA


_FOLDED_CTA_BATCH = 128  # chunk cap for exact per-CTA dominant-stage aggregation


PANEL_C_DENSE_MIN_BARS = 120


PANEL_C_DENSE_MAX_MED_PX = 3.6


PANEL_C_DENSE_BINS = 180


# Subtle semantic tie-break for simultaneous specialized roles on Panel B (never beats >=2x vote).
_STAGE_PRIORITY: dict[str | None, float] = {
    "compute": 1.18,
    "load": 1.10,
    "comm": 1.10,
    "dispatch": 1.08,
    "reduce": 1.06,
    "epilogue": 1.00,
    "store": 1.00,
    "barrier": 0.96,
    None: 1.02,
}


@dataclass(frozen=True)
class Panel:
    title: str
    rows: tuple[str, ...]
    bars: np.ndarray
    ticks: np.ndarray
    span: tuple[float, float]
    kind: str = "warps"  # "sm_waterfall" | "warps" | "zoom"
    raster: np.ndarray | None = None
    raster_extent: tuple[float, float, float, float] | None = None
    concurrency: np.ndarray | None = None  # (W,) mean concurrent CTAs/SM for Panel B
    max_concurrency: float = 1.0
    async_strips: tuple[AsyncStrip, ...] = ()
    y_label: str = ""
    x_label: str = ""
    zoom_span: tuple[float, float] | None = None
    zoom_cta: int | None = None
    zoom_reason: str | None = None
    zoom_selection: str | None = None
    zoom_omitted_reason: str | None = None
    unobserved_rows: frozenset[int] = frozenset()
    idle_in_window_rows: frozenset[int] = frozenset()
    folded: bool = False
    folded_mode: str = ""  # "" (unfolded warps) | "per_cta" (1 row per concurrent CTA)
    cta_envelopes: tuple[tuple[int, int, float, float], ...] = ()
    n_slots: int = 1
    slot_size: int = 0
    panel_sm: int | None = None
    panel_cta: int | None = None  # the single CTA drawn, or the serial chain's anchor CTA
    cta_count: int = 0
    row_roles: tuple[str, ...] = ()
    async_rail_spans: tuple[tuple[int, float, float], ...] = ()
    stage_shares: tuple[tuple[int, float], ...] = ()
    # Extreme-concurrency serial chain: a full-core activity track drawn above the warp rows
    # so a long CTA spanning the short representative chain never leaves the core's life blank.
    core_activity: tuple[tuple[float, float, int], ...] = ()  # (start_us, end_us, kind) union
    core_activity_label: str = ""
    core_busy_us: float = 0.0  # union busy time of every CTA on the physical core
    chain_busy_us: float = 0.0  # busy time of the displayed serial chain
    displayed_cta_ids: tuple[int, ...] = ()  # CTA IDs the serial chain actually unfolds
    total_cta_count: int = 0  # every CTA that ran on the physical core
    cta_groups: tuple[tuple[int, ...], ...] = ()  # ordered CTA IDs per concurrent shared-row group
    unit_ids: tuple[int, ...] = ()  # physical IDs in compact row order


GpuOverviewRow = namedtuple(
    "GpuOverviewRow", "gpu_label start_us end_us duration_us active_sms stage_shares "
    "wait_pct is_shown is_fastest is_slowest timeline_segments", defaults=(False, False, False, ()),
)


MultiGpuOverview = namedtuple(
    "MultiGpuOverview", "rows span_us min_us p50_us max_us skew_ratio launch_stagger_us "
    "shared_clock shown_gpu fastest_gpu slowest_gpu sm_count min_wait_pct max_wait_pct",
    defaults=(None, 0.0, 0.0),
)


def _eff_xlim(
    span: tuple[float, float], xlim: tuple[float, float] | None
) -> tuple[float, float]:
    s = xlim if xlim is not None and xlim[1] > xlim[0] else span
    return s if s[1] > s[0] else (0.0, 1.0)


def _sm_cta_set(ctas: np.ndarray, sm: int | None) -> set[int]:
    if sm is None or not len(ctas):
        return set()
    return {int(c) for c in ctas["cta"][ctas["sm"] == sm]}


def _gpu_sort_key(label: str) -> tuple[int, int, str]:
    s = str(label).strip()
    return (0, int(s), s) if s.isdigit() else (1, 0, s)


def _matches_kernel_name(nm: str, target: str) -> bool:
    base = nm.split("(", 1)[0].split("<", 1)[0].strip() if nm else ""
    return bool(nm and target) and (
        nm == target or base == target or base.endswith(f"::{target}")
        or (nm.startswith(("_Z", "__Z")) and any(
            nm[m.end() : m.end() + int(m.group())] == target for m in re.finditer(r"\d+", nm)
        ))
    )


def _collector_gpu_offsets_us(
    capture: CaptureData | None, labels: Sequence[str], probe: ProbeSpec, shown: str | None = None
) -> dict[str, float] | None:
    kernels = getattr(capture, "kernels", None) if capture is not None else None
    if kernels is None or not len(kernels):
        return None
    names, mangled = getattr(capture, "names", ()), getattr(capture, "mangled", ())
    matched_idx = {
        i for i in range(max(len(names), len(mangled)))
        if (i < len(names) and _matches_kernel_name(str(names[i]), probe.kernel))
        or (i < len(mangled) and _matches_kernel_name(str(mangled[i]), probe.kernel))
    }
    wanted, ref = set(labels), (shown if shown is not None else (labels[0] if labels else ""))
    by_dev, pids, has_pid = {}, {}, "pid" in (kernels.dtype.names or ())
    for row in (kernels if matched_idx else ()):
        if int(row["name"]) in matched_idx and (dev_key := str(int(row["device"]))) in wanted:
            if has_pid:
                pids.setdefault(dev_key, set()).add(int(row["pid"]))
            by_dev.setdefault(dev_key, []).append(int(row["start"]))
    if len(by_dev) < 2 or len(by_dev) != len(wanted) or ref not in by_dev or any(
        len(ps) > 1 for ps in pids.values()
    ):
        return None
    return {dev: (vals[-1] - by_dev[ref][-1]) / 1e3 for dev, vals in by_dev.items()}


def _exclusive_region_grid(
    timeline: Timeline, probe: ProbeSpec, t0_us: float, dur_us: float, n_bins: int,
) -> np.ndarray:
    n_reg = len(probe.regions)
    grid = np.zeros((n_reg, max(1, n_bins)), dtype=np.float64)
    if n_reg == 0 or dur_us <= 0.0 or n_bins <= 0:
        return grid
    reg_spans = []
    for ridx in range(n_reg):
        if (arr := timeline.spans.get(f"/regions/{ridx}")) is not None and len(arr):
            sa, ea = np.asarray(arr["start"], np.float64), np.asarray(arr["end"], np.float64)
            ok = np.isfinite(sa) & np.isfinite(ea) & (ea > sa)
            if bool(ok.any()):
                reg_spans.append((ridx, np.asarray(arr["segment"][ok], np.int64), sa[ok], ea[ok]))
                _accumulate_intervals(
                    grid, np.full(int(ok.sum()), ridx, np.int64),
                    sa[ok] / 1e3 - t0_us, ea[ok] / 1e3 - t0_us, 0.0, dur_us,
                )
    nested = timeline.nested
    has_nest = bool((nested["parent"] >= 0).any()) if len(nested) else (len(reg_spans) >= 2)
    if not reg_spans or not has_nest:
        return grid
    by_seg: dict[int, list[tuple[float, float, int]]] = {}
    for ridx, sgs, sa_ok, ea_ok in reg_spans:
        for sg, s0, e0 in zip(sgs.tolist(), sa_ok.tolist(), ea_ok.tolist(), strict=True):
            by_seg.setdefault(int(sg), []).append((s0, e0, ridx))
    subs: list[tuple[int, float, float]] = []
    for ivs in (v for v in by_seg.values() if len(v) >= 2):
        ivs.sort(key=lambda x: (x[0], -(x[1] - x[0]), x[2]))
        stk: list[tuple[float, int]] = []
        for s0, e0, ridx in ivs:
            while stk and stk[-1][0] <= s0:
                stk.pop()
            if stk and e0 <= stk[-1][0]:
                subs.append((stk[-1][1], s0 / 1e3 - t0_us, e0 / 1e3 - t0_us))
            stk.append((e0, ridx))
    if subs:
        _accumulate_intervals(
            grid, np.fromiter((x[0] for x in subs), np.int64, len(subs)),
            np.fromiter((x[1] for x in subs), np.float64, len(subs)),
            np.fromiter((x[2] for x in subs), np.float64, len(subs)), 0.0, dur_us, sign=-1.0,
        )
    np.maximum(grid, 0.0, out=grid)
    return grid


def _timeline_gpu_segments(
    timeline: Timeline, probe: ProbeSpec, start_us: float, dur_us: float, n_bins: int = 480,
) -> tuple[tuple[float, float, int], ...]:
    if dur_us <= 0.0 or not len(probe.regions) or not len(timeline.warps) or n_bins <= 0:
        return ()
    t0_us = float(np.asarray(timeline.warps["start"], np.float64).min()) / 1e3
    grid = _exclusive_region_grid(timeline, probe, t0_us, dur_us, n_bins)
    dom = np.where(grid.max(axis=0) > 1e-12, grid.argmax(axis=0), -1)
    bin_w, segs, cur_k, cur_b0 = dur_us / n_bins, [], int(dom[0]), 0
    for b in range(1, n_bins):
        if (k := int(dom[b])) != cur_k:
            segs.append((start_us + cur_b0 * bin_w, start_us + b * bin_w, cur_k))
            cur_k, cur_b0 = k, b
    segs.append((start_us + cur_b0 * bin_w, start_us + n_bins * bin_w, cur_k))
    return tuple(segs)


def _timeline_gpu_overview_stats(
    timeline: Timeline, probe: ProbeSpec,
) -> tuple[float, int, tuple[tuple[int, float], ...], float]:
    w = timeline.warps
    if not len(w):
        return 0.0, 0, (), 0.0
    s_w, e_w = np.asarray(w["start"], np.float64), np.asarray(w["end"], np.float64)
    if not (np.isfinite(s_w).all() and np.isfinite(e_w).all()) or bool((e_w < s_w).any()):
        return 0.0, 0, (), 0.0
    t0_ns = float(s_w.min())
    dur_us, active_sms = max(0.0, float(e_w.max()) - t0_ns) / 1e3, int(len(np.unique(w["sm"])))
    total_warp_ns = float((e_w - s_w).sum())
    if total_warp_ns <= 0.0:
        return dur_us, active_sms, (), 0.0
    wait_by_seg: dict[int, list[tuple[float, float]]] = {}
    for arr in (
        *(timeline.spans.get(f"/regions/{i}") for i, r in enumerate(probe.regions) if r.waiting),
        *(a for p, a in timeline.spans.items() if "/wait/" in p),
    ):
        if arr is not None and len(arr):
            sa, ea = np.asarray(arr["start"], np.float64), np.asarray(arr["end"], np.float64)
            ok = np.isfinite(sa) & np.isfinite(ea) & (ea > sa)
            for sg, s0, e0 in zip(
                arr["segment"][ok].tolist(), sa[ok].tolist(), ea[ok].tolist(), strict=True
            ):
                wait_by_seg.setdefault(int(sg), []).append((s0 / 1e3, e0 / 1e3))
    wait_ns = 1e3 * sum(e - s for ivs in wait_by_seg.values() for s, e in _merged_intervals_us(ivs))
    self_ns = _exclusive_region_grid(timeline, probe, t0_ns / 1e3, dur_us, 1)[:, 0] * 1e3
    shares = tuple(
        (i, float(self_ns[i]) / total_warp_ns)
        for i in range(len(probe.regions)) if float(self_ns[i]) / total_warp_ns >= 0.005
    )
    return dur_us, active_sms, shares, min(100.0, 100.0 * wait_ns / total_warp_ns)


# --- Shared vectorized continuous interval & dominant-stage engine -----------


def _accumulate_intervals(
    grid: np.ndarray,
    rows: np.ndarray,
    starts_us: np.ndarray,
    ends_us: np.ndarray,
    w0: float,
    x_span: float,
    *,
    sign: float = 1.0,
    weights: np.ndarray | None = None,
) -> None:
    """Add exact weighted continuous overlap duration into `grid[row, bin]` (vectorized)."""
    n_rows, n_bins = grid.shape
    if not len(rows) or x_span <= 0.0 or n_rows <= 0 or n_bins <= 0:
        return
    bin_w = x_span / n_bins
    s = np.clip(starts_us - w0, 0.0, x_span)
    e = np.clip(ends_us - w0, 0.0, x_span)
    valid = (rows >= 0) & (rows < n_rows) & (e > s)
    if not valid.any():
        return

    r = rows[valid]
    s, e = s[valid], e[valid]
    w_mult = (
        (weights[valid] * sign) if weights is not None else np.full(len(r), sign, dtype=np.float64)
    )
    b0 = np.clip((s / bin_w).astype(np.int64), 0, n_bins - 1)
    b1 = np.clip((e / bin_w).astype(np.int64), 0, n_bins - 1)

    same = b0 == b1
    if same.any():
        np.add.at(grid, (r[same], b0[same]), (e[same] - s[same]) * w_mult[same])

    span = ~same
    if span.any():
        rs, b0s, b1s = r[span], b0[span], b1[span]
        ss, es, ws = s[span], e[span], w_mult[span]
        np.add.at(grid, (rs, b0s), ((b0s + 1) * bin_w - ss) * ws)
        np.add.at(grid, (rs, b1s), (es - b1s * bin_w) * ws)
        has_mid = b1s > (b0s + 1)
        if has_mid.any():
            diff = np.zeros((n_rows, n_bins + 1), dtype=np.float64)
            mid_val = bin_w * ws[has_mid]
            np.add.at(diff, (rs[has_mid], b0s[has_mid] + 1), mid_val)
            np.add.at(diff, (rs[has_mid], b1s[has_mid]), -mid_val)
            grid += np.cumsum(diff[:, :-1], axis=1)


def _compute_lane_weights(timeline: Timeline, probe: ProbeSpec) -> np.ndarray:
    """Compute per-warp-lane role-balanced weights (1 vote per distinct warp role group).

    Uniform kernels (all warps same role) receive equal weights across every warp;
    warp-specialized kernels (e.g. 1 MMA warp vs 4 epilogue warps) normalize each role
    group to 1 vote so dominant-stage heatmaps are not flooded by replicated helper warps.
    """
    wpc = max(1, timeline.warps_per_cta)
    if wpc <= 1:
        return np.ones(1, dtype=np.float64)
    explicit = expand_warp_roles(probe.warp_roles, warps_per_cta=wpc)
    lane_regs: dict[int, set[int]] = {w: set() for w in range(wpc)}
    nested = timeline.nested
    if len(nested) and len(timeline.refs):
        ref_to_reg = [
            int(r.rsplit("/", 1)[1])
            if r.startswith("/regions/") and r.rsplit("/", 1)[1].isdigit()
            else -1
            for r in timeline.refs
        ]
        # Sample up to 64k spans evenly so large traces stay O(1) fast
        step = max(1, len(nested) // 65536)
        sub = nested[::step]
        for seg, ref_i in zip(sub["segment"].tolist(), sub["ref"].tolist(), strict=True):
            reg = ref_to_reg[ref_i] if 0 <= ref_i < len(ref_to_reg) else -1
            if 0 <= reg < len(probe.regions):
                lane_regs[int(seg) % wpc].add(reg)

    keys: dict[int, tuple[str, ...]] = {}
    for w in range(wpc):
        if w in explicit and explicit[w].strip():
            keys[w] = ("exp", explicit[w].strip().lower())
            continue
        regs = sorted(lane_regs[w])
        if regs:
            roles = sorted({
                str(probe.regions[r].role).strip().lower() for r in regs if probe.regions[r].role
            })
            keys[w] = ("role", *roles) if roles else ("reg", *(str(r) for r in regs))
        else:
            keys[w] = ("unobs", str(w))
    counts = Counter(keys.values())
    return np.array([1.0 / counts[keys[w]] for w in range(wpc)], dtype=np.float64)


def _subtract_sorted_intervals(
    s: float, e: float, cuts: Sequence[tuple[float, float]], cut_starts: Sequence[float]
) -> list[tuple[float, float]]:
    """Return disjoint sub-intervals of `[s, e]` remaining after removing sorted disjoint cuts."""
    if e <= s or not cuts:
        return [(s, e)] if e > s else []
    i, cur, n, out = max(0, bisect.bisect_left(cut_starts, s) - 1), s, len(cuts), []
    while i < n and cuts[i][0] < e:
        cs, ce = cuts[i]
        if ce > cur:
            if cs > cur:
                out.append((cur, min(cs, e)))
            cur = max(cur, ce)
            if cur >= e:
                break
        i += 1
    if cur < e:
        out.append((cur, e))
    return out


def _pack_iv_batch(
    items: Sequence[tuple[int, float, float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.fromiter((x[0] for x in items), dtype=np.int64, count=len(items)),
        np.fromiter((x[1] for x in items), dtype=np.float64, count=len(items)),
        np.fromiter((x[2] for x in items), dtype=np.float64, count=len(items)),
        np.fromiter((x[3] for x in items), dtype=np.float64, count=len(items)),
    )


def _aggregate_dominant_stages(
    timeline: Timeline,
    probe: ProbeSpec,
    seg_to_row: np.ndarray,
    n_rows: int,
    window: tuple[float, float],
    n_bins: int,
    *,
    role_balanced: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact self-time dominant stage aggregation over `(n_rows, n_bins)` with merged wait union."""
    max_seg = len(seg_to_row) - 1
    x_span, wpc = window[1] - window[0], max(1, timeline.warps_per_cta)
    lane_w = _compute_lane_weights(timeline, probe) if role_balanced else np.ones(wpc, np.float64)
    n_regions = len(probe.regions)
    ref_to_reg = np.array(
        [
            int(r.rsplit("/", 1)[1])
            if r.startswith("/regions/") and r.rsplit("/", 1)[1].isdigit()
            else -1
            for r in timeline.refs
        ],
        dtype=np.int64,
    )
    region_refs: list[tuple[int, np.ndarray]] = []
    if max_seg >= 0:
        for ref, reg_idx in zip(timeline.refs, ref_to_reg.tolist(), strict=True):
            arr = timeline.spans.get(ref)
            if not (0 <= reg_idx < n_regions) or arr is None or not len(arr):
                continue
            segs = arr["segment"]
            in_r = (segs >= 0) & (segs <= max_seg)
            if in_r.any():
                sub = arr[in_r]
                keep = seg_to_row[sub["segment"]] >= 0
                if keep.any():
                    region_refs.append((reg_idx, sub[keep]))
    region_refs.sort(key=lambda item: item[0])

    # 1. Per-segment merged wait union across all `waiting=True` regions and async `/wait/` spans.
    raw_waits: dict[int, list[tuple[float, float]]] = {}
    wait_arrays = [sub for reg_idx, sub in region_refs if probe.regions[reg_idx].waiting]
    for wref, warr in timeline.spans.items():
        if "/wait/" in wref and len(warr) and max_seg >= 0:
            ws = warr["segment"]
            in_r = (ws >= 0) & (ws <= max_seg)
            if in_r.any():
                wsub = warr[in_r]
                wsub = wsub[seg_to_row[wsub["segment"]] >= 0]
                if len(wsub):
                    wait_arrays.append(wsub)
    for wsub in wait_arrays:
        for seg, s_ns, e_ns in zip(
            wsub["segment"].tolist(), wsub["start"].tolist(), wsub["end"].tolist(), strict=True
        ):
            if e_ns > s_ns:
                raw_waits.setdefault(int(seg), []).append((s_ns / 1e3, e_ns / 1e3))

    merged_waits: dict[int, tuple[list[tuple[float, float]], list[float]]] = {}
    total_wait = np.zeros((n_rows, n_bins), dtype=np.float64)
    mw_items: list[tuple[int, float, float, float]] = []
    for seg, ivs in raw_waits.items():
        if m_ivs := _merged_intervals_us(ivs):
            merged_waits[seg] = (m_ivs, [iv[0] for iv in m_ivs])
            r_i, w_i = int(seg_to_row[seg]), float(lane_w[seg % wpc])
            mw_items.extend((r_i, ws, we, w_i) for ws, we in m_ivs)
    if mw_items:
        mr, ms, me, mw = _pack_iv_batch(mw_items)
        _accumulate_intervals(total_wait, mr, ms, me, window[0], x_span, weights=mw)

    # 2. Direct nested children of `waiting=True` regions (for `best_wait_kind` argmax only).
    nested = timeline.nested
    wait_sub: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    if len(nested) and len(ref_to_reg) and max_seg >= 0:
        n_segs = nested["segment"]
        in_n = (n_segs >= 0) & (n_segs <= max_seg) & (nested["parent"] >= 0)
        if in_n.any():
            sub_n = nested[in_n]
            sub_n = sub_n[seg_to_row[sub_n["segment"]] >= 0]
            if len(sub_n):
                p_reg = ref_to_reg[nested["ref"][sub_n["parent"]]]
                for reg_k in np.unique(p_reg).tolist():
                    if 0 <= reg_k < n_regions and probe.regions[int(reg_k)].waiting:
                        m = p_reg == reg_k
                        cs = sub_n["segment"][m]
                        wait_sub.setdefault(int(reg_k), []).append((
                            seg_to_row[cs], sub_n["start"][m] / 1e3,
                            sub_n["end"][m] / 1e3, lane_w[cs % wpc],
                        ))

    # 3. Non-waiting positive spans & parent subtractions with merged wait union excised.
    wait_seg_arr = np.fromiter(merged_waits.keys(), dtype=np.int64, count=len(merged_waits))
    work_pos: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    work_sub: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for reg_idx, sub in region_refs:
        if probe.regions[reg_idx].waiting:
            continue
        s_segs, p_idx = sub["segment"], sub["parent"]
        p_regs = np.full(len(sub), -1, dtype=np.int64)
        if len(nested) and len(ref_to_reg):
            hp = (p_idx >= 0) & (p_idx < len(nested))
            if hp.any():
                pr_v = ref_to_reg[nested["ref"][p_idx[hp]]]
                non_w = np.array(
                    [0 <= int(k) < n_regions and not probe.regions[int(k)].waiting for k in pr_v],
                    dtype=bool,
                )
                p_regs[np.flatnonzero(hp)[non_w]] = pr_v[non_w]

        has_w = np.isin(s_segs, wait_seg_arr) if len(wait_seg_arr) else np.zeros(len(sub), bool)
        if (~has_w).any():
            fast, f_pr = sub[~has_w], p_regs[~has_w]
            fs = fast["segment"]
            f_r, f_s, f_e, f_w = (
                seg_to_row[fs], fast["start"] / 1e3, fast["end"] / 1e3, lane_w[fs % wpc]
            )
            work_pos.setdefault(reg_idx, []).append((f_r, f_s, f_e, f_w))
            for pk in np.unique(f_pr[f_pr >= 0]).tolist():
                m = f_pr == pk
                work_sub.setdefault(int(pk), []).append((f_r[m], f_s[m], f_e[m], f_w[m]))
        if has_w.any():
            slow = sub[has_w]
            pos_items: list[tuple[int, float, float, float]] = []
            sub_p: dict[int, list[tuple[int, float, float, float]]] = {}
            for seg, s_ns, e_ns, pr in zip(
                slow["segment"].tolist(), slow["start"].tolist(), slow["end"].tolist(),
                p_regs[has_w].tolist(), strict=True,
            ):
                cuts, cut_starts = merged_waits[int(seg)]
                rem = _subtract_sorted_intervals(s_ns / 1e3, e_ns / 1e3, cuts, cut_starts)
                if not rem:
                    continue
                r_i, w_i = int(seg_to_row[seg]), float(lane_w[seg % wpc])
                batch = [(r_i, rs, re_, w_i) for rs, re_ in rem]
                pos_items.extend(batch)
                if pr >= 0:
                    sub_p.setdefault(pr, []).extend(batch)
            if pos_items:
                work_pos.setdefault(reg_idx, []).append(_pack_iv_batch(pos_items))
            for pk, items in sub_p.items():
                work_sub.setdefault(pk, []).append(_pack_iv_batch(items))

    best_work_score = np.zeros((n_rows, n_bins), dtype=np.float64)
    best_work_kind = np.full((n_rows, n_bins), -1, dtype=np.int32)
    total_work = np.zeros((n_rows, n_bins), dtype=np.float64)
    best_wait_dur = np.zeros((n_rows, n_bins), dtype=np.float64)
    best_wait_kind = np.full((n_rows, n_bins), -1, dtype=np.int32)
    reg_acc = np.zeros((n_rows, n_bins), dtype=np.float64)

    for reg_idx, sub in region_refs:
        reg_acc.fill(0.0)
        if probe.regions[reg_idx].waiting:
            s_segs = sub["segment"]
            _accumulate_intervals(
                reg_acc, seg_to_row[s_segs], sub["start"] / 1e3, sub["end"] / 1e3,
                window[0], x_span, weights=lane_w[s_segs % wpc],
            )
            for sr, ss, se, sw in wait_sub.get(reg_idx, ()):
                _accumulate_intervals(reg_acc, sr, ss, se, window[0], x_span, sign=-1.0, weights=sw)
            np.maximum(reg_acc, 0.0, out=reg_acc)
            better = reg_acc > best_wait_dur
            best_wait_dur = np.where(better, reg_acc, best_wait_dur)
            best_wait_kind = np.where(better, reg_idx, best_wait_kind)
        else:
            for pr_r, pr_s, pr_e, pr_w in work_pos.get(reg_idx, ()):
                _accumulate_intervals(reg_acc, pr_r, pr_s, pr_e, window[0], x_span, weights=pr_w)
            for sr, ss, se, sw in work_sub.get(reg_idx, ()):
                _accumulate_intervals(reg_acc, sr, ss, se, window[0], x_span, sign=-1.0, weights=sw)
            np.maximum(reg_acc, 0.0, out=reg_acc)
            total_work += reg_acc
            prio = (
                _STAGE_PRIORITY.get(_region_family(probe.regions[reg_idx]), 1.02)
                if role_balanced else 1.0
            )
            score = reg_acc * prio
            # Break <1.5% near-ties deterministically by declaration order to avoid jitter stripes.
            better = score > (best_work_score * 1.015)
            best_work_score = np.where(better, score, best_work_score)
            best_work_kind = np.where(better, reg_idx, best_work_kind)

    return best_work_kind, best_wait_kind, total_work, total_wait


def _sweep_sm_cta_peaks(
    ctas: np.ndarray,
    sm_to_row: Mapping[int, int],
    n_sms: int,
    window: tuple[float, float],
    n_bins: int,
) -> tuple[np.ndarray, int]:
    """Exact half-open `[start, end)` sweep-line for per-(SM, bin) & global peak CTA count."""
    bin_peak = np.zeros((n_sms, n_bins), dtype=np.int32)
    w0_ns, w1_ns = window[0] * 1e3, window[1] * 1e3
    span_ns = w1_ns - w0_ns
    if not len(ctas) or n_sms <= 0 or n_bins <= 0 or span_ns <= 0.0:
        return bin_peak, 1
    bin_w_ns = span_ns / n_bins
    by_row: dict[int, list[tuple[int, int]]] = {}
    for sm, s_ns, e_ns in zip(
        ctas["sm"].tolist(), ctas["start"].tolist(), ctas["end"].tolist(), strict=True
    ):
        row = sm_to_row.get(int(sm), -1)
        if row >= 0 and e_ns > s_ns:
            evs = by_row.setdefault(row, [])
            evs.append((int(s_ns), 1))
            evs.append((int(e_ns), -1))

    true_max = 1
    for row, evs in by_row.items():
        evs.sort(key=lambda item: (item[0], item[1]))  # -1 before +1 on exact boundary handoff
        depth, prev_t, i, n_ev = 0, evs[0][0], 0, len(evs)
        row_arr = bin_peak[row]
        while i < n_ev:
            t = evs[i][0]
            if t > prev_t and depth > 0:
                if depth > true_max:
                    true_max = depth
                a, b = max(float(prev_t), w0_ns), min(float(t), w1_ns)
                if b > a:
                    k0 = max(0, min(n_bins - 1, int((a - w0_ns) / bin_w_ns)))
                    while k0 + 1 < n_bins and (w0_ns + (k0 + 1) * bin_w_ns) <= a:
                        k0 += 1
                    while k0 > 0 and (w0_ns + k0 * bin_w_ns) > a:
                        k0 -= 1
                    k1 = max(0, min(n_bins - 1, int(math.ceil((b - w0_ns) / bin_w_ns)) - 1))
                    while k1 + 1 < n_bins and (w0_ns + (k1 + 1) * bin_w_ns) < b:
                        k1 += 1
                    while k1 >= 0 and (w0_ns + k1 * bin_w_ns) >= b:
                        k1 -= 1
                    if k0 <= k1:
                        np.maximum(row_arr[k0 : k1 + 1], depth, out=row_arr[k0 : k1 + 1])
            while i < n_ev and evs[i][0] == t:
                depth += evs[i][1]
                i += 1
            prev_t = t
    return bin_peak, true_max


def _panel_b_flicker_rate(dom_kind: np.ndarray) -> float:
    """Fraction of adjacent colored pixel pairs `(sm, x)` / `(sm, x+1)` that change stage."""
    colored = dom_kind >= -1
    if dom_kind.shape[1] < 2:
        return 0.0
    adj = colored[:, :-1] & colored[:, 1:]
    n_pairs = int(adj.sum())
    if n_pairs <= 0:
        return 0.0
    return float((adj & (dom_kind[:, :-1] != dom_kind[:, 1:])).sum()) / float(n_pairs)


def _smooth_panel_b_noisy_sms(
    best_work_kind: np.ndarray,
    best_wait_kind: np.ndarray,
    total_work: np.ndarray,
    total_wait: np.ndarray,
    sm_is_active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-SM adaptive anti-flicker smoothing strictly inside contiguous colored runs."""
    n_sms, width = best_work_kind.shape
    fine_wait = (
        sm_is_active & (total_wait > 1e-12) & (total_wait > PANEL_B_WAIT_DOM_RATIO * total_work)
    )
    fine_work = sm_is_active & (total_work > 1e-12) & (~fine_wait) & (best_work_kind >= 0)
    dom_kind = np.full((n_sms, width), -2, dtype=np.int32)
    dom_kind[fine_work] = best_work_kind[fine_work]
    dom_kind[fine_wait] = np.where(best_wait_kind[fine_wait] >= 0, best_wait_kind[fine_wait], WAIT)
    has_stage = dom_kind >= -1

    out_work = fine_work.copy()
    out_wait = fine_wait.copy()
    out_wk = best_work_kind.copy()
    out_wt = best_wait_kind.copy()
    if width < 2:
        return out_work, out_wait, out_wk, out_wt

    adj = has_stage[:, :-1] & has_stage[:, 1:]
    row_pairs = adj.sum(axis=1)
    row_flips = (adj & (dom_kind[:, :-1] != dom_kind[:, 1:])).sum(axis=1)
    noisy_sms = np.flatnonzero(
        (row_pairs > 0) & (row_flips > PANEL_B_FLICKER_THRESHOLD * row_pairs)
    )
    if not len(noisy_sms):
        return out_work, out_wait, out_wk, out_wt

    coarse_step = max(1, width // PANEL_B_COARSE_BINS)
    padded = np.empty(width + 2, dtype=bool)
    padded[0] = False
    padded[-1] = False

    for sm_i in noisy_sms.tolist():
        padded[1:-1] = has_stage[sm_i]
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        for run_s, run_e in zip(edges[0::2].tolist(), edges[1::2].tolist(), strict=True):
            run_len = run_e - run_s
            if run_len < coarse_step:
                continue
            n_win = max(1, int(round(run_len / float(coarse_step))))
            w_edges = np.rint(np.linspace(run_s, run_e, n_win + 1)).astype(np.int64)
            for wi in range(n_win):
                ws, we = int(w_edges[wi]), int(w_edges[wi + 1])
                if we <= ws:
                    continue
                twk_sl = total_work[sm_i, ws:we]
                twt_sl = total_wait[sm_i, ws:we]
                sum_wk, sum_wt = float(twk_sl.sum()), float(twt_sl.sum())
                if sum_wt > 1e-12 and sum_wt > PANEL_B_WAIT_DOM_RATIO * sum_wk:
                    weights_wt: dict[int, float] = {}
                    for kv, wv in zip(
                        best_wait_kind[sm_i, ws:we].tolist(), twt_sl.tolist(), strict=True
                    ):
                        if wv > 1e-12:
                            kk = kv if kv >= 0 else WAIT
                            weights_wt[kk] = weights_wt.get(kk, 0.0) + wv
                    if weights_wt:
                        best_k, best_w = WAIT, -1.0
                        for kk in sorted(weights_wt, key=lambda x: (x < 0, x)):
                            if weights_wt[kk] > best_w * 1.015:
                                best_k, best_w = kk, weights_wt[kk]
                        out_wait[sm_i, ws:we] = True
                        out_work[sm_i, ws:we] = False
                        out_wt[sm_i, ws:we] = best_k
                elif sum_wk > 1e-12:
                    weights_wk: dict[int, float] = {}
                    for kv, wv in zip(
                        best_work_kind[sm_i, ws:we].tolist(), twk_sl.tolist(), strict=True
                    ):
                        if kv >= 0 and wv > 1e-12:
                            weights_wk[kv] = weights_wk.get(kv, 0.0) + wv
                    if weights_wk:
                        best_k, best_w = -1, -1.0
                        for kk in sorted(weights_wk):
                            if weights_wk[kk] > best_w * 1.015:
                                best_k, best_w = kk, weights_wk[kk]
                        if best_k >= 0:
                            out_work[sm_i, ws:we] = True
                            out_wait[sm_i, ws:we] = False
                            out_wk[sm_i, ws:we] = best_k
    return out_work, out_wait, out_wk, out_wt


# --- Bar extraction & tick helpers -------------------------------------------


def _executions(
    timeline: Timeline, probe: ProbeSpec, row_of_segment: dict[int, int], outermost_only: bool
) -> tuple[np.ndarray, np.ndarray]:
    def chosen(segments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        row = np.array([row_of_segment.get(int(s), -1) for s in segments], np.int64)
        return row >= 0, row

    found = [np.zeros(0, BAR)]
    if len(timeline.nested):
        keep, row = chosen(timeline.nested["segment"])
        depth = _depth(timeline.nested)
        if outermost_only:
            keep &= depth == 0
        bars = np.zeros(int(keep.sum()), BAR)
        bars["row"], bars["level"] = row[keep], depth[keep]
        bars["start"] = timeline.nested["start"][keep] / 1e3
        bars["end"] = timeline.nested["end"][keep] / 1e3
        region_of_ref = np.array([int(r.rsplit("/", 1)[1]) for r in timeline.refs], np.int64)
        bars["kind"] = region_of_ref[timeline.nested["ref"][keep]]
        found.append(bars)
    for ref, span in timeline.spans.items():
        if "/wait/" in ref:
            keep, row = chosen(span["segment"])
            waits = np.zeros(int(keep.sum()), BAR)
            waits["row"], waits["kind"] = row[keep], WAIT
            waits["start"], waits["end"] = span["start"][keep] / 1e3, span["end"][keep] / 1e3
            found.append(waits)
    ticks = [_no_ticks()]
    for issue in timeline.issues.values():
        keep, row = chosen(issue["segment"])
        tick = np.zeros(int(keep.sum()), TICK)
        tick["row"], tick["time"] = row[keep], issue["time"][keep] / 1e3
        ticks.append(tick)
    return np.concatenate(found), np.concatenate(ticks)


def _depth(nested: np.ndarray) -> np.ndarray:
    depth = np.zeros(len(nested), np.int64)
    parent = nested["parent"].copy()
    while (inside := parent >= 0).any():
        depth[inside] += 1
        parent[inside] = nested["parent"][parent[inside]]
    return depth


def _places(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    place = np.zeros(len(start), np.int64)
    free_at: list[float] = []
    for i in np.argsort(start, kind="stable"):
        row = next((r for r, t in enumerate(free_at) if t <= start[i]), len(free_at))
        if row == len(free_at):
            free_at.append(0.0)
        free_at[row], place[i] = end[i], row
    return place


def _no_ticks() -> np.ndarray:
    return np.zeros(0, TICK)
