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
from typing import Any

import numpy as np

from weaveprof.engine.export._async import (
    AsyncStrip,
    _merged_intervals_us,
)
from weaveprof.engine.export._colors import (
    PANEL_B_UNOBSERVED_RGB,
    PANEL_B_WAIT_RGB,
    ZOOM_ACCENT,
    ZOOM_FILL,
    _hex_to_rgb_u8,
    _region_family,
)
from weaveprof.engine.export._typography import (
    LEGEND_FILTER_MIN_REGIONS,
    _format_duration_us,
    _nice_sm_tick_step,
)
from weaveprof.engine.formats.probe import ProbeSpec, expand_warp_roles
from weaveprof.engine.model import (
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


# --- Panel B: all physical SMs concurrency strip + exact heatmap -------------


def _unit_row_label(
    sm: int, unit_name: str, unit_groups: Sequence[tuple[str, int, int]]
) -> str:
    for gname, gcount, gstart in unit_groups:
        if gstart <= sm < gstart + gcount:
            width = 2 if gcount >= 10 else 1
            return f"{gname} {sm - gstart:0{width}d}"
    return f"{unit_name} {sm}"


def _unit_block_spans(timeline: Timeline, ctas: np.ndarray) -> np.ndarray:
    """Per-(physical unit, block) activity spans for Panel B.

    Homogeneous blocks run every lane on one unit so `ctas` is returned unchanged.
    Heterogeneous blocks (lanes on distinct physical units) emit one span per
    `(sm, cta)` pair so every active unit family appears on its own Panel B row.
    """
    warps = timeline.warps
    if not len(warps) or not len(ctas):
        return ctas
    # Fast check: homogeneous when every warp's unit matches its CTA's first-lane unit.
    cta_sm = dict(zip(ctas["cta"].tolist(), ctas["sm"].tolist(), strict=True))
    if all(cta_sm.get(int(c)) == int(s) for c, s in zip(
        warps["cta"].tolist(), warps["sm"].tolist(), strict=True
    )):
        return ctas
    grouped: dict[tuple[int, int], tuple[float, float]] = {}
    for c, s, st, en in zip(
        warps["cta"].tolist(), warps["sm"].tolist(),
        warps["start"].tolist(), warps["end"].tolist(), strict=True,
    ):
        key = (int(s), int(c))
        prev = grouped.get(key)
        grouped[key] = (
            (min(prev[0], float(st)), max(prev[1], float(en)))
            if prev is not None else (float(st), float(en))
        )
    out = np.zeros(len(grouped), dtype=ctas.dtype)
    for idx, ((sm_id, cta_id), (st, en)) in enumerate(sorted(grouped.items())):
        out["cta"][idx] = cta_id
        out["sm"][idx] = sm_id
        out["start"][idx] = st
        out["end"][idx] = en
    return out


def _every_sm(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: np.ndarray,
    sm_count: int | None,
    window: tuple[float, float],
    region_hex: Sequence[str],
    zoom_span: tuple[float, float] | None = None,
    unit_name: str = "SM",
    block_name: str = "CTA",
    unit_groups: Sequence[tuple[str, int, int]] = (),
) -> Panel:
    ctas = _unit_block_spans(timeline, ctas)
    ran = np.unique(ctas["sm"])
    top = int(ran.max()) + 1 if len(ran) else 0
    bars = np.zeros(len(ctas), BAR)
    bars["start"], bars["end"] = ctas["start"] / 1e3, ctas["end"] / 1e3
    bars["kind"] = WAIT - 1
    units = f"{unit_name}s"
    # CU IDs may encode topology. Gaps in this ID space are not idle CUs.
    compact = unit_name == "CU" and top > len(ran)
    if compact:
        rows = tuple(f"Row {i + 1}" for i in range(len(ran)))
        sm_to_row = {int(s): i for i, s in enumerate(ran.tolist())}
        bars["row"] = np.searchsorted(ran, ctas["sm"])
        count = f"{len(ran)} of {sm_count}" if sm_count else str(len(ran))
        of = f"{count} CUs ran a {block_name} · rows ordered by CU ID"
    elif sm_count and top > sm_count:
        rows = tuple(_unit_row_label(int(sm), unit_name, unit_groups) for sm in ran)
        sm_to_row = {int(s): i for i, s in enumerate(ran.tolist())}
        bars["row"] = np.searchsorted(ran, ctas["sm"])
        of = f"{len(ran)} {units} active (IDs extend past {sm_count - 1})"
        if len(ran) < sm_count:
            of += f", {sm_count - len(ran)} idle IDs unknown"
    else:
        n_rows = max(sm_count or 0, top)
        rows = tuple(_unit_row_label(sm, unit_name, unit_groups) for sm in range(n_rows))
        sm_to_row = {s: s for s in range(n_rows)}
        bars["row"] = ctas["sm"]
        grp_sfx = (
            f" ({' + '.join(f'{c} {n}' for n, c, _s in unit_groups)})" if unit_groups else ""
        )
        of = (
            f"{len(ran)} of {sm_count} {units}{grp_sfx} ran a {block_name}"
            if sm_count
            else f"{len(ran)} {units} ran a {block_name} "
            f"(the {unit_name} count of the GPU not given)"
        )
    panel_b_shares: dict[int, float] | None = (
        {} if len(probe.regions) > LEGEND_FILTER_MIN_REGIONS else None
    )
    raster, mean_conc, max_conc = _build_panel_b_raster(
        timeline, probe, ctas, sm_to_row, len(rows), window, region_hex,
        out_stage_shares=panel_b_shares,
    )
    return Panel(
        title=f"(B) {of} — per-{unit_name} role-balanced dominant stage & {block_name} concurrency",
        rows=rows,
        bars=bars,
        ticks=_no_ticks(),
        span=window,
        kind="sm_waterfall",
        unit_ids=tuple(map(int, ran)) if compact else (),
        raster=raster,
        raster_extent=(window[0], window[1], max(len(rows), 1) - 0.5, -0.5),
        concurrency=mean_conc,
        max_concurrency=max_conc,
        y_label=(
            f"Active CU row (1–{len(rows)})" if compact else
            f"Physical {unit_name} ({len(rows)})" if rows else f"Physical {unit_name}"
        ),
        x_label="",
        zoom_span=zoom_span,
        stage_shares=tuple(sorted(panel_b_shares.items())) if panel_b_shares else (),
    )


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


def _build_panel_b_raster(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: np.ndarray,
    sm_to_row: Mapping[int, int],
    n_sms: int,
    window: tuple[float, float],
    region_hex: Sequence[str],
    *,
    out_stage_shares: dict[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build solid `(max(1, n_sms * n_lanes), PANEL_B_IMG_W, 3)` RGB bitmap + `(W,)` mean CTAs/SM.

    When multiple CTAs run concurrently on an SM (`max_cta_per_sm > 1`), each SM row is subdivided
    vertically into `min(max_cta_per_sm, PANEL_B_MAX_SUBLANES)` stacked CTA sub-lanes painted in
    100% solid stage RGB (vacant sub-lanes remain pure white — never alpha-faded).
    """
    mean_conc = np.zeros(PANEL_B_IMG_W, dtype=np.float64)
    x_span = window[1] - window[0]
    warps = timeline.warps
    if not n_sms or x_span <= 0.0 or not len(ctas) or not len(warps):
        return np.full((max(1, n_sms), PANEL_B_IMG_W, 3), 255, dtype=np.uint8), mean_conc, 1.0

    cta_rows = np.array([sm_to_row.get(int(s), -1) for s in ctas["sm"].tolist()], dtype=np.int64)
    cta_active = np.zeros((n_sms, PANEL_B_IMG_W), dtype=np.float64)
    _accumulate_intervals(
        cta_active, cta_rows, ctas["start"] / 1e3, ctas["end"] / 1e3, window[0], x_span
    )
    bin_w = x_span / PANEL_B_IMG_W
    mean_conc = (cta_active / max(bin_w, 1e-12)).mean(axis=0)

    _, max_cta_per_sm = _sweep_sm_cta_peaks(ctas, sm_to_row, n_sms, window, PANEL_B_IMG_W)
    n_lanes = min(max(1, max_cta_per_sm), PANEL_B_MAX_SUBLANES)
    n_sub = n_sms * n_lanes
    img = np.full((n_sub, PANEL_B_IMG_W, 3), 255, dtype=np.uint8)

    cta_to_sub: dict[tuple[int, int], int] = {}
    if n_lanes == 1:
        for cta_id, row_i in zip(ctas["cta"].tolist(), cta_rows.tolist(), strict=True):
            if row_i >= 0:
                cta_to_sub[(row_i, int(cta_id))] = row_i
    else:
        by_sm: dict[int, list[tuple[int, int, int]]] = {}
        for cta_id, row_i, s_ns, e_ns in zip(
            ctas["cta"].tolist(), cta_rows.tolist(),
            ctas["start"].tolist(), ctas["end"].tolist(), strict=True,
        ):
            if row_i >= 0:
                by_sm.setdefault(row_i, []).append((int(s_ns), int(e_ns), int(cta_id)))
        for row_i, items in by_sm.items():
            # Place longer CTAs in top sub-lanes on start-time ties so tails drop cleanly
            items.sort(key=lambda it: (it[0], -it[1], it[2]))
            lanes = _places(
                np.array([it[0] for it in items], dtype=np.float64),
                np.array([it[1] for it in items], dtype=np.float64),
            )
            for (_, _, cta_id), lane in zip(items, lanes.tolist(), strict=True):
                cta_to_sub[(row_i, cta_id)] = row_i * n_lanes + min(int(lane), n_lanes - 1)

    max_seg = int(warps["segment"].max())
    seg_to_sub = np.full(max_seg + 1, -1, dtype=np.int64)
    warp_sub = np.array(
        [
            cta_to_sub.get((sm_to_row[int(s)], int(c)), sm_to_row[int(s)] * n_lanes)
            if int(s) in sm_to_row
            else -1
            for c, s in zip(warps["cta"].tolist(), warps["sm"].tolist(), strict=True)
        ],
        dtype=np.int64,
    )
    seg_to_sub[warps["segment"]] = warp_sub

    active_warp_dur = np.zeros((n_sub, PANEL_B_IMG_W), dtype=np.float64)
    _accumulate_intervals(
        active_warp_dur, warp_sub, warps["start"] / 1e3, warps["end"] / 1e3, window[0], x_span
    )
    cta_sub_rows = np.array(
        [cta_to_sub.get((row_i, int(c)), -1) for c, row_i in zip(
            ctas["cta"].tolist(), cta_rows.tolist(), strict=True
        )],
        dtype=np.int64,
    )
    cta_sub_active = np.zeros((n_sub, PANEL_B_IMG_W), dtype=np.float64)
    _accumulate_intervals(
        cta_sub_active, cta_sub_rows, ctas["start"] / 1e3, ctas["end"] / 1e3, window[0], x_span
    )
    sub_is_active = (active_warp_dur > 1e-12) | (cta_sub_active > 1e-12)

    best_work_kind, best_wait_kind, total_work, total_wait = _aggregate_dominant_stages(
        timeline, probe, seg_to_sub, n_sub, window, PANEL_B_IMG_W, role_balanced=True
    )

    img[sub_is_active] = PANEL_B_UNOBSERVED_RGB
    rgb_lut = np.array([_hex_to_rgb_u8(h) for h in region_hex], dtype=np.uint8)
    wait_fallback = np.array(PANEL_B_WAIT_RGB, dtype=np.uint8)

    work_dom, wait_dom, best_work_kind, best_wait_kind = _smooth_panel_b_noisy_sms(
        best_work_kind, best_wait_kind, total_work, total_wait, sub_is_active
    )

    if work_dom.any() and len(rgb_lut):
        ys, xs = np.nonzero(work_dom)
        wk = best_work_kind[ys, xs]
        ok = wk >= 0
        if ok.any():
            img[ys[ok], xs[ok]] = rgb_lut[wk[ok]]
    if wait_dom.any():
        ys, xs = np.nonzero(wait_dom)
        wk = best_wait_kind[ys, xs]
        base = np.where(
            (wk >= 0)[:, None],
            rgb_lut[np.maximum(wk, 0)] if len(rgb_lut) else wait_fallback,
            wait_fallback,
        )
        img[ys, xs] = base
    if out_stage_shares is not None:
        out_stage_shares.clear()
        painted = work_dom | wait_dom
        colored_px = int(painted.sum())
        if colored_px > 0:
            counts: Counter[int] = Counter()
            work_only = work_dom & (~wait_dom) & (best_work_kind >= 0)
            if work_only.any():
                vals, cnts = np.unique(best_work_kind[work_only], return_counts=True)
                for kv, cv in zip(vals.tolist(), cnts.tolist(), strict=True):
                    counts[int(kv)] += int(cv)
            wait_only = wait_dom & (best_wait_kind >= 0)
            if wait_only.any():
                vals, cnts = np.unique(best_wait_kind[wait_only], return_counts=True)
                for kv, cv in zip(vals.tolist(), cnts.tolist(), strict=True):
                    counts[int(kv)] += int(cv)
            for kv, cv in counts.items():
                out_stage_shares[kv] = float(cv) / float(colored_px)
    return img, mean_conc, float(max_cta_per_sm)


def _build_folded_cta_bars(
    timeline: Timeline,
    probe: ProbeSpec,
    on_sm: np.ndarray,
    row_of_cta: np.ndarray,
    n_rows: int,
    window: tuple[float, float],
) -> tuple[np.ndarray, dict[int, int]]:
    """Aggregate dominant-stage BARs strictly per CTA (never contaminating across CTAs)."""
    wpc = max(1, timeline.warps_per_cta)
    row_of_seg = {
        int(cta) * wpc + w: int(r)
        for cta, r in zip(on_sm["cta"].tolist(), row_of_cta.tolist(), strict=True)
        for w in range(wpc)
    }
    if not n_rows or window[1] <= window[0] or not row_of_seg:
        return np.zeros(0, BAR), row_of_seg

    w0, w1 = window[0], window[1]
    span = w1 - w0
    bin_w = span / PANEL_B_IMG_W
    eps = 1e-9 * max(1.0, span)
    n_ctas = len(on_sm)

    runs: list[tuple[int, float, float, int]] = []
    for b0 in range(0, n_ctas, _FOLDED_CTA_BATCH):
        batch = on_sm[b0 : b0 + _FOLDED_CTA_BATCH]
        batch_rows = row_of_cta[b0 : b0 + _FOLDED_CTA_BATCH]
        n_batch = len(batch)
        batch_ctas = batch["cta"].tolist()
        max_seg = max(int(c) * wpc + (wpc - 1) for c in batch_ctas)
        seg_to_local = np.full(max_seg + 1, -1, dtype=np.int64)
        for local_i, cta in enumerate(batch_ctas):
            base = int(cta) * wpc
            if base >= 0:
                seg_to_local[base : base + wpc] = local_i

        best_wk, best_wt, tot_wk, tot_wt = _aggregate_dominant_stages(
            timeline, probe, seg_to_local, n_batch, window, PANEL_B_IMG_W, role_balanced=True
        )
        wait_dom = (tot_wt > 1e-12) & (tot_wt > PANEL_B_WAIT_DOM_RATIO * tot_wk)
        work_dom = (tot_wk > 1e-12) & (~wait_dom)
        dom_kind = np.full((n_batch, PANEL_B_IMG_W), -2, dtype=np.int32)
        dom_kind[work_dom] = best_wk[work_dom]
        dom_kind[wait_dom] = np.where(best_wt[wait_dom] >= 0, best_wt[wait_dom], WAIT)

        for local_i, (r_i, s_ns, e_ns) in enumerate(
            zip(
                batch_rows.tolist(),
                batch["start"].tolist(),
                batch["end"].tolist(),
                strict=True,
            )
        ):
            a_cta, b_cta = max(w0, float(s_ns) / 1e3), min(w1, float(e_ns) / 1e3)
            if b_cta - a_cta <= eps:
                continue
            rk = dom_kind[local_i]
            bx0 = max(0, min(PANEL_B_IMG_W - 1, int(math.floor((a_cta - w0 + eps) / bin_w))))
            bx1 = max(bx0 + 1, min(PANEL_B_IMG_W, int(math.ceil((b_cta - w0 - eps) / bin_w))))
            x = bx0
            while x < bx1:
                k = int(rk[x])
                if k < -1:
                    x += 1
                    continue
                xe = x + 1
                while xe < bx1 and int(rk[xe]) == k:
                    xe += 1
                bs = max(a_cta, w0 + x * bin_w)
                be = min(b_cta, w0 + xe * bin_w)
                if be - bs > eps:
                    runs.append((int(r_i), bs, be, k))
                x = xe

    bars = np.zeros(len(runs), BAR)
    if runs:
        bars["row"] = [r[0] for r in runs]
        bars["start"] = [r[1] for r in runs]
        bars["end"] = [r[2] for r in runs]
        bars["kind"] = [r[3] for r in runs]
        bars["level"] = 0
    return bars, row_of_seg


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


def _draw_zoom_box(
    ax: Any, z0: float, z1: float, y0: float, y_h: float, *, lw: float = 1.55, fill: bool = False
) -> None:
    """Draw a high-contrast zoom highlight box with white halo so it pops over dark heatmaps."""
    from matplotlib.patches import Rectangle

    zw = max(z1 - z0, 1e-6)
    if fill:
        ax.add_patch(Rectangle(
            (z0, y0), zw, y_h, facecolor=ZOOM_FILL, edgecolor="none", alpha=0.32, zorder=4.7
        ))
    ax.add_patch(Rectangle(
        (z0, y0), zw, y_h, facecolor="none", edgecolor="#FFFFFF",
        linewidth=lw + 1.15, alpha=0.84, zorder=5.0,
    ))
    ax.add_patch(Rectangle(
        (z0, y0), zw, y_h, facecolor="none", edgecolor=ZOOM_ACCENT,
        linestyle="--", linewidth=lw, zorder=5.3,
    ))


def _draw_multi_gpu_panel(
    ax: Any, multi_gpu: MultiGpuOverview, probe: ProbeSpec, colours: Sequence[Any],
    xlim_span: tuple[float, float], *, zoom_span: tuple[float, float] | None = None,
) -> None:
    n_rows = len(multi_gpu.rows)
    if n_rows == 0:
        ax.axis("off")
        return
    compact, bar_h = n_rows > 16, (0.78 if n_rows > 16 else 0.70)
    x_min = min(float(xlim_span[0]), float(multi_gpu.span_us[0]))
    x_max = max(float(xlim_span[1]), float(multi_gpu.span_us[1]), x_min + 1e-6)
    x_span_disp = max(x_max - x_min, 1e-6)
    unprobed_hex = "#{:02X}{:02X}{:02X}".format(*PANEL_B_UNOBSERVED_RGB)
    for sep in range(8, n_rows, 8) if n_rows >= 16 else ():
        ax.axhline(sep - 0.5, color="#CBD5E1", lw=0.75, zorder=1.2)
    for r in (r for r in range(n_rows) if not compact and (n_rows < 16 or (r + 1) % 8 != 0)):
        ax.axhline(r + 0.5, color="#F1F5F9", lw=0.45, zorder=0.5)
    for idx, row in enumerate(multi_gpu.rows):
        if row.is_shown:
            ax.axhspan(idx - 0.5, idx + 0.5, color="#EFF6FF", zorder=0.6)
        by_col: dict[Any, list[tuple[float, float]]] = {}
        for s0, e0, k in row.timeline_segments:
            if e0 > s0:
                c = colours[k] if 0 <= k < len(colours) else unprobed_hex
                by_col.setdefault(c, []).append((s0, e0 - s0))
        for col, bars in (by_col or ({unprobed_hex: [(row.start_us, row.duration_us)]}
                                     if row.duration_us > 0.0 else {})).items():
            ax.broken_barh(bars, (idx - bar_h / 2.0, bar_h), facecolors=col, lw=0.0, zorder=2.0)
        if row.is_shown or (not compact and (row.is_slowest or row.is_fastest)):
            edge = "#0F172A" if row.is_shown else ("#B81D56" if row.is_slowest else "#0F766E")
            ax.broken_barh([(row.start_us, max(row.duration_us, x_span_disp * 0.002))],
                           (idx - bar_h / 2.0, bar_h), facecolors="none", edgecolors=edge,
                           lw=1.15 if row.is_shown else 0.85, zorder=2.5)
    if valid_ends := [r.end_us for r in multi_gpu.rows if r.duration_us > 0.0]:
        min_end, max_end, p50_end = min(valid_ends), max(valid_ends), float(np.median(valid_ends))
        if max_end - min_end > x_span_disp * 0.008:
            ax.axvspan(min_end, max_end, color="#FEF2F2", alpha=0.55, zorder=0.4)
        ax.axvline(p50_end, color="#475569", ls="--", lw=0.85, alpha=0.8, zorder=3)
        if abs(max_end - p50_end) > x_span_disp * 0.01:
            ax.axvline(max_end, color=ZOOM_ACCENT, ls=":", lw=0.95, alpha=0.85, zorder=3)
    if zoom_span is not None:
        _draw_zoom_box(ax, zoom_span[0], zoom_span[1], -0.5, n_rows, lw=1.55, fill=False)
    y_trans = ax.get_yaxis_transform()
    if not compact:
        for idx, row in enumerate(multi_gpu.rows):
            tags = ("★" if row.is_shown else "") + ("▲" if row.is_slowest else "") + (
                "▼" if row.is_fastest else ""
            )
            wait_s = f" · wait {row.wait_pct:.0f}%" if row.wait_pct >= 1.0 else ""
            txt = f"{tags + ' ' if tags else ''}{_format_duration_us(row.duration_us)}{wait_s}"
            col = "#0F172A" if row.is_shown else (ZOOM_ACCENT if row.is_slowest else "#475569")
            ax.text(1.012, idx, txt, transform=y_trans, va="center", ha="left", fontsize=7.3,
                    fontweight="bold" if (row.is_shown or row.is_slowest) else "normal",
                    color=col, clip_on=False, zorder=4)
    else:
        marks = [
            (idx, row, " / ".join(ts),
             ZOOM_ACCENT if row.is_slowest else ("#0F172A" if row.is_shown else "#0F766E"))
            for idx, row in enumerate(multi_gpu.rows)
            if (ts := [t for c, t in ((row.is_shown, "★ shown"), (row.is_slowest, "▲ slowest"),
                                      (row.is_fastest, "▼ fastest")) if c])
        ]
        min_gap, ys = max(2.8, n_rows * 0.075), [float(i) for i, *_ in marks]
        for k in range(1, len(ys)):
            ys[k] = max(ys[k], ys[k - 1] + min_gap)
        if ys and ys[-1] > n_rows - 0.6:
            ys = [y - (ys[-1] - (n_rows - 0.6)) for y in ys]
            for k in range(len(ys) - 2, -1, -1):
                ys[k] = min(ys[k], ys[k + 1] - min_gap)
        for (idx, row, tag_s, col), y_pos in zip(marks, ys, strict=True):
            ax.annotate(
                f"{tag_s} G{row.gpu_label} ({_format_duration_us(row.duration_us)})",
                xy=(row.end_us, idx), xycoords="data",
                xytext=(1.014, max(0.3, min(n_rows - 0.6, y_pos))), textcoords=y_trans,
                arrowprops={"arrowstyle": "-", "color": col, "lw": 0.65, "alpha": 0.75,
                            "shrinkA": 0, "shrinkB": 0},
                va="center", ha="left", fontsize=7.2, fontweight="bold", color=col,
                clip_on=False, annotation_clip=False, zorder=4,
            )
    if compact:
        step = 8 if n_rows % 8 == 0 else _nice_sm_tick_step(n_rows)
        locs = list(range(0, n_rows, step))
        if (n_rows - 1) not in locs and (n_rows - 1 - locs[-1]) >= max(2, step // 2):
            locs.append(n_rows - 1)
        ax.set_yticks(locs, [f"GPU {multi_gpu.rows[i].gpu_label}" for i in locs], fontsize=7.4)
    else:
        lbls_s = [f"{'★ ' if r.is_shown else ''}GPU {r.gpu_label}" for r in multi_gpu.rows]
        ax.set_yticks(range(n_rows), lbls_s, fontsize=7.6)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_xlim(x_min, x_max)
    ax.tick_params(axis="x", labelsize=7.9, colors="#334155")
    ax.tick_params(axis="y", colors="#334155")
    ax.set_ylabel(f"GPUs ({n_rows})", fontsize=8.6, fontweight="bold", color="#1E293B")
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_color("#E2E8F0" if s in ("top", "right") else "#94A3B8")
    f_dur, mg = _format_duration_us, multi_gpu
    ax.set_title(
        f"(A) All {n_rows} GPUs — Multi-GPU Timeline (skew {mg.skew_ratio:.2f}×"
        f" · min {f_dur(mg.min_us)} · p50 {f_dur(mg.p50_us)}"
        f" · max {f_dur(mg.max_us)} · Δ{f_dur(max(0.0, mg.max_us - mg.min_us))})",
        loc="left", fontsize=9.8, fontweight="bold", color="#0F172A", pad=6,
    )
    cues = [
        f"shared clock · stagger {f_dur(mg.launch_stagger_us)}"
        if mg.shared_clock and mg.launch_stagger_us is not None else "per-GPU local t=0"
    ]
    if mg.max_wait_pct >= 1.0:
        cues.append(f"wait {mg.min_wait_pct:.1f}–{mg.max_wait_pct:.1f}%")
    cues.append(f"★ G{mg.shown_gpu} unfolded below")
    ax.text(1.0, 1.03, " · ".join(cues), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.5, color="#475569")


def _draw_panel_b(
    ax: Any, panel: Panel, conc_ax: Any | None = None,
    xlim_span: tuple[float, float] | None = None, unit_name: str = "SM",
) -> None:
    """Panel B: top aligned CTAs/SM concurrency waveform strip + 1-row-per-SM waterfall."""
    from matplotlib.collections import LineCollection

    if (
        panel.raster is not None
        and panel.raster_extent is not None
        and panel.raster_extent[1] > panel.raster_extent[0]
    ):
        ax.imshow(
            panel.raster, aspect="auto", interpolation="nearest",
            extent=panel.raster_extent, zorder=2,
        )
    n_rows = len(panel.rows)
    if n_rows >= 2 and panel.span[1] > panel.span[0]:
        x0_b, x1_b = panel.span
        if n_rows <= 32:
            sep_lw, major_lw = 1.15, 1.55
        elif n_rows <= 80:
            sep_lw, major_lw = 0.85, 1.25
        elif n_rows <= 160:
            sep_lw, major_lw = 0.65, 1.05
        else:
            sep_lw, major_lw = 0.45, 0.80
        n_lanes = (
            max(1, panel.raster.shape[0] // n_rows)
            if panel.raster is not None and panel.raster.ndim >= 2
            else 1
        )
        ax_h_px = ax.get_position().height * ax.figure.get_figheight() * ax.figure.dpi
        lane_px = ax_h_px / max(n_rows * n_lanes, 1)
        max_sep_pt = max(0.25, 0.30 * lane_px * 72.0 / ax.figure.dpi)
        max_major_pt = max(0.35, 0.45 * lane_px * 72.0 / ax.figure.dpi)
        sep_lw = min(sep_lw, max_sep_pt)
        major_lw = min(major_lw, max_major_pt)
        step = _nice_sm_tick_step(n_rows)
        major_ys = {tick - 0.5 for tick in range(step, n_rows, step)}
        minor_seps: list[list[tuple[float, float]]] = []
        major_seps: list[list[tuple[float, float]]] = []
        for r in range(n_rows - 1):
            y_sep = r + 0.5
            seg = [(x0_b, y_sep), (x1_b, y_sep)]
            if y_sep in major_ys:
                major_seps.append(seg)
            else:
                minor_seps.append(seg)
        if minor_seps:
            ax.add_collection(
                LineCollection(minor_seps, colors="#FFFFFF", linewidths=sep_lw, zorder=2.6)
            )
        if major_seps:
            ax.add_collection(
                LineCollection(major_seps, colors="#FFFFFF", linewidths=major_lw, zorder=2.65)
            )
    if panel.span[1] > panel.span[0]:
        ax.axvline(
            panel.span[1], color="#64748B", linestyle="--", linewidth=0.8, alpha=0.75, zorder=3
        )
    if panel.zoom_span is not None and n_rows > 0:
        _draw_zoom_box(
            ax, panel.zoom_span[0], panel.zoom_span[1], -0.5, n_rows, lw=1.55, fill=False
        )
    ax.set_ylim(max(n_rows, 1) - 0.5, -0.5)
    if n_rows > 0:
        locs = list(range(0, n_rows, _nice_sm_tick_step(n_rows)))
        if panel.unit_ids and locs[-1] != n_rows - 1:
            if len(locs) > 1 and n_rows - 1 - locs[-1] < _nice_sm_tick_step(n_rows) / 2:
                locs.pop()
            locs.append(n_rows - 1)
        ax.set_yticks(locs, [panel.rows[i] for i in locs], fontsize=8.2)
    else:
        ax.set_yticks([])
    final_xlim = _eff_xlim(panel.span, xlim_span)
    ax.set_xlim(*final_xlim)
    ax.tick_params(axis="x", labelsize=8.3, colors="#334155")
    ax.tick_params(axis="y", colors="#334155")
    ax.set_ylabel(panel.y_label, fontsize=9.1, fontweight="bold", color="#1E293B")
    for s in ("top", "right"):
        ax.spines[s].set_color("#E2E8F0")
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#94A3B8")

    if conc_ax is not None:
        max_c = max(1.0, float(panel.max_concurrency))
        top_tick = max(1, int(round(max_c)))
        if (
            panel.concurrency is not None
            and len(panel.concurrency)
            and panel.span[1] > panel.span[0]
        ):
            t_edges = np.linspace(
                panel.span[0], panel.span[1], len(panel.concurrency) + 1
            )
            conc_ext = np.append(panel.concurrency, panel.concurrency[-1])
            conc_ax.fill_between(
                t_edges, 0.0, conc_ext, step="post", color="#64748B", alpha=0.26, zorder=2
            )
            conc_ax.step(
                t_edges, conc_ext, where="post", color="#334155", linewidth=0.95, zorder=3
            )
        if panel.zoom_span is not None:
            _draw_zoom_box(
                conc_ax, panel.zoom_span[0], panel.zoom_span[1], 0.0,
                max_c * 1.18, lw=1.30, fill=True,
            )
        conc_ax.set_ylim(0.0, max_c * 1.18)
        conc_ax.set_yticks([0, top_tick])
        conc_ax.tick_params(axis="y", labelsize=6.8, colors="#475569")
        conc_ax.tick_params(axis="x", bottom=False, labelbottom=False)
        conc_ax.set_ylabel("CTAs", fontsize=7.0, fontweight="bold", color="#475569", labelpad=5)
        for s in ("top", "right"):
            conc_ax.spines[s].set_color("#E2E8F0")
        for s in ("left", "bottom"):
            conc_ax.spines[s].set_color("#94A3B8")
        conc_ax.set_xlim(*final_xlim)
        if top_tick <= 1:
            cue = f"Hue = stage · 1 CTA/{unit_name} max"
        elif top_tick <= PANEL_B_MAX_SUBLANES:
            cue = f"Hue = stage · {top_tick} stacked CTA lanes/{unit_name}"
        else:
            cue = (
                f"Hue = stage · {PANEL_B_MAX_SUBLANES - 1} CTA lanes"
                f" + overflow ({top_tick} max)"
            )
        conc_ax.text(
            1.0, 1.08, cue, transform=conc_ax.transAxes,
            ha="right", va="bottom", fontsize=7.6, color="#475569",
        )
        conc_ax.set_title(
            panel.title, loc="left", fontsize=10.3, fontweight="bold", color="#0F172A", pad=6
        )
    else:
        ax.set_title(
            panel.title, loc="center", fontsize=10.5, fontweight="bold", color="#0F172A", pad=6
        )


def _flatten_and_segment_row_bars(
    row_bars: np.ndarray, *, n_bins: int = PANEL_C_DENSE_BINS, gap_tol: float = 0.0
) -> tuple[list[list[tuple[float, float, int]]], float]:
    """Flatten nested bars on one warp row to innermost self-time intervals and split on gaps."""
    if not len(row_bars) or n_bins <= 0:
        return [], 0.0
    order = np.argsort(row_bars["start"], kind="mergesort")
    rb = row_bars[order]
    starts = rb["start"].tolist()
    ends = rb["end"].tolist()
    kinds = rb["kind"].tolist()
    levels = rb["level"].tolist()
    max_lvl = int(rb["level"].max())

    if max_lvl == 0 and all(starts[i] >= ends[i - 1] - 1e-12 for i in range(1, len(starts))):
        inner = [(s, e, k) for s, e, k in zip(starts, ends, kinds, strict=True) if e > s]
    else:
        evs: list[tuple[float, int, int, int, int]] = []
        for idx, (s, e, lvl, k) in enumerate(zip(starts, ends, levels, kinds, strict=True)):
            if e > s:
                evs.append((s, 1, lvl, idx, k))
                evs.append((e, -1, lvl, idx, k))
        evs.sort(key=lambda item: (item[0], item[1]))
        active: dict[tuple[int, int], int] = {}
        inner = []
        prev_t = evs[0][0] if evs else 0.0
        i, n_ev = 0, len(evs)
        while i < n_ev:
            t = evs[i][0]
            if t > prev_t and active:
                inner.append((prev_t, t, active[max(active)]))
            while i < n_ev and evs[i][0] == t:
                _, delta, lvl, idx, k = evs[i]
                if delta > 0:
                    active[(lvl, idx)] = k
                else:
                    active.pop((lvl, idx), None)
                i += 1
            prev_t = t
    if not inner:
        return [], 0.0

    t0, t1 = inner[0][0], max(e for _, e, _ in inner)
    span = t1 - t0
    if span <= 0.0:
        return [], 0.0
    target_bin_w = max(span / float(n_bins), 1e-9)
    cut_tol = max(gap_tol, 1e-9)

    segments: list[list[tuple[float, float, int]]] = [[inner[0]]]
    seg_end = inner[0][1]
    for iv in inner[1:]:
        if iv[0] - seg_end > cut_tol:
            segments.append([iv])
            seg_end = iv[1]
        else:
            segments[-1].append(iv)
            if iv[1] > seg_end:
                seg_end = iv[1]
    return segments, target_bin_w


def _is_sparse_segment(
    seg: Sequence[tuple[float, float, int]], seg_bins: int, gap_tol: float, min_bins: int = 5
) -> bool:
    if len(seg) < 8 or seg_bins < min_bins:
        return True
    if gap_tol > 0.0:
        seg_p25 = float(np.percentile([e - s for s, e, _ in seg], 25))
        return seg_p25 >= 2.5 * gap_tol
    return False


def _aggregate_dense_row_bars(
    row_bars: np.ndarray, *, n_bins: int = PANEL_C_DENSE_BINS, gap_tol: float = 0.0
) -> list[tuple[float, float, int]]:
    """Coalesce an ultra-dense single warp row into clean innermost-dominant macro runs.

    Hard-segments the flattened self-time intervals by `gap_tol` first so short or isolated
    bursts separated by visible gaps are never blurred or swallowed across empty space.
    """
    segments, target_bin_w = _flatten_and_segment_row_bars(
        row_bars, n_bins=n_bins, gap_tol=gap_tol
    )
    if not segments:
        return []

    kern = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
    runs: list[tuple[float, float, int]] = []

    for seg in segments:
        seg_s = seg[0][0]
        seg_e = max(e for _, e, _ in seg)
        seg_span = seg_e - seg_s
        if seg_span <= 0.0:
            continue
        seg_bins = int(round(seg_span / target_bin_w))
        if _is_sparse_segment(seg, seg_bins, gap_tol, min_bins=len(kern)):
            for s, e, k in seg:
                if runs and runs[-1][2] == k and abs(s - runs[-1][1]) <= 1e-9:
                    runs[-1] = (runs[-1][0], max(runs[-1][1], e), k)
                else:
                    runs.append((s, e, k))
            continue

        uniq_k = sorted({k for _, _, k in seg})
        k_to_i = {k: idx for idx, k in enumerate(uniq_k)}
        acc = np.zeros((len(uniq_k), seg_bins), dtype=np.float64)
        _accumulate_intervals(
            acc,
            np.array([k_to_i[k] for _, _, k in seg], dtype=np.int64),
            np.array([s for s, _, _ in seg], dtype=np.float64),
            np.array([e for _, e, _ in seg], dtype=np.float64),
            seg_s,
            seg_span,
        )
        act = acc.sum(axis=0) > 1e-12
        sm = acc.copy()
        b = 0
        while b < seg_bins:
            if not act[b]:
                b += 1
                continue
            be = b + 1
            while be < seg_bins and act[be]:
                be += 1
            if be - b >= len(kern):
                for ki in range(len(uniq_k)):
                    sm[ki, b:be] = np.convolve(acc[ki, b:be], kern, mode="same")
            b = be

        dom_k = np.full(seg_bins, -1, dtype=np.int64)
        prev_ki = -1
        for bi in range(seg_bins):
            if not act[bi]:
                prev_ki = -1
                continue
            col = sm[:, bi]
            best_ki = int(np.argmax(col))
            if prev_ki >= 0 and col[best_ki] <= col[prev_ki] * 1.12:
                best_ki = prev_ki
            dom_k[bi] = uniq_k[best_ki]
            prev_ki = best_ki

        seg_bin_w = seg_span / float(seg_bins)
        b = 0
        while b < seg_bins:
            k = int(dom_k[b])
            if k < 0:
                b += 1
                continue
            be = b + 1
            while be < seg_bins and int(dom_k[be]) == k:
                be += 1
            a = seg_s + b * seg_bin_w
            c = seg_e if be == seg_bins else (seg_s + be * seg_bin_w)
            if c > a + 1e-9:
                runs.append((a, c, k))
            b = be
    return runs


def _proportional_pixel_heights(col: np.ndarray, height_px: int) -> list[int]:
    """Allocate `height_px` vertical pixels strictly proportional to positive shares in `col`.

    Weights are filtered (non-finite or `<= 1e-12`) *before* summing, so the total always
    describes exactly the weights that can receive pixels and every allocated column keeps
    all `height_px` pixels instead of silently dropping sub-threshold ones.
    """
    vals = [float(v) if math.isfinite(v) and v > 1e-12 else 0.0 for v in col.tolist()]
    tot = sum(vals)
    if tot <= 0.0 or height_px <= 0:
        return [0] * len(col)
    raw = [height_px * v / tot for v in vals]
    px = [int(math.floor(r)) for r in raw]
    # Keep any stage holding >= 1 pixel's share visible even under rounding.
    for i, r in enumerate(raw):
        if r >= 1.0 and px[i] == 0:
            px[i] = 1
    rem = height_px - sum(px)
    if rem > 0:
        order = sorted(
            (i for i, r in enumerate(raw) if r > 0.0),
            key=lambda i: (-(raw[i] - px[i]), i),
        )
        for i in order[:rem]:
            px[i] += 1
    elif rem < 0:
        for _ in range(-rem):
            tall = max((i for i, h in enumerate(px) if h > 1), key=lambda i: (px[i], -i))
            px[tall] -= 1
    return px


def _ribbon_target_height_px(
    ax: Any, bar_h: float, n_rows: int, *, save_dpi: float | None = None
) -> int:
    """Vertical pixel budget one row bar occupies in the exported image.

    Derived from the axes' fractional position (available without a renderer) and the DPI the
    figure is saved at, so the ribbon is allocated directly at its final pixel resolution
    instead of being quantized twice by a fixed buffer plus `imshow` rescaling.
    """
    fig = ax.figure
    dpi = float(fig.dpi if save_dpi is None else save_dpi)
    ax_h_in = float(ax.get_position().height) * float(fig.get_figheight())
    px = dpi * ax_h_in * (float(bar_h) / float(max(1, n_rows)))
    return max(1, int(round(px)))


def _colour_to_rgb_u8(colour: Any) -> tuple[int, int, int]:
    if isinstance(colour, str):
        return _hex_to_rgb_u8(colour)
    r, g, b = colour[:3]
    return (
        int(round(max(0.0, min(1.0, float(r))) * 255.0)),
        int(round(max(0.0, min(1.0, float(g))) * 255.0)),
        int(round(max(0.0, min(1.0, float(b))) * 255.0)),
    )


def _aggregate_dense_row_ribbon(
    row_bars: np.ndarray,
    region_colours: Sequence[Any],
    *,
    n_bins: int = PANEL_C_DENSE_BINS,
    gap_tol: float = 0.0,
    height_px: int,
) -> tuple[list[tuple[float, float, int]], list[tuple[float, float, np.ndarray]]]:
    """Summarize an ultra-dense warp row without `argmax` single-color erasure.

    Sparse isolated bursts remain exact vector runs `(s, e, kind)`. Dense contiguous
    segments become `(seg_s, seg_e, rgba)` stacked stage-share ribbons where every bin
    column stacks present stages vertically in proportion to their exact self-time share.
    `height_px` MUST be the row bar's pixel budget at the exported resolution
    (`_ribbon_target_height_px`), never an arbitrary intermediate buffer height.
    """
    segments, target_bin_w = _flatten_and_segment_row_bars(
        row_bars, n_bins=n_bins, gap_tol=gap_tol
    )
    if not segments:
        return [], []
    sparse_runs: list[tuple[float, float, int]] = []
    ribbons: list[tuple[float, float, np.ndarray]] = []
    for seg in segments:
        seg_s = seg[0][0]
        seg_e = max(e for _, e, _ in seg)
        seg_span = seg_e - seg_s
        if seg_span <= 0.0:
            continue
        seg_bins = max(1, int(round(seg_span / target_bin_w)))
        if _is_sparse_segment(seg, seg_bins, gap_tol):
            for s, e, k in seg:
                if sparse_runs and sparse_runs[-1][2] == k and abs(s - sparse_runs[-1][1]) <= 1e-9:
                    sparse_runs[-1] = (sparse_runs[-1][0], max(sparse_runs[-1][1], e), k)
                else:
                    sparse_runs.append((s, e, k))
            continue

        uniq_k = sorted({k for _, _, k in seg if 0 <= k < len(region_colours)})
        if not uniq_k:
            continue
        k_to_i = {k: idx for idx, k in enumerate(uniq_k)}
        acc = np.zeros((len(uniq_k), seg_bins), dtype=np.float64)
        valid_seg = [(s, e, k) for s, e, k in seg if k in k_to_i]
        _accumulate_intervals(
            acc,
            np.array([k_to_i[k] for _, _, k in valid_seg], dtype=np.int64),
            np.array([s for s, _, _ in valid_seg], dtype=np.float64),
            np.array([e for _, e, _ in valid_seg], dtype=np.float64),
            seg_s,
            seg_span,
        )
        rgbs = [_colour_to_rgb_u8(region_colours[k]) for k in uniq_k]
        rgba = np.zeros((height_px, seg_bins, 4), dtype=np.uint8)
        for bi in range(seg_bins):
            heights = _proportional_pixel_heights(acc[:, bi], height_px)
            if not any(heights):
                continue
            y = 0
            for ki, h_k in enumerate(heights):
                if h_k <= 0:
                    continue
                y_end = min(height_px, y + h_k)
                rgba[y:y_end, bi, :3] = rgbs[ki]
                rgba[y:y_end, bi, 3] = 255
                y = y_end
        ribbons.append((seg_s, seg_e, rgba))
    return sparse_runs, ribbons
