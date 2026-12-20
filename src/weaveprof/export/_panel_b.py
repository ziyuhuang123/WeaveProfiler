"""Panel data model, the interval/dominant-stage engine, and Panel B.

Responsible for: the `Panel`/overview dataclasses and bar/tick primitives every panel
shares, the exact continuous-interval aggregation behind Panel B's raster, Panel B's
smoothing and rendering, folded-CTA and dense-row bar aggregation, and the multi-GPU
overview (data and rendering).
Not responsible for: warp-level views (see `_zoom`) or hardware curves (see `_power`).
"""

import bisect
import re
from collections import Counter, namedtuple
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from weaveprof.export._async import (
    AsyncStrip,
    _merged_intervals_us,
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
