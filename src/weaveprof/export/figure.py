"""The overview figure: aligned hardware curves, SM waterfall, warp timeline, and zoom.

Responsible for: one static publication-grade multi-panel picture combining
aligned hardware utilization curves (Panel A), an exact per-SM concurrency strip
plus role-balanced dominant-stage waterfall (Panel B), a representative SM warp
or single-CTA timeline (Panel C), and a deterministic micro-zoom view (Panel D),
plus a compact bottom hardware summary card.
Not responsible for: choosing which SM and CTA to enlarge (the package) or
defining hardware vendor details (passed in via duck-typed metadata).

Without hardware data the figure shows the software timeline only and says
why. A curve is never synthesised.

Two steps: `layout` turns the timeline into panels of bars, per-SM aggregated
raster bitmaps, async strips, rows and ticks (plain data, tested without
drawing); `write` draws them at 260 DPI and returns structured `panel_c` /
`panel_d` metadata (retaining `zoom_cta` / `zoom_reason` for compatibility).
"""

import bisect
import colorsys
import math
import os
import re
import textwrap
from collections import Counter, namedtuple
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.export import Selection, cta_spans, warp_roles_of
from weaveprof.formats import paths
from weaveprof.formats.probe import ProbeSpec, expand_warp_roles
from weaveprof.model import (
    CROSS_WARP_JITTER_NS,
    RATE_OTHERS,
    CaptureData,
    Timeline,
    async_pair_causal,
    local_async_ctas,
)

BAR = np.dtype(
    [("row", "<i8"), ("start", "<f8"), ("end", "<f8"), ("kind", "<i8"), ("level", "<i8")]
)
WAIT = -1
TICK = np.dtype([("row", "<i8"), ("time", "<f8")])

FIG_W = 17.5
DPI = 260
_LAYOUT_FIG_W = 16.0
_LAYOUT_DPI = 200
WHY_CHARS = 160
FLAGGED = " *"

PANEL_B_IMG_W = 2000
PANEL_B_COARSE_BINS = 160
PANEL_B_FLICKER_THRESHOLD = 0.14
PANEL_B_WAIT_DOM_RATIO = 3.0  # wait overrides active work only when wait > 3x work (>75%)
PANEL_B_MAX_SUBLANES = 8  # stack per-SM concurrent CTA sub-lanes up to 8 solid rows/SM
PANEL_B_UNOBSERVED_RGB = (232, 236, 241)  # #E8ECF1: active CTA with no probed regions
PANEL_B_WAIT_RGB = (216, 192, 154)  # #D8C09A: calm low-saturation waiting tone
UNOBSERVED_BG = "#EFEFEF"  # soft grey row backdrop for unobserved warps in Panels C/D
PANEL_C_FOLD_THRESHOLD = 24  # above this many warp rows Panel C stops drawing every warp
PANEL_C_PER_CTA_MAX = 16  # concurrent CTAs summarised as 1 row each; beyond it, one real CTA
_FOLDED_CTA_BATCH = 128  # chunk cap for exact per-CTA dominant-stage aggregation
PANEL_C_DENSE_MIN_BARS = 120
PANEL_C_DENSE_MAX_MED_PX = 3.6
PANEL_C_DENSE_BINS = 180

LEFT_M_MIN = 0.080
LEFT_M_INIT_MAX = 0.215
LEFT_M_MAX = 0.35
RIGHT_M = 0.96
LEFT_RESCUE_MAX_EXTRA_DRAWS = 2
MIN_YTICK_GAP_PX = 2.0

ZOOM_TRIGGER_DELTA_PX = 32.0
ZOOM_SUBPHASE_CRUSH_PX = 6.0  # zoom when repeated sub-phases are crushed below 6 px
ZOOM_CRUSHED_MIN_ITERS = 6  # require >= 6 repeated iterations before slicing crushed sub-phases
ZOOM_CAP_ITERS = 32
ZOOM_SINGLE_CTA_CAP_THRESHOLD = 48
ZOOM_ACCENT = "#B81D56"  # crisp publication crimson-magenta for synchronized zoom highlight
ZOOM_FILL = "#FCE7F0"
CLOCK_CURVE = "sm_clock_mhz"
CLOCK_MAX_CURVE = "sm_clock_max_mhz"
CLOCK_COLOR = "#7C3AED"
CLOCK_STRIP_H_IN = 0.68
POWER_CURVE = "board_power_w"
POWER_COLOR = "#B42318"
POWER_STRIP_H_IN = 0.68

LEGEND_FILTER_MIN_REGIONS = 6  # <= 6 declared regions are already compact; keep every swatch
LEGEND_MIN_VISIBLE_SHARE = 0.015  # collapse <1.5% minor stages into one muted chip when >6 regions
_LEGEND_SHARE_EPS = 1e-9  # IEEE-754 guard so exact 0.815 - 0.800 (1.5%) passes >= threshold

ASYNC_PIN_COLOR = "#4338CA"
ASYNC_RAIL_BG = "#F4F6F8"
ASYNC_RAIL_EDGE = "#CBD5E1"
_ASYNC_DEPTH_TABLE: tuple[tuple[int, str, str], ...] = (
    (0, "d=0", ASYNC_RAIL_BG),
    (2, "d=1-2", "#C7D2FE"),
    (4, "d=3-4", "#9AA7FB"),
    (6, "d=5-6", "#5B5FE8"),
    (10**9, "d=7+", "#312E81"),
)
ASYNC_DEPTH_STOPS: tuple[tuple[str, str], ...] = tuple(
    (lbl, col) for _, lbl, col in _ASYNC_DEPTH_TABLE
)

# Low-saturation scientific publication palette: max 2 shades per semantic family,
# cross-hue contrast pool for overflow/uncategorized stages, distinct from Panel A navy.
_SEMANTIC_SHADES: dict[str, tuple[str, ...]] = {
    "compute": ("#3B83B8", "#7FB7DC"),
    "load": ("#34804E", "#7BBD92"),
    "epilogue": ("#D89A32", "#E8C07A"),
    "store": ("#C24F3E", "#DF9486"),
    "wait": (
        "#E8D5AE", "#B68344", "#8D9DAE", "#A8B38B", "#B88374", "#A999B6", "#7E5A34",
        "#C8D4DE", "#DFC0C7", "#7B9388", "#7E748D", "#D6B484", "#5E5341", "#9E836D",
    ),
    "barrier": ("#4A5E75", "#8FA3B8"),
    "comm": ("#7A548A", "#AE8CBE"),
    "dispatch": ("#228290", "#6CB7C2"),
    "reduce": ("#94446B", "#62538C"),
}

_FALLBACK_HEX: tuple[str, ...] = (
    "#3B83B8", "#34804E", "#D89A32", "#C24F3E", "#228290", "#7C8F3D", "#7A548A", "#94446B",
    "#62538C", "#4A5E75", "#7FB7DC", "#7BBD92", "#E8C07A", "#AE8CBE", "#6CB7C2", "#DF9486",
    "#CA84A6", "#8FA3B8", "#D6742B", "#488F7A", "#265E8A", "#215C37", "#9C5E1F", "#533566",
    "#175D68", "#8A3828", "#6E2B4C", "#46386B", "#566725", "#364A61", "#5EA0CC", "#5AA273",
    "#DC9E56", "#946CA8", "#469EAB", "#CF7563", "#B2648A", "#7C6FA6", "#9AA958", "#3E7966",
    "#2F6E7E", "#8A6D4A", "#5A7D56", "#785D88",
)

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

_CATEGORY_ALIASES: dict[str, str] = {
    "compute": "compute", "mma": "compute", "gemm": "compute", "matmul": "compute",
    "math": "compute", "alu": "compute", "dequant": "compute",
    "load": "load", "memory": "load", "copy": "load", "gather": "load", "prefetch": "load",
    "epilogue": "epilogue", "quant": "epilogue", "activation": "epilogue",
    "store": "store", "write": "store", "writeback": "store",
    "wait": "wait", "stall": "wait",
    "barrier": "barrier", "sync": "barrier",
    "comm": "comm", "communication": "comm",
    "dispatch": "dispatch", "sched": "dispatch", "schedule": "dispatch",
    "reduce": "reduce", "reduction": "reduce", "softmax": "reduce",
}

_LABEL_PREFIX_RE = re.compile(r"^(?:(?:CTA\s+\S+|Slot\s+\d+)\s*·\s*)?W\d+(?:\s*·\s*)")
_WARP_TOKEN_RE = re.compile(r"^(?:(CTA\s+\S+|Slot\s+\d+)\s*·\s*)?(W(\d+))\b")
_COMPUTE_PREFIX_RE = re.compile(r"^compute\s*(?:—|-|:)\s*", re.IGNORECASE)
_SCALE_MULT_RE = re.compile(
    r"(?<![A-Za-z0-9_])[x×]\d+(?:\.\d+)?(?![A-Za-z0-9_])", re.IGNORECASE
)


def _cache_chosen() -> None:
    """Point the drawing library's font cache into the engine's own directory."""
    os.environ.setdefault("MPLCONFIGDIR", str(paths.drawing_cache()))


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


@dataclass(frozen=True)
class PlottedCurve:
    """One prepared hardware utilization curve aligned to the software span."""

    name: str
    label: str
    short: str
    times_us: np.ndarray
    values: np.ndarray
    color: str
    linestyle: str
    linewidth: float
    peak: float
    mean: float
    sample_count: int = 0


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
    panel_cta: int | None = None  # the CTA actually drawn, when it is not the requested one
    cta_count: int = 0
    row_roles: tuple[str, ...] = ()
    async_rail_spans: tuple[tuple[int, float, float], ...] = ()
    stage_shares: tuple[tuple[int, float], ...] = ()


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


def _format_duration_us(dur_us: float) -> str:
    """Format a duration in µs without collapsing sub-0.1 µs spans to '0.0 µs'."""
    if dur_us <= 0.0:
        return "0 µs"
    if dur_us >= 100.0:
        return f"{dur_us:,.1f} µs"
    if dur_us >= 0.1:
        return f"{dur_us:.1f} µs"
    ns = dur_us * 1e3
    if ns >= 1.0:
        return f"{ns:.0f} ns" if abs(ns - round(ns)) < 0.05 else f"{ns:.1f} ns"
    return f"{dur_us:.4f} µs"


def _format_span_us(z0: float, z1: float) -> str:
    """Format a `[z0, z1]` range with adaptive precision for sub-microsecond windows."""
    span = z1 - z0
    if span < 0.2 and max(abs(z0), abs(z1)) < 1.0:
        if span < 0.05:
            return f"{z0 * 1e3:.0f}–{z1 * 1e3:.0f} ns"
        return f"{z0:.3f}–{z1:.3f} µs"
    return f"{z0:.1f}–{z1:.1f} µs"


def _estimate_left_margin(max_lbl_len: int) -> float:
    return max(LEFT_M_MIN, min(LEFT_M_INIT_MAX, 0.042 + 0.0036 * max_lbl_len))


def _estimate_plot_width_px(
    left_m: float, fig_w: float = _LAYOUT_FIG_W, dpi: int = _LAYOUT_DPI, right_m: float = RIGHT_M
) -> float:
    return max(400.0, (right_m - left_m) * fig_w * dpi)


def _sm_cta_set(ctas: np.ndarray, sm: int | None) -> set[int]:
    if sm is None or not len(ctas):
        return set()
    return {int(c) for c in ctas["cta"][ctas["sm"] == sm]}


def _concurrent_cta_summary(on_sm: np.ndarray, places: int) -> bool:
    """Whether Panel C may summarise one row per CTA: only CTAs that all run at once.

    Several waves on one SM, or more CTAs than there are rows for, are drawn as one
    representative CTA's real warps instead: a packed row hides which warp did what.
    """
    return places == len(on_sm) and 0 < len(on_sm) <= PANEL_C_PER_CTA_MAX


def _representative_cta(on_sm: np.ndarray, zoom_cta: int | None) -> int:
    """The CTA Panel C unfolds when the SM ran too many warps to draw them all.

    Panel D's CTA when it ran on this SM, so the two panels agree; otherwise the
    median-duration CTA of the steady state, because the first and last CTAs of a
    persistent loop are its warm-up and its tail rather than the work it repeats.
    """
    order = sorted(
        range(len(on_sm)),
        key=lambda i: (float(on_sm["start"][i]), float(on_sm["end"][i]), int(on_sm["cta"][i])),
    )
    if zoom_cta is not None and int(zoom_cta) in {int(on_sm["cta"][i]) for i in order}:
        return int(zoom_cta)
    steady = order[1:-1] if len(order) >= 3 else order
    by_duration = sorted(
        steady,
        key=lambda i: (
            float(on_sm["end"][i]) - float(on_sm["start"][i]),
            float(on_sm["start"][i]),
            int(on_sm["cta"][i]),
        ),
    )
    return int(on_sm["cta"][by_duration[len(by_duration) // 2]])


def _panel_c_single_cta(
    on_sm: np.ndarray, places: int, n: int, zoom_cta: int | None
) -> int | None:
    """The one CTA Panel C draws warp by warp, or None when it draws the whole SM."""
    if places * n <= PANEL_C_FOLD_THRESHOLD or _concurrent_cta_summary(on_sm, places):
        return None
    return _representative_cta(on_sm, zoom_cta)


def _measure_plot_width_px(
    timeline: Timeline, probe: ProbeSpec, ctas: np.ndarray, rep_sm: int | None,
    *, right_m: float = RIGHT_M,
) -> float:
    """Estimate Panel C plot width in pixels cleanly without creating an extra scratch Figure."""
    if rep_sm is None or not len(ctas):
        return _estimate_plot_width_px(LEFT_M_MIN, right_m=right_m)
    on_sm = ctas[ctas["sm"] == rep_sm]
    if not len(on_sm):
        return _estimate_plot_width_px(LEFT_M_MIN, right_m=right_m)
    place = _places(on_sm["start"], on_sm["end"])
    places = int(place.max()) + 1
    n = timeline.warps_per_cta
    single = _panel_c_single_cta(on_sm, places, n, None)
    if single is not None:
        on_sm = on_sm[on_sm["cta"] == single]
        place = _places(on_sm["start"], on_sm["end"])
        places = int(place.max()) + 1 if len(place) else 0
    if single is None and places * n > PANEL_C_FOLD_THRESHOLD:
        max_cta_id = int(on_sm["cta"].max())
        max_lbl = max(len(f"CTA {max_cta_id}"), 10)
    else:
        explicit = expand_warp_roles(probe.warp_roles, warps_per_cta=n)
        max_lbl = 8
        for p in range(places):
            slot_ctas = _ordered_slot_ctas(on_sm, place, p)
            cta_prefix = _format_cta_prefix(slot_ctas, places)
            roles = _resolve_display_roles(timeline, probe, slot_ctas, explicit)
            for w in range(n):
                max_lbl = max(max_lbl, len(_format_warp_row(w, roles.get(w, ""), cta_prefix)))
    return _estimate_plot_width_px(_estimate_left_margin(max_lbl), right_m=right_m)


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


def multi_gpu_layout(
    timelines: Sequence[Timeline], probe: ProbeSpec, *,
    gpu_labels: Sequence[str] | None = None, shown_gpu: str | None = None,
    capture: CaptureData | None = None, sm_count: int | None = None,
    gpu_windows_ns: Mapping[str, tuple[int, int]] | None = None, same_execution: bool = True,
) -> MultiGpuOverview | None:
    if len(timelines) <= 1:
        return None
    if gpu_labels is not None:
        labels = [str(lbl) for lbl in gpu_labels]
        if len(labels) != len(timelines) or len(set(labels)) != len(labels):
            raise ValueError("gpu_labels must hold one unique label per timeline")
    else:
        labels = [str(i) for i in range(len(timelines))]
    shown_lbl = str(shown_gpu) if shown_gpu is not None and str(shown_gpu) in labels else labels[0]
    offsets: dict[str, float] | None = None
    if same_execution:
        if gpu_windows_ns is not None and all(k in gpu_windows_ns for k in (*labels, shown_lbl)):
            wins = {lbl: gpu_windows_ns[lbl] for lbl in labels}
            if all(int(w[1]) > int(w[0]) for w in wins.values()):
                t_ref = int(wins[shown_lbl][0])
                offsets = {lbl: (int(w[0]) - t_ref) / 1e3 for lbl, w in wins.items()}
        elif gpu_windows_ns is None:
            offsets = _collector_gpu_offsets_us(capture, labels, probe, shown_lbl)
    shared_clock = offsets is not None and len(offsets) == len(labels)
    raw_rows = sorted(
        (
            (lbl, s_us, s_us + dur_us, dur_us, sms, shares, wpct,
             _timeline_gpu_segments(tl, probe, s_us, dur_us))
            for lbl, tl in zip(labels, timelines, strict=True)
            for dur_us, sms, shares, wpct in (_timeline_gpu_overview_stats(tl, probe),)
            for s_us in (offsets[lbl] if shared_clock and offsets is not None else 0.0,)
        ),
        key=lambda item: _gpu_sort_key(item[0]),
    )
    pos = [r for r in raw_rows if r[3] > 0.0]
    durs = [r[3] for r in pos]
    min_us, max_us = (min(durs) if durs else 0.0), (max(durs) if durs else 0.0)
    p50_us = float(np.median(durs)) if durs else 0.0
    skew_ratio = (max_us / min_us) if min_us > 0.0 else 1.0
    spread = len(durs) >= 2 and max_us > min_us * 1.0001
    fast_lbl = min(pos, key=lambda r: (r[3], _gpu_sort_key(r[0])))[0] if pos else raw_rows[0][0]
    slow_lbl = min(pos, key=lambda r: (-r[3], _gpu_sort_key(r[0])))[0] if pos else raw_rows[-1][0]
    stagger = max(r[1] for r in raw_rows) - min(r[1] for r in raw_rows) if shared_clock else None
    rows = tuple(
        GpuOverviewRow(
            lbl, s_us, e_us, d_us, sms, shares, wpct, lbl == shown_lbl,
            spread and lbl == fast_lbl, spread and lbl == slow_lbl, segs,
        )
        for lbl, s_us, e_us, d_us, sms, shares, wpct, segs in raw_rows
    )
    x_min = min(0.0, min((r.start_us for r in rows), default=0.0))
    x_max = max((r.end_us for r in rows if r.duration_us > 0.0), default=x_min + 1.0)
    waits = [r.wait_pct for r in rows if r.duration_us > 0.0] or [r.wait_pct for r in rows]
    return MultiGpuOverview(
        rows, (x_min, x_max if x_max > x_min else x_min + 1.0), min_us, p50_us, max_us,
        skew_ratio, stagger, shared_clock, shown_lbl, fast_lbl, slow_lbl, sm_count,
        min(waits) if waits else 0.0, max(waits) if waits else 0.0,
    )


def write(
    timelines: Sequence[Timeline], probe: ProbeSpec, capture: CaptureData | None,
    shown: Selection, path: Path, sm_count: int | None = None,
    hardware: np.ndarray | None = None, hardware_why: str | None = None,
    flags: Sequence[Mapping[str, Any]] = (), curves: Sequence[Any] = (),
    device_name: str | None = None, arch: str | None = None, hw_freq_hz: int | None = None,
    n_gpus: int = 1, zoom_window: tuple[float, float] | None = None, gpu_index: int = 0,
    requested: Selection | None = None, diagnostic_grade: str | None = None,
    hardware_alignment_note: str | None = None, power: np.ndarray | None = None,
    power_block: Mapping[str, Any] | None = None, gpu_labels: Sequence[str] | None = None,
    gpu_windows_ns: Mapping[str, tuple[int, int]] | None = None, same_execution: bool = True,
) -> dict[str, Any]:
    """Write overview.png at 200 DPI and return structured panel metadata."""
    if not timelines:
        raise ValueError("figure.write requires at least one Timeline")
    timeline = timelines[0]
    ctas = cta_spans(timeline)
    rep_sm = shown.sms[0] if shown.sms else None
    right_m = min(RIGHT_M, 0.855) if len(timelines) > 1 else RIGHT_M
    real_plot_w = _measure_plot_width_px(timeline, probe, ctas, rep_sm, right_m=right_m)
    panels = layout(
        timeline, probe, shown, sm_count, zoom_window=zoom_window, plot_width_px=real_plot_w
    )
    shown_lbl = str(gpu_labels[0]) if gpu_labels and len(gpu_labels) == len(timelines) else str(
        gpu_index
    )
    multi_gpu = multi_gpu_layout(
        timelines, probe, gpu_labels=gpu_labels, shown_gpu=shown_lbl, capture=capture,
        sm_count=sm_count, gpu_windows_ns=gpu_windows_ns, same_execution=same_execution,
    )
    lines = notes(timeline) + flag_notes(flags)
    eff_freq = hw_freq_hz
    if eff_freq is None and capture is not None:
        hw_obj = getattr(capture, "hardware", None)
        eff_freq = getattr(hw_obj, "frequency_hz", None) if hw_obj is not None else None
    info = _draw(
        panels, timeline, probe, capture, path, lines, hardware, hardware_why, _flagged(flags),
        curves=curves, device_name=device_name, arch=arch, hw_freq_hz=eff_freq,
        n_gpus=max(int(n_gpus), len(timelines)), gpu_index=int(gpu_index),
        diagnostic_grade=diagnostic_grade, hardware_alignment_note=hardware_alignment_note,
        power=power, power_block=power_block, multi_gpu=multi_gpu,
    )
    meta = _build_figure_metadata(panels, shown, requested=requested, multi_gpu=multi_gpu)
    meta.update(
        clock_drawn=bool(info.get("clock_drawn")),
        power_drawn=bool(info.get("power_drawn")),
        power_samples=int(info.get("power_samples", 0)),
    )
    return meta


def _panel_c_cta(panel: Panel, shown: Selection) -> int | None:
    """The CTA Panel C draws: the one it picked, or the one the caller asked for."""
    if panel.panel_cta is not None:
        return int(panel.panel_cta)
    return int(shown.ctas[0]) if shown.ctas else None


def _build_figure_metadata(
    panels: Sequence[Panel], shown: Selection, requested: Selection | None = None,
    multi_gpu: MultiGpuOverview | None = None,
) -> dict[str, Any]:
    """Assemble structured `panel_c` / `panel_d` metadata + backward-compat zoom keys."""
    meta: dict[str, Any] = {}
    panel_c = next((p for p in panels if p.kind == "warps"), None)
    zoom_panel = next((p for p in panels if p.kind == "zoom" and p.zoom_cta is not None), None)

    if panel_c is not None:
        if panel_c.cta_count == 0:
            c_scope, c_cta = "idle_sm", None
        elif panel_c.folded:
            scope_by_mode = {"per_cta": "per_cta_summary"}
            if panel_c.folded_mode not in scope_by_mode:
                raise ValueError(f"Unknown folded_mode on Panel C: {panel_c.folded_mode!r}")
            c_scope = scope_by_mode[panel_c.folded_mode]
            c_cta = int(shown.ctas[0]) if shown.ctas else None
        elif panel_c.cta_count == 1:
            c_scope = "single_cta"
            c_cta = _panel_c_cta(panel_c, shown)
        else:
            c_scope = "all_ctas_on_sm"
            c_cta = int(shown.ctas[0]) if shown.ctas else None
        meta["panel_c"] = {
            "sm": panel_c.panel_sm,
            "cta": c_cta,
            "cta_count": panel_c.cta_count,
            "scope": c_scope,
            "folded": panel_c.folded,
            "window_us": [round(float(panel_c.span[0]), 3), round(float(panel_c.span[1]), 3)],
            "selection": (
                "requested" if (requested is not None and (requested.sms or requested.ctas))
                else "representative"
            ),
        }
    else:
        meta["panel_c"] = {
            "sm": None, "cta": None, "cta_count": 0, "scope": "omitted",
            "folded": False, "window_us": None, "selection": "omitted",
        }

    if zoom_panel is not None and zoom_panel.zoom_cta is not None:
        meta["zoom_cta"] = int(zoom_panel.zoom_cta)
        meta["zoom_reason"] = zoom_panel.zoom_reason
        meta["panel_d"] = {
            "sm": zoom_panel.panel_sm,
            "cta": int(zoom_panel.zoom_cta),
            "scope": "single_cta_zoom",
            "window_us": [round(float(zoom_panel.span[0]), 3), round(float(zoom_panel.span[1]), 3)],
            "selection": zoom_panel.zoom_selection or "micro_zoom",
            "reason": zoom_panel.zoom_reason,
        }
    else:
        omit = (
            panel_c.zoom_omitted_reason
            if panel_c and panel_c.zoom_omitted_reason
            else "uncrowded"
        )
        meta["panel_d"] = {
            "sm": None, "cta": None, "scope": "omitted", "window_us": None,
            "selection": "omitted", "reason": omit,
        }
    if multi_gpu is not None:
        stg = multi_gpu.launch_stagger_us
        meta["panel_gpus"] = {
            "n_gpus": len(multi_gpu.rows), "shown_gpu": multi_gpu.shown_gpu,
            "fastest_gpu": multi_gpu.fastest_gpu, "slowest_gpu": multi_gpu.slowest_gpu,
            "min_us": round(float(multi_gpu.min_us), 3),
            "p50_us": round(float(multi_gpu.p50_us), 3),
            "max_us": round(float(multi_gpu.max_us), 3),
            "skew_ratio": round(float(multi_gpu.skew_ratio), 4),
            "shared_clock": multi_gpu.shared_clock,
            "launch_stagger_us": round(float(stg), 3) if stg is not None else None,
            "wait_pct_range": [round(float(multi_gpu.min_wait_pct), 2),
                               round(float(multi_gpu.max_wait_pct), 2)],
        }
    return meta


def header(capture: CaptureData | None, notes: list[str], why: str | None = None) -> list[str]:
    """The lines above the panels when no hardware curves are plotted."""
    hardware = getattr(capture, "hardware", None)
    if why:
        short = why if len(why) <= WHY_CHARS else f"{why[:WHY_CHARS]}... (all of it: feedback.json)"
        first = f"hardware curves: {short}"
    elif hardware is None:
        first = "hardware curves: not collected in this run"
    else:
        first = "hardware curves: collected, not placed on this GPU's records"
    return [first, *(f"note: {n}" for n in notes)]


def notes(timeline: Timeline) -> list[str]:
    """What the reader must know to read the picture right, from the records themselves."""
    w = timeline.warps
    found = []
    full = int((w["lost"] > 0).sum()) if len(w) else 0
    if full:
        found.append(
            f"{full} warps filled their records and lost {int(w['lost'].sum())}: what is drawn "
            "ends where each one filled, so the window and the regions are lower bounds"
        )
    if len(w) and "rate_from" in (w.dtype.names or ()):
        unsure = int((w["rate_from"] >= RATE_OTHERS).sum())
        if unsure:
            found.append(
                f"{unsure} warps have no measured ns per cycle: their times are unreliable"
            )
    return found


def _extract_compiler_spill_bytes(flags: Sequence[Mapping[str, Any]]) -> tuple[int, int] | None:
    """Extract optional compiler-reported spill store/load bytes from `flags`."""
    stores: int | None = None
    loads: int | None = None
    for flag in flags:
        for k in ("spill_stores_bytes", "stores_bytes", "compiler_spill_stores"):
            v = flag.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                stores = max(stores or 0, int(v))
        for k in ("spill_loads_bytes", "loads_bytes", "compiler_spill_loads"):
            v = flag.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                loads = max(loads or 0, int(v))
        comp = flag.get("compiler_spill")
        if isinstance(comp, Mapping):
            for k, is_s in (("stores_bytes", True), ("loads_bytes", False)):
                v = comp.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if is_s:
                        stores = max(stores or 0, int(v))
                    else:
                        loads = max(loads or 0, int(v))
    return None if (stores is None and loads is None) else (stores or 0, loads or 0)


def flag_notes(flags: Sequence[Mapping[str, Any]]) -> list[str]:
    """What the picture says about heuristic stack-traffic flags, in one line or none."""
    if not flags:
        return []
    named = sorted({flag["declaration"] for flag in flags if flag.get("declaration")})
    stages = "stage" if len(named) == 1 else "stages"
    where = f"{len(named)} {stages} marked {FLAGGED.strip()}" if named else "none in a stage"
    spill_bytes = _extract_compiler_spill_bytes(flags)
    spill_part = (
        f"; compiler-reported spill: {spill_bytes[0]} B store / {spill_bytes[1]} B load"
        if spill_bytes is not None
        else ""
    )
    return [
        f"heuristic stack-traffic alert: {where} (extra stack instructions detected in "
        f"instrumented binary{spill_part}). Marked, not blocked — details in summary.json"
    ]


def _flagged(flags: Sequence[Mapping[str, Any]]) -> frozenset[int]:
    found = set()
    for flag in flags:
        decl = flag.get("declaration") or ""
        idx = decl.removeprefix("probe.json:/regions/")
        if decl.startswith("probe.json:/regions/") and idx.isdigit():
            found.add(int(idx))
    return frozenset(found)


# --- Color palette & word-boundary classification ----------------------------


def _hex_to_rgb_u8(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _hex_to_rgb_f(hex_color: str) -> tuple[float, float, float]:
    r, g, b = _hex_to_rgb_u8(hex_color)
    return (r / 255.0, g / 255.0, b / 255.0)


def _rgb_f_to_hex(rgb: tuple[float, float, float]) -> str:
    return "#{:02X}{:02X}{:02X}".format(
        *(max(0, min(255, round(c * 255))) for c in rgb)
    )


def _synth_non_grey_hex(index: int) -> str:
    hue = (index * 0.6180339887498949 + 0.11) % 1.0
    sat = 0.40 + 0.14 * ((index % 3) / 2.0)
    val = 0.58 + 0.18 * ((index // 3) % 2)
    return _rgb_f_to_hex(colorsys.hsv_to_rgb(hue, sat, val))


def _tokenize_ident(text: str) -> tuple[str, ...]:
    """Identifier tokens, deduplicated in declaration order.

    Order is the contract: `_region_family` returns the first token it recognises, so a
    set here would let the interpreter's hash seed pick the family (and the colour).
    """
    if not text:
        return ()
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    raw = [t.lower() for t in re.split(r"[^0-9A-Za-z]+", spaced) if t]
    tokens: dict[str, None] = {}
    for tok in raw:
        tokens[tok] = None
        stripped = re.sub(r"\d+$", "", tok)
        if len(stripped) >= 2:
            tokens[stripped] = None
    return tuple(tokens)


_NAME_FAMILY_RULES: tuple[tuple[str, frozenset[str]], ...] = (
    ("barrier", frozenset({"barrier", "bar", "sync", "fence", "gridsync", "ctasync"})),
    ("dispatch", frozenset({
        "dispatch", "scatter", "sched", "scheduler", "route", "routing", "clc",
    })),
    ("comm", frozenset({
        "comm", "pull", "push", "allreduce", "allgather", "alltoall",
        "p2p", "link", "send", "recv", "exchange",
    })),
    ("reduce", frozenset({
        "reduce", "reduction", "combine", "softmax", "cumsum", "scan", "hist", "histogram",
    })),
    ("store", frozenset({"store", "write", "writeback", "drain", "output", "emit"})),
    # `dequant`/`dequantize`/`unpack` MUST precede `quant` so `dequant_quant` -> compute.
    ("compute", frozenset({"dequant", "dequantize", "unpack"})),
    ("epilogue", frozenset({
        "epilogue", "epi", "quant", "quantize", "swiglu", "gelu", "silu", "relu",
        "act", "activation", "scale", "rescale", "post", "postproc",
    })),
    ("load", frozenset({"load", "fetch", "copy", "prefetch", "dma", "tma", "gather", "prefill"})),
    ("compute", frozenset({
        "gemm", "mma", "umma", "wgmma", "kloop", "mainloop", "matmul", "compute", "math",
        "attn", "attention", "conv", "mlp", "qk", "sv", "pv", "score", "backward", "forward",
    })),
    ("wait", frozenset({"wait", "poll", "throttle", "idle"})),
)

_ROLE_FAMILY_RULES: tuple[tuple[str, frozenset[str]], ...] = (
    ("wait", frozenset({"wait", "poll", "stall", "throttle"})),
    ("barrier", frozenset({"barrier", "bar", "sync", "fence"})),
    ("comm", frozenset({
        "comm", "allreduce", "allgather", "alltoall", "p2p", "link", "send", "recv",
    })),
    ("load", frozenset({"load", "loader", "producer", "dma"})),
    ("compute", frozenset({"math", "compute", "consumer", "mma", "dequant"})),
    ("dispatch", frozenset({"dispatch", "sched", "scheduler"})),
    ("epilogue", frozenset({"epilogue", "epi"})),
    ("store", frozenset({"store", "writeback"})),
    ("reduce", frozenset({"reduce", "softmax", "hist", "filter"})),
)


def _region_family(region: Any) -> str | None:
    """Classify a region via explicit `category`, `waiting`, then word-boundary tokens."""
    raw_cat = getattr(region, "category", None)
    if raw_cat is not None and str(raw_cat).strip():
        cat_key = str(raw_cat).strip().lower()
        if cat_key in _CATEGORY_ALIASES:
            return _CATEGORY_ALIASES[cat_key]
        for tok in _tokenize_ident(cat_key):
            if tok in _CATEGORY_ALIASES:
                return _CATEGORY_ALIASES[tok]

    if bool(getattr(region, "waiting", False)):
        return "wait"

    name_toks = _tokenize_ident(str(getattr(region, "name", "")))
    for fam, vocab in _NAME_FAMILY_RULES:
        if any(tok in vocab for tok in name_toks):
            return fam

    role_toks = _tokenize_ident(str(getattr(region, "role", "") or ""))
    for fam, vocab in _ROLE_FAMILY_RULES:
        if any(tok in vocab for tok in role_toks):
            return fam
    return None


def _srgb_to_lab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """Convert sRGB `[0, 1]^3` to CIELAB (D65) for perceptual color distance."""

    def _lin(c: float) -> float:
        c = max(0.0, min(1.0, float(c)))
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = _lin(rgb[0]), _lin(rgb[1]), _lin(rgb[2])
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def _lab_delta_e(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _is_non_grey_rgb(rgb: tuple[float, float, float]) -> bool:
    return (max(rgb) - min(rgb)) >= 0.08


def _wait_hsl_neighbors() -> list[str]:
    h0, _l0, _s0 = colorsys.rgb_to_hls(*_hex_to_rgb_f(_SEMANTIC_SHADES["wait"][0]))
    out: list[str] = []
    for dh in (0.0, 0.025, -0.025, -0.055, 0.045, -0.085, 0.065):
        for lum in (0.78, 0.56, 0.40, 0.86, 0.30, 0.67):
            for sat in (0.34, 0.22, 0.46):
                rgb = colorsys.hls_to_rgb((h0 + dh) % 1.0, lum, sat)
                if _is_non_grey_rgb(rgb):
                    out.append(_rgb_f_to_hex(rgb))
    return out


def _hue_deg(hex_color: str) -> float:
    return colorsys.rgb_to_hls(*_hex_to_rgb_f(hex_color))[0] * 360.0


def _hue_dist_deg(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _has_neighbor_clash(
    fam: str | None,
    lab: tuple[float, float, float],
    hue: float,
    nbs: Sequence[int],
    families: Sequence[str | None],
    labs: Mapping[int, tuple[float, float, float]],
    hues: Mapping[int, float],
) -> bool:
    min_h = 22.0 if fam == "wait" else 38.0
    min_l = 14.0 if fam == "wait" else 18.0
    for j in nbs:
        if (fam == "wait") == (families[j] == "wait"):
            if _hue_dist_deg(hue, hues[j]) < min_h and abs(lab[0] - labs[j][0]) < min_l:
                return True
    return False


def _region_hex_colours(regions: Sequence[Any]) -> list[str]:
    """Assign distinct muted non-grey colors with max-2-per-family cap & cross-hue separation."""
    n_tot = len(regions)
    if n_tot == 0:
        return []
    min_de = 18.0 if n_tot <= 10 else (15.5 if n_tot <= 20 else (13.0 if n_tot <= 30 else 10.0))
    families = [_region_family(r) for r in regions]
    fam_seen: dict[str, int] = {}
    primary, overflow, waits = [], [], []
    for i, fam in enumerate(families):
        if fam == "wait":
            waits.append(i)
        elif fam is not None and fam_seen.get(fam, 0) < 2:
            primary.append(i)
            fam_seen[fam] = fam_seen.get(fam, 0) + 1
        else:
            overflow.append(i)
    synth_pool = [_synth_non_grey_hex(k) for k in range(max(64, n_tot * 3))]
    wait_cands = list(_SEMANTIC_SHADES["wait"]) + _wait_hsl_neighbors() + list(_FALLBACK_HEX)
    chosen_hex, used_hex = [""] * n_tot, set()
    labs: dict[int, tuple[float, float, float]] = {}
    hues: dict[int, float] = {}
    used_fam: dict[str, int] = {}

    for idx in primary + overflow + waits:
        fam = families[idx]
        use_primary = fam is not None and fam != "wait" and used_fam.get(fam, 0) < 2
        if fam == "wait":
            cands = wait_cands + synth_pool
        elif use_primary:
            cands = list(_SEMANTIC_SHADES[fam][:2]) + list(_FALLBACK_HEX) + synth_pool
        else:
            cands = list(_FALLBACK_HEX) + synth_pool

        nbs = [j for j in (idx - 1, idx + 1) if 0 <= j < n_tot and j in labs]
        nbs_nw = [j for j in nbs if families[j] != "wait"]
        prev_nw = (idx - 1) if (idx - 1) in labs and families[idx - 1] != "wait" else None
        picked: tuple[str, tuple[float, float, float], float] | None = None
        for strict in (True, False):
            seen: set[str] = set()
            pool: list[tuple[float, str, tuple[float, float, float], float]] = []
            for rank, cand in enumerate(cands):
                if cand in used_hex or cand in seen:
                    continue
                seen.add(cand)
                rgb = _hex_to_rgb_f(cand)
                if not _is_non_grey_rgb(rgb):
                    continue
                lab = _srgb_to_lab(rgb)
                min_all = min(_lab_delta_e(lab, p) for p in labs.values()) if labs else 60.0
                if labs and min_all < min_de:
                    continue
                h = _hue_deg(cand)
                if strict and nbs and _has_neighbor_clash(fam, lab, h, nbs, families, labs, hues):
                    continue
                if fam == "wait" or (use_primary and rank < 2) or not nbs_nw:
                    picked = (cand, lab, h)
                    break
                # Score overflow/fallback stages by neighbor contrast + warm/cool complementarity.
                min_nb = min(_lab_delta_e(lab, labs[j]) for j in nbs_nw)
                temp_bonus = 0.0
                if prev_nw is not None and 42.0 <= lab[0] <= 70.0:
                    ph = hues[prev_nw]
                    if (120.0 <= ph <= 270.0) and (h <= 65.0 or h >= 340.0):
                        temp_bonus = 24.0
                    elif (ph <= 65.0 or ph >= 340.0) and (120.0 <= h <= 270.0):
                        temp_bonus = 18.0
                tier_pen = 0.0 if rank < 10 else 45.0
                score = 0.5 * min_nb + 0.5 * min_all + temp_bonus - tier_pen - 0.6 * rank
                pool.append((score, cand, lab, h))
                if len(pool) >= 12:
                    break
            if picked is not None:
                break
            if pool:
                _, cand, lab, h = max(pool, key=lambda item: item[0])
                picked = (cand, lab, h)
                break

        if picked is None:
            best_d = -1.0
            for cand in cands:
                if cand in used_hex or not _is_non_grey_rgb(rgb := _hex_to_rgb_f(cand)):
                    continue
                lab = _srgb_to_lab(rgb)
                d = min(_lab_delta_e(lab, p) for p in labs.values()) if labs else 999.0
                if d > best_d:
                    best_d, picked = d, (cand, lab, _hue_deg(cand))
            if picked is None:
                k = n_tot
                while (cand := _synth_non_grey_hex(k)) in used_hex:
                    k += 1
                picked = (cand, _srgb_to_lab(_hex_to_rgb_f(cand)), _hue_deg(cand))

        cand, lab, h = picked
        used_hex.add(cand)
        labs[idx], hues[idx], chosen_hex[idx] = lab, h, cand
        if fam is not None and fam != "wait":
            used_fam[fam] = used_fam.get(fam, 0) + 1
    return chosen_hex


def _colours(n: int) -> list[tuple[float, float, float]]:
    used: set[str] = set()
    out: list[tuple[float, float, float]] = []
    synth_idx = 0
    for i in range(n):
        hex_c = _FALLBACK_HEX[i] if i < len(_FALLBACK_HEX) and _FALLBACK_HEX[i] not in used else ""
        while not hex_c or hex_c in used:
            hex_c = _synth_non_grey_hex(synth_idx)
            synth_idx += 1
        used.add(hex_c)
        out.append(_hex_to_rgb_f(hex_c))
    return out


def _region_colours(regions_or_probe: Any) -> list[tuple[float, float, float]]:
    regions = getattr(regions_or_probe, "regions", regions_or_probe)
    return [_hex_to_rgb_f(h) for h in _region_hex_colours(regions)]


def _depth_color(depth: int) -> str:
    for limit, _lbl, col in _ASYNC_DEPTH_TABLE:
        if depth <= limit:
            return col
    return _ASYNC_DEPTH_TABLE[-1][2]


# --- Panel A: hardware curve preparation -------------------------------------


def _pretty_curve_name(name: str) -> tuple[str, str]:
    low = name.lower()
    if "effective" in low and "tensor" in low:
        return "Effective Tensor % (× f / f_max)", "Eff. Tensor"
    if "tensor" in low:
        return "Tensor Active %", "Tensor Active"
    if "memory" in low or "dram" in low or "bw" in low:
        return "DRAM Bandwidth (R+W) %", "DRAM BW"
    if "link_tx" in low:
        return "Interconnect TX (Egress) %", "Link TX"
    if "link_rx" in low:
        return "Interconnect RX (Ingress) %", "Link RX"
    if "sm_issue" in low:
        return "SM Issue Throughput %", "SM Issue"
    if "sm_active" in low:
        return "SM Active %", "SM Active"
    pretty = name.replace("_pct", " %").replace("_", " ").strip().title()
    return pretty, pretty.replace(" %", "")


def _normalize_curve_display(
    name: str, raw_label: str | None, raw_short: str | None
) -> tuple[str, str]:
    """Normalize misleading 'Compute' labels to 'Tensor Active' while keeping custom labels."""
    def_label, def_short = _pretty_curve_name(name)
    label = str(raw_label).strip() if raw_label else def_label
    short = str(raw_short).strip() if raw_short else def_short
    low_name = name.lower()
    if "tensor" in low_name:
        if _COMPUTE_PREFIX_RE.match(label):
            label = _COMPUTE_PREFIX_RE.sub("", label).strip() or def_label
        elif label.lower() in ("compute", "compute %"):
            label = def_label
        if short.lower() in ("compute", "compute %"):
            short = "Tensor Active"
        if short.lower() == "tensor active" and (mult := _SCALE_MULT_RE.search(label)):
            short = f"Tensor Active {mult.group(0)}"
    if ("memory" in low_name or "dram" in low_name) and short.lower() in ("hbm bw", "memory bw"):
        short = "DRAM BW"
    if "sm_active" in low_name and short.lower() == "active sms":
        short = "SM Active"
    return label, short


def _curve_style(name: str, fallback_idx: int) -> tuple[str, str, float, int]:
    low = name.lower()
    if "effective" in low:
        return ("#3B82F6", ":", 1.85, 6)
    if "tensor" in low:
        return ("#163663", "-", 1.75, 0)
    if "memory" in low or "dram" in low or "bw" in low:
        return ("#B84A27", "-", 1.65, 1)
    if "link_tx" in low:
        return ("#2C7D82", "--", 1.55, 2)
    if "link_rx" in low:
        return ("#357E56", "-.", 1.55, 3)
    if "sm_issue" in low:
        return ("#7A548A", "-.", 1.50, 4)
    if "sm_active" in low:
        return ("#475569", "--", 1.25, 5)
    return (_FALLBACK_HEX[fallback_idx % len(_FALLBACK_HEX)], "-", 1.5, 10 + fallback_idx)


def _bin_curve_for_display(
    times_us: np.ndarray, values: np.ndarray, max_bins: int = 720
) -> tuple[np.ndarray, np.ndarray]:
    """Anti-alias dense (>1,200 sample) time series into per-bin sample-averaged display points.

    Preserves raw points untouched for short/medium captures (`<= 1,200` samples), while
    preventing multi-sample-per-pixel Moire bands on long 200 kHz captures.
    """
    fin = np.isfinite(times_us) & np.isfinite(values)
    if int(fin.sum()) <= 1200 or max_bins <= 0:
        return times_us, values
    t_f, v_f = times_us[fin], values[fin]
    t0, t1 = float(np.min(t_f)), float(np.max(t_f))
    if not (t1 > t0):
        return times_us, values
    idx = np.clip(((t_f - t0) / (t1 - t0) * max_bins).astype(np.int64), 0, max_bins - 1)
    cnt = np.bincount(idx, minlength=max_bins)
    nz = cnt > 0
    t_sum = np.bincount(idx, weights=t_f, minlength=max_bins)[nz]
    v_sum = np.bincount(idx, weights=v_f, minlength=max_bins)[nz]
    return t_sum / cnt[nz], v_sum / cnt[nz]


def _prepare_hardware_curves(
    samples: np.ndarray | None,
    curves: Sequence[Any] = (),
    span: tuple[float, float] | None = None,
) -> list[PlottedCurve]:
    """Select, style and summarize hardware curves, auto-hiding near-zero link curves."""
    if samples is None or not len(samples):
        return []
    meta = {
        str(getattr(c, "name", "")): (getattr(c, "label", None), getattr(c, "short", None))
        for c in curves
        if getattr(c, "name", None)
    }
    names = [n for n in (samples.dtype.names or ()) if n != "time" and not n.endswith("_mhz")]
    if not names:
        return []
    times_us = np.asarray(samples["time"], dtype=np.float64) / 1e3
    in_win = (
        (times_us >= span[0] - 1e-6) & (times_us <= span[1] + 1e-6)
        if span is not None and span[1] > span[0]
        else np.ones(len(times_us), dtype=bool)
    )
    use_mask = in_win if in_win.any() else np.ones(len(times_us), dtype=bool)
    plot_times = times_us[use_mask]
    win_cols = {n: np.asarray(samples[n], dtype=np.float64)[use_mask] for n in names}
    window_sample_count = int(len(plot_times))

    prepared: list[tuple[int, PlottedCurve]] = []
    for idx, name in enumerate(names):
        plot_vals = win_cols[name]
        finite_mask = np.isfinite(plot_vals)
        if not finite_mask.any():
            continue
        stat_vals = plot_vals[finite_mask]
        peak, mean = float(np.max(stat_vals)), float(np.mean(stat_vals))
        low = name.lower()
        if ("link_tx" in low or "link_rx" in low) and peak < 0.5:
            continue
        label, short = _normalize_curve_display(name, *meta.get(name, (None, None)))
        color, ls, lw, order = _curve_style(name, idx)
        disp_t, disp_v = _bin_curve_for_display(plot_times, plot_vals)
        prepared.append((
            order,
            PlottedCurve(
                name=name, label=label, short=short, times_us=disp_t, values=disp_v,
                color=color, linestyle=ls, linewidth=lw,
                peak=peak, mean=mean, sample_count=window_sample_count,
            ),
        ))
    prepared.sort(key=lambda item: item[0])
    return [c for _, c in prepared]


def _prepare_clock_strip(
    samples: np.ndarray | None, span: tuple[float, float] | None = None
) -> PlottedCurve | None:
    """The SM clock (MHz) curve for the strip under Panel A, or None when not collected.

    `peak` holds the boost reference clock when known (else the observed peak) and `label`
    the summary-card statistics; the reference itself is never invented."""
    names = samples.dtype.names or () if samples is not None else ()
    if CLOCK_CURVE not in names or not len(samples):
        return None
    times_us = np.asarray(samples["time"], dtype=np.float64) / 1e3
    mhz = np.asarray(samples[CLOCK_CURVE], dtype=np.float64)
    if span is not None and span[1] > span[0]:
        win = (times_us >= span[0] - 1e-6) & (times_us <= span[1] + 1e-6)
        if not win.any():
            return None
        times_us, mhz = times_us[win], mhz[win]
    valid = np.isfinite(times_us) & np.isfinite(mhz) & (mhz > 0)
    if not valid.any():
        return None
    times_us, mhz = times_us[valid], mhz[valid]
    ref_vals = (
        np.asarray(samples[CLOCK_MAX_CURVE], dtype=np.float64) if CLOCK_MAX_CURVE in names
        else np.zeros(0)
    )
    ref_vals = ref_vals[np.isfinite(ref_vals) & (ref_vals > 0)]
    ref = float(np.median(ref_vals)) if len(ref_vals) else None
    mean = float(np.mean(mhz))
    raw_count = int(len(mhz))
    peak_raw = float(np.max(mhz))
    disp_t, disp_mhz = _bin_curve_for_display(times_us, mhz)
    stats = f": mean {mean:,.0f} MHz"
    if ref is not None:
        stats += f" ({100.0 * mean / ref:.0f}% of boost)"
    return PlottedCurve(
        name=CLOCK_CURVE, label=stats, short="SM Clock", times_us=disp_t, values=disp_mhz,
        color=CLOCK_COLOR, linestyle="-", linewidth=1.35,
        peak=ref if ref is not None else peak_raw, mean=mean,
        sample_count=raw_count,
    )


def _draw_clock_strip(
    ax: Any, clock: PlottedCurve, span: tuple[float, float],
    zoom_span: tuple[float, float] | None = None, has_ref: bool = False,
    xlim_span: tuple[float, float] | None = None,
) -> None:
    """Compact SM clock strip sharing Panel A's time axis, with the boost reference dashed."""
    mk = "o" if len(clock.times_us) < 2 else None
    ax.plot(
        clock.times_us, clock.values, color=clock.color, linewidth=clock.linewidth,
        marker=mk, markersize=2.8, label="SM Clock (MHz)", zorder=3,
    )
    finite = clock.values[np.isfinite(clock.values)]
    lo, hi = float(np.min(finite)), float(np.max(finite))
    if has_ref:
        ax.axhline(
            clock.peak, color="#64748B", linestyle="--", linewidth=0.95, zorder=2,
            label=f"Boost max ({clock.peak:,.0f} MHz)",
        )
        lo, hi = min(lo, clock.peak), max(hi, clock.peak)
    pad = max(25.0, 0.08 * (hi - lo))
    y0, y1 = max(0.0, lo - pad), hi + pad
    if zoom_span is not None:
        _draw_zoom_box(ax, zoom_span[0], zoom_span[1], y0, y1, lw=1.30, fill=True)
    ax.set_xlim(*_eff_xlim(span, xlim_span))
    ax.set_ylim(y0, y1)
    ax.tick_params(axis="both", labelsize=7.6, colors="#334155")
    ax.set_ylabel("SM MHz", fontsize=8.0, fontweight="bold", color="#1E293B")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.5, alpha=0.9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#94A3B8")
    ax.legend(
        loc="lower right", bbox_to_anchor=(1.0, 1.01),
        frameon=False, fontsize=7.4, ncols=2, handlelength=1.6, borderaxespad=0.0,
    )


def _prepare_power_strip(
    power: np.ndarray | None, span: tuple[float, float] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return `(times_us, watts, limits)` for >=2 distinct finite samples inside `span`."""
    names = set(power.dtype.names or ()) if power is not None else set()
    if power is None or not {"time", "power_w"} <= names:
        return None
    times_us = np.asarray(power["time"], dtype=np.float64) / 1e3
    watts = np.asarray(power["power_w"], dtype=np.float64)
    limits = (
        np.asarray(power["power_limit_w"], dtype=np.float64)
        if "power_limit_w" in names else np.full(len(power), np.nan)
    )
    valid = np.isfinite(times_us) & np.isfinite(watts) & (watts > 0.0)
    if span is not None and span[1] > span[0]:
        valid &= (times_us >= span[0] - 1e-6) & (times_us <= span[1] + 1e-6)
    if int(valid.sum()) < 2:
        return None
    t_v, w_v, l_v = times_us[valid], watts[valid], limits[valid]
    order = np.argsort(t_v, kind="stable")
    t_v, w_v, l_v = t_v[order], w_v[order], l_v[order]
    _, uniq = np.unique(t_v, return_index=True)
    return (t_v[uniq], w_v[uniq], l_v[uniq]) if len(uniq) >= 2 else None


def _prepare_power_card_item(
    plotted_power: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    power_block: Mapping[str, Any] | None,
    span: tuple[float, float] | None = None,
) -> PlottedCurve | None:
    """Summary-card entry for in-window power curve or honest run-level board power."""
    if plotted_power is not None:
        t_us, watts, limits = plotted_power
        fin_lim = limits[np.isfinite(limits) & (limits > 0.0)]
        if not len(fin_lim):
            lim_sfx = ""
        elif np.allclose(fin_lim, fin_lim[0], rtol=0.0, atol=1e-3):
            lim_sfx = f" / {float(fin_lim[0]):,.0f} W"
        else:
            lim_sfx = f" / {float(np.min(fin_lim)):,.0f}–{float(np.max(fin_lim)):,.0f} W"
        first_ver_ns = (power_block or {}).get("first_verified_ns")
        t_stat, w_stat = t_us, watts
        if isinstance(first_ver_ns, (int, float)) and math.isfinite(first_ver_ns):
            ver_mask = t_us >= (float(first_ver_ns) / 1e3 - 1e-6)
            if bool(ver_mask.any()):
                t_stat, w_stat = t_us[ver_mask], watts[ver_mask]
        step_t = (
            np.append(t_stat, span[1])
            if span is not None and span[1] > float(t_stat[-1])
            else t_stat
        )
        dt = np.diff(step_t)
        tot_dt = float(np.sum(dt)) if len(dt) else 0.0
        if tot_dt > 0.0:
            mean_w = float(np.sum(w_stat[: len(dt)] * dt) / tot_dt)
        else:
            mean_w = float(np.mean(w_stat))
        peak_w = float(np.max(w_stat))
        return PlottedCurve(
            name=POWER_CURVE, label=f": mean {mean_w:,.0f} W{lim_sfx}", short="Board Power",
            times_us=t_us, values=watts, color=POWER_COLOR, linestyle="-", linewidth=1.4,
            peak=peak_w, mean=mean_w, sample_count=0,
        )
    run_pw = (power_block or {}).get("run_power_w")
    if not isinstance(run_pw, Mapping):
        return None
    mean_w, peak_w, lim_w = run_pw.get("mean_w"), run_pw.get("peak_w"), run_pw.get("limit_w")
    if not isinstance(mean_w, (int, float)) or not (math.isfinite(mean_w) and mean_w > 0):
        return None
    lim_sfx = f" / {float(lim_w):,.0f} W" if isinstance(lim_w, (int, float)) and lim_w > 0 else ""
    return PlottedCurve(
        name=POWER_CURVE, label=f": {float(mean_w):,.0f} W{lim_sfx}", short="Power (run)",
        times_us=np.zeros(0), values=np.zeros(0), color=POWER_COLOR, linestyle="-",
        linewidth=1.4, peak=float(peak_w or mean_w), mean=float(mean_w), sample_count=0,
    )


def _draw_power_strip(
    ax: Any, plotted: tuple[np.ndarray, np.ndarray, np.ndarray], span: tuple[float, float],
    zoom_span: tuple[float, float] | None = None, limit_kind: str | None = None,
    xlim_span: tuple[float, float] | None = None,
) -> None:
    """Compact board-power strip sharing Panel A's time axis and zoom highlight."""
    times_us, watts, limits = plotted
    step_t = np.append(times_us, span[1]) if span[1] > float(times_us[-1]) else times_us
    step_w = np.append(watts, watts[-1]) if len(step_t) > len(watts) else watts
    ax.step(
        step_t, step_w, where="post", color=POWER_COLOR, linewidth=1.55,
        label="Board Power (W)", zorder=3,
    )
    ax.plot(
        times_us, watts, color=POWER_COLOR, linestyle="none", marker="o",
        markersize=3.0, markeredgewidth=0.0, zorder=3.2,
    )
    lo, hi = float(np.min(watts)), float(np.max(watts))
    lim_mask = np.isfinite(limits) & (limits > 0.0)
    fin_lim = limits[lim_mask]
    if len(fin_lim):
        lo_lim, hi_lim = float(np.min(fin_lim)), float(np.max(fin_lim))
        const_lim = bool(np.allclose(fin_lim, fin_lim[0], rtol=0.0, atol=1e-3))
        lim_str = f"{lo_lim:,.0f} W" if const_lim else f"{lo_lim:,.0f}–{hi_lim:,.0f} W"
        kind_tag = (
            f" ({limit_kind}, {lim_str})"
            if limit_kind in ("enforced", "management")
            else f" ({lim_str})"
        )
        if const_lim:
            ax.axhline(
                lo_lim, color="#64748B", linestyle="--", linewidth=0.95, zorder=2,
                label=f"Power limit{kind_tag}",
            )
        else:
            ax.plot(
                times_us[lim_mask], fin_lim, color="#64748B", linestyle="--",
                linewidth=0.95, zorder=2, label=f"Power limit{kind_tag}",
            )
        lo, hi = min(lo, lo_lim), max(hi, hi_lim)
    pad = max(45.0, 0.22 * max(hi - lo, 120.0))
    y0, y1 = max(0.0, lo - pad), hi + pad
    if zoom_span is not None:
        _draw_zoom_box(ax, zoom_span[0], zoom_span[1], y0, y1, lw=1.30, fill=True)
    ax.set_xlim(*_eff_xlim(span, xlim_span))
    ax.set_ylim(y0, y1)
    ax.tick_params(axis="both", labelsize=7.6, colors="#334155")
    ax.set_ylabel("Power W", fontsize=8.0, fontweight="bold", color="#1E293B")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.5, alpha=0.9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#94A3B8")
    ax.legend(
        loc="lower right", bbox_to_anchor=(1.0, 1.01),
        frameon=False, fontsize=7.4, ncols=2, handlelength=1.6, borderaxespad=0.0,
    )


def _prepare_run_power_strip(
    power_block: Mapping[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, str, int] | None:
    """Extract verified full-run power `(times_s, watts, limits, kernel_at_s, kind, raw_n)`."""
    run_pw = (power_block or {}).get("run_power_w")
    trace = run_pw.get("trace") if isinstance(run_pw, Mapping) else None
    if not isinstance(trace, Mapping) or trace.get("verified") is not True:
        return None
    err = (power_block or {}).get("alignment_error_pct")
    if not isinstance(err, (int, float)) or isinstance(err, bool) or not 0.0 <= err <= 3.0:
        return None
    t_raw, w_raw = trace.get("time_ns"), trace.get("power_w")
    if not isinstance(t_raw, Sequence) or not isinstance(w_raw, Sequence):
        return None
    if len(t_raw) < 2 or len(t_raw) != len(w_raw):
        return None
    kat = trace.get("kernel_at_ns")
    if not isinstance(kat, int) or isinstance(kat, bool):
        return None
    if any(not isinstance(v, int) or isinstance(v, bool) for v in t_raw):
        return None
    t_ns = np.array(t_raw, dtype=np.int64)
    w_vals = np.array(
        [float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan
         for v in w_raw],
        dtype=float,
    )
    l_raw = trace.get("limit_w")
    if isinstance(l_raw, Sequence) and len(l_raw) == len(t_raw):
        l_vals = np.array(
            [float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan
             for v in l_raw],
            dtype=float,
        )
    else:
        l_vals = np.full(len(t_raw), np.nan, dtype=float)
    valid = np.isfinite(w_vals) & (w_vals > 0.0)
    if int(valid.sum()) < 2:
        return None
    t_v, w_v, l_v = t_ns[valid], w_vals[valid], l_vals[valid]
    order = np.argsort(t_v, kind="stable")
    t_v, w_v, l_v = t_v[order], w_v[order], l_v[order]
    _, uniq = np.unique(t_v, return_index=True)
    t_v, w_v, l_v = t_v[uniq], w_v[uniq], l_v[uniq]
    if len(t_v) < 2 or not (int(t_v[0]) <= kat <= int(t_v[-1])) or int(t_v[-1]) <= int(t_v[0]):
        return None
    kind = str(run_pw.get("limit_kind") or (power_block or {}).get("limit_kind") or "")
    canon_n = trace.get("canonical_samples") or run_pw.get("samples") or len(t_v)
    return t_v.astype(np.float64) / 1e9, w_v, l_v, float(kat) / 1e9, kind, int(canon_n)


def _draw_run_power_strip(
    ax: Any,
    run_strip: tuple[np.ndarray, np.ndarray, np.ndarray, float, str, int],
    dur_us: float,
    *,
    gpu_index: int = 0,
) -> None:
    """Full-run board-power strip on its own independent seconds axis with verified launch pin."""
    times_s, watts, limits, kernel_at_s, limit_kind, _raw_n = run_strip
    ax.step(
        times_s, watts, where="post", color=POWER_COLOR, linewidth=1.55,
        label="Board Power (W, full run)", zorder=3,
    )
    if len(times_s) <= 45:
        ax.plot(
            times_s, watts, color=POWER_COLOR, linestyle="none", marker="o",
            markersize=2.6, markeredgewidth=0.0, zorder=3.2,
        )
    lo, hi = float(np.min(watts)), float(np.max(watts))
    lim_mask = np.isfinite(limits) & (limits > 0.0)
    fin_lim = limits[lim_mask]
    if len(fin_lim):
        lo_lim, hi_lim = float(np.min(fin_lim)), float(np.max(fin_lim))
        full_const = bool(lim_mask.all()) and bool(np.all(fin_lim == fin_lim[0]))
        lim_str = f"{lo_lim:,.0f} W" if full_const else f"{lo_lim:,.0f}–{hi_lim:,.0f} W"
        kind_tag = (
            f" ({limit_kind}, {lim_str})"
            if limit_kind in ("enforced", "management")
            else f" ({lim_str})"
        )
        if full_const:
            ax.axhline(
                lo_lim, color="#64748B", linestyle="--", linewidth=0.95, zorder=2,
                label=f"Power limit{kind_tag}",
            )
        else:
            step_lim = np.where(lim_mask, limits, np.nan)
            ax.step(
                times_s, step_lim, where="post", color="#64748B", linestyle="--",
                linewidth=0.95, zorder=2, label=f"Power limit{kind_tag}",
            )
        lo, hi = min(lo, lo_lim), max(hi, hi_lim)
    pad = max(45.0, 0.22 * max(hi - lo, 120.0))
    y0, y1 = max(0.0, lo - pad), hi + pad
    t0, t1 = float(times_s[0]), float(times_s[-1])
    ax.axvline(
        kernel_at_s, color="#BE123C", linestyle="-.", linewidth=1.35, zorder=3.5,
        label=f"Profiled launch @ {kernel_at_s:.4f}s ({_format_duration_us(dur_us)})",
    )
    ax.set_xlim(t0, t1)
    ax.set_ylim(y0, y1)
    ax.tick_params(axis="both", labelsize=7.6, colors="#334155")
    ax.set_ylabel("Power W", fontsize=8.0, fontweight="bold", color="#1E293B")
    ax.set_xlabel(
        f"Full-run board power time (s) · GPU {gpu_index} "
        "(independent axis from µs kernel panels; board-power sensor)",
        fontsize=7.4, color="#475569", labelpad=2.0,
    )
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.5, alpha=0.9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#94A3B8")
    ax.legend(
        loc="lower right", bbox_to_anchor=(1.0, 1.01),
        frameon=False, fontsize=7.4, ncols=3, handlelength=1.6, borderaxespad=0.0,
    )


# --- Layout (pure data; no matplotlib import) --------------------------------


def layout(
    timeline: Timeline,
    probe: ProbeSpec,
    shown: Selection,
    sm_count: int | None = None,
    *,
    zoom_window: tuple[float, float] | None = None,
    plot_width_px: float | None = None,
    _async_analysis: "_AsyncAnalysis | None" = None,
) -> list[Panel]:
    """Turn the timeline into Panel B (all SMs), Panel C (one SM, unfolded or folded),
    and Panel D (micro-zoom when dense/high-concurrency or folded)."""
    ctas = cta_spans(timeline)
    window = (
        (float(timeline.warps["start"].min()) / 1e3, float(timeline.warps["end"].max()) / 1e3)
        if len(timeline.warps)
        else (0.0, 0.0)
    )
    region_hex = _region_hex_colours(probe.regions)
    rep_sm = shown.sms[0] if shown.sms else None
    rep_cta = shown.ctas[0] if shown.ctas else None
    sm_ctas = _sm_cta_set(ctas, rep_sm)
    sm_analysis = _async_analysis or (
        _analyze_async_ops(timeline, probe, sm_ctas) if sm_ctas else None
    )
    eff_plot_w = (
        float(plot_width_px)
        if plot_width_px is not None and plot_width_px > 0.0
        else _measure_plot_width_px(timeline, probe, ctas, rep_sm)
    )

    zoom_info: tuple[int, tuple[float, float], str, str] | None = None
    zoom_omitted_reason: str | None = None
    if rep_sm is not None:
        zoom_info, zoom_omitted_reason = _pick_micro_zoom_window(
            timeline, probe, ctas, rep_sm, rep_cta, window,
            zoom_window=zoom_window, plot_width_px=eff_plot_w,
        )
    elif rep_cta is not None and zoom_window is not None and zoom_window[1] > zoom_window[0]:
        zoom_info = (
            rep_cta, (float(zoom_window[0]), float(zoom_window[1])), "explicit window", "explicit"
        )

    zoom_span = zoom_info[1] if zoom_info is not None else None
    zoom_cta = zoom_info[0] if zoom_info is not None else None
    panels: list[Panel] = [
        _every_sm(timeline, probe, ctas, sm_count, window, region_hex, zoom_span=zoom_span)
    ]
    if rep_sm is not None:
        panels.append(
            _one_sm(
                timeline, probe, ctas, rep_sm, window,
                zoom_span=zoom_span, zoom_cta=zoom_cta, zoom_omitted_reason=zoom_omitted_reason,
                async_analysis=sm_analysis,
            )
        )
    if zoom_info is not None:
        z_cta, z_span, z_reason, z_sel = zoom_info
        z_sm = rep_sm if rep_sm is not None else 0
        if len(ctas):
            m = ctas["cta"] == z_cta
            if m.any():
                z_sm = int(ctas["sm"][m][0])
        z_an = sm_analysis if (sm_analysis is not None and z_cta in sm_ctas) else None
        panels.append(
            _one_cta_zoom(
                timeline, probe, ctas, z_sm, z_cta, z_span, z_reason, z_sel, async_analysis=z_an
            )
        )
    return panels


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


def _every_sm(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: np.ndarray,
    sm_count: int | None,
    window: tuple[float, float],
    region_hex: Sequence[str],
    zoom_span: tuple[float, float] | None = None,
) -> Panel:
    ran = np.unique(ctas["sm"])
    top = int(ran.max()) + 1 if len(ran) else 0
    bars = np.zeros(len(ctas), BAR)
    bars["start"], bars["end"] = ctas["start"] / 1e3, ctas["end"] / 1e3
    bars["kind"] = WAIT - 1
    if sm_count and top > sm_count:
        rows = tuple(f"SM {sm}" for sm in ran)
        sm_to_row = {int(s): i for i, s in enumerate(ran.tolist())}
        bars["row"] = np.searchsorted(ran, ctas["sm"])
        of = (
            f"{len(ran)} SMs ran a CTA; their numbers go past the GPU's {sm_count}, so the "
            f"{max(sm_count - len(ran), 0)} idle ones cannot be placed"
        )
    else:
        n_rows = max(sm_count or 0, top)
        rows = tuple(f"SM {sm}" for sm in range(n_rows))
        sm_to_row = {s: s for s in range(n_rows)}
        bars["row"] = ctas["sm"]
        of = (
            f"{len(ran)} of {sm_count} SMs ran a CTA"
            if sm_count
            else f"{len(ran)} SMs ran a CTA (the SM count of the GPU not given)"
        )
    panel_b_shares: dict[int, float] | None = (
        {} if len(probe.regions) > LEGEND_FILTER_MIN_REGIONS else None
    )
    raster, mean_conc, max_conc = _build_panel_b_raster(
        timeline, probe, ctas, sm_to_row, len(rows), window, region_hex,
        out_stage_shares=panel_b_shares,
    )
    return Panel(
        title=f"(B) {of} — per-SM role-balanced dominant stage & CTA concurrency",
        rows=rows,
        bars=bars,
        ticks=_no_ticks(),
        span=window,
        kind="sm_waterfall",
        raster=raster,
        raster_extent=(window[0], window[1], max(len(rows), 1) - 0.5, -0.5),
        concurrency=mean_conc,
        max_concurrency=max_conc,
        y_label=f"Physical SM ({len(rows)})" if rows else "Physical SM",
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

    cta_to_sub: dict[int, int] = {}
    if n_lanes == 1:
        for cta_id, row_i in zip(ctas["cta"].tolist(), cta_rows.tolist(), strict=True):
            if row_i >= 0:
                cta_to_sub[int(cta_id)] = row_i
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
                cta_to_sub[cta_id] = row_i * n_lanes + min(int(lane), n_lanes - 1)

    max_seg = int(warps["segment"].max())
    seg_to_sub = np.full(max_seg + 1, -1, dtype=np.int64)
    warp_sub = np.array(
        [
            cta_to_sub.get(int(c), sm_to_row[int(s)] * n_lanes)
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
        [cta_to_sub.get(int(c), -1) for c in ctas["cta"].tolist()], dtype=np.int64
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

        issues_by_cs: dict[tuple[int, int], list[tuple[int, float]]] = {}
        issue_slots_by_cta: dict[int, dict[int, int]] = {}
        for seg, t_ns, slot in zip(
            sub_i["segment"].tolist(), sub_i["time"].tolist(), sub_i["slot"].tolist(), strict=True
        ):
            t_us, seg_i, cta, slot_i = float(t_ns) / 1e3, int(seg), int(seg) // wpc, int(slot)
            issues_by_cs.setdefault((cta, slot_i), []).append((seg_i, t_us))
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
                    (float(s_ns) / 1e3, float(e_ns) / 1e3)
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
                        jitter_ns=CROSS_WARP_JITTER_NS / 1e3,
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
                        cons_local[(cta, wseg, slot, k)] = we
                    continue
                if cta not in valid_ctas or (cta, slot) not in issues_by_cs:
                    continue
                ilist = issues_by_cs[(cta, slot)]
                for k, (_ws, we) in enumerate(wlist):
                    pseg, _i_t = ilist[k]
                    key, is_cross = (cta, slot, k), (wseg != pseg)
                    if (prev := cons_info.get(key)) is None:
                        cons_info[key] = (we, is_cross, {wseg % wpc})
                    else:
                        prev[2].add(wseg % wpc)
                        cons_info[key] = (max(prev[0], we), prev[1] or is_cross, prev[2])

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
                    op_ref, cta, pseg, i_t,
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


def _resolve_display_roles(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas_list: Sequence[int],
    explicit: Mapping[int, str],
) -> dict[int, str]:
    """Resolve warp labels: explicit idle stays white; 0-region async consumers stay observed;
    truly unprobed warps with zero regions/issues/waits become `unobserved`."""
    raw = warp_roles_of(timeline, probe, ctas=ctas_list)
    n = timeline.warps_per_cta
    wait_ops = _async_wait_ops_by_warp(timeline, ctas_list)

    # Collapse repetitive 4+-role uniform slash chains (e.g. "init/hist/reduce/...") cleanly
    non_empty = [r for r in raw.values() if r and r != "idle"]
    uniform_slash = (
        len(non_empty) == n
        and len(set(non_empty)) == 1
        and non_empty[0].count("/") >= 3
        and not explicit
    )
    resolved: dict[int, str] = {}
    for w in range(n):
        role = raw.get(w, "")
        if uniform_slash:
            resolved[w] = ""
        elif role == "idle" and w not in explicit:
            resolved[w] = wait_ops[w] if w in wait_ops else "unobserved"
        elif role.count("/") >= 3 and w not in explicit:
            parts = [p.strip() for p in role.split("/") if p.strip()]
            resolved[w] = f"{parts[0]}/… ({len(parts)} stages)"
        else:
            resolved[w] = role
    return resolved


def _ordered_slot_ctas(on_sm: np.ndarray, place: np.ndarray, p: int) -> list[int]:
    rows_p = [
        (float(s), float(e), int(c)) for c, pl, s, e in zip(
            on_sm["cta"].tolist(), place.tolist(),
            on_sm["start"].tolist(), on_sm["end"].tolist(), strict=True,
        ) if int(pl) == p
    ]
    return [c for _, _, c in sorted(rows_p)]


def _format_cta_prefix(slot_ctas: Sequence[int], places: int) -> str | None:
    if places <= 1:
        return None
    seen = list(dict.fromkeys(int(c) for c in slot_ctas))
    return f"CTA {seen[0]}" if len(seen) == 1 else (f"CTA {seen[0]}+" if seen else None)


def _format_warp_row(w: int, role: str, cta_prefix: str | None = None) -> str:
    base = f"W{w:02d} · {role}" if role else f"W{w:02d}"
    return f"{cta_prefix} · {base}" if cta_prefix else base


def _build_warp_rows(
    timeline: Timeline,
    probe: ProbeSpec,
    slot_ctas: Sequence[int],
    explicit: Mapping[int, str],
    bars: np.ndarray,
    strips: Sequence[AsyncStrip],
    *,
    row_offset: int = 0,
    cta_prefix: str | None = None,
    active_rows: set[int] | None = None,
) -> tuple[list[str], list[str], set[int], list[str]]:
    """Shared warp-row / unobserved / role-summary builder for Panels C & D."""
    n = timeline.warps_per_cta
    roles = _resolve_display_roles(timeline, probe, slot_ctas, explicit)
    if active_rows is None:
        rows_with_activity: set[int] = set(bars["row"].tolist()) if len(bars) else set()
        rows_with_activity.update(s.row for s in strips)
    else:
        rows_with_activity = active_rows

    rows_out, row_roles_out, uniq_roles = [], [], []
    unobs_out: set[int] = set()
    for w in range(n):
        r_idx = row_offset + w
        role = roles.get(w, "")
        rows_out.append(_format_warp_row(w, role, cta_prefix=cta_prefix))
        row_roles_out.append(role)
        exp_idle = w in explicit and _is_explicit_idle(explicit[w])
        if not exp_idle and (
            role.strip().lower() == "unobserved" or r_idx not in rows_with_activity
        ):
            unobs_out.add(r_idx)
        if role and role not in ("idle", "unobserved") and role not in uniq_roles:
            uniq_roles.append(role)
    return rows_out, row_roles_out, unobs_out, uniq_roles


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


def _format_role_summary(unique_roles: Sequence[str]) -> str:
    if not unique_roles:
        return ""
    joined = ", ".join(unique_roles)
    if len(joined) <= 46:
        return f" ({joined})"
    return f" ({len(unique_roles)} roles)"


def _one_sm(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: np.ndarray,
    sm: int,
    window: tuple[float, float],
    zoom_span: tuple[float, float] | None = None,
    zoom_cta: int | None = None,
    zoom_omitted_reason: str | None = None,
    async_analysis: "_AsyncAnalysis | None" = None,
) -> Panel:
    """Panel C: every warp on a representative SM, one real CTA, or concurrent CTA rows."""
    on_sm = ctas[ctas["sm"] == sm]
    place = _places(on_sm["start"], on_sm["end"])
    n = timeline.warps_per_cta
    places = int(place.max()) + 1 if len(place) else 0
    n_ctas_on_sm = int(len(on_sm))
    representative = _panel_c_single_cta(on_sm, places, n, zoom_cta)
    if representative is not None:
        on_sm = on_sm[on_sm["cta"] == representative]
        place = _places(on_sm["start"], on_sm["end"])
        places = int(place.max()) + 1 if len(place) else 0
    folded = representative is None and places * n > PANEL_C_FOLD_THRESHOLD

    if folded:
        detail_note = "; detail in Panel D" if zoom_span is not None else ""
        order = sorted(
            range(len(on_sm)),
            key=lambda i: (
                float(on_sm["start"][i]),
                float(on_sm["end"][i]),
                int(on_sm["cta"][i]),
            ),
        )
        on_sm_use = on_sm[order]
        row_of_cta = np.arange(len(on_sm_use), dtype=np.int64)
        n_folded_rows = len(on_sm_use)
        envelopes = [
            (int(r_i), int(cid), float(s_ns) / 1e3, float(e_ns) / 1e3)
            for r_i, (cid, s_ns, e_ns) in enumerate(
                zip(
                    on_sm_use["cta"].tolist(),
                    on_sm_use["start"].tolist(),
                    on_sm_use["end"].tolist(),
                    strict=True,
                )
            )
        ]
        rows = tuple(f"CTA {int(cid)}" for cid in on_sm_use["cta"].tolist())
        y_label = f"SM {sm} CTA"
        title = (
            f"(C) SM {sm} — {len(on_sm_use)} concurrent CTAs "
            f"({places}×{n} warps folded{detail_note})"
        )
        x_label = (
            "Full-kernel time (µs) — 1 row per CTA; highlighted CTA unfolded in Panel (D)"
            if zoom_span is not None
            else "Full-kernel time (µs) — 1 row per CTA from first warp start"
        )

        sm_ctas_f = {int(c) for c in on_sm_use["cta"].tolist()}
        analysis_f = async_analysis or _analyze_async_ops(timeline, probe, sm_ctas_f)
        bars, row_of_seg = _build_folded_cta_bars(
            timeline, probe, on_sm_use, row_of_cta, n_folded_rows, window
        )
        _, ticks = _executions(timeline, probe, row_of_seg, outermost_only=False)
        main_rows = set(bars["row"][bars["kind"] >= 0].tolist()) if len(bars) else set()
        strips = _reconstruct_async_strips(
            timeline, row_of_seg, main_rows, analysis=analysis_f, probe=probe,
            invalid_ctas=analysis_f.invalid_any_ctas,
        )
        folded_rail_spans = _merge_rail_spans([
            (r_env, cs, ce)
            for r_env, cid, cs, ce in envelopes
            if cid in analysis_f.valid_all_ctas
        ])
        return Panel(
            title=title, rows=rows, bars=bars, ticks=ticks, span=window, kind="warps",
            async_strips=strips, y_label=y_label, x_label=x_label,
            zoom_span=zoom_span, zoom_cta=zoom_cta, zoom_omitted_reason=zoom_omitted_reason,
            folded=True, folded_mode="per_cta", cta_envelopes=tuple(envelopes),
            n_slots=n_folded_rows, slot_size=1, panel_sm=int(sm), cta_count=int(len(on_sm_use)),
            row_roles=tuple("" for _ in rows), async_rail_spans=folded_rail_spans,
        )

    sm_ctas = {int(c) for c in on_sm["cta"].tolist()}
    analysis = async_analysis or _analyze_async_ops(timeline, probe, sm_ctas)
    row_of_seg = {
        int(cta) * n + w: int(p) * n + w
        for cta, p in zip(on_sm["cta"], place, strict=True)
        for w in range(n)
    }
    bars, ticks = _executions(timeline, probe, row_of_seg, outermost_only=False)
    main_rows = set(bars["row"][bars["kind"] >= 0].tolist()) if len(bars) else set()
    strips = _reconstruct_async_strips(
        timeline, row_of_seg, main_rows, analysis=analysis, probe=probe,
    )

    explicit = expand_warp_roles(probe.warp_roles, warps_per_cta=n)
    rows_list: list[str] = []
    row_roles_list: list[str] = []
    unique_roles: list[str] = []
    unobs_all: set[int] = set()
    async_rail_spans_all: list[tuple[int, float, float]] = []
    cta_span_us = {
        int(cid): (float(s_ns) / 1e3, float(e_ns) / 1e3)
        for cid, s_ns, e_ns in zip(
            on_sm["cta"].tolist(), on_sm["start"].tolist(), on_sm["end"].tolist(), strict=True
        )
    }
    unfolded_envelopes = [
        (int(p), int(cid), float(s_ns) / 1e3, float(e_ns) / 1e3)
        for cid, p, s_ns, e_ns in zip(
            on_sm["cta"].tolist(), place.tolist(),
            on_sm["start"].tolist(), on_sm["end"].tolist(), strict=True,
        )
    ] if places >= 2 else []
    for p in range(places):
        slot_ctas_p = _ordered_slot_ctas(on_sm, place, p)
        cta_prefix = _format_cta_prefix(slot_ctas_p, places)
        r_p, rr_p, u_p, ur_p = _build_warp_rows(
            timeline, probe, slot_ctas_p, explicit, bars, strips,
            row_offset=p * n, cta_prefix=cta_prefix,
        )
        rows_list.extend(r_p)
        row_roles_list.extend(rr_p)
        unobs_all.update(u_p)
        for ur in ur_p:
            if ur not in unique_roles:
                unique_roles.append(ur)
        for c_ok in slot_ctas_p:
            cs, ce = cta_span_us[c_ok]
            if ce <= cs:
                continue
            bad_w = analysis.invalid_local_by_cta.get(c_ok, frozenset())
            valid_ws = set(analysis.valid_local_by_cta.get(c_ok, ()))
            for (_op, c_x), (pws, _cws) in analysis.xwarp_by_op_cta.items():
                if c_x == c_ok:
                    valid_ws.update(pws - bad_w)
            for w_ok in sorted(valid_ws):
                async_rail_spans_all.append((p * n + w_ok, cs, ce))

    role_summary = _format_role_summary(unique_roles)
    if len(on_sm) == 0:
        title = f"(C) SM {sm} — idle (0 CTAs)"
    elif len(on_sm) == 1:
        title = f"(C) SM {sm} · CTA {int(on_sm['cta'][0])} — {n} warps{role_summary}"
    elif places >= 2:
        desc = f"{len(on_sm)} concurrent CTAs" if len(on_sm) == places else (
            f"{len(on_sm)} CTAs (peak {places} concurrent)"
        )
        title = f"(C) SM {sm} — {desc} ({places} × {n} warps){role_summary}"
    else:
        title = f"(C) SM {sm} — {len(on_sm)} CTAs, {n} warps{role_summary}"
    if any(d > 0 for s in strips for _, _, d in s.segments):
        title += " · async depth & issue pins"
    elif strips:
        title += " · async issue pins"

    x_label = (
        "Full-kernel time (µs) — dashed box zoomed in Panel (D)"
        if zoom_span is not None
        else "Full-kernel time (µs) from first warp start"
    )
    if representative is not None:
        x_label += (
            f"; steady-state CTA {representative} of {n_ctas_on_sm} on this SM, "
            "the other CTAs are not drawn"
        )
    return Panel(
        title=title, rows=tuple(rows_list), bars=bars, ticks=ticks, span=window, kind="warps",
        async_strips=strips, y_label=f"SM {sm} warp", x_label=x_label,
        zoom_span=zoom_span, zoom_cta=zoom_cta, zoom_omitted_reason=zoom_omitted_reason,
        unobserved_rows=frozenset(unobs_all), n_slots=max(1, places),
        cta_envelopes=tuple(unfolded_envelopes) if places >= 2 else (),
        slot_size=n if places >= 2 else 0, panel_sm=int(sm), cta_count=int(len(on_sm)),
        panel_cta=representative,
        row_roles=tuple(row_roles_list), async_rail_spans=_merge_rail_spans(async_rail_spans_all),
    )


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

    title = f"(D) Micro-Zoom: CTA {cta} on SM {sm} ({_format_span_us(z0, z1)} · {reason})"
    x_label = (
        f"Zoomed time (µs) — sub-CTA slice of {_format_duration_us(cta_dur_us)} CTA {cta}"
        if is_sub_cta
        else "Zoomed time (µs) — isolated single-CTA detail"
    )
    return Panel(
        title=title, rows=tuple(rows_list), bars=bars, ticks=ticks, span=zoom_span, kind="zoom",
        async_strips=strips, y_label=f"SM {sm} zoom", x_label=x_label,
        zoom_span=zoom_span, zoom_cta=int(cta), zoom_reason=reason, zoom_selection=selection,
        unobserved_rows=frozenset(unobs_set), idle_in_window_rows=frozenset(idle_in_window_set),
        n_slots=1, slot_size=0, panel_sm=int(sm), cta_count=1, row_roles=tuple(row_roles_list),
        async_rail_spans=rail_spans_d,
    )


def _median_gap_px(
    streams: Mapping[Any, Sequence[float]], x_span: float, plot_width_px: float
) -> float:
    if x_span <= 0.0:
        return math.inf
    best = math.inf
    for ts in streams.values():
        if len(ts) < 2:
            continue
        ordered = sorted(ts)
        gaps = [
            ordered[i] - ordered[i - 1]
            for i in range(1, len(ordered))
            if ordered[i] > ordered[i - 1]
        ]
        if gaps:
            gaps.sort()
            best = min(best, (gaps[len(gaps) // 2] / x_span) * plot_width_px)
    return best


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


def _label(region: Any, duplicate_names: frozenset[str] = frozenset()) -> str:
    if region.name in duplicate_names and region.role:
        return f"{region.name} ({region.role})"
    return str(region.name)


def _choose_ytick_fontsize(n_rows: int) -> float:
    return 8.4 if n_rows <= 12 else (7.8 if n_rows <= 20 else 7.4)


def _select_warp_yticks(
    rows: tuple[str, ...], row_roles: tuple[str, ...], *, n_slots: int, slot_size: int
) -> tuple[list[int], list[str]]:
    n_rows = len(rows)
    if n_rows == 0:
        return [], []
    if n_rows <= 24:
        return list(range(n_rows)), list(rows)
    step = max(1, math.ceil(n_rows / 18))
    idxs = list(range(0, n_rows, step))
    if (n_rows - 1) not in idxs:
        idxs.append(n_rows - 1)
    return idxs, [rows[i] for i in idxs]


# --- Unified text truncation, anti-collision & balanced legend packing -------


def _truncate_text(
    probe_artist: Any,
    renderer: Any,
    text: str,
    max_width_px: float,
    *,
    min_prefix: int = 4,
    suffix: str = "",
) -> str:
    """Binary-search truncate `text` to fit `max_width_px`, optionally preserving `suffix`."""
    probe_artist.set_text(text)
    if probe_artist.get_window_extent(renderer).width <= max_width_px or max_width_px <= 0.0:
        return text
    if suffix and text.endswith(suffix):
        body = text[: -len(suffix)]
        tail = "\u2026" + suffix
    else:
        body, tail = text, "\u2026"
    probe_artist.set_text(tail)
    if probe_artist.get_window_extent(renderer).width >= max_width_px:
        body, tail = text, "\u2026"
    lo = min(min_prefix, len(body))
    hi = len(body) - 1
    best = body[:lo].rstrip(" ·_-") + tail
    probe_artist.set_text(best)
    if probe_artist.get_window_extent(renderer).width > max_width_px:
        lo, best = 0, tail
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = body[:mid].rstrip(" ·_-") + tail
        probe_artist.set_text(cand)
        if probe_artist.get_window_extent(renderer).width <= max_width_px:
            best, lo = cand, mid + 1
        else:
            hi = mid - 1
    return best


def _min_left_x0(axes: Sequence[Any], renderer: Any) -> float:
    xs: list[float] = []
    for ax in axes:
        if not ax.axison:
            continue
        if ax.yaxis.label.get_visible() and str(ax.yaxis.label.get_text() or "").strip():
            xs.append(float(ax.yaxis.label.get_window_extent(renderer).x0))
        for tk in ax.get_yticklabels():
            if tk.get_visible() and str(tk.get_text() or "").strip():
                xs.append(float(tk.get_window_extent(renderer).x0))
    return min(xs) if xs else 2.0


def _min_ytick_vertical_gap(axes: Sequence[Any], renderer: Any) -> float:
    min_gap = math.inf
    for ax in axes:
        bbs = [
            tk.get_window_extent(renderer)
            for tk in ax.get_yticklabels()
            if tk.get_visible() and str(tk.get_text() or "").strip()
        ]
        if len(bbs) < 2:
            continue
        bbs.sort(key=lambda b: float(b.y1), reverse=True)
        for prev_bb, cur_bb in zip(bbs, bbs[1:], strict=False):
            min_gap = min(min_gap, float(prev_bb.y0) - float(cur_bb.y1))
    return min_gap


def _enforce_ytick_vertical_clearance(
    ax: Any, renderer: Any, min_gap_px: float = MIN_YTICK_GAP_PX
) -> bool:
    ticks, locs = list(ax.get_yticklabels()), list(ax.get_yticks())
    items = [
        (i, float(loc), str(tk.get_text()).strip(), tk.get_window_extent(renderer))
        for i, (loc, tk) in enumerate(zip(locs, ticks, strict=False))
        if tk.get_visible() and str(tk.get_text() or "").strip()
    ]
    if len(items) < 2:
        return False
    items.sort(key=lambda it: float(it[3].y1), reverse=True)
    if all(
        (float(items[k][3].y0) - float(items[k + 1][3].y1)) >= min_gap_px
        for k in range(len(items) - 1)
    ):
        return False
    kept_idx: set[int] = set()
    kept_bbs: list[Any] = []
    for idx, _loc, _txt, bb in items:
        if all(
            max(float(bb.y0) - float(kb.y1), float(kb.y0) - float(bb.y1)) >= min_gap_px
            for kb in kept_bbs
        ):
            kept_idx.add(idx)
            kept_bbs.append(bb)
    order = sorted(kept_idx)
    fs = ticks[0].get_fontsize() if ticks else 7.8
    ax.set_yticks([locs[i] for i in order], [ticks[i].get_text() for i in order], fontsize=fs)
    return True


def _fit_legend_to_width(
    fig: Any, legend: Any, renderer: Any, max_width_px: float, *, preserve_flagged: bool = True
) -> bool:
    """Truncate overflowing legend text entries respecting real axes/canvas horizontal bounds."""
    from matplotlib.text import Text as _MplText

    if legend is None:
        return False
    bb = legend.get_window_extent(renderer)
    cw, _ = fig.canvas.get_width_height()
    # Account for asymmetric axes-anchored legends (e.g. Panel A when left_m is wide).
    parent = getattr(legend, "parent", None)
    eff_max_w = min(max_width_px, cw - 6.0)
    if parent is not None and hasattr(parent, "bbox"):
        cx = 0.5 * (float(parent.bbox.x0) + float(parent.bbox.x1))
        eff_max_w = min(eff_max_w, max(120.0, 2.0 * min(cx - 4.0, (cw - 4.0) - cx)))
    if bb.x0 >= 2.0 and bb.x1 <= cw - 2.0 and bb.width <= eff_max_w:
        return False
    texts = list(legend.get_texts())
    if not texts:
        return False
    n_cols = max(1, int(getattr(legend, "_ncols", getattr(legend, "_ncol", len(texts)))))
    cur_widths = [float(t.get_window_extent(renderer).width) for t in texts]
    max_cur_w = max(cur_widths, default=0.0)
    if max_cur_w <= 0.0:
        return False
    # Exact per-column excess including right-edge overflow on asymmetric axes
    excess = max(bb.width - eff_max_w, 2.0 * max(2.0 - bb.x0, bb.x1 - (cw - 2.0), 0.0))
    target_w = max(32.0, max_cur_w - (excess / n_cols) - 14.0)
    probe_art = _MplText(0.0, 0.0, "", fontproperties=texts[0].get_fontproperties())
    probe_art.set_figure(fig)
    changed = False
    for t in texts:
        orig = str(t.get_text())
        sfx = FLAGGED if (preserve_flagged and orig.endswith(FLAGGED)) else ""
        new_t = _truncate_text(probe_art, renderer, orig, target_w, min_prefix=4, suffix=sfx)
        if new_t != orig:
            t.set_text(new_t)
            changed = True
    return changed


def _apply_left_margin_rescue(
    fig: Any,
    left_m: float,
    warp_axes: Sequence[Any],
    warp_fs_by_ax: Sequence[float],
    *,
    header_specs: Sequence[tuple[Any, str]] = (),
    panel_a_legend: Any = None,
    panel_a_texts: Sequence[Any] = (),
    region_legends: Sequence[Any] = (),
) -> dict[str, Any]:
    """Guarantee zero horizontal clipping (x0 >= 2, x1 <= cw-2) and zero y-tick collisions."""
    from matplotlib.text import Text as _MplText

    extra_draws, truncated = 0, False
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    cw, _ = fig.canvas.get_width_height()
    max_fig_w = max(120.0, cw - 12.0)

    def _fix_overlays(renderer: Any) -> bool:
        nonlocal truncated
        changed = False
        for artist, suffix in header_specs:
            txt = str(artist.get_text() or "")
            if not txt.strip():
                continue
            bb = artist.get_window_extent(renderer)
            if bb.x0 < 2.0 or bb.x1 > cw - 2.0:
                p_art = _MplText(0.0, 0.0, "", fontproperties=artist.get_fontproperties())
                p_art.set_figure(fig)
                new_t = _truncate_text(
                    p_art, renderer, txt, max_fig_w, min_prefix=12, suffix=suffix
                )
                if new_t != txt:
                    artist.set_text(new_t)
                    truncated = changed = True
        for leg in list(fig.legends) + ([panel_a_legend] if panel_a_legend is not None else []):
            if _fit_legend_to_width(fig, leg, renderer, max_fig_w, preserve_flagged=True):
                truncated = changed = True
        for txt_art in panel_a_texts:
            txt = str(txt_art.get_text() or "")
            if not txt.strip():
                continue
            bb = txt_art.get_window_extent(renderer)
            if bb.x1 > cw - 2.0:
                avail = max(80.0, (cw - 6.0) - float(bb.x0))
                p_art = _MplText(0.0, 0.0, "", fontproperties=txt_art.get_fontproperties())
                p_art.set_figure(fig)
                # Re-wrap long hardware_why lines cleanly inside available pixel width
                wrapped_lines: list[str] = []
                for raw_ln in txt.splitlines():
                    p_art.set_text(raw_ln)
                    w_px = float(p_art.get_window_extent(renderer).width)
                    if w_px <= avail or len(raw_ln) <= 16:
                        wrapped_lines.append(raw_ln)
                    else:
                        est_cols = max(24, int(len(raw_ln) * (avail / w_px) * 0.94))
                        wrapped_lines.extend(
                            textwrap.wrap(raw_ln, width=est_cols, break_long_words=True)
                        )
                new_t = "\n".join(wrapped_lines)
                if new_t != txt:
                    txt_art.set_text(new_t)
                    changed = True
        return changed

    min_x0 = _min_left_x0(fig.axes, rnd)
    # A list, not a generator: `any()` would stop at the first axis it repaired and leave
    # the rest of the colliding axes untouched.
    step1_changed = any(
        [_enforce_ytick_vertical_clearance(ax, rnd, MIN_YTICK_GAP_PX) for ax in fig.axes]
    )
    if min_x0 < 2.0:
        new_left = min(LEFT_M_MAX, left_m + (4.0 - min_x0) / max(fig.bbox.width, 1.0))
        if new_left > left_m + 1e-4:
            left_m = new_left
            fig.subplots_adjust(left=left_m)
            step1_changed = True
    if _fix_overlays(rnd):
        step1_changed = True

    if step1_changed:
        fig.canvas.draw()
        rnd = fig.canvas.get_renderer()
        extra_draws += 1
        min_x0 = _min_left_x0(fig.axes, rnd)

    clipped_titles = [
        (ax, str(ax.get_title()))
        for ax in fig.axes
        if str(ax.get_title() or "").strip()
        and ((tbb := ax.title.get_window_extent(rnd)).x0 < 2.0 or tbb.x1 > cw - 2.0)
    ]
    overlay_clip = any(
        (bb := leg.get_window_extent(rnd)).x0 < 2.0 or bb.x1 > cw - 2.0
        for leg in list(fig.legends) + ([panel_a_legend] if panel_a_legend is not None else [])
    ) or any(
        t.get_text().strip() and t.get_window_extent(rnd).x1 > cw - 2.0 for t in panel_a_texts
    )
    min_vgap = _min_ytick_vertical_gap(fig.axes, rnd)

    if (
        min_x0 < 2.0 or clipped_titles or overlay_clip or min_vgap < MIN_YTICK_GAP_PX
    ) and extra_draws < LEFT_RESCUE_MAX_EXTRA_DRAWS:
        need_redraw = any(
            [_enforce_ytick_vertical_clearance(ax, rnd, MIN_YTICK_GAP_PX) for ax in fig.axes]
        )
        if min_x0 < 2.0 and warp_axes:
            for ax, yt_fs in zip(warp_axes, warp_fs_by_ax, strict=True):
                ax_min = _min_left_x0([ax], rnd)
                if ax_min >= 2.0:
                    continue
                ax_tks = [t for t in ax.get_yticklabels() if t.get_text()]
                if not ax_tks:
                    continue
                cur_max = max(float(t.get_window_extent(rnd).width) for t in ax_tks)
                max_tw = max(24.0, cur_max - (6.0 - ax_min))
                p_art = _MplText(0.0, 0.0, "", fontproperties=ax_tks[0].get_fontproperties())
                p_art.set_fontsize(yt_fs)
                p_art.set_figure(fig)
                cur = [t.get_text() for t in ax.get_yticklabels()]
                new = [
                    _truncate_text(
                        p_art,
                        rnd,
                        lbl,
                        max_tw,
                        min_prefix=(
                            m.end() if (m := _LABEL_PREFIX_RE.match(lbl)) else min(6, len(lbl))
                        ),
                    )
                    for lbl in cur
                ]
                if new != cur:
                    ax.set_yticklabels(new, fontsize=yt_fs)
                    truncated = need_redraw = True
        for t_ax, t_txt in clipped_titles:
            cx = 0.5 * (t_ax.bbox.x0 + t_ax.bbox.x1)
            max_w = max(80.0, 2.0 * min(cx - 3.0, (cw - 3.0) - cx))
            p_ct = _MplText(0.0, 0.0, "", fontproperties=t_ax.title.get_fontproperties())
            p_ct.set_figure(fig)
            new_ct = _truncate_text(p_ct, rnd, t_txt, max_w, min_prefix=min(16, len(t_txt)))
            if new_ct != t_txt:
                t_ax.title.set_text(new_ct)
                truncated = need_redraw = True
        if _fix_overlays(rnd):
            need_redraw = True
        if need_redraw:
            fig.canvas.draw()
            rnd = fig.canvas.get_renderer()
            extra_draws += 1
            min_x0 = _min_left_x0(fig.axes, rnd)
            min_vgap = _min_ytick_vertical_gap(fig.axes, rnd)

    return {
        "left_m": left_m,
        "right_m": RIGHT_M,
        "extra_draws": extra_draws,
        "truncated": truncated,
        "min_x0": min_x0,
        "min_ytick_gap_px": min_vgap,
        "canvas_width": float(cw),
        "header_bboxes": [
            tuple(float(v) for v in (bb.x0, bb.y0, bb.x1, bb.y1))
            for a, _ in header_specs if (bb := a.get_window_extent(rnd)) is not None
        ],
        "legend_bboxes": [
            tuple(float(v) for v in (bb.x0, bb.y0, bb.x1, bb.y1))
            for leg in fig.legends if (bb := leg.get_window_extent(rnd)) is not None
        ],
        "legend1_labels": [t.get_text() for leg in region_legends for t in leg.get_texts()],
        "warp_labels": [[t.get_text() for t in ax.get_yticklabels()] for ax in warp_axes],
    }


def _pack_balanced_legend_rows(
    handles: Sequence[Any], max_row_width_px: float, fontsize: float = 8.4
) -> list[list[Any]]:
    """Measure rendered pixel widths of legend items and DP-balance rows (zero orphans)."""
    if not handles:
        return []
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.text import Text as _MplText

    scratch = Figure(figsize=(FIG_W, 2.0), dpi=DPI)
    canvas = FigureCanvasAgg(scratch)
    canvas.draw()
    rnd = canvas.get_renderer()
    probe_txt = _MplText(0.0, 0.0, "", fontsize=fontsize)
    probe_txt.set_figure(scratch)

    widths = []
    for h in handles:
        probe_txt.set_text(str(h.get_label()))
        widths.append(min(float(probe_txt.get_window_extent(rnd).width) + 68.0, max_row_width_px))

    greedy: list[list[int]] = []
    cur: list[int] = []
    cur_w = 0.0
    for idx, w in enumerate(widths):
        if cur and cur_w + w > max_row_width_px:
            greedy.append(cur)
            cur, cur_w = [idx], w
        else:
            cur.append(idx)
            cur_w += w
    if cur:
        greedy.append(cur)
    n_rows = len(greedy)
    if n_rows <= 1:
        return [[handles[i] for i in greedy[0]]]

    n = len(widths)
    prefix = [0.0]
    for w in widths:
        prefix.append(prefix[-1] + w)
    inf = float("inf")
    dp: list[list[tuple[float, int]]] = [[(inf, -1)] * (n + 1) for _ in range(n_rows + 1)]
    dp[0][0] = (0.0, 0)
    target_w = prefix[n] / n_rows
    for r in range(1, n_rows + 1):
        for i in range(r, n + 1):
            best_c, best_j = inf, -1
            for j in range(r - 1, i):
                rw = prefix[i] - prefix[j]
                if rw > max_row_width_px + 1e-6 and (i - j) > 1:
                    continue
                if dp[r - 1][j][0] == inf:
                    continue
                cost = dp[r - 1][j][0] + (rw - target_w) ** 2
                if cost < best_c:
                    best_c, best_j = cost, j
            dp[r][i] = (best_c, best_j)
    if dp[n_rows][n][0] == inf:
        return [[handles[i] for i in row] for row in greedy]

    splits, ci = [], n
    for r in range(n_rows, 0, -1):
        pj = dp[r][ci][1]
        splits.append([handles[k] for k in range(pj, ci)])
        ci = pj
    splits.reverse()
    return splits


# --- Drawing (matplotlib imported lazily after _cache_chosen) ----------------


def _total_software_events(timeline: Timeline) -> int:
    return int(
        sum(len(a) for a in timeline.spans.values())
        + sum(len(a) for a in timeline.issues.values())
    )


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


def _format_gpu_scope(gpu_index: int, n_gpus: int) -> str:
    if n_gpus <= 1:
        return f"GPU {gpu_index}"
    if 0 <= gpu_index < n_gpus:
        return f"GPU {gpu_index} of {n_gpus}"
    return f"GPU {gpu_index} ({n_gpus} GPUs)"


def _select_legend_regions(
    panels: Sequence[Panel],
    timeline: Timeline,
    probe: ProbeSpec,
    flagged: frozenset[int],
    multi_gpu: MultiGpuOverview | None = None,
) -> tuple[tuple[int, ...], int]:
    """Return `(kept_region_indices, omitted_minor_count)` for a clean top stage legend.

    Keeps all regions when `<= LEGEND_FILTER_MIN_REGIONS` are declared. Above that, keeps
    any flagged region and any region occupying `>= LEGEND_MIN_VISIBLE_SHARE` of Panel B
    painted pixels or any displayed Panel C/D row, collapsing >=2 minor executed stages into
    a single muted summary count (and hiding unexecuted 0-event regions).
    """
    n_reg = len(probe.regions)
    if n_reg <= LEGEND_FILTER_MIN_REGIONS:
        return tuple(range(n_reg)), 0

    visible_share: dict[int, float] = {}
    share_sum: dict[int, float] = {}
    for p in panels:
        if p.kind == "sm_waterfall":
            for k, sh in p.stage_shares:
                if 0 <= k < n_reg and sh > 0.0:
                    fsh = float(sh)
                    visible_share[k] = max(visible_share.get(k, 0.0), fsh)
                    share_sum[k] = share_sum.get(k, 0.0) + fsh
            continue
        t0, t1 = float(p.span[0]), float(p.span[1])
        span_us = t1 - t0
        if span_us <= 0.0 or not len(p.bars):
            continue
        by_rk: dict[tuple[int, int], list[tuple[float, float]]] = {}
        for row_i, kind_i, s_us, e_us in zip(
            p.bars["row"].tolist(),
            p.bars["kind"].tolist(),
            p.bars["start"].tolist(),
            p.bars["end"].tolist(),
            strict=True,
        ):
            if 0 <= kind_i < n_reg:
                cs, ce = max(t0, float(s_us)), min(t1, float(e_us))
                if ce > cs:
                    by_rk.setdefault((int(row_i), int(kind_i)), []).append((cs, ce))
        for (_row_i, kind_i), ivs in by_rk.items():
            merged_dur = sum(e - s for s, e in _merged_intervals_us(ivs))
            if merged_dur > 0.0:
                row_sh = merged_dur / span_us
                visible_share[kind_i] = max(visible_share.get(kind_i, 0.0), row_sh)
                share_sum[kind_i] = share_sum.get(kind_i, 0.0) + row_sh

    executed_on_gpu: set[int] = set()
    painted_mgpu = {
        k for r in (multi_gpu.rows if multi_gpu is not None else ())
        for s0, e0, k in r.timeline_segments if 0 <= k < n_reg and e0 > s0
    }
    executed_on_gpu |= painted_mgpu
    for r in (multi_gpu.rows if multi_gpu is not None else ()):
        for k, sh in r.stage_shares:
            if 0 <= k < n_reg and sh > 0.0:
                visible_share[k] = max(visible_share.get(k, 0.0), float(sh))
                share_sum[k] = share_sum.get(k, 0.0) + float(sh)
                executed_on_gpu.add(k)
    if len(timeline.nested):
        pos_mask = timeline.nested["end"] > timeline.nested["start"]
        for ref_i in np.unique(timeline.nested["ref"][pos_mask]).tolist():
            if 0 <= ref_i < len(timeline.refs):
                ref = timeline.refs[ref_i]
                if ref.startswith("/regions/") and ref.rsplit("/", 1)[1].isdigit():
                    r_idx = int(ref.rsplit("/", 1)[1])
                    if 0 <= r_idx < n_reg:
                        executed_on_gpu.add(r_idx)

    kept = [
        i
        for i in range(n_reg)
        if i in flagged
        or i in painted_mgpu
        or (visible_share.get(i, 0.0) + _LEGEND_SHARE_EPS) >= LEGEND_MIN_VISIBLE_SHARE
    ]
    if not kept:
        executed_all = [
            i for i in range(n_reg) if share_sum.get(i, 0.0) > 0.0 or i in executed_on_gpu
        ]
        if not executed_all:
            return (), 0
        limit = LEGEND_FILTER_MIN_REGIONS
        if len(executed_all) == limit + 1:
            limit -= 1
        top = sorted(
            executed_all,
            key=lambda i: (-visible_share.get(i, 0.0), -share_sum.get(i, 0.0), i),
        )[:limit]
        kept = sorted(top)

    kept_set = set(kept)
    minor_exec = [
        i
        for i in range(n_reg)
        if i not in kept_set and (share_sum.get(i, 0.0) > 0.0 or i in executed_on_gpu)
    ]
    if len(minor_exec) == 1:
        kept = sorted([*kept, minor_exec[0]])
        minor_exec = []
    return tuple(kept), len(minor_exec)


def _draw(
    panels: list[Panel], timeline: Timeline, probe: ProbeSpec, capture: CaptureData | None,
    path: Path, notes: Sequence[str] = (), hardware: np.ndarray | None = None,
    hardware_why: str | None = None, flagged: frozenset[int] = frozenset(),
    curves: Sequence[Any] = (), device_name: str | None = None, arch: str | None = None,
    hw_freq_hz: int | None = None, n_gpus: int = 1, gpu_index: int = 0,
    diagnostic_grade: str | None = None, hardware_alignment_note: str | None = None,
    power: np.ndarray | None = None, power_block: Mapping[str, Any] | None = None,
    multi_gpu: MultiGpuOverview | None = None,
) -> dict[str, Any]:
    """Render the multi-panel overview PNG at 260 DPI."""
    _cache_chosen()
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

    panel_b = panels[0]
    plotted_hw = _prepare_hardware_curves(hardware, curves, span=panel_b.span)
    has_hw = bool(plotted_hw)
    clock_curve = _prepare_clock_strip(hardware, span=panel_b.span)
    has_clock = clock_curve is not None
    ref_arr = (
        np.asarray(hardware[CLOCK_MAX_CURVE], dtype=np.float64)
        if has_clock and hardware is not None and CLOCK_MAX_CURVE in (hardware.dtype.names or ())
        else np.zeros(0)
    )
    clock_has_ref = bool((ref_arr[np.isfinite(ref_arr)] > 0).any())
    plotted_power = _prepare_power_strip(power, span=panel_b.span)
    run_power_strip = None if plotted_power is not None else _prepare_run_power_strip(power_block)
    has_in_win_power = plotted_power is not None
    power_is_full_run = run_power_strip is not None
    has_power = has_in_win_power or power_is_full_run
    power_card = _prepare_power_card_item(plotted_power, power_block, span=panel_b.span)
    card_items = (
        plotted_hw
        + ([clock_curve] if clock_curve is not None else [])
        + ([power_card] if power_card is not None else [])
    )
    has_card = bool(card_items)
    zoom_span = next((p.zoom_span for p in panels if p.zoom_span is not None), None)
    has_async_depth = any(
        d > 0 for p in panels for s in p.async_strips for _, _, d in s.segments
    ) or any(bool(p.async_rail_spans) for p in panels)
    has_async_pins = any(bool(s.issues) for p in panels for s in p.async_strips)
    has_async_waits = any(
        len(p.bars) and bool((p.bars["kind"] == WAIT).any())
        for p in panels
        if p.kind != "sm_waterfall"
    )
    has_unobserved = any(bool(p.unobserved_rows) for p in panels if p.kind != "sm_waterfall")
    has_idle_in_window = any(bool(p.idle_in_window_rows) for p in panels if p.kind == "zoom")

    colours = _region_colours(probe.regions)
    name_counts = Counter(r.name for r in probe.regions)
    dup_names = frozenset(name for name, cnt in name_counts.items() if cnt > 1)
    kept_regs, omitted_minor = _select_legend_regions(panels, timeline, probe, flagged, multi_gpu)

    handles: list[Any] = [
        Patch(
            facecolor=colours[i], edgecolor="#9C7A4C" if probe.regions[i].waiting else "#475569",
            linewidth=0.85 if probe.regions[i].waiting else 0.40,
            label=_label(probe.regions[i], dup_names) + (FLAGGED if i in flagged else ""),
        )
        for i in kept_regs
    ]
    if omitted_minor > 0:
        pct_str = f"{LEGEND_MIN_VISIBLE_SHARE * 100.0:.1f}".rstrip("0").rstrip(".")
        handles.append(
            Line2D(
                [0], [0], linestyle="none", marker="o", markersize=3.2,
                markerfacecolor="#94A3B8", markeredgecolor="none",
                label=f"+{omitted_minor} minor (<{pct_str}%)",
            )
        )
    if has_async_waits:
        handles.append(
            Patch(facecolor="#475569", edgecolor="#1E293B", linewidth=0.45, label="async wait")
        )
    if has_async_pins:
        handles.append(
            Line2D(
                [0], [0], marker="v", color=ASYNC_PIN_COLOR, markerfacecolor=ASYNC_PIN_COLOR,
                markeredgecolor="#FFFFFF", markeredgewidth=0.5, markersize=6.5, linewidth=0.8,
                label="Async Issue",
            )
        )
    if has_async_depth:
        handles.append(
            Patch(facecolor="#5B5FE8", edgecolor="#312E81", linewidth=0.5, label="async in-flight")
        )
    if has_unobserved:
        handles.append(
            Patch(facecolor=UNOBSERVED_BG, edgecolor="#CBD5E1", linewidth=0.55, label="unobserved")
        )
    if has_idle_in_window:
        handles.append(
            Line2D(
                [0], [0], color="#CBD5E1", linestyle=(0, (3, 3)),
                linewidth=1.2, label="idle in window",
            )
        )
    if not handles:
        handles.append(Patch(facecolor="#CBD5E1", edgecolor="#475569", label="CTA active"))

    fig_w = FIG_W
    leg1_rows = _pack_balanced_legend_rows(handles, (fig_w - 0.8) * DPI, fontsize=8.8)
    n_hw = len(plotted_hw)
    n_hw_cols = (min(n_hw, 5) if n_hw <= 5 else min(n_hw, 3)) if has_hw else 1
    n_hw_rows = math.ceil(n_hw / n_hw_cols) if has_hw else 0

    warp_panels = [p for p in panels if p.kind != "sm_waterfall"]
    est_ticks = [
        lbl
        for p in warp_panels
        for lbl in _select_warp_yticks(
            p.rows, p.row_roles, n_slots=p.n_slots, slot_size=p.slot_size
        )[1]
    ]
    left_m = _estimate_left_margin(max((len(lbl) for lbl in est_ticks), default=8))
    right_m = min(RIGHT_M, 0.855) if multi_gpu is not None else RIGHT_M

    # Pre-wrap software-only header lines so long hardware_why never clips right
    sw_only_lines: list[str] = []
    if not has_hw:
        avail_chars = max(55, int((right_m - left_m) * fig_w * 9.5))
        for raw_line in header(capture, list(notes), hardware_why):
            sw_only_lines.extend(
                textwrap.wrap(raw_line, width=avail_chars, break_long_words=True) or [raw_line]
            )

    header_in = 0.80 + (0.22 * len(notes) + 0.06 if (has_hw and notes) else 0.0)
    header_in += 0.27 * len(leg1_rows) + 0.14
    header_in += (0.24 * n_hw_rows + 0.56) if has_hw else 0.20

    base_a_h = 1.95 if has_hw else max(0.72, 0.34 + 0.23 * len(sw_only_lines))
    a_ratios = (
        [base_a_h]
        + ([CLOCK_STRIP_H_IN] if has_clock else [])
        + ([POWER_STRIP_H_IN] if has_in_win_power else [])
    )
    panel_heights: list[float] = [sum(a_ratios)]
    if power_is_full_run:
        panel_heights.append(POWER_STRIP_H_IN + 0.18)
    if multi_gpu is not None:
        n_g = len(multi_gpu.rows)
        panel_heights.append(
            max(1.55, min(3.20, 0.24 * n_g + 0.65)) if n_g <= 16
            else max(2.25, min(4.30, 0.044 * n_g + 1.15))
        )
    for p in panels:
        if p.kind == "sm_waterfall":
            base_h = max(2.05, min(4.85, 0.025 * len(p.rows) + 1.10))
            n_sub = (
                p.raster.shape[0]
                if p.raster is not None and p.raster.ndim >= 2
                else max(1, len(p.rows))
            )
            n_lanes = max(1, n_sub // max(len(p.rows), 1))
            min_sub_h = (n_sub * 2.95 / DPI + 0.52) if n_lanes > 1 else 0.0
            panel_heights.append(max(base_h, min(15.5, min_sub_h)))
        else:
            n_r = max(1, len(p.rows))
            if p.folded:
                panel_heights.append(max(1.75, min(3.75, 0.30 * n_r + 0.62)))
            else:
                panel_heights.append(max(1.90, min(4.10, 0.21 * n_r + 0.68)))

    gap_in = 0.62
    card_h_in = (0.76 if len(card_items) <= 4 else 1.02) if has_card else 0.0
    footer_in = (0.58 + card_h_in + 0.16) if has_card else 0.54
    fig_h = header_in + sum(panel_heights) + gap_in * max(0, len(panel_heights) - 1) + footer_in

    figure = Figure(figsize=(fig_w, fig_h), dpi=DPI, facecolor="white")
    FigureCanvasAgg(figure)
    gs = GridSpec(len(panel_heights), 1, figure=figure, height_ratios=panel_heights)
    figure.subplots_adjust(
        left=left_m, right=right_m, top=1.0 - header_in / fig_h,
        bottom=footer_in / fig_h, hspace=gap_in / max(sum(panel_heights) / len(panel_heights), 0.5),
    )

    ax_clock, ax_power = None, None
    if len(a_ratios) > 1:
        a_gs = gs[0].subgridspec(len(a_ratios), 1, height_ratios=a_ratios, hspace=0.22)
        ax_a = figure.add_subplot(a_gs[0])
        cur = 1
        if has_clock:
            ax_clock = figure.add_subplot(a_gs[cur], sharex=ax_a)
            cur += 1
        if has_in_win_power:
            ax_power = figure.add_subplot(a_gs[cur], sharex=ax_a)
    else:
        ax_a = figure.add_subplot(gs[0])
    next_row = 1
    if power_is_full_run:
        ax_power = figure.add_subplot(gs[next_row])
        next_row += 1
    ax_gpus = figure.add_subplot(gs[next_row]) if multi_gpu is not None else None
    panel_start = next_row + (1 if multi_gpu is not None else 0)
    panel_axes: list[tuple[Any, Any | None, Panel]] = []
    for idx, p in enumerate(panels, start=panel_start):
        if p.kind == "sm_waterfall":
            hm_ratio = max(1.4, panel_heights[idx] - 0.38)
            sub_gs = gs[idx].subgridspec(2, 1, height_ratios=[0.30, hm_ratio], hspace=0.06)
            conc_ax = figure.add_subplot(sub_gs[0])
            hm_ax = figure.add_subplot(sub_gs[1], sharex=conc_ax)
            panel_axes.append((hm_ax, conc_ax, p))
        else:
            panel_axes.append((figure.add_subplot(gs[idx]), None, p))

    # --- Top Main Title, Subtitle, Notes & Balanced Legends ---
    dur_us = panel_b.span[1] - panel_b.span[0]
    n_sms_disp, wpc = len(panel_b.rows), timeline.warps_per_cta
    dev_part = f" ({device_name})" if device_name else ""
    gpu_part = f" · {n_gpus} GPUs" if n_gpus > 1 else ""
    main_suffix = f" — {_format_duration_us(dur_us)} · {n_sms_disp} Physical SMs{gpu_part}"
    main_title = f"{probe.kernel}{dev_part}{main_suffix}"

    sub_parts = (
        ([arch] if arch else [])
        + ([_format_gpu_scope(gpu_index, n_gpus)] if n_gpus > 1 else [])
        + [
            f"{n_sms_disp} SMs × {wpc} warps/CTA",
            f"{_total_software_events(timeline):,} software events",
        ]
    )
    panel_c = next((p for p in panels if p.kind == "warps"), None)
    if panel_c is not None and not panel_c.folded and panel_c.unobserved_rows and panel_c.rows:
        probed_w = len(panel_c.rows) - len(panel_c.unobserved_rows)
        sub_parts.append(f"{probed_w}/{len(panel_c.rows)} warps probed")
    if hw_freq_hz and hw_freq_hz > 0:
        sub_parts.append(f"{hw_freq_hz / 1000:.0f} kHz HW metrics")
    if diagnostic_grade is not None and str(diagnostic_grade).strip().upper() == "F":
        sub_parts.append("low probe granularity (F)")
    subtitle = " · ".join(sub_parts)

    header_specs: list[tuple[Any, str]] = []
    cursor_in = 0.22
    title_art = figure.text(
        0.5, 1.0 - cursor_in / fig_h, main_title, ha="center", va="top",
        fontsize=14.5, fontweight="bold", color="#0F172A",
    )
    header_specs.append((title_art, main_suffix))
    cursor_in += 0.32
    sub_art = figure.text(
        0.5, 1.0 - cursor_in / fig_h, subtitle, ha="center", va="top", fontsize=9.5, color="#475569"
    )
    header_specs.append((sub_art, ""))
    cursor_in += 0.24

    if has_hw and notes:
        for note in notes:
            n_art = figure.text(
                0.5, 1.0 - cursor_in / fig_h, f"note: {note}", ha="center", va="top",
                fontsize=8.4, style="italic", color="#92400E",
            )
            header_specs.append((n_art, ""))
            cursor_in += 0.22
        cursor_in += 0.04

    region_legends: list[Any] = []
    for row_handles in leg1_rows:
        leg_row = figure.legend(
            handles=row_handles, loc="upper center", bbox_to_anchor=(0.5, 1.0 - cursor_in / fig_h),
            ncol=len(row_handles), frameon=False, fontsize=8.8,
            handlelength=1.4, handletextpad=0.45, columnspacing=1.15,
        )
        region_legends.append(leg_row)
        cursor_in += 0.27
    cursor_in += 0.08

    # --- Panel A ---
    panel_a_texts: list[Any] = []
    shared_span = (
        (min(float(panel_b.span[0]), float(multi_gpu.span_us[0])),
         max(float(panel_b.span[1]), float(multi_gpu.span_us[1])))
        if multi_gpu is not None else panel_b.span
    )
    if has_hw:
        _draw_curves(
            ax_a, plotted_hw, panel_b.span, zoom_span=zoom_span, n_cols=n_hw_cols,
            xlim_span=shared_span,
        )
    else:
        ax_a.axis("off")
        step_y = 0.86 / max(len(sw_only_lines), 1)
        for i, line in enumerate(sw_only_lines):
            panel_a_texts.append(ax_a.text(
                0.0, 0.94 - i * step_y, line, va="top", ha="left",
                fontsize=9.0 if i == 0 else 8.3, color="#334155",
                style="italic" if i > 0 else "normal", transform=ax_a.transAxes,
            ))
    if ax_clock is not None and clock_curve is not None:
        if has_hw:
            ax_a.tick_params(labelbottom=False)
        _draw_clock_strip(
            ax_clock, clock_curve, panel_b.span, zoom_span=zoom_span, has_ref=clock_has_ref,
            xlim_span=shared_span,
        )
    if ax_power is not None and plotted_power is not None:
        if ax_clock is not None:
            ax_clock.tick_params(labelbottom=False)
        elif has_hw:
            ax_a.tick_params(labelbottom=False)
        _draw_power_strip(
            ax_power, plotted_power, panel_b.span, zoom_span=zoom_span,
            limit_kind=str((power_block or {}).get("limit_kind") or ""), xlim_span=shared_span,
        )
    elif ax_power is not None and run_power_strip is not None:
        _draw_run_power_strip(ax_power, run_power_strip, dur_us, gpu_index=gpu_index)
    if multi_gpu is not None and ax_gpus is not None:
        _draw_multi_gpu_panel(ax_gpus, multi_gpu, probe, colours, shared_span, zoom_span=zoom_span)

    # --- Panels B, C, D ---
    plot_w_px = _estimate_plot_width_px(left_m, right_m=right_m)
    warp_axes: list[Any] = []
    warp_fs_by_ax: list[float] = []
    for ax, conc_ax, p in panel_axes:
        p_d = _shift_panel_for_multi_gpu(p, multi_gpu.shown_gpu) if multi_gpu is not None else p
        if p_d.kind == "sm_waterfall":
            _draw_panel_b(ax, p_d, conc_ax=conc_ax, xlim_span=shared_span)
        else:
            yt_fs = _choose_ytick_fontsize(len(p_d.rows))
            _draw_warp_panel(
                ax, p_d, probe, colours, is_zoom=(p_d.kind == "zoom"), yt_fs=yt_fs,
                plot_w_px=plot_w_px, xlim_span=None if p_d.kind == "zoom" else shared_span,
            )
            warp_axes.append(ax)
            warp_fs_by_ax.append(yt_fs)

    # --- Bottom Hardware Summary Card ---
    hw_card_texts: list[str] = []
    if has_card:
        hw_card_texts = _draw_hw_summary_card(
            figure, FancyBboxPatch, Rectangle, card_items, dur_us, fig_w, fig_h, card_h_in,
            n_gpus=n_gpus, gpu_index=gpu_index, hw_freq_hz=hw_freq_hz,
            hardware_alignment_note=hardware_alignment_note,
        )

    panel_a_leg = ax_a.get_legend() if has_hw else None
    rescue = _apply_left_margin_rescue(
        figure, left_m, warp_axes, warp_fs_by_ax,
        header_specs=header_specs, panel_a_legend=panel_a_leg,
        panel_a_texts=panel_a_texts, region_legends=region_legends,
    )
    rnd = figure.canvas.get_renderer()
    if has_hw and panel_a_leg is not None:
        leg_bb = panel_a_leg.get_window_extent(rnd)
        rescue["panel_a_legend_y0"] = float(leg_bb.y0)
        rescue["panel_a_axes_y1"] = float(ax_a.bbox.y1)
        rescue["panel_a_legend_labels"] = [t.get_text() for t in panel_a_leg.get_texts()]
        rescue["panel_a_legend_bbox"] = tuple(
            float(v) for v in (leg_bb.x0, leg_bb.y0, leg_bb.x1, leg_bb.y1)
        )
    rescue.update({
        "panel_a_text_bboxes": [
            tuple(float(v) for v in (bb.x0, bb.y0, bb.x1, bb.y1))
            for t in panel_a_texts if (bb := t.get_window_extent(rnd)) is not None
        ],
        "hw_card_drawn": has_card,
        "multi_gpu_drawn": multi_gpu is not None,
        "hw_card_texts": hw_card_texts,
        "hw_curves": [c.name for c in plotted_hw],
        "clock_drawn": has_clock,
        "power_drawn": has_power,
        "power_scope": (
            "kernel_window" if has_in_win_power else ("full_run" if power_is_full_run else None)
        ),
        "power_samples": (
            int(len(plotted_power[1])) if plotted_power is not None
            else (int(run_power_strip[5]) if run_power_strip is not None else 0)
        ),
        "power_plot_points": (
            int(len(plotted_power[1])) if plotted_power is not None
            else (int(len(run_power_strip[1])) if run_power_strip is not None else 0)
        ),
        "power_shares_hw_xlim": (
            bool(ax_power.get_shared_x_axes().joined(ax_power, ax_a))
            if ax_power is not None else False
        ),
        "power_ylim": (
            tuple(float(v) for v in ax_power.get_ylim()) if ax_power is not None else None
        ),
        "panel_a_ylim": tuple(float(v) for v in ax_a.get_ylim()) if has_hw else None,
        "power_patches": len(ax_power.patches) if ax_power is not None else 0,
        "main_title": str(title_art.get_text()),
        "subtitle": str(sub_art.get_text()),
        "legend1_rows": len(leg1_rows),
    })

    figure.savefig(path, dpi=DPI)
    return rescue


def _draw_curves(
    ax: Any, plotted: Sequence[PlottedCurve], span: tuple[float, float],
    zoom_span: tuple[float, float] | None = None, n_cols: int = 4,
    xlim_span: tuple[float, float] | None = None,
) -> None:
    peak_max = 100.0
    for c in plotted:
        ax.plot(
            c.times_us, c.values, color=c.color, linestyle=c.linestyle,
            linewidth=c.linewidth, label=c.label, zorder=3,
        )
        peak_max = max(peak_max, c.peak)
    ax.axhline(100.0, color="#94A3B8", linestyle=":", linewidth=0.75, alpha=0.85, zorder=1)
    if span[1] > span[0]:
        ax.axvline(span[1], color="#64748B", linestyle="--", linewidth=0.8, alpha=0.75, zorder=2)
    y_top = max(108.0, peak_max * 1.08)
    if zoom_span is not None:
        _draw_zoom_box(ax, zoom_span[0], zoom_span[1], -4.0, y_top + 4.0, lw=1.50, fill=True)
    ax.set_xlim(*_eff_xlim(span, xlim_span))
    ax.set_ylim(-4.0, y_top)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="both", labelsize=8.4, colors="#334155")
    ax.set_ylabel("Utilization (%)", fontsize=9.1, fontweight="bold", color="#1E293B")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.55, alpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")

    eff_cols = max(1, min(len(plotted), n_cols))
    n_rows = math.ceil(len(plotted) / eff_cols)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False,
        fontsize=8.5 if eff_cols >= 5 else 8.7, ncols=eff_cols,
        handlelength=1.8 if eff_cols >= 5 else 2.0, columnspacing=1.15 if eff_cols >= 5 else 1.4,
    )
    ax.set_title(
        "(A) Aligned Hardware Utilization Curves", loc="center", fontsize=10.5,
        fontweight="bold", color="#0F172A", pad=14 + 15 * n_rows,
    )


def _nice_sm_tick_step(n_rows: int) -> int:
    if n_rows <= 10:
        return 1
    raw = n_rows / 10.0
    for step in (2, 4, 8, 16, 20, 25, 32, 40, 50, 100):
        if step >= raw:
            return step
    return max(1, int(math.ceil(raw / 50.0) * 50))


def _shift_panel_for_multi_gpu(panel: Panel, shown_gpu: str) -> Panel:
    title = panel.title
    if title.startswith("(B) "):
        head, sep, tail = title[4:].partition(" — ")
        tag = f"(GPU {shown_gpu})"
        title = f"(C) {head} {tag}{sep}{tail}" if sep else f"(C) {head} {tag}"
    elif title.startswith(("(C) ", "(D) ")):
        title = ("(D) " if title[1] == "C" else "(E) ") + title[4:]
    xl = panel.x_label.replace("Panel (D)", "Panel (E)").replace(
        "raw events in D", "raw events in E"
    )
    return replace(panel, title=title, x_label=xl)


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
        f"(B) All {n_rows} GPUs — Multi-GPU Timeline (skew {mg.skew_ratio:.2f}×"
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
    cues.append(f"★ G{mg.shown_gpu} unfolded in (C)")
    ax.text(1.0, 1.03, " · ".join(cues), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.5, color="#475569")


def _draw_panel_b(
    ax: Any, panel: Panel, conc_ax: Any | None = None,
    xlim_span: tuple[float, float] | None = None,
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
            cue = "Hue = stage · 1 CTA/SM max"
        elif top_tick <= PANEL_B_MAX_SUBLANES:
            cue = f"Hue = stage · {top_tick} stacked CTA lanes/SM"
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


def _aggregate_dense_row_bars(
    row_bars: np.ndarray, *, n_bins: int = PANEL_C_DENSE_BINS, gap_tol: float = 0.0
) -> list[tuple[float, float, int]]:
    """Coalesce an ultra-dense single warp row into clean innermost-dominant macro runs.

    Hard-segments the flattened self-time intervals by `gap_tol` first so short or isolated
    bursts separated by visible gaps are never blurred or swallowed across empty space.
    """
    if not len(row_bars) or n_bins <= 0:
        return []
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
        return []

    t0, t1 = inner[0][0], max(e for _, e, _ in inner)
    span = t1 - t0
    if span <= 0.0:
        return []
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

    kern = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
    runs: list[tuple[float, float, int]] = []

    for seg in segments:
        seg_s = seg[0][0]
        seg_e = max(e for _, e, _ in seg)
        seg_span = seg_e - seg_s
        if seg_span <= 0.0:
            continue
        seg_bins = int(round(seg_span / target_bin_w))
        is_sparse = len(seg) < 8 or seg_bins < len(kern)
        if not is_sparse and gap_tol > 0.0:
            seg_p25 = float(np.percentile([e - s for s, e, _ in seg], 25))
            is_sparse = seg_p25 >= 2.5 * gap_tol
        if is_sparse:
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


def _format_binned_row_ranges(row_ids: Sequence[int], row_labels: Sequence[str]) -> str:
    """Format dense-binned row indices into compact ranges like `W08–W11` or `W04–W05, W08–W11`."""
    parsed: list[tuple[str | None, int | None, str]] = []
    for r in sorted(set(row_ids)):
        lbl = row_labels[r] if 0 <= r < len(row_labels) else f"row {r}"
        m = _WARP_TOKEN_RE.match(lbl)
        if m:
            parsed.append((m.group(1), int(m.group(3)), m.group(2)))
        else:
            parsed.append((None, None, lbl.split("·", 1)[0].strip() or f"row {r}"))

    ranges: list[str] = []
    i = 0
    while i < len(parsed):
        slot_s, w_s, tok_s = parsed[i]
        j = i
        if w_s is not None:
            while (
                j + 1 < len(parsed)
                and parsed[j + 1][0] == slot_s
                and parsed[j + 1][1] is not None
                and parsed[j + 1][1] == parsed[j][1] + 1
            ):
                j += 1
        tok_e = parsed[j][2]
        if slot_s is None:
            prefix = ""
        elif slot_s.startswith("Slot "):
            prefix = f"S{slot_s.split()[1]} "
        else:
            prefix = f"{slot_s} "
        ranges.append(f"{prefix}{tok_s}" if i == j else f"{prefix}{tok_s}–{tok_e}")
        i = j + 1
    if len(ranges) > 4:
        return f"{len(parsed)} dense warps"
    return ", ".join(ranges)


def _draw_warp_panel(
    ax: Any, panel: Panel, probe: ProbeSpec, colours: list[tuple[float, float, float]],
    *, is_zoom: bool, yt_fs: float, plot_w_px: float,
    xlim_span: tuple[float, float] | None = None,
) -> None:
    """Shared renderer for Panel C (unfolded warps or folded CTA/lane tracks) and Panel D."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle

    n_rows = len(panel.rows)
    strip_by_row = {s.row: s for s in panel.async_strips}
    rail_rows_all = {r for r, _, _ in panel.async_rail_spans}
    bars = panel.bars
    main_bar_rows_draw = set(bars["row"][bars["kind"] >= 0].tolist()) if len(bars) else set()
    x0_ax, x1_ax = panel.span
    x_span = max(x1_ax - x0_ax, 1e-9)
    eff_xlim = _eff_xlim(panel.span, xlim_span)
    disp_span = max(eff_xlim[1] - eff_xlim[0], 1e-9)
    px_per_us = plot_w_px / disp_span

    def _has_sub_strip(row_id: int) -> bool:
        st = strip_by_row.get(row_id)
        if st is not None:
            return not st.pure_async
        return row_id in rail_rows_all and row_id in main_bar_rows_draw

    # 0a. Pale grey backdrop strictly for unobserved warp rows (explicit idle stays white);
    #     Panel D probed-but-idle-in-window rows stay pure white with a subtle dashed centerline.
    if panel.unobserved_rows and x1_ax > x0_ax:
        for r in sorted(panel.unobserved_rows):
            ax.add_patch(Rectangle(
                (x0_ax, r - 0.46), x1_ax - x0_ax, 0.92,
                facecolor=UNOBSERVED_BG, edgecolor="none", zorder=0.3,
            ))
    if is_zoom and panel.idle_in_window_rows and x1_ax > x0_ax:
        for r in sorted(panel.idle_in_window_rows):
            ax.plot(
                [x0_ax, x1_ax], [r, r], color="#CBD5E1",
                linestyle=(0, (3, 3)), linewidth=0.85, zorder=0.8,
            )

    # 0b. Subtle gridlines & slot dividers (or CTA envelopes on folded Panel C)
    if n_rows <= 32:
        for r in range(n_rows):
            ax.axhline(r + 0.5, color="#F1F5F9", linewidth=0.45, zorder=0.5)
    if not panel.folded and panel.n_slots >= 2 and panel.slot_size > 0:
        for slot_idx in range(1, panel.n_slots):
            ax.axhline(
                slot_idx * panel.slot_size - 0.5, color="#94A3B8", linewidth=0.95, zorder=1.2
            )
    if panel.folded and panel.cta_envelopes:
        for row_r, _cid, c_s, c_e in panel.cta_envelopes:
            a_c, b_c = max(x0_ax, c_s), min(x1_ax, c_e)
            if b_c > a_c:
                has_s = _has_sub_strip(row_r)
                eh, ey = (0.46, row_r - 0.17) if has_s else (0.74, float(row_r))
                ax.broken_barh(
                    [(a_c, b_c - a_c)], (ey - eh / 2.0, eh),
                    facecolors="#F1F5F9", edgecolors="none", linewidth=0.0, zorder=1.1,
                )

    # 1. Main region bars (zero `///` hatching) + async WAIT sub-bars
    row_tot_dur: dict[int, float] = {}
    dense_rows: set[int] = set()
    if not is_zoom and not panel.folded and len(bars):
        pos_b = bars[bars["kind"] >= 0]
        for r_i, d_i in zip(
            pos_b["row"].tolist(), (pos_b["end"] - pos_b["start"]).tolist(), strict=True
        ):
            row_tot_dur[r_i] = row_tot_dur.get(r_i, 0.0) + max(0.0, d_i)
        if panel.zoom_span is not None and len(pos_b):
            gap_tol = 1.5 / max(px_per_us, 1e-6)
            for row_id in np.unique(pos_b["row"]).tolist():
                sub_r = pos_b[pos_b["row"] == row_id]
                if len(sub_r) < PANEL_C_DENSE_MIN_BARS:
                    continue
                durs_r = np.maximum(0.0, sub_r["end"] - sub_r["start"])
                widths_r = durs_r * px_per_us
                med_px = float(np.median(widths_r))
                tot_w = float(widths_r.sum())
                wide_thresh = 2.0 * PANEL_C_DENSE_MAX_MED_PX
                wide_share = (
                    float(widths_r[widths_r >= wide_thresh].sum()) / tot_w
                    if tot_w > 0.0
                    else 0.0
                )
                if med_px >= PANEL_C_DENSE_MAX_MED_PX or wide_share > 0.5:
                    continue
                runs = _aggregate_dense_row_bars(sub_r, n_bins=PANEL_C_DENSE_BINS, gap_tol=gap_tol)
                if not runs:
                    continue
                dense_rows.add(row_id)
                has_s = _has_sub_strip(row_id)
                h, yc = (0.42, row_id - 0.18) if has_s else (0.72, float(row_id))
                yrange = (yc - h / 2.0, h)
                by_kind: dict[int, list[tuple[float, float]]] = {}
                for a_r, c_r, k_r in runs:
                    by_kind.setdefault(k_r, []).append((a_r, c_r - a_r))
                for k_r, segs_k in by_kind.items():
                    ax.broken_barh(
                        segs_k, yrange, facecolors=colours[k_r],
                        edgecolors="none", linewidth=0.0, zorder=2.0,
                    )
                    if probe.regions[k_r].waiting and h >= 0.30 and n_rows <= 24:
                        wide_segs = [(s, d) for s, d in segs_k if d * px_per_us >= 4.0]
                        if wide_segs:
                            ax.broken_barh(
                                wide_segs, (yc + h / 2.0 - 0.06, 0.06),
                                facecolors="#A87E45", edgecolors="none", linewidth=0.0, zorder=2.05,
                            )

    if len(bars):
        # Pre-index sorted level-0 bar starts per row so sliver/sparse widening never overwrites a
        # subsequent stage on the same row or pulls off-window events into view.
        nonwait_starts_by_row: dict[int, np.ndarray] = {}
        any_starts_by_row: dict[int, np.ndarray] = {}
        if not panel.folded:
            lvl0_pos = bars[(bars["level"] == 0) & (bars["kind"] >= 0)]
            if len(lvl0_pos):
                for r_all in np.unique(lvl0_pos["row"]).tolist():
                    any_starts_by_row[int(r_all)] = np.sort(
                        lvl0_pos["start"][lvl0_pos["row"] == r_all]
                    )
                nw_mask = np.array(
                    [not bool(probe.regions[int(k)].waiting) for k in lvl0_pos["kind"].tolist()],
                    dtype=bool,
                )
                lvl0_nw = lvl0_pos[nw_mask]
                for r_nw in np.unique(lvl0_nw["row"]).tolist():
                    s_nw = lvl0_nw["start"][lvl0_nw["row"] == r_nw]
                    nonwait_starts_by_row[int(r_nw)] = np.sort(s_nw)

        def _row_cap_ends(
            row_i: int, ends_arr: np.ndarray, *, nonwait_only: bool
        ) -> np.ndarray:
            src_map = nonwait_starts_by_row if nonwait_only else any_starts_by_row
            s_sorted = src_map.get(row_i)
            if s_sorted is None or not len(s_sorted):
                return np.full(len(ends_arr), x1_ax, dtype=np.float64)
            nxt_idx = np.searchsorted(s_sorted, ends_arr, side="left")
            nxt_pos = np.minimum(nxt_idx, len(s_sorted) - 1)
            nxt_cap = np.where(nxt_idx < len(s_sorted), s_sorted[nxt_pos], x1_ax)
            return np.minimum(x1_ax, np.maximum(ends_arr, nxt_cap))

        for level in np.unique(bars["level"]):
            for kind in np.unique(bars["kind"][(bars["level"] == level) & (bars["kind"] >= 0)]):
                these = bars[(bars["level"] == level) & (bars["kind"] == kind)]
                is_wait = bool(probe.regions[kind].waiting)
                z_base = 2.0 + 0.1 * int(level) + (0.0 if is_wait else 0.015)
                edge_col = "#9C7A4C" if is_wait else "#334155"
                for row_id in np.unique(these["row"]).tolist():
                    if row_id in dense_rows:
                        continue
                    sub = these[these["row"] == row_id]
                    has_s = _has_sub_strip(row_id)
                    if panel.folded:
                        h, yc = (0.42, row_id - 0.16) if has_s else (0.64, float(row_id))
                    elif has_s:
                        h, yc = max(0.16, 0.42 - 0.08 * int(level)), row_id - 0.18
                    else:
                        h, yc = max(0.24, 0.72 - 0.14 * int(level)), float(row_id)
                    starts, ends = sub["start"], sub["end"]
                    durs = ends - starts
                    yrange = (yc - h / 2.0, h)
                    vis = (durs > 0.0) & (starts < x1_ax) & (ends > x0_ax)
                    n_vis = max(1, int(vis.sum()))
                    pitch_px = plot_w_px / n_vis
                    min_sliver = (
                        (not panel.folded)
                        and int(level) == 0
                        and (not is_wait)
                        and pitch_px >= 4.0
                    )
                    if min_sliver and vis.any():
                        cap_nw = _row_cap_ends(int(row_id), ends, nonwait_only=True)
                        min_us = 1.35 / max(px_per_us, 1e-6)
                        eff_ends = np.where(
                            vis, np.maximum(ends, np.minimum(starts + min_us, cap_nw)), ends
                        )
                        eff_durs = eff_ends - starts
                    else:
                        eff_durs = durs
                    if is_zoom:
                        wide = (eff_durs * px_per_us) >= 6.0
                        if wide.any():
                            ax.broken_barh(
                                list(zip(starts[wide], eff_durs[wide], strict=True)), yrange,
                                facecolors=colours[kind], edgecolors=edge_col,
                                linewidth=0.45 if is_wait else 0.35, zorder=z_base,
                            )
                        if (~wide).any():
                            ax.broken_barh(
                                list(zip(starts[~wide], eff_durs[~wide], strict=True)), yrange,
                                facecolors=colours[kind], edgecolors="none",
                                linewidth=0.0, zorder=z_base,
                            )
                    else:
                        sparse = (
                            not panel.folded
                            and int(level) == 0
                            and row_tot_dur.get(row_id, x_span) < 0.01 * x_span
                        )
                        if sparse and vis.any():
                            cap_any = _row_cap_ends(int(row_id), ends, nonwait_only=False)
                            sp_us = 3.2 / max(px_per_us, 1e-6)
                            cur_ends = starts + eff_durs
                            sp_ends = np.where(
                                vis,
                                np.maximum(cur_ends, np.minimum(starts + sp_us, cap_any)),
                                cur_ends,
                            )
                            draw_durs = sp_ends - starts
                        else:
                            draw_durs = eff_durs
                        ax.broken_barh(
                            list(zip(starts, draw_durs, strict=True)), yrange,
                            facecolors=colours[kind],
                            edgecolors=edge_col if sparse else "none",
                            linewidth=0.55 if sparse else 0.0, zorder=z_base,
                        )
                    if is_wait and h >= 0.30 and (is_zoom or n_rows <= 24):
                        wide_w = (durs * px_per_us) >= 4.0
                        if wide_w.any():
                            ax.broken_barh(
                                list(zip(starts[wide_w], durs[wide_w], strict=True)),
                                (yc + h / 2.0 - 0.06, 0.06), facecolors="#A87E45",
                                edgecolors="none", linewidth=0.0, zorder=z_base + 0.05,
                            )

        # 1a. Crisp per-tile anti-fusion white dividers on unfolded rows (Panel C & Panel D)
        if not panel.folded and x1_ax > x0_ax:
            top_bars = bars[(bars["level"] == 0) & (bars["kind"] >= 0)]
            t_sep_wide: list[list[tuple[float, float]]] = []
            t_sep_med: list[list[tuple[float, float]]] = []
            t_sep_compact: list[list[tuple[float, float]]] = []
            for row_id in np.unique(top_bars["row"]).tolist() if len(top_bars) else ():
                if row_id in dense_rows:
                    continue
                sub_t = top_bars[top_bars["row"] == row_id]
                if len(sub_t) < 2:
                    continue
                ord_t = np.argsort(sub_t["start"], kind="mergesort")
                s_arr = sub_t["start"][ord_t].tolist()
                e_arr = sub_t["end"][ord_t].tolist()
                k_arr = sub_t["kind"][ord_t].tolist()
                clipped = [
                    (max(x0_ax, s), min(x1_ax, e), k)
                    for s, e, k in zip(s_arr, e_arr, k_arr, strict=True)
                    if min(x1_ax, e) > max(x0_ax, s)
                    and (
                        (min(x1_ax, e) - max(x0_ax, s)) * px_per_us >= 1.2
                        or not bool(probe.regions[int(k)].waiting)
                    )
                ]
                if len(clipped) < 2:
                    continue
                has_s = _has_sub_strip(row_id)
                h, yc = (0.42, row_id - 0.18) if has_s else (0.72, float(row_id))
                y_lo, y_hi = yc - h / 2.0, yc + h / 2.0
                last_x = -math.inf
                for (ps, pe, pk), (ns, ne, nk) in zip(clipped, clipped[1:], strict=False):
                    gap_px = (ns - pe) * px_per_us
                    if not (-1e-6 <= gap_px < 2.2):
                        continue
                    if pk != nk and not is_zoom:
                        continue
                    local_px = min(pe - ps, ne - ns) * px_per_us
                    if local_px < 3.4:
                        continue
                    x_cut = min(max(0.5 * (pe + ns), x0_ax), x1_ax)
                    if local_px >= 12.0:
                        min_gap, bkt = 6.0, t_sep_wide
                    elif local_px >= 5.5:
                        min_gap, bkt = 4.2, t_sep_med
                    else:
                        min_gap, bkt = 3.4, t_sep_compact
                    if (x_cut - last_x) * px_per_us >= min_gap:
                        bkt.append([(x_cut, y_lo), (x_cut, y_hi)])
                        last_x = x_cut
            if t_sep_wide:
                ax.add_collection(LineCollection(
                    t_sep_wide, colors="#FFFFFF",
                    linewidths=1.55 if is_zoom else 1.35, zorder=2.085,
                ))
            if t_sep_med:
                ax.add_collection(LineCollection(
                    t_sep_med, colors="#FFFFFF",
                    linewidths=1.05 if is_zoom else 0.90, zorder=2.085,
                ))
            if t_sep_compact:
                ax.add_collection(LineCollection(
                    t_sep_compact, colors="#FFFFFF",
                    linewidths=0.65, alpha=0.88, zorder=2.085,
                ))

        waits = bars[bars["kind"] == WAIT]
        if len(waits):
            for row_id in np.unique(waits["row"]).tolist():
                sub = waits[waits["row"] == row_id]
                has_s = _has_sub_strip(row_id)
                if panel.folded:
                    wh, wy = (0.42, row_id - 0.16) if has_s else (0.64, float(row_id))
                elif has_s:
                    wh, wy = 0.42, row_id - 0.18
                else:
                    wh, wy = 0.72, float(row_id)
                ax.broken_barh(
                    list(zip(sub["start"], sub["end"] - sub["start"], strict=True)),
                    (wy - wh / 2.0, wh), facecolors="#475569", edgecolors="none",
                    linewidth=0.0, zorder=3.0,
                )

    # 1b. Foreground CTA capsule outlines & anti-fusion wave separators on folded Panel C
    if panel.folded and panel.cta_envelopes:
        by_row_env: dict[int, list[tuple[float, float]]] = {}
        capsule_segs_by_row: dict[int, list[tuple[float, float]]] = {}
        for row_r, _cid, c_s, c_e in panel.cta_envelopes:
            a_c, b_c = max(x0_ax, c_s), min(x1_ax, c_e)
            if b_c <= a_c:
                continue
            by_row_env.setdefault(row_r, []).append((a_c, b_c))
            if (b_c - a_c) * px_per_us >= 6.0:
                capsule_segs_by_row.setdefault(row_r, []).append((a_c, b_c - a_c))

        for row_r, segs_r in capsule_segs_by_row.items():
            has_s = _has_sub_strip(row_r)
            eh, ey = (0.46, row_r - 0.17) if has_s else (0.74, float(row_r))
            ax.broken_barh(
                segs_r, (ey - eh / 2.0, eh),
                facecolors="none", edgecolors="#334155", linewidth=0.68, zorder=3.55,
            )

        sep_wide: list[list[tuple[float, float]]] = []
        sep_narrow: list[list[tuple[float, float]]] = []
        sep_dense: list[list[tuple[float, float]]] = []
        for row_r, env_list in by_row_env.items():
            if len(env_list) < 2:
                continue
            env_list.sort(key=lambda iv: (iv[0], iv[1]))
            has_s = _has_sub_strip(row_r)
            eh, ey = (0.46, row_r - 0.17) if has_s else (0.74, float(row_r))
            y_lo, y_hi = ey - eh / 2.0 - 0.02, ey + eh / 2.0 + (0.005 if has_s else 0.02)
            last_x = -math.inf
            for (prev_s, prev_e), (next_s, next_e) in zip(env_list, env_list[1:], strict=False):
                if (next_s - prev_e) * px_per_us >= 6.0:
                    continue
                x_cut = min(max(0.5 * (prev_e + next_s), x0_ax), x1_ax)
                local_px = min(prev_e - prev_s, next_e - next_s) * px_per_us
                if local_px >= 10.0:
                    min_gap_px, bucket = 6.0, sep_wide
                elif local_px >= 4.5:
                    min_gap_px, bucket = 4.0, sep_narrow
                else:
                    min_gap_px, bucket = 3.0, sep_dense
                if (x_cut - last_x) * px_per_us >= min_gap_px:
                    bucket.append([(x_cut, y_lo), (x_cut, y_hi)])
                    last_x = x_cut
        if sep_wide:
            ax.add_collection(LineCollection(
                sep_wide, colors="#FFFFFF", linewidths=2.0, zorder=3.65,
            ))
            ax.add_collection(LineCollection(
                sep_wide, colors="#0F172A", linewidths=0.95, zorder=3.75,
            ))
        if sep_narrow:
            ax.add_collection(LineCollection(
                sep_narrow, colors="#FFFFFF", linewidths=1.1, zorder=3.65,
            ))
            ax.add_collection(LineCollection(
                sep_narrow, colors="#0F172A", linewidths=0.65, zorder=3.75,
            ))
        if sep_dense:
            ax.add_collection(LineCollection(
                sep_dense, colors="#0F172A", linewidths=0.50, alpha=0.75, zorder=3.75,
            ))

    # 2. Lower async depth strip + adaptive LOD indigo ▼ issue pins
    pin_stems, pin_x, pin_y, tick_segs = [], [], [], []
    min_pin_gap = disp_span * ((10.5 if is_zoom else 26.0) / max(plot_w_px, 400.0))
    min_tick_gap = disp_span * (3.0 / max(plot_w_px, 400.0))

    if panel.async_rail_spans and x1_ax > x0_ax:
        rail_by_row: dict[int, list[tuple[float, float]]] = {}
        for r, s0, s1 in panel.async_rail_spans:
            a, b = max(x0_ax, s0), min(x1_ax, s1)
            if b > a:
                rail_by_row.setdefault(r, []).append((a, b - a))
        for r, spans_r in rail_by_row.items():
            st = strip_by_row.get(r)
            pure_r = st.pure_async if st is not None else r not in main_bar_rows_draw
            y_top_r, y_bot_r = (r - 0.36, r + 0.36) if pure_r else (r + 0.07, r + 0.39)
            ax.broken_barh(
                spans_r, (y_top_r, y_bot_r - y_top_r),
                facecolors=ASYNC_RAIL_BG, edgecolors=ASYNC_RAIL_EDGE, lw=0.35, zorder=1.5,
            )

    for strip in panel.async_strips:
        r = strip.row
        y_top, y_bot = (r - 0.36, r + 0.36) if strip.pure_async else (r + 0.07, r + 0.39)
        sub_h = y_bot - y_top
        if any(d > 0 for _, _, d in strip.segments):
            by_col: dict[str, list[tuple[float, float]]] = {}
            for s0, s1, d in strip.segments:
                a, b = max(x0_ax, s0), min(x1_ax, s1)
                if b <= a or d <= 0:
                    continue
                col = _depth_color(d)
                by_col.setdefault(col, []).append((a, b - a))
                if is_zoom and (b - a) * px_per_us >= (18.0 + (7.0 if d >= 10 else 0.0)):
                    rr, gg, bb = _hex_to_rgb_u8(col)
                    t_col = (
                        "#FFFFFF" if (0.299 * rr + 0.587 * gg + 0.114 * bb) < 145.0 else "#0F172A"
                    )
                    ax.text(
                        0.5 * (a + b), 0.5 * (y_top + y_bot), str(d), ha="center", va="center",
                        fontsize=7.5 if strip.pure_async else 6.5, fontweight="bold",
                        color=t_col, zorder=4.8, clip_on=True,
                    )
            for col, spans in by_col.items():
                ax.broken_barh(spans, (y_top, sub_h), facecolors=col, linewidth=0.0, zorder=2.5)

        ts_all = strip.issues
        if ts_all:
            gaps = sorted(ts_all[i] - ts_all[i - 1] for i in range(1, len(ts_all)))
            med_gap = gaps[len(gaps) // 2] if gaps else x_span
            dense = (len(ts_all) > (120 if is_zoom else 40)) or (med_gap < min_pin_gap)
            stem_top = y_top if strip.pure_async else (y_top - 0.04)
            marker_y = y_top + (0.02 if strip.pure_async else -0.02)
            last_pin_t, last_tick_t, placed = -math.inf, -math.inf, 0
            cap = 120 if is_zoom else 45
            for idx_t, tv in enumerate(ts_all):
                is_head = idx_t == 0 or (tv - ts_all[idx_t - 1]) > max(2.2 * med_gap, min_pin_gap)
                can_pin = (tv - last_pin_t) >= min_pin_gap * 0.92
                if placed < cap and can_pin and ((not dense) or is_zoom or is_head):
                    pin_stems.append([(tv, stem_top), (tv, y_bot)])
                    pin_x.append(tv)
                    pin_y.append(marker_y)
                    last_pin_t = last_tick_t = tv
                    placed += 1
                elif (tv - last_tick_t) >= min_tick_gap:
                    tick_segs.append([(tv, y_top), (tv, y_top + sub_h * 0.48)])
                    last_tick_t = tv

    if tick_segs:
        ax.add_collection(LineCollection(
            tick_segs, colors=ASYNC_PIN_COLOR, linewidths=0.45, alpha=0.60, zorder=3.8
        ))
    if pin_stems:
        ax.add_collection(LineCollection(
            pin_stems, colors=ASYNC_PIN_COLOR, linewidths=0.70, alpha=0.88, zorder=4.2
        ))
        ax.scatter(
            pin_x, pin_y, marker="v", s=28 if is_zoom else 18, color=ASYNC_PIN_COLOR,
            edgecolors="#FFFFFF", linewidths=0.45, zorder=4.5, clip_on=True,
        )

    # 3. Kernel-end hairline & bold halo zoom highlight box (slot-focused when folded!)
    if not is_zoom and panel.span[1] > panel.span[0]:
        ax.axvline(
            panel.span[1], color="#64748B", linestyle="--", linewidth=0.8, alpha=0.75, zorder=3
        )
    if not is_zoom and panel.zoom_span is not None and n_rows > 0:
        z0, z1 = panel.zoom_span
        sel_env = next(
            ((sp, cs, ce) for sp, cid, cs, ce in panel.cta_envelopes if cid == panel.zoom_cta),
            None,
        )
        if panel.folded and sel_env is not None:
            sel_slot, sel_cs, sel_ce = sel_env
            for zv in (z0, z1):
                ax.axvline(
                    zv, color=ZOOM_ACCENT, linestyle="--", linewidth=0.9, alpha=0.55, zorder=4.5
                )
            box_s, box_e = max(z0, sel_cs), min(z1, sel_ce)
            if box_e > box_s:
                _draw_zoom_box(ax, box_s, box_e, sel_slot - 0.44, 0.88, lw=1.85, fill=True)
        elif not panel.folded and panel.n_slots >= 2 and panel.slot_size > 0 and sel_env:
            sel_slot, sel_cs, sel_ce = sel_env
            for zv in (z0, z1):
                ax.axvline(zv, color=ZOOM_ACCENT, ls="--", lw=0.85, alpha=0.45, zorder=4.5)
            box_s, box_e = max(z0, sel_cs), min(z1, sel_ce)
            if box_e > box_s:
                _draw_zoom_box(
                    ax, box_s, box_e, sel_slot * panel.slot_size - 0.46, panel.slot_size - 0.08,
                    lw=1.75, fill=False,
                )
        else:
            _draw_zoom_box(ax, z0, z1, -0.5, n_rows, lw=1.55, fill=False)

    ax.set_ylim(max(n_rows, 1) - 0.5, -0.5)
    t_locs, t_lbls = _select_warp_yticks(
        panel.rows, panel.row_roles, n_slots=panel.n_slots, slot_size=panel.slot_size
    )
    if t_locs:
        ax.set_yticks(t_locs, t_lbls, fontsize=yt_fs)
    else:
        ax.set_yticks([])
    ax.set_xlim(*eff_xlim)
    ax.tick_params(axis="x", labelsize=8.3, colors="#334155")
    ax.tick_params(axis="y", colors="#334155")
    ax.set_ylabel(panel.y_label, fontsize=9.1, fontweight="bold", color="#1E293B")
    x_label_text = panel.x_label
    if not is_zoom and not panel.folded and dense_rows:
        binned_rng = _format_binned_row_ranges(sorted(dense_rows), panel.rows)
        binned_note = f"binned dominant stage on {binned_rng} (raw events in D)"
        x_label_text = f"{x_label_text} · {binned_note}" if x_label_text else binned_note
    ax.set_xlabel(x_label_text, fontsize=8.8, fontweight="bold", color="#1E293B")
    for s in ("top", "right"):
        ax.spines[s].set_color("#E2E8F0")
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#94A3B8")
    ax.set_title(
        panel.title, loc="center", fontsize=10.4, fontweight="bold",
        color=ZOOM_ACCENT if is_zoom else "#0F172A", pad=6,
    )


def _draw_hw_summary_card(
    fig: Any, fancy_box_cls: Any, rect_cls: Any, plotted: Sequence[PlottedCurve], dur_us: float,
    fig_w: float, fig_h: float, card_h_in: float, *, n_gpus: int = 1, gpu_index: int = 0,
    hw_freq_hz: int | None = None, hardware_alignment_note: str | None = None,
) -> list[str]:
    """Unified bottom Hardware Summary Card with grid alignment & per-slot truncation."""
    from matplotlib.text import Text as _MplText

    box_x0, box_x1 = 0.03, 0.97
    box_y0, box_h = 0.16 / fig_h, max(0.032, card_h_in / fig_h)
    fig.patches.append(fancy_box_cls(
        (box_x0, box_y0), box_x1 - box_x0, box_h,
        boxstyle="round,pad=0.004,rounding_size=0.006", transform=fig.transFigure,
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.1, zorder=10,
    ))

    n_items = len(plotted)
    if n_items <= 4:
        rows_items, row_ys, y_meta = [list(plotted)], [box_y0 + 0.67 * box_h], box_y0 + 0.25 * box_h
        sw_h_frac, fs_m = 0.26, (9.8 if n_items <= 3 else 9.0)
    else:
        split = math.ceil(n_items / 2)
        rows_items = [list(plotted[:split]), list(plotted[split:])]
        row_ys, y_meta = [box_y0 + 0.78 * box_h, box_y0 + 0.48 * box_h], box_y0 + 0.18 * box_h
        sw_h_frac, fs_m = 0.19, 9.0

    sw_w = 0.0095
    sw_h = min(box_h * sw_h_frac, (sw_w * fig_w) / fig_h)
    inner_x0, inner_w = box_x0 + 0.016, (box_x1 - 0.016) - (box_x0 + 0.016)
    slot_w = inner_w / max(1, max(len(r) for r in rows_items))
    slot_budget_px = max(80.0, (slot_w - sw_w - 0.016) * fig_w * DPI)

    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    probe_art = _MplText(0.0, 0.0, "", fontsize=fs_m, fontweight="bold")
    probe_art.set_figure(fig)

    drawn_texts: list[str] = []
    for row_items, y_pos in zip(rows_items, row_ys, strict=True):
        for idx, item in enumerate(row_items):
            ix = inner_x0 + idx * slot_w
            fig.patches.append(rect_cls(
                (ix, y_pos - 0.5 * sw_h), sw_w, sw_h, transform=fig.transFigure,
                facecolor=item.color, edgecolor="#1E293B", linewidth=0.55, zorder=11,
            ))
            is_tensor = "tensor" in item.name.lower()
            if item.name.endswith(("_mhz", "_w")):
                stats_sfx = item.label
            elif is_tensor and item.peak == 0.0:
                stats_sfx = ": 0.0% (no activity)"
            elif is_tensor and item.peak < 0.05:
                stats_sfx = ": peak <0.05%, mean <0.05%"
            else:
                stats_sfx = f": peak {item.peak:.1f}%, mean {item.mean:.1f}%"
            txt = _truncate_text(
                probe_art, rnd, f"{item.short}{stats_sfx}", slot_budget_px,
                min_prefix=4, suffix=stats_sfx,
            )
            drawn_texts.append(txt)
            fig.text(
                ix + sw_w + 0.0055, y_pos, txt, ha="left", va="center",
                fontsize=fs_m, fontweight="bold", color="#0F172A", zorder=11,
            )

    max_samples = max((c.sample_count for c in plotted), default=0)
    gpu_scope = _format_gpu_scope(gpu_index, n_gpus)
    meta_parts = [f"Hardware Summary (0–{_format_duration_us(dur_us)})", gpu_scope]
    if max_samples > 0:
        meta_parts.append(f"{max_samples:,} samples")
    if hw_freq_hz and hw_freq_hz > 0:
        meta_parts.append(f"{hw_freq_hz / 1000:.0f} kHz")
    align_note = str(hardware_alignment_note).strip() if hardware_alignment_note else ""
    if align_note:
        meta_parts.append(align_note)
    meta_probe = _MplText(0.0, 0.0, "", fontsize=8.3)
    meta_probe.set_figure(fig)
    meta_budget_px = max(120.0, inner_w * fig_w * DPI)
    meta_line = _truncate_text(
        meta_probe, rnd, " · ".join(meta_parts), meta_budget_px, min_prefix=12
    )
    drawn_texts.append(meta_line)
    fig.text(
        inner_x0, y_meta, meta_line, ha="left", va="center",
        fontsize=8.3, color="#475569", zorder=11,
    )
    return drawn_texts
