"""The overview figure (Spec 4.1 item 7).

Responsible for: one static publication-grade multi-panel picture combining
aligned hardware utilization curves (Panel A), an all-SM color stage waterfall
(Panel B), a representative SM all-warp view with role labels, async depth
strips and per-warp statistics (Panel C), and a deterministic micro-zoom view
when the full-duration timeline is dense (Panel D), plus a bottom hardware
summary card.
Not responsible for: choosing which SM and CTA to enlarge (the package) or
defining hardware vendor details (passed in via duck-typed metadata).

Without hardware data the figure shows the software timeline only and says
why. A curve is never synthesised.

Two steps: `layout` turns the timeline into panels of bars, raster bitmaps,
async strips, rows and ticks (plain data, tested without drawing); `write`
draws them at 200 DPI.
"""

import bisect
import colorsys
import heapq
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.export import Selection, cta_spans, warp_roles_of
from weaveprof.formats import paths
from weaveprof.formats.probe import ProbeSpec
from weaveprof.model import RATE_OTHERS, CaptureData, Timeline

# One rectangle: its row, its time span (us), what it is (a region's index in
# probe.json, or WAIT for a wait on an async operation) and how deep it is nested.
BAR = np.dtype(
    [("row", "<i8"), ("start", "<f8"), ("end", "<f8"), ("kind", "<i8"), ("level", "<i8")]
)
WAIT = -1
TICK = np.dtype([("row", "<i8"), ("time", "<f8")])  # an issue: on the row of the warp

DPI = 200
WHY_CHARS = 160  # of the reason there are no curves, on the picture
FLAGGED = " *"  # on the legend label of a region the spill flags name

PANEL_B_IMG_W = 2400
PANEL_B_SHORT_WAIT_MIN_PX = 0.45
PANEL_B_CTA_BG_RGB = (226, 232, 240)  # pale slate CTA footprint under software stages

LEFT_M_MIN = 0.114
LEFT_M_INIT_MAX = 0.215
LEFT_M_MAX = 0.35
LEFT_RESCUE_MAX_EXTRA_DRAWS = 2

ZOOM_TRIGGER_DELTA_PX = 28.0
ZOOM_CANVAS_PX = 2400.0
ZOOM_CAP_ITERS = 32
ZOOM_SINGLE_CTA_CAP_THRESHOLD = 48
ZOOM_MAGENTA = "#D81B60"
ZOOM_FILL = "#FCE4EC"

ASYNC_PIN_COLOR = "#047857"
ASYNC_RAIL_BG = "#F1F5F9"
ASYNC_RAIL_EDGE = "#CBD5E1"
# 5-stop depth legend bins: d=0, d=1-2, d=3-4, d=5-6, d=7+
ASYNC_DEPTH_STOPS: tuple[tuple[str, str], ...] = (
    ("d=0", ASYNC_RAIL_BG),
    ("d=1-2", "#D9F99D"),
    ("d=3-4", "#5EEAD4"),
    ("d=5-6", "#10B981"),
    ("d=7+", "#047857"),
)

# High-contrast semantic palette families (all verified non-grey, mutually disjoint).
_SEMANTIC_SHADES: dict[str, tuple[str, ...]] = {
    "compute": (
        "#1565C0",
        "#1E88E5",
        "#0D47A1",
        "#283593",
        "#0277BD",
        "#3F51B5",
        "#01579B",
        "#29B6F6",
    ),
    "load": ("#2E7D32", "#43A047", "#1B5E20", "#558B2F", "#689F38", "#33691E"),
    "epilogue": ("#FB8C00", "#FFA726", "#F57C00", "#FFB74D", "#EF6C00"),
    "store": ("#D84315", "#E64A19", "#BF360C", "#FF7043", "#C62828"),
    "wait": ("#F5A623", "#FFA800", "#E68A00", "#FBC02D", "#D97706", "#F59E0B"),
    "barrier": ("#546E7A", "#607D8B", "#455A64", "#4A6FA5", "#3E5C76"),
    "comm": ("#8E24AA", "#AB47BC", "#7B1FA2", "#6A1B9A", "#9C27B0", "#7E57C2"),
    "dispatch": ("#00838F", "#00ACC1", "#00695C", "#00897B", "#26A69A", "#0097A7"),
    "reduce": ("#C2185B", "#D81B60", "#AD1457", "#E91E63", "#EC407A"),
}

# Fallback high-contrast non-grey pool ensuring 40+ unique colors with zero neutral greys.
_FALLBACK_HEX: tuple[str, ...] = (
    "#1565C0",
    "#2E7D32",
    "#FB8C00",
    "#D84315",
    "#8E24AA",
    "#00838F",
    "#C2185B",
    "#F5A623",
    "#3F51B5",
    "#43A047",
    "#00ACC1",
    "#E64A19",
    "#7B1FA2",
    "#1E88E5",
    "#558B2F",
    "#AD1457",
    "#0277BD",
    "#F57C00",
    "#6A1B9A",
    "#00695C",
    "#C62828",
    "#283593",
    "#689F38",
    "#00897B",
    "#D97706",
    "#9C27B0",
    "#29B6F6",
    "#BF360C",
    "#1B5E20",
    "#EC407A",
    "#01579B",
    "#EF6C00",
    "#7E57C2",
    "#26A69A",
    "#FBC02D",
    "#0D47A1",
    "#33691E",
    "#FF7043",
    "#546E7A",
    "#8D6E63",
    "#AFB42B",
    "#5C6BC0",
    "#0097A7",
    "#E91E63",
)

_FAMILY_DRAW_PRIORITY: dict[str | None, int] = {
    "barrier": 1,
    "load": 2,
    "dispatch": 3,
    None: 4,
    "compute": 5,
    "reduce": 6,
    "wait": 7,
    "comm": 7,
    "epilogue": 8,
    "store": 8,
}

_LABEL_PREFIX_RE = re.compile(r"^(?:Slot\s+\d+\s*·\s*)?W\d+(?:\s*·\s*)")


def _cache_chosen() -> None:
    """Point the drawing library's font cache into the engine's own directory.

    Called before every import of it in this module, because it has to run before the
    FIRST one in the process and which of them that is depends on what gets drawn.
    """
    os.environ.setdefault("MPLCONFIGDIR", str(paths.drawing_cache()))


@dataclass(frozen=True)
class AsyncStrip:
    """Per-row async in-flight depth segments and deduplicated issue timestamps (us)."""

    row: int
    segments: tuple[tuple[float, float, int], ...]  # (start_us, end_us, depth)
    issues: tuple[float, ...]  # deduplicated issue times (us)
    avg_depth: float
    max_depth: int
    op_count: int
    pure_async: bool


@dataclass(frozen=True)
class PlottedCurve:
    """One prepared hardware curve for Panel A and the bottom Hardware Summary Card."""

    name: str
    label: str
    short: str
    color: str
    linestyle: str
    linewidth: float
    times_us: np.ndarray
    values: np.ndarray
    peak: float
    mean: float


@dataclass(frozen=True)
class Panel:
    """One software panel of the figure: what to draw, not how."""

    title: str
    rows: tuple[str, ...]  # row labels, top to bottom
    bars: np.ndarray  # of BAR
    ticks: np.ndarray  # of TICK
    span: tuple[float, float]  # the time axis, us
    kind: str = "warps"  # "sm_waterfall" | "warps" | "zoom"
    raster: np.ndarray | None = None  # (H, W, 3) uint8 RGB bitmap for Panel B
    raster_extent: tuple[float, float, float, float] | None = None
    async_strips: tuple[AsyncStrip, ...] = ()
    right_stats: tuple[str, ...] = ()
    y_label: str = ""
    x_label: str = ""
    zoom_span: tuple[float, float] | None = None
    zoom_cta: int | None = None
    zoom_reason: str | None = None


def write(
    timelines: Sequence[Timeline],
    probe: ProbeSpec,
    capture: CaptureData | None,
    shown: Selection,
    path: Path,
    sm_count: int | None = None,
    hardware: np.ndarray | None = None,
    hardware_why: str | None = None,
    flags: Sequence[Mapping[str, Any]] = (),
    curves: Sequence[Any] = (),
    device_name: str | None = None,
    arch: str | None = None,
    hw_freq_hz: int | None = None,
    n_gpus: int = 1,
    zoom_window: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Write overview.png at 200 DPI and return lightweight zoom metadata.

    `sm_count` is the GPU's number of SMs, so that SMs that ran no CTA show too.
    `hardware` is the first GPU's samples on the records' axis (`decode.align_hardware`).
    `curves` carries optional display metadata (`name`, `label`, `short`) read by duck
    typing so no device or vendor knowledge enters this layer.

    Returns `{"zoom_cta": int, "zoom_reason": str | None}` when Panel D was rendered,
    or `{}` when Panel D was omitted.
    """
    if not timelines:
        raise ValueError("figure.write requires at least one Timeline")
    timeline = timelines[0]
    panels = layout(timeline, probe, shown, sm_count, zoom_window=zoom_window)
    lines = notes(timeline) + flag_notes(flags)
    eff_freq = hw_freq_hz
    if eff_freq is None and capture is not None:
        hw_obj = getattr(capture, "hardware", None)
        eff_freq = getattr(hw_obj, "frequency_hz", None) if hw_obj is not None else None
    eff_gpus = max(int(n_gpus), len(timelines))
    _draw(
        panels,
        timeline,
        probe,
        capture,
        path,
        lines,
        hardware,
        hardware_why,
        _flagged(flags),
        curves=curves,
        device_name=device_name,
        arch=arch,
        hw_freq_hz=eff_freq,
        n_gpus=eff_gpus,
    )
    zoom_panel = next((p for p in panels if p.kind == "zoom" and p.zoom_cta is not None), None)
    if zoom_panel is not None:
        return {"zoom_cta": int(zoom_panel.zoom_cta), "zoom_reason": zoom_panel.zoom_reason}
    return {}


def header(capture: CaptureData | None, notes: list[str], why: str | None = None) -> list[str]:
    """The lines above the panels when no hardware curves are plotted.

    Distinguishes between hardware curves not collected in this run and curves
    collected but not aligned to this GPU's records, using `CaptureData.hardware`.
    """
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
    full = int((w["lost"] > 0).sum())
    if full:
        found.append(
            f"{full} warps filled their records and lost {int(w['lost'].sum())}: what is drawn "
            "ends where each one filled, so the window and the regions are lower bounds"
        )
    if "rate_from" in (w.dtype.names or ()):
        unsure = int((w["rate_from"] >= RATE_OTHERS).sum())  # and RATE_NONE
        if unsure:
            found.append(
                f"{unsure} warps have no measured ns per cycle: their times are unreliable"
            )
    return found


def flag_notes(flags: Sequence[Mapping[str, Any]]) -> list[str]:
    """What the picture says about the register-spill flags, in one line or none."""
    if not flags:
        return []
    named = sorted({flag["declaration"] for flag in flags if flag.get("declaration")})
    stages = "stage" if len(named) == 1 else "stages"
    where = f"{len(named)} {stages} marked {FLAGGED.strip()}" if named else "none in a stage"
    return [
        f"register spills: {where}; the instrumented build reads or writes the stack "
        "more often there than the original. Marked, not blocked - the numbers are in "
        "summary.json's flags"
    ]


def _flagged(flags: Sequence[Mapping[str, Any]]) -> frozenset[int]:
    """The indices of the regions the flags name, for the legend."""
    found = set()
    for flag in flags:
        declaration = flag.get("declaration") or ""
        index = declaration.removeprefix("probe.json:/regions/")
        if declaration.startswith("probe.json:/regions/") and index.isdigit():
            found.add(int(index))
    return frozenset(found)


# --- Color palette -----------------------------------------------------------


def _hex_to_rgb_u8(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _hex_to_rgb_f(hex_color: str) -> tuple[float, float, float]:
    r, g, b = _hex_to_rgb_u8(hex_color)
    return (r / 255.0, g / 255.0, b / 255.0)


def _rgb_f_to_hex(rgb: tuple[float, float, float]) -> str:
    r = max(0, min(255, round(rgb[0] * 255)))
    g = max(0, min(255, round(rgb[1] * 255)))
    b = max(0, min(255, round(rgb[2] * 255)))
    return f"#{r:02X}{g:02X}{b:02X}"


def _synth_non_grey_hex(index: int) -> str:
    """Deterministic golden-ratio HSV color with high saturation (never neutral grey)."""
    hue = (index * 0.6180339887498949 + 0.13) % 1.0
    sat = 0.68 + 0.14 * ((index % 3) / 2.0)
    val = 0.72 + 0.14 * ((index // 3) % 2)
    return _rgb_f_to_hex(colorsys.hsv_to_rgb(hue, sat, val))


def _region_family(region: Any) -> str | None:
    """Classify a region into a semantic color family by name/role/waiting."""
    name = str(getattr(region, "name", "")).lower()
    role = str(getattr(region, "role", "") or "").lower()
    waiting = bool(getattr(region, "waiting", False))
    if any(tok in name for tok in ("barrier", "sync", "fence")):
        return "barrier"
    if waiting:
        return "wait"
    if any(tok in name for tok in ("dispatch", "scatter", "sched", "route")):
        return "dispatch"
    if any(
        tok in name
        for tok in (
            "comm",
            "pull",
            "push",
            "allreduce",
            "allgather",
            "p2p",
            "link",
            "send",
            "recv",
            "exchange",
        )
    ):
        return "comm"
    if any(tok in name for tok in ("reduce", "combine", "softmax")):
        return "reduce"
    if any(tok in name for tok in ("store", "write", "drain", "output")):
        return "store"
    if any(tok in name for tok in ("epilogue", "quant", "swiglu", "act", "scale", "post")):
        return "epilogue"
    if any(tok in name for tok in ("load", "fetch", "copy", "prefetch", "dma")):
        return "load"
    if any(
        tok in name
        for tok in ("gemm", "mma", "matmul", "compute", "math", "attn", "attention", "conv", "mlp")
    ):
        return "compute"
    if any(tok in name for tok in ("wait", "poll", "idle")):
        return "wait"
    # Fall back to role hints when region name is generic
    if any(tok in role for tok in ("load", "producer", "dma")):
        return "load"
    if any(tok in role for tok in ("math", "compute", "consumer")):
        return "compute"
    if any(tok in role for tok in ("dispatch", "sched")):
        return "dispatch"
    if any(tok in role for tok in ("epilogue", "store")):
        return "epilogue"
    return None


def _region_hex_colours(regions: Sequence[Any]) -> list[str]:
    """Assign each region a distinct high-contrast non-grey hex color by semantic family."""
    used: set[str] = set()
    chosen: list[str] = []
    synth_idx = 0
    for region in regions:
        family = _region_family(region)
        picked: str | None = None
        if family is not None:
            for candidate in _SEMANTIC_SHADES[family]:
                if candidate not in used:
                    picked = candidate
                    break
        if picked is None:
            for candidate in _FALLBACK_HEX:
                if candidate not in used:
                    picked = candidate
                    break
        while picked is None or picked in used:
            picked = _synth_non_grey_hex(synth_idx)
            synth_idx += 1
        used.add(picked)
        chosen.append(picked)
    return chosen


def _colours(n: int) -> list[tuple[float, float, float]]:
    """Return `n` distinct high-contrast non-grey RGB tuples in `[0, 1]`."""
    used: set[str] = set()
    out: list[tuple[float, float, float]] = []
    synth_idx = 0
    for i in range(n):
        if i < len(_FALLBACK_HEX) and _FALLBACK_HEX[i] not in used:
            hex_c = _FALLBACK_HEX[i]
        else:
            hex_c = _synth_non_grey_hex(synth_idx)
            synth_idx += 1
            while hex_c in used:
                hex_c = _synth_non_grey_hex(synth_idx)
                synth_idx += 1
        used.add(hex_c)
        out.append(_hex_to_rgb_f(hex_c))
    return out


def _region_colours(regions: Sequence[Any]) -> list[tuple[float, float, float]]:
    return [_hex_to_rgb_f(h) for h in _region_hex_colours(regions)]


def _depth_color(depth: int) -> str:
    if depth <= 0:
        return ASYNC_RAIL_BG
    if depth <= 2:
        return "#D9F99D"
    if depth <= 4:
        return "#5EEAD4"
    if depth <= 6:
        return "#10B981"
    return "#047857"


# --- Panel A: hardware curve preparation -------------------------------------


def _pretty_curve_name(name: str) -> tuple[str, str]:
    low = name.lower()
    if "tensor" in low:
        return "Compute — Tensor Active %", "Compute"
    if "memory" in low or "dram" in low or "bw" in low:
        return "Memory Bandwidth (R+W) %", "Memory BW"
    if "link_tx" in low:
        return "Interconnect TX (Egress) %", "Link TX"
    if "link_rx" in low:
        return "Interconnect RX (Ingress) %", "Link RX"
    if "sm_issue" in low:
        return "SM Issue Throughput %", "SM Issue"
    if "sm_active" in low:
        return "Active SMs %", "Active SMs"
    pretty = name.replace("_pct", " %").replace("_", " ").strip().title()
    short = pretty.replace(" %", "")
    return pretty, short


def _curve_style(name: str, fallback_idx: int) -> tuple[str, str, float, int]:
    """Return `(hex_color, linestyle, linewidth, sort_order)` for a hardware curve."""
    low = name.lower()
    if "tensor" in low or "compute" in low or "mma" in low:
        return "#1565C0", "-", 1.9, 0
    if "memory" in low or "dram" in low or "bw" in low:
        return "#E65100", "-", 1.6, 1
    if "link_tx" in low:
        return "#00897B", "--", 1.55, 2
    if "link_rx" in low:
        return "#2E7D32", "-.", 1.55, 3
    if "sm_issue" in low:
        return "#00897B", "-", 1.5, 4
    if "sm_active" in low:
        return "#37474F", "--", 1.35, 5
    col = _FALLBACK_HEX[fallback_idx % len(_FALLBACK_HEX)]
    return col, "-", 1.4, 10 + fallback_idx


def _prepare_hardware_curves(
    samples: np.ndarray | None, curves: Sequence[Any] = ()
) -> list[PlottedCurve]:
    """Select, style and summarize hardware curves for Panel A and the bottom card.

    Automatically hides `link_tx_pct` / `link_rx_pct` when near-zero (`max < 0.5%`)
    so flat zero lines do not clutter single-device timelines.
    """
    if samples is None or not len(samples):
        return []
    meta: dict[str, tuple[str | None, str | None]] = {}
    for c in curves:
        cname = getattr(c, "name", None)
        if cname:
            meta[str(cname)] = (getattr(c, "label", None), getattr(c, "short", None))

    names = [n for n in (samples.dtype.names or ()) if n != "time"]
    times_us = np.asarray(samples["time"], dtype=np.float64) / 1e3
    prepared: list[tuple[int, PlottedCurve]] = []
    for idx, name in enumerate(names):
        vals = np.asarray(samples[name], dtype=np.float64)
        valid = vals[~np.isnan(vals)]
        if not len(valid):
            continue
        peak = float(np.max(valid))
        mean = float(np.mean(valid))
        low = name.lower()
        if ("link_tx" in low or "link_rx" in low) and peak < 0.5:
            continue
        default_label, default_short = _pretty_curve_name(name)
        meta_label, meta_short = meta.get(name, (None, None))
        label = str(meta_label) if meta_label else default_label
        short = str(meta_short) if meta_short else default_short
        color, ls, lw, order = _curve_style(name, idx)
        prepared.append(
            (
                order,
                PlottedCurve(
                    name=name,
                    label=label,
                    short=short,
                    color=color,
                    linestyle=ls,
                    linewidth=lw,
                    times_us=times_us,
                    values=vals,
                    peak=peak,
                    mean=mean,
                ),
            )
        )
    prepared.sort(key=lambda item: item[0])
    return [item[1] for item in prepared]


# --- Layout (pure data, testable without matplotlib) -------------------------


def layout(
    timeline: Timeline,
    probe: ProbeSpec,
    shown: Selection,
    sm_count: int | None = None,
    zoom_window: tuple[float, float] | None = None,
) -> list[Panel]:
    """Build software panels: Panel B (all-SM color waterfall), Panel C (representative
    SM all-warp view), and Panel D (deterministic micro-zoom when the timeline is dense
    enough that `delta_px < 28.0` or an explicit `zoom_window` is requested)."""
    ctas = cta_spans(timeline)
    window = (0.0, float(ctas["end"].max()) / 1e3 if len(ctas) else 0.0)
    region_hex = _region_hex_colours(probe.regions)

    rep_sm = shown.sms[0] if shown.sms else None
    rep_cta = shown.ctas[0] if shown.ctas else None
    zoom_info: tuple[int, tuple[float, float], str] | None = None
    if rep_sm is not None:
        zoom_info = _pick_micro_zoom_window(
            timeline, probe, ctas, rep_sm, rep_cta, window, zoom_window=zoom_window
        )
    elif rep_cta is not None and zoom_window is not None and zoom_window[1] > zoom_window[0]:
        zoom_info = (rep_cta, (float(zoom_window[0]), float(zoom_window[1])), "explicit window")

    zoom_span = zoom_info[1] if zoom_info is not None else None
    panels = [_every_sm(timeline, probe, ctas, window, sm_count, region_hex, zoom_span=zoom_span)]
    if rep_sm is not None:
        panels.append(_one_sm(timeline, probe, ctas, rep_sm, window, zoom_span=zoom_span))
    if zoom_info is not None:
        z_cta, z_span, z_reason = zoom_info
        z_sm = rep_sm
        if z_sm is None:
            match = ctas[ctas["cta"] == z_cta]
            z_sm = int(match["sm"][0]) if len(match) else 0
        panels.append(_one_cta_zoom(timeline, probe, ctas, z_sm, z_cta, z_span, z_reason))
    elif rep_sm is None and rep_cta is not None:
        # Caller requested only a CTA without an SM: still show that CTA cleanly.
        match = ctas[ctas["cta"] == rep_cta]
        cta_span = (
            (float(match["start"][0]) / 1e3, float(match["end"][0]) / 1e3)
            if len(match)
            else window
        )
        z_sm = int(match["sm"][0]) if len(match) else 0
        panels.append(_one_cta_zoom(timeline, probe, ctas, z_sm, rep_cta, cta_span, "selected CTA"))
    return panels


# --- Panel B: all physical SMs color stage waterfall -------------------------


def _every_sm(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: np.ndarray,
    window: tuple[float, float],
    sm_count: int | None,
    region_hex: Sequence[str],
    zoom_span: tuple[float, float] | None = None,
) -> Panel:
    """All physical SMs color stage waterfall: 2400 px vectorized RGB raster."""
    ran = np.unique(ctas["sm"])
    top = int(ran.max()) + 1 if len(ran) else 0
    bars = np.zeros(len(ctas), BAR)
    bars["start"], bars["end"] = ctas["start"] / 1e3, ctas["end"] / 1e3
    bars["kind"] = WAIT - 1  # CTA envelope metadata kept for callers/tests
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

    raster = _build_panel_b_raster(
        timeline, probe, ctas, sm_to_row, len(rows), window, region_hex
    )
    extent = (window[0], window[1], max(len(rows), 1) - 0.5, -0.5)
    title = f"(B) {of} — per-SM color stage waterfall"
    return Panel(
        title=title,
        rows=rows,
        bars=bars,
        ticks=_no_ticks(),
        span=window,
        kind="sm_waterfall",
        raster=raster,
        raster_extent=extent,
        y_label=f"Physical SM ({len(rows)} SMs)" if rows else "Physical SM",
        x_label="",
        zoom_span=zoom_span,
    )


def _paint_spans_on_raster(
    img: np.ndarray,
    pix_rows: np.ndarray,
    x0: np.ndarray,
    x1: np.ndarray,
    rgb: tuple[int, int, int],
) -> None:
    """Vectorized rasterization of horizontal intervals `[x0, x1)` onto `img`."""
    valid = (pix_rows >= 0) & (x1 > x0)
    if not valid.any():
        return
    r = pix_rows[valid]
    a = x0[valid]
    b = x1[valid]
    single = b == a + 1
    if single.any():
        img[r[single], a[single]] = rgb
    multi = ~single
    if not multi.any():
        return
    r_m, a_m, b_m = r[multi], a[multi], b[multi]
    if len(r_m) <= 4096:
        for rr, aa, bb in zip(r_m.tolist(), a_m.tolist(), b_m.tolist(), strict=True):
            img[rr, aa:bb] = rgb
    else:
        height, width = img.shape[0], img.shape[1]
        diff = np.zeros((height, width + 1), dtype=np.int32)
        np.add.at(diff, (r_m, a_m), 1)
        np.add.at(diff, (r_m, b_m), -1)
        mask = np.cumsum(diff[:, :-1], axis=1) > 0
        img[mask] = rgb


def _build_panel_b_raster(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: np.ndarray,
    sm_to_row: Mapping[int, int],
    n_sms: int,
    window: tuple[float, float],
    region_hex: Sequence[str],
) -> np.ndarray:
    """Construct `(n_sms * n_sub, 2400, 3)` uint8 RGB bitmap for Panel B."""
    wpc = max(1, timeline.warps_per_cta)
    cta_slot_map: dict[int, int] = {}
    if wpc == 1 and len(ctas):
        max_slots = 1
        for sm in np.unique(ctas["sm"]).tolist():
            on_sm = ctas[ctas["sm"] == sm]
            places = _places(on_sm["start"], on_sm["end"])
            max_slots = max(max_slots, int(places.max()) + 1)
            for cta_id, pl in zip(on_sm["cta"].tolist(), places.tolist(), strict=True):
                cta_slot_map[int(cta_id)] = int(pl)
        n_sub = max_slots
    else:
        n_sub = wpc

    img_h = max(1, n_sms * n_sub)
    img = np.full((img_h, PANEL_B_IMG_W, 3), 255, dtype=np.uint8)
    x_span = window[1] - window[0]
    if not n_sms or x_span <= 0.0 or not len(ctas):
        return img
    scale_x = (PANEL_B_IMG_W - 1) / x_span

    # Layer 0: pale gray CTA footprint so unprobed warps still reveal active SMs.
    for row_cta in ctas:
        sm_r = sm_to_row.get(int(row_cta["sm"]))
        if sm_r is None:
            continue
        s_us = float(row_cta["start"]) / 1e3 - window[0]
        e_us = float(row_cta["end"]) / 1e3 - window[0]
        xa = max(0, min(PANEL_B_IMG_W - 1, int(s_us * scale_x)))
        xb = max(xa + 1, min(PANEL_B_IMG_W, int(math.ceil(e_us * scale_x))))
        if wpc == 1:
            slot = cta_slot_map.get(int(row_cta["cta"]), 0)
            img[sm_r * n_sub + slot, xa:xb] = PANEL_B_CTA_BG_RGB
        else:
            img[sm_r * n_sub : (sm_r + 1) * n_sub, xa:xb] = PANEL_B_CTA_BG_RGB

    warps = timeline.warps
    if not len(warps):
        return img
    max_seg = int(warps["segment"].max())
    seg_to_pix = np.full(max_seg + 1, -1, dtype=np.int64)
    for wrow in warps:
        sm_r = sm_to_row.get(int(wrow["sm"]))
        if sm_r is None:
            continue
        seg = int(wrow["segment"])
        if wpc == 1:
            sub = cta_slot_map.get(int(wrow["cta"]), 0)
        else:
            sub = int(wrow["warp"])
        if 0 <= sub < n_sub:
            seg_to_pix[seg] = sm_r * n_sub + sub

    has_non_waiting = any(not r.waiting for r in probe.regions)

    # Order declared regions by semantic draw priority (higher draws on top).
    region_order: list[tuple[int, int, str]] = []
    for ref in timeline.refs:
        parts = ref.strip("/").split("/")
        if len(parts) < 2 or parts[0] != "regions" or not parts[1].isdigit():
            continue
        reg_idx = int(parts[1])
        if reg_idx >= len(probe.regions):
            continue
        fam = _region_family(probe.regions[reg_idx])
        prio = _FAMILY_DRAW_PRIORITY.get(fam, 4)
        region_order.append((prio, reg_idx, ref))
    region_order.sort(key=lambda item: (item[0], item[1]))

    def _rasterize_span_array(
        arr: np.ndarray, rgb: tuple[int, int, int], suppress_subpixel: bool
    ) -> None:
        if not len(arr):
            return
        segs = arr["segment"]
        in_range = (segs >= 0) & (segs <= max_seg)
        if not in_range.all():
            arr = arr[in_range]
            segs = arr["segment"]
        if not len(arr):
            return
        starts_us = arr["start"] / 1e3 - window[0]
        ends_us = arr["end"] / 1e3 - window[0]
        if suppress_subpixel:
            keep = (ends_us - starts_us) * scale_x >= PANEL_B_SHORT_WAIT_MIN_PX
            if not keep.any():
                return
            segs = segs[keep]
            starts_us = starts_us[keep]
            ends_us = ends_us[keep]
        pix = seg_to_pix[segs]
        x0 = np.clip((starts_us * scale_x).astype(np.int64), 0, PANEL_B_IMG_W - 1)
        x1 = np.clip(np.ceil(ends_us * scale_x).astype(np.int64), x0 + 1, PANEL_B_IMG_W)
        _paint_spans_on_raster(img, pix, x0, x1, rgb)

    # Paint layers below wait priority, then async waits, then remaining layers on top.
    async_wait_done = False
    async_wait_rgb = _hex_to_rgb_u8("#475569")
    for prio, reg_idx, ref in region_order:
        if prio >= 7 and not async_wait_done:
            for wref, warr in timeline.spans.items():
                if "/wait/" in wref:
                    _rasterize_span_array(warr, async_wait_rgb, suppress_subpixel=has_non_waiting)
            async_wait_done = True
        rows_arr = timeline.spans.get(ref)
        if rows_arr is None or not len(rows_arr):
            continue
        rgb = _hex_to_rgb_u8(region_hex[reg_idx])
        suppress = bool(probe.regions[reg_idx].waiting and has_non_waiting)
        _rasterize_span_array(rows_arr, rgb, suppress_subpixel=suppress)

    if not async_wait_done:
        for wref, warr in timeline.spans.items():
            if "/wait/" in wref:
                _rasterize_span_array(warr, async_wait_rgb, suppress_subpixel=has_non_waiting)
    return img


# --- Async depth reconstruction ----------------------------------------------


def _compute_depth_segments(
    intervals: Sequence[tuple[float, float]],
) -> tuple[list[tuple[float, float, int]], float, int]:
    """Exact sweep-line concurrency depth over `[(start_us, end_us), ...]`."""
    events: list[tuple[float, int]] = []
    for start, end in intervals:
        if end > start + 1e-9:
            events.append((float(start), 1))
            events.append((float(end), -1))
    if not events:
        return [], 0.0, 0
    # Process completions (-1) before simultaneous launches (+1).
    events.sort(key=lambda item: (item[0], item[1]))
    segs: list[tuple[float, float, int]] = []
    depth = 0
    prev_t = events[0][0]
    weighted = 0.0
    active = 0.0
    max_d = 0
    i = 0
    n = len(events)
    while i < n:
        t = events[i][0]
        if depth > 0 and t > prev_t + 1e-9:
            dt = t - prev_t
            segs.append((prev_t, t, depth))
            weighted += depth * dt
            active += dt
            if depth > max_d:
                max_d = depth
        while i < n and events[i][0] == t:
            depth += events[i][1]
            i += 1
        prev_t = t
    avg_d = (weighted / active) if active > 0.0 else 0.0
    return segs, avg_d, max_d


def _merge_cta_depth_segments(
    per_cta_segs: Sequence[Sequence[tuple[float, float, int]]],
) -> list[tuple[float, float, int]]:
    """Combine depth segments from non-identical CTAs sharing a row by taking max depth.

    Uses an O(N log N) sweep-line with lazy max-heap so dense multi-CTA timelines scale
    linearly-logarithmically in total segment count.
    """
    if not per_cta_segs:
        return []
    if len(per_cta_segs) == 1:
        return list(per_cta_segs[0])
    events: list[tuple[float, int, int]] = []
    for segs in per_cta_segs:
        for a, b, d in segs:
            if b > a + 1e-9 and d > 0:
                events.append((a, 1, d))
                events.append((b, -1, d))
    if not events:
        return []
    events.sort(key=lambda item: item[0])
    active: dict[int, int] = {}
    heap: list[int] = []
    merged: list[tuple[float, float, int]] = []
    i = 0
    n = len(events)
    prev_t = events[0][0]
    while i < n:
        t = events[i][0]
        while heap and active.get(-heap[0], 0) <= 0:
            heapq.heappop(heap)
        cur_max = -heap[0] if heap else 0
        if cur_max > 0 and t > prev_t + 1e-9:
            if merged and merged[-1][2] == cur_max and abs(merged[-1][1] - prev_t) <= 1e-9:
                merged[-1] = (merged[-1][0], t, cur_max)
            else:
                merged.append((prev_t, t, cur_max))
        while i < n and events[i][0] == t:
            _, delta, d = events[i]
            new_cnt = active.get(d, 0) + delta
            if new_cnt > 0:
                active[d] = new_cnt
                if delta > 0:
                    heapq.heappush(heap, -d)
            else:
                active.pop(d, None)
            i += 1
        prev_t = t
    return merged


def _dedup_times(times: Sequence[float], min_gap_us: float = 0.015) -> tuple[float, ...]:
    if not times:
        return ()
    ordered = sorted(float(t) for t in times)
    out = [ordered[0]]
    for t in ordered[1:]:
        if t - out[-1] > min_gap_us:
            out.append(t)
    return tuple(out)


def _reconstruct_async_strips(
    timeline: Timeline,
    row_of_segment: Mapping[int, int],
    main_bar_rows: set[int],
    clip_span: tuple[float, float] | None = None,
) -> tuple[AsyncStrip, ...]:
    """Reconstruct per-row async in-flight depth strips and issue timestamps from
    `timeline.issues` and `timeline.spans[".../wait/..."]` paired by `(cta, slot)`."""
    if not timeline.issues or not row_of_segment:
        return ()
    wpc = max(1, timeline.warps_per_cta)
    target_ctas = {seg // wpc for seg in row_of_segment}

    # (row, cta) -> list of (start_us, end_us)
    row_cta_ivs: dict[tuple[int, int], list[tuple[float, float]]] = {}
    row_issues: dict[int, list[float]] = {}
    row_ops: dict[int, int] = {}

    for op_ref, issue_arr in sorted(timeline.issues.items()):
        if not len(issue_arr):
            continue
        ic = issue_arr["segment"] // wpc
        keep_i = np.isin(ic, list(target_ctas))
        if not keep_i.any():
            continue
        sub_i = issue_arr[keep_i]
        order_i = np.argsort(sub_i["time"], kind="stable")
        sub_i = sub_i[order_i]

        issues_by_cs: dict[tuple[int, int], list[tuple[int, float]]] = {}
        issues_by_cta: dict[int, int] = {}
        for seg, t_ns, slot in zip(
            sub_i["segment"].tolist(),
            sub_i["time"].tolist(),
            sub_i["slot"].tolist(),
            strict=True,
        ):
            t_us = float(t_ns) / 1e3
            cta = int(seg) // wpc
            issues_by_cs.setdefault((cta, int(slot)), []).append((int(seg), t_us))
            issues_by_cta[cta] = issues_by_cta.get(cta, 0) + 1
            r = row_of_segment.get(int(seg))
            if r is not None:
                if clip_span is None or (clip_span[0] <= t_us <= clip_span[1]):
                    row_issues.setdefault(r, []).append(t_us)
                    row_ops[r] = row_ops.get(r, 0) + 1

        wait_parts = [
            arr for ref, arr in timeline.spans.items() if ref.startswith(op_ref + "/wait/")
        ]
        if not wait_parts:
            continue
        waits_all = np.concatenate(wait_parts)
        if not len(waits_all):
            continue
        wc = waits_all["segment"] // wpc
        keep_w = np.isin(wc, list(target_ctas))
        if not keep_w.any():
            continue
        sub_w = waits_all[keep_w]
        order_w = np.lexsort((sub_w["start"], sub_w["segment"]))
        sub_w = sub_w[order_w]

        waits_by_cws: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
        waits_by_cta_seg: dict[int, dict[int, int]] = {}
        for seg, s_ns, e_ns, slot in zip(
            sub_w["segment"].tolist(),
            sub_w["start"].tolist(),
            sub_w["end"].tolist(),
            sub_w["slot"].tolist(),
            strict=True,
        ):
            cta = int(seg) // wpc
            waits_by_cws.setdefault((cta, int(seg), int(slot)), []).append(
                (float(s_ns) / 1e3, float(e_ns) / 1e3)
            )
            seg_counts = waits_by_cta_seg.setdefault(cta, {})
            seg_counts[int(seg)] = seg_counts.get(int(seg), 0) + 1

        # Match `decode._consumer()`'s full-pairing criterion: only reconstruct in-flight
        # depth strips for `(op_ref, cta)` when every waiting warp in that CTA waited for
        # every issue of `op_ref` in that CTA (excluding independent per-warp / pingpong
        # patterns where `in_flight` is undefined).
        valid_ctas = {
            cta
            for cta, seg_counts in waits_by_cta_seg.items()
            if seg_counts
            and issues_by_cta.get(cta, 0) > 0
            and all(cnt >= issues_by_cta[cta] for cnt in seg_counts.values())
        }
        if not valid_ctas:
            continue

        # Pair k-th wait of each consumer warp on (cta, slot) with k-th issue on (cta, slot).
        prod_max_end: dict[tuple[int, int, int], float] = {}
        for (cta, wseg, slot), wlist in waits_by_cws.items():
            if cta not in valid_ctas:
                continue
            ilist = issues_by_cs.get((cta, slot))
            if not ilist:
                continue
            r_cons = row_of_segment.get(wseg)
            for k, (_ws, we) in enumerate(wlist):
                if k >= len(ilist):
                    break
                pseg, i_t = ilist[k]
                if we > i_t + 1e-9:
                    r_prod = row_of_segment.get(pseg)
                    if r_cons is not None and r_cons != r_prod:
                        row_cta_ivs.setdefault((r_cons, cta), []).append((i_t, we))
                        if clip_span is None or (clip_span[0] <= we <= clip_span[1]):
                            row_ops[r_cons] = row_ops.get(r_cons, 0) + 1
                    key_p = (cta, slot, k)
                    if we > prod_max_end.get(key_p, -1.0):
                        prod_max_end[key_p] = we

        for (cta, slot, k), max_end in prod_max_end.items():
            pseg, i_t = issues_by_cs[(cta, slot)][k]
            r_prod = row_of_segment.get(pseg)
            if r_prod is not None and max_end > i_t + 1e-9:
                row_cta_ivs.setdefault((r_prod, cta), []).append((i_t, max_end))

    active_rows = sorted(set(row_issues) | {r for r, _ in row_cta_ivs})
    strips: list[AsyncStrip] = []
    for r in active_rows:
        per_cta_segs: list[list[tuple[float, float, int]]] = []
        for (rr, _cta), ivs in row_cta_ivs.items():
            if rr != r:
                continue
            segs, _avg, _mx = _compute_depth_segments(ivs)
            if segs:
                per_cta_segs.append(segs)
        merged = _merge_cta_depth_segments(per_cta_segs)
        if clip_span is not None:
            z0, z1 = clip_span
            clipped: list[tuple[float, float, int]] = []
            for s0, s1, d in merged:
                a, b = max(z0, s0), min(z1, s1)
                if b > a + 1e-9:
                    clipped.append((a, b, d))
            merged = clipped
        weighted = sum((b - a) * d for a, b, d in merged)
        active_dur = sum(b - a for a, b, _ in merged)
        avg_d = (weighted / active_dur) if active_dur > 0.0 else 0.0
        max_d = max((d for _, _, d in merged), default=0)
        dedup_iss = _dedup_times(row_issues.get(r, ()), min_gap_us=0.005)
        op_cnt = max(row_ops.get(r, 0), len(dedup_iss))
        if merged or dedup_iss:
            strips.append(
                AsyncStrip(
                    row=r,
                    segments=tuple(merged),
                    issues=dedup_iss,
                    avg_depth=avg_d,
                    max_depth=max_d,
                    op_count=op_cnt,
                    pure_async=r not in main_bar_rows,
                )
            )
    return tuple(strips)


# --- Panel C & Panel D: representative SM & deterministic micro-zoom ---------


def _merged_intervals_us(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping `(start_us, end_us)` intervals into sorted disjoint spans."""
    valid = sorted((float(s), float(e)) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: list[tuple[float, float]] = [valid[0]]
    for s, e in valid[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            if e > prev_e:
                merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))
    return merged


def _union_span_us(starts: Sequence[float], ends: Sequence[float]) -> float:
    if not starts:
        return 0.0
    return sum(e - s for s, e in _merged_intervals_us(list(zip(starts, ends, strict=True))))


def _row_right_stats(
    n_rows: int,
    bars: np.ndarray,
    probe: ProbeSpec,
    strips: Sequence[AsyncStrip],
    span: tuple[float, float],
) -> tuple[str, ...]:
    """Compute concise per-row summary stats shown to the right of Panel C / D."""
    strip_by_row = {s.row: s for s in strips}
    span_dur = max(span[1] - span[0], 1e-9)
    waiting_kinds = {i for i, r in enumerate(probe.regions) if r.waiting}
    out: list[str] = []
    for r in range(n_rows):
        mine = bars[bars["row"] == r] if len(bars) else bars
        wait_s: list[float] = []
        wait_e: list[float] = []
        by_kind_dur: dict[int, float] = {}
        for row_b in mine:
            a = max(span[0], float(row_b["start"]))
            b = min(span[1], float(row_b["end"]))
            if b <= a:
                continue
            k = int(row_b["kind"])
            if k == WAIT or k in waiting_kinds:
                wait_s.append(a)
                wait_e.append(b)
            elif k >= 0 and int(row_b["level"]) == 0:
                by_kind_dur[k] = by_kind_dur.get(k, 0.0) + (b - a)
        wait_us = _union_span_us(wait_s, wait_e)
        wait_pct = min(100.0, max(0.0, 100.0 * wait_us / span_dur))
        strip = strip_by_row.get(r)
        if strip is not None and (strip.op_count > 0 or strip.max_depth > 0):
            if strip.max_depth >= 1:
                out.append(
                    f"{strip.op_count} ops · d={strip.avg_depth:.1f} "
                    f"(max {strip.max_depth}) · wait {wait_pct:.1f}%"
                )
            else:
                out.append(f"{strip.op_count} ops · wait {wait_pct:.1f}%")
        elif wait_us > 0.0:
            out.append(f"wait {wait_pct:.1f}%")
        elif by_kind_dur:
            dom_k = max(by_kind_dur, key=lambda k: by_kind_dur[k])
            dom_pct = min(100.0, 100.0 * by_kind_dur[dom_k] / span_dur)
            dom_name = probe.regions[dom_k].name
            if len(dom_name) > 16:
                dom_name = dom_name[:15] + "\u2026"
            out.append(f"{dom_name} {dom_pct:.0f}%")
        else:
            out.append("")
    return tuple(out)


def _format_warp_row(w: int, role: str, slot: int | None = None) -> str:
    base = f"W{w:02d} · {role}" if role else f"W{w:02d}"
    return f"Slot {slot} · {base}" if slot is not None else base


def _one_sm(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: np.ndarray,
    sm: int,
    window: tuple[float, float],
    zoom_span: tuple[float, float] | None = None,
) -> Panel:
    """Panel C: representative SM full-duration all-warp view with roles, async depth,
    LOD issue pins, per-warp stats, and magenta zoom box when Panel D is enabled."""
    on_sm = ctas[ctas["sm"] == sm]
    place = _places(on_sm["start"], on_sm["end"])
    n = timeline.warps_per_cta
    row_of_segment = {
        int(cta) * n + w: int(p) * n + w
        for cta, p in zip(on_sm["cta"], place, strict=True)
        for w in range(n)
    }
    bars, ticks = _executions(timeline, probe, row_of_segment, outermost_only=False)
    places = int(place.max()) + 1 if len(place) else 0
    # Resolve roles per CTA slot so concurrent heterogeneous CTAs keep distinct lane labels,
    # and single-CTA slots match Panel D and per-CTA Perfetto tracks identically.
    rows_list: list[str] = []
    unique_roles: list[str] = []
    for p in range(places):
        slot_ctas = [
            int(c)
            for c, pl in zip(on_sm["cta"].tolist(), place.tolist(), strict=True)
            if int(pl) == p
        ]
        slot_roles = warp_roles_of(timeline, probe, ctas=slot_ctas)
        for w in range(n):
            role = slot_roles.get(w, "")
            rows_list.append(_format_warp_row(w, role, slot=None if places <= 1 else p))
            if role and role != "idle" and role not in unique_roles:
                unique_roles.append(role)
    rows = tuple(rows_list)
    main_bar_rows = (
        set(bars["row"][bars["kind"] >= 0].tolist()) if len(bars) else set()
    )
    strips = _reconstruct_async_strips(timeline, row_of_segment, main_bar_rows)
    stats = _row_right_stats(len(rows), bars, probe, strips, window)

    role_summary = f" ({', '.join(unique_roles)})" if unique_roles else ""
    if len(on_sm) == 1:
        only_cta = int(on_sm["cta"][0])
        title = f"(C) SM {sm} · CTA {only_cta} — {n} warps{role_summary}"
    else:
        title = f"(C) SM {sm} — {len(on_sm)} CTAs, {n} warps{role_summary}"
    if any(s.segments for s in strips):
        title += " · main track + async depth & issue pins"
    elif strips:
        title += " · main track + async issue pins"
    x_label = (
        "Full-kernel time (µs) — dashed magenta window zoomed in Panel (D)"
        if zoom_span is not None
        else "Full-kernel time (µs) from first warp start"
    )
    return Panel(
        title=title,
        rows=rows,
        bars=bars,
        ticks=ticks,
        span=window,
        kind="warps",
        async_strips=strips,
        right_stats=stats,
        y_label=f"SM {sm} warp",
        x_label=x_label,
        zoom_span=zoom_span,
    )


def _one_cta_zoom(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: np.ndarray,
    sm: int,
    cta: int,
    zoom_span: tuple[float, float],
    reason: str,
) -> Panel:
    """Panel D: isolated single-CTA micro-zoom over `[z0, z1]`."""
    n = timeline.warps_per_cta
    row_of_segment = {cta * n + w: w for w in range(n)}
    bars, ticks = _executions(timeline, probe, row_of_segment, outermost_only=False)
    z0, z1 = zoom_span
    if len(bars):
        keep_b = (bars["end"] > z0) & (bars["start"] < z1)
        bars = bars[keep_b].copy()
        bars["start"] = np.maximum(bars["start"], z0)
        bars["end"] = np.minimum(bars["end"], z1)
    if len(ticks):
        keep_t = (ticks["time"] >= z0) & (ticks["time"] <= z1)
        ticks = ticks[keep_t]

    roles = warp_roles_of(timeline, probe, ctas=[cta])
    rows = tuple(_format_warp_row(w, roles.get(w, "")) for w in range(n))
    main_bar_rows = (
        set(bars["row"][bars["kind"] >= 0].tolist()) if len(bars) else set()
    )
    strips = _reconstruct_async_strips(
        timeline, row_of_segment, main_bar_rows, clip_span=zoom_span
    )
    stats = _row_right_stats(len(rows), bars, probe, strips, zoom_span)
    title = (
        f"(D) Deterministic Micro-Zoom: CTA {cta} on SM {sm} "
        f"({z0:,.1f}–{z1:,.1f} µs · {reason})"
    )
    return Panel(
        title=title,
        rows=rows,
        bars=bars,
        ticks=ticks,
        span=zoom_span,
        kind="zoom",
        async_strips=strips,
        right_stats=stats,
        y_label=f"SM {sm} zoom",
        x_label="Zoomed time (µs) — isolated single-CTA detail",
        zoom_span=zoom_span,
        zoom_cta=cta,
        zoom_reason=reason,
    )


# --- Deterministic Micro-Zoom Window Picker (Panel D) ------------------------


def _median_gap_px(ts_by_key: Mapping[Any, Sequence[float]], x_span: float) -> float:
    best = math.inf
    for ts in ts_by_key.values():
        dedup = _dedup_times(ts, min_gap_us=0.015)
        if len(dedup) < 2:
            continue
        gaps = sorted(dedup[i] - dedup[i - 1] for i in range(1, len(dedup)))
        med_gap = gaps[len(gaps) // 2]
        gap_px = (med_gap / x_span) * ZOOM_CANVAS_PX
        if gap_px < best:
            best = gap_px
    return best


def _cap_to_32_iters(
    cta_id: int,
    c_end: float,
    its: Sequence[float],
    wait_spans_us: Sequence[tuple[float, float]],
    window: tuple[float, float],
    *,
    identified_iters: bool = True,
) -> tuple[int, tuple[float, float], str]:
    """Slice a 32-iteration window (or dense sub-window when iterations cannot be
    identified) anchored at the longest in-loop wait or steady-state midpoint."""
    n_it = len(its)
    loop_lo, loop_hi = its[0], its[-1]
    # Keep only waits inside the main-loop range (avoid pure prologue/epilogue barriers).
    in_loop_waits = [
        (s, e)
        for s, e in wait_spans_us
        if e > s and loop_lo <= s <= loop_hi
    ]
    if in_loop_waits:
        peak_s, _peak_e = max(in_loop_waits, key=lambda item: (item[1] - item[0], -item[0]))
        peak_idx = bisect.bisect_left(its, peak_s)
        peak_idx = max(0, min(n_it - 1, peak_idx))
        lo_i = max(0, min(n_it - ZOOM_CAP_ITERS, peak_idx - 12))
        hi_i = min(n_it - 1, lo_i + ZOOM_CAP_ITERS - 1)
        reason = (
            "persistent-kernel, 32-iter peak-wait window"
            if identified_iters
            else "persistent-kernel, peak-wait micro-zoom"
        )
    else:
        lo_i = max(0, (n_it - ZOOM_CAP_ITERS) // 2)
        hi_i = min(n_it - 1, lo_i + ZOOM_CAP_ITERS - 1)
        reason = (
            "persistent-kernel, 32-iter steady-state window"
            if identified_iters
            else "persistent-kernel, dense micro-zoom"
        )
    sub = its[lo_i : hi_i + 1]
    gaps = sorted(sub[i] - sub[i - 1] for i in range(1, len(sub)))
    med_gap = gaps[len(gaps) // 2] if gaps else 0.5
    z0 = sub[0]
    z1 = min(c_end, sub[-1] + med_gap)
    raw_pad = max(0.05, (z1 - z0) * 0.025)
    pad = min(raw_pad, 0.35 * med_gap) if identified_iters and med_gap > 0.0 else raw_pad
    z0 = max(window[0], z0 - pad)
    z1 = min(window[1], z1 + pad)
    return cta_id, (z0, z1), reason


def _pick_micro_zoom_window(
    timeline: Timeline,
    probe: ProbeSpec,
    ctas: np.ndarray,
    sm: int,
    default_cta: int | None,
    window: tuple[float, float],
    zoom_window: tuple[float, float] | None = None,
) -> tuple[int, tuple[float, float], str] | None:
    """Deterministically choose `(cta_id, (z0, z1), reason)` for Panel D, or None when
    the full-duration Panel C is already uncrowded (`delta_px >= 28.0`)."""
    on_sm = ctas[ctas["sm"] == sm]
    x_span = window[1] - window[0]
    if zoom_window is not None:
        z0, z1 = float(zoom_window[0]), float(zoom_window[1])
        if z1 > z0:
            cta_id = (
                default_cta
                if default_cta is not None
                else (int(on_sm["cta"][0]) if len(on_sm) else 0)
            )
            return cta_id, (z0, z1), "explicit window"
    if not len(on_sm) or x_span <= 0.0:
        return None

    wpc = max(1, timeline.warps_per_cta)
    sm_cta_set = {int(c) for c in on_sm["cta"].tolist()}
    waiting_refs = {
        i for i, ref in enumerate(timeline.refs)
        if int(ref.rsplit("/", 1)[1]) < len(probe.regions)
        and probe.regions[int(ref.rsplit("/", 1)[1])].waiting
    }

    # Collect per-(cta, warp, op) async issue times and per-(cta, warp, ref) region starts on `sm`.
    async_by_cwo: dict[tuple[int, int, str], list[float]] = {}
    for op_ref, arr in sorted(timeline.issues.items()):
        if not len(arr):
            continue
        cta_arr = arr["segment"] // wpc
        mask = np.isin(cta_arr, list(sm_cta_set))
        if not mask.any():
            continue
        sub = arr[mask]
        for seg, t_ns in zip(sub["segment"].tolist(), sub["time"].tolist(), strict=True):
            async_by_cwo.setdefault((int(seg) // wpc, int(seg) % wpc, op_ref), []).append(
                float(t_ns) / 1e3
            )

    main_nonwait_by_cwr: dict[tuple[int, int, int], list[float]] = {}
    main_all_by_cwr: dict[tuple[int, int, int], list[float]] = {}
    main_all_by_cw: dict[tuple[int, int], list[float]] = {}
    # Per-(cta, warp) waiting intervals so overlapping/nested waits on one warp are unioned once.
    wait_spans_by_cw: dict[tuple[int, int], list[tuple[float, float]]] = {}
    nested = timeline.nested
    if len(nested):
        cta_n = nested["segment"] // wpc
        mask_n = np.isin(cta_n, list(sm_cta_set))
        if mask_n.any():
            sub_n = nested[mask_n]
            for ref_i, seg, s_ns, e_ns in zip(
                sub_n["ref"].tolist(),
                sub_n["segment"].tolist(),
                sub_n["start"].tolist(),
                sub_n["end"].tolist(),
                strict=True,
            ):
                c_id, w_id = int(seg) // wpc, int(seg) % wpc
                s_us, e_us = float(s_ns) / 1e3, float(e_ns) / 1e3
                r_idx = int(ref_i)
                main_all_by_cwr.setdefault((c_id, w_id, r_idx), []).append(s_us)
                main_all_by_cw.setdefault((c_id, w_id), []).append(s_us)
                if r_idx in waiting_refs:
                    wait_spans_by_cw.setdefault((c_id, w_id), []).append((s_us, e_us))
                else:
                    main_nonwait_by_cwr.setdefault((c_id, w_id, r_idx), []).append(s_us)

    for ref, arr in timeline.spans.items():
        if "/wait/" not in ref or not len(arr):
            continue
        cta_w = arr["segment"] // wpc
        mask_w = np.isin(cta_w, list(sm_cta_set))
        if not mask_w.any():
            continue
        sub_w = arr[mask_w]
        for seg, s_ns, e_ns in zip(
            sub_w["segment"].tolist(),
            sub_w["start"].tolist(),
            sub_w["end"].tolist(),
            strict=True,
        ):
            c_id, w_id = int(seg) // wpc, int(seg) % wpc
            wait_spans_by_cw.setdefault((c_id, w_id), []).append(
                (float(s_ns) / 1e3, float(e_ns) / 1e3)
            )

    def _cta_merged_waits(c_id: int) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for w_id in range(wpc):
            ivs = wait_spans_by_cw.get((c_id, w_id))
            if ivs:
                out.extend(_merged_intervals_us(ivs))
        return out

    # Step 1: Density trigger gate (delta_px < 28.0 on a 2400 px canvas).
    async_delta = _median_gap_px(async_by_cwo, x_span)
    stage_source = main_nonwait_by_cwr if main_nonwait_by_cwr else main_all_by_cwr
    stage_delta = _median_gap_px(stage_source, x_span)
    delta_px = min(async_delta, stage_delta)
    if delta_px == math.inf:
        delta_px = _median_gap_px(main_all_by_cw, x_span)
    if delta_px >= ZOOM_TRIGGER_DELTA_PX:
        return None

    # Step 2: Select each CTA's own repeating iteration timeline independently so
    # heterogeneous CTAs (different loop stages or partial-async mixes) all compete fairly.
    def _pick_cta_stream(c_id: int) -> tuple[tuple[float, ...], bool]:
        # 2a. Prefer a repeating async issue stream `(warp, op_ref)` inside `c_id`.
        c_async: dict[tuple[int, str], tuple[float, ...]] = {}
        for (cc, w, op_ref), ts in async_by_cwo.items():
            if cc == c_id:
                dedup = _dedup_times(ts, min_gap_us=0.015)
                if dedup:
                    c_async[(w, op_ref)] = dedup
        if c_async:
            best_key = max(sorted(c_async), key=lambda k: (len(c_async[k]), -k[0]))
            if len(c_async[best_key]) >= 6:
                return c_async[best_key], True

        # 2b. Otherwise prefer a repeating single stage `(warp, region)` inside `c_id`
        # (non-waiting regions first; waiting regions only if `c_id` has no non-waiting).
        c_nonwait: dict[tuple[int, int], tuple[float, ...]] = {}
        for (cc, w, r_idx), ts in main_nonwait_by_cwr.items():
            if cc == c_id:
                dedup = _dedup_times(ts, min_gap_us=0.015)
                if dedup:
                    c_nonwait[(w, r_idx)] = dedup
        c_stages = c_nonwait
        if not c_stages:
            for (cc, w, r_idx), ts in main_all_by_cwr.items():
                if cc == c_id:
                    dedup = _dedup_times(ts, min_gap_us=0.015)
                    if dedup:
                        c_stages[(w, r_idx)] = dedup
        if c_stages:
            best_wr = max(sorted(c_stages), key=lambda k: (len(c_stages[k]), -k[0], -k[1]))
            if len(c_stages[best_wr]) >= 6:
                return c_stages[best_wr], True

        # 2c. No single async op or stage repeats >= 6 times inside `c_id`: fall back to
        # `c_id`'s busiest warp event timeline WITHOUT marking iterations as identified.
        c_warps: dict[int, tuple[float, ...]] = {}
        for (cc, w), ts in main_all_by_cw.items():
            if cc == c_id:
                dedup = _dedup_times(ts, min_gap_us=0.015)
                if dedup:
                    c_warps[w] = dedup
        if c_warps:
            best_w = max(sorted(c_warps), key=lambda w: (len(c_warps[w]), -w))
            return c_warps[best_w], False
        if c_async:
            best_key = max(sorted(c_async), key=lambda k: (len(c_async[k]), -k[0]))
            return c_async[best_key], False
        return (), False

    cta_stream: dict[int, tuple[tuple[float, ...], bool]] = {
        c_id: _pick_cta_stream(c_id) for c_id in sm_cta_set
    }

    # Step 3: Filter candidates and select CTA / window.
    cands: list[tuple[int, float, float, tuple[float, ...], bool]] = []
    for row_c in on_sm:
        c_id = int(row_c["cta"])
        c_s, c_e = float(row_c["start"]) / 1e3, float(row_c["end"]) / 1e3
        its, is_ident = cta_stream.get(c_id, ((), False))
        if (c_e - c_s) >= 0.4 and len(its) >= 6:
            cands.append((c_id, c_s, c_e, its, is_ident))
    if not cands:
        # Relax duration floor for very fast synthetic/short kernels that still fail delta_px < 28.
        for row_c in on_sm:
            c_id = int(row_c["cta"])
            c_s, c_e = float(row_c["start"]) / 1e3, float(row_c["end"]) / 1e3
            its, is_ident = cta_stream.get(c_id, ((), False))
            if (c_e - c_s) > 0.0 and len(its) >= 6:
                cands.append((c_id, c_s, c_e, its, is_ident))
    if not cands:
        return None

    if len(cands) >= 2:
        # Multi-CTA SM: prefer highest unioned per-warp wait_ratio (> 0.5%), else p50 CTA.
        mid_t = float(np.median([0.5 * (s + e) for _, s, e, _, _ in cands]))
        w_ratios: dict[int, float] = {}
        for c_id, c_s, c_e, _, _ in cands:
            w_dur = sum(e - s for s, e in _cta_merged_waits(c_id))
            w_ratios[c_id] = w_dur / max((c_e - c_s) * wpc, 1e-9)
        if max(w_ratios.values()) > 0.005:
            chosen = max(
                cands,
                key=lambda item: (
                    w_ratios[item[0]],
                    -abs(0.5 * (item[1] + item[2]) - mid_t),
                    -item[0],
                ),
            )
            reason = "peak-wait CTA"
        else:
            ordered = sorted(cands, key=lambda item: (item[2] - item[1], item[0]))
            chosen = ordered[len(ordered) // 2]
            reason = "steady-state p50 CTA"
        c_id, c_s, c_e, its, is_ident = chosen
        if len(its) > ZOOM_SINGLE_CTA_CAP_THRESHOLD:
            return _cap_to_32_iters(
                c_id, c_e, its, _cta_merged_waits(c_id), window, identified_iters=is_ident
            )
        if (c_e - c_s) > 0.75 * x_span:
            if len(its) > ZOOM_CAP_ITERS:
                return _cap_to_32_iters(
                    c_id,
                    c_e,
                    its,
                    _cta_merged_waits(c_id),
                    window,
                    identified_iters=is_ident,
                )
            return None
        pad = max(0.05, (c_e - c_s) * 0.04)
        return c_id, (max(window[0], c_s - pad), min(window[1], c_e + pad)), reason

    # Single CTA / persistent kernel on representative SM.
    c_id, c_s, c_e, its, is_ident = cands[0]
    if len(its) > ZOOM_SINGLE_CTA_CAP_THRESHOLD:
        return _cap_to_32_iters(
            c_id, c_e, its, _cta_merged_waits(c_id), window, identified_iters=is_ident
        )
    if (c_e - c_s) <= 0.70 * x_span:
        pad = max(0.05, (c_e - c_s) * 0.04)
        return c_id, (max(window[0], c_s - pad), min(window[1], c_e + pad)), "active CTA window"
    # Clustered dense sub-window inside a single CTA (e.g. tight burst with long idle tail)
    burst_span = its[-1] - its[0]
    if burst_span > 0.0 and burst_span <= 0.65 * x_span:
        pad = max(0.05, burst_span * 0.04)
        return (
            c_id,
            (max(window[0], its[0] - pad), min(window[1], its[-1] + pad)),
            "dense burst window",
        )
    if len(its) > ZOOM_CAP_ITERS:
        return _cap_to_32_iters(
            c_id, c_e, its, _cta_merged_waits(c_id), window, identified_iters=is_ident
        )
    return None


# --- Bar extraction helpers --------------------------------------------------


def _executions(
    timeline: Timeline, probe: ProbeSpec, row_of_segment: dict[int, int], outermost_only: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Bars for the region executions and async waits of the chosen warps, and ticks
    for their issues."""
    segments = np.fromiter(row_of_segment, np.int64, len(row_of_segment))
    rows = np.fromiter(row_of_segment.values(), np.int64, len(row_of_segment))
    order = np.argsort(segments)
    segments, rows = segments[order], rows[order]

    def chosen(segment: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not len(segments):
            return np.zeros(len(segment), bool), np.zeros(len(segment), np.int64)
        at = np.clip(np.searchsorted(segments, segment), 0, len(segments) - 1)
        return segments[at] == segment, rows[at]

    found = []
    nested, depth = timeline.nested, _depth(timeline.nested)
    keep, row = chosen(nested["segment"])
    if outermost_only:
        keep &= nested["parent"] == -1
    bars = np.zeros(int(keep.sum()), BAR)
    bars["row"], bars["level"] = row[keep], depth[keep]
    bars["start"], bars["end"] = nested["start"][keep] / 1e3, nested["end"][keep] / 1e3
    region = np.array([int(r.rsplit("/", 1)[1]) for r in timeline.refs], np.int64)
    bars["kind"] = region[nested["ref"][keep]] if len(region) else []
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
    """How many executions each one is inside of: 0 for an outermost one."""
    depth = np.zeros(len(nested), np.int64)
    parent = nested["parent"].copy()
    while (inside := parent >= 0).any():
        depth[inside] += 1
        parent[inside] = nested["parent"][parent[inside]]
    return depth


def _places(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """For intervals on one SM: the lowest row free when each starts, so that
    intervals at the same time never share a row."""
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


def _label(region: Any) -> str:
    extra = [region.role] if region.role else []
    extra += ["waiting"] if region.waiting else []
    return region.name + (f" ({', '.join(extra)})" if extra else "")


# --- Dynamic left-margin rescue (label anti-clipping) ------------------------


def _truncate_text_to_px(
    probe_artist: Any, renderer: Any, text: str, min_keep: int, max_width_px: float
) -> str:
    """Binary-search truncate `text` to fit `max_width_px` while preserving `text[:min_keep]`."""
    probe_artist.set_text(text)
    if (
        probe_artist.get_window_extent(renderer).width <= max_width_px
        or min_keep < 0
        or min_keep >= len(text)
        or max_width_px <= 0.0
    ):
        return text
    probe_artist.set_text(text[:min_keep] + "\u2026")
    if probe_artist.get_window_extent(renderer).width > max_width_px:
        return text[:min_keep] + "\u2026"
    lo, hi = min_keep, len(text) - 1
    best = text[:min_keep] + "\u2026"
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid].rstrip(" ·_-") + "\u2026"
        probe_artist.set_text(cand)
        if probe_artist.get_window_extent(renderer).width <= max_width_px:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _truncate_preserving_suffix(
    probe_artist: Any,
    renderer: Any,
    text: str,
    suffix: str,
    max_width_px: float,
    min_prefix: int = 4,
) -> str:
    """Binary-search truncate `text` to fit `max_width_px` while keeping trailing `suffix`."""
    probe_artist.set_text(text)
    if probe_artist.get_window_extent(renderer).width <= max_width_px or max_width_px <= 0.0:
        return text
    if suffix and text.endswith(suffix):
        body = text[: -len(suffix)]
        tail = "\u2026" + suffix
        probe_artist.set_text(tail)
        if probe_artist.get_window_extent(renderer).width < max_width_px:
            lo = min(min_prefix, len(body))
            hi = len(body) - 1
            best = body[:lo].rstrip(" ·_-") + tail
            probe_artist.set_text(best)
            if probe_artist.get_window_extent(renderer).width > max_width_px:
                lo = 0
                best = tail
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = body[:mid].rstrip(" ·_-") + tail
                probe_artist.set_text(cand)
                if probe_artist.get_window_extent(renderer).width <= max_width_px:
                    best = cand
                    lo = mid + 1
                else:
                    hi = mid - 1
            return best
    return _truncate_text_to_px(
        probe_artist, renderer, text, min(min_prefix, len(text)), max_width_px
    )


def _min_left_x0(axes: Sequence[Any], renderer: Any) -> float:
    """Minimum pixel x0 across all visible y-axis titles and y-tick labels."""
    xs: list[float] = []
    for ax in axes:
        if ax.yaxis.label.get_visible() and str(ax.yaxis.label.get_text() or "").strip():
            xs.append(float(ax.yaxis.label.get_window_extent(renderer).x0))
        for tick in ax.get_yticklabels():
            if tick.get_visible() and str(tick.get_text() or "").strip():
                xs.append(float(tick.get_window_extent(renderer).x0))
    return min(xs) if xs else 2.0


def _fit_legend_to_width(
    fig: Any,
    legend: Any,
    renderer: Any,
    max_width_px: float,
    *,
    preserve_flagged: bool = True,
) -> bool:
    """Shrink overflowing legend text entries in place so the legend fits `max_width_px`."""
    from matplotlib.text import Text as _MplText

    if legend is None:
        return False
    bb = legend.get_window_extent(renderer)
    cw, _ = fig.canvas.get_width_height()
    if bb.x0 >= 2.0 and bb.x1 <= cw - 2.0 and bb.width <= max_width_px:
        return False
    texts = list(legend.get_texts())
    if not texts:
        return False
    n_cols = max(1, int(getattr(legend, "_ncols", getattr(legend, "_ncol", len(texts)))))
    cur_widths = [float(t.get_window_extent(renderer).width) for t in texts]
    max_cur_w = max(cur_widths, default=0.0)
    if max_cur_w <= 0.0:
        return False
    excess = max(bb.width - max_width_px, 2.0 - bb.x0, bb.x1 - (cw - 2.0), 0.0)
    # Subtract proportional per-column share of horizontal overflow (with small safety margin).
    target_w = max(36.0, max_cur_w - (excess / n_cols) - 10.0)
    probe_artist = _MplText(0.0, 0.0, "", fontproperties=texts[0].get_fontproperties())
    probe_artist.set_figure(fig)
    changed = False
    for t in texts:
        orig = str(t.get_text())
        suffix = FLAGGED if (preserve_flagged and orig.endswith(FLAGGED)) else ""
        new_t = _truncate_preserving_suffix(probe_artist, renderer, orig, suffix, target_w)
        if new_t != orig:
            t.set_text(new_t)
            changed = True
    return changed


def _apply_left_margin_rescue(
    fig: Any,
    left_m: float,
    warp_axes: Sequence[Any],
    warp_labels_by_ax: Sequence[list[str]],
    yt_fs: float,
    *,
    header_specs: Sequence[tuple[Any, str]] = (),
    panel_a_legend: Any = None,
) -> dict[str, Any]:
    """Ensure no y-axis label, subplot title, figure header, or legend clips canvas edges.

    Step 1: Widen `left_m` up to `LEFT_M_MAX` (0.35) if `min_x0 < 2.0 px`, and clip any
    overflowing figure-level header text or legend in the same redraw pass.
    Step 2: If warp y-tick labels, subplot titles, or legends still clip, binary-search
    truncate while preserving `W00 · ` / `Slot 0 · W00 · ` prefixes and Spill ` *` flags
    (strictly within `LEFT_RESCUE_MAX_EXTRA_DRAWS = 2`).
    """
    from matplotlib.text import Text as _MplText

    extra_draws = 0
    truncated = False
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    cw, _ch = fig.canvas.get_width_height()
    max_fig_w = max(120.0, cw - 12.0)

    def _fix_headers_and_legends(renderer: Any) -> bool:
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
                new_txt = _truncate_preserving_suffix(
                    p_art, renderer, txt, suffix, max_fig_w, min_prefix=12
                )
                if new_txt != txt:
                    artist.set_text(new_txt)
                    truncated = True
                    changed = True
        for leg in list(fig.legends) + ([panel_a_legend] if panel_a_legend is not None else []):
            if _fit_legend_to_width(fig, leg, renderer, max_fig_w, preserve_flagged=True):
                truncated = True
                changed = True
        return changed

    min_x0 = _min_left_x0(fig.axes, rnd)
    step1_changed = False
    if min_x0 < 2.0:
        new_left = min(LEFT_M_MAX, left_m + (4.0 - min_x0) / max(fig.bbox.width, 1.0))
        if new_left > left_m + 1e-4:
            left_m = new_left
            fig.subplots_adjust(left=left_m)
            step1_changed = True
    if _fix_headers_and_legends(rnd):
        step1_changed = True

    if step1_changed:
        fig.canvas.draw()
        rnd = fig.canvas.get_renderer()
        extra_draws += 1
        min_x0 = _min_left_x0(fig.axes, rnd)

    # Check whether tick labels still clip at LEFT_M_MAX, any subplot title clips,
    # or any figure header/legend needs a second tighter pass.
    clipped_title_axes: list[tuple[Any, str]] = []
    for ax in fig.axes:
        t_txt = str(ax.get_title() or "")
        if not t_txt.strip():
            continue
        tbb = ax.title.get_window_extent(rnd)
        if tbb.x0 < 2.0 or tbb.x1 > cw - 2.0:
            clipped_title_axes.append((ax, t_txt))
    title_clip = bool(clipped_title_axes)
    leg_or_hdr_clip = any(
        (bb := leg.get_window_extent(rnd)).x0 < 2.0 or bb.x1 > cw - 2.0
        for leg in list(fig.legends) + ([panel_a_legend] if panel_a_legend is not None else [])
    )

    if (min_x0 < 2.0 or title_clip or leg_or_hdr_clip) and (
        extra_draws < LEFT_RESCUE_MAX_EXTRA_DRAWS
    ):
        need_redraw = False
        if min_x0 < 2.0 and warp_axes:
            budgets: list[float] = []
            for ax in warp_axes:
                ax_min = _min_left_x0([ax], rnd)
                if ax_min < 2.0:
                    max_tick_w = max(
                        (
                            float(t.get_window_extent(rnd).width)
                            for t in ax.get_yticklabels()
                            if t.get_text()
                        ),
                        default=0.0,
                    )
                    budgets.append(max(24.0, max_tick_w - (4.0 - ax_min)))
            probe_tk = next(
                (t for ax in warp_axes for t in ax.get_yticklabels() if t.get_text()),
                None,
            )
            if budgets and probe_tk is not None:
                max_tw = min(budgets)
                probe_artist = _MplText(0.0, 0.0, "", fontproperties=probe_tk.get_fontproperties())
                probe_artist.set_figure(fig)
                for ax, labels in zip(warp_axes, warp_labels_by_ax, strict=True):
                    new_labels: list[str] = []
                    for lbl in labels:
                        m = _LABEL_PREFIX_RE.match(lbl)
                        keep = m.end() if m else min(6, len(lbl))
                        new_labels.append(
                            _truncate_text_to_px(probe_artist, rnd, lbl, keep, max_tw)
                        )
                    if new_labels != labels:
                        ax.set_yticklabels(new_labels, fontsize=yt_fs)
                        truncated = True
                        need_redraw = True
        for t_ax, t_txt in clipped_title_axes:
            cx = 0.5 * (t_ax.bbox.x0 + t_ax.bbox.x1)
            max_ct_w = max(80.0, 2.0 * min(cx - 3.0, (cw - 3.0) - cx))
            p_ct = _MplText(0.0, 0.0, "", fontproperties=t_ax.title.get_fontproperties())
            p_ct.set_figure(fig)
            new_ct = _truncate_text_to_px(p_ct, rnd, t_txt, min(16, len(t_txt)), max_ct_w)
            if new_ct != t_txt:
                t_ax.title.set_text(new_ct)
                truncated = True
                need_redraw = True
        if _fix_headers_and_legends(rnd):
            need_redraw = True
        if need_redraw:
            fig.canvas.draw()
            rnd = fig.canvas.get_renderer()
            extra_draws += 1
            min_x0 = _min_left_x0(fig.axes, rnd)

    rendered_labels = [
        [t.get_text() for t in ax.get_yticklabels()] for ax in warp_axes
    ]
    header_bboxes = [
        tuple(float(v) for v in (bb.x0, bb.y0, bb.x1, bb.y1))
        for artist, _ in header_specs
        if (bb := artist.get_window_extent(rnd)) is not None
    ]
    legend_bboxes = [
        tuple(float(v) for v in (bb.x0, bb.y0, bb.x1, bb.y1))
        for leg in fig.legends
        if (bb := leg.get_window_extent(rnd)) is not None
    ]
    return {
        "left_m": left_m,
        "extra_draws": extra_draws,
        "truncated": truncated,
        "min_x0": min_x0,
        "canvas_width": float(cw),
        "header_bboxes": header_bboxes,
        "legend_bboxes": legend_bboxes,
        "legend1_labels": (
            [t.get_text() for t in fig.legends[0].get_texts()] if fig.legends else []
        ),
        "warp_labels": rendered_labels,
    }


# --- Drawing (matplotlib imported lazily after _cache_chosen) ----------------


def _total_software_events(timeline: Timeline) -> int:
    total = sum(len(arr) for arr in timeline.spans.values())
    total += sum(len(arr) for arr in timeline.issues.values())
    return int(total)


def _draw(
    panels: list[Panel],
    timeline: Timeline,
    probe: ProbeSpec,
    capture: CaptureData | None,
    path: Path,
    notes: Sequence[str] = (),
    hardware: np.ndarray | None = None,
    hardware_why: str | None = None,
    flagged: frozenset[int] = frozenset(),
    curves: Sequence[Any] = (),
    device_name: str | None = None,
    arch: str | None = None,
    hw_freq_hz: int | None = None,
    n_gpus: int = 1,
) -> dict[str, Any]:
    """Render the publication-grade 4-panel overview PNG at 200 DPI."""
    _cache_chosen()
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

    plotted_hw = _prepare_hardware_curves(hardware, curves)
    has_hw = bool(plotted_hw)
    zoom_span = next((p.zoom_span for p in panels if p.zoom_span is not None), None)
    has_async_depth = any(bool(s.segments) for p in panels for s in p.async_strips)
    has_async_pins = any(bool(s.issues) for p in panels for s in p.async_strips)
    has_async_legend = has_async_depth or has_async_pins
    has_right_stats = any(any(s for s in p.right_stats) for p in panels)
    has_async_waits = any(
        len(p.bars) and bool((p.bars["kind"] == WAIT).any())
        for p in panels
        if p.kind != "sm_waterfall"
    )

    colours = _region_colours(probe.regions)
    handles: list[Any] = [
        Patch(
            facecolor=colours[i],
            edgecolor="#334155",
            linewidth=0.45,
            hatch="///" if r.waiting else None,
            label=_label(r) + (FLAGGED if i in flagged else ""),
        )
        for i, r in enumerate(probe.regions)
    ]
    if has_async_waits:
        handles.append(
            Patch(
                facecolor="#334155",
                edgecolor="#0F172A",
                linewidth=0.45,
                label="waiting on an async operation",
            )
        )
    if not handles:
        handles.append(Patch(facecolor="#CBD5E1", edgecolor="#475569", label="CTA active"))

    # Inch-based layout geometry so margins never collide regardless of panel count.
    fig_w = 16.0
    max_leg1_chars = max((len(str(h.get_label())) for h in handles), default=12)
    est_leg1_item_in = max(1.6, max_leg1_chars * 0.085 + 0.55)
    n_leg1_cols = max(1, min(6, len(handles), int((fig_w - 0.6) // est_leg1_item_in)))
    n_leg1_rows = math.ceil(len(handles) / n_leg1_cols)
    n_hw_leg_cols = min(max(1, len(plotted_hw)), 3) if has_hw else 1
    n_hw_leg_rows = math.ceil(len(plotted_hw) / n_hw_leg_cols) if has_hw else 0
    two_row_hw = len(plotted_hw) >= 3

    header_in = 0.82  # top padding + main title + subtitle
    if has_hw and notes:
        header_in += 0.22 * len(notes) + 0.06
    header_in += 0.28 * n_leg1_rows + 0.14  # Legend 1
    if has_async_legend:
        header_in += 0.42  # Legend 2
    if has_hw:
        header_in += 0.26 * n_hw_leg_rows + 0.56  # Panel A title + external legend
    else:
        header_in += 0.20

    panel_heights: list[float] = []
    panel_a_h = 2.35 if has_hw else (0.70 + 0.22 * len(notes))
    panel_heights.append(panel_a_h)
    for p in panels:
        if p.kind == "sm_waterfall":
            panel_heights.append(max(1.85, min(3.3, 0.035 * len(p.rows) + 1.45)))
        else:
            panel_heights.append(max(2.0, min(5.0, 0.34 * max(1, len(p.rows)) + 0.85)))

    gap_in = 0.82
    card_h_in = (0.86 if two_row_hw else 0.52) if has_hw else 0.0
    footer_in = (0.64 + card_h_in + 0.16) if has_hw else 0.60

    fig_h = header_in + sum(panel_heights) + gap_in * max(0, len(panel_heights) - 1) + footer_in

    # Initial left / right margins
    warp_panels = [p for p in panels if p.kind != "sm_waterfall"]
    max_lbl_len = max(
        (len(lbl) for p in warp_panels for lbl in p.rows),
        default=8,
    )
    left_m = max(LEFT_M_MIN, min(LEFT_M_INIT_MAX, 0.058 + 0.0053 * max_lbl_len))
    right_m = 0.77 if has_right_stats else 0.96
    top_m = 1.0 - header_in / fig_h
    bottom_m = footer_in / fig_h
    avg_panel_h = sum(panel_heights) / len(panel_heights)
    hspace = gap_in / max(avg_panel_h, 0.5)

    figure = Figure(figsize=(fig_w, fig_h), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(panel_heights), 1, height_ratios=panel_heights, squeeze=False)[:, 0]
    figure.subplots_adjust(
        left=left_m, right=right_m, top=top_m, bottom=bottom_m, hspace=hspace
    )

    # --- Top Main Title, Subtitle, Notes & Double Centered Legends ---
    panel_b = panels[0]
    dur_us = panel_b.span[1] - panel_b.span[0]
    n_sms_disp = len(panel_b.rows)
    wpc = timeline.warps_per_cta
    dev_part = f" ({device_name})" if device_name else ""
    gpu_part = f" · {n_gpus} GPUs" if n_gpus > 1 else ""
    main_suffix = f" — {dur_us:,.1f} µs · {n_sms_disp} Physical SMs{gpu_part}"
    main_title = f"{probe.kernel}{dev_part}{main_suffix}"

    sub_parts: list[str] = []
    if arch:
        sub_parts.append(arch)
    sub_parts.append(f"{n_sms_disp} SMs × {wpc} warps/CTA")
    sub_parts.append(f"{_total_software_events(timeline):,} software events")
    if has_hw and hw_freq_hz and hw_freq_hz > 0:
        sub_parts.append(f"{hw_freq_hz / 1000:.0f} kHz HW metrics")
    subtitle = " · ".join(sub_parts)

    header_specs: list[tuple[Any, str]] = []
    cursor_in = 0.22
    title_art = figure.text(
        0.5,
        1.0 - cursor_in / fig_h,
        main_title,
        ha="center",
        va="top",
        fontsize=14.0,
        fontweight="bold",
        color="#0F172A",
    )
    header_specs.append((title_art, main_suffix))
    cursor_in += 0.34
    sub_art = figure.text(
        0.5,
        1.0 - cursor_in / fig_h,
        subtitle,
        ha="center",
        va="top",
        fontsize=9.2,
        color="#475569",
    )
    header_specs.append((sub_art, ""))
    cursor_in += 0.26

    if has_hw and notes:
        for note in notes:
            note_art = figure.text(
                0.5,
                1.0 - cursor_in / fig_h,
                f"note: {note}",
                ha="center",
                va="top",
                fontsize=8.2,
                color="#92400E",
            )
            header_specs.append((note_art, ""))
            cursor_in += 0.22
        cursor_in += 0.06

    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0 - cursor_in / fig_h),
        ncols=n_leg1_cols,
        frameon=False,
        fontsize=8.4,
        handlelength=1.6,
        columnspacing=1.3,
    )
    cursor_in += 0.28 * n_leg1_rows + 0.14

    if has_async_legend:
        async_handles: list[Any] = []
        if has_async_pins:
            async_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="v",
                    color=ASYNC_PIN_COLOR,
                    markerfacecolor=ASYNC_PIN_COLOR,
                    markeredgecolor="#FFFFFF",
                    markeredgewidth=0.5,
                    markersize=6.5,
                    linewidth=0.8,
                    label="Async Issue",
                )
            )
        if has_async_depth:
            async_handles.extend(
                Patch(
                    facecolor=col,
                    edgecolor="#475569",
                    linewidth=0.5,
                    label=lbl,
                )
                for lbl, col in ASYNC_DEPTH_STOPS
            )
        figure.legend(
            handles=async_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.0 - cursor_in / fig_h),
            ncols=len(async_handles),
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            fontsize=8.0,
            handlelength=1.3,
            columnspacing=1.1,
        )

    # --- Panel A: Hardware Utilization Curves ---
    if has_hw:
        _draw_curves(axes[0], plotted_hw, panel_b.span, zoom_span=zoom_span)
    else:
        axes[0].axis("off")
        lines = header(capture, list(notes), hardware_why)
        axes[0].text(
            0.0,
            0.5,
            "\n".join(lines),
            va="center",
            ha="left",
            fontsize=8.8,
            color="#334155",
        )

    # --- Panels B, C, (D) ---
    yt_fs = 8.2
    warp_axes: list[Any] = []
    warp_labels_by_ax: list[list[str]] = []
    for ax, panel in zip(axes[1:], panels, strict=True):
        if panel.kind == "sm_waterfall":
            _draw_panel_b(ax, panel)
        else:
            _draw_warp_panel(
                ax,
                panel,
                probe,
                colours,
                is_zoom=(panel.kind == "zoom"),
                yt_fs=yt_fs,
            )
            warp_axes.append(ax)
            warp_labels_by_ax.append(list(panel.rows))

    # --- Bottom Rounded Hardware Summary Card ---
    hw_card_drawn = False
    if has_hw:
        _draw_hw_summary_card(
            figure,
            FancyBboxPatch,
            Rectangle,
            plotted_hw,
            panel_b.span[1],
            fig_w,
            fig_h,
            card_h_in,
            two_row_hw,
        )
        hw_card_drawn = True

    # --- Dynamic layout rescue (anti-clipping for warp roles, headers & legends) ---
    panel_a_leg = axes[0].get_legend() if has_hw else None
    rescue = _apply_left_margin_rescue(
        figure,
        left_m,
        warp_axes,
        warp_labels_by_ax,
        yt_fs,
        header_specs=header_specs,
        panel_a_legend=panel_a_leg,
    )
    rnd = figure.canvas.get_renderer()
    if has_hw and panel_a_leg is not None:
        leg_bb = panel_a_leg.get_window_extent(rnd)
        rescue["panel_a_legend_y0"] = float(leg_bb.y0)
        rescue["panel_a_axes_y1"] = float(axes[0].bbox.y1)
        rescue["panel_a_legend_labels"] = [t.get_text() for t in panel_a_leg.get_texts()]
    rescue["hw_card_drawn"] = hw_card_drawn
    rescue["hw_curves"] = [c.name for c in plotted_hw]
    rescue["main_title"] = str(title_art.get_text())
    rescue["subtitle"] = str(sub_art.get_text())

    figure.savefig(path, dpi=DPI)
    return rescue


def _draw_curves(
    ax: Any,
    plotted: Sequence[PlottedCurve],
    span: tuple[float, float],
    zoom_span: tuple[float, float] | None = None,
) -> None:
    """Panel A: aligned hardware utilization curves with external top legend."""
    peak_max = 100.0
    for curve in plotted:
        ax.plot(
            curve.times_us,
            curve.values,
            color=curve.color,
            linestyle=curve.linestyle,
            linewidth=curve.linewidth,
            label=curve.label,
            zorder=3,
        )
        if curve.peak > peak_max:
            peak_max = curve.peak
    ax.axhline(100.0, color="#64748B", linestyle="--", linewidth=0.8, alpha=0.8, zorder=1)
    if span[1] > span[0]:
        ax.axvline(span[1], color="#475569", linestyle="--", linewidth=0.9, alpha=0.85, zorder=2)
    if zoom_span is not None:
        z0, z1 = zoom_span
        ax.axvspan(
            z0,
            z1,
            facecolor=ZOOM_FILL,
            edgecolor=ZOOM_MAGENTA,
            alpha=0.28,
            linestyle="--",
            linewidth=1.15,
            zorder=2.5,
        )
        ax.axvline(z0, color=ZOOM_MAGENTA, linestyle="--", linewidth=1.0, zorder=4)
        ax.axvline(z1, color=ZOOM_MAGENTA, linestyle="--", linewidth=1.0, zorder=4)
    if span[1] > span[0]:
        ax.set_xlim(*span)
    else:
        ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-4.0, max(108.0, peak_max * 1.08))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="both", labelsize=8.0)
    ax.set_ylabel("Utilization (%)", fontsize=8.8, fontweight="bold", color="#1E293B")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.6, alpha=0.85)
    for spine in ("top", "right"):
        ax.spines[spine].set_color("#CBD5E1")
    n_cols = min(max(1, len(plotted)), 3)
    n_rows = math.ceil(len(plotted) / n_cols)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        fontsize=8.4,
        ncols=n_cols,
        handlelength=2.1,
        columnspacing=1.4,
    )
    ax.set_title(
        "(A) Aligned Hardware Utilization Curves",
        loc="center",
        fontsize=10.2,
        fontweight="bold",
        color="#0F172A",
        pad=14 + 16 * n_rows,
    )


def _draw_panel_b(ax: Any, panel: Panel) -> None:
    """Panel B: all physical SMs color stage waterfall rendered via imshow."""
    from matplotlib.patches import Rectangle

    if (
        panel.raster is not None
        and panel.raster_extent is not None
        and panel.raster_extent[1] > panel.raster_extent[0]
    ):
        ax.imshow(
            panel.raster,
            aspect="auto",
            interpolation="nearest",
            extent=panel.raster_extent,
            zorder=2,
        )
    n_rows = len(panel.rows)
    if panel.span[1] > panel.span[0]:
        ax.axvline(
            panel.span[1], color="#475569", linestyle="--", linewidth=0.9, alpha=0.85, zorder=3
        )
    if panel.zoom_span is not None and n_rows > 0:
        z0, z1 = panel.zoom_span
        ax.add_patch(
            Rectangle(
                (z0, -0.5),
                max(z1 - z0, 1e-6),
                n_rows,
                facecolor="none",
                edgecolor=ZOOM_MAGENTA,
                linestyle="--",
                linewidth=1.35,
                zorder=5,
            )
        )
    ax.set_ylim(max(n_rows, 1) - 0.5, -0.5)
    if n_rows > 0:
        step = max(1, n_rows // 10)
        ax.set_yticks(range(0, n_rows, step), panel.rows[::step], fontsize=7.8)
    else:
        ax.set_yticks([])
    if panel.span[1] > panel.span[0]:
        ax.set_xlim(*panel.span)
    else:
        ax.set_xlim(0.0, 1.0)
    ax.tick_params(axis="x", labelsize=8.0)
    ax.set_ylabel(panel.y_label, fontsize=8.8, fontweight="bold", color="#1E293B")
    for spine in ("top", "right"):
        ax.spines[spine].set_color("#CBD5E1")
    ax.set_title(
        panel.title,
        loc="center",
        fontsize=10.2,
        fontweight="bold",
        color="#0F172A",
        pad=6,
    )


def _draw_warp_panel(
    ax: Any,
    panel: Panel,
    probe: ProbeSpec,
    colours: list[tuple[float, float, float]],
    *,
    is_zoom: bool,
    yt_fs: float,
) -> None:
    """Panel C (full duration) and Panel D (micro-zoom) shared warp renderer."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle

    n_rows = len(panel.rows)
    strip_by_row = {s.row: s for s in panel.async_strips}
    bars = panel.bars
    x0_ax, x1_ax = panel.span
    x_span = max(x1_ax - x0_ax, 1e-9)

    # Subtle row separator gridlines
    for r in range(n_rows):
        ax.axhline(r + 0.5, color="#F1F5F9", linewidth=0.5, zorder=0.5)

    # 1. Main region bars & async waits (upper sub-track when row also has an async strip)
    if len(bars):
        for level in np.unique(bars["level"]):
            for kind in np.unique(bars["kind"][(bars["level"] == level) & (bars["kind"] >= 0)]):
                these = bars[(bars["level"] == level) & (bars["kind"] == kind)]
                hatch = "///" if probe.regions[kind].waiting else None
                for row_id in np.unique(these["row"]).tolist():
                    sub = these[these["row"] == row_id]
                    if row_id in strip_by_row and not strip_by_row[row_id].pure_async:
                        h = max(0.14, 0.42 - 0.09 * int(level))
                        y_center = row_id - 0.18
                    else:
                        h = max(0.24, 0.74 - 0.16 * int(level))
                        y_center = float(row_id)
                    ax.broken_barh(
                        list(zip(sub["start"], sub["end"] - sub["start"], strict=True)),
                        (y_center - h / 2.0, h),
                        facecolors=colours[kind],
                        edgecolors="#334155" if is_zoom else "none",
                        linewidth=0.25 if is_zoom else 0.0,
                        hatch=hatch,
                        zorder=2.0 + 0.1 * int(level),
                    )
        waits = bars[bars["kind"] == WAIT]
        if len(waits):
            for row_id in np.unique(waits["row"]).tolist():
                sub = waits[waits["row"] == row_id]
                if row_id in strip_by_row and not strip_by_row[row_id].pure_async:
                    h, y_center = 0.20, row_id - 0.18
                else:
                    h, y_center = 0.28, float(row_id)
                ax.broken_barh(
                    list(zip(sub["start"], sub["end"] - sub["start"], strict=True)),
                    (y_center - h / 2.0, h),
                    facecolors="#334155",
                    linewidth=0,
                    zorder=3.0,
                )

    # 2. Lower async depth strip + adaptive LOD green ▼ issue pins
    pin_stems: list[list[tuple[float, float]]] = []
    pin_x: list[float] = []
    pin_y: list[float] = []
    tick_segs: list[list[tuple[float, float]]] = []

    min_pin_gap_us = x_span * ((10.5 if is_zoom else 26.0) / 2200.0)
    min_tick_gap_us = x_span * (3.0 / 2200.0)

    for strip in panel.async_strips:
        r = strip.row
        if strip.pure_async:
            y_top, y_bot = r - 0.34, r + 0.34
        else:
            y_top, y_bot = r + 0.07, r + 0.39
        sub_h = y_bot - y_top
        # Pale background rail across active span (only when depth segments exist)
        if strip.segments:
            ax.broken_barh(
                [(x0_ax, x1_ax - x0_ax)],
                (y_top, sub_h),
                facecolors=ASYNC_RAIL_BG,
                edgecolors=ASYNC_RAIL_EDGE,
                linewidth=0.35,
                zorder=1.5,
            )
        # Depth-colored segments
        by_col: dict[str, list[tuple[float, float]]] = {}
        for s0, s1, d in strip.segments:
            a, b = max(x0_ax, s0), min(x1_ax, s1)
            if b <= a:
                continue
            col = _depth_color(d)
            by_col.setdefault(col, []).append((a, b - a))
            if is_zoom:
                seg_px = ((b - a) / x_span) * 2200.0
                need_px = 18.0 + (7.0 if d >= 10 else 0.0)
                if seg_px >= need_px:
                    rr, gg, bb = _hex_to_rgb_u8(col)
                    lum = 0.299 * rr + 0.587 * gg + 0.114 * bb
                    t_col = "#FFFFFF" if lum < 145.0 else "#0F172A"
                    ax.text(
                        0.5 * (a + b),
                        0.5 * (y_top + y_bot),
                        str(d),
                        ha="center",
                        va="center",
                        fontsize=6.6,
                        fontweight="bold",
                        color=t_col,
                        zorder=4.8,
                        clip_on=True,
                    )
        for col, spans in by_col.items():
            ax.broken_barh(spans, (y_top, sub_h), facecolors=col, linewidth=0.0, zorder=2.5)

        # Adaptive LOD green ▼ issue pins
        ts_all = strip.issues
        if ts_all:
            gaps = sorted(ts_all[i] - ts_all[i - 1] for i in range(1, len(ts_all)))
            med_gap = gaps[len(gaps) // 2] if gaps else x_span
            dense = (len(ts_all) > (120 if is_zoom else 40)) or (med_gap < min_pin_gap_us)
            stem_top = y_top if strip.pure_async else (y_top - 0.04)
            marker_y = y_top + (0.02 if strip.pure_async else -0.02)
            tick_bot = y_top + sub_h * 0.48
            last_pin_t = -math.inf
            last_tick_t = -math.inf
            placed_pins = 0
            pin_cap = 120 if is_zoom else 45
            for idx_t, t_val in enumerate(ts_all):
                is_head = (idx_t == 0) or (
                    (t_val - ts_all[idx_t - 1]) > max(2.2 * med_gap, min_pin_gap_us)
                )
                can_pin = (t_val - last_pin_t) >= min_pin_gap_us * 0.92
                if placed_pins < pin_cap and can_pin and ((not dense) or is_zoom or is_head):
                    pin_stems.append([(t_val, stem_top), (t_val, y_bot)])
                    pin_x.append(t_val)
                    pin_y.append(marker_y)
                    last_pin_t = t_val
                    last_tick_t = t_val
                    placed_pins += 1
                elif (t_val - last_tick_t) >= min_tick_gap_us:
                    tick_segs.append([(t_val, y_top), (t_val, tick_bot)])
                    last_tick_t = t_val

    if tick_segs:
        ax.add_collection(
            LineCollection(
                tick_segs, colors=ASYNC_PIN_COLOR, linewidths=0.45, alpha=0.65, zorder=3.8
            )
        )
    if pin_stems:
        ax.add_collection(
            LineCollection(
                pin_stems, colors=ASYNC_PIN_COLOR, linewidths=0.75, alpha=0.9, zorder=4.2
            )
        )
        ax.scatter(
            pin_x,
            pin_y,
            marker="v",
            s=30 if is_zoom else 20,
            color=ASYNC_PIN_COLOR,
            edgecolors="#FFFFFF",
            linewidths=0.45,
            zorder=4.5,
            clip_on=True,
        )

    # 3. Right-side per-warp summary statistics column
    for r, stat in enumerate(panel.right_stats):
        if stat:
            ax.text(
                1.012,
                r,
                stat,
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=7.4,
                fontweight="bold",
                color="#1E293B",
                clip_on=False,
            )

    # 4. Panel C kernel-end dashed line & synchronized magenta zoom box
    if not is_zoom and panel.span[1] > panel.span[0]:
        ax.axvline(
            panel.span[1], color="#475569", linestyle="--", linewidth=0.9, alpha=0.85, zorder=3
        )
    if not is_zoom and panel.zoom_span is not None and n_rows > 0:
        z0, z1 = panel.zoom_span
        ax.add_patch(
            Rectangle(
                (z0, -0.5),
                max(z1 - z0, 1e-6),
                n_rows,
                facecolor="none",
                edgecolor=ZOOM_MAGENTA,
                linestyle="--",
                linewidth=1.35,
                zorder=5,
            )
        )

    ax.set_ylim(max(n_rows, 1) - 0.5, -0.5)
    if n_rows > 0:
        ax.set_yticks(range(n_rows), panel.rows, fontsize=yt_fs)
    else:
        ax.set_yticks([])
    if panel.span[1] > panel.span[0]:
        ax.set_xlim(*panel.span)
    else:
        ax.set_xlim(0.0, 1.0)
    ax.tick_params(axis="x", labelsize=8.0)
    ax.set_ylabel(panel.y_label, fontsize=8.8, fontweight="bold", color="#1E293B")
    ax.set_xlabel(panel.x_label, fontsize=8.5, fontweight="bold", color="#1E293B")
    for spine in ("top", "right"):
        ax.spines[spine].set_color("#CBD5E1")
    ax.set_title(
        panel.title,
        loc="center",
        fontsize=10.0,
        fontweight="bold",
        color="#880E4F" if is_zoom else "#0F172A",
        pad=6,
    )


def _draw_hw_summary_card(
    fig: Any,
    fancy_box_cls: Any,
    rect_cls: Any,
    plotted: Sequence[PlottedCurve],
    dur_us: float,
    fig_w: float,
    fig_h: float,
    card_h_in: float,
    two_row: bool,
) -> None:
    """Draw the bottom rounded Hardware Summary Card with colored swatches & peak/mean."""
    box_x0 = 0.025
    box_x1 = 0.975
    box_w = box_x1 - box_x0
    box_y0 = 0.16 / fig_h
    box_h = max(0.032, card_h_in / fig_h)
    fig.patches.append(
        fancy_box_cls(
            (box_x0, box_y0),
            box_w,
            box_h,
            boxstyle="round,pad=0.004,rounding_size=0.007",
            transform=fig.transFigure,
            facecolor="#F8FAFC",
            edgecolor="#334155",
            linewidth=1.35,
            zorder=10,
        )
    )
    hdr_txt = f"Hardware Summary (0–{dur_us:,.1f} µs):"
    sw_w = 0.011
    sw_h = min(box_h * (0.30 if two_row else 0.45), (sw_w * fig_w) / fig_h)
    if two_row:
        y_r1 = box_y0 + 0.72 * box_h
        y_r2 = box_y0 + 0.27 * box_h
        fig.text(
            box_x0 + 0.012,
            y_r1,
            hdr_txt,
            ha="left",
            va="center",
            fontsize=10.8,
            fontweight="bold",
            color="#0F172A",
            zorder=11,
        )
        n_r1 = 1 if len(plotted) == 3 else 2
        r1_items = plotted[:n_r1]
        r2_items = plotted[n_r1:]
        r1_xs = [0.40] if n_r1 == 1 else [0.35, 0.67]
        for ix, item in zip(r1_xs, r1_items, strict=True):
            fig.patches.append(
                rect_cls(
                    (ix, y_r1 - 0.5 * sw_h),
                    sw_w,
                    sw_h,
                    transform=fig.transFigure,
                    facecolor=item.color,
                    edgecolor="#0F172A",
                    linewidth=0.65,
                    zorder=11,
                )
            )
            fig.text(
                ix + sw_w + 0.006,
                y_r1,
                f"{item.short}: peak {item.peak:.1f}%, mean {item.mean:.1f}%",
                ha="left",
                va="center",
                fontsize=10.2,
                fontweight="bold",
                color="#1E293B",
                zorder=11,
            )
        r2_x0 = box_x0 + 0.012
        r2_slot = ((box_x1 - 0.012) - r2_x0) / max(1, len(r2_items))
        for idx, item in enumerate(r2_items):
            ix = r2_x0 + idx * r2_slot
            fig.patches.append(
                rect_cls(
                    (ix, y_r2 - 0.5 * sw_h),
                    sw_w,
                    sw_h,
                    transform=fig.transFigure,
                    facecolor=item.color,
                    edgecolor="#0F172A",
                    linewidth=0.65,
                    zorder=11,
                )
            )
            fig.text(
                ix + sw_w + 0.006,
                y_r2,
                f"{item.short}: peak {item.peak:.1f}%, mean {item.mean:.1f}%",
                ha="left",
                va="center",
                fontsize=10.2,
                fontweight="bold",
                color="#1E293B",
                zorder=11,
            )
    else:
        yc = box_y0 + 0.5 * box_h
        fig.text(
            box_x0 + 0.012,
            yc,
            hdr_txt,
            ha="left",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#0F172A",
            zorder=11,
        )
        items_x0 = box_x0 + 0.31
        slot = max(0.10, (box_x1 - 0.012) - items_x0) / max(1, len(plotted))
        for idx, item in enumerate(plotted):
            ix = items_x0 + idx * slot
            fig.patches.append(
                rect_cls(
                    (ix, yc - 0.5 * sw_h),
                    sw_w,
                    sw_h,
                    transform=fig.transFigure,
                    facecolor=item.color,
                    edgecolor="#0F172A",
                    linewidth=0.65,
                    zorder=11,
                )
            )
            fig.text(
                ix + sw_w + 0.006,
                yc,
                f"{item.short}: peak {item.peak:.1f}%, mean {item.mean:.1f}%",
                ha="left",
                va="center",
                fontsize=10.0,
                fontweight="bold",
                color="#1E293B",
                zorder=11,
            )
