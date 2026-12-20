"""Text, ticks, margins and legend layout.

Responsible for: formatting durations and row labels, choosing tick labels and font
sizes, measuring and rescuing the left margin, and fitting/packing legend swatches.
Not responsible for: deciding what a panel shows, or drawing hardware curves.
"""

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from weaveprof.export import warp_roles_of
from weaveprof.export._async import (
    AsyncStrip,
    _async_wait_ops_by_warp,
    _is_explicit_idle,
)
from weaveprof.formats.probe import ProbeSpec
from weaveprof.model import (
    Timeline,
)

FIG_W = 16.0


DPI = 200


_LAYOUT_FIG_W = 16.0


_LAYOUT_DPI = 200


WHY_CHARS = 160


FLAGGED = " *"


LEFT_M_MIN = 0.080


LEFT_M_INIT_MAX = 0.215


LEFT_M_MAX = 0.35


RIGHT_M = 0.96


LEFT_RESCUE_MAX_EXTRA_DRAWS = 2


MIN_YTICK_GAP_PX = 2.0


LEGEND_FILTER_MIN_REGIONS = 6  # <= 6 declared regions are already compact; keep every swatch


LEGEND_MIN_VISIBLE_SHARE = 0.015  # collapse <1.5% minor stages into one muted chip when >6 regions


_LEGEND_SHARE_EPS = 1e-9  # IEEE-754 guard so exact 0.815 - 0.800 (1.5%) passes >= threshold


_LABEL_PREFIX_RE = re.compile(r"^(?:(?:CTA\s+\S+|Slot\s+\d+)\s*·\s*)?W\d+(?:\s*·\s*)")


_WARP_TOKEN_RE = re.compile(r"^(?:(CTA\s+\S+|Slot\s+\d+)\s*·\s*)?(W(\d+))\b")


_COMPUTE_PREFIX_RE = re.compile(r"^compute\s*(?:—|-|:)\s*", re.IGNORECASE)


_SCALE_MULT_RE = re.compile(
    r"(?<![A-Za-z0-9_])[x×]\d+(?:\.\d+)?(?![A-Za-z0-9_])", re.IGNORECASE
)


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


def _format_role_summary(unique_roles: Sequence[str]) -> str:
    if not unique_roles:
        return ""
    joined = ", ".join(unique_roles)
    if len(joined) <= 46:
        return f" ({joined})"
    return f" ({len(unique_roles)} roles)"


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
