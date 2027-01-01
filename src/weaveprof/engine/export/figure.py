"""The publication overview figure: layout, composition and the public entry points.

Responsible for: one static publication-grade multi-panel picture combining aligned
hardware utilization curves (Panel A), an exact per-SM concurrency strip plus
role-balanced dominant-stage waterfall (Panel B), a representative physical core's
full-life warp timeline (Panel C), and a deterministic single-CTA micro-zoom view
(Panel D), plus a compact bottom hardware summary card.
Not responsible for: choosing which SM and CTA to enlarge (the package) or defining
hardware vendor details (passed in via duck-typed metadata).

The cohesive internals live in sibling modules: `_colors` (palette), `_typography`
(text/margins/legends), `_async` (issue/wait analysis), `_panel_b` (panel data model and
Panel B), `_power` (Panel A and the hardware card), `_zoom` (warp views and zoom choice).
Every name they own is re-exported here, so `figure.<name>` keeps working unchanged.

Without hardware data the figure shows the software timeline only and says why. A curve
is never synthesised.

Two steps: `layout` turns the timeline into panels of bars, per-SM aggregated raster
bitmaps, async strips, rows and ticks (plain data, tested without drawing); `write` draws
them at 260 DPI and returns structured `panel_c` / `panel_d` metadata (retaining
`zoom_cta` / `zoom_reason` for compatibility).
"""

import math
import os
import textwrap
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.engine.export import Selection, cta_spans
from weaveprof.engine.export._async import AsyncStrip as AsyncStrip
from weaveprof.engine.export._async import _analyze_async_ops as _analyze_async_ops
from weaveprof.engine.export._async import _async_op_name as _async_op_name
from weaveprof.engine.export._async import _async_wait_ops_by_warp as _async_wait_ops_by_warp
from weaveprof.engine.export._async import _AsyncAnalysis as _AsyncAnalysis
from weaveprof.engine.export._async import _compute_depth_segments as _compute_depth_segments
from weaveprof.engine.export._async import _dedup_times as _dedup_times
from weaveprof.engine.export._async import _is_explicit_idle as _is_explicit_idle
from weaveprof.engine.export._async import _merge_cta_depth_segments as _merge_cta_depth_segments
from weaveprof.engine.export._async import _merge_rail_spans as _merge_rail_spans
from weaveprof.engine.export._async import _merged_intervals_us as _merged_intervals_us
from weaveprof.engine.export._async import _PairedIssue as _PairedIssue
from weaveprof.engine.export._async import _reconstruct_async_strips as _reconstruct_async_strips
from weaveprof.engine.export._colors import _ASYNC_DEPTH_TABLE as _ASYNC_DEPTH_TABLE
from weaveprof.engine.export._colors import _CATEGORY_ALIASES as _CATEGORY_ALIASES
from weaveprof.engine.export._colors import _FALLBACK_HEX as _FALLBACK_HEX
from weaveprof.engine.export._colors import _NAME_FAMILY_RULES as _NAME_FAMILY_RULES
from weaveprof.engine.export._colors import _ROLE_FAMILY_RULES as _ROLE_FAMILY_RULES
from weaveprof.engine.export._colors import _SEMANTIC_SHADES as _SEMANTIC_SHADES

# Re-exported so `figure.<name>` keeps working for callers and tests.
from weaveprof.engine.export._colors import ASYNC_DEPTH_STOPS as ASYNC_DEPTH_STOPS
from weaveprof.engine.export._colors import ASYNC_PIN_COLOR as ASYNC_PIN_COLOR
from weaveprof.engine.export._colors import ASYNC_RAIL_BG as ASYNC_RAIL_BG
from weaveprof.engine.export._colors import ASYNC_RAIL_EDGE as ASYNC_RAIL_EDGE
from weaveprof.engine.export._colors import CLOCK_COLOR as CLOCK_COLOR
from weaveprof.engine.export._colors import PANEL_B_UNOBSERVED_RGB as PANEL_B_UNOBSERVED_RGB
from weaveprof.engine.export._colors import PANEL_B_WAIT_RGB as PANEL_B_WAIT_RGB
from weaveprof.engine.export._colors import POWER_COLOR as POWER_COLOR
from weaveprof.engine.export._colors import UNOBSERVED_BG as UNOBSERVED_BG
from weaveprof.engine.export._colors import ZOOM_ACCENT as ZOOM_ACCENT
from weaveprof.engine.export._colors import ZOOM_FILL as ZOOM_FILL
from weaveprof.engine.export._colors import _colours as _colours
from weaveprof.engine.export._colors import _depth_color as _depth_color
from weaveprof.engine.export._colors import _has_neighbor_clash as _has_neighbor_clash
from weaveprof.engine.export._colors import _hex_to_rgb_f as _hex_to_rgb_f
from weaveprof.engine.export._colors import _hex_to_rgb_u8 as _hex_to_rgb_u8
from weaveprof.engine.export._colors import _hue_deg as _hue_deg
from weaveprof.engine.export._colors import _hue_dist_deg as _hue_dist_deg
from weaveprof.engine.export._colors import _is_non_grey_rgb as _is_non_grey_rgb
from weaveprof.engine.export._colors import _lab_delta_e as _lab_delta_e
from weaveprof.engine.export._colors import _region_colours as _region_colours
from weaveprof.engine.export._colors import _region_family as _region_family
from weaveprof.engine.export._colors import _region_hex_colours as _region_hex_colours
from weaveprof.engine.export._colors import _rgb_f_to_hex as _rgb_f_to_hex
from weaveprof.engine.export._colors import _srgb_to_lab as _srgb_to_lab
from weaveprof.engine.export._colors import _synth_non_grey_hex as _synth_non_grey_hex
from weaveprof.engine.export._colors import _tokenize_ident as _tokenize_ident
from weaveprof.engine.export._colors import _wait_hsl_neighbors as _wait_hsl_neighbors
from weaveprof.engine.export._panel_b import _FOLDED_CTA_BATCH as _FOLDED_CTA_BATCH
from weaveprof.engine.export._panel_b import _STAGE_PRIORITY as _STAGE_PRIORITY
from weaveprof.engine.export._panel_b import BAR as BAR
from weaveprof.engine.export._panel_b import PANEL_B_COARSE_BINS as PANEL_B_COARSE_BINS
from weaveprof.engine.export._panel_b import PANEL_B_FLICKER_THRESHOLD as PANEL_B_FLICKER_THRESHOLD
from weaveprof.engine.export._panel_b import PANEL_B_IMG_W as PANEL_B_IMG_W
from weaveprof.engine.export._panel_b import PANEL_B_MAX_SUBLANES as PANEL_B_MAX_SUBLANES
from weaveprof.engine.export._panel_b import PANEL_B_WAIT_DOM_RATIO as PANEL_B_WAIT_DOM_RATIO
from weaveprof.engine.export._panel_b import PANEL_C_DENSE_BINS as PANEL_C_DENSE_BINS
from weaveprof.engine.export._panel_b import PANEL_C_DENSE_MAX_MED_PX as PANEL_C_DENSE_MAX_MED_PX
from weaveprof.engine.export._panel_b import PANEL_C_DENSE_MIN_BARS as PANEL_C_DENSE_MIN_BARS
from weaveprof.engine.export._panel_b import PANEL_C_FOLD_THRESHOLD as PANEL_C_FOLD_THRESHOLD
from weaveprof.engine.export._panel_b import PANEL_C_PER_CTA_MAX as PANEL_C_PER_CTA_MAX
from weaveprof.engine.export._panel_b import TICK as TICK
from weaveprof.engine.export._panel_b import WAIT as WAIT
from weaveprof.engine.export._panel_b import GpuOverviewRow as GpuOverviewRow
from weaveprof.engine.export._panel_b import MultiGpuOverview as MultiGpuOverview
from weaveprof.engine.export._panel_b import Panel as Panel
from weaveprof.engine.export._panel_b import _accumulate_intervals as _accumulate_intervals
from weaveprof.engine.export._panel_b import (
    _aggregate_dense_row_bars as _aggregate_dense_row_bars,
)
from weaveprof.engine.export._panel_b import (
    _aggregate_dense_row_ribbon as _aggregate_dense_row_ribbon,
)
from weaveprof.engine.export._panel_b import (
    _aggregate_dominant_stages as _aggregate_dominant_stages,
)
from weaveprof.engine.export._panel_b import _build_folded_cta_bars as _build_folded_cta_bars
from weaveprof.engine.export._panel_b import _build_panel_b_raster as _build_panel_b_raster
from weaveprof.engine.export._panel_b import _collector_gpu_offsets_us as _collector_gpu_offsets_us
from weaveprof.engine.export._panel_b import _compute_lane_weights as _compute_lane_weights
from weaveprof.engine.export._panel_b import _depth as _depth
from weaveprof.engine.export._panel_b import _draw_multi_gpu_panel as _draw_multi_gpu_panel
from weaveprof.engine.export._panel_b import _draw_panel_b as _draw_panel_b
from weaveprof.engine.export._panel_b import _draw_zoom_box as _draw_zoom_box
from weaveprof.engine.export._panel_b import _eff_xlim as _eff_xlim
from weaveprof.engine.export._panel_b import _every_sm as _every_sm
from weaveprof.engine.export._panel_b import _exclusive_region_grid as _exclusive_region_grid
from weaveprof.engine.export._panel_b import _executions as _executions
from weaveprof.engine.export._panel_b import (
    _flatten_and_segment_row_bars as _flatten_and_segment_row_bars,
)
from weaveprof.engine.export._panel_b import _gpu_sort_key as _gpu_sort_key
from weaveprof.engine.export._panel_b import _matches_kernel_name as _matches_kernel_name
from weaveprof.engine.export._panel_b import _no_ticks as _no_ticks
from weaveprof.engine.export._panel_b import _pack_iv_batch as _pack_iv_batch
from weaveprof.engine.export._panel_b import _panel_b_flicker_rate as _panel_b_flicker_rate
from weaveprof.engine.export._panel_b import _places as _places
from weaveprof.engine.export._panel_b import (
    _proportional_pixel_heights as _proportional_pixel_heights,
)
from weaveprof.engine.export._panel_b import _ribbon_target_height_px as _ribbon_target_height_px
from weaveprof.engine.export._panel_b import _sm_cta_set as _sm_cta_set
from weaveprof.engine.export._panel_b import _smooth_panel_b_noisy_sms as _smooth_panel_b_noisy_sms
from weaveprof.engine.export._panel_b import (
    _subtract_sorted_intervals as _subtract_sorted_intervals,
)
from weaveprof.engine.export._panel_b import _sweep_sm_cta_peaks as _sweep_sm_cta_peaks
from weaveprof.engine.export._panel_b import (
    _timeline_gpu_overview_stats as _timeline_gpu_overview_stats,
)
from weaveprof.engine.export._panel_b import _timeline_gpu_segments as _timeline_gpu_segments
from weaveprof.engine.export._power import CLOCK_CURVE as CLOCK_CURVE
from weaveprof.engine.export._power import CLOCK_MAX_CURVE as CLOCK_MAX_CURVE
from weaveprof.engine.export._power import CLOCK_STRIP_H_IN as CLOCK_STRIP_H_IN
from weaveprof.engine.export._power import POWER_CURVE as POWER_CURVE
from weaveprof.engine.export._power import POWER_STRIP_H_IN as POWER_STRIP_H_IN
from weaveprof.engine.export._power import PlottedCurve as PlottedCurve
from weaveprof.engine.export._power import _bin_curve_for_display as _bin_curve_for_display
from weaveprof.engine.export._power import _curve_style as _curve_style
from weaveprof.engine.export._power import _distinct_rates as _distinct_rates
from weaveprof.engine.export._power import _draw_clock_strip as _draw_clock_strip
from weaveprof.engine.export._power import _draw_curves as _draw_curves
from weaveprof.engine.export._power import _draw_hw_summary_card as _draw_hw_summary_card
from weaveprof.engine.export._power import _draw_power_strip as _draw_power_strip
from weaveprof.engine.export._power import _draw_run_power_strip as _draw_run_power_strip
from weaveprof.engine.export._power import _format_rate_hz as _format_rate_hz
from weaveprof.engine.export._power import _normalize_curve_display as _normalize_curve_display
from weaveprof.engine.export._power import _prepare_clock_strip as _prepare_clock_strip
from weaveprof.engine.export._power import _prepare_hardware_curves as _prepare_hardware_curves
from weaveprof.engine.export._power import _prepare_power_card_item as _prepare_power_card_item
from weaveprof.engine.export._power import _prepare_power_strip as _prepare_power_strip
from weaveprof.engine.export._power import _prepare_run_power_strip as _prepare_run_power_strip
from weaveprof.engine.export._power import _pretty_curve_name as _pretty_curve_name
from weaveprof.engine.export._replay import Controller as Controller
from weaveprof.engine.export._replay import Metric as Metric
from weaveprof.engine.export._replay import Replay as Replay
from weaveprof.engine.export._replay import align_event as align_event
from weaveprof.engine.export._replay import (
    draw_controller,
    draw_replay,
    draw_residency,
    replay_card,
)
from weaveprof.engine.export._typography import _COMPUTE_PREFIX_RE as _COMPUTE_PREFIX_RE
from weaveprof.engine.export._typography import _LABEL_PREFIX_RE as _LABEL_PREFIX_RE
from weaveprof.engine.export._typography import _LAYOUT_DPI as _LAYOUT_DPI
from weaveprof.engine.export._typography import _LAYOUT_FIG_W as _LAYOUT_FIG_W
from weaveprof.engine.export._typography import _LEGEND_SHARE_EPS as _LEGEND_SHARE_EPS
from weaveprof.engine.export._typography import _SCALE_MULT_RE as _SCALE_MULT_RE
from weaveprof.engine.export._typography import _WARP_TOKEN_RE as _WARP_TOKEN_RE
from weaveprof.engine.export._typography import DPI as DPI
from weaveprof.engine.export._typography import FIG_W as FIG_W
from weaveprof.engine.export._typography import FLAGGED as FLAGGED
from weaveprof.engine.export._typography import LEFT_M_INIT_MAX as LEFT_M_INIT_MAX
from weaveprof.engine.export._typography import LEFT_M_MAX as LEFT_M_MAX
from weaveprof.engine.export._typography import LEFT_M_MIN as LEFT_M_MIN
from weaveprof.engine.export._typography import (
    LEFT_RESCUE_MAX_EXTRA_DRAWS as LEFT_RESCUE_MAX_EXTRA_DRAWS,
)
from weaveprof.engine.export._typography import (
    LEGEND_FILTER_MIN_REGIONS as LEGEND_FILTER_MIN_REGIONS,
)
from weaveprof.engine.export._typography import LEGEND_MIN_VISIBLE_SHARE as LEGEND_MIN_VISIBLE_SHARE
from weaveprof.engine.export._typography import MIN_YTICK_GAP_PX as MIN_YTICK_GAP_PX
from weaveprof.engine.export._typography import RIGHT_M as RIGHT_M
from weaveprof.engine.export._typography import WHY_CHARS as WHY_CHARS
from weaveprof.engine.export._typography import (
    _apply_left_margin_rescue as _apply_left_margin_rescue,
)
from weaveprof.engine.export._typography import _build_warp_rows as _build_warp_rows
from weaveprof.engine.export._typography import _choose_ytick_fontsize as _choose_ytick_fontsize
from weaveprof.engine.export._typography import (
    _enforce_ytick_vertical_clearance as _enforce_ytick_vertical_clearance,
)
from weaveprof.engine.export._typography import _estimate_left_margin as _estimate_left_margin
from weaveprof.engine.export._typography import _estimate_plot_width_px as _estimate_plot_width_px
from weaveprof.engine.export._typography import _fit_legend_to_width as _fit_legend_to_width
from weaveprof.engine.export._typography import (
    _format_binned_row_ranges as _format_binned_row_ranges,
)
from weaveprof.engine.export._typography import _format_cta_prefix as _format_cta_prefix
from weaveprof.engine.export._typography import _format_duration_us as _format_duration_us
from weaveprof.engine.export._typography import _format_gpu_scope as _format_gpu_scope
from weaveprof.engine.export._typography import _format_role_summary as _format_role_summary
from weaveprof.engine.export._typography import _format_span_us as _format_span_us
from weaveprof.engine.export._typography import _format_warp_row as _format_warp_row
from weaveprof.engine.export._typography import _label as _label
from weaveprof.engine.export._typography import _median_gap_px as _median_gap_px
from weaveprof.engine.export._typography import _min_left_x0 as _min_left_x0
from weaveprof.engine.export._typography import _min_ytick_vertical_gap as _min_ytick_vertical_gap
from weaveprof.engine.export._typography import _nice_sm_tick_step as _nice_sm_tick_step
from weaveprof.engine.export._typography import _ordered_slot_ctas as _ordered_slot_ctas
from weaveprof.engine.export._typography import (
    _pack_balanced_legend_rows as _pack_balanced_legend_rows,
)
from weaveprof.engine.export._typography import _resolve_display_roles as _resolve_display_roles
from weaveprof.engine.export._typography import _select_warp_yticks as _select_warp_yticks
from weaveprof.engine.export._typography import _truncate_text as _truncate_text
from weaveprof.engine.export._zoom import ZOOM_CAP_ITERS as ZOOM_CAP_ITERS
from weaveprof.engine.export._zoom import ZOOM_CRUSHED_MIN_ITERS as ZOOM_CRUSHED_MIN_ITERS
from weaveprof.engine.export._zoom import (
    ZOOM_SINGLE_CTA_CAP_THRESHOLD as ZOOM_SINGLE_CTA_CAP_THRESHOLD,
)
from weaveprof.engine.export._zoom import ZOOM_SUBPHASE_CRUSH_PX as ZOOM_SUBPHASE_CRUSH_PX
from weaveprof.engine.export._zoom import ZOOM_TRIGGER_DELTA_PX as ZOOM_TRIGGER_DELTA_PX
from weaveprof.engine.export._zoom import _cap_to_iters as _cap_to_iters
from weaveprof.engine.export._zoom import _draw_warp_panel as _draw_warp_panel
from weaveprof.engine.export._zoom import _one_cta_zoom as _one_cta_zoom
from weaveprof.engine.export._zoom import _pick_micro_zoom_window as _pick_micro_zoom_window
from weaveprof.engine.export._zoom import _steady_state_interval as _steady_state_interval
from weaveprof.engine.formats import paths
from weaveprof.engine.formats.probe import ProbeSpec, expand_warp_roles
from weaveprof.engine.model import (
    RATE_OTHERS,
    CaptureData,
    Timeline,
)


def _cache_chosen() -> None:
    """Point the drawing stack's font caches into the engine's own directory.

    Both levers are set before the drawing library is imported: `MPLCONFIGDIR` for its
    own font cache, and `XDG_CACHE_HOME` for the system font cache (fontconfig) loaded
    underneath it, which otherwise lands in `$HOME/.cache` on the first render.
    """
    os.environ.setdefault("MPLCONFIGDIR", str(paths.drawing_cache()))
    os.environ.setdefault("XDG_CACHE_HOME", str(paths.drawing_cache()))


def _concurrent_cta_summary(on_sm: np.ndarray, places: int) -> bool:
    """Whether Panel C may summarise one row per CTA: only CTAs that all run at once.

    One CTA is not a concurrency summary - its real warps are the whole picture. Several
    waves on one SM are drawn as real warp rows across time instead: a packed row hides
    which warp did what.
    """
    return places == len(on_sm) and 2 <= len(on_sm) <= PANEL_C_PER_CTA_MAX


def _cta_waves(on_sm: np.ndarray, order: Sequence[int]) -> list[list[int]]:
    """The SM's CTAs grouped into busy stretches by the transitive closure of interval
    overlap: a CTA joins the current stretch while it starts before that stretch's latest
    end, and extends it. A stretch is one continuously busy interval, not a set of CTAs
    that were all resident at the same instant."""
    waves: list[list[int]] = []
    wave_end = -math.inf
    for i in order:
        start, end = float(on_sm["start"][i]), float(on_sm["end"][i])
        if waves and start < wave_end:
            waves[-1].append(i)
            wave_end = max(wave_end, end)
        else:
            waves.append([i])
            wave_end = end
    return waves


def _representative_cta(on_sm: np.ndarray, zoom_cta: int | None) -> tuple[int, str]:
    """The CTA Panel C unfolds when the SM ran too many warps to draw them all, and why.

    Panel D's CTA when it ran on this SM, so the two panels agree; otherwise the
    median-duration CTA of the steady state, because the first and last waves of a
    persistent loop are its warm-up and its tail rather than the work it repeats.
    With fewer than three waves there is no interior steady state to claim, so the
    median is taken over every CTA of the SM and the reason says median-duration CTA
    instead: a long first wave is never preferred over the SM's real median duration.
    """
    order = sorted(
        range(len(on_sm)),
        key=lambda i: (float(on_sm["start"][i]), float(on_sm["end"][i]), int(on_sm["cta"][i])),
    )
    if zoom_cta is not None and int(zoom_cta) in {int(on_sm["cta"][i]) for i in order}:
        return int(zoom_cta), "selected CTA"
    waves = _cta_waves(on_sm, order)
    if len(waves) >= 3:
        steady = [i for wave in waves[1:-1] for i in wave]
        reason = "steady-state CTA"
    else:
        steady = order
        reason = "median-duration CTA"
    by_duration = sorted(
        steady,
        key=lambda i: (
            float(on_sm["end"][i]) - float(on_sm["start"][i]),
            float(on_sm["start"][i]),
            int(on_sm["cta"][i]),
        ),
    )
    return int(on_sm["cta"][by_duration[len(by_duration) // 2]]), reason


def _panel_c_single_cta(
    on_sm: np.ndarray, places: int, n: int, zoom_cta: int | None
) -> tuple[int | None, str | None]:
    """The anchor CTA of the serial chain Panel C draws in extreme concurrency, or
    `(None, None)` to draw every CTA of the SM.

    Panel C is the physical core's whole-life view, so every CTA is drawn whenever the
    rows fit: one serial place (successive waves share the warp rows in time) or up to
    PANEL_C_FOLD_THRESHOLD concurrent warp rows. Only beyond that row budget does the
    view fall back to the full-duration serial chain through one representative CTA;
    genuinely concurrent CTAs within PANEL_C_PER_CTA_MAX keep their folded per-CTA rows.
    """
    if len(on_sm) <= 1:
        return None, None
    if places <= 1 or places * n <= PANEL_C_FOLD_THRESHOLD:
        return None, None
    if _concurrent_cta_summary(on_sm, places):
        return None, None
    return _representative_cta(on_sm, zoom_cta)


def _panel_c_serial_chain(
    on_sm: np.ndarray, place: np.ndarray, representative: int, window: tuple[float, float]
) -> list[int]:
    """Indices of the full-duration serial CTA chain drawn in extreme concurrency.

    The backbone is the representative CTA's whole place chain (mutually non-overlapping
    by construction); any stretch of the window it leaves uncovered is filled with CTAs
    of other places that fit inside it, earliest first, so a concurrency tail never
    leaves the core's life blank. The result stays one non-overlapping chain.
    """
    starts = [float(s) / 1e3 for s in on_sm["start"]]
    ends = [float(e) / 1e3 for e in on_sm["end"]]
    ctas = [int(c) for c in on_sm["cta"]]

    def key(i: int) -> tuple[float, float, int]:
        return (starts[i], ends[i], ctas[i])

    rep_place = int(place[ctas.index(representative)])
    chosen = sorted((i for i in range(len(on_sm)) if int(place[i]) == rep_place), key=key)
    taken = set(chosen)
    gaps: list[tuple[float, float]] = []
    cursor = float(window[0])
    for i in chosen:
        if starts[i] > cursor:
            gaps.append((cursor, starts[i]))
        cursor = max(cursor, ends[i])
    if cursor < float(window[1]):
        gaps.append((cursor, float(window[1])))
    # Sort the fill candidates once (O(N log N)); the ordered, disjoint gaps are then swept
    # with a monotone pointer instead of re-sorting the remaining CTAs for every gap.
    candidates = sorted((j for j in range(len(on_sm)) if j not in taken), key=key)
    ci = 0
    for g_s, g_e in gaps:
        if g_e <= g_s:
            continue
        while ci < len(candidates) and starts[candidates[ci]] < g_s:
            ci += 1
        cursor = g_s
        j = ci
        while j < len(candidates) and starts[candidates[j]] < g_e:
            i = candidates[j]
            if i not in taken and starts[i] >= cursor and ends[i] <= g_e:
                chosen.append(i)
                taken.add(i)
                cursor = ends[i]
            j += 1
    chosen.sort(key=key)
    return chosen


def _union_busy_us(
    intervals: Sequence[tuple[float, float]],
) -> tuple[list[tuple[float, float]], float]:
    """Merge `(start, end)` µs intervals into their union and return it plus its total length."""
    union: list[tuple[float, float]] = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if union and s <= union[-1][1]:
            union[-1] = (union[-1][0], max(union[-1][1], e))
        else:
            union.append((s, e))
    return union, sum(e - s for s, e in union)


def _core_activity(
    timeline: Timeline, probe: ProbeSpec, on_sm_all: np.ndarray, n: int
) -> tuple[tuple[tuple[float, float, int], ...], float]:
    """The physical core's whole-life activity track: the union of every CTA's execution
    interval, each stretch coloured by its dominant innermost stage.

    A long CTA that spans the short representative chain can never be gap-filled into the
    serial warp rows, so this union row guarantees `0..T_end` core activity is never lost.
    Colouring uses innermost self-time summed across every warp of every CTA (the same basis
    the dense-row ribbon paints), never a parent credited with its children's time; ties break
    to the smallest region index. A stretch with no observed stage keeps a neutral busy colour
    (`kind = -1`) so coverage stays whole.
    """
    intervals = [
        (float(s) / 1e3, float(e) / 1e3)
        for s, e in zip(on_sm_all["start"].tolist(), on_sm_all["end"].tolist(), strict=True)
    ]
    union, core_busy = _union_busy_us(intervals)
    if not union:
        return (), 0.0
    row_of_seg = {int(c) * n + w: int(c) * n + w for c in on_sm_all["cta"] for w in range(n)}
    bars, _ = _executions(timeline, probe, row_of_seg, outermost_only=False)
    inner: list[tuple[float, float, int]] = []
    if len(bars):
        pos = bars[bars["kind"] >= 0]
        if len(pos):
            sb = pos[np.argsort(pos["row"], kind="mergesort")]
            _, first = np.unique(sb["row"], return_index=True)
            bounds = [*first.tolist(), len(sb)]
            for a, b in zip(bounds[:-1], bounds[1:], strict=True):
                segments, _bin_w = _flatten_and_segment_row_bars(sb[a:b])
                for seg in segments:
                    inner.extend(seg)
    # Every innermost self-time segment lies inside its CTA's interval, hence inside exactly
    # one union stretch: sort by start once, then sweep the ordered, disjoint union with a
    # monotone pointer so each segment is visited once — O(N log N + E log E + N + E) overall,
    # never a per-stretch rescan of every segment (O(U * E)).
    inner.sort(key=lambda seg: (seg[0], seg[1]))
    activity: list[tuple[float, float, int]] = []
    lo = 0
    for s, e in union:
        while lo < len(inner) and inner[lo][1] <= s:
            lo += 1
        acc: dict[int, float] = {}
        j = lo
        while j < len(inner) and inner[j][0] < e:
            a, b, k = inner[j]
            cs, ce = max(s, a), min(e, b)
            if ce > cs:
                acc[k] = acc.get(k, 0.0) + (ce - cs)
            j += 1
        kind = min(acc, key=lambda k: (-acc[k], k)) if acc else -1
        activity.append((s, e, kind))
    return tuple(activity), core_busy


def _core_activity_label(total_ctas: int) -> str:
    """Y-tick label of the full-core union row drawn above the serial chain's warp rows.

    Each busy stretch's colour is that whole stretch's dominant stage (its innermost
    self-time leader), never an instantaneous phase at one point of the stretch.
    """
    return f"Core activity ({total_ctas} CTAs) — dominant stage per busy stretch"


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
    single, _ = _panel_c_single_cta(on_sm, places, n, None)
    n_total_on_sm = int(len(on_sm))
    if single is not None:
        window = (
            float(timeline.warps["start"].min()) / 1e3,
            float(timeline.warps["end"].max()) / 1e3,
        )
        on_sm = on_sm[_panel_c_serial_chain(on_sm, place, single, window)]
        place = _places(on_sm["start"], on_sm["end"])
        places = int(place.max()) + 1 if len(place) else 0
    if (
        single is None
        and places * n > PANEL_C_FOLD_THRESHOLD
        and _concurrent_cta_summary(on_sm, places)
    ):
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
        if single is not None:
            max_lbl = max(max_lbl, len(_core_activity_label(n_total_on_sm)))
    return _estimate_plot_width_px(_estimate_left_margin(max_lbl), right_m=right_m)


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


def has_panel_a_curves(hardware: np.ndarray | None, platform: Any = None) -> bool:
    """Whether Panel A would draw at least one curve, by the renderer's own selection.

    An aligned array is not yet a picture: clock-only columns, all-non-finite columns and
    link curves whose peak is below the display floor are dropped when Panel A is prepared,
    and a figure whose Panel A is empty reads like a measurement that saw no hardware
    activity. A caller that refuses such a figure asks this, not `hardware is None`.
    """
    curves = getattr(platform, "curves", ()) or ()
    return bool(_prepare_hardware_curves(hardware, curves))


def write(
    timelines: Sequence[Timeline], probe: ProbeSpec, capture: CaptureData | None,
    shown: Selection, path: Path, sm_count: int | None = None,
    hardware: np.ndarray | None = None, hardware_why: str | None = None,
    flags: Sequence[Mapping[str, Any]] = (), curves: Sequence[Any] = (),
    device_name: str | None = None, arch: str | None = None, hw_freq_hz: int | None = None,
    hw_observed_freq_hz: int | None = None,
    n_gpus: int = 1, zoom_window: tuple[float, float] | None = None, gpu_index: int = 0,
    requested: Selection | None = None, diagnostic_grade: str | None = None,
    hardware_alignment_note: str | None = None, power: np.ndarray | None = None,
    power_block: Mapping[str, Any] | None = None, gpu_labels: Sequence[str] | None = None,
    gpu_windows_ns: Mapping[str, tuple[int, int]] | None = None, same_execution: bool = True,
    unit_name: str = "SM", lane_group_name: str = "warp",
    block_name: str = "CTA", unit_groups: Sequence[tuple[str, int, int]] = (),
    lane_names: Sequence[str] = (),
    hardware_resolution: str | None = None,
    replay: Replay | None = None,
) -> dict[str, Any]:
    """Write overview.png and return structured panel metadata.

    An explicit replay supplies a separate interval axis in A and optional
    controller slots in B. See docs/replay-overview.md for timing requirements.
    """
    if not timelines:
        raise ValueError("figure.write requires at least one Timeline")
    if replay is not None:
        if len(timelines) != 1 or n_gpus != 1 or not same_execution:
            raise ValueError("A replay overview requires one timeline from the same execution")
        if any(v is not None for v in (
            hardware, hardware_why, power, power_block, getattr(capture, "hardware", None),
            hardware_resolution, hw_freq_hz, hw_observed_freq_hz,
        )) or curves:
            raise ValueError("Cannot combine replay intervals with kernel hardware data")
    timeline = timelines[0]
    ctas = cta_spans(timeline)
    rep_sm = shown.sms[0] if shown.sms else None
    right_m = min(RIGHT_M, 0.855) if len(timelines) > 1 else RIGHT_M
    real_plot_w = _measure_plot_width_px(timeline, probe, ctas, rep_sm, right_m=right_m)
    panels = layout(
        timeline, probe, shown, sm_count, zoom_window=zoom_window, plot_width_px=real_plot_w,
        unit_name=unit_name, lane_group_name=lane_group_name,
        block_name=block_name, unit_groups=unit_groups, lane_names=lane_names,
    )
    shown_lbl = str(gpu_labels[0]) if gpu_labels and len(gpu_labels) == len(timelines) else str(
        gpu_index
    )
    multi_gpu = multi_gpu_layout(
        timelines, probe, gpu_labels=gpu_labels, shown_gpu=shown_lbl, capture=capture,
        sm_count=sm_count, gpu_windows_ns=gpu_windows_ns, same_execution=same_execution,
    )
    lines = notes(timeline) + flag_notes(flags)
    hw_obj = getattr(capture, "hardware", None)
    # The resolution actually measured this run is the sole authority; the platform default
    # is only a description for when there is no HardwareData (P0-3). A per_dispatch capture
    # must never be drawn as a kHz time series just because the platform defaults to one.
    if hw_obj is not None:
        eff_res = getattr(hw_obj, "resolution", None) or hardware_resolution or "time_series"
    else:
        eff_res = hardware_resolution or "time_series"
    eff_freq = hw_freq_hz
    if eff_freq is None and hw_obj is not None:
        eff_freq = getattr(hw_obj, "frequency_hz", None)
    if eff_res == "per_dispatch":
        eff_freq = None
    # The requested rate and the rate observed inside the kernel window are two different
    # quantities; a per-dispatch aggregate has no sampling rate at all.
    eff_observed = None if eff_res == "per_dispatch" else hw_observed_freq_hz
    info = _draw(
        panels, timeline, probe, capture, path, lines, hardware, hardware_why, _flagged(flags),
        curves=curves, device_name=device_name, arch=arch, hw_freq_hz=eff_freq,
        hw_observed_freq_hz=eff_observed,
        n_gpus=max(int(n_gpus), len(timelines)), gpu_index=int(gpu_index),
        diagnostic_grade=diagnostic_grade, hardware_alignment_note=hardware_alignment_note,
        power=power, power_block=power_block, multi_gpu=multi_gpu,
        unit_name=unit_name, lane_group_name=lane_group_name,
        block_name=block_name,
        hardware_resolution=eff_res, replay=replay, unit_groups=unit_groups,
    )
    meta = _build_figure_metadata(panels, shown, requested=requested, multi_gpu=multi_gpu)
    meta.update(
        clock_drawn=bool(info.get("clock_drawn")),
        power_drawn=bool(info.get("power_drawn")),
        power_samples=int(info.get("power_samples", 0)),
        unit_name=unit_name,
        lane_group_name=lane_group_name,
        hardware_resolution=eff_res,
        panel_a_title=info.get("panel_a_title"),
        main_title=info.get("main_title"),
        subtitle=info.get("subtitle"),
        hw_card_texts=list(info.get("hw_card_texts") or []),
    )
    if replay is not None:
        controller = replay.controller
        meta["replay"] = {
            "span_ns": [replay.start_ns, replay.end_ns],
            "metrics": replay.summary(),
            "residency_rows": [m.label for m in replay.residency],
            "reference_note": replay.reference_note,
            "controller_capacity": controller.capacity if controller else 0,
            "controller_label": controller.label if controller else None,
            "controller_events": len(controller.events) if controller else 0,
            "software_span_us": list(info["software_span_us"]),
        }
        if "panel_c" in meta:
            meta["panel_c"]["stage_share_ribbon"] = False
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
    if panels and panels[0].unit_ids:
        meta["panel_b"] = {"row_unit_ids": list(panels[0].unit_ids), "first_row": 1}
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
        elif panel_c.panel_cta is not None:
            c_scope = "serial_chain_on_sm"
            c_cta = int(panel_c.panel_cta)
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
        if c_scope == "serial_chain_on_sm":
            # Honest accounting of the core busy time the serial warp rows cannot unfold:
            # the top full-core activity row carries it, and these numbers make it auditable.
            core_busy = float(panel_c.core_busy_us)
            chain_busy = float(panel_c.chain_busy_us)
            meta["panel_c"]["core_busy_us"] = round(core_busy, 3)
            meta["panel_c"]["displayed_chain_busy_us"] = round(chain_busy, 3)
            meta["panel_c"]["omitted_busy_us"] = round(max(0.0, core_busy - chain_busy), 3)
            meta["panel_c"]["displayed_cta_ids"] = [int(c) for c in panel_c.displayed_cta_ids]
            meta["panel_c"]["total_cta_count"] = int(panel_c.total_cta_count)
        if panel_c.cta_groups:
            # Lossless CTA identity behind any abbreviated shared-row label (CTA 39+ · W00).
            meta["panel_c"]["groups"] = [[int(c) for c in grp] for grp in panel_c.cta_groups]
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
    unit_name: str = "SM",
    lane_group_name: str = "warp",
    block_name: str = "CTA",
    unit_groups: Sequence[tuple[str, int, int]] = (),
    lane_names: Sequence[str] = (),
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
        _every_sm(
            timeline, probe, ctas, sm_count, window, region_hex, zoom_span=zoom_span,
            unit_name=unit_name, block_name=block_name, unit_groups=unit_groups,
        )
    ]

    if rep_sm is not None:
        panels.append(
            _one_sm(
                timeline, probe, ctas, rep_sm, window,
                zoom_span=zoom_span, zoom_cta=zoom_cta, zoom_omitted_reason=zoom_omitted_reason,
                async_analysis=sm_analysis,
                zoom_reason=zoom_info[2] if zoom_info is not None else None,
                unit_name=unit_name, lane_group_name=lane_group_name,
                block_name=block_name, lane_names=lane_names,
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
                timeline, probe, ctas, z_sm, z_cta, z_span, z_reason, z_sel, async_analysis=z_an,
                unit_name=unit_name, block_name=block_name, lane_names=lane_names,
            )
        )
    # Only the titles need the compact row reference. Keep unit names on the axes.
    ids = panels[0].unit_ids
    if ids:
        for i, panel in enumerate(panels[1:], 1):
            sm = panel.panel_sm
            if sm in ids:
                tag = f"Row {ids.index(sm) + 1} · CU ID {sm}"
                panels[i] = replace(panel, title=panel.title.replace(f"{unit_name} {sm}", tag, 1))
    return panels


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
    zoom_reason: str | None = None,
    unit_name: str = "SM",
    lane_group_name: str = "warp",
    block_name: str = "CTA",
    lane_names: Sequence[str] = (),
) -> Panel:
    """Panel C: the representative SM's whole life - every CTA on real warp rows, folded
    per-CTA rows when truly concurrent, or one serial CTA chain plus a full-core activity row."""
    on_sm = ctas[ctas["sm"] == sm]
    place = _places(on_sm["start"], on_sm["end"])
    n = timeline.warps_per_cta
    places = int(place.max()) + 1 if len(place) else 0
    n_ctas_on_sm = int(len(on_sm))
    representative, rep_reason = _panel_c_single_cta(on_sm, places, n, zoom_cta)
    core_activity: tuple[tuple[float, float, int], ...] = ()
    core_busy_us = 0.0
    chain_busy_us = 0.0
    displayed_cta_ids: tuple[int, ...] = ()
    if representative is not None:
        on_sm_all = on_sm
        on_sm = on_sm[_panel_c_serial_chain(on_sm, place, representative, window)]
        place = _places(on_sm["start"], on_sm["end"])
        places = int(place.max()) + 1 if len(place) else 0
        core_activity, core_busy_us = _core_activity(timeline, probe, on_sm_all, n)
        chain_ivs = [
            (float(s) / 1e3, float(e) / 1e3)
            for s, e in zip(on_sm["start"].tolist(), on_sm["end"].tolist(), strict=True)
        ]
        _, chain_busy_us = _union_busy_us(chain_ivs)
        displayed_cta_ids = tuple(
            int(on_sm["cta"][i])
            for i in sorted(
                range(len(on_sm)),
                key=lambda i: (
                    float(on_sm["start"][i]), float(on_sm["end"][i]), int(on_sm["cta"][i])
                ),
            )
        )
    folded = (
        representative is None
        and places * n > PANEL_C_FOLD_THRESHOLD
        and _concurrent_cta_summary(on_sm, places)
    )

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
        lane_word_f = lane_group_name if n == 1 else f"{lane_group_name}s"
        y_label = f"{unit_name} {sm} CTA"
        title = (
            f"(C) {unit_name} {sm} — {len(on_sm_use)} concurrent CTAs "
            f"({places}×{n} {lane_word_f} folded{detail_note})"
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
    cta_groups_list: list[tuple[int, ...]] = []
    for p in range(places):
        slot_ctas_p = _ordered_slot_ctas(on_sm, place, p)
        cta_groups_list.append(tuple(int(c) for c in slot_ctas_p))
        cta_prefix = _format_cta_prefix(slot_ctas_p, places)
        r_p, rr_p, u_p, ur_p = _build_warp_rows(
            timeline, probe, slot_ctas_p, explicit, bars, strips,
            row_offset=p * n, cta_prefix=cta_prefix, lane_names=lane_names,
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
    lane_word = lane_group_name if n == 1 else f"{lane_group_name}s"
    if len(on_sm) == 0:
        title = f"(C) {unit_name} {sm} — idle (0 {block_name}s)"
    elif len(on_sm) == 1:
        title = (
            f"(C) {unit_name} {sm} · {block_name} {int(on_sm['cta'][0])} — "
            f"{n} {lane_word}{role_summary}"
        )
    elif representative is not None:
        title = (
            f"(C) {unit_name} {sm} — serial chain through CTA {representative} "
            f"({len(on_sm)} CTAs, {n} {lane_word}){role_summary}"
        )
    elif places >= 2:
        desc = (
            f"{len(on_sm)} concurrent CTAs ({places} × {n} {lane_word})"
            if len(on_sm) == places
            else f"{len(on_sm)} CTAs (up to {places} concurrent × {n} {lane_word})"
        )
        title = f"(C) {unit_name} {sm} — {desc}{role_summary}"
    else:
        title = f"(C) {unit_name} {sm} — {len(on_sm)} CTAs, {n} {lane_word}{role_summary}"
    if any(d > 0 for s in strips for _, _, d in s.segments):
        title += " · async depth & issue pins"
    elif strips:
        title += " · async issue pins"

    x_label = (
        "Full-kernel time (µs) — dashed box zoomed in Panel (D)"
        if zoom_span is not None
        else "Full-kernel time (µs) from first warp start"
    )
    if representative is not None and n_ctas_on_sm > 1:
        # Panel D's own reason when it picked this CTA: a peak-wait or warm-up CTA is not
        # a steady-state one, and the two panels must not name the same CTA differently.
        why = (
            zoom_reason
            if zoom_reason and zoom_cta is not None and representative == zoom_cta
            else (rep_reason or "selected CTA")
        )
        omitted_busy_us = max(0.0, core_busy_us - chain_busy_us)
        if omitted_busy_us > 0.0:
            # A CTA spanning the representative chain cannot be gap-filled into the warp rows;
            # never promise a "full-duration" chain that silently drops that core busy time.
            x_label = (
                f"Time (µs) · top row shows full-core activity ({n_ctas_on_sm} CTAs) · "
                "dominant stage per stretch, not instantaneous phase"
            )
        else:
            x_label += (
                f"; full-duration serial CTA chain through {why} {representative} "
                f"of {n_ctas_on_sm} on this {unit_name} "
                f"(other concurrent chains: all-{unit_name} waterfall above)"
            )
    return Panel(
        title=title, rows=tuple(rows_list), bars=bars, ticks=ticks, span=window, kind="warps",
        async_strips=strips, y_label=f"{unit_name} {sm} {lane_group_name}", x_label=x_label,
        zoom_span=zoom_span, zoom_cta=zoom_cta, zoom_omitted_reason=zoom_omitted_reason,
        unobserved_rows=frozenset(unobs_all), n_slots=max(1, places),
        cta_envelopes=tuple(unfolded_envelopes) if places >= 2 else (),
        slot_size=n if places >= 2 else 0, panel_sm=int(sm), cta_count=int(len(on_sm)),
        panel_cta=representative,
        row_roles=tuple(row_roles_list), async_rail_spans=_merge_rail_spans(async_rail_spans_all),
        core_activity=core_activity,
        core_activity_label=_core_activity_label(n_ctas_on_sm) if core_activity else "",
        core_busy_us=core_busy_us, chain_busy_us=chain_busy_us,
        displayed_cta_ids=displayed_cta_ids, total_cta_count=n_ctas_on_sm,
        cta_groups=tuple(cta_groups_list) if places >= 2 else (),
    )


# --- Drawing (matplotlib imported lazily after _cache_chosen) ----------------


def _total_software_events(timeline: Timeline) -> int:
    return int(
        sum(len(a) for a in timeline.spans.values())
        + sum(len(a) for a in timeline.issues.values())
    )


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
    a single muted summary count (and hiding unexecuted 0-event regions). Panel C/D shares are
    innermost self-time — the same basis the dense-row ribbon paints — so a parent stage is
    never credited with the time its children own.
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
        # Innermost self-time per row, exactly the basis the dense-row ribbon paints: a parent
        # covering its child for 99% of the window owns 1%, not the merged 100%.
        order = np.argsort(p.bars["row"], kind="mergesort")
        sb = p.bars[order]
        _, row_starts = np.unique(sb["row"], return_index=True)
        bounds = [*row_starts.tolist(), len(sb)]
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            segments, _bin_w = _flatten_and_segment_row_bars(sb[a:b])
            self_us: dict[int, float] = {}
            for seg in segments:
                for s_us, e_us, kind_i in seg:
                    if not 0 <= kind_i < n_reg:
                        continue
                    cs, ce = max(t0, float(s_us)), min(t1, float(e_us))
                    if ce > cs:
                        self_us[kind_i] = self_us.get(kind_i, 0.0) + (ce - cs)
            for kind_i, self_dur in self_us.items():
                row_sh = self_dur / span_us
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


def _build_legend_handles(
    panels: Sequence[Panel], timeline: Timeline, probe: ProbeSpec,
    flagged: frozenset[int], multi_gpu: MultiGpuOverview | None, *, replay: bool = False,
) -> tuple[list[tuple[float, float, float]], list[Any]]:
    """Region colours and the ordered top-legend handles for the panels being drawn.

    One handle per kept region, then the minor-stage summary and whichever async /
    unobserved / idle markers the panels actually exhibit, falling back to a single
    `CTA active` swatch when nothing else is present.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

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
    if replay and len(probe.regions) <= 12:
        kept_regs, omitted_minor = tuple(range(len(probe.regions))), 0
    else:
        kept_regs, omitted_minor = _select_legend_regions(
            panels, timeline, probe, flagged, multi_gpu
        )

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
    return colours, handles


def _draw_header(
    figure: Any, fig_h: float, main_title: str, main_suffix: str, subtitle: str,
    has_hw: bool, notes: Sequence[str], leg1_rows: list[list[Any]],
) -> tuple[list[tuple[Any, str]], list[Any], Any, Any]:
    """Place the main title, subtitle, hardware notes and balanced region legends.

    Returns the header artists paired with their rescue suffixes, the region legend
    objects, and the title/subtitle artists so the caller can record their final text.
    """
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
    return header_specs, region_legends, title_art, sub_art


def _distinct_role(row: str) -> str:
    """Keep a lane name once when it already describes the role."""
    name, sep, role = row.partition(" · ")
    return role if sep and name.replace(" ", "") == role.replace(" ", "") else row


def _draw(
    panels: list[Panel], timeline: Timeline, probe: ProbeSpec, capture: CaptureData | None,
    path: Path, notes: Sequence[str] = (), hardware: np.ndarray | None = None,
    hardware_why: str | None = None, flagged: frozenset[int] = frozenset(),
    curves: Sequence[Any] = (), device_name: str | None = None, arch: str | None = None,
    hw_freq_hz: int | None = None, hw_observed_freq_hz: int | None = None,
    n_gpus: int = 1, gpu_index: int = 0,
    diagnostic_grade: str | None = None, hardware_alignment_note: str | None = None,
    power: np.ndarray | None = None, power_block: Mapping[str, Any] | None = None,
    multi_gpu: MultiGpuOverview | None = None,
    unit_name: str = "SM", lane_group_name: str = "warp",
    block_name: str = "CTA",
    hardware_resolution: str = "time_series",
    replay: Replay | None = None,
    unit_groups: Sequence[tuple[str, int, int]] = (),
) -> dict[str, Any]:
    """Render the multi-panel overview PNG at 260 DPI."""
    _cache_chosen()
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import FancyBboxPatch, Rectangle

    panel_b = panels[0]
    per_dispatch = hardware_resolution == "per_dispatch"
    plotted_hw = _prepare_hardware_curves(
        hardware, curves, span=panel_b.span, resolution=hardware_resolution
    )
    has_hw = bool(plotted_hw) or replay is not None
    controller = replay.controller if replay else None
    clock_curve = _prepare_clock_strip(
        hardware, span=panel_b.span, per_dispatch=per_dispatch, unit_name=unit_name
    )
    has_clock = clock_curve is not None
    ref_arr = (
        np.asarray(hardware[CLOCK_MAX_CURVE], dtype=np.float64)
        if has_clock and hardware is not None and CLOCK_MAX_CURVE in (hardware.dtype.names or ())
        else np.zeros(0)
    )
    clock_has_ref = bool((ref_arr[np.isfinite(ref_arr)] > 0).any())
    mixed_rates = (
        not per_dispatch
        and len(_distinct_rates([*plotted_hw, *([clock_curve] if clock_curve is not None else [])]))
        > 1
    )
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
    has_card = bool(card_items) or replay is not None
    zoom_span = next((p.zoom_span for p in panels if p.zoom_span is not None), None)
    colours, handles = _build_legend_handles(
        panels, timeline, probe, flagged, multi_gpu, replay=replay is not None
    )

    fig_w = FIG_W
    leg1_rows = _pack_balanced_legend_rows(handles, (fig_w - 0.8) * DPI, fontsize=8.8)
    n_hw = len(replay.metrics) if replay else len(plotted_hw)
    n_hw_cols = (min(n_hw, 5) if n_hw <= 5 else min(n_hw, 3)) if has_hw else 1
    n_hw_rows = math.ceil(n_hw / n_hw_cols) if has_hw else 0

    warp_panels = [p for p in panels if p.kind != "sm_waterfall"]
    est_ticks = [
        lbl
        for p in warp_panels
        for lbl in (
            ([p.core_activity_label] if p.core_activity and p.core_activity_label else [])
            + _select_warp_yticks(
                p.rows, p.row_roles, n_slots=p.n_slots, slot_size=p.slot_size
            )[1]
        )
    ]
    left_m = _estimate_left_margin(max((len(lbl) for lbl in est_ticks), default=8))
    right_m = min(RIGHT_M, 0.855) if multi_gpu is not None else RIGHT_M

    if replay:
        # Extra-wide timeline. The normal measured margin rescue still runs below.
        left_m, right_m = 0.063, 0.984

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
    if multi_gpu is not None:
        header_in += 0.34
    else:
        header_in += (0.24 * n_hw_rows + 0.56) if has_hw else 0.20

    base_a_h = 1.95 if has_hw else max(0.72, 0.34 + 0.23 * len(sw_only_lines))
    hw_head_in = (0.24 * n_hw_rows + 0.18) if (multi_gpu is not None and has_hw) else 0.0
    n_tracks = len(replay.residency) if replay else 0
    a_ratios = (
        ([hw_head_in] if hw_head_in > 0.0 else [])
        + [base_a_h]
        + ([0.20 + 0.16 * n_tracks] if n_tracks else [])
        + ([CLOCK_STRIP_H_IN] if has_clock else [])
        + ([POWER_STRIP_H_IN] if has_in_win_power else [])
    )
    panel_heights: list[float] = []
    if multi_gpu is not None:
        n_g = len(multi_gpu.rows)
        panel_heights.append(
            max(1.55, min(3.20, 0.24 * n_g + 0.65)) if n_g <= 16
            else max(2.25, min(4.30, 0.044 * n_g + 1.15))
        )
    panel_heights.append(sum(a_ratios))
    if power_is_full_run:
        panel_heights.append(POWER_STRIP_H_IN + 0.18)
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
            if controller:
                base_h += min(2.0, 0.07 * controller.capacity)
            panel_heights.append(max(base_h, min(15.5, min_sub_h)))
        else:
            n_r = max(1, len(p.rows))
            if p.folded:
                panel_heights.append(max(1.75, min(3.75, 0.30 * n_r + 0.62)))
            else:
                core_extra = 0.30 if p.core_activity else 0.0
                panel_heights.append(max(1.90, min(4.40, 0.21 * n_r + 0.68 + core_extra)))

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

    next_row = 0
    ax_gpus = None
    if multi_gpu is not None:
        ax_gpus = figure.add_subplot(gs[next_row])
        next_row += 1
    ax_clock, ax_power = None, None
    if len(a_ratios) > 1:
        a_gs = gs[next_row].subgridspec(len(a_ratios), 1, height_ratios=a_ratios, hspace=0.22)
        cur = 1 if hw_head_in > 0.0 else 0
        ax_a = figure.add_subplot(a_gs[cur])
        cur += 1
        if n_tracks:
            tracks = figure.add_subplot(a_gs[cur], sharex=ax_a)
            cur += 1
        if has_clock:
            ax_clock = figure.add_subplot(a_gs[cur], sharex=ax_a)
            cur += 1
        if has_in_win_power:
            ax_power = figure.add_subplot(a_gs[cur], sharex=ax_a)
    else:
        ax_a = figure.add_subplot(gs[next_row])
    next_row += 1
    if power_is_full_run:
        ax_power = figure.add_subplot(gs[next_row])
        next_row += 1
    panel_start = next_row
    panel_axes: list[tuple[Any, Any | None, Panel]] = []
    for idx, p in enumerate(panels, start=panel_start):
        if p.kind == "sm_waterfall" and not replay:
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
    units = f"{unit_name}s"
    lanes = f"{lane_group_name}s"
    main_suffix = (
        f" — {_format_duration_us(dur_us)} · {n_sms_disp} Physical {units}{gpu_part}"
    )
    if panel_b.unit_ids:
        main_suffix = f" — {_format_duration_us(dur_us)} · {n_sms_disp} active {units}{gpu_part}"
    layout_label = f"{n_sms_disp} {units} × {wpc} {lanes}/{block_name}"
    grouped = bool(replay and unit_groups and sum(c for _, c, _ in unit_groups) == n_sms_disp)
    if grouped:
        groups = " + ".join(f"{count} {name}" for name, count, _ in unit_groups)
        main_suffix = f" — {_format_duration_us(dur_us)} · {groups}"
        layout_label = f"{n_sms_disp} physical lanes"
    main_title = f"{probe.kernel}{dev_part}{main_suffix}"

    sub_parts = (
        ([arch] if arch else [])
        + ([_format_gpu_scope(gpu_index, n_gpus)] if n_gpus > 1 else [])
        + [
            layout_label,
            f"{_total_software_events(timeline):,} software events",
        ]
    )
    panel_c = next((p for p in panels if p.kind == "warps"), None)
    if panel_c is not None and not panel_c.folded and panel_c.unobserved_rows and panel_c.rows:
        probed_w = len(panel_c.rows) - len(panel_c.unobserved_rows)
        sub_parts.append(f"{probed_w}/{len(panel_c.rows)} {lanes} probed")
    if replay:
        sub_parts.append("A: replay window · B–D: selected launch")
    elif per_dispatch:
        sub_parts.append("per-dispatch HW aggregate")
    elif hw_freq_hz and hw_freq_hz > 0:
        if hw_freq_hz >= 950_000:
            rate = _format_rate_hz(hw_freq_hz)
        else:
            rate = f"{_format_rate_hz(hw_freq_hz)} requested"
            if hw_observed_freq_hz and hw_observed_freq_hz > 0:
                rate += f" / {_format_rate_hz(hw_observed_freq_hz)} observed in kernel"
        sub_parts.append(f"{rate} HW metrics")
    if diagnostic_grade is not None and str(diagnostic_grade).strip().upper() == "F":
        sub_parts.append("low probe granularity (F)")
    subtitle = " · ".join(sub_parts)

    header_specs, region_legends, title_art, sub_art = _draw_header(
        figure, fig_h, main_title, main_suffix, subtitle, has_hw, notes, leg1_rows
    )

    # --- Panel A ---
    panel_a_texts: list[Any] = []
    shared_span = (
        (min(float(panel_b.span[0]), float(multi_gpu.span_us[0])),
         max(float(panel_b.span[1]), float(multi_gpu.span_us[1])))
        if multi_gpu is not None else panel_b.span
    )
    if controller and controller.events:
        shared_span = (
            min(shared_span[0], min((a - u) / 1e3 for _, a, _, u in controller.events)),
            max(shared_span[1], max((b + u) / 1e3 for _, _, b, u in controller.events)),
        )
    if replay:
        draw_replay(ax_a, replay)
        if n_tracks:
            draw_residency(tracks, replay)
    elif has_hw:
        _draw_curves(
            ax_a, plotted_hw, panel_b.span, zoom_span=zoom_span, n_cols=n_hw_cols,
            xlim_span=shared_span, resolution=hardware_resolution,
            panel_letter="B" if multi_gpu is not None else "A",
            gpu_tag=f"GPU {multi_gpu.shown_gpu}" if multi_gpu is not None else None,
            mixed_rates=mixed_rates,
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
            xlim_span=shared_span, per_dispatch=per_dispatch, unit_name=unit_name,
            mixed_rates=mixed_rates,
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
            row_name = "lane" if grouped else unit_name
            if grouped:
                p_d = replace(p_d, y_label=f"Physical lanes ({len(p.rows)})")
            if controller:
                p_d = replace(
                    p_d, title=f"(B)   Single capture   ·   {controller.capacity} "
                    f"{controller.label} slots   ·   {len(p.rows)} {row_name}s",
                )
            _draw_panel_b(
                ax, p_d, conc_ax=conc_ax, xlim_span=shared_span, unit_name=row_name
            )
            if controller:
                draw_controller(ax, controller, len(p.rows))
        else:
            if replay and not p_d.folded:
                p_d = replace(p_d, rows=tuple(_distinct_role(row) for row in p_d.rows))
            yt_fs = _choose_ytick_fontsize(len(p_d.rows))
            _draw_warp_panel(
                ax, p_d, probe, colours, is_zoom=(p_d.kind == "zoom"), yt_fs=yt_fs,
                plot_w_px=plot_w_px, xlim_span=None if p_d.kind == "zoom" else shared_span,
                save_dpi=DPI, allow_ribbons=replay is None,
            )
            warp_axes.append(ax)
            warp_fs_by_ax.append(yt_fs)

    # --- Bottom Hardware Summary Card ---
    hw_card_texts: list[str] = []
    if replay:
        hw_card_texts = replay_card(figure, replay, fig_h, card_h_in)
    elif has_card:
        hw_card_texts = _draw_hw_summary_card(
            figure, FancyBboxPatch, Rectangle, card_items, dur_us, fig_w, fig_h, card_h_in,
            n_gpus=n_gpus, gpu_index=gpu_index,
            hw_freq_hz=None if per_dispatch else hw_freq_hz,
            hw_observed_freq_hz=None if per_dispatch else hw_observed_freq_hz,
            hardware_alignment_note=hardware_alignment_note,
            hardware_resolution=hardware_resolution,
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
        "legend1_rows": len(leg1_rows),
        "hardware_resolution": hardware_resolution,
        "software_span_us": shared_span,
        "panel_a_title": str(ax_a.get_title()) if has_hw else None,
        "main_title": str(title_art.get_text()),
        "subtitle": str(sub_art.get_text()),
    })

    figure.savefig(path, dpi=DPI)
    return rescue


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
