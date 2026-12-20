"""Panel A hardware curves, clock and board-power strips, and the summary card.

Responsible for: naming/binning/styling collector curves, preparing and drawing the
clock and power strips, and the compact bottom hardware summary card.
Not responsible for: collecting or aligning samples (the package does that).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from weaveprof.export._colors import (
    _FALLBACK_HEX,
    CLOCK_COLOR,
)
from weaveprof.export._panel_b import (
    _draw_zoom_box,
    _eff_xlim,
)
from weaveprof.export._typography import (
    _COMPUTE_PREFIX_RE,
    _SCALE_MULT_RE,
)

CLOCK_CURVE = "sm_clock_mhz"


CLOCK_MAX_CURVE = "sm_clock_max_mhz"


CLOCK_STRIP_H_IN = 0.68


POWER_CURVE = "board_power_w"


POWER_STRIP_H_IN = 0.68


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


# --- Panel A: hardware curve preparation -------------------------------------


def _pretty_curve_name(name: str) -> tuple[str, str]:
    low = name.lower()
    if "effective" in low and "tensor" in low:
        return "Effective Tensor % (× f / f_max)", "Eff. Tensor"
    if "tensor" in low:
        return "Tensor Active %", "Tensor Active"
    if low == "dram_read_pct":
        return "DRAM Read %", "DRAM Read"
    if low == "dram_write_pct":
        return "DRAM Write %", "DRAM Write"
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
    if low == "dram_read_pct":
        return ("#027D78", "-", 1.50, 7)
    if low == "dram_write_pct":
        return ("#C05239", "-", 1.50, 8)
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
    resolution: str = "time_series",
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
    # The HBM total already includes both directions. Keep the raw samples
    # available for export, but avoid counting bandwidth twice in Panel A.
    if "memory_bw_pct" in win_cols and np.isfinite(win_cols["memory_bw_pct"]).any():
        names = [n for n in names if n not in {"hbm_read_pct", "hbm_write_pct"}]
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
        if resolution == "per_dispatch":
            if span is not None and span[1] > span[0]:
                disp_t = np.array([float(span[0]), float(span[1])], dtype=np.float64)
            else:
                disp_t = np.array([float(plot_times[0]), float(plot_times[-1])], dtype=np.float64)
            disp_v = np.full(2, mean, dtype=np.float64)
            label = f"{label} (per-dispatch aggregate)"
            prepared.append((
                order,
                PlottedCurve(
                    name=name, label=label, short=short, times_us=disp_t, values=disp_v,
                    color=color, linestyle=ls, linewidth=lw,
                    peak=peak, mean=mean, sample_count=1,
                ),
            ))
            continue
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
    samples: np.ndarray | None, span: tuple[float, float] | None = None,
    *, per_dispatch: bool = False, unit_name: str = "SM",
) -> PlottedCurve | None:
    """The compute-unit clock (MHz) curve for the strip under Panel A, or None when not collected.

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
    if per_dispatch:
        disp_t = (
            np.array([float(span[0]), float(span[1])], dtype=np.float64)
            if span is not None and span[1] > span[0]
            else np.array([float(times_us[0]), float(times_us[-1])], dtype=np.float64)
        )
        disp_mhz = np.full(2, mean, dtype=np.float64)
        raw_count = 1
    else:
        disp_t, disp_mhz = _bin_curve_for_display(times_us, mhz)
    stats = f": mean {mean:,.0f} MHz"
    if ref is not None:
        stats += f" ({100.0 * mean / ref:.0f}% of boost)"
    if per_dispatch:
        stats += " · per-dispatch aggregate"
    return PlottedCurve(
        name=CLOCK_CURVE, label=stats, short=f"{unit_name} Clock", times_us=disp_t,
        values=disp_mhz, color=CLOCK_COLOR, linestyle="-", linewidth=1.35,
        peak=ref if ref is not None else peak_raw, mean=mean,
        sample_count=raw_count,
    )


def _draw_clock_strip(
    ax: Any, clock: PlottedCurve, span: tuple[float, float],
    zoom_span: tuple[float, float] | None = None, has_ref: bool = False,
    xlim_span: tuple[float, float] | None = None, *, per_dispatch: bool = False,
    unit_name: str = "SM",
) -> None:
    """Compact clock strip sharing Panel A's time axis, with the boost reference dashed."""
    finite = clock.values[np.isfinite(clock.values)]
    lo, hi = float(np.min(finite)), float(np.max(finite))
    if per_dispatch:
        x0, x1 = float(clock.times_us[0]), float(clock.times_us[-1])
        value = float(clock.values[0])
        band = max(0.5, 0.004 * max(value, 1.0))
        ax.fill_between(
            [x0, x1], value - band, value + band, color=clock.color, alpha=0.14, zorder=2
        )
        ax.hlines(
            value, x0, x1, color=clock.color, linewidth=clock.linewidth + 0.35, zorder=3,
            label=f"{unit_name} Clock (MHz) · per-dispatch aggregate",
        )
    else:
        mk = "o" if len(clock.times_us) < 2 else None
        ax.plot(
            clock.times_us, clock.values, color=clock.color, linewidth=clock.linewidth,
            marker=mk, markersize=2.8, label=f"{unit_name} Clock (MHz)", zorder=3,
        )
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
    ax.set_ylabel(f"{unit_name} MHz", fontsize=8.0, fontweight="bold", color="#1E293B")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.5, alpha=0.9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#94A3B8")
    ax.legend(
        loc="lower right", bbox_to_anchor=(1.0, 1.01),
        frameon=False, fontsize=7.4, ncols=2, handlelength=1.6, borderaxespad=0.0,
    )


def _draw_curves(
    ax: Any, plotted: Sequence[PlottedCurve], span: tuple[float, float],
    zoom_span: tuple[float, float] | None = None, n_cols: int = 4,
    xlim_span: tuple[float, float] | None = None, resolution: str = "time_series",
) -> None:
    peak_max = 100.0
    if resolution == "per_dispatch":
        x0, x1 = (
            (float(span[0]), float(span[1]))
            if span[1] > span[0]
            else (float(plotted[0].times_us[0]), float(plotted[0].times_us[-1]))
        )
        for c in plotted:
            value = float(c.mean)
            band = max(0.5, 0.008 * max(value, 1.0))
            ax.fill_between(
                [x0, x1], value - band, value + band, color=c.color, alpha=0.14, zorder=2
            )
            ax.hlines(
                value, x0, x1, colors=c.color, linestyles=c.linestyle,
                linewidth=c.linewidth + 0.35, label=c.label, zorder=3,
            )
            peak_max = max(peak_max, value)
    else:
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
    title_a = (
        "(A) Per-Dispatch Hardware Aggregate (constant band)"
        if resolution == "per_dispatch"
        else "(A) Aligned Hardware Utilization Curves"
    )
    ax.set_title(
        title_a, loc="center", fontsize=10.5,
        fontweight="bold", color="#0F172A", pad=14 + 15 * n_rows,
    )
