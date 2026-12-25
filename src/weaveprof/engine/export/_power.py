"""Panel A hardware curves, clock and board-power strips, and the summary card.

Responsible for: naming/binning/styling collector curves, preparing and drawing the
clock and power strips, and the compact bottom hardware summary card.
Not responsible for: collecting or aligning samples (the package does that).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from weaveprof.engine.export._colors import (
    _FALLBACK_HEX,
    CLOCK_COLOR,
    POWER_COLOR,
)
from weaveprof.engine.export._panel_b import (
    _draw_zoom_box,
    _eff_xlim,
)
from weaveprof.engine.export._typography import (
    _COMPUTE_PREFIX_RE,
    _SCALE_MULT_RE,
    DPI,
    _format_duration_us,
    _format_gpu_scope,
    _truncate_text,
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
    sample_rate_hz: float | None = None


def _measured_rate_hz(times_us: np.ndarray) -> float | None:
    """The sampling rate these points really arrived at, from their own spacing."""
    if len(times_us) < 2:
        return None
    period_us = float(np.median(np.diff(np.sort(times_us))))
    return 1e6 / period_us if period_us > 0 else None


def _format_rate_hz(rate_hz: float) -> str:
    if rate_hz >= 950_000:
        mhz = rate_hz / 1_000_000.0
        return f"{mhz:.2g} MHz"
    return f"{rate_hz / 1000:.0f} kHz" if rate_hz >= 1000 else f"{rate_hz:.0f} Hz"


def _distinct_rates(plotted: Sequence[PlottedCurve]) -> list[float]:
    """The rounded rates the plotted curves were really sampled at, slowest first."""
    found = {
        round(float(c.sample_rate_hz))
        for c in plotted
        if c.sample_rate_hz is not None and c.sample_rate_hz > 0
    }
    return sorted(found)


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
    if "tensor" in low or "cube" in low:
        return ("#163663", "-", 1.75, 0)
    if "vec" in low:
        return ("#B44787", "-", 1.65, 2)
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

    n_samples = len(plot_times)
    prepared: list[tuple[int, PlottedCurve]] = []
    for idx, name in enumerate(names):
        plot_vals = win_cols[name]
        finite_mask = np.isfinite(plot_vals)
        if not finite_mask.any():
            continue
        curve_times, stat_vals = plot_times[finite_mask], plot_vals[finite_mask]
        peak, mean = float(np.nanmax(stat_vals)), float(np.nanmean(stat_vals))
        low = name.lower()
        if ("link_tx" in low or "link_rx" in low) and peak < 0.5:
            continue
        label, short = _normalize_curve_display(name, *meta.get(name, (None, None)))
        color, ls, lw, order = _curve_style(name, idx)
        if resolution == "per_dispatch":
            if span is not None and span[1] > span[0]:
                disp_t = np.array([float(span[0]), float(span[1])], dtype=np.float64)
            else:
                disp_t = np.array([float(curve_times[0]), float(curve_times[-1])], dtype=np.float64)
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
        disp_t, disp_v = _bin_curve_for_display(curve_times, stat_vals)
        prepared.append((
            order,
            PlottedCurve(
                name=name, label=label, short=short, times_us=disp_t, values=disp_v,
                color=color, linestyle=ls, linewidth=lw,
                peak=peak, mean=mean, sample_count=n_samples,
                sample_rate_hz=_measured_rate_hz(curve_times),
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
        sample_rate_hz=None if per_dispatch else _measured_rate_hz(times_us),
    )


def _draw_clock_strip(
    ax: Any, clock: PlottedCurve, span: tuple[float, float],
    zoom_span: tuple[float, float] | None = None, has_ref: bool = False,
    xlim_span: tuple[float, float] | None = None, *, per_dispatch: bool = False,
    unit_name: str = "SM", mixed_rates: bool = False,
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
        clk_lbl = f"{unit_name} Clock (MHz)"
        if mixed_rates and clock.sample_rate_hz:
            clk_lbl += f" · {_format_rate_hz(clock.sample_rate_hz)}"
        ax.plot(
            clock.times_us, clock.values, color=clock.color, linewidth=clock.linewidth,
            marker=mk, markersize=2.8, label=clk_lbl, zorder=3,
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


def _draw_curves(
    ax: Any, plotted: Sequence[PlottedCurve], span: tuple[float, float],
    zoom_span: tuple[float, float] | None = None, n_cols: int = 4,
    xlim_span: tuple[float, float] | None = None, resolution: str = "time_series",
    *, panel_letter: str = "A", gpu_tag: str | None = None, mixed_rates: bool = False,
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
            lbl = (
                f"{c.label} · {_format_rate_hz(c.sample_rate_hz)}"
                if mixed_rates and c.sample_rate_hz
                else c.label
            )
            ax.plot(
                c.times_us, c.values, color=c.color, linestyle=c.linestyle,
                linewidth=c.linewidth, label=lbl, zorder=3,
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
    if resolution == "per_dispatch":
        suffix = f" ({gpu_tag}, constant band)" if gpu_tag else " (constant band)"
        title_a = f"({panel_letter}) Per-Dispatch Hardware Aggregate{suffix}"
    else:
        suffix = f" ({gpu_tag})" if gpu_tag else ""
        title_a = f"({panel_letter}) Aligned Hardware Utilization Curves{suffix}"
    ax.set_title(
        title_a, loc="center", fontsize=10.5,
        fontweight="bold", color="#0F172A", pad=14 + 15 * n_rows,
    )


def _draw_hw_summary_card(
    fig: Any, fancy_box_cls: Any, rect_cls: Any, plotted: Sequence[PlottedCurve], dur_us: float,
    fig_w: float, fig_h: float, card_h_in: float, *, n_gpus: int = 1, gpu_index: int = 0,
    hw_freq_hz: int | None = None, hw_observed_freq_hz: int | None = None,
    hardware_alignment_note: str | None = None,
    hardware_resolution: str = "time_series",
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
            elif hardware_resolution == "per_dispatch":
                stats_sfx = f": {item.mean:.1f}% (per-dispatch aggregate)"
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
    if hardware_resolution == "per_dispatch":
        meta_parts.append("per-dispatch aggregate")
    else:
        if max_samples > 0:
            meta_parts.append(f"{max_samples:,} samples in kernel")
        rates = _distinct_rates(plotted)
        if len(rates) > 1:
            meta_parts.append(" / ".join(_format_rate_hz(r) for r in rates) + " (per curve)")
        elif hw_freq_hz and hw_freq_hz > 0:
            rate = f"{_format_rate_hz(hw_freq_hz)} requested"
            if hw_observed_freq_hz and hw_observed_freq_hz > 0:
                rate += f" / {_format_rate_hz(hw_observed_freq_hz)} observed"
            meta_parts.append(rate)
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
