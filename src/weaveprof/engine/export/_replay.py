"""Independent interval axes for replay counters and a single software capture.

Times are relative to the first software tick. Callers are responsible for clock
alignment and counter validity. No samples are inferred from the event timeline.
"""

import math
from dataclasses import dataclass
from typing import Any

_COLORS = ("#1749ad", "#008366", "#d24b00", "#872aa1")
_ABSENT = "#596c84"


def _span(start: int, end: int) -> None:
    if type(start) is not int or type(end) is not int or start >= end:
        raise ValueError("Expected increasing integer nanosecond boundaries")


@dataclass(frozen=True)
class Metric:
    """Explicit, non-overlapping [start, end) percentage bins on one clock."""

    label: str
    intervals: tuple[tuple[int, int, float], ...]
    unavailable: str | None = None
    dashed: bool = False
    complete_only: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "intervals", tuple(self.intervals))
        if not self.label.strip():
            raise ValueError("Empty metric label")
        if self.intervals and self.unavailable is not None:
            raise ValueError("A measured series cannot be marked unavailable")
        if not self.intervals and not (self.unavailable or "").strip():
            raise ValueError("Missing series requires a reason")
        prev = None
        for start, end, value in self.intervals:
            _span(start, end)
            if prev is not None and start < prev:
                raise ValueError("Intervals overlap or are out of order")
            if not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError("Expected a finite percentage between 0 and 100")
            prev = end

    def clipped(self, lo: int, hi: int) -> list[tuple[int, int, float]]:
        return [
            (max(lo, start), min(hi, end), value)
            for start, end, value in self.intervals
            if start < hi and end > lo and (not self.complete_only or lo <= start < end <= hi)
        ]


def align_event(
    slot: int, start_ns: int, end_ns: int, *,
    before: tuple[int, int], after: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Translate one event using intersecting offset bounds in nanoseconds.

    Both pairs bound (software-relative time minus controller time) and
    must come from handshakes bracketing this event in the same recording.
    """
    _span(start_ns, end_ns)
    low = max(before[0], after[0])
    high = min(before[1], after[1])
    if low > high:
        raise ValueError("Controller offset bounds do not intersect")
    offset = (low + high) // 2
    return slot, start_ns + offset, end_ns + offset, high - offset


@dataclass(frozen=True)
class Controller:
    """Logical slots, each event is (slot, start_ns, end_ns, alignment_error_ns)."""

    label: str
    capacity: int
    events: tuple[tuple[int, int, int, int], ...] = ()

    def __post_init__(self) -> None:
        if not self.label.strip() or type(self.capacity) is not int or self.capacity <= 0:
            raise ValueError("Provide a controller label and positive capacity")
        last: dict[int, int] = {}
        for slot, start, end, error in self.events:
            _span(start, end)
            if type(slot) is not int or not 0 <= slot < self.capacity:
                raise ValueError("Invalid controller slot")
            if type(error) is not int or error < 0:
                raise ValueError("Invalid alignment uncertainty")
            if last.get(slot, start) > start:
                raise ValueError("Controller events overlap or are out of order in one slot")
            last[slot] = end


@dataclass(frozen=True)
class Replay:
    """A separate resource window within the same recording as the software trace."""

    start_ns: int
    end_ns: int
    metrics: tuple[Metric, ...]
    controller: Controller | None = None
    reference_note: str = ""
    residency: tuple[Metric, ...] = ()

    def __post_init__(self) -> None:
        _span(self.start_ns, self.end_ns)
        if len({m.label for m in self.residency}) != len(self.residency):
            raise ValueError("Duplicate residency label")
        if not 1 <= len(self.metrics) <= len(_COLORS):
            raise ValueError("Expected one to four replay metrics")
        if len({m.label for m in self.metrics}) != len(self.metrics):
            raise ValueError("Duplicate replay metric")
        if not any(m.intervals for m in self.metrics):
            raise ValueError("No measured data for the replay")
        for m in self.metrics:
            if m.intervals and not m.clipped(self.start_ns, self.end_ns):
                raise ValueError(f"{m.label} does not intersect the replay window")

    def summary(self) -> list[dict[str, Any]]:
        result = []
        for m in self.metrics:
            bins = m.clipped(self.start_ns, self.end_ns)
            elapsed = sum(b - a for a, b, _ in bins)
            result.append(
                {
                    "label": m.label,
                    "mean_pct": math.fsum((b - a) * v for a, b, v in bins) / elapsed
                    if elapsed
                    else None,
                    "coverage_pct": 100 * elapsed / (self.end_ns - self.start_ns),
                    "unavailable": m.unavailable,
                    "samples": len(bins),
                }
            )
        return result


def _labels(replay: Replay) -> list[tuple[str, str]]:
    entries = []
    for color, item in zip(_COLORS[: len(replay.metrics)], replay.summary(), strict=True):
        mean = item["mean_pct"]
        label = item["label"]
        if mean is None:
            entries.append((_ABSENT, f"{label}   unavailable"))
        else:
            entries.append((color, f"{label}   {mean:.2f}%"))
    return entries


def draw_replay(ax: Any, replay: Replay) -> None:
    """Render independent sample cadences at their actual bin edges."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    handles = []
    peak = 0.0
    for metric, (color, label) in zip(replay.metrics, _labels(replay), strict=True):
        x, y = [], []
        last = None
        for start, end, value in metric.clipped(replay.start_ns, replay.end_ns):
            if last is not None and last != start:
                x.append(math.nan)
                y.append(math.nan)
            x.extend((start / 1e6, end / 1e6))
            y.extend((value, value))
            last = end
            peak = max(peak, value)
        style = "--" if metric.dashed else "-"
        if x:
            ax.plot(x, y, color=color, lw=1.45, ls=style, zorder=3)
        handles.append(Line2D([], [], color=color, lw=2 if x else 0, ls=style, label=label))
    ax.set_xlim(replay.start_ns / 1e6, replay.end_ns / 1e6)
    ax.set_ylim(0, min(100, 5 * (math.floor(peak / 5) + 1)))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.tick_params(colors="#455a73", labelsize=8)
    ax.grid(axis="y", color="#e1e7ef", linewidth=0.6)
    ax.spines[["right", "top"]].set_visible(False)
    scale = "% of reference" if replay.reference_note else "% of peak"
    ax.set_title(f"(A)   Replay overview   ·   {scale}", weight="bold", fontsize=10, pad=26)
    if replay.residency:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("Time from software capture (ms)", fontsize=8.5)
    ax.legend(
        handles=handles,
        ncol=len(handles),
        loc="lower left",
        frameon=False,
        bbox_to_anchor=(0, 1, 1, 0),
        mode="expand",
        borderaxespad=0,
        labelcolor="linecolor",
        prop={"size": 9, "weight": "bold"},
    )


def draw_residency(ax: Any, replay: Replay) -> None:
    """Draw area-weighted software residency on Panel A's shared time axis."""
    import numpy as np

    left, right = ax.get_xlim()
    lo, hi = replay.start_ns, replay.end_ns
    edges = np.linspace(0, hi - lo, 1537, dtype=np.float64)
    widths = np.diff(edges)
    rows = np.zeros((len(replay.residency), 1536), dtype=np.float64)
    for i, metric in enumerate(replay.residency):
        bins = metric.clipped(lo, hi)
        if not bins:
            continue
        starts, ends, pcts = np.array([(a - lo, b - lo, v) for a, b, v in bins]).T
        k = np.maximum(np.searchsorted(starts, edges, side="right") - 1, 0)
        knots = np.concatenate(([0.0], np.cumsum((ends - starts) * pcts)))
        area = knots[k] + pcts[k] * np.clip(
            edges - starts[k], 0.0, ends[k] - starts[k]
        )
        rows[i] = np.diff(area) / widths
    ax.imshow(
        rows, aspect="auto", origin="upper", interpolation="nearest",
        extent=(left, right, len(rows) - 0.5, -0.5),
        cmap="Blues", vmin=0.0, vmax=100.0, zorder=2,
    )
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(np.arange(len(rows)), labels=[m.label for m in replay.residency], fontsize=8)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlabel("Replay time from software origin (ms) · residency includes waits", fontsize=8.5)


def draw_controller(ax: Any, controller: Controller, n_rows: int) -> None:
    """Reserve capacity above the existing raster, leaving unused slots blank."""
    ticks = list(ax.get_yticks())
    labels = [v.get_text() for v in ax.get_yticklabels()]
    top = -2 * controller.capacity - 1
    ax.axhspan(top, -1, color="#fafaff", zorder=0)
    for y in range(top, 0, 2):
        ax.axhline(y, lw=0.5, color="#d5ddea", zorder=1)
    ax.set_yticks(
        [(top - 1) / 2, *ticks],
        [
            f"{controller.label} ×{controller.capacity}",
            *labels,
        ],
        fontsize=8.1,
    )
    ax.get_yticklabels()[0].set_color("#693298")
    ax.set_ylim(n_rows - 0.5, top)
    for slot, start, end, error in controller.events:
        y = top + 2 * slot + 1
        ax.barh(
            y,
            (end - start) / 1e3,
            left=start / 1e3,
            height=1.8,
            color="#693298",
            linewidth=0,
            zorder=4,
        )
        if error:
            ax.errorbar(
                [start / 1e3, end / 1e3],
                [y, y],
                xerr=error / 1e3,
                fmt="none",
                ecolor="#492163",
                capsize=1.6,
                linewidth=0.7,
                zorder=5,
            )


def replay_card(fig: Any, replay: Replay, height: float, card_h: float) -> list[str]:
    from matplotlib.patches import FancyBboxPatch

    fig.patches.append(
        FancyBboxPatch(
            (0.03, 0.16 / height),
            0.94,
            card_h / height,
            transform=fig.transFigure,
            boxstyle="round,pad=0.004,rounding_size=0.006",
            facecolor="#f8faff",
            edgecolor="#cbd5e1",
        )
    )
    texts = []
    for i, (color, label) in enumerate(_labels(replay)):
        texts.append(label)
        fig.text(
            0.05 + i * 0.91 / len(replay.metrics),
            (0.16 + card_h * 0.65) / height,
            label,
            color=color,
            weight="bold",
            fontsize=9,
        )
    note = replay.reference_note or (
        "Replay time-weighted means over measured intervals only · Gaps excluded"
    )
    fig.text(0.05, (0.16 + card_h * 0.2) / height, note, color="#33465d", fontsize=8.3)
    return [*texts, note]
