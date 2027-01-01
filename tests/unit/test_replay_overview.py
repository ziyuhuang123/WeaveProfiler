"""Offline contracts for explicit replay intervals and controller slots."""

import math

import numpy as np
import pytest

from tests.unit.test_decode import PLAN, PROBE, two_warps
from weaveprof.engine import decode
from weaveprof.engine.export import Selection, figure
from weaveprof.engine.export._replay import Controller, Metric, Replay, draw_replay

SAMPLES = ((900, 1100, 10.0), (1150, 1300, 50.0))
MEAN = (10.0 * 100 + 50.0 * 50) / 150


def replay():
    return Replay(
        1000,
        1200,
        (
            Metric("Busy", SAMPLES),
            Metric("Memory", ((1000, 1200, 0.0),)),
            Metric("TX", (), "invalid port read"),
            Metric("RX", (), "invalid port read"),
        ),
        Controller("Control", 6, ((0, -80, -20, 5),)),
        residency=(Metric("AICPU 0", ((1000, 1200, 0.25),)),),
    )


def test_clipping_weights_and_missing_intervals():
    busy, memory, tx, rx = replay().summary()
    assert busy["mean_pct"] == pytest.approx(MEAN)
    assert busy["coverage_pct"] == 75.0
    assert memory["mean_pct"] == 0 and memory["coverage_pct"] == 100
    assert tx["mean_pct"] is rx["mean_pct"] is None
    assert tx["unavailable"] == "invalid port read"


@pytest.mark.parametrize(
    "bins",
    [
        ((1000, 1150, 1.0), (1100, 1200, 2.0)),
        ((1000, 1000, 1.0),),
        ((1001, 1000, 1.0),),
        *(((0, 1, value),) for value in (math.nan, math.inf, -math.inf, -1.0, 101.0)),
    ],
)
def test_invalid_intervals(bins):
    with pytest.raises(ValueError):
        Metric("Busy", bins)


def test_missing_is_explicit_and_cannot_supply_a_whole_panel():
    with pytest.raises(ValueError):
        Metric("Busy", ())
    with pytest.raises(ValueError):
        Metric("Busy", SAMPLES, "unavailable")
    with pytest.raises(ValueError):
        Replay(0, 1, (Metric("TX", (), "invalid counters"),))
    with pytest.raises(ValueError):
        Replay(0, 1, (Metric("Busy", SAMPLES),))


def test_controller_capacity_and_uncertainty():
    assert Controller("Control", 6).events == ()
    for events in (
        ((6, 1, 2, 0),),
        ((0, 1, 2, -1),),
        ((0, 1, 3, 0), (0, 2, 5, 0)),
    ):
        with pytest.raises(ValueError):
            Controller("Control", 6, events)


def test_plot_never_connects_a_gap_or_draws_a_missing_counter():
    from matplotlib.figure import Figure

    fig = Figure()
    ax = fig.subplots()
    draw_replay(ax, replay())
    assert len(fig.axes) == 1 and len(ax.lines) == 2
    assert np.isnan(ax.lines[0].get_ydata()).sum() == 1
    assert tuple(ax.get_xlim()) == (0.001, 0.0012)


def test_write_preserves_single_capture_span_and_reports_coverage(tmp_path):
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    out = tmp_path / "overview.png"
    args = ([tl], PROBE, None, Selection((0,), (0,)), out)
    meta = figure.write(*args, replay=replay())
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert meta["replay"]["span_ns"] == [1000, 1200]
    assert meta["replay"]["residency_rows"] == ["AICPU 0"]
    assert meta["replay"]["controller_capacity"] == 6
    assert meta["replay"]["controller_events"] == 1
    assert meta["replay"]["software_span_us"][0] == pytest.approx(-0.085)
    assert meta["replay"]["metrics"][0]["mean_pct"] == pytest.approx(MEAN)
    assert not meta["panel_c"]["stage_share_ribbon"]
    assert "replay" not in figure.write(*args)
    with pytest.raises(ValueError):
        figure.write(*args, hardware=np.zeros(1), replay=replay())
    with pytest.raises(ValueError):
        figure.write(*args, same_execution=False, replay=replay())

def test_alignment_requires_intersecting_bounds_and_retains_uncertainty():
    assert figure.align_event(1, 80, 90, before=(-55, -40), after=(-50, -45)) == (1, 32, 42, 3)
    with pytest.raises(ValueError):
        figure.align_event(1, 80, 90, before=(1, 5), after=(6, 8))


def test_distinct_direction_styles_and_non_peak_reference():
    from matplotlib.figure import Figure

    ax = Figure().subplots()
    series = (
        Metric("Comm out", SAMPLES),
        Metric("Comm in", SAMPLES, dashed=True),
    )
    replay = Replay(1000, 1200, series, reference_note="Measured link baseline")
    draw_replay(ax, replay)
    assert [line.get_linestyle() for line in ax.lines] == ["-", "--"]
    assert "reference" in ax.get_title()
    directions = ["Comm out", "Comm in"]
    assert [metric["label"] for metric in replay.summary()] == directions
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert [label.rsplit(maxsplit=1)[0] for label in labels] == directions


def test_residency_strip_shares_panel_a_limits_and_row_labels():
    from matplotlib.figure import Figure

    from weaveprof.engine.export._replay import draw_residency

    rows = (
        Metric("AICPU 0", ((1000, 1400, 80.0), (1600, 2000, 20.0))),
        Metric("AIC x32", ((1000, 2000, 50.0),)),
        Metric("AIV x64", (), "no records"),
    )
    rep = Replay(1000, 2000, (Metric("Busy", SAMPLES),), residency=rows)
    fig = Figure()
    axes = fig.subplots(2, 1, sharex=True)
    draw_replay(axes[0], rep)
    draw_residency(axes[1], rep)
    assert axes[0].get_xlim() == axes[1].get_xlim() == (0.001, 0.002)
    assert len(axes[1].images) == 1
    pixels = axes[1].images[0].get_array()
    # The measured mean is 50%, but two tenths of this row are empty.
    assert np.mean(pixels[0]) == pytest.approx(40.0)
    assert not pixels[0, len(pixels[0]) // 2]
    assert np.allclose(pixels[1], 50.0)
    assert not np.any(pixels[2])
    left, right, _, _ = axes[1].images[0].get_extent()
    assert (left, right) == (0.001, 0.002)
    assert len(axes[1].get_yticks()) == len(rows)
    assert {t.get_text() for t in axes[1].get_yticklabels()} == {m.label for m in rows}


def test_residency_clipped_means_over_valid_intervals_and_gap_breaks():
    from matplotlib.figure import Figure

    from weaveprof.engine.export._replay import draw_residency

    rows = (
        Metric("AICPU 0", ((900, 1400, 80.0), (1600, 2100, 20.0))),
        Metric("AIC x32", ((1000, 2000, 50.0),)),
    )
    rep = Replay(1000, 2000, (Metric("Busy", SAMPLES),), residency=rows)
    clipped = rows[0].clipped(1000, 2000)
    assert clipped == [(1000, 1400, 80.0), (1600, 2000, 20.0)]
    elapsed = sum(b - a for a, b, _ in clipped)
    mean = math.fsum((b - a) * v for a, b, v in clipped) / elapsed
    assert mean == pytest.approx(50.0)
    assert elapsed == 800 and 100 * elapsed / 1000 == 80.0
    fig = Figure()
    axes = fig.subplots(2, 1, sharex=True)
    draw_replay(axes[0], rep)
    draw_residency(axes[1], rep)
    assert np.isnan(axes[0].lines[0].get_ydata()).sum() == 1


def test_residency_large_absolute_timestamps_and_empty_aicpu_rows():
    from matplotlib.figure import Figure

    from weaveprof.engine.export._replay import draw_residency

    base = 1_700_000_000_000_000_000
    span = 4_000_000_000
    rows = (
        Metric("AICPU 0", ((base, base + span, 12.5),)),
        Metric("AICPU 5", (), "no records"),
        Metric("AIV x64", ((base + span // 2, base + span, 3.0),)),
    )
    rep = Replay(
        base,
        base + span,
        (Metric("Busy", ((base, base + span, 7.0),)),),
        residency=rows,
    )
    fig = Figure()
    axes = fig.subplots(2, 1, sharex=True)
    draw_replay(axes[0], rep)
    draw_residency(axes[1], rep)
    limits = (base / 1e6, (base + span) / 1e6)
    assert axes[0].get_xlim() == axes[1].get_xlim() == limits
    assert len(axes[1].get_yticks()) == len(rows)
    labels = {t.get_text() for t in axes[1].get_yticklabels()}
    assert "AICPU 5" in labels and "AIV x64" in labels


def test_residency_duplicate_row_labels_raise():
    rows = (
        Metric("AIC x32", ((1000, 2000, 50.0),)),
        Metric("AIC x32", ((1000, 2000, 10.0),)),
    )
    with pytest.raises(ValueError):
        Replay(1000, 2000, (Metric("Busy", SAMPLES),), residency=rows)


def test_counter_bins_cannot_be_projected_into_short_calls():
    bins = ((0, 200, 20.0), (200, 800, 40.0), (800, 1000, 50.0))
    hbm = Metric("HBM bandwidth", bins, complete_only=True)
    assert hbm.clipped(100, 900) == [bins[1]]
    assert hbm.clipped(350, 500) == []
    assert hbm.clipped(200, 800) == [bins[1]]
    data = Replay(100, 900, (hbm,)).summary()[0]
    assert data["mean_pct"] == 40 and data["coverage_pct"] == 75
