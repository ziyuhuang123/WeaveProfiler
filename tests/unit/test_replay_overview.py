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
        Metric("Comm TX (out)", SAMPLES),
        Metric("Comm RX (in)", SAMPLES, dashed=True),
    )
    replay = Replay(1000, 1200, series, reference_note="Measured link baseline")
    draw_replay(ax, replay)
    assert [line.get_linestyle() for line in ax.lines] == ["-", "--"]
    assert "reference" in ax.get_title()
    directions = ["Comm TX (out)", "Comm RX (in)"]
    assert [metric["label"] for metric in replay.summary()] == directions
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert [label.rsplit(maxsplit=1)[0] for label in labels] == directions
