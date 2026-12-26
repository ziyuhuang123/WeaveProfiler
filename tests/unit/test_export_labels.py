"""Unit tests for multi-rate MHz formatting and heterogeneous unit/lane export labels."""

from pathlib import Path

import numpy as np

from tests.unit.test_decode import A_, PLAN, PROBE, A, make
from weaveprof.backends.base import HardwareCurve
from weaveprof.engine import decode
from weaveprof.engine.export import Selection, figure
from weaveprof.engine.export._power import (
    _distinct_rates,
    _format_rate_hz,
    _prepare_clock_strip,
    _prepare_hardware_curves,
)


def test_format_rate_hz_formats_hz_khz_and_mhz():
    assert _format_rate_hz(100) == "100 Hz"
    assert _format_rate_hz(10_000) == "10 kHz"
    assert _format_rate_hz(200_000) == "200 kHz"
    assert _format_rate_hz(1_000_000) == "1 MHz"
    assert _format_rate_hz(3_000_000) == "3 MHz"


def test_prepare_hardware_curves_tracks_independent_rates_across_nan_grid():
    dtype = np.dtype([
        ("time", "<i8"),
        ("cube_pct", "<f8"),
        ("memory_bw_pct", "<f8"),
        ("sm_clock_mhz", "<f8"),
    ])
    t = np.arange(0, 1_000_000, 500, dtype=np.int64)  # 2 MHz base grid
    arr = np.empty(len(t), dtype=dtype)
    arr["time"] = t
    arr["cube_pct"] = 92.0
    arr["memory_bw_pct"] = np.nan
    arr["memory_bw_pct"][::200] = 15.0  # 10 kHz
    arr["sm_clock_mhz"] = np.nan
    arr["sm_clock_mhz"][::100] = 1800.0  # 20 kHz

    curves = (
        HardwareCurve(name="cube_pct", metrics=("m0",), label="Cube Compute %", short="Cube"),
        HardwareCurve(name="memory_bw_pct", metrics=("m1",), label="Bus BW %", short="Bus BW"),
        HardwareCurve(name="sm_clock_mhz", metrics=("clk",), unit="mhz"),
    )
    plotted = _prepare_hardware_curves(arr, curves, span=(0.0, 1000.0))
    by_name = {c.name: c for c in plotted}
    assert by_name["cube_pct"].sample_count == 2000
    assert abs((by_name["cube_pct"].sample_rate_hz or 0) - 2_000_000) < 5_000
    assert abs((by_name["memory_bw_pct"].sample_rate_hz or 0) - 10_000) < 500
    clk = _prepare_clock_strip(arr, span=(0.0, 1000.0), unit_name="AI Core")
    assert clk is not None
    assert clk.short == "AI Core Clock"
    assert abs((clk.sample_rate_hz or 0) - 20_000) < 500
    assert len(_distinct_rates([*plotted, clk])) == 3


def test_figure_layout_and_write_render_heterogeneous_unit_groups_and_lane_names(tmp_path: Path):
    # Heterogeneous 3-lane block spanning physical units 0 (CoreA), 20 (CoreB 00), 21 (CoreB 01).
    raw = make(
        {
            0: {
                "t0": 1_000, "c0": 0, "rate": 1.0, "end": 1_000_000, "sm": 0,
                "records": [(10_000, A, 0), (990_000, A_, 0)],
            },
            1: {
                "t0": 1_000, "c0": 0, "rate": 1.0, "end": 1_000_000, "sm": 20,
                "records": [(20_000, A, 0), (980_000, A_, 0)],
            },
            2: {
                "t0": 1_000, "c0": 0, "rate": 1.0, "end": 1_000_000, "sm": 21,
                "records": [(30_000, A, 0), (970_000, A_, 0)],
            },
        },
        3,
    )
    tl = decode.timeline_of(raw, 3, PLAN)
    groups = (("CoreA", 20, 0), ("CoreB", 40, 20))
    lanes = ("CoreA", "CoreB 0", "CoreB 1")

    panels = figure.layout(
        tl, PROBE, Selection(sms=(0,), ctas=(0,)), sm_count=60,
        unit_name="AI Core", lane_group_name="Subcore", block_name="Block",
        unit_groups=groups, lane_names=lanes,
    )
    assert panels[0].rows[0] == "CoreA 00"
    assert panels[0].rows[20] == "CoreB 00"
    # Panel B MUST group by (unit, block) so units 0, 20, and 21 all appear active.
    assert sorted(panels[0].bars["row"].tolist()) == [0, 20, 21]
    assert "3 of 60 AI Cores" in panels[0].title
    assert any("CoreA" in r for r in panels[1].rows)
    assert any("CoreB 0" in r for r in panels[1].rows)

    hw_dt = np.dtype([("time", "<i8"), ("cube_pct", "<f8"), ("memory_bw_pct", "<f8")])
    t = np.arange(0, 1_000_000, 1_000, dtype=np.int64)
    hw = np.empty(len(t), dtype=hw_dt)
    hw["time"] = t
    hw["cube_pct"] = 95.0
    hw["memory_bw_pct"] = np.nan
    hw["memory_bw_pct"][::100] = 14.0

    out_png = tmp_path / "overview.png"
    meta = figure.write(
        [tl], PROBE, None, Selection(sms=(0,), ctas=(0,)), out_png,
        sm_count=60, hardware=hw, hw_freq_hz=3_000_000,
        unit_name="AI Core", lane_group_name="Subcore", block_name="Block",
        unit_groups=groups, lane_names=lanes,
    )
    assert out_png.is_file() and out_png.stat().st_size > 10_000
    assert "panel_c" in meta
