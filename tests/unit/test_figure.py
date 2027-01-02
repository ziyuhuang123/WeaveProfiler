"""The overview figure: which SM and CTA are shown, and what each panel holds."""

import json
import os
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.unit.test_decode import A_, B_, C_, END, PLAN, PROBE, A, B, C, make, site, two_warps
from weaveprof.engine import decode, export
from weaveprof.engine.export import Selection, figure
from weaveprof.engine.formats.probe import ProbeSpec
from weaveprof.engine.frontends.base import InjectionPlan, Mark, ProbeSite, ScopeSite, SiteKind
from weaveprof.engine.model import CaptureData


def five_ctas():
    """One warp a CTA. SM 0: CTA 0 for 100 ns. SM 1: CTAs 1 (300 ns) and 2 (100 ns)
    at once, then CTA 3 (200 ns): busy 500 ns. SM 2: CTA 4 for 600 ns."""
    ctas = {
        0: (1000, 100, 0),
        1: (1000, 300, 1),
        2: (1000, 100, 1),
        3: (1300, 200, 1),
        4: (1000, 600, 2),
    }
    return decode.timeline_of(
        make(
            {
                cta: {"t0": t0, "c0": 0, "rate": 1.0, "end": length, "sm": sm, "records": []}
                for cta, (t0, length, sm) in ctas.items()
            },
            5,
        ),
        1,
        PLAN,
    )


def test_the_sm_of_median_busy_time_and_on_it_the_cta_of_median_length_are_shown():
    assert export.select([five_ctas()], Selection(None, None)) == Selection((1,), (3,))


def test_what_was_asked_for_is_shown():
    t = five_ctas()
    assert export.select([t], Selection((2,), None)) == Selection((2,), (4,))
    assert export.select([t], Selection(None, (0,))) == Selection((0,), (0,))


def test_ctas_at_the_same_time_on_one_sm_get_rows_of_their_own():
    place = figure._places(np.array([0.0, 0.0, 300.0]), np.array([300.0, 100.0, 500.0]))
    assert list(place) == [0, 1, 0]
    panel = figure.layout(five_ctas(), PROBE, Selection((1,), (3,)))[1]
    # SM 1 ran CTA 1 & 2 at once, then CTA 3: 2 places x 1 warp fit the row budget, so
    # every CTA is drawn on its concurrent group's real warp rows across the full window.
    assert panel.panel_cta is None and panel.cta_count == 3
    assert panel.rows == ("CTA 1+ · W00 · unobserved", "CTA 2 · W00 · unobserved")
    assert panel.unobserved_rows == frozenset({0, 1})
    assert "not drawn" not in panel.x_label


def test_every_sm_has_a_row_with_its_ctas():
    panel = figure.layout(five_ctas(), PROBE, Selection((1,), (3,)))[0]
    assert panel.rows == ("SM 0", "SM 1", "SM 2")
    assert sorted(panel.bars["row"]) == [0, 1, 1, 1, 2]
    assert panel.span == (0.0, 0.6)  # µs


def test_the_sm_panel_shows_every_level_and_omits_redundant_zoom_when_sparse():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    shown = export.select([t], Selection(None, None))
    assert shown == Selection((0,), (0,))
    panels = figure.layout(t, PROBE, shown)
    # Sparse 4-span timeline has delta_px >= 32: Panel D is omitted rather than duplicated.
    assert len(panels) == 2
    every_sm, one_sm = panels
    assert every_sm.zoom_span is None and one_sm.zoom_span is None
    assert one_sm.rows == ("W00 · producer", "W01 · consumer")
    regions = one_sm.bars[one_sm.bars["kind"] >= 0]
    # load twice on warp 0; math on warp 1 with wait_data (region 2) one level inside
    assert sorted(zip(regions["kind"], regions["row"], regions["level"], strict=True)) == [
        (0, 0, 0),
        (0, 0, 0),
        (1, 1, 0),
        (2, 1, 1),
    ]
    waits = one_sm.bars[one_sm.bars["kind"] == figure.WAIT]
    assert list(waits["row"]) == [1, 1] and list(one_sm.ticks["row"]) == [0, 0]
    assert one_sm.ticks["time"].tolist() == [0.04, 0.09]  # µs: cycles 120 and 145
    assert one_sm.span == (0.0, 0.2)
    # Explicit zoom_window activates Panel D with identical nested levels, waits and ticks.
    zoomed = figure.layout(t, PROBE, shown, zoom_window=(0.0, 0.2))
    assert len(zoomed) == 3
    one_cta = zoomed[2]
    assert one_cta.rows == ("W00 · producer", "W01 · consumer")
    zoom_regions = one_cta.bars[one_cta.bars["kind"] >= 0]
    assert sorted(
        zip(zoom_regions["kind"], zoom_regions["row"], zoom_regions["level"], strict=True)
    ) == [
        (0, 0, 0),
        (0, 0, 0),
        (1, 1, 0),
        (2, 1, 1),
    ]
    zoom_waits = one_cta.bars[one_cta.bars["kind"] == figure.WAIT]
    assert list(zoom_waits["row"]) == [1, 1] and list(one_cta.ticks["row"]) == [0, 0]
    assert one_cta.ticks["time"].tolist() == [0.04, 0.09]
    assert one_cta.span == (0.0, 0.2)


def test_the_figure_is_written(tmp_path):
    pytest.importorskip("matplotlib")
    t = decode.timeline_of(two_warps(), 2, PLAN)
    path = tmp_path / "overview.png"
    figure.write([t], PROBE, None, export.select([t], Selection(None, None)), path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# --- SM layout and palette ------------------------------------------------------


def test_every_sm_of_the_gpu_has_a_row_even_one_that_ran_no_cta():
    """Example 48 runs 56 CTAs on a GPU of 78 SMs: the idle ones must show, as empty rows."""
    panel = figure.layout(five_ctas(), PROBE, Selection((1,), (3,)), sm_count=5)[0]
    assert panel.rows == ("SM 0", "SM 1", "SM 2", "SM 3", "SM 4")
    assert sorted(panel.bars["row"]) == [0, 1, 1, 1, 2]
    assert "3 of 5 SMs ran a CTA" in panel.title


def test_without_the_sm_count_the_title_says_it_is_unknown():
    panel = figure.layout(five_ctas(), PROBE, Selection((1,), (3,)))[0]
    assert panel.rows == ("SM 0", "SM 1", "SM 2")
    assert "SM count of the GPU not given" in panel.title


def test_eleven_regions_get_eleven_colours_and_forty_get_forty():
    pytest.importorskip("matplotlib")
    assert len(set(figure._colours(11))) == 11  # the complete MegaMoE example
    assert len(set(figure._colours(38))) == 38  # tab20 without its two greys, then tab20b


# --- partial records, non-contiguous SM ids and hardware curves -----------------


def test_the_figure_says_when_warps_filled_their_records():
    """A full warp stops recording where its segment filled: what is drawn ends there."""
    full = make(
        {
            0: {
                "records": [(110, A, 0), (130, A_, 0)],
                "end": 200,
                "closed": False,
                "full": True,
                "lost": 5,
            },
            1: {"records": [(105, B, 0), (170, B_, 0)], "end": 200},
        },
        2,
    )
    notes = figure.notes(decode.timeline_of(full, 2, PLAN))
    assert any("1 warps filled" in n and "lower bounds" in n for n in notes)
    assert figure.notes(decode.timeline_of(two_warps(), 2, PLAN)) == []


def test_sm_numbers_past_the_gpus_count_are_drawn_as_seen_not_as_rows_up_to_them():
    """%smid is not promised to be contiguous (it was 0-77 on H20): when the numbers seen go
    past the GPU's SM count, draw a row per SM seen and say idle ones cannot be placed."""
    panel = figure.layout(five_ctas(), PROBE, Selection((1,), (3,)), sm_count=2)[0]
    assert panel.rows == ("SM 0", "SM 1", "SM 2")
    assert "past" in panel.title


def test_no_grey_among_the_region_colours():
    """Grey is the CTAs on an SM and the waits on async operations."""
    pytest.importorskip("matplotlib")
    colours = figure._colours(38)
    assert len(set(colours)) == 38
    assert all(not (abs(r - g) < 0.02 and abs(g - b) < 0.02) for r, g, b in colours)


def test_a_kernel_trace_alone_is_not_said_to_hold_hardware_curves():
    """A software-only capture without hardware samples reports curves as not collected."""
    trace = CaptureData("nsys cuda trace", "0", np.zeros(0), (), ())
    assert figure.header(trace, [])[0] == "hardware curves: not collected in this run"
    assert figure.header(None, ["n"]) == ["hardware curves: not collected in this run", "note: n"]


def test_the_hardware_curves_are_drawn_above_on_the_same_axis(tmp_path):
    t = decode.timeline_of(two_warps(), 2, PLAN)
    shown = export.select([t], Selection(None, None))
    samples = np.zeros(5, [("time", "<i8"), ("tensor_active_pct", "<f8"), ("link_tx_pct", "<f8")])
    samples["time"] = np.linspace(0, float(t.warps["end"].max()), 5).astype(int)
    samples["tensor_active_pct"] = [10, 80, 90, 85, 20]
    samples["link_tx_pct"] = np.nan  # not collected: not drawn
    figure.write([t], PROBE, None, shown, tmp_path / "with.png", 4, samples)
    assert (tmp_path / "with.png").stat().st_size > 0
    why = "not collected: sudo may not run the collector"
    figure.write([t], PROBE, None, shown, tmp_path / "without.png", 4, None, why)
    assert figure.header(None, [], why)[0] == f"hardware curves: {why}"


# --- the register-spill flags on the picture ------------------------------------


def test_the_picture_says_which_stages_the_spill_flags_name_and_that_it_only_marks():
    """A reader looking at a stage's bars has to know the instrumented build does more
    work inside them; and a mark on a picture must not read as a failure, so the line
    says it marks."""
    flags = [
        {"level": "probe", "declaration": "probe.json:/regions/1", "total": 8},
        {"level": "elsewhere", "count": 3, "declaration": None},
    ]
    (line,) = figure.flag_notes(flags)
    assert "1 stage marked *" in line and "Marked, not blocked" in line
    assert figure.flag_notes([]) == []


def test_only_the_stages_a_flag_names_are_marked_in_the_legend():
    """A flag about an async operation names no region, so it marks nothing in the
    legend; the line above the panels is what covers it."""
    flags = [
        {"level": "probe", "declaration": "probe.json:/regions/2"},
        {"level": "probe", "declaration": "probe.json:/async/0/wait/0"},
        {"level": "elsewhere", "count": 1, "declaration": None},
    ]
    assert figure._flagged(flags) == frozenset({2})
    assert figure._flagged([]) == frozenset()


def test_the_figure_is_written_with_the_flags_too(tmp_path):
    """The flags reach the drawing, which is the one thing a test without eyes can say
    about a picture (the same guard the figure's own test uses)."""
    pytest.importorskip("matplotlib")
    t = decode.timeline_of(two_warps(), 2, PLAN)
    path = tmp_path / "overview.png"
    figure.write(
        [t],
        PROBE,
        None,
        export.select([t], Selection(None, None)),
        path,
        flags=[{"level": "probe", "declaration": "probe.json:/regions/0", "total": 4}],
    )
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


DRAWS_UNDER_A_GIVEN_HOME = """
import json, os, pathlib, sys

home, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
os.environ["HOME"] = str(home)
os.environ.pop("MPLCONFIGDIR", None)
os.environ.pop("XDG_CACHE_HOME", None)

from tests.unit.test_decode import PLAN, PROBE, two_warps
from weaveprof.engine import decode, export
from weaveprof.engine.export import Selection, figure
from weaveprof.engine.formats import paths

timeline = decode.timeline_of(two_warps(), 2, PLAN)
figure.write([timeline], PROBE, None, export.select([timeline], Selection(None, None)), out)

allowed = paths.left_by_a_call(out.parent)
print(json.dumps({
    "outside": sorted(
        str(one) for one in home.rglob("*")
        if not any(one == where or where in one.parents for where in allowed)
    ),
    "cache_is_there": paths.drawing_cache().is_dir(),
    "drawn": out.is_file(),
}))
"""


def test_a_fresh_interpreter_that_draws_leaves_nothing_in_the_home_it_runs_under(tmp_path):
    """Verify drawing redirects matplotlib's font cache out of `$HOME` on first import.

    A subprocess, and not because subprocesses are tidy: the drawing library works out
    its cache directory ONCE per process, when it is imported, and some earlier test in
    this suite has always imported it already. So in this process the engine's choice
    cannot be observed to work or to fail - whatever this test did, nothing would appear
    in its home, and a green would mean nothing. A fresh interpreter is the only place
    the first import is this test's.

    [measured, matplotlib 3.11] What it would do unasked: make `$HOME/.matplotlib` and
    build its font cache in it. And the half-fix this is written to catch: pointing the
    variable at a directory of ours AFTER the import moves the cache file but still
    leaves an empty `$HOME/.matplotlib` behind. So the assertion is per entry under the
    home, not per cache file - a check written on the file passes that half-fix.

    The second assertion is the positive one: the cache went where the engine says it
    goes. Without it, a home with nothing in it is also what a drawing that never
    happened leaves.
    """
    pytest.importorskip("matplotlib")
    home = tmp_path / "home"
    home.mkdir()
    (tmp_path / "out").mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("MPLCONFIGDIR", "XDG_CACHE_HOME")}
    env["HOME"] = str(home)
    drawn = tmp_path / "out" / "o.png"
    done = subprocess.run(
        [sys.executable, "-c", DRAWS_UNDER_A_GIVEN_HOME, str(home), str(drawn)],
        cwd=Path(__file__).parents[2],
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    answer = json.loads(done.stdout.splitlines()[-1])
    assert answer["drawn"] is True, "nothing was drawn, so the rest says nothing"
    assert answer["outside"] == [], f"drawing left these in the home: {answer['outside']}"
    assert answer["cache_is_there"] is True, (
        "the home is clean but the engine's own cache directory was never made, so the "
        "library put its cache somewhere neither this test nor the engine named"
    )


# --- cluster CTA coverage selection and single-CTA panel deduplication ----------


def cluster_two_cta_timeline():
    """Simulates a 2-CTA cluster persistent kernel (6 SMs, 1 CTA per SM, 2 warps per CTA).

    Even CTAs (0, 2, 4 on SMs 0, 2, 4) are Leader CTAs executing regions 0 and 1.
    Odd CTAs (1, 3, 5 on SMs 1, 3, 5) are Follower CTAs executing only region 0.
    Durations are arranged so that plain global median busy time would land on Follower
    CTA 3 (SM 3, 350 ns), whereas the median Leader CTA is CTA 2 (SM 2, 300 ns).
    """
    durations = {0: 200, 1: 250, 2: 300, 3: 350, 4: 400, 5: 450}
    segments = {}
    for cta, length in durations.items():
        sm = cta
        end = 100 + length // 2
        segments[cta * 2] = {
            "records": [(110, A, 0), (130, A_, 0)],
            "end": end,
            "sm": sm,
        }
        leader_records = [(110, B, 0), (140, B_, 0)] if cta % 2 == 0 else []
        segments[cta * 2 + 1] = {
            "records": leader_records,
            "end": end,
            "sm": sm,
        }
    return decode.timeline_of(make(segments, 12), 2, PLAN)


def test_select_prefers_cta_with_widest_region_coverage_over_idle_follower():
    """In a 2-CTA cluster kernel, Follower CTAs skip specialized warp roles. `select`
    must choose among the Leader CTAs covering the most distinct regions, then take the
    median busy SM / CTA duration within that set."""
    t = cluster_two_cta_timeline()
    shown = export.select([t], Selection(None, None))
    assert shown == Selection((2,), (2,))


def test_select_prefers_highest_coverage_cta_on_explicitly_requested_sm():
    """When an SM ran both a Follower CTA and a Leader CTA, requesting that SM still
    picks the Leader CTA covering more regions."""
    segments = {
        # CTA 0 (Follower, 1 region, 200 ns) and CTA 1 (Leader, 2 regions, 100 ns) on SM 0
        0: {"records": [(110, A, 0), (130, A_, 0)], "end": 200, "sm": 0},
        1: {"records": [], "end": 200, "sm": 0},
        2: {"records": [(110, A, 0), (120, A_, 0)], "end": 150, "sm": 0},
        3: {"records": [(110, B, 0), (120, B_, 0)], "end": 150, "sm": 0},
        # CTA 2 (Follower, 1 region, 300 ns) also on SM 0, so plain median duration is CTA 0
        4: {"records": [(110, A, 0), (130, A_, 0)], "end": 250, "sm": 0},
        5: {"records": [], "end": 250, "sm": 0},
    }
    t = decode.timeline_of(make(segments, 6), 2, PLAN)
    assert export.select([t], Selection((0,), None)) == Selection((0,), (1,))


def test_single_cta_sm_without_nested_regions_collapses_duplicate_cta_panel(tmp_path):
    """When the shown SM ran only the shown CTA and the timeline is not dense,
    drawing both an SM panel and an enlarged CTA panel duplicates the exact same warps
    and bars. Collapse them into one aligned warp panel while keeping PNG output valid."""
    t = cluster_two_cta_timeline()
    shown = export.select([t], Selection(None, None))
    assert shown == Selection((2,), (2,))
    panels = figure.layout(t, PROBE, shown, sm_count=6)
    assert len(panels) == 2
    every_sm, combined = panels
    assert combined.rows == ("W00 · producer", "W01 · consumer")
    assert "SM 2" in combined.title and "CTA 2" in combined.title
    assert combined.span == every_sm.span
    kinds = set(combined.bars["kind"].tolist())
    assert {0, 1} <= kinds  # both warp 0 (load) and warp 1 (math) present
    pytest.importorskip("matplotlib")
    out = tmp_path / "cluster_overview.png"
    figure.write([t], PROBE, None, shown, out, sm_count=6)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# --- Publication-grade 4-panel overview features --------------------------------


def _dense_spec_and_plan(*, with_async: bool = True, warp_roles: dict[str, str] | None = None):
    """Reusable multi-stage ProbeSpec + InjectionPlan for Panel B/C/D tests."""
    raw = {
        "kernel": "dense_pipeline",
        "sources": {"k.py": "sha256:" + "0" * 64},
        "regions": [
            {"name": "load_a", "file": "k.py", "lines": [10, 11], "role": "loader"},
            {"name": "gemm_mma", "file": "k.py", "lines": [12, 13], "role": "compute"},
            {
                "name": "wait_data",
                "file": "k.py",
                "lines": [14, 15],
                "role": "compute",
                "waiting": True,
            },
            {"name": "epilogue_store", "file": "k.py", "lines": [16, 17], "role": "epilogue"},
            {
                "name": "barrier_sync",
                "file": "k.py",
                "lines": [18, 19],
                "role": "sync",
                "waiting": True,
            },
        ],
    }
    if with_async:
        raw["async"] = [
            {
                "name": "tile_copy",
                "issue": {"file": "k.py", "line": 40},
                "wait": [{"file": "k.py", "line": 41}],
                "slot": "s",
            }
        ]
    if warp_roles is not None:
        raw["warp_roles"] = warp_roles
    probe = ProbeSpec.model_validate(raw)
    sites = []
    for i in range(5):
        sites.append(site(1 + 2 * i, 10 + 2 * i, True, (SiteKind.REGION_BEGIN, f"/regions/{i}")))
        sites.append(site(2 + 2 * i, 11 + 2 * i, False, (SiteKind.REGION_END, f"/regions/{i}")))
    if with_async:
        sites.extend(
            [
                site(20, 40, True, (SiteKind.ISSUE, "/async/0/issue")),
                site(21, 41, True, (SiteKind.WAIT_BEGIN, "/async/0/wait/0")),
                site(22, 42, False, (SiteKind.WAIT_END, "/async/0/wait/0")),
            ]
        )
    plan = InjectionPlan(
        "demo", tuple(sites), (ScopeSite("k", "k.py", 1, True, (), (1, 50), 0),), {}
    )
    return probe, plan


def _build_persistent_dense_timeline(
    *,
    n_sms: int = 4,
    n_iters: int = 96,
    with_async: bool = True,
    peak_wait_iter: int = 56,
    warp_roles: dict[str, str] | None = None,
):
    """Build a dense persistent kernel with prologue barrier + 96 main-loop iters."""
    probe, plan = _dense_spec_and_plan(with_async=with_async, warp_roles=warp_roles)
    wpc = 3
    segs = {}
    for cta in range(n_sms):
        for w in range(wpc):
            seg = cta * wpc + w
            # Long prologue barrier (2000 ns) BEFORE loop starts at t=3000 ns.
            recs = [(500, 9, 0), (2500, 10 | END, 0)]
            for it in range(n_iters):
                base = 3000 + it * 1000
                slot = it % 4
                if w == 0:
                    recs.append((base, 1, 0))
                    if with_async:
                        recs.append((base + 100, 20, slot))
                    recs.append((base + 320, 2 | END, 0))
                elif w == 1:
                    if with_async and it >= 3:
                        w_slot = (it - 3) % 4
                        w_dur = 600 if it == peak_wait_iter else 40
                        recs.append((base + 150, 21, w_slot))
                        recs.append((base + 150 + w_dur, 22 | END, w_slot))
                        recs.append((base + 150 + w_dur + 10, 3, 0))
                        recs.append((base + 960, 4 | END, 0))
                    else:
                        if it == peak_wait_iter:
                            recs.append((base + 150, 5, 0))
                            recs.append((base + 700, 6 | END, 0))
                            recs.append((base + 710, 3, 0))
                            recs.append((base + 960, 4 | END, 0))
                        else:
                            recs.append((base + 150, 3, 0))
                            recs.append((base + 920, 4 | END, 0))
                else:
                    if it % 4 == 3:
                        recs.append((base + 200, 7, 0))
                        recs.append((base + 880, 8 | END, 0))
            if w == 1 and with_async:
                # Drain the final 3 pipeline stages so W1 waits on all `n_iters` issues.
                n_drain = min(3, n_iters)
                for drain in range(n_drain):
                    d_base = 3000 + n_iters * 1000 + drain * 120
                    d_slot = (n_iters - n_drain + drain) % 4
                    recs.append((d_base + 10, 21, d_slot))
                    recs.append((d_base + 50, 22 | END, d_slot))
            end_c = 3000 + n_iters * 1000 + 500
            segs[seg] = {
                "t0": 1000,
                "c0": 0,
                "rate": 1.0,
                "end": end_c,
                "sm": cta,
                "records": recs,
            }
    tl = decode.timeline_of(make(segs, n_sms * wpc, size_log2=11), wpc, plan)
    return probe, tl


def _png_dpi(data: bytes) -> tuple[int, int]:
    """Read horizontal & vertical DPI from a PNG file's `pHYs` chunk."""
    pos = 8
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        if ctype == b"pHYs" and length == 9:
            ppu_x, ppu_y, unit = struct.unpack(">IIB", chunk)
            assert unit == 1  # metres
            return round(ppu_x * 0.0254), round(ppu_y * 0.0254)
        pos += 12 + length
    raise AssertionError("PNG has no pHYs DPI chunk")


def test_semantic_palette_assigns_families_and_keeps_40_plus_unique_non_grey():
    names = [
        ("gemm_mma", False, "compute"),
        ("load_tile", False, "load"),
        ("epilogue_quant", False, "epilogue"),
        ("store_out", False, "store"),
        ("wait_bar", True, "wait"),
        ("barrier_sync", False, "barrier"),
        ("comm_pull", False, "comm"),
        ("dispatch_scatter", False, "dispatch"),
        ("reduce_sum", False, "reduce"),
    ]
    probe = ProbeSpec.model_validate(
        {
            "kernel": "pal",
            "sources": {"k.py": "sha256:" + "0" * 64},
            "regions": [
                {"name": n, "file": "k.py", "lines": [i + 1, i + 2], "waiting": w}
                for i, (n, w, _) in enumerate(names)
            ],
        }
    )
    for reg, (_, _, expected_fam) in zip(probe.regions, names, strict=True):
        assert figure._region_family(reg) == expected_fam
    hexes = figure._region_hex_colours(probe.regions)
    assert len(set(hexes)) == len(names)
    # gemm_mma is blue-dominant, load_tile is green-dominant, epilogue_quant is warm orange
    r_g, g_g, b_g = figure._hex_to_rgb_u8(hexes[0])
    r_l, g_l, b_l = figure._hex_to_rgb_u8(hexes[1])
    r_e, g_e, b_e = figure._hex_to_rgb_u8(hexes[2])
    assert b_g > r_g and g_l > r_l and r_e > b_e
    # 44 distinct regions all receive unique non-grey colors
    many = figure._colours(44)
    assert len(set(many)) == 44
    assert all(not (abs(r - g) < 0.02 and abs(g - b) < 0.02) for r, g, b in many)


def test_panel_b_raster_exact_sm_time_fraction_aggregation():
    """Panel B builds a 1-row-per-SM (n_sms, PANEL_B_IMG_W, 3) uint8 RGB bitmap where:
    - Idle SMs remain pure white (255, 255, 255);
    - Dominant non-waiting stage wins by continuous warp-time fraction (short nested waits
      do NOT overwrite active compute blocks);
    - Wide waiting periods where wait time dominates active work show PANEL_B_WAIT_RGB;
    - Nested regions use exact self-time (inner epilogue subtracts from outer load)."""
    probe, plan = _dense_spec_and_plan(with_async=False)
    # Total duration = 1000 us = 1_000_000 ns (2000 bins -> 500 ns/bin).
    # On SM 0:
    # - Warp 0 runs gemm_mma across [100_000, 900_000] ns, with short 100 ns waits every 500 ns
    #   in [120_000, 420_000] (20% wait -> active work still dominates!) and a wide 40_000 ns
    #   wait across [500_000, 540_000] while warp 1 is idle (wait dominates 100%!).
    # - Warp 1 runs load_a [100_000, 500_000] with nested epilogue_store [200_000, 400_000]
    #   (self-time in [200_000, 400_000] is epilogue_store, not double-counted load_a).
    recs_w0 = [(100_000, 3, 0)]
    for t in range(120_000, 420_000, 500):
        recs_w0.append((t, 5, 0))
        recs_w0.append((t + 100, 6 | END, 0))
    recs_w0.append((500_000, 5, 0))
    recs_w0.append((540_000, 6 | END, 0))
    recs_w0.append((900_000, 4 | END, 0))

    recs_w1 = [
        (100_000, 1, 0),  # load_a (outer)
        (200_000, 7, 0),  # epilogue_store (inner)
        (400_000, 8 | END, 0),
        (500_000, 2 | END, 0),
    ]
    tl = decode.timeline_of(
        make(
            {
                0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1_000_000, "sm": 0, "records": recs_w0},
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1_000_000, "sm": 0, "records": recs_w1},
            },
            2,
            size_log2=12,
        ),
        2,
        plan,
    )
    panel_b = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=3)[0]
    assert panel_b.raster is not None
    assert panel_b.raster.dtype == np.uint8
    assert panel_b.raster.shape == (3, figure.PANEL_B_IMG_W, 3)

    hexes = figure._region_hex_colours(probe.regions)
    gemm_rgb = np.array(figure._hex_to_rgb_u8(hexes[1]), dtype=np.uint8)
    epilogue_rgb = np.array(figure._hex_to_rgb_u8(hexes[3]), dtype=np.uint8)
    wait_rgb = np.array(figure.PANEL_B_WAIT_RGB, dtype=np.uint8)

    # Idle SMs 1 and 2 (rows 1 and 2) remain pure white.
    assert np.all(panel_b.raster[1:, :, :] == 255)
    # In [220_000, 380_000] ns (bins 440..760): warp 1 is 100% epilogue_store while warp 0
    # is 80% gemm_mma + 20% short wait -> epilogue_store (100% self-time) beats gemm (80%)
    # and wait (20%) does NOT overwrite active work!
    epi_slice = panel_b.raster[0, 450:750, :]
    assert np.all(epi_slice == epilogue_rgb)
    # In [600_000, 880_000] ns (bins 1200..1760): only warp 0 runs gemm_mma (0.5x concurrency),
    # rendered as a softened (lightened) shade of gemm_rgb, never white or wait!
    gemm_slice = panel_b.raster[0, 1220:1740, :]
    assert np.all(gemm_slice[:, 2] > gemm_slice[:, 0])  # still blue-dominant like gemm_rgb
    assert not np.all(gemm_slice == 255)
    # In [505_000, 535_000] ns (bins 1010..1070): warp 1 is done and warp 0 is 100% waiting
    # -> calm warm-sand waiting tone (lightened by 0.5x SM occupancy) dominates!
    wide_wait_slice = panel_b.raster[0, 1015:1065, :]
    assert np.all(wide_wait_slice[:, 0] > wide_wait_slice[:, 1])
    assert np.all(wide_wait_slice[:, 1] > wide_wait_slice[:, 2])
    assert np.max(np.abs(wide_wait_slice.astype(int) - wait_rgb.astype(int))) <= 25
    assert not np.all(wide_wait_slice == 255)
    # Silence unused variable check for gemm_rgb (confirm blue-dominant base)
    assert gemm_rgb[2] > gemm_rgb[0]


def test_panel_c_roles_async_depth_same_warp_no_double_count_and_margin_rescue(tmp_path):
    """Verifies Panel C's 3-tier roles, exact async depth sweep-line (without same-warp 2x
    double-counting), and dynamic left-margin rescue + prefix-preserving truncation."""
    pytest.importorskip("matplotlib")
    # 1. Same-warp async issue + wait: depth must be 1 (never 2x double-counted).
    same_warp_tl = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 1000,
                    "sm": 0,
                    "records": [
                        (100, 7, 0),  # issue slot 0 at 0.1 us
                        (400, 8, 0),  # wait begin at 0.4 us
                        (500, 9 | END, 0),  # wait end at 0.5 us
                    ],
                },
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []},
            },
            2,
        ),
        2,
        PLAN,
    )
    panel_c_same = figure.layout(same_warp_tl, PROBE, Selection((0,), (0,)))[1]
    assert panel_c_same.rows == ("W00 · tile", "W01 · unobserved")
    assert panel_c_same.unobserved_rows == frozenset({1})
    assert not hasattr(panel_c_same, "right_stats")
    assert len(panel_c_same.async_strips) == 1
    strip0 = panel_c_same.async_strips[0]
    assert strip0.row == 0 and strip0.max_depth == 1 and strip0.avg_depth == pytest.approx(1.0)

    # 2. Uniform kernel (all warps execute the exact same regions with no role): clean W00/W01.
    uniform_probe = ProbeSpec.model_validate(
        {
            "kernel": "uniform_gemm",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "load", "file": "k.cu", "lines": [10, 12]},
                {"name": "math", "file": "k.cu", "lines": [20, 30]},
                {"name": "wait_data", "file": "k.cu", "lines": [22, 24], "waiting": True},
            ],
        }
    )
    uniform_tl = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 500,
                    "sm": 0,
                    "records": [(100, A, 0), (200, A_, 0)],
                },
                1: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 500,
                    "sm": 0,
                    "records": [(100, A, 0), (200, A_, 0)],
                },
            },
            2,
        ),
        2,
        PLAN,
    )
    panel_c_uni = figure.layout(uniform_tl, uniform_probe, Selection((0,), (0,)))[1]
    assert panel_c_uni.rows == ("W00", "W01")

    # 3a. Medium-long explicit warp role: rescued by dynamic left_m expansion without truncation.
    med_role = "SuperLongSpecializedTileSchedulerAndAsynchronousMemoryPrefetchPipelineWarp"
    med_probe = PROBE.model_copy(update={"warp_roles": {"0": med_role, "1": "Consumer MMA"}})
    tl_long = decode.timeline_of(two_warps(), 2, PLAN)
    med_panels = figure.layout(tl_long, med_probe, Selection((0,), (0,)))
    assert med_panels[1].rows == (f"W00 · {med_role}", "W01 · Consumer MMA")
    res_med = figure._draw(med_panels, tl_long, med_probe, None, tmp_path / "med_roles.png")
    assert figure.LEFT_M_INIT_MAX < res_med["left_m"] <= figure.LEFT_M_MAX + 1e-9
    assert res_med["extra_draws"] == 1
    assert res_med["truncated"] is False
    assert res_med["min_x0"] >= 2.0

    # 3b. Extreme explicit warp role (>130 chars): clamps at LEFT_M_MAX (0.35) + binary truncation.
    huge_role = med_role + "WithMultiStageDoubleBufferedSharedMemoryTileConsumerCoordinator"
    huge_probe = PROBE.model_copy(update={"warp_roles": {"0": huge_role, "1": "Consumer MMA"}})
    huge_panels = figure.layout(tl_long, huge_probe, Selection((0,), (0,)))
    out = tmp_path / "huge_roles.png"
    res = figure._draw(huge_panels, tl_long, huge_probe, None, out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert res["left_m"] == pytest.approx(figure.LEFT_M_MAX, abs=1e-6)
    assert res["extra_draws"] <= figure.LEFT_RESCUE_MAX_EXTRA_DRAWS
    assert res["truncated"] is True
    assert res["min_x0"] >= 2.0
    w0_rendered = res["warp_labels"][0][0]
    assert w0_rendered.startswith("W00 · ") and w0_rendered.endswith("\u2026")
    assert len(w0_rendered) < len(f"W00 · {huge_role}")


def test_panel_d_dense_async_and_no_async_trigger_32_iter_window_and_sync_magenta():
    """Dense persistent kernels trigger Panel D (delta_px < 32), anchor 32-iter zoom on the
    in-loop peak wait (ignoring longer prologue barrier), synchronize zoom_span across Panels
    B/C/D, and work identically even when `async: []`."""
    # Case A: with async ops (peak wait at iter 56 => ~59 us; prologue barrier at 0.5-2.5 us)
    probe_a, tl_a = _build_persistent_dense_timeline(
        with_async=True,
        peak_wait_iter=56,
        warp_roles={"0": "Loader", "1": "Compute MMA", "2": "Epilogue"},
    )
    shown_a = export.select([tl_a], Selection(None, None))
    panels_a = figure.layout(tl_a, probe_a, shown_a, sm_count=6)
    assert len(panels_a) == 3
    pb, pc, pd = panels_a
    assert pb.kind == "sm_waterfall" and pc.kind == "warps" and pd.kind == "zoom"
    assert pb.zoom_span is not None
    assert pb.zoom_span == pc.zoom_span == pd.zoom_span == pd.span
    z0, z1 = pd.span
    # Must NOT anchor on the 2000 ns prologue barrier at [0.5, 2.5] us; must cover iter 56 (~59 us).
    assert z0 > 30.0 and z0 < 59.0 < z1
    assert (z1 - z0) < 0.55 * (pb.span[1] - pb.span[0])
    assert "32-iter" in pd.title
    # Depth strips on Panel C and Panel D reach depth >= 3.
    assert any(s.max_depth >= 3 for s in pc.async_strips)
    assert any(s.max_depth >= 3 for s in pd.async_strips)

    # Case B: zero async ops (`async: []`) dense loop kernel STILL triggers Panel D!
    probe_no_async, tl_no_async = _build_persistent_dense_timeline(
        with_async=False, peak_wait_iter=60
    )
    shown_b = export.select([tl_no_async], Selection(None, None))
    panels_b = figure.layout(tl_no_async, probe_no_async, shown_b, sm_count=6)
    assert len(panels_b) == 3
    assert panels_b[0].zoom_span == panels_b[1].zoom_span == panels_b[2].span
    zb0, zb1 = panels_b[2].span
    assert zb0 > 30.0 and zb0 < 63.0 < zb1  # anchored near iter 60 wait (~63 us)


def test_panel_d_multi_cta_selects_peak_wait_or_p50_cta():
    """When one SM runs multiple dense CTAs, Panel D isolates the peak-wait CTA (>0.5% wait),
    or falls back to the steady-state p50 CTA when waits are absent."""
    probe, plan = _dense_spec_and_plan(with_async=False)

    def _multi_cta_tl(*, inject_wait_on_cta: int | None):
        segs = {}
        # 5 sequential CTAs on SM 0, each 20 iters × 1000 ns (total 100 us -> delta_px ~24 < 32)
        durations_iters = [18, 20, 22, 24, 26]
        t_cur = 0
        for cta, n_it in enumerate(durations_iters):
            recs = []
            for it in range(n_it):
                b = it * 1000
                if inject_wait_on_cta == cta and it % 2 == 0:
                    recs.append((b, 5, 0))
                    recs.append((b + 400, 6 | END, 0))
                    recs.append((b + 420, 3, 0))
                    recs.append((b + 950, 4 | END, 0))
                else:
                    recs.append((b, 3, 0))
                    recs.append((b + 900, 4 | END, 0))
            end_c = n_it * 1000
            segs[cta] = {
                "t0": t_cur,
                "c0": 0,
                "rate": 1.0,
                "end": end_c,
                "sm": 0,
                "records": recs,
            }
            t_cur += end_c + 500
        return decode.timeline_of(make(segs, len(durations_iters), size_log2=10), 1, plan)

    # With heavy waits on CTA 3 -> Panel D picks CTA 3 ("peak-wait CTA").
    tl_wait = _multi_cta_tl(inject_wait_on_cta=3)
    panels_wait = figure.layout(tl_wait, probe, Selection((0,), (2,)), sm_count=1)
    assert len(panels_wait) == 3
    assert panels_wait[2].zoom_cta == 3
    assert "peak-wait CTA" in panels_wait[2].title
    # Panel C keeps the whole core life: all 5 serial CTAs share the one warp row.
    assert panels_wait[1].panel_cta is None and panels_wait[1].cta_count == 5
    assert len(panels_wait[1].rows) == 1
    assert "not drawn" not in panels_wait[1].x_label

    # Without waits -> Panel D picks median-duration CTA 2 ("steady-state p50 CTA").
    tl_clean = _multi_cta_tl(inject_wait_on_cta=None)
    panels_clean = figure.layout(tl_clean, probe, Selection((0,), (0,)), sm_count=1)
    assert len(panels_clean) == 3
    assert panels_clean[2].zoom_cta == 2
    assert "p50 CTA" in panels_clean[2].title
    assert panels_clean[1].panel_cta is None and panels_clean[1].cta_count == 5
    assert len(panels_clean[1].rows) == 1
    assert "not drawn" not in panels_clean[1].x_label


def test_panel_a_duck_typed_curves_link_autohide_legend_above_card_and_200_dpi(tmp_path):
    """Panel A passes duck-typed curve label/short through, hides near-zero link_tx/rx (<0.5%),
    places its legend strictly above axes (no curve occlusion), draws the bottom Hardware Summary
    Card, formats the top header, and writes PNG at configured DPI."""
    pytest.importorskip("matplotlib")

    @dataclass
    class CurveSpec:
        name: str
        label: str
        short: str

    probe, tl = _build_persistent_dense_timeline(
        n_sms=4,
        n_iters=96,
        with_async=True,
        warp_roles={"0": "DMA Loader", "1": "Tensor MMA", "2": "Epilogue"},
    )
    shown = export.select([tl], Selection(None, None))
    t_ns = np.linspace(0, float(tl.warps["end"].max()), 40).astype(np.int64)
    hw = np.zeros(
        40,
        dtype=[
            ("time", "<i8"),
            ("tensor_active_pct", "<f8"),
            ("memory_bw_pct", "<f8"),
            ("link_tx_pct", "<f8"),
            ("link_rx_pct", "<f8"),
            ("sm_active_pct", "<f8"),
        ],
    )
    hw["time"] = t_ns
    hw["tensor_active_pct"] = 82.0
    hw["memory_bw_pct"] = 48.0
    hw["link_tx_pct"] = 0.2  # max < 0.5% -> MUST be auto-hidden!
    hw["link_rx_pct"] = 14.5  # max >= 0.5% -> MUST be shown!
    hw["sm_active_pct"] = 75.0
    curves = [
        CurveSpec("tensor_active_pct", "Custom Tensor Pipe %", "Tensor Pipe"),
        CurveSpec("memory_bw_pct", "Custom Memory BW %", "Mem BW"),
        CurveSpec("link_tx_pct", "Custom Link TX %", "Link TX"),
        CurveSpec("link_rx_pct", "Custom Link RX %", "Link RX"),
        CurveSpec("sm_active_pct", "Active SMs %", "SM Active"),
    ]

    panels = figure.layout(tl, probe, shown, sm_count=6)
    out = tmp_path / "full_4panel.png"
    mg4 = figure.multi_gpu_layout([tl] * 4, probe, gpu_labels=["0", "1", "2", "3"], shown_gpu="0")
    info = figure._draw(
        panels,
        tl,
        probe,
        None,
        out,
        hardware=hw,
        curves=curves,
        device_name="Demo-GPU",
        arch="arch_90",
        hw_freq_hz=200_000,
        n_gpus=4,
        multi_gpu=mg4,
    )
    raw_png = out.read_bytes()
    assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert _png_dpi(raw_png) == (figure.DPI, figure.DPI)
    assert info["hw_card_drawn"] is True
    assert "link_tx_pct" not in info["hw_curves"]
    assert "link_rx_pct" in info["hw_curves"]
    assert "Custom Tensor Pipe %" in info["panel_a_legend_labels"]
    assert "Custom Link TX %" not in info["panel_a_legend_labels"]
    # Panel A legend sits strictly above the Panel A plot area (never occludes curves).
    assert info["panel_a_legend_y0"] >= info["panel_a_axes_y1"] - 1.0
    assert "dense_pipeline (Demo-GPU)" in info["main_title"]
    assert "4 GPUs" in info["main_title"]
    assert "arch_90" in info["subtitle"] and "200 kHz requested HW metrics" in info["subtitle"]

    # Empty timeline renders without raising or emitting singular-xlim warnings.
    empty_tl = decode.timeline_of(make({}, 2), 2, PLAN)
    empty_out = tmp_path / "empty.png"
    figure.write([empty_tl], PROBE, None, Selection(None, None), empty_out, sm_count=2)
    assert empty_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_panel_d_multi_cta_unions_overlapping_waits_per_warp_and_sums_across_warps():
    """Panel D peak-wait selection merges overlapping/nested waits per warp (matching right-side
    stats) while summing concurrent waits across distinct warps in the same CTA."""
    spec, plan = _dense_spec_and_plan(with_async=False)

    # 1. Single-warp nested waits: CTA 0 has 6 us enclosing 4 us (union 6%, raw sum would be 10%),
    # CTA 1 has 8 us (8%) -> MUST pick CTA 1, matching Panel D right-side stats.
    segs_overlap = {}
    for cta in (0, 1):
        recs = []
        for j in range(45):
            b = j * 1000
            recs += [(b, 1, 0), (b + 200, 2 | END, 0)]
        if cta == 0:
            # Nested waiting regions: region 2 (wait_data) [50..56 us] enclosing region 4 [51..55]
            recs += [(50_000, 5, 0), (51_000, 9, 0), (55_000, 10 | END, 0), (56_000, 6 | END, 0)]
        else:
            recs += [(50_000, 5, 0), (58_000, 6 | END, 0)]
        segs_overlap[cta] = {
            "t0": cta * 100_000,
            "c0": 0,
            "rate": 1.0,
            "end": 100_000,
            "sm": 0,
            "records": recs,
        }
    tl_ov = decode.timeline_of(make(segs_overlap, 2, size_log2=10), 1, plan)
    panels_ov = figure.layout(tl_ov, spec, Selection((0,), (0,)), sm_count=1)
    assert len(panels_ov) == 3
    assert panels_ov[2].zoom_cta == 1
    assert "peak-wait CTA" in panels_ov[2].title
    # Panel D omits the removed right-side text column and selects CTA 1 (8% > merged 6%).
    assert not hasattr(panels_ov[2], "right_stats")
    assert panels_ov[2].zoom_span is not None
    assert panels_ov[2].zoom_span[0] >= 95.0 and panels_ov[2].zoom_span[1] <= 200.5

    # 2. Multi-warp concurrent waits: 2 warps/CTA. CTA 0 has 1 warp waiting 8 us (4% CTA avg);
    # CTA 1 has BOTH warps concurrently waiting 6 us (6% CTA avg) -> MUST pick CTA 1.
    segs_multi = {}
    for cta in (0, 1):
        for w in (0, 1):
            recs = []
            for j in range(45):
                b = j * 1000
                recs += [(b, 1, 0), (b + 200, 2 | END, 0)]
            if cta == 0 and w == 0:
                recs += [(50_000, 5, 0), (58_000, 6 | END, 0)]
            elif cta == 1:
                recs += [(50_000, 5, 0), (56_000, 6 | END, 0)]
            segs_multi[cta * 2 + w] = {
                "t0": cta * 100_000,
                "c0": 0,
                "rate": 1.0,
                "end": 100_000,
                "sm": 0,
                "records": recs,
            }
    tl_mw = decode.timeline_of(make(segs_multi, 4, size_log2=10), 2, plan)
    panels_mw = figure.layout(tl_mw, spec, Selection((0,), (0,)), sm_count=1)
    assert len(panels_mw) == 3
    assert panels_mw[2].zoom_cta == 1
    assert "peak-wait CTA" in panels_mw[2].title


def test_panel_d_no_async_multi_stage_counts_true_iterations_and_handles_non_repeating():
    """Without async ops:
    1. A 96-iteration loop with 2 stages per iteration (`load` + `math`) estimates iterations
       from a single repeating stage, slicing ~32 full iterations (not ~17).
    2. When no single region repeats enough to identify a loop, Panel D still zooms on the
       dense burst without falsely claiming `32-iter` in its title."""
    # Case 1: 96 iterations × [load, math] on warp 0, no async ops
    spec, plan = _dense_spec_and_plan(with_async=False)
    recs = []
    for i in range(96):
        b = 1000 * (i + 1)
        recs += [(b, 1, 0), (b + 300, 2 | END, 0), (b + 500, 3, 0), (b + 800, 4 | END, 0)]
    tl = decode.timeline_of(
        make(
            {0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs}},
            1,
            size_log2=11,
        ),
        1,
        plan,
    )
    panels = figure.layout(tl, spec, Selection((0,), (0,)), sm_count=1)
    assert len(panels) == 3
    pd = panels[2]
    assert "32-iter" in pd.title
    load_cnt = int((pd.bars["kind"] == 0).sum())
    math_cnt = int((pd.bars["kind"] == 1).sum())
    assert 31 <= load_cnt <= 34 and 31 <= math_cnt <= 34

    # Case 2: 60 distinct one-off regions (count=1 each, delta_px < 32, no repeating loop)
    n_distinct = 60
    raw = {
        "kernel": "unrolled_stages",
        "sources": {"k.py": "sha256:" + "0" * 64},
        "regions": [
            {"name": f"stage_{i}", "file": "k.py", "lines": [10 + 2 * i, 11 + 2 * i]}
            for i in range(n_distinct)
        ],
    }
    probe_u = ProbeSpec.model_validate(raw)
    sites_u = []
    recs_u = []
    for i in range(n_distinct):
        bid, eid = 1 + 2 * i, 2 + 2 * i
        sites_u.append(site(bid, 10 + 2 * i, True, (SiteKind.REGION_BEGIN, f"/regions/{i}")))
        sites_u.append(site(eid, 11 + 2 * i, False, (SiteKind.REGION_END, f"/regions/{i}")))
        b = 1000 * (i + 1)
        recs_u += [(b, bid, 0), (b + 600, eid | END, 0)]
    plan_u = InjectionPlan(
        "demo", tuple(sites_u), (ScopeSite("k", "k.py", 1, True, (), (1, 300), 0),), {}
    )
    tl_u = decode.timeline_of(
        make(
            {0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs_u}},
            1,
            size_log2=10,
        ),
        1,
        plan_u,
    )
    panels_u = figure.layout(tl_u, probe_u, Selection((0,), (0,)), sm_count=1)
    assert len(panels_u) == 3
    assert "32-iter" not in panels_u[2].title


def test_panel_c_and_d_match_per_cta_roles_on_heterogeneous_ctas():
    """Heterogeneous CTAs keep their own roles on Panel C (per CTA slot) and Panel D."""
    # Concurrent heterogeneous CTAs on the same SM (Slot 0 producer, Slot 1 consumer)
    tl_same_sm = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 100,
                    "sm": 0,
                    "records": [(10, A, 0), (20, A_, 0)],
                },
                1: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 100,
                    "sm": 0,
                    "records": [(10, B, 0), (20, B_, 0)],
                },
            },
            2,
        ),
        1,
        PLAN,
    )
    panels_c = figure.layout(tl_same_sm, PROBE, Selection((0,), (0,)), zoom_window=(0.0, 0.05))
    assert panels_c[1].rows == ("CTA 0 · W00 · producer", "CTA 1 · W00 · consumer")
    assert panels_c[2].rows == ("W00 · producer",)


def test_figure_level_header_and_legend_stay_within_canvas_and_keep_spill_flag(tmp_path):
    """Extreme kernel name, 220-char region names with Spill `*`, and 260-char warp role
    stay strictly within canvas horizontal bounds while keeping Spill `*` and `W00 · `."""
    pytest.importorskip("matplotlib")
    spec, tl = _build_persistent_dense_timeline(
        n_sms=2, warp_roles={"0": "load", "1": "math", "2": "store"}
    )
    hw = np.zeros(
        48,
        dtype=[("time", "<i8")]
        + [(s, "<f8") for s in ("tensor_active_pct", "memory_bw_pct", "sm_active_pct")],
    )
    hw["time"] = np.arange(len(hw)) * 2000
    hw["tensor_active_pct"] = 70.0
    hw["memory_bw_pct"] = 50.0
    hw["sm_active_pct"] = 80.0
    extreme = spec.model_copy(
        update={
            "kernel": "K" * 220,
            "warp_roles": {"0": "verylong" * 33, "1": "math", "2": "store"},
            "regions": tuple(r.model_copy(update={"name": "R" * 220}) for r in spec.regions),
        }
    )
    out = tmp_path / "extreme_bounds.png"
    panels = figure.layout(tl, extreme, Selection((0,), (0,)))
    info = figure._draw(
        panels,
        tl,
        extreme,
        None,
        out,
        hardware=hw,
        flagged=frozenset({1}),
        notes=figure.flag_notes([{"level": "probe", "declaration": "probe.json:/regions/1"}]),
    )
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    cw = info["canvas_width"]
    assert info["extra_draws"] <= figure.LEFT_RESCUE_MAX_EXTRA_DRAWS
    assert info["min_x0"] >= 2.0
    assert all(2.0 <= b[0] and b[2] <= cw - 2.0 for b in info["header_bboxes"])
    assert all(2.0 <= b[0] and b[2] <= cw - 2.0 for b in info["legend_bboxes"])
    assert info["panel_a_legend_y0"] >= info["panel_a_axes_y1"] - 1.0
    # Spill `*` marker is strictly preserved even after region legend truncation.
    assert info["legend1_labels"][1].endswith("\u2026 *")
    assert info["warp_labels"][0][0].startswith("W00 · ")
    assert info["warp_labels"][0][0].endswith("\u2026")


def test_empty_timelines_idle_sm_and_sweep_line_depth_merge(tmp_path):
    """Empty timelines raise ValueError, selecting an idle SM returns an empty Panel C
    without IndexError, and `_merge_cta_depth_segments` takes exact max depth in O(N log N)."""
    with pytest.raises(ValueError, match="at least one Timeline"):
        figure.write([], PROBE, None, Selection(None, None), tmp_path / "none.png")

    tl = decode.timeline_of(two_warps(), 2, PLAN)
    idle_sel = export.select([tl], Selection((1,), None))
    panels = figure.layout(tl, PROBE, idle_sel, sm_count=2)
    assert panels[1].rows == ()

    # Exact overlapping max-depth merge & coalescing
    merged = figure._merge_cta_depth_segments(
        [
            [(0.0, 4.0, 1), (4.0, 6.0, 2)],
            [(1.0, 3.0, 3), (3.0, 5.0, 2)],
        ]
    )
    assert merged == [(0.0, 1.0, 1), (1.0, 3.0, 3), (3.0, 6.0, 2)]

    # Scaling check: 4000 segments merge cleanly with exact count
    ivs = [
        [(float(i), i + 0.25, 1) for i in range(2000)],
        [(i + 0.4, i + 0.7, 2) for i in range(2000)],
    ]
    assert len(figure._merge_cta_depth_segments(ivs)) == 4000


def test_panel_d_multi_cta_handles_heterogeneous_stages_and_partial_async_ctas():
    """Per-CTA stream selection ensures heterogeneous CTAs on the same SM all compete
    fairly in Panel D wait/p50 selection — whether they loop on different regions, only a
    subset uses async ops, or only some CTAs have an identifiable repeating loop."""
    # 1. Heterogeneous stages on SM 0: CTA 0 loops on load_a (6% wait), CTA 1 loops on
    # gemm_mma (8% wait) -> BOTH enter candidates and CTA 1 wins as peak-wait CTA.
    spec, plan = _dense_spec_and_plan(with_async=False)
    segs_het = {}
    for cta in (0, 1):
        tag = 1 if cta == 0 else 3  # load_a vs gemm_mma
        recs = []
        for j in range(45):
            b = j * 1000
            recs.extend([(b, tag, 0), (b + 200, (tag + 1) | END, 0)])
        recs.extend([(50_000, 5, 0), (56_000 if cta == 0 else 58_000, 6 | END, 0)])
        segs_het[cta] = {
            "t0": cta * 100_000,
            "c0": 0,
            "rate": 1.0,
            "end": 100_000,
            "sm": 0,
            "records": recs,
        }
    tl_het = decode.timeline_of(make(segs_het, 2, size_log2=10), 1, plan)
    panels_het = figure.layout(tl_het, spec, Selection((0,), (0,)), sm_count=1)
    assert len(panels_het) == 3
    assert panels_het[2].zoom_cta == 1
    assert "peak-wait CTA" in panels_het[2].title

    # 2. Partial async on SM 0: CTA 0 uses async issues (6% wait), CTA 1 has NO async ops
    # and loops on gemm_mma (8% wait) -> CTA 1 still enters candidates and wins.
    spec_a, plan_a = _dense_spec_and_plan(with_async=True)
    segs_pa = {}
    recs0 = []
    for j in range(45):
        b = j * 1000
        recs0.extend([(b, 20, j % 4), (b + 100, 1, 0), (b + 250, 2 | END, 0)])
    recs0.extend([(50_000, 5, 0), (56_000, 6 | END, 0)])
    recs1 = []
    for j in range(45):
        b = j * 1000
        recs1.extend([(b, 3, 0), (b + 200, 4 | END, 0)])
    recs1.extend([(50_000, 5, 0), (58_000, 6 | END, 0)])
    segs_pa[0] = {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs0}
    segs_pa[1] = {"t0": 100_000, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs1}
    tl_pa = decode.timeline_of(make(segs_pa, 2, size_log2=10), 1, plan_a)
    panels_pa = figure.layout(tl_pa, spec_a, Selection((0,), (0,)), sm_count=1)
    assert len(panels_pa) == 3
    assert panels_pa[2].zoom_cta == 1
    assert "peak-wait CTA" in panels_pa[2].title

    # 3. Per-CTA identified_iters flag: CTA 0 has 60 repeating stages (4% wait, identified=True),
    # CTA 1 has 60 distinct one-off regions (9% wait, identified=False) -> CTA 1 wins and its
    # 60-event window does NOT falsely claim `32-iter`.
    n_dist = 60
    probe_m = ProbeSpec.model_validate(
        {
            "kernel": "mixed_ident",
            "sources": {"k.py": "sha256:" + "0" * 64},
            "regions": [
                {"name": "wait_reg", "file": "k.py", "lines": [4, 5], "waiting": True},
                *[
                    {"name": f"st_{i}", "file": "k.py", "lines": [10 + 2 * i, 11 + 2 * i]}
                    for i in range(n_dist)
                ],
            ],
        }
    )
    sites_m = [
        site(1, 4, True, (SiteKind.REGION_BEGIN, "/regions/0")),
        site(2, 5, False, (SiteKind.REGION_END, "/regions/0")),
    ]
    for i in range(n_dist):
        ref = f"/regions/{i + 1}"
        sites_m.append(site(3 + 2 * i, 10 + 2 * i, True, (SiteKind.REGION_BEGIN, ref)))
        sites_m.append(site(4 + 2 * i, 11 + 2 * i, False, (SiteKind.REGION_END, ref)))
    plan_m = InjectionPlan(
        "demo", tuple(sites_m), (ScopeSite("k", "k.py", 1, True, (), (1, 300), 0),), {}
    )
    recs_m0 = []
    for i in range(n_dist):
        b = i * 1000
        recs_m0.extend([(b, 3, 0), (b + 400, 4 | END, 0)])
    recs_m0.extend([(70_000, 1, 0), (74_000, 2 | END, 0)])  # 4% wait
    recs_m1 = []
    for i in range(n_dist):
        b = i * 1000
        recs_m1.extend([(b, 3 + 2 * i, 0), (b + 400, (4 + 2 * i) | END, 0)])
    recs_m1.extend([(70_000, 1, 0), (79_000, 2 | END, 0)])  # 9% wait
    tl_m = decode.timeline_of(
        make(
            {
                0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs_m0},
                1: {
                    "t0": 100_000,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 100_000,
                    "sm": 0,
                    "records": recs_m1,
                },
            },
            2,
            size_log2=10,
        ),
        1,
        plan_m,
    )
    panels_m = figure.layout(tl_m, probe_m, Selection((0,), (0,)), sm_count=1)
    assert len(panels_m) == 3
    assert panels_m[2].zoom_cta == 1
    assert "32-iter" not in panels_m[2].title


# --- Async consumer depth-strip suppression & figure.write metadata ---


def test_independent_and_pingpong_async_warps_suppress_depth_strips_matching_decode(tmp_path):
    """When waiting warps do not wait for every issue of an op in their CTA (independent
    per-warp issue/wait or pingpong consumers — matching `decode._consumer()` `in_flight: null`),
    no cross-warp depth segments are drawn, while main-track `WAIT` bars stay intact and valid
    sibling CTAs on the same row are unaffected."""
    # 1. Independent per-warp 1:1 async (W0 4x & W1 4x): paired locally per warp in both
    #    decode.summarize() and figure.layout() (no longer collapsed into CTA-wide 8 > 4)
    recs_w0 = []
    recs_w1 = []
    for k in range(4):
        t0 = 100 + k * 200
        recs_w0.extend([(t0, 7, 0), (t0 + 40, 8, 0), (t0 + 90, 9 | END, 0)])
        recs_w1.extend([(t0 + 10, 7, 0), (t0 + 50, 8, 0), (t0 + 100, 9 | END, 0)])
    indep_tl = decode.timeline_of(
        make(
            {
                0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1200, "sm": 0, "records": recs_w0},
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1200, "sm": 0, "records": recs_w1},
            },
            2,
        ),
        2,
        PLAN,
    )
    summary_indep = decode.summarize(indep_tl, PLAN, PROBE, None)
    assert all(
        c["in_flight"] is not None and c["in_flight"]["max"] == 1
        for c in summary_indep["async"][0]["consumers"]
    )

    panel_c_indep = figure.layout(indep_tl, PROBE, Selection((0,), (0,)))[1]
    assert len(panel_c_indep.async_strips) == 2
    assert all(s.max_depth == 1 for s in panel_c_indep.async_strips)
    assert (panel_c_indep.bars["kind"] == figure.WAIT).sum() == 8
    assert not hasattr(panel_c_indep, "right_stats")

    pytest.importorskip("matplotlib")
    out_indep = tmp_path / "indep.png"
    meta_indep = figure.write([indep_tl], PROBE, None, Selection((0,), (0,)), out_indep)
    assert out_indep.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "zoom_cta" not in meta_indep and "zoom_reason" not in meta_indep
    assert meta_indep["panel_c"]["scope"] == "single_cta"
    assert meta_indep["panel_d"]["scope"] == "omitted"

    # 2. Pingpong consumers: W0 issues 4x, W1 waits 2x, W2 waits 2x -> 2 < 4 -> no depth strip
    ping_tl = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 1000,
                    "sm": 0,
                    "records": [(100, 7, 0), (200, 7, 0), (300, 7, 0), (400, 7, 0)],
                },
                1: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 1000,
                    "sm": 0,
                    "records": [(150, 8, 0), (180, 9 | END, 0), (350, 8, 0), (380, 9 | END, 0)],
                },
                2: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 1000,
                    "sm": 0,
                    "records": [(250, 8, 0), (280, 9 | END, 0), (450, 8, 0), (480, 9 | END, 0)],
                },
            },
            3,
        ),
        3,
        PLAN,
    )
    panel_c_ping = figure.layout(ping_tl, PROBE, Selection((0,), (0,)))[1]
    assert all(s.segments == () and s.max_depth == 0 for s in panel_c_ping.async_strips)
    assert (panel_c_ping.bars["kind"] == figure.WAIT).sum() == 4

    # 3. Multi-CTA sharing rows on SM 0: CTA 0 valid ([0, 1000] ns), CTA 1 invalid ([5000, 5500] ns)
    # -> depth segments exist ONLY within CTA 0's window and never leak from CTA 1!
    mixed_ctas_tl = decode.timeline_of(
        make(
            {
                # CTA 0: W0 issues 2x, W1 waits 2x (valid)
                0: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 1000,
                    "sm": 0,
                    "records": [(100, 7, 0), (300, 7, 0)],
                },
                1: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 1000,
                    "sm": 0,
                    "records": [(200, 8, 0), (250, 9 | END, 0), (400, 8, 0), (450, 9 | END, 0)],
                },
                # CTA 1 (sequential on SM 0 -> shares rows 0, 1): unbalanced waits (invalid).
                # Shorter than CTA 0, so the median-duration rule unfolds the valid CTA 0.
                2: {
                    "t0": 5000,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 500,
                    "sm": 0,
                    "records": [(100, 7, 0), (300, 7, 0)],
                },
                3: {
                    "t0": 5000,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 500,
                    "sm": 0,
                    "records": [(150, 8, 0), (250, 9 | END, 0)],
                },
            },
            4,
        ),
        2,
        PLAN,
    )
    panel_c_mix = figure.layout(mixed_ctas_tl, PROBE, Selection((0,), (0,)))[1]
    assert any(s.max_depth >= 1 for s in panel_c_mix.async_strips)
    for strip in panel_c_mix.async_strips:
        for _s0, s1, _d in strip.segments:
            assert s1 <= 1.0, f"invalid CTA 1 leaked depth segment past 1.0 us: {strip.segments}"


def test_figure_write_returns_zoom_cta_and_reason_when_panel_d_present_and_empty_when_sparse(
    tmp_path,
):
    """`figure.write()` returns `{"zoom_cta", "zoom_reason"}` matching Panel D when rendered,
    and `{}` when sparse timelines omit Panel D."""
    pytest.importorskip("matplotlib")

    # 1. Dense persistent kernel -> Panel D rendered -> returns exact zoom_cta & zoom_reason
    probe_dense, tl_dense = _build_persistent_dense_timeline(with_async=True, peak_wait_iter=56)
    shown_dense = export.select([tl_dense], Selection(None, None))
    panels_dense = figure.layout(tl_dense, probe_dense, shown_dense, sm_count=6)
    panel_d = next(p for p in panels_dense if p.kind == "zoom")
    assert panel_d.zoom_cta is not None and panel_d.zoom_reason
    meta_dense = figure.write(
        [tl_dense], probe_dense, None, shown_dense, tmp_path / "dense.png", sm_count=6
    )
    assert meta_dense["zoom_cta"] == int(panel_d.zoom_cta)
    assert meta_dense["zoom_reason"] == panel_d.zoom_reason
    assert "32-iter" in meta_dense["zoom_reason"]
    assert meta_dense["panel_c"]["scope"] == "single_cta"
    assert meta_dense["panel_c"]["sm"] == int(shown_dense.sms[0])
    assert meta_dense["panel_d"]["cta"] == int(panel_d.zoom_cta)
    assert meta_dense["panel_d"]["scope"] == "single_cta_zoom"
    assert len(meta_dense["panel_d"]["window_us"]) == 2

    # 2. Sparse kernel -> Panel D omitted -> no top-level zoom_cta/zoom_reason, structured meta
    tl_sparse = decode.timeline_of(two_warps(), 2, PLAN)
    shown_sparse = export.select([tl_sparse], Selection(None, None))
    meta_sparse = figure.write(
        [tl_sparse], PROBE, None, shown_sparse, tmp_path / "sparse.png", sm_count=4
    )
    assert "zoom_cta" not in meta_sparse and "zoom_reason" not in meta_sparse
    assert meta_sparse["panel_c"]["scope"] == "single_cta"
    assert meta_sparse["panel_d"]["scope"] == "omitted"
    assert meta_sparse["panel_d"]["cta"] is None


# --- Publication layout, aggregation, folding & metadata contract tests ------


def test_no_right_stats_column_and_wide_right_margin(tmp_path):
    """Panels C and D have zero right-side text column and reclaim right_m == 0.96."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig

    probe, tl = _build_persistent_dense_timeline(with_async=True, peak_wait_iter=56)
    shown = export.select([tl], Selection(None, None))
    panels = figure.layout(tl, probe, shown, sm_count=6)
    assert all(not hasattr(p, "right_stats") for p in panels)

    captured: dict[str, Any] = {"right_texts": [], "right_ms": []}
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        self_fig.canvas.draw()
        rnd = self_fig.canvas.get_renderer()
        for ax in self_fig.axes:
            if not ax.axison:
                continue
            title = ax.get_title() or ""
            if title.startswith("(C)") or title.startswith("(D)"):
                captured["right_ms"].append(float(ax.get_position().x1))
                x1_px = float(ax.bbox.x1)
                for txt in ax.texts:
                    if txt.get_text().strip():
                        bb = txt.get_window_extent(rnd)
                        if float(bb.x0) >= x1_px - 2.0:
                            captured["right_texts"].append(txt.get_text().strip())
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        info = figure._draw(panels, tl, probe, None, tmp_path / "no_right.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    assert info["right_m"] == pytest.approx(0.96)
    assert captured["right_texts"] == []
    assert len(captured["right_ms"]) == 2
    assert min(captured["right_ms"]) >= 0.94


def test_panel_b_concurrent_cta_aggregation_occupancy_and_unobserved():
    """Panel B accumulates exact warp-time across concurrent CTAs (zero overwrite),
    modulates lightness by SM occupancy, and distinguishes unobserved CTAs from idle SMs."""
    probe, plan = _dense_spec_and_plan(with_async=False)
    # SM 0: 4 concurrent CTAs over [0, 1000] us — 3 run load_a, 1 runs epilogue_store.
    # Exact aggregation MUST give load_a (3:1 majority), never last-writer-wins epilogue!
    # SM 1: 1 CTA running load_a over [0, 1000] us -> 0.25x occupancy, visibly lighter than SM 0!
    # SM 2: 1 active CTA with zero probed spans -> PANEL_B_UNOBSERVED_RGB (soft grey).
    # SM 3: idle (no CTA) -> pure white (255, 255, 255).
    segs: dict[int, dict[str, Any]] = {}
    for cta_idx in range(4):
        tag_s, tag_e = (1, 2 | END) if cta_idx < 3 else (7, 8 | END)
        segs[cta_idx] = {
            "t0": 0,
            "c0": 0,
            "rate": 1.0,
            "end": 1_000_000,
            "sm": 0,
            "records": [(100_000, tag_s, 0), (900_000, tag_e, 0)],
        }
    segs[4] = {
        "t0": 0,
        "c0": 0,
        "rate": 1.0,
        "end": 1_000_000,
        "sm": 1,
        "records": [(100_000, 1, 0), (900_000, 2 | END, 0)],
    }
    segs[5] = {
        "t0": 0,
        "c0": 0,
        "rate": 1.0,
        "end": 1_000_000,
        "sm": 2,
        "records": [],
    }
    tl = decode.timeline_of(make(segs, 6, size_log2=10), 1, plan)
    panel_b = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=4)[0]
    assert panel_b.raster is not None
    # max_cta_per_sm == 4 -> 4 SMs x 4 stacked solid CTA sub-lanes = 16 rows
    assert panel_b.raster.shape == (16, figure.PANEL_B_IMG_W, 3)

    hexes = figure._region_hex_colours(probe.regions)
    load_rgb = np.array(figure._hex_to_rgb_u8(hexes[0]), dtype=np.uint8)
    epi_rgb = np.array(figure._hex_to_rgb_u8(hexes[3]), dtype=np.uint8)
    unobs_rgb = np.array(figure.PANEL_B_UNOBSERVED_RGB, dtype=np.uint8)

    mid = slice(400, 1600)
    # SM 0 (rows 0..3): 3 solid load_a sub-lanes + 1 solid epilogue_store sub-lane
    sm0_rows = [panel_b.raster[r, mid, :] for r in range(4)]
    assert sum(bool(np.all(arr == load_rgb)) for arr in sm0_rows) == 3
    assert sum(bool(np.all(arr == epi_rgb)) for arr in sm0_rows) == 1
    # SM 1 (rows 4..7): 1 solid load_a sub-lane + 3 pure white vacant sub-lanes (no alpha fade!)
    assert np.all(panel_b.raster[4, mid, :] == load_rgb)
    assert np.all(panel_b.raster[5:8, :, :] == 255)
    # SM 2 (rows 8..11): 1 active unprobed sub-lane (#E8ECF1) + 3 pure white vacant sub-lanes
    assert np.all(panel_b.raster[8, mid, :] == unobs_rgb)
    assert np.all(panel_b.raster[9:12, :, :] == 255)
    # SM 3 (rows 12..15): idle SM -> all pure white
    assert np.all(panel_b.raster[12:16, :, :] == 255)


def test_panel_c_several_waves_draw_full_serial_chain_and_keep_zero_collision(tmp_path):
    """64 warp rows (4 slots x 2 waves x 16 warps) are never packed into summary rows and
    never reduced to one lone CTA: Panel C draws the full-duration serial chain through
    the steady-state CTA Panel D enlarges (both waves, 16 real warp rows), Panel D unfolds
    that one CTA without uniform slash chains, and both keep gaps >= 2.0 px."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig

    # 7 uniform stages executed by all 16 warps (stresses uniform role-chain collapsing)
    stage_names = [
        ("init", "init"),
        ("coarse_histogram", "hist"),
        ("coarse_cumsum", "reduce"),
        ("threshold_select", "select"),
        ("stash_scan", "filter"),
        ("round_reduce", "reduce"),
        ("writeback", "writeback"),
    ]
    probe = ProbeSpec.model_validate(
        {
            "kernel": "topk_64_rows",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": n, "file": "k.cu", "lines": [i * 5 + 1, i * 5 + 4], "role": r}
                for i, (n, r) in enumerate(stage_names)
            ],
        }
    )
    sites = []
    for i in range(len(stage_names)):
        sites.append(
            ProbeSite(
                i * 2 + 1,
                "k.cu",
                i * 5 + 1,
                True,
                (Mark(SiteKind.REGION_BEGIN, f"/regions/{i}", ""),),
                None,
                (),
            )
        )
        sites.append(
            ProbeSite(
                i * 2 + 2,
                "k.cu",
                i * 5 + 4,
                False,
                (Mark(SiteKind.REGION_END, f"/regions/{i}", ""),),
                None,
                (),
            )
        )
    plan = InjectionPlan("cu", tuple(sites), (), {})

    # 4 concurrent slots x 2 waves = 8 CTAs on SM 0, 16 warps/CTA -> 64 rows in Panel C!
    wpc = 16
    segs: dict[int, dict[str, Any]] = {}
    for cta in range(8):
        wave = cta // 4
        t0 = wave * 120_000
        recs = []
        for i in range(len(stage_names)):
            s_ns = i * 14_000  # record cycles are relative to the warp's own t0
            recs.append((s_ns, i * 2 + 1, 0))
            recs.append((s_ns + 12_000, (i * 2 + 2) | END, 0))
        for w in range(wpc):
            segs[cta * wpc + w] = {
                "t0": t0,
                "c0": 0,
                "rate": 1.0,
                "end": t0 + 110_000,
                "sm": 0,
                "records": recs,
            }
    tl = decode.timeline_of(make(segs, 8 * wpc, size_log2=8), wpc, plan)
    panels = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=4)
    assert len(panels) == 3
    panel_c, panel_d = panels[1], panels[2]
    assert panel_c.folded is False and panel_c.folded_mode == ""
    assert panel_c.y_label == "SM 0 warp"
    assert panel_c.cta_count == 2 and panel_c.panel_cta == panel_d.zoom_cta
    assert len(panel_c.rows) == wpc
    assert all(lbl.startswith(f"W{w:02d}") for w, lbl in enumerate(panel_c.rows))
    assert f"serial chain through CTA {panel_d.zoom_cta} (2 CTAs, {wpc} warps)" in panel_c.title
    assert "Lane " not in panel_c.title and "not drawn" not in panel_c.x_label
    assert "of 8 on this SM" in panel_c.x_label
    # The chain covers the whole window: one CTA per wave on the anchor's place.
    stage_bars = panel_c.bars[panel_c.bars["kind"] >= 0]
    assert len(stage_bars) == 2 * wpc * len(stage_names)
    assert float(stage_bars["start"].min()) == 0.0
    assert float(stage_bars["end"].max()) == 216.0  # last stage of the second wave
    for bar in stage_bars:
        s, e = float(bar["start"]), float(bar["end"])
        assert (0.0 <= s and e <= 110.0) or (120.0 <= s and e <= 230.0)
    # The metadata names the chain's anchor CTA, not the one the caller asked for.
    meta = figure._build_figure_metadata(panels, Selection((0,), (0,)))
    assert meta["panel_c"]["scope"] == "serial_chain_on_sm"
    assert meta["panel_c"]["folded"] is False
    assert meta["panel_c"]["cta_count"] == 2
    assert meta["panel_c"]["cta"] == panel_d.zoom_cta
    # Panel D auto-unfolds all 16 warps of the ONE zoom CTA, collapsing slash chains.
    assert len(panel_d.rows) == 16
    assert all("/" not in lbl for lbl in panel_d.rows)
    z_bars = panel_d.bars[panel_d.bars["kind"] >= 0]
    z_wave = (int(panel_d.zoom_cta) // 4) * 120.0
    assert all(z_wave <= float(b["start"]) and float(b["end"]) <= z_wave + 110.0 for b in z_bars)

    collisions = 0
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal collisions
        self_fig.canvas.draw()
        rnd = self_fig.canvas.get_renderer()
        for ax in self_fig.axes:
            if not ax.axison:
                continue
            ylbl = ax.yaxis.label
            if not ylbl.get_text().strip():
                continue
            ybb = ylbl.get_window_extent(rnd)
            for tk in ax.get_yticklabels():
                if tk.get_text().strip() and ybb.overlaps(tk.get_window_extent(rnd)):
                    collisions += 1
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        info = figure._draw(panels, tl, probe, None, tmp_path / "rows64.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    assert info["min_ytick_gap_px"] >= 2.0
    assert info["min_x0"] >= 2.0
    assert collisions == 0


def test_word_boundary_family_no_hatching_unobserved_vs_idle_and_delta_e(tmp_path):
    """Word-boundary family classification, explicit category override, CIELAB Delta-E >= 12
    on 18-region multi-wait probes, zero default `///` hatching, and unobserved vs explicit idle."""
    pytest.importorskip("matplotlib")
    from types import SimpleNamespace

    import matplotlib.figure as mpl_fig

    # 1. Word-boundary classification fixes & explicit category override
    r_async = SimpleNamespace(name="async_copy", waiting=False, role=None)
    r_deq = SimpleNamespace(name="wg2_dequant_loop", waiting=False, role=None)
    r_cmp = SimpleNamespace(name="compact_data", waiting=False, role=None)
    assert figure._region_family(r_async) == "load"
    assert figure._region_family(r_deq) == "compute"
    assert figure._region_family(r_cmp) is None
    assert (
        figure._region_family(
            SimpleNamespace(name="gemm_mma", waiting=False, role=None, category="comm")
        )
        == "comm"
    )

    # 2. 18-region probe with 10 waiting regions still maintains pairwise Delta-E >= 12.0
    regs_18 = [
        SimpleNamespace(name=f"wait_stage_{i}", waiting=True, role=None) for i in range(10)
    ] + [
        SimpleNamespace(name="gemm_mma", waiting=False, role="mma"),
        SimpleNamespace(name="tma_load", waiting=False, role="load"),
        SimpleNamespace(name="tma_prefetch", waiting=False, role="load"),
        SimpleNamespace(name="epilogue_store", waiting=False, role="epilogue"),
        SimpleNamespace(name="softmax_reduce", waiting=False, role="reduce"),
        SimpleNamespace(name="coarse_histogram", waiting=False, role="hist"),
        SimpleNamespace(name="clc_dispatch", waiting=False, role="sched"),
        SimpleNamespace(name="init_barrier", waiting=False, role=None),
    ]
    rgbs = figure._region_colours(regs_18)
    labs = [figure._srgb_to_lab(c) for c in rgbs]
    min_de = min(
        figure._lab_delta_e(labs[i], labs[j])
        for i in range(len(labs))
        for j in range(i + 1, len(labs))
    )
    assert min_de >= 12.0

    # 3. Zero default `///` hatching AND explicit `idle` vs `unobserved` distinction
    probe_mix = PROBE.model_copy(update={"warp_roles": {"1": "w1_idle"}})
    tl_mix = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 1000,
                    "sm": 0,
                    "records": [(100, A, 0), (300, C, 0), (600, C_, 0), (800, A_, 0)],
                },
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []},
                2: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []},
            },
            3,
        ),
        3,
        PLAN,
    )
    panel_c = figure.layout(tl_mix, probe_mix, Selection((0,), (0,)))[1]
    assert panel_c.rows == ("W00 · producer", "W01 · w1_idle", "W02 · unobserved")
    assert panel_c.unobserved_rows == frozenset({2})
    assert 1 not in panel_c.unobserved_rows

    hatches: list[str] = []
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for leg in self_fig.legends:
            for p in leg.get_patches():
                if p.get_hatch():
                    hatches.append(str(p.get_hatch()))
        for ax in self_fig.axes:
            for p in ax.patches:
                if p.get_hatch():
                    hatches.append(str(p.get_hatch()))
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure.write([tl_mix], probe_mix, None, Selection((0,), (0,)), tmp_path / "no_hatch.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]
    assert hatches == []


def test_panel_d_width_aware_low_iter_steady_state_and_no_persistent_label():
    """Verifies Panel D selection and labeling invariants:
    (1) real plot_width_px sensitivity;
    (2) relaxed >=2 iter trigger for dense multi-CTA (>=4 CTAs, <25% window);
    (3) steady-state concurrency plateau filtering (excludes tail CTAs) + honest fallback label;
    (4) multi-CTA kernels with >48 iters NEVER labeled 'persistent-kernel'."""
    spec, plan = _dense_spec_and_plan(with_async=False)

    # (1) Real plot_width_px sensitivity on 60-iter single CTA (> 32-iter cap)
    recs_60 = []
    for j in range(60):
        b = j * 1000
        recs_60 += [(b, 1, 0), (b + 300, 2 | END, 0)]
    tl_60 = decode.timeline_of(
        make(
            {0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 60_000, "sm": 0, "records": recs_60}},
            1,
            size_log2=10,
        ),
        1,
        plan,
    )
    # 1 us gap / 60 us span = 1/60: at 1200 px -> 20 px (<32 -> zoom); 3000 px -> 50 px (no zoom)
    assert len(figure.layout(tl_60, spec, Selection((0,), (0,)), plot_width_px=1200.0)) == 3
    assert len(figure.layout(tl_60, spec, Selection((0,), (0,)), plot_width_px=3000.0)) == 2

    # (2) Relaxed >=2 iter trigger on dense multi-CTA (6 CTAs, ~15% each, 2 iters each)
    segs_low_iter: dict[int, dict[str, Any]] = {}
    for c in range(6):
        t0 = c * 100_000
        recs = [
            (10_000, 1, 0),
            (40_000, 2 | END, 0),
            (50_000, 1, 0),
            (80_000, 2 | END, 0),
        ]
        segs_low_iter[c] = {
            "t0": t0,
            "c0": 0,
            "rate": 1.0,
            "end": 95_000,
            "sm": 0,
            "records": recs,
        }
    tl_low = decode.timeline_of(make(segs_low_iter, 6, size_log2=8), 1, plan)
    panels_low = figure.layout(tl_low, spec, Selection((0,), (0,)), sm_count=1)
    assert len(panels_low) == 3 and panels_low[2].kind == "zoom"

    # (3a) Steady-state plateau filtering excludes tail-dropoff straggler CTAs
    # 8 SMs run steady-state CTAs across [0, 1600] us; SM 0 also has slow tail CTAs
    # beyond 1650 us when concurrency drops to 1/8 = 12.5%.
    segs_tail: dict[int, dict[str, Any]] = {}
    seg_id = 0
    for sm in range(8):
        for w in range(8):
            t0 = w * 200_000
            recs = []
            for j in range(10):
                recs += [(j * 15_000, 3, 0), (j * 15_000 + 10_000, 4 | END, 0)]
            segs_tail[seg_id] = {
                "t0": t0,
                "c0": 0,
                "rate": 1.0,
                "end": 195_000,
                "sm": sm,
                "records": recs,
            }
            seg_id += 1
    # Add 3 slow tail CTAs ONLY on SM 0 after other 7 SMs finish (concurrency 12.5%)
    for extra in range(3):
        t0 = 1_650_000 + extra * 260_000
        recs_full = []
        for j in range(10):
            recs_full += [(j * 20_000, 3, 0), (j * 20_000 + 15_000, 4 | END, 0)]
        segs_tail[seg_id] = {
            "t0": t0,
            "c0": 0,
            "rate": 1.0,
            "end": 250_000,
            "sm": 0,
            "records": recs_full,
        }
        seg_id += 1
    tl_tail = decode.timeline_of(make(segs_tail, seg_id, size_log2=8), 1, plan)
    panels_tail = figure.layout(tl_tail, spec, Selection((0,), (0,)), sm_count=8)
    assert len(panels_tail) == 3
    pd_tail = panels_tail[2]
    assert pd_tail.zoom_span is not None
    assert 0.5 * (pd_tail.zoom_span[0] + pd_tail.zoom_span[1]) < 1600.0
    assert pd_tail.zoom_reason == "steady-state p50 CTA"

    # (3b) Non-plateau concurrency (linear decay, no >=25% plateau) -> "median-duration CTA"
    segs_decay: dict[int, dict[str, Any]] = {}
    seg_d = 0
    for sm in range(10):
        # SM k runs (k+1) CTAs so concurrency drops by 10% every wave -> no >=25% plateau
        for w in range(sm + 1):
            t0 = w * 100_000
            recs_full = []
            for j in range(10):
                recs_full += [(j * 8_000, 3, 0), (j * 8_000 + 5_000, 4 | END, 0)]
            segs_decay[seg_d] = {
                "t0": t0,
                "c0": 0,
                "rate": 1.0,
                "end": 95_000,
                "sm": sm,
                "records": recs_full,
            }
            seg_d += 1
    tl_dec = decode.timeline_of(make(segs_decay, seg_d, size_log2=8), 1, plan)
    panels_dec = figure.layout(tl_dec, spec, Selection((9,), (0,)), sm_count=10)
    assert len(panels_dec) == 3
    assert panels_dec[2].zoom_reason == "median-duration CTA"

    # (4) Multi-CTA kernel (3 CTAs on SM 0, 64 iters > 48) NEVER labeled "persistent-kernel"
    segs_multi_long: dict[int, dict[str, Any]] = {}
    for cta in range(3):
        t0 = cta * 100_000
        recs = []
        for j in range(64):
            b = j * 1200
            recs += [(b, 3, 0), (b + 600, 4 | END, 0)]
            if cta == 1 and j == 30:
                recs += [(b + 650, 5, 0), (b + 1150, 6 | END, 0)]
        segs_multi_long[cta] = {
            "t0": t0,
            "c0": 0,
            "rate": 1.0,
            "end": 90_000,
            "sm": 0,
            "records": recs,
        }
    tl_multi_long = decode.timeline_of(make(segs_multi_long, 3, size_log2=10), 1, plan)
    panels_multi_long = figure.layout(tl_multi_long, spec, Selection((0,), (0,)), sm_count=4)
    assert len(panels_multi_long) == 3
    pd_multi_long = panels_multi_long[2]
    assert "persistent-kernel" not in pd_multi_long.title.lower()
    assert "persistent-kernel" not in pd_multi_long.zoom_reason.lower()
    assert "32-iter" in pd_multi_long.zoom_reason


def test_hw_card_tensor_active_balanced_legend_and_spill_notes(tmp_path):
    """Hardware Summary Card rewrites misleading 'Compute' -> 'Tensor Active', displays
    GPU scope/samples/freq; legend omits verbose (role)/(waiting) unless duplicate names and
    balances multi-row wrapping; flag_notes() reports heuristic wording + compiler spill bytes."""
    pytest.importorskip("matplotlib")
    from types import SimpleNamespace

    # 1. Hardware Summary Card normalization ("Compute" -> "Tensor Active", "HBM BW" -> "DRAM BW")
    hw = np.zeros(
        40,
        dtype=[
            ("time", "<i8"),
            ("tensor_active_pct", "<f8"),
            ("memory_bw_pct", "<f8"),
            ("sm_active_pct", "<f8"),
        ],
    )
    hw["time"] = np.arange(40) * 5
    hw["tensor_active_pct"] = 35.0
    hw["memory_bw_pct"] = 48.0
    hw["sm_active_pct"] = 99.0
    platform_curves = (
        SimpleNamespace(
            name="tensor_active_pct", label="Compute — Tensor Active %", short="Compute"
        ),
        SimpleNamespace(
            name="memory_bw_pct", label="HBM / DRAM Bandwidth (R+W) %", short="HBM BW"
        ),
        SimpleNamespace(name="sm_active_pct", label="Active SMs %", short="Active SMs"),
    )
    # 2. Duplicate region names vs unique region names + balanced flex-row legend
    probe_dup = ProbeSpec.model_validate(
        {
            "kernel": "summary_card_test",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "load_tile", "file": "k.cu", "lines": [1, 2], "role": "producer"},
                {"name": "math_step", "file": "k.cu", "lines": [3, 4], "role": "wg0"},
                {"name": "math_step", "file": "k.cu", "lines": [5, 6], "role": "wg1"},
                {
                    "name": "wait_bar",
                    "file": "k.cu",
                    "lines": [7, 8],
                    "role": "wg0",
                    "waiting": True,
                },
            ],
        }
    )
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    panels = figure.layout(tl, probe_dup, Selection((0,), (0,)), sm_count=4)
    mg4_dup = figure.multi_gpu_layout(
        [tl] * 4, probe_dup, gpu_labels=["0", "1", "2", "3"], shown_gpu="0"
    )
    info = figure._draw(
        panels,
        tl,
        probe_dup,
        None,
        tmp_path / "card.png",
        hardware=hw,
        curves=platform_curves,
        device_name="SM100",
        arch="sm_100",
        hw_freq_hz=100_000,
        n_gpus=4,
        multi_gpu=mg4_dup,
    )
    card_joined = " | ".join(info["hw_card_texts"])
    assert "Tensor Active:" in card_joined
    assert "DRAM BW:" in card_joined
    assert "SM Active:" in card_joined
    assert "Compute" not in card_joined
    assert "GPU 0 of 4" in card_joined
    assert "40 samples" in card_joined
    assert "100 kHz" in card_joined
    assert "Compute" not in " ".join(info["panel_a_legend_labels"])
    assert "Tensor Active %" in info["panel_a_legend_labels"]

    # Unique names omit (role) and (waiting); duplicate names keep (role)
    leg_labels = info["legend1_labels"]
    assert "load_tile" in leg_labels
    assert "wait_bar" in leg_labels
    assert "math_step (wg0)" in leg_labels and "math_step (wg1)" in leg_labels
    assert all("(waiting)" not in lbl for lbl in leg_labels)

    # 3. Balanced multi-row legend packing avoids 1-item orphan tail rows
    from matplotlib.patches import Patch

    many_handles = [
        Patch(facecolor="#2C5985", label=f"stage_very_long_descriptor_{i:02d}") for i in range(10)
    ]
    rows = figure._pack_balanced_legend_rows(many_handles, max_row_width_px=1500.0, fontsize=8.4)
    assert len(rows) >= 2
    assert min(len(r) for r in rows) >= 2

    # 4. flag_notes() heuristic wording + compiler spill store/load bytes
    notes = figure.flag_notes(
        [
            {
                "level": "probe",
                "declaration": "probe.json:/regions/0",
                "spill_stores_bytes": 32,
                "spill_loads_bytes": 64,
            }
        ]
    )
    assert len(notes) == 1
    assert "heuristic stack-traffic alert" in notes[0]
    assert "32 B store / 64 B load" in notes[0]


# --- Concurrency strip, role-balanced weighting & edge-case tests ------------


def test_panel_b_concurrency_strip_and_role_balanced_weighting(tmp_path):
    """Panel B renders a top CTAs concurrency strip and normalizes warp role groups
    so 1 MMA warp is not flooded by 4 replicated epilogue warps."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig

    probe = ProbeSpec.model_validate(
        {
            "kernel": "warp_spec_gemm",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "warp_roles": {
                "0": "mma",
                "1": "epilogue",
                "2": "epilogue",
                "3": "epilogue",
                "4": "epilogue",
            },
            "regions": [
                {"name": "umma_kloop", "file": "k.cu", "lines": [1, 2], "role": "mma"},
                {"name": "epi_store", "file": "k.cu", "lines": [3, 4], "role": "epilogue"},
            ],
        }
    )
    sites = (
        ProbeSite(1, "k.cu", 1, True, (Mark(SiteKind.REGION_BEGIN, "/regions/0", ""),), None, ()),
        ProbeSite(2, "k.cu", 2, False, (Mark(SiteKind.REGION_END, "/regions/0", ""),), None, ()),
        ProbeSite(3, "k.cu", 3, True, (Mark(SiteKind.REGION_BEGIN, "/regions/1", ""),), None, ()),
        ProbeSite(4, "k.cu", 4, False, (Mark(SiteKind.REGION_END, "/regions/1", ""),), None, ()),
    )
    plan = InjectionPlan("cu", sites, (), {})

    # 1 CTA with 5 warps: W0 runs umma_kloop, W1..W4 run epi_store across [50..950] us
    segs = {}
    for w in range(5):
        ts, te = (1, 2 | END) if w == 0 else (3, 4 | END)
        segs[w] = {
            "t0": 0,
            "c0": 0,
            "rate": 1.0,
            "end": 1_000_000,
            "sm": 0,
            "records": [(50_000, ts, 0), (950_000, te, 0)],
        }
    tl = decode.timeline_of(make(segs, 5, size_log2=8), 5, plan)
    panels = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=4)
    pb = panels[0]
    assert pb.concurrency is not None and pb.max_concurrency == pytest.approx(1.0)
    assert pb.raster is not None
    # Role-balanced weighting: W0 (1 vote * compute 1.18) beats W1..W4 (4*0.25=1 vote * store 1.0)
    mid = pb.raster[0, 500:1500, :]
    assert np.all(mid[:, 2] > mid[:, 0])  # steel-blue compute hue, NOT terracotta store wall!

    ylabels: list[str] = []
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        ylabels.extend(ax.get_ylabel() for ax in self_fig.axes if ax.axison)
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure._draw(panels, tl, probe, None, tmp_path / "panel_b_conc.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]
    assert "CTAs" in ylabels


def test_dequant_precedence_over_quant_and_role_fallbacks():
    """`dequant` takes precedence over `quant` and role token fallback covers all families."""
    from types import SimpleNamespace

    assert (
        figure._region_family(
            SimpleNamespace(name="dequant_quant", waiting=False, role="compute")
        )
        == "compute"
    )
    assert (
        figure._region_family(SimpleNamespace(name="dequant_quant", waiting=False, role=None))
        == "compute"
    )
    assert (
        figure._region_family(SimpleNamespace(name="step_a", waiting=False, role="barrier"))
        == "barrier"
    )
    assert (
        figure._region_family(SimpleNamespace(name="step_b", waiting=False, role="allreduce"))
        == "comm"
    )
    assert (
        figure._region_family(SimpleNamespace(name="step_c", waiting=False, role="wait")) == "wait"
    )


def test_six_long_hw_curves_legend_and_card_no_overflow(tmp_path):
    """Six long-named hardware curves with wide left_m never clip right
    in Panel A legend or collide inside the bottom Hardware Summary Card."""
    pytest.importorskip("matplotlib")
    from types import SimpleNamespace

    curve_names = [f"custom_metric_{i}_pct" for i in range(6)]
    hw = np.zeros(24, dtype=[("time", "<i8")] + [(n, "<f8") for n in curve_names])
    hw["time"] = np.arange(24) * 8
    for i, cname in enumerate(curve_names):
        hw[cname] = 20.0 + i * 10.0
    specs = tuple(
        SimpleNamespace(
            name=cname,
            label=f"VeryLongHardwarePipelineUtilizationMetricDescriptionNumber{i} (%)",
            short=f"ExtremelyLongShortCardMetricLabelName_{i}",
        )
        for i, cname in enumerate(curve_names)
    )
    wide_probe = PROBE.model_copy(update={"warp_roles": {"0": "WideRole" * 10, "1": "consumer"}})
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    panels = figure.layout(tl, wide_probe, Selection((0,), (0,)), sm_count=4)
    mg4_wide = figure.multi_gpu_layout(
        [tl] * 4, wide_probe, gpu_labels=["2", "0", "1", "3"], shown_gpu="2"
    )
    info = figure._draw(
        panels,
        tl,
        wide_probe,
        None,
        tmp_path / "hw6.png",
        hardware=hw,
        curves=specs,
        n_gpus=4,
        gpu_index=2,
        multi_gpu=mg4_wide,
    )
    cw = info["canvas_width"]
    x0, _y0, x1, _y1 = info["panel_a_legend_bbox"]
    assert x0 >= 2.0 and x1 <= cw - 2.0
    assert any("GPU 2 of 4" in t for t in info["hw_card_texts"])
    # Card metric labels preserve `: peak ..., mean ...` suffix after truncation
    metric_lines = [t for t in info["hw_card_texts"] if "peak" in t]
    assert len(metric_lines) == 6
    assert all("mean" in t for t in metric_lines)


def test_long_hardware_why_wraps_inside_canvas(tmp_path):
    """Long hardware_why (>=160 chars) with left_m=0.35 wraps cleanly inside canvas width."""
    pytest.importorskip("matplotlib")
    wide_probe = PROBE.model_copy(update={"warp_roles": {"0": "verylong" * 33, "1": "consumer"}})
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    panels = figure.layout(tl, wide_probe, Selection((0,), (0,)), sm_count=2)
    long_why = "hardware sampling disabled because " + "diagnostic_detail_token " * 12
    info = figure._draw(
        panels,
        tl,
        wide_probe,
        None,
        tmp_path / "long_why.png",
        hardware=None,
        hardware_why=long_why,
    )
    cw = info["canvas_width"]
    assert info["min_x0"] >= 2.0
    assert info["panel_a_text_bboxes"]
    assert all(bb[2] <= cw - 2.0 for bb in info["panel_a_text_bboxes"])


def test_zero_region_async_consumer_not_unobserved():
    """A warp with 0 regions & 0 issues that executes async WAIT spans is NOT
    mislabeled `unobserved`, while a truly unprobed sibling warp IS `unobserved`."""
    tl = decode.timeline_of(
        make(
            {
                0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": [(100, 7, 0)]},
                1: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 1000,
                    "sm": 0,
                    "records": [(200, 8, 0), (500, 9 | END, 0)],
                },
                2: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []},
            },
            3,
        ),
        3,
        PLAN,
    )
    panel_c = figure.layout(tl, PROBE, Selection((0,), (0,)))[1]
    assert "unobserved" not in panel_c.rows[1].lower()
    assert 1 not in panel_c.unobserved_rows
    assert panel_c.rows[2] == "W02 · unobserved"
    assert 2 in panel_c.unobserved_rows


def test_10ns_dense_iterations_and_sub_100ns_title_format(tmp_path):
    """10 ns spaced iterations are preserved (not merged by dedup),
    and sub-0.1 us durations format in ns instead of misleading '0.0 us'."""
    pytest.importorskip("matplotlib")
    spec, plan = _dense_spec_and_plan(with_async=False)

    # 1. 60 iterations spaced 10 ns apart -> 600 ns (0.6 us) total; Panel D MUST trigger!
    recs_10ns = []
    for j in range(60):
        b = j * 10
        recs_10ns += [(b, 1, 0), (b + 5, 2 | END, 0)]
    tl_10ns = decode.timeline_of(
        make(
            {0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 620, "sm": 0, "records": recs_10ns}},
            1,
            size_log2=10,
        ),
        1,
        plan,
    )
    panels_10ns = figure.layout(tl_10ns, spec, Selection((0,), (0,)), plot_width_px=1200.0)
    assert len(panels_10ns) == 3 and panels_10ns[2].kind == "zoom"
    assert "32-iter" in panels_10ns[2].title

    # 2. Sub-0.1 us (50 ns) kernel formats as "50 ns" in main title, never "0.0 us"
    tl_50ns = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 50,
                    "sm": 0,
                    "records": [(10, 1, 0), (40, 2 | END, 0)],
                }
            },
            1,
            size_log2=6,
        ),
        1,
        plan,
    )
    panels_50ns = figure.layout(tl_50ns, spec, Selection((0,), (0,)), sm_count=2)
    info = figure._draw(panels_50ns, tl_50ns, spec, None, tmp_path / "short50ns.png")
    assert "50 ns" in info["main_title"]
    assert "0.0 µs" not in info["main_title"]


def test_256_row_fold_40_same_name_regions_idle_sm_and_gpu_index(tmp_path):
    """High-concurrency and multi-GPU stress invariants:
    - 16 slots x 16 warps = 256 rows folds cleanly to 16 slot rows with Panel D unfolded;
    - 40 colliding same-name regions render cleanly within canvas bounds;
    - Selecting an idle SM reports scope='idle_sm' (never 'all_ctas_on_sm' with cta_count=0)."""
    pytest.importorskip("matplotlib")
    spec, plan = _dense_spec_and_plan(with_async=False)

    # 1. 256-row stress (16 concurrent slots x 16 warps on SM 0)
    wpc = 16
    segs_256: dict[int, dict[str, Any]] = {}
    for cta in range(16):
        recs = [(5_000, 1, 0), (45_000, 2 | END, 0), (50_000, 3, 0), (95_000, 4 | END, 0)]
        for w in range(wpc):
            segs_256[cta * wpc + w] = {
                "t0": 0,
                "c0": 0,
                "rate": 1.0,
                "end": 100_000,
                "sm": 0,
                "records": recs,
            }
    tl_256 = decode.timeline_of(make(segs_256, 16 * wpc, size_log2=6), wpc, plan)
    panels_256 = figure.layout(tl_256, spec, Selection((0,), (0,)), sm_count=4)
    assert len(panels_256) == 3
    assert panels_256[1].folded is True and panels_256[1].folded_mode == "per_cta"
    assert panels_256[1].rows == tuple(f"CTA {i}" for i in range(16))
    assert len(panels_256[2].rows) == 16
    info_256 = figure._draw(panels_256, tl_256, spec, None, tmp_path / "fold256.png")
    assert info_256["min_ytick_gap_px"] >= 2.0 and info_256["min_x0"] >= 2.0

    # 2. 40 regions sharing the exact same name (distinguished by role) stay within bounds
    probe_40 = ProbeSpec.model_validate(
        {
            "kernel": "collide_40",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "stage", "file": "k.cu", "lines": [i + 1, i + 2], "role": f"r{i:02d}"}
                for i in range(40)
            ],
        }
    )
    tl_small = decode.timeline_of(two_warps(), 2, PLAN)
    panels_40 = figure.layout(tl_small, probe_40, Selection((0,), (0,)), sm_count=2)
    info_40 = figure._draw(panels_40, tl_small, probe_40, None, tmp_path / "collide40.png")
    cw40 = info_40["canvas_width"]
    assert all(bb[0] >= 2.0 and bb[2] <= cw40 - 2.0 for bb in info_40["legend_bboxes"])
    assert len(figure._region_hex_colours(probe_40.regions)) == 40
    assert len(set(figure._region_hex_colours(probe_40.regions))) == 40

    # 3. Idle SM selection metadata + gpu_index forwarding
    meta_idle = figure.write(
        [tl_small] * 4, PROBE, None, Selection((2,), None), tmp_path / "idle_sm.png",
        sm_count=4, n_gpus=4, gpu_index=3, gpu_labels=["3", "0", "1", "2"],
    )
    assert meta_idle["multi_gpu_drawn"] is True
    assert meta_idle["panel_gpus"]["n_gpus"] == 4 and meta_idle["panel_gpus"]["shown_gpu"] == "3"
    assert meta_idle["panel_c"]["scope"] == "idle_sm"
    assert meta_idle["panel_c"]["cta_count"] == 0
    assert meta_idle["panel_c"]["cta"] is None
    assert "zoom_cta" not in meta_idle


# --- Cross-hue palette, CTA depth encoding, wait union, bijection & metadata ---


def test_cross_hue_multi_stage_palette_and_panel_a_separation():
    """Multi-stage same-family probes cap each non-wait family at 2 shades and spill into
    contrasting hue families; Panel A Tensor Active curve stays clearly separated from compute."""
    from types import SimpleNamespace

    stages = [
        ("init", "init"),
        ("coarse_histogram", "hist"),
        ("coarse_cumsum", "reduce"),
        ("threshold_select", "select"),
        ("stash_scan", "filter"),
        ("round_reduce", "reduce"),
        ("round_refine", "refine"),
        ("writeback", "writeback"),
    ]
    regs = [SimpleNamespace(name=n, role=r, waiting=False) for n, r in stages]
    hexes = figure._region_hex_colours(regs)
    labs = [figure._srgb_to_lab(figure._hex_to_rgb_f(h)) for h in hexes]
    hues = [figure._hue_deg(h) for h in hexes]

    min_de = min(
        figure._lab_delta_e(labs[i], labs[j])
        for i in range(len(labs))
        for j in range(i + 1, len(labs))
    )
    assert min_de >= 18.0
    # Four reduce-family stages (1, 2, 4, 5) span >= 3 distinct hue sectors (no warm/pink clump)
    reduce_hues = [hues[1], hues[2], hues[4], hues[5]]
    far_pairs = sum(
        1
        for i in range(len(reduce_hues))
        for j in range(i + 1, len(reduce_hues))
        if figure._hue_dist_deg(reduce_hues[i], reduce_hues[j]) >= 38.0
    )
    assert far_pairs >= 5
    # Adjacent tail stages (round_reduce -> round_refine -> writeback) are separated in hue
    assert figure._hue_dist_deg(hues[5], hues[6]) >= 38.0
    assert figure._hue_dist_deg(hues[6], hues[7]) >= 38.0

    # Panel A Tensor Active curve vs software compute primary color: Delta-E >= 25, both blue
    tensor_hex = figure._curve_style("tensor_active_pct", 0)[0]
    comp_hex = figure._region_hex_colours(
        [SimpleNamespace(name="gemm_mma", role="mma", waiting=False)]
    )[0]
    de_tc = figure._lab_delta_e(
        figure._srgb_to_lab(figure._hex_to_rgb_f(tensor_hex)),
        figure._srgb_to_lab(figure._hex_to_rgb_f(comp_hex)),
    )
    assert de_tc >= 25.0
    cr, _cg, cb = figure._hex_to_rgb_u8(comp_hex)
    assert cb > cr


def test_panel_b_depth_strictly_encodes_concurrent_cta_count():
    """Panel B saturation depth encodes concurrent CTA count per SM only — identical 1-CTA
    windows render bit-for-bit identically regardless of how many warps are active inside."""
    probe, plan = _dense_spec_and_plan(with_async=False)
    wpc = 4
    segs: dict[int, dict[str, Any]] = {}
    # Window 1 [0, 300] us: 2 concurrent CTAs (CTA 0 & CTA 1), all 4 warps run load_a
    for cta in (0, 1):
        for w in range(wpc):
            segs[cta * wpc + w] = {
                "t0": 0, "c0": 0, "rate": 1.0, "end": 300_000, "sm": 0,
                "records": [(10_000, 1, 0), (290_000, 2 | END, 0)],
            }
    # Window 2 [300, 600] us: 1 CTA (CTA 2), all 4 warps run load_a
    for w in range(wpc):
        segs[2 * wpc + w] = {
            "t0": 300_000, "c0": 0, "rate": 1.0, "end": 300_000, "sm": 0,
            "records": [(10_000, 1, 0), (290_000, 2 | END, 0)],
        }
    # Window 3 [600, 900] us: 1 CTA (CTA 3), only W0 runs load_a (W1..W3 end at 5 us)
    segs[3 * wpc] = {
        "t0": 600_000, "c0": 0, "rate": 1.0, "end": 300_000, "sm": 0,
        "records": [(10_000, 1, 0), (290_000, 2 | END, 0)],
    }
    for w in range(1, wpc):
        segs[3 * wpc + w] = {
            "t0": 600_000, "c0": 0, "rate": 1.0, "end": 5_000, "sm": 0, "records": [],
        }
    tl = decode.timeline_of(make(segs, 4 * wpc, size_log2=8), wpc, plan)
    pb = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=2)[0]
    assert pb.raster is not None
    assert pb.raster.shape == (4, figure.PANEL_B_IMG_W, 3)  # 2 SMs x 2 stacked CTA sub-lanes
    assert "role-balanced dominant stage" in pb.title
    load_hex = figure._region_hex_colours(probe.regions)[0]
    load_rgb = np.array(figure._hex_to_rgb_u8(load_hex), dtype=np.uint8)

    # Bins for [50..250], [350..550], [650..850] us out of 900 us (2000 bins)
    # Window 1 (2 concurrent CTAs): BOTH sub-lanes of SM 0 are solid load_rgb
    assert np.all(pb.raster[0, 150:500, :] == load_rgb)
    assert np.all(pb.raster[1, 150:500, :] == load_rgb)
    # Window 2 (1 CTA, 4 warps) & Window 3 (1 CTA, 1 warp): sub-lane 0 solid, sub-lane 1 pure white
    assert np.all(pb.raster[0, 820:1170, :] == load_rgb)
    assert np.all(pb.raster[1, 820:1170, :] == 255)
    assert np.all(pb.raster[0, 1480:1830, :] == load_rgb)
    assert np.all(pb.raster[1, 1480:1830, :] == 255)

    # Single-CTA max (max_cta == 1): full base saturation even when active warp count drops
    segs_1: dict[int, dict[str, Any]] = {}
    segs_1[0] = {
        "t0": 0, "c0": 0, "rate": 1.0, "end": 1_000_000, "sm": 0,
        "records": [(10_000, 1, 0), (990_000, 2 | END, 0)],
    }
    for w in range(1, wpc):
        segs_1[w] = {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 400_000, "sm": 0,
            "records": [(10_000, 1, 0), (390_000, 2 | END, 0)],
        }
    tl_1 = decode.timeline_of(make(segs_1, wpc, size_log2=8), wpc, plan)
    pb_1 = figure.layout(tl_1, probe, Selection((0,), (0,)), sm_count=1)[0]
    assert pb_1.raster is not None
    load_hex = figure._region_hex_colours(probe.regions)[0]
    load_rgb = np.array(figure._hex_to_rgb_u8(load_hex), dtype=np.uint8)
    assert np.all(pb_1.raster[0, 100:700, :] == load_rgb)
    assert np.all(pb_1.raster[0, 1100:1900, :] == load_rgb)


def test_dominant_stage_merges_per_segment_wait_union_and_excises_async_waits():
    """Per-segment wait union excises parent=-1 async waits from outer non-waiting work in both
    Panel B and Folded Panel C, and never double-counts overlapping waiting=True + async waits."""
    iss, w_beg, w_end = 7, 8, 9 | END
    # Case A: 10 us non-waiting work (`load`, A/A_) wrapping 8 us async wait (parent=-1)
    tl_work = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0, "c0": 0, "rate": 1.0, "end": 10_000, "sm": 0,
                    "records": [(0, A, 0), (1_000, w_beg, 0), (9_000, w_end, 0), (10_000, A_, 0)],
                }
            },
            1,
            size_log2=8,
        ),
        1,
        PLAN,
    )
    seg_to_row = np.array([0], dtype=np.int64)
    _, _, tot_work, tot_wait = figure._aggregate_dominant_stages(
        tl_work, PROBE, seg_to_row, 1, (0.0, 10.0), 100, role_balanced=False
    )
    assert float(tot_work.sum()) == pytest.approx(2.0, abs=1e-6)
    assert float(tot_wait.sum()) == pytest.approx(8.0, abs=1e-6)

    pb_work = figure.layout(tl_work, PROBE, Selection((0,), (0,)), sm_count=1)[0]
    assert pb_work.raster is not None
    wait_rgb = np.array(figure.PANEL_B_WAIT_RGB, dtype=np.uint8)
    load_rgb = np.array(
        figure._hex_to_rgb_u8(figure._region_hex_colours(PROBE.regions)[0]), dtype=np.uint8
    )
    assert np.all(pb_work.raster[0, 400:1600, :] == wait_rgb)
    assert np.all(pb_work.raster[0, 20:160, :] == load_rgb)

    # Folded Panel C (2 concurrent slots x 16 warps = 32 > 24): middle [1..9] us shows WAIT bar
    wpc_fold = 16
    fold_segs = {
        cta * wpc_fold + w: {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 10_000, "sm": 0,
            "records": [(0, A, 0), (1_000, w_beg, 0), (9_000, w_end, 0), (10_000, A_, 0)],
        }
        for cta in range(2)
        for w in range(wpc_fold)
    }
    tl_fold = decode.timeline_of(make(fold_segs, 2 * wpc_fold, size_log2=8), wpc_fold, PLAN)
    pc_fold = figure.layout(tl_fold, PROBE, Selection((0,), (0,)), sm_count=1)[1]
    assert pc_fold.folded is True
    wait_bars = pc_fold.bars[pc_fold.bars["kind"] == figure.WAIT]
    assert len(wait_bars) >= 2
    assert all(b["start"] <= 1.05 and b["end"] >= 8.95 for b in wait_bars)

    # Case B: 10 us waiting=True region (`wait_data`, C/C_) + 8 us async wait -> 10 us total
    tl_wait = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0, "c0": 0, "rate": 1.0, "end": 10_000, "sm": 0,
                    "records": [(0, C, 0), (1_000, w_beg, 0), (9_000, w_end, 0), (10_000, C_, 0)],
                }
            },
            1,
            size_log2=8,
        ),
        1,
        PLAN,
    )
    _, best_wk, tot_work_b, tot_wait_b = figure._aggregate_dominant_stages(
        tl_wait, PROBE, seg_to_row, 1, (0.0, 10.0), 100, role_balanced=False
    )
    assert float(tot_work_b.sum()) == pytest.approx(0.0, abs=1e-6)
    assert float(tot_wait_b.sum()) == pytest.approx(10.0, abs=1e-6)
    assert np.all(best_wk[0] == 2)
    assert iss == 7


def test_async_depth_requires_strict_per_slot_bijection_matching_decode():
    """Depth strips require exact per-slot multiset equality between CTA issues and each
    consumer warp's waits (matching decode._reconstructed_depth_stats), preserving real pins."""
    iss, w_beg, w_end = 7, 8, 9 | END
    # CTA 0: issue slots (0, 1), wait slots (0, 0) -> same count (2==2) but wrong slot multiset
    cta_dup = {
        0: {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
            "records": [(100, iss, 0), (200, iss, 1)],
        },
        1: {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
            "records": [(150, w_beg, 0), (250, w_end, 0), (300, w_beg, 0), (400, w_end, 0)],
        },
    }
    tl_dup = decode.timeline_of(make(cta_dup, 2), 2, PLAN)
    cons_dup = decode.summarize(tl_dup, PLAN, PROBE, None)["async"][0]["consumers"]
    assert all(
        c["in_flight"] is None or c["in_flight"]["mean_depth_while_active"] is None
        for c in cons_dup
    )
    pc_dup = figure.layout(tl_dup, PROBE, Selection((0,), (0,)))[1]
    assert all(s.segments == () and s.max_depth == 0 for s in pc_dup.async_strips)
    assert any(s.row == 0 and len(s.issues) == 2 for s in pc_dup.async_strips)

    # CTA 1: issue slots (0, 1), wait slots (0, 2) -> unknown slot 2
    cta_unk = {
        0: {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
            "records": [(100, iss, 0), (200, iss, 1)],
        },
        1: {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
            "records": [(150, w_beg, 0), (250, w_end, 0), (300, w_beg, 2), (400, w_end, 2)],
        },
    }
    tl_unk = decode.timeline_of(make(cta_unk, 2), 2, PLAN)
    cons_unk = decode.summarize(tl_unk, PLAN, PROBE, None)["async"][0]["consumers"]
    assert all(
        c["in_flight"] is None or c["in_flight"]["mean_depth_while_active"] is None
        for c in cons_unk
    )
    pc_unk = figure.layout(tl_unk, PROBE, Selection((0,), (0,)))[1]
    assert all(s.segments == () and s.max_depth == 0 for s in pc_unk.async_strips)
    assert any(s.row == 0 and len(s.issues) == 2 for s in pc_unk.async_strips)

    # Combined SM 0: invalid CTA 0 [0..1 us] + valid CTA 1 [2..2.5 us] -> both serial CTAs
    # are drawn, and depth segments exist ONLY in the valid CTA 1's [2..2.5] us window.
    mixed = {
        0: cta_dup[0],
        1: cta_dup[1],
        2: {
            "t0": 2000, "c0": 0, "rate": 1.0, "end": 500, "sm": 0,
            "records": [(100, iss, 0), (200, iss, 1)],
        },
        3: {
            "t0": 2000, "c0": 0, "rate": 1.0, "end": 500, "sm": 0,
            "records": [(150, w_beg, 0), (250, w_end, 0), (300, w_beg, 1), (400, w_end, 1)],
        },
    }
    tl_mix = decode.timeline_of(make(mixed, 4), 2, PLAN)
    pc_mix = figure.layout(tl_mix, PROBE, Selection((0,), (0,)))[1]
    assert pc_mix.panel_cta is None and pc_mix.cta_count == 2
    segs_mix_all = [seg for s in pc_mix.async_strips for seg in s.segments]
    assert segs_mix_all and all(s0 >= 2.0 for s0, _s1, _d in segs_mix_all)
    ctas_mix = figure.cta_spans(tl_mix)
    win_mix = (
        float(tl_mix.warps["start"].min()) / 1e3, float(tl_mix.warps["end"].max()) / 1e3
    )
    pc_mix_valid = figure._one_sm(tl_mix, PROBE, ctas_mix, 0, win_mix, zoom_cta=1)
    all_segs = [seg for s in pc_mix_valid.async_strips for seg in s.segments]
    assert all_segs
    assert all(s0 >= 2.0 for s0, _s1, _d in all_segs)


def test_figure_write_selection_metadata_subtitle_scalar_card_and_sparse_bar(tmp_path):
    """Verifies `requested` vs `shown` selection metadata, multi-GPU + probed-warp subtitle,
    scalar 0.0% Tensor Active card label, and >=2.5 px visibility floor for ultra-sparse rows."""
    pytest.importorskip("matplotlib")
    from types import SimpleNamespace

    # 1. `requested` vs `shown` selection metadata in figure.write()
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    shown = export.select([tl], Selection(None, None))
    m_def = figure.write([tl], PROBE, None, shown, tmp_path / "m_def.png", sm_count=2)
    m_empty = figure.write(
        [tl], PROBE, None, shown, tmp_path / "m_empty.png",
        sm_count=2, requested=Selection(None, None),
    )
    m_req_sm = figure.write(
        [tl], PROBE, None, shown, tmp_path / "m_req_sm.png",
        sm_count=2, requested=Selection((0,), None),
    )
    m_req_cta = figure.write(
        [tl], PROBE, None, shown, tmp_path / "m_req_cta.png",
        sm_count=2, requested=Selection(None, (0,)),
    )
    assert m_def["panel_c"]["selection"] == "representative"
    assert m_empty["panel_c"]["selection"] == "representative"
    assert m_req_sm["panel_c"]["selection"] == "requested"
    assert m_req_cta["panel_c"]["selection"] == "requested"

    # 2. Multi-GPU subtitle + X/Y warps probed + scalar 0.0% Tensor Active card + sparse bar width
    probe_3w = PROBE.model_copy(update={"warp_roles": {"0": "producer", "1": "epi_load"}})
    tl_3w = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0, "c0": 0, "rate": 1.0, "end": 400_000, "sm": 0,
                    "records": [(10_000, A, 0), (390_000, A_, 0)],
                },
                1: {
                    "t0": 0, "c0": 0, "rate": 1.0, "end": 400_000, "sm": 0,
                    "records": [(100, C, 0), (180, C_, 0)],  # 0.08 us tiny pulse in 400 us kernel
                },
                2: {"t0": 0, "c0": 0, "rate": 1.0, "end": 400_000, "sm": 0, "records": []},
            },
            3,
        ),
        3,
        PLAN,
    )
    hw = np.zeros(
        20, dtype=[("time", "<i8"), ("tensor_active_pct", "<f8"), ("memory_bw_pct", "<f8")]
    )
    hw["time"] = np.arange(20) * 20_000
    hw["tensor_active_pct"] = 0.0
    hw["memory_bw_pct"] = 45.0
    curves = (
        SimpleNamespace(name="tensor_active_pct", label="Tensor Active %", short="Tensor Active"),
        SimpleNamespace(name="memory_bw_pct", label="DRAM BW %", short="DRAM BW"),
    )
    panels = figure.layout(tl_3w, probe_3w, Selection((0,), (0,)), sm_count=2)
    import matplotlib.figure as mpl_fig

    drawn_sparse_widths_px: list[float] = []
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        self_fig.canvas.draw()
        for ax in self_fig.axes:
            if (ax.get_title() or "").startswith("(D)"):
                x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
                px_per_us = float(ax.bbox.width) / max(x_span, 1e-9)
                for col in ax.collections:
                    for path in col.get_paths():
                        verts = path.vertices
                        y_mid = 0.5 * (float(verts[:, 1].min()) + float(verts[:, 1].max()))
                        if abs(y_mid - 1.0) < 0.35:
                            drawn_sparse_widths_px.append(
                                (float(verts[:, 0].max()) - float(verts[:, 0].min())) * px_per_us
                            )
        return orig_savefig(self_fig, *args, **kwargs)

    mg4_3w = figure.multi_gpu_layout(
        [tl_3w] * 4, probe_3w, gpu_labels=["1", "0", "2", "3"], shown_gpu="1"
    )
    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        info = figure._draw(
            panels, tl_3w, probe_3w, None, tmp_path / "scalar_sub.png",
            hardware=hw, curves=curves, arch="sm_100", hw_freq_hz=100_000, n_gpus=4, gpu_index=1,
            multi_gpu=mg4_3w,
        )
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]
    assert "GPU 1 of 4" in info["subtitle"]
    assert "2/3 warps probed" in info["subtitle"]
    assert "low probe granularity" not in info["subtitle"]
    assert any("Tensor Active: 0.0% (no activity)" in t for t in info["hw_card_texts"])
    assert drawn_sparse_widths_px and max(drawn_sparse_widths_px) >= 2.5

    # 3. Tiny non-zero Tensor Active (<0.05%), non-contiguous GPU ID, and diagnostic_grade="F"
    hw_tiny = hw.copy()
    hw_tiny["tensor_active_pct"] = 0.02
    mg2_nc = figure.multi_gpu_layout([tl_3w] * 2, probe_3w, gpu_labels=["5", "1"], shown_gpu="5")
    info_f = figure._draw(
        panels, tl_3w, probe_3w, None, tmp_path / "tiny_noncontig.png",
        hardware=hw_tiny, curves=curves, arch="sm_100", hw_freq_hz=100_000,
        n_gpus=2, gpu_index=5, diagnostic_grade="F", multi_gpu=mg2_nc,
    )
    assert "GPU 5 (2 GPUs)" in info_f["subtitle"]
    assert "GPU 5 of 2" not in info_f["subtitle"]
    assert "low probe granularity (F)" in info_f["subtitle"]
    assert any("GPU 5 (2 GPUs)" in t for t in info_f["hw_card_texts"])
    assert any("Tensor Active: peak <0.05%, mean <0.05%" in t for t in info_f["hw_card_texts"])

    mg2_b = figure.multi_gpu_layout([tl_3w] * 2, probe_3w, gpu_labels=["1", "0"], shown_gpu="1")
    info_b = figure._draw(
        panels, tl_3w, probe_3w, None, tmp_path / "grade_b.png",
        hardware=hw_tiny, curves=curves, n_gpus=2, gpu_index=1, diagnostic_grade="B",
        multi_gpu=mg2_b,
    )
    assert "GPU 1 of 2" in info_b["subtitle"]
    assert "low probe granularity" not in info_b["subtitle"]


def test_panel_b_exact_half_open_sweep_line_narrow_overlap_and_exact_handoff():
    """Panel B CTA concurrency uses exact half-open `[start, end)` sweep-line:
    (1) 100 ns overlap inside one 500 ns bin gives max_cta=2 & darker overlap bin;
    (2) 100 ns overlap straddling a bin boundary darkens both bins;
    (3) exact boundary handoff `[0, 500_000)` + `[500_000, 1_000_000)` gives max_cta=1."""
    probe, plan = _dense_spec_and_plan(with_async=False)
    load_rgb = np.array(
        figure._hex_to_rgb_u8(figure._region_hex_colours(probe.regions)[0]), dtype=np.uint8
    )

    def _two_cta_panels(end0: int, start1: int) -> list[figure.Panel]:
        segs = {
            0: {
                "t0": 0, "c0": 0, "rate": 1.0, "end": end0, "sm": 0,
                "records": [(0, 1, 0), (end0, 2 | END, 0)],
            },
            1: {
                "t0": start1, "c0": 0, "rate": 1.0, "end": 1_000_000 - start1, "sm": 0,
                "records": [(0, 1, 0), (1_000_000 - start1, 2 | END, 0)],
            },
        }
        tl = decode.timeline_of(make(segs, 2, size_log2=8), 1, plan)
        return figure.layout(tl, probe, Selection((0,), (0,)), sm_count=1)

    # 1. Narrow 100 ns overlap inside bin 1000: [0, 500_100) + [500_000, 1_000_000)
    p_in = _two_cta_panels(500_100, 500_000)
    pb_in, pc_in = p_in[0], p_in[1]
    assert pb_in.max_concurrency == pytest.approx(2.0)
    assert pc_in.n_slots == 2
    assert pb_in.raster is not None
    assert pb_in.raster.shape == (2, figure.PANEL_B_IMG_W, 3)
    assert np.array_equal(pb_in.raster[0, 1000, :], load_rgb)
    assert np.array_equal(pb_in.raster[1, 1000, :], load_rgb)
    assert np.array_equal(pb_in.raster[0, 400, :], load_rgb)
    assert np.all(pb_in.raster[1, 400, :] == 255)
    assert np.all(pb_in.raster[0, 1600, :] == 255)
    assert np.array_equal(pb_in.raster[1, 1600, :], load_rgb)

    # 2. Narrow 100 ns overlap straddling bin 999 / 1000 boundary: [0, 500_050) + [499_950, 1e6)
    p_str = _two_cta_panels(500_050, 499_950)
    pb_str = p_str[0]
    assert pb_str.max_concurrency == pytest.approx(2.0)
    assert pb_str.raster is not None
    assert pb_str.raster.shape == (2, figure.PANEL_B_IMG_W, 3)
    assert np.array_equal(pb_str.raster[0, 999, :], load_rgb)
    assert np.array_equal(pb_str.raster[1, 999, :], load_rgb)
    assert np.array_equal(pb_str.raster[0, 1000, :], load_rgb)
    assert np.array_equal(pb_str.raster[1, 1000, :], load_rgb)
    assert np.all(pb_str.raster[1, 400, :] == 255)

    # 3. Exact boundary handoff [0, 500_000) + [500_000, 1_000_000): max_cta=1, 1 slot
    p_eq = _two_cta_panels(500_000, 500_000)
    pb_eq, pc_eq = p_eq[0], p_eq[1]
    assert pb_eq.max_concurrency == pytest.approx(1.0)
    assert pc_eq.n_slots == 1
    assert pb_eq.raster is not None
    assert np.all(pb_eq.raster[0, 200:800, :] == load_rgb)
    assert np.all(pb_eq.raster[0, 1200:1800, :] == load_rgb)


def test_fallback_palette_prefers_warm_contrast_on_cool_predecessor():
    """An uncategorized/fallback stage immediately following a cool compute stage selects a
    high-contrast warm hue (Delta-E >= 50) rather than a low-contrast cool purple."""
    from types import SimpleNamespace

    regs = [
        SimpleNamespace(name="KV copy issue", role="backward", waiting=False),
        SimpleNamespace(name="Q and dO prefill", role="backward", waiting=False),
        SimpleNamespace(name="causal backward", role="backward", waiting=False),
        SimpleNamespace(name="dQ atomic issue", role="backward", waiting=False),
        SimpleNamespace(name="scale dK", role="backward", waiting=False),
    ]
    hexes = figure._region_hex_colours(regs)
    labs = [figure._srgb_to_lab(figure._hex_to_rgb_f(h)) for h in hexes]
    h_atom = figure._hue_deg(hexes[3])
    assert h_atom <= 65.0 or h_atom >= 340.0  # warm hue contrasting with cool blue predecessor
    assert figure._lab_delta_e(labs[3], labs[2]) >= 50.0
    min_de = min(
        figure._lab_delta_e(labs[i], labs[j])
        for i in range(len(labs))
        for j in range(i + 1, len(labs))
    )
    assert min_de >= 20.0


def test_panel_b_deterministic_declaration_order_tie_breaker():
    """When two equal-family stages differ by <1.5% weighted score in a bin, declaration order
    wins deterministically; a genuine >=5% margin still overrides cleanly."""
    probe = ProbeSpec.model_validate(
        {
            "kernel": "tie_break",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "warp_roles": {"0": "r0", "1": "r1"},
            "regions": [
                {"name": "tma_tokens", "file": "k.cu", "lines": [1, 2], "role": "r0"},
                {"name": "tma_weights", "file": "k.cu", "lines": [3, 4], "role": "r1"},
            ],
        }
    )
    sites = (
        ProbeSite(1, "k.cu", 1, True, (Mark(SiteKind.REGION_BEGIN, "/regions/0", ""),), None, ()),
        ProbeSite(2, "k.cu", 2, False, (Mark(SiteKind.REGION_END, "/regions/0", ""),), None, ()),
        ProbeSite(3, "k.cu", 3, True, (Mark(SiteKind.REGION_BEGIN, "/regions/1", ""),), None, ()),
        ProbeSite(4, "k.cu", 4, False, (Mark(SiteKind.REGION_END, "/regions/1", ""),), None, ()),
    )
    plan = InjectionPlan("cu", sites, (), {})
    # Window [0, 200] us with 2 bins of 100 us each:
    # Bin 0 [0..100] us: reg 0 runs 99.0 us, reg 1 runs 99.5 us (+0.5% < 1.5% -> reg 0 wins!)
    # Bin 1 [100..200] us: reg 0 runs 80.0 us, reg 1 runs 95.0 us (+18.75% >= 1.5% -> reg 1 wins!)
    tl = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0, "c0": 0, "rate": 1.0, "end": 200_000, "sm": 0,
                    "records": [
                        (0, 1, 0), (99_000, 2 | END, 0),
                        (100_000, 1, 0), (180_000, 2 | END, 0),
                    ],
                },
                1: {
                    "t0": 0, "c0": 0, "rate": 1.0, "end": 200_000, "sm": 0,
                    "records": [
                        (0, 3, 0), (99_500, 4 | END, 0),
                        (100_000, 3, 0), (195_000, 4 | END, 0),
                    ],
                },
            },
            2,
            size_log2=8,
        ),
        2,
        plan,
    )
    bwk, _, _, _ = figure._aggregate_dominant_stages(
        tl, probe, np.array([0, 0], dtype=np.int64), 1, (0.0, 200.0), 2, role_balanced=True
    )
    assert int(bwk[0, 0]) == 0
    assert int(bwk[0, 1]) == 1


def test_hardware_curves_clip_out_of_window_samples_matching_summary_card(tmp_path):
    """Panel A clips hardware samples strictly to the software span so out-of-window edge
    spikes (e.g. next-kernel ramp past span[1]) are never drawn or inconsistent with the card."""
    pytest.importorskip("matplotlib")
    from types import SimpleNamespace

    import matplotlib.figure as mpl_fig

    # 63 in-window samples in [0.0, 630.0] us + 1 left out-of-window spike (-5.0 us)
    # + 1 right out-of-window spike (640.2 us, DRAM 80.0%) outside span=(0.0, 639.5).
    times_ns = [-5_000] + [i * 10_000 for i in range(63)] + [640_200]
    hw = np.zeros(
        len(times_ns),
        dtype=[("time", "<i8"), ("memory_bw_pct", "<f8"), ("tensor_active_pct", "<f8")],
    )
    hw["time"] = times_ns
    hw["memory_bw_pct"] = [90.0] + [20.0 + (i % 21) for i in range(63)] + [80.0]
    hw["tensor_active_pct"] = [95.0] + [30.0 + (i % 26) for i in range(63)] + [99.0]
    curves = (
        SimpleNamespace(name="memory_bw_pct", label="DRAM BW %", short="DRAM BW"),
        SimpleNamespace(name="tensor_active_pct", label="Tensor Active %", short="Tensor Active"),
    )

    prepared = figure._prepare_hardware_curves(hw, curves, span=(0.0, 639.5))
    by_name = {c.name: c for c in prepared}
    dram, tensor = by_name["memory_bw_pct"], by_name["tensor_active_pct"]
    assert dram.sample_count == 63 and len(dram.times_us) == 63
    assert float(dram.times_us.min()) >= 0.0 and float(dram.times_us.max()) <= 639.5
    assert dram.peak == pytest.approx(40.0)
    assert float(np.max(dram.values)) == pytest.approx(dram.peak)
    assert tensor.sample_count == 63 and len(tensor.times_us) == 63
    assert tensor.peak == pytest.approx(55.0)
    assert float(np.max(tensor.values)) == pytest.approx(tensor.peak)

    # Verify live Panel A rendered lines carry the exact clipped points and match bottom card
    tl = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0, "c0": 0, "rate": 1.0, "end": 639_500, "sm": 0,
                    "records": [(10_000, A, 0), (620_000, A_, 0)],
                },
                1: {
                    "t0": 0, "c0": 0, "rate": 1.0, "end": 639_500, "sm": 0,
                    "records": [(20_000, B, 0), (610_000, B_, 0)],
                },
            },
            2,
            size_log2=8,
        ),
        2,
        PLAN,
    )
    panels = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=2)
    plotted_peaks: dict[str, tuple[float, float]] = {}
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        ax_a = self_fig.axes[0]
        for line in ax_a.get_lines():
            lbl = line.get_label()
            if lbl and not lbl.startswith("_"):
                xd = np.asarray(line.get_xdata(), dtype=np.float64)
                yd = np.asarray(line.get_ydata(), dtype=np.float64)
                plotted_peaks[lbl] = (float(xd.max()), float(yd.max()))
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        info = figure._draw(
            panels, tl, PROBE, None, tmp_path / "clipped_hw.png",
            hardware=hw, curves=curves, hw_freq_hz=100_000,
        )
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    assert plotted_peaks["DRAM BW %"][0] <= 639.5
    assert plotted_peaks["DRAM BW %"][1] == pytest.approx(40.0)
    assert plotted_peaks["Tensor Active %"][0] <= 639.5
    assert plotted_peaks["Tensor Active %"][1] == pytest.approx(55.0)
    card_joined = " | ".join(info["hw_card_texts"])
    assert "DRAM BW: peak 40.0%" in card_joined
    assert "Tensor Active: peak 55.0%" in card_joined
    assert "63 samples" in card_joined


def test_tensor_active_preserves_scale_multiplier_in_bottom_card(tmp_path):
    """When Tensor Active curve label includes a scaling suffix (e.g. `x4`), bottom card
    normalization preserves `Tensor Active x4` so card and Panel A legend stay aligned."""
    pytest.importorskip("matplotlib")
    from types import SimpleNamespace

    assert figure._normalize_curve_display(
        "tensor_active_pct", "Tensor Active x4 (die-normalized)", "Compute"
    ) == ("Tensor Active x4 (die-normalized)", "Tensor Active x4")
    assert figure._normalize_curve_display(
        "tensor_active_pct", "Tensor Active x2.5 %", "Tensor Active"
    ) == ("Tensor Active x2.5 %", "Tensor Active x2.5")
    assert figure._normalize_curve_display(
        "tensor_active_pct", "Compute — Tensor Active %", "Compute"
    ) == ("Tensor Active %", "Tensor Active")

    hw = np.zeros(12, dtype=[("time", "<i8"), ("tensor_active_pct", "<f8")])
    hw["time"] = np.arange(12) * 10
    hw["tensor_active_pct"] = 20.0
    curves = (
        SimpleNamespace(
            name="tensor_active_pct",
            label="Tensor Active x4 (die-normalized)",
            short="Compute",
        ),
    )
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    panels = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=2)
    info = figure._draw(
        panels, tl, PROBE, None, tmp_path / "tensor_x4.png",
        hardware=hw, curves=curves, hw_freq_hz=200_000,
    )
    assert any("Tensor Active x4: peak 20.0%, mean 20.0%" in t for t in info["hw_card_texts"])
    assert "Tensor Active x4 (die-normalized)" in info["panel_a_legend_labels"]


def test_async_legend_hides_unused_depth_stops_and_panel_d_keeps_issue_only_pins(tmp_path):
    """(1) When async strips have no d > 0 depth segments (issue-only or d=0 only), the legend
    shows `Async Issue` alone without unused `d=0..d=7+` swatches;
    (2) Panel D micro-zoom preserves and renders `issue-only` async pins falling in [z0, z1]."""
    pytest.importorskip("matplotlib")
    from dataclasses import replace

    import matplotlib.figure as mpl_fig
    from matplotlib.collections import PathCollection

    iss = 7
    # Single persistent CTA (272 us, 2 warps): dense work iterations so Panel D triggers, plus
    # issue-only async (in_flight=None, zero depth segments) issuing at 9 us & 265 us.
    recs_w0: list[tuple[int, int, int]] = []
    recs_w1: list[tuple[int, int, int]] = []
    for k in range(60):
        t0 = 1_000 + k * 4_400
        recs_w0.extend([(t0, A, 0), (t0 + 3_800, A_, 0)])
        recs_w1.extend([(t0, B, 0), (t0 + 3_800, B_, 0)])
    # Issue-only async on both warps (no matching waits) -> valid_ctas is empty -> segments == ()
    recs_w0.extend([(9_000, iss, 0), (265_000, iss, 0)])
    recs_w1.append((9_050, iss, 0))
    recs_w0.sort(key=lambda r: r[0])
    recs_w1.sort(key=lambda r: r[0])

    tl = decode.timeline_of(
        make(
            {
                0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 272_600, "sm": 0, "records": recs_w0},
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 272_600, "sm": 0, "records": recs_w1},
            },
            2,
            size_log2=10,
        ),
        2,
        PLAN,
    )
    panels = figure.layout(
        tl, PROBE, Selection((0,), (0,)), sm_count=2, zoom_window=(0.8, 92.7)
    )
    assert len(panels) == 3
    panel_c, panel_d = panels[1], panels[2]
    assert panel_d.kind == "zoom"
    assert all(s.segments == () for s in panel_c.async_strips)
    assert all(s.segments == () for s in panel_d.async_strips)
    d_w0 = next(s for s in panel_d.async_strips if s.row == 0)
    assert any(abs(t - 9.0) < 1e-6 for t in d_w0.issues)
    assert all(t <= 92.7 + 1e-6 for t in d_w0.issues)
    assert "async depth" not in panel_c.title.lower()

    # Also test d=0-only segment strip: still must hide d=0..d=7+ legend swatches!
    zero_depth_c = replace(
        panel_c,
        async_strips=(
            replace(panel_c.async_strips[0], segments=((0.0, 20.0, 0),)),
            *panel_c.async_strips[1:],
        ),
    )
    panels_check = [panels[0], zero_depth_c, panel_d]

    legend_labels: list[str] = []
    panel_d_pin_xs: list[float] = []
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for leg in self_fig.legends:
            legend_labels.extend(t.get_text() for t in leg.get_texts())
        for ax in self_fig.axes:
            if (ax.get_title() or "").startswith("(D)"):
                for col in ax.collections:
                    if isinstance(col, PathCollection):
                        offs = col.get_offsets()
                        if len(offs):
                            panel_d_pin_xs.extend(float(x) for x in offs[:, 0])
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure._draw(panels_check, tl, PROBE, None, tmp_path / "issue_only_zoom.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    assert "Async Issue" in legend_labels
    for lbl, _ in figure.ASYNC_DEPTH_STOPS:
        assert lbl not in legend_labels
    assert any(abs(x - 9.0) < 0.05 for x in panel_d_pin_xs)


def test_multi_wait_palette_separates_adjacent_waiting_stages_with_neutral_tones():
    """Multi-wait probes (6-10 waiting stages) alternate warm/cool low-saturation neutral hues
    with strong pairwise Delta-E >= 15 and clear RGB separation (no clumped tan/beige band)."""
    import math
    from types import SimpleNamespace

    regs = [
        SimpleNamespace(name=f"wait_stage_{i}", role="sched", waiting=True) for i in range(10)
    ] + [
        SimpleNamespace(name="gemm_mma", role="mma", waiting=False),
        SimpleNamespace(name="tma_load", role="load", waiting=False),
        SimpleNamespace(name="tma_prefetch", role="load", waiting=False),
        SimpleNamespace(name="clc_dispatch", role="sched", waiting=False),
        SimpleNamespace(name="epilogue_store", role="epilogue", waiting=False),
        SimpleNamespace(name="tmem_alloc", role="mma", waiting=False),
    ]
    hexes = figure._region_hex_colours(regs)
    rgbs_f = [figure._hex_to_rgb_f(h) for h in hexes]
    rgbs_u8 = [figure._hex_to_rgb_u8(h) for h in hexes]
    labs = [figure._srgb_to_lab(c) for c in rgbs_f]

    assert all(figure._is_non_grey_rgb(c) for c in rgbs_f)
    min_de = min(
        figure._lab_delta_e(labs[i], labs[j])
        for i in range(len(labs))
        for j in range(i + 1, len(labs))
    )
    assert min_de >= 15.0
    # First 6 waits (typical multi-wait kernel) must have crisp RGB separation >= 40
    min_rgb_6 = min(
        math.sqrt(sum((rgbs_u8[i][c] - rgbs_u8[j][c]) ** 2 for c in range(3)))
        for i in range(6)
        for j in range(i + 1, 6)
    )
    assert min_rgb_6 >= 40.0


def test_hardware_window_mask_alternating_nans_out_of_window_skip_and_zero_depth_draw(tmp_path):
    """Verifies three precision invariants:
    (1) Alternating-NaN rows inside span report exact finite-row count (`3 samples`), while each
        curve's peak/mean uses only its own finite values;
    (2) A column that is all-NaN inside `span=(0, 100)` but has a finite value `99` at `100.001 us`
        is skipped rather than leaking out-of-window values back into Panel A or the summary card;
    (3) Explicit `(0, 20, 0)` zero-depth segments skip depth bar fill and `"0"` labels while still
        rendering issue pins."""
    pytest.importorskip("matplotlib")
    from dataclasses import replace
    from types import SimpleNamespace

    import matplotlib.figure as mpl_fig
    from matplotlib.collections import PathCollection

    # 1. Three rows at 0, 50, 100 us: tensor & dram each miss 1 distinct row -> 3 finite rows!
    hw_alt = np.zeros(
        3, dtype=[("time", "<i8"), ("tensor_active_pct", "<f8"), ("memory_bw_pct", "<f8")]
    )
    hw_alt["time"] = [0, 50_000, 100_000]
    hw_alt["tensor_active_pct"] = [50.0, np.nan, 70.0]
    hw_alt["memory_bw_pct"] = [np.nan, 30.0, 50.0]
    curves = (
        SimpleNamespace(name="tensor_active_pct", label="Tensor Active %", short="Tensor Active"),
        SimpleNamespace(name="memory_bw_pct", label="DRAM BW %", short="DRAM BW"),
    )
    prep_alt = {
        c.name: c for c in figure._prepare_hardware_curves(hw_alt, curves, span=(0.0, 100.0))
    }
    assert prep_alt["tensor_active_pct"].sample_count == 3
    assert prep_alt["memory_bw_pct"].sample_count == 3
    assert prep_alt["tensor_active_pct"].peak == pytest.approx(70.0)
    assert prep_alt["tensor_active_pct"].mean == pytest.approx(60.0)
    assert prep_alt["memory_bw_pct"].peak == pytest.approx(50.0)
    assert prep_alt["memory_bw_pct"].mean == pytest.approx(40.0)

    tl_100 = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0,
                    "records": [(10_000, A, 0), (90_000, A_, 0)],
                },
                1: {
                    "t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0,
                    "records": [(10_000, B, 0), (90_000, B_, 0)],
                },
            },
            2,
            size_log2=8,
        ),
        2,
        PLAN,
    )
    panels_100 = figure.layout(tl_100, PROBE, Selection((0,), (0,)), sm_count=2)
    info_alt = figure._draw(
        panels_100, tl_100, PROBE, None, tmp_path / "alt_nan.png",
        hardware=hw_alt, curves=curves, hw_freq_hz=20_000,
    )
    card_alt = " | ".join(info_alt["hw_card_texts"])
    assert "3 samples" in card_alt
    assert "Tensor Active: peak 70.0%, mean 60.0%" in card_alt
    assert "DRAM BW: peak 50.0%, mean 40.0%" in card_alt

    # 1b. Three rows in span with middle row completely NaN across all columns -> still 3 samples
    #     (matching decode.py samples_in_window), while peak/mean compute over finite values only.
    hw_mid_nan = np.zeros(
        3, dtype=[("time", "<i8"), ("tensor_active_pct", "<f8"), ("memory_bw_pct", "<f8")]
    )
    hw_mid_nan["time"] = [0, 50_000, 100_000]
    hw_mid_nan["tensor_active_pct"] = [40.0, np.nan, 80.0]
    hw_mid_nan["memory_bw_pct"] = [20.0, np.nan, 60.0]
    prep_mid = {
        c.name: c for c in figure._prepare_hardware_curves(hw_mid_nan, curves, span=(0.0, 100.0))
    }
    assert prep_mid["tensor_active_pct"].sample_count == 3
    assert prep_mid["memory_bw_pct"].sample_count == 3
    assert prep_mid["tensor_active_pct"].peak == pytest.approx(80.0)
    assert prep_mid["tensor_active_pct"].mean == pytest.approx(60.0)
    assert prep_mid["memory_bw_pct"].peak == pytest.approx(60.0)
    assert prep_mid["memory_bw_pct"].mean == pytest.approx(40.0)
    info_mid = figure._draw(
        panels_100, tl_100, PROBE, None, tmp_path / "mid_all_nan.png",
        hardware=hw_mid_nan, curves=curves, hw_freq_hz=20_000,
    )
    card_mid = " | ".join(info_mid["hw_card_texts"])
    assert "3 samples" in card_mid
    assert "Tensor Active: peak 80.0%, mean 60.0%" in card_mid
    assert "DRAM BW: peak 60.0%, mean 40.0%" in card_mid

    # 2. All-NaN inside span=(0, 100) + finite 99 at 100.001 us -> skipped, never leaks 99!
    hw_leak = np.zeros(
        4, dtype=[("time", "<i8"), ("tensor_active_pct", "<f8"), ("memory_bw_pct", "<f8")]
    )
    hw_leak["time"] = [0, 50_000, 100_000, 100_001]
    hw_leak["tensor_active_pct"] = [np.nan, np.nan, np.nan, 99.0]
    hw_leak["memory_bw_pct"] = [20.0, 30.0, 40.0, 80.0]
    prep_leak = figure._prepare_hardware_curves(hw_leak, curves, span=(0.0, 100.0))
    assert [c.name for c in prep_leak] == ["memory_bw_pct"]
    assert prep_leak[0].sample_count == 3
    assert prep_leak[0].peak == pytest.approx(40.0)
    assert float(np.max(prep_leak[0].times_us)) <= 100.0

    # 3. Explicit `(0, 20, 0)` zero-depth segment in zoom panel draws no depth fill / "0" text,
    #    while still rendering the issue pin at x = 10.0 us!
    zoom_panel = figure.layout(
        tl_100, PROBE, Selection((0,), (0,)), sm_count=2, zoom_window=(0.0, 30.0)
    )[2]
    zero_strip = figure.AsyncStrip(
        row=0, segments=((0.0, 20.0, 0),), issues=(10.0,), avg_depth=0.0,
        max_depth=0, op_count=1, pure_async=False,
    )
    panels_z0 = [panels_100[0], panels_100[1], replace(zoom_panel, async_strips=(zero_strip,))]

    depth_texts: list[str] = []
    depth_z25_cols: list[Any] = []
    pin_xs: list[float] = []
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for ax in self_fig.axes:
            if (ax.get_title() or "").startswith("(D)"):
                depth_texts.extend(t.get_text().strip() for t in ax.texts if t.get_text().strip())
                for col in ax.collections:
                    if isinstance(col, PathCollection):
                        offs = col.get_offsets()
                        if len(offs):
                            pin_xs.extend(float(x) for x in offs[:, 0])
                    elif abs(float(col.get_zorder()) - 2.5) < 1e-6:
                        depth_z25_cols.append(col)
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure._draw(panels_z0, tl_100, PROBE, None, tmp_path / "zero_depth_draw.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    assert "0" not in depth_texts
    assert depth_z25_cols == []
    assert any(abs(x - 10.0) < 0.05 for x in pin_xs)


def test_panel_d_distinguishes_idle_in_window_vs_unobserved_and_explicit_idle(tmp_path):
    """Panel D must keep probed warps that are inactive inside `[z0, z1]` on a pure-white row with
    a dashed centerline (`idle in window`), distinct from genuinely unprobed `unobserved` warps
    (`#EFEFEF`) and explicit `idle` warps (plain white); legend entry appears only on demand."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig
    from matplotlib.colors import to_hex
    from matplotlib.patches import Rectangle

    probe, plan = _dense_spec_and_plan(
        with_async=False,
        warp_roles={"0": "dispatch", "1": "worker", "2": "scheduler", "3": "w3_idle"},
    )
    # W00 runs only in [0, 10] us (outside zoom [40, 80] us); W01 runs across [0, 100] us;
    # W02 (scheduler) has zero records across the CTA (unobserved); W03 is explicit idle.
    segs = {
        0: {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0,
            "records": [(1_000, 1, 0), (10_000, 2 | END, 0)],
        },
        1: {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0,
            "records": [(2_000, 3, 0), (95_000, 4 | END, 0)],
        },
        2: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": []},
        3: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": []},
    }
    tl = decode.timeline_of(make(segs, 4, size_log2=4), 4, plan)
    panels = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=2, zoom_window=(40.0, 80.0))
    assert len(panels) == 3
    panel_c, panel_d = panels[1], panels[2]
    assert panel_c.unobserved_rows == frozenset({2})
    assert panel_c.idle_in_window_rows == frozenset()
    assert panel_d.unobserved_rows == frozenset({2})
    assert panel_d.idle_in_window_rows == frozenset({0})

    d_grey_rows: list[int] = []
    d_dashed_rows: list[int] = []
    legend_labels: list[str] = []
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for leg in self_fig.legends:
            legend_labels.extend(t.get_text().strip() for t in leg.get_texts())
        for ax in self_fig.axes:
            if (ax.get_title() or "").startswith("(D)"):
                for p in ax.patches:
                    if isinstance(p, Rectangle) and abs(float(p.get_zorder()) - 0.3) < 1e-6:
                        if to_hex(p.get_facecolor()).upper() == figure.UNOBSERVED_BG.upper():
                            yc = float(p.get_y()) + float(p.get_height()) / 2.0
                            d_grey_rows.append(int(round(yc)))
                for ln in ax.lines:
                    if abs(float(ln.get_zorder()) - 0.8) < 1e-6:
                        yd = ln.get_ydata()
                        if len(yd) == 2 and yd[0] == yd[1]:
                            d_dashed_rows.append(int(round(float(yd[0]))))
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure._draw(panels, tl, probe, None, tmp_path / "idle_in_window.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    assert d_grey_rows == [2]
    assert d_dashed_rows == [0]
    assert "unobserved" in legend_labels
    assert "idle in window" in legend_labels

    # When zoom window covers [0, 30] us (W00 active in window), `idle in window` is omitted.
    panels_act = figure.layout(
        tl, probe, Selection((0,), (0,)), sm_count=2, zoom_window=(0.0, 30.0)
    )
    assert panels_act[2].idle_in_window_rows == frozenset()
    leg_act: list[str] = []

    def _hook2(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for leg in self_fig.legends:
            leg_act.extend(t.get_text().strip() for t in leg.get_texts())
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook2  # type: ignore[method-assign]
    try:
        figure._draw(panels_act, tl, probe, None, tmp_path / "no_idle_in_window.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]
    assert "idle in window" not in leg_act

    # When all warps are probed (no unobserved rows) and W00 is idle in [40, 80] us,
    # legend shows `idle in window` without falsely emitting `unobserved`.
    segs_all = dict(segs)
    segs_all[2] = {
        "t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0,
        "records": [(1_000, 1, 0), (8_000, 2 | END, 0)],
    }
    tl_all = decode.timeline_of(make(segs_all, 4, size_log2=4), 4, plan)
    panels_all = figure.layout(
        tl_all, probe, Selection((0,), (0,)), sm_count=2, zoom_window=(40.0, 80.0)
    )
    assert panels_all[2].unobserved_rows == frozenset()
    assert panels_all[2].idle_in_window_rows == frozenset({0, 2})
    leg_all: list[str] = []

    def _hook3(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for leg in self_fig.legends:
            leg_all.extend(t.get_text().strip() for t in leg.get_texts())
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook3  # type: ignore[method-assign]
    try:
        figure._draw(panels_all, tl_all, probe, None, tmp_path / "all_probed_idle_in_window.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]
    assert "unobserved" not in leg_all
    assert "idle in window" in leg_all


def test_panel_c_coalesces_ultra_dense_barcode_rows_while_panel_d_keeps_raw_bars(tmp_path):
    """Unfolded Panel C aggregates ultra-dense sub-3.6px barcode rows into clean macro bands
    preserving inter-CTA gaps and innermost self-time, while Panel D retains 100% raw bars."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig
    from matplotlib.collections import PolyCollection

    # 1. Direct unit check of innermost self-time attribution on nested level=0 / level=1 bars
    nested_bars = np.zeros(300, figure.BAR)
    for i in range(150):
        t0 = float(i) * 2.0
        nested_bars[2 * i] = (0, t0, t0 + 1.9, 0, 0)  # outer work (1.9 us)
        nested_bars[2 * i + 1] = (0, t0 + 0.1, t0 + 1.5, 1, 1)  # inner child (1.4 us > 0.5 us self)
    runs_nested = figure._aggregate_dense_row_bars(nested_bars, n_bins=120, gap_tol=0.5)
    assert len(runs_nested) >= 1
    assert all(k == 1 for _, _, k in runs_nested)

    # 2. End-to-end Panel C vs Panel D rendering: W00 has 800 narrow bars (~1.8 px median) with a
    #    20 us mid-gap; W01 has 4 sparse bars (must stay raw).
    probe, plan = _dense_spec_and_plan(
        with_async=False,
        warp_roles={"0": "dense_loop", "1": "sparse_ctrl"},
    )
    recs0: list[tuple[int, int, int]] = []
    t_ns = 0
    for it in range(400):
        if it == 200:
            t_ns += 20_000  # 20 us macro gap between two halves
        recs0.append((t_ns, 1, 0))
        recs0.append((t_ns + 200, 2 | END, 0))
        recs0.append((t_ns + 200, 5, 0))  # region 2: wait_data (waiting=True)
        recs0.append((t_ns + 900, 6 | END, 0))
        t_ns += 900
    recs1 = [
        (0, 1, 0), (20_000, 2 | END, 0),
        (100_000, 1, 0), (120_000, 2 | END, 0),
        (250_000, 1, 0), (270_000, 2 | END, 0),
        (360_000, 1, 0), (380_000, 2 | END, 0),
    ]
    segs = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 400_000, "sm": 0, "records": recs0},
        1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 400_000, "sm": 0, "records": recs1},
    }
    tl = decode.timeline_of(make(segs, 2, size_log2=11), 2, plan)
    panels = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=2)
    assert len(panels) == 3
    panel_c, panel_d = panels[1], panels[2]
    assert panel_c.zoom_span is not None
    raw_c_w0 = int(((panel_c.bars["row"] == 0) & (panel_c.bars["kind"] >= 0)).sum())
    raw_d_w0 = int(((panel_d.bars["row"] == 0) & (panel_d.bars["kind"] >= 0)).sum())
    assert raw_c_w0 == 800
    assert raw_d_w0 > 20

    def _row_rects(ax: Any, row_y: float) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for col in ax.collections:
            if not isinstance(col, PolyCollection) or abs(float(col.get_zorder()) - 2.0) > 0.02:
                continue
            for path in col.get_paths():
                verts = path.vertices
                yc = 0.5 * (float(verts[:, 1].min()) + float(verts[:, 1].max()))
                if abs(yc - row_y) < 0.25:
                    out.append((float(verts[:, 0].min()), float(verts[:, 0].max())))
        for im in ax.images:
            if abs(float(im.get_zorder()) - 2.0) > 0.02:
                continue
            x0, x1, y_bot, y_top = im.get_extent()
            yc = 0.5 * (float(y_bot) + float(y_top))
            if abs(yc - row_y) < 0.25:
                out.append((float(x0), float(x1)))
        return out

    c_w0_rects: list[tuple[float, float]] = []
    c_w1_rects: list[tuple[float, float]] = []
    d_w0_rects: list[tuple[float, float]] = []
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for ax in self_fig.axes:
            ttl = ax.get_title() or ""
            if ttl.startswith("(C)"):
                c_w0_rects.extend(_row_rects(ax, 0.0))
                c_w1_rects.extend(_row_rects(ax, 1.0))
            elif ttl.startswith("(D)"):
                d_w0_rects.extend(_row_rects(ax, 0.0))
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure._draw(panels, tl, probe, None, tmp_path / "dense_panel_c.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    # Panel C coalesced 800 raw W00 bars into clean macro blocks while preserving the 20 us gap
    assert 2 <= len(c_w0_rects) <= 20
    assert not any(a < 185.0 and b > 195.0 for a, b in c_w0_rects)
    # Sparse W01 stays untouched (all 4 raw bars)
    assert len(c_w1_rects) == 4
    # Panel D preserves 100% raw micro bars (zero aggregation!)
    assert len(d_w0_rects) == raw_d_w0


def test_panel_b_adaptive_anti_flicker_preserves_edges_unobserved_and_concurrency():
    """High-flicker persistent loops trigger coarse-bin stage smoothing in Panel B while keeping
    full-resolution `sm_is_active` CTA edges, `#E8ECF1` unobserved gaps, and `alpha` depth sharp;
    low-flicker kernels bypass smoothing completely."""
    probe, plan = _dense_spec_and_plan(with_async=False)
    # High-flicker case: SM 0 runs [0, 500] us with 250 rapid alternating spans and an unobserved
    # gap at [200, 260] us; SM 1 runs two overlapping CTAs: CTA 1 [0, 250] us + CTA 2 [0, 125] us.
    recs_sm0: list[tuple[int, int, int]] = []
    t_ns = 0
    while t_ns < 500_000:
        if 200_000 <= t_ns < 260_000:
            t_ns = 260_000
            continue
        recs_sm0.extend([
            (t_ns, 1, 0), (t_ns + 500, 2 | END, 0),
            (t_ns + 500, 3, 0), (t_ns + 1_600, 4 | END, 0),
        ])
        t_ns += 1_600
    recs_sm1_a = [
        ev
        for k in range(150)
        for ev in (
            (k * 1_600, 1, 0), (k * 1_600 + 500, 2 | END, 0),
            (k * 1_600 + 500, 3, 0), ((k + 1) * 1_600, 4 | END, 0),
        )
    ]
    recs_sm1_b = [
        ev
        for k in range(75)
        for ev in (
            (k * 1_600, 1, 0), (k * 1_600 + 500, 2 | END, 0),
            (k * 1_600 + 500, 3, 0), ((k + 1) * 1_600, 4 | END, 0),
        )
    ]
    segs = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 500_000, "sm": 0, "records": recs_sm0},
        1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 240_000, "sm": 1, "records": recs_sm1_a},
        2: {"t0": 0, "c0": 0, "rate": 1.0, "end": 120_000, "sm": 1, "records": recs_sm1_b},
    }
    tl = decode.timeline_of(make(segs, 3, size_log2=11), 1, plan)
    ctas = figure.cta_spans(tl)
    reg_hex = figure._region_hex_colours(probe.regions)
    img, _conc, max_c = figure._build_panel_b_raster(
        tl, probe, ctas, {0: 0, 1: 1}, 2, (0.0, 500.0), reg_hex
    )
    assert max_c == 2.0
    assert img.shape == (4, figure.PANEL_B_IMG_W, 3)  # 2 SMs x 2 stacked solid CTA sub-lanes
    # 1. Unobserved active gap on SM 0 lane 0 ([210, 250] us -> x in [840, 1000]) stays #E8ECF1
    unobs_slice = img[0, 860:980]
    assert np.all(unobs_slice == np.array(figure.PANEL_B_UNOBSERVED_RGB, dtype=np.uint8))
    assert np.all(img[1, :, :] == 255)  # SM 0 ran 1 CTA -> lane 1 pure white
    # 2. Inactive tail on SM 1 ([260, 500] us -> x in [1040, 2000]) stays pure white on both lanes
    assert np.all(img[2:4, 1060:1990] == 255)
    # 3. Smoothed steady-state on SM 0 lane 0 ([30, 180] us -> x in [120, 720]) has near-zero flips
    ss = img[0, 120:720]
    flips = int(np.any(ss[1:] != ss[:-1], axis=1).sum())
    assert flips / max(1, len(ss) - 1) < 0.02
    # 4. Stacked solid lanes on SM 1: both solid in [0..120] us, lane 1 white in [120..240] us
    assert np.all(img[2, 100:400] != 255) and np.all(img[3, 100:400] != 255)
    assert np.all(img[2, 550:850] != 255) and np.all(img[3, 550:850] == 255)

    # 5. Low-flicker clean kernel: exact 2-phase split at t=250 us (x=1000) stays untouched
    segs_clean = {
        0: {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 500_000, "sm": 0,
            "records": [(0, 1, 0), (250_000, 2 | END, 0), (250_000, 3, 0), (500_000, 4 | END, 0)],
        },
    }
    tl_c = decode.timeline_of(make(segs_clean, 1, size_log2=4), 1, plan)
    img_c, _, _ = figure._build_panel_b_raster(
        tl_c, probe, figure.cta_spans(tl_c), {0: 0}, 1, (0.0, 500.0), reg_hex
    )
    assert tuple(img_c[0, 999].tolist()) == figure._hex_to_rgb_u8(reg_hex[0])
    assert tuple(img_c[0, 1000].tolist()) == figure._hex_to_rgb_u8(reg_hex[1])


def test_hardware_alignment_note_and_unicode_scale_multiplier(tmp_path):
    """(1) `_normalize_curve_display` supports Unicode `×` scaling suffixes without mis-matching
    ordinary words; (2) `hardware_alignment_note` flows from `figure.write` to the bottom Hardware
    Summary Card with width-overflow truncation protection."""
    pytest.importorskip("matplotlib")
    from types import SimpleNamespace

    # 1. Unicode × and ASCII x scaling suffix normalization
    assert figure._normalize_curve_display(
        "tensor_active_pct", "Tensor Active (normalized ×4 for die)", "Compute"
    ) == ("Tensor Active (normalized ×4 for die)", "Tensor Active ×4")
    assert figure._normalize_curve_display(
        "tensor_active_pct", "Tensor Active (normalized ×2.5)", "Tensor Active"
    ) == ("Tensor Active (normalized ×2.5)", "Tensor Active ×2.5")
    assert figure._normalize_curve_display(
        "tensor_active_pct", "Tensor Active (normalized)", "Compute"
    ) == ("Tensor Active (normalized)", "Tensor Active")
    assert figure._normalize_curve_display(
        "tensor_active_pct", "Tensor Active (max4)", "Compute"
    ) == ("Tensor Active (max4)", "Tensor Active")

    # 2. End-to-end `figure.write` forwarding of `hardware_alignment_note` + Unicode ×4 card label
    hw = np.zeros(12, dtype=[("time", "<i8"), ("tensor_active_pct", "<f8")])
    hw["time"] = np.arange(12) * 10
    hw["tensor_active_pct"] = 24.0
    curves = (
        SimpleNamespace(
            name="tensor_active_pct",
            label="Tensor Active (normalized ×4 for die)",
            short="Compute",
        ),
    )
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    out_png = tmp_path / "hw_align_note.png"
    figure.write(
        [tl], PROBE, None, Selection((0,), (0,)), out_png, sm_count=2,
        hardware=hw, curves=curves, hw_freq_hz=100_000,
        hardware_alignment_note="low alignment (±1.1%)",
    )
    assert out_png.is_file()

    panels = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=2)
    info = figure._draw(
        panels, tl, PROBE, None, tmp_path / "hw_align_draw.png",
        hardware=hw, curves=curves, hw_freq_hz=100_000,
        hardware_alignment_note="low alignment (±1.1%)",
    )
    card_joined = " | ".join(info["hw_card_texts"])
    assert "Tensor Active ×4: peak 24.0%, mean 24.0%" in card_joined
    assert "100 kHz requested · low alignment (±1.1%)" in card_joined

    # 3. Default `None` keeps card clean; overly long note truncates cleanly without overflow
    info_none = figure._draw(
        panels, tl, PROBE, None, tmp_path / "hw_align_none.png",
        hardware=hw, curves=curves, hw_freq_hz=100_000,
    )
    assert "low alignment" not in " | ".join(info_none["hw_card_texts"])

    long_note = "low alignment (" + "detail " * 80 + ")"
    info_long = figure._draw(
        panels, tl, PROBE, None, tmp_path / "hw_align_long.png",
        hardware=hw, curves=curves, hw_freq_hz=100_000,
        hardware_alignment_note=long_note,
    )
    assert info_long["hw_card_texts"][-1].endswith("…")
    assert len(info_long["hw_card_texts"][-1]) < len(long_note)


def test_aggregate_dense_row_bars_short_active_islands_len_3_4_5(tmp_path):
    """Short contiguous active-bin segments of lengths 3, 4, and 5 must never crash `np.convolve`
    in `_aggregate_dense_row_bars` (direct call and end-to-end Panel C rendering)."""
    pytest.importorskip("matplotlib")

    # 1. Direct unit check over [0, 180] us with n_bins=180 (1.0 us/bin):
    #    islands of exact bin length 3 ([0, 3]), 4 ([10, 14]), 5 ([20, 25]), plus dense tail.
    rows: list[tuple[int, float, float, int, int]] = [
        (0, 0.0, 3.0, 0, 0),
        (0, 10.0, 14.0, 1, 0),
        (0, 20.0, 25.0, 0, 0),
    ]
    t = 40.0
    while t < 179.5:
        rows.append((0, t, t + 0.15, 0, 0))
        rows.append((0, t + 0.15, t + 0.45, 1, 0))
        t += 0.45
    arr = np.zeros(len(rows), figure.BAR)
    for idx, item in enumerate(rows):
        arr[idx] = item

    runs = figure._aggregate_dense_row_bars(arr, n_bins=180, gap_tol=0.5)
    assert len(runs) >= 4
    # Verify all 3 short islands survive intact and gaps between them stay empty
    assert any(a <= 0.1 and b >= 2.9 and k == 0 for a, b, k in runs)
    assert any(a <= 10.1 and b >= 13.9 and k == 1 for a, b, k in runs)
    assert any(a <= 20.1 and b >= 24.9 and k == 0 for a, b, k in runs)
    assert not any(a < 5.0 and b > 8.0 for a, b, _ in runs)
    assert not any(a < 15.0 and b > 18.0 for a, b, _ in runs)

    # 2. End-to-end rendering of a dense warp row containing 3/4/5-bin isolated bursts
    probe, plan = _dense_spec_and_plan(with_async=False, warp_roles={"0": "burst_loop"})
    recs: list[tuple[int, int, int]] = [
        (0, 1, 0), (3_000, 2 | END, 0),          # 3-bin burst
        (10_000, 3, 0), (14_000, 4 | END, 0),    # 4-bin burst
        (20_000, 1, 0), (25_000, 2 | END, 0),    # 5-bin burst
    ]
    t_ns = 40_000
    for _ in range(300):
        recs.extend([
            (t_ns, 1, 0), (t_ns + 120, 2 | END, 0),
            (t_ns + 120, 3, 0), (t_ns + 450, 4 | END, 0),
        ])
        t_ns += 450
    segs = {0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 180_000, "sm": 0, "records": recs}}
    tl = decode.timeline_of(make(segs, 1, size_log2=11), 1, plan)
    panels = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=2)
    assert len(panels) == 3
    out_png = tmp_path / "short_islands_dense.png"
    figure._draw(panels, tl, probe, None, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 10_000


def test_panel_b_per_sm_contiguous_smoothing_isolated_from_sparse_sms_and_gaps():
    """Panel B anti-flicker must be per-SM and stay strictly inside contiguous colored runs:
    a high-flicker SM0 must never wash out a sparse SM1 wait into unobserved grey or bleed
    across a gap on SM2 (or even across a gap on a noisy SM3), keeping concurrency exact."""
    probe, plan = _dense_spec_and_plan(with_async=False)
    # 1000 us window -> PANEL_B_IMG_W=2000 bins -> 0.5 us (500 ns) per fine bin.
    # SM 0: 500 rounds of alternating load_a (reg 0, 1000 ns) / wait_data (reg 2, 1000 ns).
    recs_sm0 = [
        ev
        for k in range(500)
        for ev in (
            (k * 2_000, 1, 0), (k * 2_000 + 1_000, 2 | END, 0),
            (k * 2_000 + 1_000, 5, 0), ((k + 1) * 2_000, 6 | END, 0),
        )
    ]
    # SM 1: two overlapping CTAs in [6250, 6650] ns doing only wait_data (bins 12 & 13).
    recs_sm1 = [(6_250, 5, 0), (6_650, 6 | END, 0)]
    # SM 2: [0, 4000] ns load_a (bins 0..7), [4000, 4500] ns gap (bin 8), [4500, 6000] ns wait
    # (bins 9..11).
    recs_sm2 = [(0, 1, 0), (4_000, 2 | END, 0), (4_500, 5, 0), (6_000, 6 | END, 0)]
    # SM 3: same [0, 4000] load + [4000, 4500] gap + [4500, 6000] wait, PLUS noisy tail
    # [10000, 1000000] ns so SM 3 itself triggers per-SM smoothing yet must not cross bin 8!
    recs_sm3 = list(recs_sm2) + [
        ev
        for k in range(5, 500)
        for ev in (
            (k * 2_000, 1, 0), (k * 2_000 + 1_000, 2 | END, 0),
            (k * 2_000 + 1_000, 5, 0), ((k + 1) * 2_000, 6 | END, 0),
        )
    ]
    segs = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1_000_000, "sm": 0, "records": recs_sm0},
        1: {"t0": 6_250, "c0": 6_250, "rate": 1.0, "end": 6_650, "sm": 1, "records": recs_sm1},
        2: {"t0": 6_250, "c0": 6_250, "rate": 1.0, "end": 6_650, "sm": 1, "records": recs_sm1},
        3: {"t0": 0, "c0": 0, "rate": 1.0, "end": 6_000, "sm": 2, "records": recs_sm2},
        4: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1_000_000, "sm": 3, "records": recs_sm3},
    }
    tl = decode.timeline_of(make(segs, 5, size_log2=12), 1, plan)
    ctas = figure.cta_spans(tl)
    reg_hex = figure._region_hex_colours(probe.regions)
    img, mean_conc, max_c = figure._build_panel_b_raster(
        tl, probe, ctas, {0: 0, 1: 1, 2: 2, 3: 3}, 4, (0.0, 1000.0), reg_hex
    )
    assert max_c == 2.0
    assert img.shape == (8, figure.PANEL_B_IMG_W, 3)  # 4 SMs x 2 stacked solid CTA sub-lanes

    # Active sub-lanes paint 100% solid stage RGB; vacant sub-lanes remain pure white (255)
    load_rgb = np.array(figure._hex_to_rgb_u8(reg_hex[0]), dtype=np.uint8)
    wait_rgb = np.array(figure._hex_to_rgb_u8(reg_hex[2]), dtype=np.uint8)
    unobs_rgb = np.array(figure.PANEL_B_UNOBSERVED_RGB, dtype=np.uint8)

    # 1. SM 1 (sub-rows 2 & 3) bin 12 (2 overlapping CTAs): BOTH lanes show solid wait_rgb
    assert np.array_equal(img[2, 12], wait_rgb)
    assert np.array_equal(img[3, 12], wait_rgb)
    assert not np.array_equal(img[2, 12], unobs_rgb)

    # 2. SM 2 (sub-rows 4 & 5, 1 CTA): lane 0 keeps gap/wait, lane 1 stays pure white
    assert np.array_equal(img[4, 8], unobs_rgb)
    for b_idx in (9, 10, 11):
        assert np.array_equal(img[4, b_idx], wait_rgb)
        assert not np.array_equal(img[4, b_idx], load_rgb)
    assert np.all(img[5, :, :] == 255)

    # 3. Noisy SM 3 (sub-rows 6 & 7, 1 CTA): never bleeds across bin 8, tail smoothed, lane 1 white
    assert np.array_equal(img[6, 8], unobs_rgb)
    for b_idx in (9, 10, 11):
        assert np.array_equal(img[6, b_idx], wait_rgb)
    assert np.all(img[7, :, :] == 255)
    tail = img[6, 40:1960]
    tail_flips = int(np.any(tail[1:] != tail[:-1], axis=1).sum())
    assert tail_flips / max(1, len(tail) - 1) < 0.05

    # 4. Exact elementwise `mean_conc` matches independent CTA occupancy calculation
    expected_cta_act = np.zeros((4, figure.PANEL_B_IMG_W), dtype=np.float64)
    figure._accumulate_intervals(
        expected_cta_act,
        np.array([int(s) for s in ctas["sm"].tolist()], dtype=np.int64),
        ctas["start"] / 1e3,
        ctas["end"] / 1e3,
        0.0,
        1000.0,
    )
    expected_conc = (expected_cta_act / (1000.0 / figure.PANEL_B_IMG_W)).mean(axis=0)
    assert np.allclose(mean_conc, expected_conc, atol=1e-12)


def test_panel_c_gap_hard_segmentation_preserves_isolated_wait_and_3level_nesting(tmp_path):
    """`_aggregate_dense_row_bars` must hard-segment by `gap_tol` before binning/convolving so
    isolated bursts separated by visible gaps are never swallowed by adjacent long segments, and
    must preserve exact 2-level / 3-level innermost self-time and short segments of len 1..6."""
    pytest.importorskip("matplotlib")
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure

    # 1. Exact scenario: 0-10.7 us load (kind 0), 0.3 us gap (> gap_tol=0.15), 11.0-11.5 us wait
    #    (kind 2), then 1600 narrow load bars over 20.0-180.0 us.
    items = [(0, 0.0, 10.7, 0, 0), (0, 11.0, 11.5, 2, 0)]
    items.extend((0, 20.0 + i * 0.1, 20.0 + (i + 1) * 0.1, 0, 0) for i in range(1600))
    arr = np.zeros(len(items), figure.BAR)
    for idx, row_t in enumerate(items):
        arr[idx] = row_t

    runs = figure._aggregate_dense_row_bars(arr, n_bins=180, gap_tol=0.15)
    assert any(
        abs(a - 11.0) < 1e-6 and abs(b - 11.5) < 1e-6 and k == 2 for a, b, k in runs
    )
    assert not any(a < 10.8 and b > 10.9 for a, b, _ in runs)

    # 2. End-to-end `_draw_warp_panel` at 1800 px width (gap_tol=0.15 us): x=11.25 us must render
    #    exact wait color (`colours[2]`) in BOTH Panel C (`is_zoom=False`) and Panel D (`True`).
    probe, _ = _dense_spec_and_plan(with_async=False)
    colours = figure._region_colours(probe.regions)
    wait_rgba = np.array((*colours[2], 1.0), dtype=np.float64)
    panel = figure.Panel(
        title="(C) SM 0 · CTA 0 — 1 warp",
        rows=("W00 · worker",),
        bars=arr,
        ticks=figure._no_ticks(),
        span=(0.0, 180.0),
        kind="warps",
        zoom_span=(10.0, 25.0),
        row_roles=("worker",),
    )
    for is_zoom in (False, True):
        fig = Figure(figsize=(10, 2), dpi=200)
        ax = fig.add_subplot(111)
        figure._draw_warp_panel(
            ax, panel, probe, colours, is_zoom=is_zoom, yt_fs=8.0, plot_w_px=1800.0
        )
        hit_colors = []
        for col in ax.collections:
            if not isinstance(col, PolyCollection) or abs(float(col.get_zorder()) - 2.0) > 0.02:
                continue
            fcs = col.get_facecolors()
            for p_idx, path in enumerate(col.get_paths()):
                xs = path.vertices[:, 0]
                if float(xs.min()) <= 11.25 <= float(xs.max()):
                    fc = fcs[p_idx] if len(fcs) > p_idx else fcs[0]
                    hit_colors.append(np.asarray(fc, dtype=np.float64))
        assert hit_colors and all(np.allclose(fc, wait_rgba, atol=1e-3) for fc in hit_colors)

    # 3. Exact 3-level nested self-time flattening + short segment lengths 1..6 (zero crash)
    nest3 = np.zeros(3, figure.BAR)
    nest3[0] = (0, 0.0, 10.0, 0, 0)
    nest3[1] = (0, 1.0, 9.0, 1, 1)
    nest3[2] = (0, 2.0, 8.0, 2, 2)
    runs_n3 = figure._aggregate_dense_row_bars(nest3, n_bins=180, gap_tol=0.1)
    assert [(round(a, 3), round(b, 3), k) for a, b, k in runs_n3] == [
        (0.0, 1.0, 0),
        (1.0, 2.0, 1),
        (2.0, 8.0, 2),
        (8.0, 9.0, 1),
        (9.0, 10.0, 0),
    ]
    for seg_len in range(1, 7):
        short_arr = np.zeros(seg_len, figure.BAR)
        for i in range(seg_len):
            short_arr[i] = (0, float(i), float(i) + 0.9, i % 2, 0)
        out_s = figure._aggregate_dense_row_bars(short_arr, n_bins=seg_len, gap_tol=0.2)
        assert len(out_s) == seg_len


def test_panel_c_xlabel_annotates_binned_rows_only_when_triggered(tmp_path):
    """Panel C x-axis label explicitly lists dense-binned warp ranges (`raw events in D`) when
    dense row aggregation fires, and stays untouched when no rows are aggregated."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig

    # 1. Range formatter unit checks (single-slot, disjoint, multi-slot)
    rows16 = tuple(f"W{i:02d} · role" for i in range(16))
    assert figure._format_binned_row_ranges([8, 9, 10, 11], rows16) == "W08–W11"
    assert figure._format_binned_row_ranges([4, 5, 8, 9, 10, 11], rows16) == "W04–W05, W08–W11"
    assert figure._format_binned_row_ranges([3], rows16) == "W03"
    rows_2slot = tuple(f"Slot {s} · W{w:02d} · r" for s in range(2) for w in range(4))
    assert figure._format_binned_row_ranges([2, 3, 4, 5], rows_2slot) == "S0 W02–W03, S1 W00–W01"

    # 2. End-to-end dense case (W01 & W02 dense, W00 & W03 sparse) -> Panel C x-label annotated
    probe, plan = _dense_spec_and_plan(
        with_async=False,
        warp_roles={"0": "ctrl", "1": "dense_a", "2": "dense_b", "3": "tail"},
    )
    dense_recs = [
        ev
        for k in range(500)
        for ev in (
            (k * 500, 1, 0), (k * 500 + 150, 2 | END, 0),
            (k * 500 + 150, 5, 0), ((k + 1) * 500, 6 | END, 0),
        )
    ]
    sparse_recs = [(0, 1, 0), (50_000, 2 | END, 0), (200_000, 1, 0), (260_000, 2 | END, 0)]
    segs = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 270_000, "sm": 0, "records": sparse_recs},
        1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 270_000, "sm": 0, "records": dense_recs},
        2: {"t0": 0, "c0": 0, "rate": 1.0, "end": 270_000, "sm": 0, "records": dense_recs},
        3: {"t0": 0, "c0": 0, "rate": 1.0, "end": 270_000, "sm": 0, "records": sparse_recs},
    }
    tl = decode.timeline_of(make(segs, 4, size_log2=12), 4, plan)
    panels = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=2)

    xlabels: dict[str, str] = {}
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for ax in self_fig.axes:
            ttl = ax.get_title() or ""
            if ttl.startswith("(C)"):
                xlabels["C"] = ax.get_xlabel()
            elif ttl.startswith("(D)"):
                xlabels["D"] = ax.get_xlabel()
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure._draw(panels, tl, probe, None, tmp_path / "binned_xlabel.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    assert "stage-share ribbon on W01–W02 (raw events in D)" in xlabels["C"]
    assert "stage-share ribbon" not in xlabels["D"]

    # 3. Sparse case (no dense aggregation) -> Panel C x-label has zero binned suffix
    tl_sp = decode.timeline_of(two_warps(), 2, PLAN)
    panels_sp = figure.layout(tl_sp, PROBE, Selection((0,), (0,)), sm_count=2)
    sp_xlabels: dict[str, str] = {}

    def _hook_sp(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for ax in self_fig.axes:
            if (ax.get_title() or "").startswith("(C)"):
                sp_xlabels["C"] = ax.get_xlabel()
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook_sp  # type: ignore[method-assign]
    try:
        figure._draw(panels_sp, tl_sp, PROBE, None, tmp_path / "sparse_xlabel.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    assert "stage-share ribbon" not in sp_xlabels["C"]


def test_dense_row_ribbon_preserves_interleaved_stage_shares_without_argmax_erasure():
    """Interleaved 60% / 25% / 15% stages inside a dense loop must all remain visible in
    every bin column rather than collapsing to a single-colour `argmax` bar."""
    rows = []
    t = 0.0
    for _ in range(180):
        rows.append((0, t, t + 0.60, 0, 0))
        rows.append((0, t + 0.60, t + 0.85, 1, 0))
        rows.append((0, t + 0.85, t + 1.00, 2, 0))
        t += 1.00
    arr = np.array(rows, dtype=figure.BAR)
    hex_colours = ("#3B83B8", "#2E7D5B", "#475569")
    sparse, ribbons = figure._aggregate_dense_row_ribbon(
        arr, hex_colours, n_bins=90, gap_tol=0.1, height_px=24
    )
    assert sparse == []
    assert len(ribbons) == 1
    seg_s, seg_e, rgba = ribbons[0]
    assert seg_s == pytest.approx(0.0) and seg_e == pytest.approx(180.0)
    assert rgba.shape == (24, 90, 4)
    assert (rgba[:, :, 3] == 255).all()
    rgbs = [figure._hex_to_rgb_u8(h) for h in hex_colours]
    mid_col = rgba[:, 45, :3]
    counts = [int(np.all(mid_col == rgb, axis=1).sum()) for rgb in rgbs]
    assert sum(counts) == 24
    # 60% -> ~14 px, 25% -> ~6 px, 15% -> ~4 px (zero stage erased!)
    assert counts[0] >= 12 and counts[1] >= 5 and counts[2] >= 3


def test_dense_row_ribbon_allocates_at_export_resolution_not_a_fixed_24px_buffer():
    """The ribbon is allocated directly at the exported row-bar pixel height
    (`save_dpi * axes_height_in * bar_h / ylim_span`), so a 98% / 2% pair keeps its 2% stage
    instead of being quantized to `[24, 0]` in a fixed 24 px buffer before `imshow` upscaling."""
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    probe = ProbeSpec.model_validate(
        {
            "kernel": "ribbon_resolution",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "bulk", "file": "k.cu", "lines": [1, 2], "role": "compute"},
                {"name": "sliver", "file": "k.cu", "lines": [3, 4], "role": "store"},
            ],
        }
    )
    colours = figure._region_colours(probe.regions)
    rows = []
    for i in range(180):
        t = float(i)
        rows.append((0, t, t + 0.98, 0, 0))
        rows.append((0, t + 0.98, t + 1.0, 1, 0))
    arr = np.array(rows, dtype=figure.BAR)

    def _render(n_rows: int) -> np.ndarray:
        fig = Figure(figsize=(10, 4), dpi=100)
        ax = fig.add_subplot(111)
        ax.set_position([0.1, 0.1, 0.8, 0.8])  # 3.2 in tall axes, independent of mpl defaults
        panel = figure.Panel(
            title="(C) SM 0 · CTA 0",
            rows=tuple(f"W{i:02d} · worker" for i in range(n_rows)),
            bars=arr, ticks=figure._no_ticks(), span=(0.0, 180.0), kind="warps",
            zoom_span=(10.0, 25.0), row_roles=("worker",) * n_rows,
        )
        figure._draw_warp_panel(
            ax, panel, probe, colours, is_zoom=False, yt_fs=8.0, plot_w_px=800.0, save_dpi=220,
        )
        assert len(ax.images) == 1
        return np.asarray(ax.images[0].get_array())

    # 220 dpi * 3.2 in * 0.72 bar / 4 rows = 126.72 -> 127 px, never the old fixed 24.
    rgba = _render(4)
    assert rgba.shape == (127, 180, 4)
    assert (rgba[:, :, 3] == 255).all()
    rgbs = [(np.asarray(c) * 255.0).round().astype(int) for c in colours[:2]]
    counts = [int(np.all(rgba[:, 90, :3] == rgb, axis=1).sum()) for rgb in rgbs]
    assert sum(counts) == 127
    assert counts[1] >= 2 and abs(counts[1] - 0.02 * 127) <= 1.0  # the 2% stage survives
    # Shrinking direction: 24 rows -> 21 px, again the real bar height rather than 24.
    assert _render(24).shape[0] == 21

    fig = Figure(figsize=(10, 4), dpi=100)
    ax = fig.add_subplot(111)
    ax.set_position([0.1, 0.1, 0.8, 0.8])
    assert figure._ribbon_target_height_px(ax, 0.72, 4, save_dpi=220) == 127
    assert figure._ribbon_target_height_px(ax, 0.72, 4) == 58  # falls back to fig.dpi (100)
    assert figure._ribbon_target_height_px(ax, 0.72, 10**6) == 1  # sane floor, never 0


def test_legend_and_ribbon_agree_on_innermost_self_time_for_nested_parent_child():
    """A parent whose child owns 99% of the window owns 1% self-time: the legend must score it
    on that same innermost self-time basis the ribbon paints, not on the merged 100%."""
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    probe = ProbeSpec.model_validate(
        {
            "kernel": "nested_self_time",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": f"r{i}", "file": "k.cu", "lines": [2 * i + 1, 2 * i + 2]}
                for i in range(8)
            ],
        }
    )
    colours = figure._region_colours(probe.regions)
    empty_tl = decode.timeline_of(
        make({0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []}}, 1, 6),
        1, PLAN,
    )
    # 180 iterations: parent [t, t+1] (level 0) wraps child [t+.005, t+.995] (level 1) plus a
    # 0.002 us sibling -> parent self-time 0.8%, child 99%, sibling 0.2%.
    rows = []
    for i in range(180):
        t = float(i)
        rows.append((0, t, t + 1.0, 0, 0))
        rows.append((0, t + 0.005, t + 0.995, 1, 1))
        rows.append((0, t + 0.995, t + 0.997, 2, 1))
    dense = figure.Panel(
        title="(C) SM 0 · CTA 0", rows=("W00 · worker",),
        bars=np.array(rows, dtype=figure.BAR), ticks=figure._no_ticks(),
        span=(0.0, 180.0), kind="warps", zoom_span=(10.0, 25.0), row_roles=("worker",),
    )
    fig = Figure(figsize=(10, 4), dpi=100)
    ax = fig.add_subplot(111)
    ax.set_position([0.1, 0.1, 0.8, 0.8])
    figure._draw_warp_panel(
        ax, dense, probe, colours, is_zoom=False, yt_fs=8.0, plot_w_px=400.0, save_dpi=220,
    )
    assert len(ax.images) == 1
    rgba = np.asarray(ax.images[0].get_array())
    h = rgba.shape[0]
    assert h == 507  # 220 dpi * 3.2 in * 0.72 bar / 1 row
    rgbs = [(np.asarray(c) * 255.0).round().astype(int) for c in colours[:3]]
    counts = [int(np.all(rgba[:, 90, :3] == rgb, axis=1).sum()) for rgb in rgbs]
    assert sum(counts) == h
    assert counts[0] < 0.02 * h  # parent paints its 0.8% self-time, never the merged 100%
    assert counts[1] > 0.98 * h
    # Only the 99% child is major; parent (0.8%) + sibling (0.2%) collapse into "+2 minor".
    assert figure._select_legend_regions([dense], empty_tl, probe, frozenset()) == ((1,), 2)
    # Same basis on a non-dense nested row (the general legend share path).
    simple = figure.Panel(
        title="(C) SM 0 · CTA 0", rows=("W00 · worker",),
        bars=np.array(
            [(0, 0.0, 99.8, 0, 0), (0, 0.5, 99.3, 1, 1), (0, 99.8, 100.0, 2, 0)],
            dtype=figure.BAR,
        ),
        ticks=figure._no_ticks(), span=(0.0, 100.0), kind="warps", row_roles=("worker",),
    )
    assert figure._select_legend_regions([simple], empty_tl, probe, frozenset()) == ((1,), 2)


def test_sparse_only_dense_row_is_not_annotated_as_stage_share_ribbon():
    """A row passing the density gate whose every segment is sparse (`sparse_runs != []`,
    `ribbons == []`) keeps exact vector runs and must NOT appear in the x-label's
    `stage-share ribbon on ...`; only rows that actually painted a ribbon are listed."""
    pytest.importorskip("matplotlib")
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure

    probe, _plan = _dense_spec_and_plan(with_async=False)
    colours = figure._region_colours(probe.regions)
    bursty, smooth = [], []
    for i in range(61):  # 122 bars in 61 isolated 2-interval bursts -> every segment sparse
        t = i * 2.9
        bursty.append((0, t, t + 0.02, 0, 0))
        bursty.append((0, t + 0.02, t + 0.04, 1, 0))
    for i in range(180):  # contiguous 98% / 2% loop -> one dense stage-share ribbon
        t = float(i)
        smooth.append((1, t, t + 0.98, 0, 0))
        smooth.append((1, t + 0.98, t + 1.0, 1, 0))
    panel = figure.Panel(
        title="(C) SM 0 · CTA 0", rows=("W00 · bursty", "W01 · smooth"),
        bars=np.array(bursty + smooth, dtype=figure.BAR), ticks=figure._no_ticks(),
        span=(0.0, 180.0), kind="warps", zoom_span=(10.0, 25.0),
        row_roles=("bursty", "smooth"),
    )
    fig = Figure(figsize=(10, 4), dpi=100)
    ax = fig.add_subplot(111)
    figure._draw_warp_panel(
        ax, panel, probe, colours, is_zoom=False, yt_fs=8.0, plot_w_px=800.0
    )
    xlabel = ax.get_xlabel()
    assert "stage-share ribbon on W01 (raw events in D)" in xlabel
    assert "W00" not in xlabel
    assert len(ax.images) == 1  # only W01 painted a ribbon
    # W00 still went through dense aggregation: 122 exact sparse runs replaced its raw bars.
    sparse_paths = sum(
        len(c.get_paths()) for c in ax.collections
        if isinstance(c, PolyCollection) and abs(float(c.get_zorder()) - 2.0) < 0.02
    )
    assert sparse_paths >= 122

    only_bursty = figure.Panel(
        title="(C) SM 0 · CTA 0", rows=("W00 · bursty",),
        bars=np.array(bursty, dtype=figure.BAR), ticks=figure._no_ticks(),
        span=(0.0, 180.0), kind="warps", zoom_span=(10.0, 25.0), row_roles=("bursty",),
    )
    fig2 = Figure(figsize=(10, 4), dpi=100)
    ax2 = fig2.add_subplot(111)
    figure._draw_warp_panel(
        ax2, only_bursty, probe, colours, is_zoom=False, yt_fs=8.0, plot_w_px=800.0
    )
    assert "stage-share ribbon" not in ax2.get_xlabel()


def test_proportional_pixel_heights_filters_tiny_weights_before_summing():
    """Sub-threshold / non-finite weights are dropped BEFORE the total is taken, so a column
    never loses pixels (`[8e-13, 8e-13]`, `[2e-12, 8e-13]`) and every painted ribbon column
    keeps all `height_px` rows."""
    h = 24
    alloc = figure._proportional_pixel_heights
    # Every weight below eps: nothing is paintable and nothing is allocated.
    assert alloc(np.array([8e-13, 8e-13]), h) == [0, 0]
    assert alloc(np.array([8e-13, 8e-13, 8e-13]), h) == [0, 0, 0]
    # A surviving weight keeps the whole column: a sub-eps sibling must not steal pixels.
    assert alloc(np.array([2e-12, 8e-13]), h) == [h, 0]
    assert alloc(np.array([8e-13, 3.0, 8e-13]), h) == [0, h, 0]
    # Non-finite weights are filtered instead of poisoning the total.
    assert alloc(np.array([np.nan, 1.0]), h) == [0, h]
    assert alloc(np.array([np.inf, 1.0]), h) == [0, h]
    assert alloc(np.array([np.nan, np.nan]), h) == [0, 0]
    for col in ([0.6, 0.25, 0.15], [1.0, 1e-13], [2e-12, 8e-13], [8e-13, 8e-13]):
        assert sum(alloc(np.array(col), h)) in (0, h)  # all or nothing, never a partial column

    # End-to-end: bin 0 holds only [2e-12, 8e-13] of self-time, every other bin a full 1 us stage.
    items = [(0, 0.0, 2e-12, 0, 0), (0, 2e-12, 2.8e-12, 1, 0)]
    items.extend((0, 1.0 + i, 2.0 + i, i % 2, 0) for i in range(8))
    sparse, ribbons = figure._aggregate_dense_row_ribbon(
        np.array(items, dtype=figure.BAR), ("#3B83B8", "#2E7D5B"),
        n_bins=9, gap_tol=1.0, height_px=h,
    )
    assert sparse == [] and len(ribbons) == 1
    rgba = ribbons[0][2]
    assert rgba.shape == (h, 9, 4)
    painted = (rgba[:, :, 3] == 255).sum(axis=0)
    assert painted[0] == h  # a partial (18 of 24 px) column would break pixel conservation
    assert set(painted.tolist()) <= {0, h}


def test_panel_c_many_waves_draw_serial_chain_without_cross_cta_fusion(tmp_path):
    """When one SM runs more CTAs than PANEL_C_PER_CTA_MAX (16) in several waves:
    - Panel C draws the full-duration serial chain through the steady-state CTA
      (`scope='serial_chain_on_sm'`), never a packed `Lane p · k CTAs` summary row
      and never one lone CTA with blank margins;
    - Every dominant-stage bar stays inside its own CTA's wave, so back-to-back
      zero-gap same-stage neighbours never merge across CTAs or leak into its rows."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig

    probe = ProbeSpec.model_validate(
        {
            "kernel": "packed_24_ctas",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [{"name": "compute", "file": "k.cu", "lines": [1, 4], "role": "gemm"}],
        }
    )
    plan = InjectionPlan(
        "cu",
        (
            ProbeSite(
                1, "k.cu", 1, True, (Mark(SiteKind.REGION_BEGIN, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                2, "k.cu", 4, False, (Mark(SiteKind.REGION_END, "/regions/0", ""),), None, ()
            ),
        ),
        (),
        {},
    )

    # 4 concurrent lanes x 6 back-to-back zero-gap waves = 24 CTAs (> 16), 16 warps/CTA
    wpc = 16
    wave_ns = 50_000
    segs: dict[int, dict[str, Any]] = {}
    recs = [(0, 1, 0), (wave_ns, 2 | END, 0)]
    for w_idx in range(6):
        t0 = w_idx * wave_ns
        for lane in range(4):
            cta = w_idx * 4 + lane
            for w in range(wpc):
                segs[cta * wpc + w] = {
                    "t0": t0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": wave_ns,
                    "sm": 0,
                    "records": recs,
                }

    tl = decode.timeline_of(make(segs, 24 * wpc, size_log2=6), wpc, plan)
    panels = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=2)
    assert len(panels) == 3
    panel_c, panel_d = panels[1], panels[2]
    assert panel_c.folded is False and panel_c.folded_mode == ""
    assert panel_c.y_label == "SM 0 warp"
    assert len(panel_c.rows) == wpc
    drawn = int(panel_d.zoom_cta)
    assert panel_c.panel_cta == drawn and panel_c.cta_count == 6
    assert f"serial chain through CTA {drawn} (6 CTAs, {wpc} warps)" in panel_c.title
    assert "Lane " not in panel_c.title and "not drawn" not in panel_c.x_label
    assert "of 24 on this SM" in panel_c.x_label
    assert len(panel_d.rows) == wpc

    meta = figure._build_figure_metadata(panels, Selection((0,), (0,)))
    assert meta["panel_c"]["scope"] == "serial_chain_on_sm"
    assert meta["panel_c"]["cta_count"] == 6
    assert meta["panel_c"]["cta"] == drawn

    # Strict anti-fusion invariant: one bar per warp row per chain CTA, each exactly its
    # own 50 us wave [w*50, w*50 + 50), never a neighbour's zero-gap continuation.
    stage_bars = panel_c.bars[panel_c.bars["kind"] >= 0]
    assert len(stage_bars) == 6 * wpc
    assert sorted(set(stage_bars["row"].tolist())) == list(range(wpc))
    assert float(stage_bars["start"].min()) == 0.0
    assert float(stage_bars["end"].max()) == 300.0
    for wave in range(6):
        wave_bars = stage_bars[np.isclose(stage_bars["start"], wave * 50.0, atol=1e-6, rtol=0)]
        assert len(wave_bars) == wpc
        assert all(
            float(b["end"]) == pytest.approx(wave * 50.0 + 50.0, abs=1e-6) for b in wave_bars
        )

    # Render: the unfolded warp rows keep their real labels and stay clear of the axis.
    c_labels: list[str] = []
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for ax in self_fig.axes:
            if (ax.get_title() or "").startswith("(C)"):
                c_labels.extend(tk.get_text() for tk in ax.get_yticklabels())
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        info = figure._draw(panels, tl, probe, None, tmp_path / "one_cta_24.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    assert info["min_ytick_gap_px"] >= 2.0 and info["min_x0"] >= 2.0
    assert c_labels and all("Lane " not in lbl for lbl in c_labels)
    assert sum(lbl.startswith("W") for lbl in c_labels) == wpc


def test_panel_c_serial_waves_draw_every_cta_and_representative_prefers_zoom_then_median():
    """Serial waves (places <= 1) draw EVERY CTA on the real warp rows across the whole
    window. The representative anchor (used only by the extreme-concurrency chain) is
    Panel D's CTA when it ran on this SM; otherwise the median-duration CTA of the steady
    state, never the warm-up or the tail wave."""
    pytest.importorskip("matplotlib")
    wpc = 32
    durations = [10_000, 30_000, 50_000, 70_000, 90_000, 20_000]
    segs: dict[int, dict[str, Any]] = {}
    t0 = 0
    for cta, dur in enumerate(durations):
        for w in range(wpc):
            segs[cta * wpc + w] = {
                "t0": t0, "c0": 0, "rate": 1.0, "end": dur, "sm": 0,
                "records": [(0, A, 0), (dur, A_, 0)],
            }
        t0 += dur
    tl = decode.timeline_of(make(segs, len(durations) * wpc, size_log2=5), wpc, PLAN)
    ctas = figure.cta_spans(tl)
    window = (0.0, float(tl.warps["end"].max()) / 1e3)

    # 6 back-to-back waves of 32 warps: every CTA is drawn on the 32 real warp rows.
    pnl = figure._one_sm(tl, PROBE, ctas, 0, window, zoom_cta=4)
    assert pnl.folded is False and pnl.folded_mode == ""
    assert pnl.panel_cta is None and pnl.cta_count == 6
    assert len(pnl.rows) == wpc
    assert pnl.rows[0].startswith("W00") and pnl.rows[-1].startswith(f"W{wpc - 1:02d}")
    assert f"(C) SM 0 — 6 CTAs, {wpc} warps" in pnl.title
    assert "Lane " not in pnl.title and "not drawn" not in pnl.x_label
    bars = pnl.bars[pnl.bars["kind"] >= 0]
    assert len(bars) == 6 * wpc
    assert float(bars["start"].min()) == 0.0
    assert float(bars["end"].max()) == pytest.approx(sum(durations) / 1e3, abs=1e-6)

    # Anchor rule: Panel D's CTA wins; else drop the first and last wave and take the
    # median duration of the rest (30/50/70/90 us -> the upper middle, 70 us, is CTA 3).
    on_sm = ctas[ctas["sm"] == 0]
    assert figure._representative_cta(on_sm, 4) == (4, "selected CTA")
    assert figure._representative_cta(on_sm, None) == (3, "steady-state CTA")
    # A zoom CTA that ran on another SM is not borrowed; the steady-state rule decides.
    assert figure._representative_cta(on_sm, 99) == (3, "steady-state CTA")


def test_panel_c_chain_bars_are_exact_and_350_ctas_never_explode_rows(tmp_path):
    """Strict per-CTA aggregation invariants of the extreme-concurrency serial chain:
    - Non-bin-aligned neighbours with different stages never contaminate each other's bars;
    - An unobserved chain CTA draws its warp rows but emits zero stage bars;
    - 350 back-to-back CTAs draw one 16-row serial chain, never 350 summary rows."""
    pytest.importorskip("matplotlib")

    probe = ProbeSpec.model_validate(
        {
            "kernel": "non_aligned_20_ctas",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "load", "file": "k.cu", "lines": [1, 2]},
                {"name": "compute", "file": "k.cu", "lines": [3, 4], "role": "gemm"},
            ],
        }
    )
    plan = InjectionPlan(
        "cu",
        (
            ProbeSite(
                1, "k.cu", 1, True, (Mark(SiteKind.REGION_BEGIN, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                2, "k.cu", 2, False, (Mark(SiteKind.REGION_END, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                3, "k.cu", 3, True, (Mark(SiteKind.REGION_BEGIN, "/regions/1", ""),), None, ()
            ),
            ProbeSite(
                4, "k.cu", 4, False, (Mark(SiteKind.REGION_END, "/regions/1", ""),), None, ()
            ),
        ),
        (),
        {},
    )

    # 4 concurrent lanes x 5 waves = 20 CTAs (> 16), 16 warps/CTA -> the anchor's whole
    # place chain (5 serial CTAs) on 16 warp rows.
    # Span = 300 us, PANEL_B_IMG_W = 2000 -> bin_width = 0.15 us.
    # Boundaries 50.080 us (in [49.95, 50.10)) & 100.120 us (in [100.05, 100.20)) split bins!
    wpc = 16
    lane0_spec = [
        (0, 50_080, [(0, 1, 0), (50_080, 2 | END, 0)]),          # CTA A: load only
        (50_080, 50_040, [(0, 3, 0), (50_040, 4 | END, 0)]),     # CTA B: [50.08, 100.12) compute
        (100_120, 49_880, []),                                    # CTA C: [100.12, 150.0) unobs!
        (150_000, 75_000, [(0, 1, 0), (75_000, 2 | END, 0)]),    # CTA D: load
        (225_000, 75_000, [(0, 3, 0), (75_000, 4 | END, 0)]),    # CTA E: compute
    ]
    segs: dict[int, dict[str, Any]] = {}
    cta_id = 0
    for t0, dur, recs in lane0_spec:
        for w in range(wpc):
            segs[cta_id * wpc + w] = {
                "t0": t0, "c0": 0, "rate": 1.0, "end": dur, "sm": 0, "records": recs,
            }
        cta_id += 1
    for _lane in range(1, 4):
        for w_idx in range(5):
            t0 = w_idx * 60_000
            recs = [(0, 1, 0), (60_000, 2 | END, 0)]
            for w in range(wpc):
                segs[cta_id * wpc + w] = {
                    "t0": t0, "c0": 0, "rate": 1.0, "end": 60_000, "sm": 0, "records": recs,
                }
            cta_id += 1

    tl = decode.timeline_of(make(segs, cta_id * wpc, size_log2=6), wpc, plan)
    ctas = figure.cta_spans(tl)
    window = (float(tl.warps["start"].min()) / 1e3, float(tl.warps["end"].max()) / 1e3)

    # Each observed chain CTA draws exactly its own stage over exactly its own [start, end):
    # the shared 0.15 us bins at 50.08 and 100.12 leak nothing either way.
    for cid, kind, beg, end in (
        (0, 0, 0.0, 50.08), (1, 1, 50.08, 100.12), (3, 0, 150.0, 225.0), (4, 1, 225.0, 300.0)
    ):
        pnl = figure._one_sm(tl, probe, ctas, 0, window, zoom_cta=cid)
        assert pnl.folded is False and pnl.panel_cta == cid and pnl.cta_count == 5
        assert len(pnl.rows) == wpc
        bars = pnl.bars[pnl.bars["kind"] >= 0]
        assert len(bars) == 4 * wpc  # CTA 2 is unobserved: rows drawn, zero stage bars
        own = bars[np.isclose(bars["start"], beg, atol=1e-6, rtol=0)]
        assert len(own) == wpc
        assert all(int(b["kind"]) == kind for b in own)
        assert all(float(b["end"]) == pytest.approx(end, abs=1e-6) for b in own)
        assert not ((bars["start"] >= 100.12) & (bars["start"] < 150.0)).any()
    # Anchoring on the unobserved CTA 2 still draws the whole chain and its real bars.
    pnl_unobs = figure._one_sm(tl, probe, ctas, 0, window, zoom_cta=2)
    assert pnl_unobs.panel_cta == 2 and len(pnl_unobs.rows) == wpc
    assert len(pnl_unobs.bars[pnl_unobs.bars["kind"] >= 0]) == 4 * wpc

    # 350 back-to-back CTAs on 2 places: one full-duration 16-row chain, never 350 rows.
    segs_n: dict[int, dict[str, Any]] = {}
    n_waves = 350
    w_dur = 1_000
    cid = 0
    for w_idx in range(n_waves):
        for _lane in range(2):
            for w in range(wpc):
                segs_n[cid * wpc + w] = {
                    "t0": w_idx * w_dur, "c0": 0, "rate": 1.0, "end": w_dur,
                    "sm": 0, "records": [(0, 1, 0), (w_dur, 2 | END, 0)],
                }
            cid += 1
    tl_n = decode.timeline_of(make(segs_n, cid * wpc, size_log2=5), wpc, plan)
    panels_n = figure.layout(tl_n, probe, Selection((0,), (0,)), sm_count=1)
    panel_c_n = panels_n[1]
    assert panel_c_n.folded is False and panel_c_n.cta_count == 350
    assert len(panel_c_n.rows) == wpc
    assert "of 700 on this SM" in panel_c_n.x_label
    bars_n = panel_c_n.bars[panel_c_n.bars["kind"] >= 0]
    assert float(bars_n["start"].min()) == 0.0
    assert float(bars_n["end"].max()) == pytest.approx(350.0, abs=1e-6)
    info_n = figure._draw(panels_n, tl_n, probe, None, tmp_path / "narrow_one_cta.png")
    assert info_n["min_ytick_gap_px"] >= 2.0 and info_n["min_x0"] >= 2.0


def test_panel_c_multi_wave_gemm_draws_all_13_ctas_and_zoom_box_frames_one_group(tmp_path):
    """Non-persistent multi-wave GEMM (13 CTAs, 2 concurrent x 8 warps, tail drops to 1):
    Panel C is the core's whole life - all 13 CTAs on 16 real warp rows covering
    0..T_end with a group separator, no 'Lane'/'Slot' jargon and no 'not drawn' note;
    Panel D magnifies exactly one CTA's 8 warps, and the red dashed box on Panel C
    frames that CTA's concurrent group rows and time range."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Rectangle

    probe = ProbeSpec.model_validate(
        {
            "kernel": "gemm_multi_wave",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "load", "file": "k.cu", "lines": [1, 2], "role": "loader"},
                {"name": "compute", "file": "k.cu", "lines": [3, 4], "role": "gemm"},
            ],
        }
    )
    plan = InjectionPlan(
        "cu",
        (
            ProbeSite(
                1, "k.cu", 1, True, (Mark(SiteKind.REGION_BEGIN, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                2, "k.cu", 2, False, (Mark(SiteKind.REGION_END, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                3, "k.cu", 3, True, (Mark(SiteKind.REGION_BEGIN, "/regions/1", ""),), None, ()
            ),
            ProbeSite(
                4, "k.cu", 4, False, (Mark(SiteKind.REGION_END, "/regions/1", ""),), None, ()
            ),
        ),
        (),
        {},
    )
    wpc = 8
    segs: dict[int, dict[str, Any]] = {}
    for cta in range(13):
        t0 = (cta // 2) * 600_000 if cta < 12 else 3_600_000
        dur = 550_000 if cta < 12 else 588_000
        recs = [(0, 1, 0), (200_000, 2 | END, 0), (200_000, 3, 0), (dur, 4 | END, 0)]
        for w in range(wpc):
            segs[cta * wpc + w] = {
                "t0": t0, "c0": 0, "rate": 1.0, "end": dur, "sm": 0, "records": recs,
            }
    tl = decode.timeline_of(make(segs, 13 * wpc, size_log2=6), wpc, plan)
    panels = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=1)
    assert len(panels) == 3
    pc, pd = panels[1], panels[2]
    assert pc.folded is False and pc.cta_count == 13 and pc.panel_cta is None
    assert len(pc.rows) == 16 and pc.n_slots == 2 and pc.slot_size == wpc
    assert len(pc.cta_envelopes) == 13
    for w in range(wpc):
        assert pc.rows[w].startswith(f"CTA 0+ · W{w:02d}")
        assert pc.rows[wpc + w].startswith(f"CTA 1+ · W{w:02d}")
    assert "(C) SM 0 — 13 CTAs (up to 2 concurrent × 8 warps)" in pc.title
    for text in (pc.title, pc.x_label, *pc.rows):
        assert "Lane" not in text and "Slot" not in text
    assert "not drawn" not in pc.x_label

    bars = pc.bars[pc.bars["kind"] >= 0]
    assert len(bars) == 13 * wpc * 2
    assert float(bars["start"].min()) == 0.0
    assert float(bars["end"].max()) == 4188.0  # the 1-concurrent tail is drawn too
    tail = bars[bars["start"] >= 3600.0]
    assert len(tail) == 2 * wpc and (tail["row"] < wpc).all()
    assert not ((bars["row"] >= wpc) & (bars["start"] >= 3600.0)).any()

    # Panel D: exactly the one zoom CTA's 8 warps, bars inside its own lifetime.
    ctas = figure.cta_spans(tl)
    zc = int(pd.zoom_cta)
    assert pd.cta_count == 1 and len(pd.rows) == wpc
    assert all(lbl.startswith(f"W{w:02d}") for w, lbl in enumerate(pd.rows))
    m = ctas["cta"] == zc
    cs, ce = float(ctas["start"][m][0]) / 1e3, float(ctas["end"][m][0]) / 1e3
    zb = pd.bars[pd.bars["kind"] >= 0]
    assert len(zb) == 2 * wpc
    assert all(cs - 1e-6 <= float(b["start"]) and float(b["end"]) <= ce + 1e-6 for b in zb)

    meta = figure._build_figure_metadata(panels, Selection((0,), (0,)))
    assert meta["panel_c"]["scope"] == "all_ctas_on_sm"
    assert meta["panel_c"]["cta_count"] == 13 and meta["panel_c"]["folded"] is False
    assert meta["panel_d"]["scope"] == "single_cta_zoom" and meta["panel_d"]["cta"] == zc

    # Render: the red dashed zoom box frames the zoom CTA's group rows and time range.
    on_sm = ctas[ctas["sm"] == 0]
    place = figure._places(on_sm["start"], on_sm["end"])
    z_place = int(place[np.where(on_sm["cta"] == zc)[0][0]])
    z0, z1 = pd.span
    accent = np.asarray(to_rgba(figure.ZOOM_ACCENT))
    boxes: list[tuple[float, float, float, float]] = []
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for ax in self_fig.axes:
            if not (ax.get_title() or "").startswith("(C)"):
                continue
            for p in ax.patches:
                if (
                    isinstance(p, Rectangle)
                    and p.get_linestyle() == "--"
                    and np.allclose(p.get_edgecolor(), accent, atol=1e-3)
                ):
                    boxes.append((p.get_x(), p.get_y(), p.get_width(), p.get_height()))
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        info = figure._draw(panels, tl, probe, None, tmp_path / "gemm_13cta.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]
    assert info["min_ytick_gap_px"] >= 2.0 and info["min_x0"] >= 2.0
    assert len(boxes) == 1
    bx, by, bw, bh = boxes[0]
    assert by == pytest.approx(z_place * wpc - 0.46, abs=1e-6)
    assert bh == pytest.approx(wpc - 0.08, abs=1e-6)
    assert bx == pytest.approx(max(z0, cs), abs=1e-6)
    assert bx + bw == pytest.approx(min(z1, ce), abs=1e-6)


def test_panel_c_extreme_concurrency_falls_back_to_full_duration_serial_chain(tmp_path):
    """8 concurrent x 8 warps = 64 rows cannot all be drawn: Panel C degrades to the
    whole non-overlapping serial chain through the representative CTA - several CTAs
    covering 0..T_end with zero blank margins, never one lone CTA."""
    pytest.importorskip("matplotlib")
    probe = ProbeSpec.model_validate(
        {
            "kernel": "wide_concurrent",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [{"name": "compute", "file": "k.cu", "lines": [1, 4], "role": "gemm"}],
        }
    )
    plan = InjectionPlan(
        "cu",
        (
            ProbeSite(
                1, "k.cu", 1, True, (Mark(SiteKind.REGION_BEGIN, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                2, "k.cu", 4, False, (Mark(SiteKind.REGION_END, "/regions/0", ""),), None, ()
            ),
        ),
        (),
        {},
    )
    wpc = 8
    segs: dict[int, dict[str, Any]] = {}
    for cta in range(32):  # 8 concurrent places x 4 waves
        t0 = (cta // 8) * 100_000
        for w in range(wpc):
            segs[cta * wpc + w] = {
                "t0": t0, "c0": 0, "rate": 1.0, "end": 90_000, "sm": 0,
                "records": [(0, 1, 0), (90_000, 2 | END, 0)],
            }
    tl = decode.timeline_of(make(segs, 32 * wpc, size_log2=6), wpc, plan)
    panels = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=1)
    assert len(panels) == 3
    pc, pd = panels[1], panels[2]
    assert pc.folded is False and pc.panel_cta == int(pd.zoom_cta)
    assert pc.cta_count == 4 and len(pc.rows) == wpc  # one chain CTA per wave
    assert all(lbl.startswith(f"W{w:02d}") for w, lbl in enumerate(pc.rows))
    assert f"serial chain through CTA {pc.panel_cta} (4 CTAs, {wpc} warps)" in pc.title
    assert "of 32 on this SM" in pc.x_label and "not drawn" not in pc.x_label
    assert "Lane" not in pc.title and "Slot" not in pc.title

    bars = pc.bars[pc.bars["kind"] >= 0]
    assert len(bars) == 4 * wpc
    assert float(bars["start"].min()) == 0.0 and float(bars["end"].max()) == 390.0
    for wave in range(4):
        wb = bars[np.isclose(bars["start"], wave * 100.0, atol=1e-6, rtol=0)]
        assert len(wb) == wpc
        assert all(float(b["end"]) == pytest.approx(wave * 100.0 + 90.0, abs=1e-6) for b in wb)
    for r in range(wpc):  # zero overlap along each warp row
        rb = bars[bars["row"] == r]
        rb = rb[np.argsort(rb["start"])]
        assert (rb["start"][1:] >= rb["end"][:-1] - 1e-9).all()

    meta = figure._build_figure_metadata(panels, Selection((0,), (0,)))
    assert meta["panel_c"]["scope"] == "serial_chain_on_sm"
    assert meta["panel_c"]["cta_count"] == 4 and meta["panel_c"]["cta"] == int(pd.zoom_cta)
    assert pd.cta_count == 1 and len(pd.rows) == wpc
    info = figure._draw(panels, tl, probe, None, tmp_path / "wide_chain.png")
    assert info["min_ytick_gap_px"] >= 2.0 and info["min_x0"] >= 2.0


def test_panel_c_serial_chain_presorts_once_and_gap_fills_without_blanks():
    """P2.1: the chain backbone is the representative's whole place chain, other-place CTAs
    that fit an uncovered gap are filled earliest-first (candidates sorted once, not per gap),
    a CTA spanning the chain is never forced in, and the result stays non-overlapping/sorted."""
    from weaveprof.engine.export import CTA

    # rep CTA 10 (place 0) chain = {10:[0,50), 11:[150,200)}; gap [50,150) is exactly filled by
    # place-1 CTA 12:[50,150); place-2 CTA 13:[0,200) spans the chain and must stay excluded.
    on_sm = np.array(
        [
            (10, 0, 0.0, 50_000.0),
            (11, 0, 150_000.0, 200_000.0),
            (12, 0, 50_000.0, 150_000.0),
            (13, 0, 0.0, 200_000.0),
        ],
        dtype=CTA,
    )
    place = np.array([0, 0, 1, 2])
    chosen = figure._panel_c_serial_chain(on_sm, place, 10, (0.0, 200.0))
    assert [int(on_sm["cta"][i]) for i in chosen] == [10, 12, 11]
    ivs = [(float(on_sm["start"][i]) / 1e3, float(on_sm["end"][i]) / 1e3) for i in chosen]
    assert ivs == sorted(ivs)
    assert all(ivs[k][1] <= ivs[k + 1][0] + 1e-9 for k in range(len(ivs) - 1))
    assert ivs[0][0] == 0.0 and ivs[-1][1] == 200.0  # whole window covered, no blank

    # Two disjoint gaps filled by two different later-starting candidates (monotone pointer must
    # not discard a candidate that only fits a later gap).
    on_sm2 = np.array(
        [
            (20, 0, 0.0, 50_000.0),
            (21, 0, 150_000.0, 200_000.0),
            (22, 0, 250_000.0, 300_000.0),
            (23, 0, 200_000.0, 250_000.0),
            (24, 0, 60_000.0, 140_000.0),
        ],
        dtype=CTA,
    )
    place2 = np.array([0, 0, 0, 1, 1])
    chosen2 = figure._panel_c_serial_chain(on_sm2, place2, 20, (0.0, 300.0))
    assert [int(on_sm2["cta"][i]) for i in chosen2] == [20, 24, 21, 23, 22]


def test_panel_c_shared_row_groups_metadata_recovers_every_cta_id():
    """P2.2: abbreviated shared-row labels (CTA 0+ · W00) must be losslessly recoverable from
    meta['panel_c']['groups'] — the full ordered CTA ID list of each concurrent group."""
    wpc = 4
    spec = [(0, 100_000), (0, 100_000), (100_000, 100_000), (100_000, 100_000)]
    segs: dict[int, Any] = {}
    for cta, (t0, dur) in enumerate(spec):
        for w in range(wpc):
            segs[cta * wpc + w] = {
                "t0": t0, "c0": 0, "rate": 1.0, "end": dur, "sm": 0,
                "records": [(0, A, 0), (dur, A_, 0)],
            }
    tl = decode.timeline_of(make(segs, 4 * wpc, size_log2=6), wpc, PLAN)
    panels = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=1)
    pc = panels[1]
    assert pc.panel_cta is None and pc.cta_count == 4 and pc.n_slots == 2
    assert pc.rows[0].startswith("CTA 0+") and pc.rows[wpc].startswith("CTA 1+")
    meta = figure._build_figure_metadata(panels, Selection((0,), (0,)))
    assert meta["panel_c"]["scope"] == "all_ctas_on_sm"
    assert meta["panel_c"]["groups"] == [[0, 2], [1, 3]]
    assert sorted(c for g in meta["panel_c"]["groups"] for c in g) == [0, 1, 2, 3]


def test_panel_c_serial_chain_labels_use_platform_unit_and_lane_terms():
    """P2.3: the serial-chain title/x-label/y-label must honour unit_name / lane_group_name
    (no hardcoded SM / warps / all-SM waterfall), while the defaults stay SM / warp."""
    wpc = 8
    segs: dict[int, Any] = {}
    for cta in range(32):  # 8 concurrent places x 4 back-to-back waves -> serial chain, no omission
        t0 = (cta // 8) * 100_000
        for w in range(wpc):
            segs[cta * wpc + w] = {
                "t0": t0, "c0": 0, "rate": 1.0, "end": 90_000, "sm": 0,
                "records": [(0, A, 0), (90_000, A_, 0)],
            }
    tl = decode.timeline_of(make(segs, 32 * wpc, size_log2=6), wpc, PLAN)
    sel = Selection((0,), (0,))
    pc = figure.layout(tl, PROBE, sel, sm_count=1, unit_name="CU", lane_group_name="wavefront")[1]
    assert pc.panel_cta is not None  # extreme-concurrency serial chain
    assert "CU 0" in pc.title and "SM " not in pc.title
    assert f"{wpc} wavefronts" in pc.title and "warps" not in pc.title
    assert pc.y_label == "CU 0 wavefront"
    assert "on this CU" in pc.x_label and "on this SM" not in pc.x_label
    assert "all-CU waterfall" in pc.x_label and "all-SM waterfall" not in pc.x_label

    pd_default = figure.layout(tl, PROBE, sel, sm_count=1)[1]
    assert "SM 0" in pd_default.title and f"{wpc} warps" in pd_default.title
    assert pd_default.y_label == "SM 0 warp"
    assert "on this SM" in pd_default.x_label and "all-SM waterfall" in pd_default.x_label


def test_panel_c_folded_rows_use_platform_unit_and_lane_terms():
    """The folded per-CTA staircase must honour unit_name / lane_group_name like every other
    Panel C regime (no hardcoded SM / warps), while the defaults stay SM / warp."""
    wpc = 8
    segs: dict[int, Any] = {}
    for cta in range(4):  # 4 genuinely concurrent CTAs x 8 warps = 32 > 24 -> folded
        for w in range(wpc):
            segs[cta * wpc + w] = {
                "t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0,
                "records": [(0, A, 0), (100_000, A_, 0)],
            }
    tl = decode.timeline_of(make(segs, 4 * wpc, size_log2=6), wpc, PLAN)
    sel = Selection((0,), (0,))
    pc = figure.layout(tl, PROBE, sel, sm_count=1, unit_name="CU", lane_group_name="wavefront")[1]
    assert pc.folded is True and pc.folded_mode == "per_cta"
    assert pc.y_label == "CU 0 CTA"
    assert "CU 0" in pc.title and "SM " not in pc.title
    assert f"{wpc} wavefronts folded" in pc.title and "warps" not in pc.title
    pd_default = figure.layout(tl, PROBE, sel, sm_count=1)[1]
    assert pd_default.y_label == "SM 0 CTA"
    assert f"{wpc} warps folded" in pd_default.title


def test_dense_row_ribbon_conserves_pixels_in_the_exported_png(tmp_path):
    """P2.4: at a non-integer exported row-bar height, a ~1 px minority stage must still be
    visible in the final PNG and every ribbon column must keep all of its pixels (no conservation
    break introduced by imshow rescaling)."""
    pytest.importorskip("matplotlib")
    import matplotlib.image as mpimg
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    probe = ProbeSpec.model_validate(
        {
            "kernel": "ribbon_png_conservation",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "bulk", "file": "k.cu", "lines": [1, 2], "role": "compute"},
                {"name": "sliver", "file": "k.cu", "lines": [3, 4], "role": "store"},
            ],
        }
    )
    colours = figure._region_colours(probe.regions)
    rows = []
    for i in range(180):
        t = float(i)
        rows.append((0, t, t + 0.992, 0, 0))
        rows.append((0, t + 0.992, t + 1.0, 1, 0))
    arr = np.array(rows, dtype=figure.BAR)
    n_rows, save_dpi = 4, 220
    fig = Figure(figsize=(10, 4), dpi=save_dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_position([0.1, 0.1, 0.8, 0.8])
    panel = figure.Panel(
        title="(C) SM 0 · CTA 0", rows=tuple(f"W{i:02d} · worker" for i in range(n_rows)),
        bars=arr, ticks=figure._no_ticks(), span=(0.0, 180.0), kind="warps",
        zoom_span=(10.0, 25.0), row_roles=("worker",) * n_rows,
    )
    figure._draw_warp_panel(
        ax, panel, probe, colours, is_zoom=False, yt_fs=8.0, plot_w_px=800.0, save_dpi=save_dpi
    )
    fig.canvas.draw()
    assert len(ax.images) == 1
    src = np.asarray(ax.images[0].get_array())
    raw_h = save_dpi * (0.8 * 4) * 0.72 / n_rows
    assert raw_h != int(raw_h)  # non-integer exported row-bar height
    assert src.shape[0] == round(raw_h)
    rgbs = [(np.asarray(c) * 255.0).round().astype(int) for c in colours[:2]]
    # The minority stage holds ~1 px per bin in the allocated ribbon (never quantized away).
    minority_per_bin = int(np.all(src[:, 90, :3] == rgbs[1], axis=1).sum())
    assert 1 <= minority_per_bin <= 2

    out = tmp_path / "ribbon_conservation.png"
    fig.savefig(out, dpi=save_dpi)
    img = (mpimg.imread(out)[:, :, :3] * 255.0).round().astype(np.uint8)
    ext = ax.images[0].get_extent()
    p0 = ax.transData.transform((ext[0], ext[3]))
    p1 = ax.transData.transform((ext[1], ext[2]))
    x0, x1 = int(round(p0[0])), int(round(p1[0]))
    y0, y1 = int(round(img.shape[0] - p0[1])), int(round(img.shape[0] - p1[1]))
    crop = img[y0:y1, x0:x1]
    painted = crop.astype(int).sum(axis=2) < 720
    assert float(painted.all(axis=0).mean()) >= 0.99  # every column keeps all its pixels
    sliver_px = int(np.all(crop.astype(int) == rgbs[1], axis=2).sum())
    assert sliver_px > 0  # the ~1 px minority stage survives into the exported PNG


def test_panel_c_serial_waves_and_persistent_single_cta_keep_full_coverage():
    """places <= 1 keeps every serial CTA on the real warp rows (visible inter-CTA gaps,
    full 0..T_end coverage), and a persistent single-CTA core is unchanged."""
    probe = ProbeSpec.model_validate(
        {
            "kernel": "serial_or_persistent",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [{"name": "compute", "file": "k.cu", "lines": [1, 4], "role": "gemm"}],
        }
    )
    plan = InjectionPlan(
        "cu",
        (
            ProbeSite(
                1, "k.cu", 1, True, (Mark(SiteKind.REGION_BEGIN, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                2, "k.cu", 4, False, (Mark(SiteKind.REGION_END, "/regions/0", ""),), None, ()
            ),
        ),
        (),
        {},
    )
    wpc = 4
    segs: dict[int, dict[str, Any]] = {}
    for cta in range(5):
        for w in range(wpc):
            segs[cta * wpc + w] = {
                "t0": cta * 100_000, "c0": 0, "rate": 1.0, "end": 80_000, "sm": 0,
                "records": [(0, 1, 0), (80_000, 2 | END, 0)],
            }
    tl = decode.timeline_of(make(segs, 5 * wpc, size_log2=6), wpc, plan)
    pc = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=1)[1]
    assert pc.folded is False and pc.panel_cta is None and pc.cta_count == 5
    assert len(pc.rows) == wpc and pc.rows[0].startswith("W00")
    assert "(C) SM 0 — 5 CTAs, 4 warps" in pc.title
    bars = pc.bars[pc.bars["kind"] >= 0]
    assert len(bars) == 5 * wpc
    assert float(bars["start"].min()) == 0.0 and float(bars["end"].max()) == 480.0
    row0 = bars[bars["row"] == 0]
    row0 = row0[np.argsort(row0["start"])]
    assert np.allclose(row0["start"][1:] - row0["end"][:-1], 20.0, atol=1e-6)
    meta = figure._build_figure_metadata([pc], Selection((0,), (0,)))
    assert meta["panel_c"]["scope"] == "all_ctas_on_sm" and meta["panel_c"]["cta_count"] == 5

    # Persistent single CTA: identical to the historical single-CTA view.
    segs_p = {
        w: {"t0": 0, "c0": 0, "rate": 1.0, "end": 500_000, "sm": 0,
            "records": [(0, 1, 0), (500_000, 2 | END, 0)]}
        for w in range(wpc)
    }
    tl_p = decode.timeline_of(make(segs_p, wpc, size_log2=6), wpc, plan)
    panels_p = figure.layout(tl_p, probe, Selection((0,), (0,)), sm_count=1)
    pc_p = panels_p[1]
    assert pc_p.folded is False and pc_p.panel_cta is None and pc_p.cta_count == 1
    assert len(pc_p.rows) == wpc
    assert "(C) SM 0 · CTA 0 — 4 warps" in pc_p.title
    meta_p = figure._build_figure_metadata(panels_p, Selection((0,), (0,)))
    assert meta_p["panel_c"]["scope"] == "single_cta"


def test_panel_b_draws_per_sm_white_row_separators_for_148_sms(tmp_path):
    """Panel B renders white horizontal separators between every adjacent physical SM (keeping
    148-SM waterfalls visually distinct row-by-row) without altering panel.raster shape."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig
    from matplotlib.collections import LineCollection

    n_sms = 148
    segs = {
        sm: {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": sm,
            "records": [(0, A, 0), (100_000, A_, 0)],
        }
        for sm in range(n_sms)
    }
    tl = decode.timeline_of(make(segs, n_sms, size_log2=5), 1, PLAN)
    panels = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=n_sms)
    panel_b = panels[0]
    assert panel_b.raster is not None
    assert panel_b.raster.shape == (n_sms, figure.PANEL_B_IMG_W, 3)

    sep_ys: list[float] = []
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for ax in self_fig.axes:
            if (ax.get_ylabel() or "").startswith("Physical SM"):
                for col in ax.collections:
                    if isinstance(col, LineCollection) and 2.55 <= col.get_zorder() <= 2.70:
                        for seg in col.get_segments():
                            sep_ys.append(round(float(seg[0][1]), 2))
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure._draw(panels, tl, PROBE, None, tmp_path / "panel_b_148sms.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    assert sorted(sep_ys) == [r + 0.5 for r in range(n_sms - 1)]


def test_panel_d_auto_zooms_persistent_cta_when_repeated_subphases_are_crushed(tmp_path):
    """A persistent single CTA with wide outer tile spacing (delta_px >= 32, <= 32 tiles)
    still triggers a crisp steady-state 2-3 iter Panel D micro-zoom when repeated inner
    sub-phases are crushed below ZOOM_SUBPHASE_CRUSH_PX (6 px)."""
    probe = ProbeSpec.model_validate(
        {
            "kernel": "persistent_umma_30tiles",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "clc_issue", "file": "k.cu", "lines": [1, 2], "role": "sched"},
                {"name": "mma_loop", "file": "k.cu", "lines": [3, 4], "role": "mma"},
            ],
        }
    )
    plan = InjectionPlan(
        "cu",
        (
            ProbeSite(
                1, "k.cu", 1, True, (Mark(SiteKind.REGION_BEGIN, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                2, "k.cu", 2, False, (Mark(SiteKind.REGION_END, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                3, "k.cu", 3, True, (Mark(SiteKind.REGION_BEGIN, "/regions/1", ""),), None, ()
            ),
            ProbeSite(
                4, "k.cu", 4, False, (Mark(SiteKind.REGION_END, "/regions/1", ""),), None, ()
            ),
        ),
        (),
        {},
    )
    # 30 tiles x 30 us = 900 us total -> outer delta_px ~ 80 px (>= 32),
    # while clc_issue is 0.4 us (~1.1 px < 6 px)!
    tile_ns = 30_000
    recs_w0 = []
    recs_w1 = []
    for i in range(30):
        t0 = i * tile_ns
        recs_w0.extend([(t0, 1, 0), (t0 + 400, 2 | END, 0)])
        recs_w1.extend([(t0 + 500, 3, 0), (t0 + tile_ns - 200, 4 | END, 0)])
    segs = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 30 * tile_ns, "sm": 0, "records": recs_w0},
        1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 30 * tile_ns, "sm": 0, "records": recs_w1},
    }
    tl = decode.timeline_of(make(segs, 2, size_log2=8), 2, plan)
    panels = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=4)
    assert len(panels) == 3
    panel_c, panel_d = panels[1], panels[2]
    assert panel_c.zoom_span is not None
    z0, z1 = panel_d.span
    # Slices ~3 steady-state tiles (~90 us out of 900 us) around the middle of the kernel
    assert 60.0 <= (z1 - z0) <= 130.0
    assert 300.0 <= z0 <= 500.0
    assert "3-iter window" in (panel_d.zoom_reason or "")


def test_panel_d_crushed_subphase_couples_window_to_triggering_warp_and_cta():
    """Crushed-subphase zoom must stay coupled to the triggering CTA and sub-phase:
    (1) When a crushed sub-phase runs only in early tiles (0..5) while another warp runs 30 tiles,
        Panel D re-anchors so the triggering crushed events actually appear inside Panel D;
    (2) On a multi-CTA SM where only one CTA has crushed sub-phases, Panel D zooms that CTA."""
    probe = ProbeSpec.model_validate(
        {
            "kernel": "crushed_coupling",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "early_sched", "file": "k.cu", "lines": [1, 2], "role": "sched"},
                {"name": "mma_loop", "file": "k.cu", "lines": [3, 4], "role": "mma"},
            ],
        }
    )
    plan = InjectionPlan(
        "cu",
        (
            ProbeSite(
                1, "k.cu", 1, True, (Mark(SiteKind.REGION_BEGIN, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                2, "k.cu", 2, False, (Mark(SiteKind.REGION_END, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                3, "k.cu", 3, True, (Mark(SiteKind.REGION_BEGIN, "/regions/1", ""),), None, ()
            ),
            ProbeSite(
                4, "k.cu", 4, False, (Mark(SiteKind.REGION_END, "/regions/1", ""),), None, ()
            ),
        ),
        (),
        {},
    )
    tile_ns = 30_000
    # Case 1: W00 has 30 MMA tiles (0..900 us); W01 has 6 crushed 0.4 us spans ONLY in 0..180 us.
    recs_w0 = []
    recs_w1 = []
    for i in range(30):
        t0 = i * tile_ns
        recs_w0.extend([(t0 + 500, 3, 0), (t0 + tile_ns - 200, 4 | END, 0)])
        if i < 6:
            recs_w1.extend([(t0, 1, 0), (t0 + 400, 2 | END, 0)])
    segs_early = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 30 * tile_ns, "sm": 0, "records": recs_w0},
        1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 30 * tile_ns, "sm": 0, "records": recs_w1},
    }
    tl_early = decode.timeline_of(make(segs_early, 2, size_log2=8), 2, plan)
    panels_early = figure.layout(tl_early, probe, Selection((0,), (0,)), sm_count=2)
    assert len(panels_early) == 3
    z0, z1 = panels_early[2].span
    early_starts_us = [i * 30.0 for i in range(6)]
    hits = sum(1 for s in early_starts_us if (s + 0.4) > z0 and s < z1)
    assert hits >= 2

    # Case 2: Mixed-width same region — W01 has 6 crushed 0.4 us spans at 0..180 us
    # PLUS 3 wide 10 us spans at 420/450/480 us (~26.7 px, NOT crushed).
    # Panel D MUST re-anchor onto the genuinely crushed 0.4 us spans (0..180 us), not 420..480!
    recs_w1_mixed = list(recs_w1)
    for t_mid in (420_000, 450_000, 480_000):
        recs_w1_mixed.extend([(t_mid, 1, 0), (t_mid + 10_000, 2 | END, 0)])
    segs_mixed = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 30 * tile_ns, "sm": 0, "records": recs_w0},
        1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 30 * tile_ns, "sm": 0, "records": recs_w1_mixed},
    }
    tl_mixed = decode.timeline_of(make(segs_mixed, 2, size_log2=8), 2, plan)
    panels_mixed = figure.layout(tl_mixed, probe, Selection((0,), (0,)), sm_count=2)
    assert len(panels_mixed) == 3
    zm0, zm1 = panels_mixed[2].span
    assert sum(1 for s in early_starts_us if (s + 0.4) > zm0 and s < zm1) >= 2
    assert "crushed-subphase" in (panels_mixed[2].zoom_reason or "")

    # Case 3: Multi-CTA on SM 0 — CTA 0 has NO crushed sub-phase (30 wide tiles only),
    # CTA 1 has crushed 0.4 us spans -> Panel D MUST zoom CTA 1 (not CTA 0).
    segs_multi = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 30 * tile_ns, "sm": 0, "records": recs_w0},
        1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 30 * tile_ns, "sm": 0, "records": []},
        2: {"t0": 0, "c0": 0, "rate": 1.0, "end": 30 * tile_ns, "sm": 0, "records": recs_w0},
        3: {"t0": 0, "c0": 0, "rate": 1.0, "end": 30 * tile_ns, "sm": 0, "records": recs_w1},
    }
    tl_multi = decode.timeline_of(make(segs_multi, 4, size_log2=8), 2, plan)
    panels_multi = figure.layout(tl_multi, probe, Selection((0,), (0,)), sm_count=2)
    assert len(panels_multi) == 3
    assert panels_multi[2].zoom_cta == 1


def test_panel_d_cap_to_iters_uses_exact_next_boundary_on_nonuniform_cadence():
    """On non-uniform iteration starts [420, 450, 510, 540, 570], a 3-iter slice starting at 420
    must end at the actual 4th-iter boundary (540 + tiny pad), not 510 + med_gap(60) = 570."""
    its = (420.0, 450.0, 510.0, 540.0, 570.0)
    cta_id, (z0, z1), reason, _sel = figure._cap_to_iters(
        0,
        600.0,
        its,
        (),
        (0.0, 600.0),
        identified_iters=True,
        is_persistent=True,
        max_iters=3,
        prefer_steady=True,
        anchor_time=450.0,
    )
    assert cta_id == 0
    assert "3-iter window" in reason
    assert 410.0 <= z0 <= 420.0
    assert 540.0 <= z1 <= 548.0

    # Symmetric left-pad clamp: tiny predecessor gaps [98, 99, 100] must NOT be swallowed
    # into a 3-iter window anchored at [100, 200, 300] -> [100, 400].
    its_left = (0.0, 98.0, 99.0, 100.0, 200.0, 300.0, 400.0, 500.0)
    _cid2, (zl0, zl1), reason2, _sel2 = figure._cap_to_iters(
        0,
        600.0,
        its_left,
        (),
        (0.0, 600.0),
        identified_iters=True,
        is_persistent=True,
        max_iters=3,
        prefer_steady=True,
    )
    assert "3-iter window" in reason2
    assert zl0 >= 99.75
    assert zl1 <= 425.0


def test_panel_d_crushed_subphase_threshold_and_per_op_wait_isolation():
    """Verify exact negative boundaries for crushed-subphase zoom:
    (1) 5 repeats (< ZOOM_CRUSHED_MIN_ITERS=6) must not trigger Panel D;
    (2) 6 repeats of 3.0 us over 900 us (~8 px >= 6 px) must not trigger Panel D;
    (3) Distinct async wait op_refs each occurring 4 times (< 6) must not merge to trigger."""
    probe = ProbeSpec.model_validate(
        {
            "kernel": "crushed_neg",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "short_stage", "file": "k.cu", "lines": [1, 2], "role": "sched"},
                {"name": "mma_loop", "file": "k.cu", "lines": [3, 4], "role": "mma"},
            ],
            "async_ops": [
                {
                    "name": "op_a",
                    "issue": {"file": "k.cu", "line": 5},
                    "wait": [{"file": "k.cu", "line": 6}],
                },
                {
                    "name": "op_b",
                    "issue": {"file": "k.cu", "line": 8},
                    "wait": [{"file": "k.cu", "line": 9}],
                },
            ],
        }
    )
    plan = InjectionPlan(
        "cu",
        (
            ProbeSite(
                1, "k.cu", 1, True, (Mark(SiteKind.REGION_BEGIN, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                2, "k.cu", 2, False, (Mark(SiteKind.REGION_END, "/regions/0", ""),), None, ()
            ),
            ProbeSite(
                3, "k.cu", 3, True, (Mark(SiteKind.REGION_BEGIN, "/regions/1", ""),), None, ()
            ),
            ProbeSite(
                4, "k.cu", 4, False, (Mark(SiteKind.REGION_END, "/regions/1", ""),), None, ()
            ),
            ProbeSite(
                5, "k.cu", 6, True, (Mark(SiteKind.WAIT_BEGIN, "/async/0/wait/0", ""),), None, ()
            ),
            ProbeSite(
                6, "k.cu", 7, False, (Mark(SiteKind.WAIT_END, "/async/0/wait/0", ""),), None, ()
            ),
            ProbeSite(
                7, "k.cu", 9, True, (Mark(SiteKind.WAIT_BEGIN, "/async/1/wait/0", ""),), None, ()
            ),
            ProbeSite(
                8, "k.cu", 10, False, (Mark(SiteKind.WAIT_END, "/async/1/wait/0", ""),), None, ()
            ),
        ),
        (),
        {},
    )
    tile_ns = 30_000
    base_mma = [
        rec
        for i in range(30)
        for rec in ((i * tile_ns + 500, 3, 0), ((i + 1) * tile_ns - 200, 4 | END, 0))
    ]
    base_seg = {"t0": 0, "c0": 0, "rate": 1.0, "end": 30 * tile_ns, "sm": 0, "records": base_mma}
    # (1) Only 5 repeats of 0.4 us (< 6)
    r5 = [rec for i in range(5) for rec in ((i * tile_ns, 1, 0), (i * tile_ns + 400, 2 | END, 0))]
    tl_5 = decode.timeline_of(
        make(
            {
                0: base_seg,
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 30 * tile_ns, "sm": 0, "records": r5},
            },
            2,
            size_log2=8,
        ),
        2,
        plan,
    )
    assert len(figure.layout(tl_5, probe, Selection((0,), (0,)), sm_count=2)) == 2

    # (2) 6 repeats of 3.0 us over 900 us (~8 px >= 6 px)
    r6_wide = [
        rec for i in range(6) for rec in ((i * tile_ns, 1, 0), (i * tile_ns + 3_000, 2 | END, 0))
    ]
    tl_w = decode.timeline_of(
        make(
            {
                0: base_seg,
                1: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 30 * tile_ns,
                    "sm": 0,
                    "records": r6_wide,
                },
            },
            2,
            size_log2=8,
        ),
        2,
        plan,
    )
    assert len(figure.layout(tl_w, probe, Selection((0,), (0,)), sm_count=2)) == 2

    # (3) 4 waits on op_a + 4 waits on op_b (8 total on W01, but < 6 per op_ref)
    r_split_waits = []
    for i in range(4):
        t_a = i * 2 * tile_ns
        t_b = (i * 2 + 1) * tile_ns
        r_split_waits.extend([(t_a, 5, 0), (t_a + 300, 6 | END, 0)])
        r_split_waits.extend([(t_b, 7, 0), (t_b + 300, 8 | END, 0)])
    tl_sw = decode.timeline_of(
        make(
            {
                0: base_seg,
                1: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 30 * tile_ns,
                    "sm": 0,
                    "records": r_split_waits,
                },
            },
            2,
            size_log2=8,
        ),
        2,
        plan,
    )
    assert len(figure.layout(tl_sw, probe, Selection((0,), (0,)), sm_count=2)) == 2


def test_multi_cta_unfolded_uses_real_cta_ids_without_slot_terminology():
    """Multi-CTA unfolded Panel C prefixes rows with chronological real CTA IDs and never 'Slot'."""
    tl = decode.timeline_of(
        make(
            {
                0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []},
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []},
                2: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []},
                3: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []},
            },
            4,
        ),
        2,
        PLAN,
    )
    pc = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=2)[1]
    assert not pc.folded
    assert all("Slot" not in r for r in pc.rows)
    assert "slot" not in pc.title.lower()
    assert "2 concurrent CTAs (2 × 2 warps)" in pc.title
    assert pc.rows[0].startswith("CTA 0 · W00") and pc.rows[2].startswith("CTA 1 · W00")
    assert len(pc.cta_envelopes) == 2
    assert figure._format_binned_row_ranges([0, 1, 2], pc.rows) == "CTA 0 W00–W01, CTA 1 W00"


def test_async_pairing_causality_dedup_rail_spans_and_mixed_op_gating():
    """Verify strict per-(op, CTA) causality, 1x multi-consumer dedup to last wait_end,
    valid-only rail spans across intra-warp/folded/zoom paths, and mixed-op unknown gating."""
    pytest.importorskip("matplotlib")
    iss, wb, we = 7, 8, 9 | END

    # 1. Multi-consumer distinct wait_end: single deduped depth interval ends at LAST wait_end
    tl_mc = decode.timeline_of(
        make(
            {
                0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                    "records": [(100, iss, 0)]},
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                    "records": [(150, wb, 0), (400, we, 0)]},
                2: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                    "records": [(150, wb, 0), (750, we, 0)]},
            },
            3,
        ),
        3,
        PLAN,
    )
    pc_mc = figure.layout(tl_mc, PROBE, Selection((0,), (0,)), sm_count=1)[1]
    assert pc_mc.async_strips[0].segments == ((0.1, 0.75, 1),)

    # 2. Causal violation (issue [100, 400], wait_end [200, 250]) rejects entire CTA (keeps
    # pins). The second issue is beyond the 64 ns cross-warp quantization slack decode allows,
    # so the figure and the summary agree that this CTA's pairing is not causal.
    tl_caus = decode.timeline_of(
        make(
            {
                0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                    "records": [(100, iss, 0), (400, iss, 0)]},
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                    "records": [(120, wb, 0), (200, we, 0), (210, wb, 0), (250, we, 0)]},
            },
            2,
        ),
        2,
        PLAN,
    )
    pc_caus = figure.layout(tl_caus, PROBE, Selection((0,), (0,)), sm_count=1)[1]
    assert pc_caus.async_rail_spans == ()
    caus_by_row = {s.row: s for s in pc_caus.async_strips}
    assert set(caus_by_row) == {0}
    assert caus_by_row[0].segments == () and caus_by_row[0].issues == (0.1, 0.4)

    # 3. Intra-warp sequential valid/invalid/valid CTAs: the bad wave keeps pins only
    tl_intra = decode.timeline_of(
        make(
            {
                0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                    "records": [(100, iss, 0), (150, wb, 0), (400, we, 0)]},
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []},
                2: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                    "records": [(100, iss, 0), (300, iss, 0), (150, wb, 0), (250, we, 0)]},
                3: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []},
                4: {"t0": 2000, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                    "records": [(100, iss, 0), (150, wb, 0), (400, we, 0)]},
                5: {"t0": 2000, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []},
            },
            6,
        ),
        2,
        PLAN,
    )
    pc_intra = figure.layout(tl_intra, PROBE, Selection((0,), (0,)), sm_count=1)[1]
    # All 3 serial CTAs are drawn; the interior causal violation contributes no rail.
    assert pc_intra.panel_cta is None and pc_intra.cta_count == 3
    assert pc_intra.async_rail_spans == ((0, 0.0, 1.0), (0, 2.0, 3.0))
    assert [seg for s in pc_intra.async_strips for seg in s.segments] == [
        (0.1, 0.4, 1), (2.1, 2.4, 1)
    ]
    ctas_intra = figure.cta_spans(tl_intra)
    win_intra = (
        float(tl_intra.warps["start"].min()) / 1e3, float(tl_intra.warps["end"].max()) / 1e3
    )
    pc_intra_v0 = figure._one_sm(tl_intra, PROBE, ctas_intra, 0, win_intra, zoom_cta=0)
    assert pc_intra_v0.async_rail_spans == ((0, 0.0, 1.0), (0, 2.0, 3.0))

    segs_lane: dict[int, dict[str, Any]] = {}
    for c in range(17):
        for w in range(32):
            recs: list[tuple[int, int, int]] = []
            if c in (0, 2) and w == 0:
                recs = [(100, iss, 0)]
            elif c in (0, 2) and w == 1:
                recs = [(150, wb, 0), (400, we, 0)]
            elif c == 1 and w == 0:
                recs = [(100, iss, 0), (300, iss, 0)]
            elif c == 1 and w == 1:
                recs = [(150, wb, 0), (250, we, 0)]
            segs_lane[c * 32 + w] = {
                "t0": c * 1000, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": recs
            }
    tl_lane = decode.timeline_of(make(segs_lane, 17 * 32), 32, PLAN)
    ctas_lane = figure.cta_spans(tl_lane)
    win_lane = (
        float(tl_lane.warps["start"].min()) / 1e3, float(tl_lane.warps["end"].max()) / 1e3
    )
    # 17 waves of 32-warp CTAs: Panel C draws every CTA on the 32 real warp rows; rails
    # follow each CTA's own pairing - valid CTAs keep rails, the invalid one keeps pins only.
    pc_all = figure._one_sm(tl_lane, PROBE, ctas_lane, 0, win_lane, zoom_cta=0)
    assert pc_all.folded is False and pc_all.panel_cta is None and pc_all.cta_count == 17
    assert len(pc_all.rows) == 32
    assert pc_all.async_rail_spans == ((0, 0.0, 1.0), (0, 2.0, 3.0))
    assert [seg for s in pc_all.async_strips for seg in s.segments] == [
        (0.1, 0.4, 1), (2.1, 2.4, 1)
    ]
    assert 1.1 in pc_all.ticks["time"].tolist()  # invalid CTA 1 keeps its issue pins

    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure

    cols = figure._region_colours(PROBE.regions)
    exp_d1 = np.asarray(to_rgba(figure._depth_color(1)), dtype=np.float64)
    for pnl, exp_ivs in (
        (pc_intra_v0, [(0.1, 0.4), (2.1, 2.4)]),
        (pc_all, [(0.1, 0.4), (2.1, 2.4)]),
    ):
        fig = Figure(figsize=(8, 3), dpi=100)
        ax = fig.add_subplot(111)
        figure._draw_warp_panel(ax, pnl, PROBE, cols, is_zoom=False, yt_fs=8.0, plot_w_px=800.0)
        z15_xs, z25_ivs, z25_fcs = [], [], []
        for col in ax.collections:
            if not isinstance(col, PolyCollection):
                continue
            z, fcs = float(col.get_zorder()), col.get_facecolors()
            for idx_p, pth in enumerate(col.get_paths()):
                xs = pth.vertices[:, 0]
                iv = (round(float(xs.min()), 4), round(float(xs.max()), 4))
                if abs(z - 1.5) < 0.05:
                    z15_xs.append(iv)
                elif abs(z - 2.5) < 0.05:
                    z25_ivs.append(iv)
                    z25_fcs.append(np.asarray(fcs[idx_p] if len(fcs) > idx_p else fcs[0]))
        assert z15_xs and sorted(z25_ivs) == exp_ivs
        assert all(np.allclose(fc, exp_d1, atol=1e-3) for fc in z25_fcs)
        assert all(min(b, 2.0) <= max(a, 1.0) + 1e-6 for a, b in z15_xs)

    # 4. Panel D d=0 window retains known rail; orphan wait-only 2nd op suppresses partial depth
    pd_z0 = figure.layout(
        tl_intra, PROBE, Selection((0,), (0,)), sm_count=1, zoom_window=(0.5, 0.9)
    )[2]
    assert pd_z0.async_rail_spans == ((0, 0.5, 0.9),) and 0 not in pd_z0.idle_in_window_rows
    probe_2op = ProbeSpec.model_validate(
        {
            "kernel": "two_ops",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [{"name": "work", "file": "k.cu", "lines": [10, 12], "category": "compute"}],
            "async": [
                {"name": "op_a", "issue": {"file": "k.cu", "line": 14},
                 "wait": [{"file": "k.cu", "line": 15}]},
                {"name": "op_b", "issue": {"file": "k.cu", "line": 16},
                 "wait": [{"file": "k.cu", "line": 17}]},
            ],
        }
    )
    plan_2op = InjectionPlan(
        "cu",
        (
            ProbeSite(1, "k.cu", 14, True, (Mark(SiteKind.ISSUE, "/async/0/issue", ""),), None, ()),
            ProbeSite(2, "k.cu", 15, True,
                      (Mark(SiteKind.WAIT_BEGIN, "/async/0/wait/0", ""),), None, ()),
            ProbeSite(3, "k.cu", 15, False,
                      (Mark(SiteKind.WAIT_END, "/async/0/wait/0", ""),), None, ()),
            ProbeSite(4, "k.cu", 16, True, (Mark(SiteKind.ISSUE, "/async/1/issue", ""),), None, ()),
            ProbeSite(5, "k.cu", 17, True,
                      (Mark(SiteKind.WAIT_BEGIN, "/async/1/wait/0", ""),), None, ()),
            ProbeSite(6, "k.cu", 17, False,
                      (Mark(SiteKind.WAIT_END, "/async/1/wait/0", ""),), None, ()),
        ),
        (),
        {},
    )
    tl_2w = decode.timeline_of(
        make(
            {
                0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                    "records": [
                        (100, 1, 0), (150, 2, 0), (400, 3 | END, 0),
                        (550, 5, 0), (600, 6 | END, 0),
                    ]},
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []},
            },
            2,
        ),
        2,
        plan_2op,
    )
    p_2w = figure.layout(
        tl_2w, probe_2op, Selection((0,), (0,)), sm_count=1, zoom_window=(0.0, 1.0)
    )
    assert p_2w[1].async_rail_spans == () and p_2w[2].async_rail_spans == ()
    for pnl_w in (p_2w[1], p_2w[2]):
        st_w = {s.row: s for s in pnl_w.async_strips}
        assert set(st_w) == {0} and st_w[0].segments == () and st_w[0].issues == (0.1,)

    # 5. WAIT bars and pure_async depth bars share the exact same 0.72/0.42 bar heights as stages
    tl_eq = decode.timeline_of(
        make(
            {
                0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                    "records": [(100, 1, 0), (200, 1, 0)]},
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                    "records": [
                        (120, 2, 0), (350, 3 | END, 0), (400, 2, 0), (650, 3 | END, 0),
                    ]},
            },
            2,
        ),
        2,
        plan_2op,
    )
    pc_eq = figure.layout(tl_eq, probe_2op, Selection((0,), (0,)), sm_count=1)[1]
    assert pc_eq.async_strips[0].pure_async
    fig_eq = Figure(figsize=(8, 3), dpi=100)
    ax_eq = fig_eq.add_subplot(111)
    figure._draw_warp_panel(
        ax_eq, pc_eq, probe_2op, ["#3B83B8"], is_zoom=False, yt_fs=8.0, plot_w_px=800.0,
    )
    wait_hs, depth_hs = [], []
    exp_wait = np.asarray(to_rgba("#475569"), dtype=np.float64)
    for coll in ax_eq.collections:
        if not isinstance(coll, PolyCollection):
            continue
        fcs = coll.get_facecolors()
        if len(fcs) == 0:
            continue
        fc0 = np.asarray(fcs[0], dtype=np.float64)
        hs = [float(p.vertices[:, 1].max() - p.vertices[:, 1].min()) for p in coll.get_paths()]
        if np.allclose(fc0, exp_wait, atol=1e-3):
            wait_hs.extend(hs)
        elif np.allclose(fc0, exp_d1, atol=1e-3):
            depth_hs.extend(hs)
    assert wait_hs and all(abs(h - 0.72) < 1e-6 for h in wait_hs)
    assert depth_hs and all(abs(h - 0.72) < 1e-6 for h in depth_hs)


def test_per_warp_multi_issuer_async_renders_split_depth_strips():
    """Mixed warps each running compute regions plus per-warp async (2+ warps/CTA) reconstruct
    per-warp depth strips, handle mixed local+shared CTAs, reject crossed slots & same-warp
    issue-inside-wait causality bugs, and leave zero overlap in folded mixed mode."""
    iss, w_beg, w_end = 7, 8, 9 | END
    segs_ok = {
        0: {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
            "records": [
                (100, A, 0), (150, iss, 0), (200, iss, 0),
                (250, w_beg, 0), (350, w_end, 0), (400, iss, 0),
                (450, w_beg, 0), (550, w_end, 0), (650, w_beg, 0),
                (750, w_end, 0), (850, A_, 0),
            ],
        },
        1: {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
            "records": [
                (100, A, 0), (160, iss, 0), (210, iss, 0),
                (260, w_beg, 0), (360, w_end, 0), (460, w_beg, 0),
                (560, w_end, 0), (850, A_, 0),
            ],
        },
    }
    tl_ok = decode.timeline_of(make(segs_ok, 2), 2, PLAN)
    pc_ok = figure.layout(tl_ok, PROBE, Selection((0,), (0,)), sm_count=1)[1]
    by_r = {s.row: s for s in pc_ok.async_strips}
    assert set(by_r) == {0, 1}
    assert all(not by_r[w].pure_async and by_r[w].max_depth == 2 for w in (0, 1))
    assert pc_ok.async_rail_spans == ((0, 0.0, 1.0), (1, 0.0, 1.0))

    # Sequential CTA 0 + CTA 1 on SM 0: Panel C draws both on the real warp rows, and
    # each CTA's depth stays inside its own window (CTA 1's cross-warp rail is row 0).
    segs_mix = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
            "records": [(100, iss, 0), (150, w_beg, 0), (250, w_end, 0)]},
        1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
            "records": [(110, iss, 0), (160, w_beg, 0), (260, w_end, 0)]},
        2: {"t0": 2000, "c0": 0, "rate": 1.0, "end": 500, "sm": 0,
            "records": [(100, iss, 0)]},
        3: {"t0": 2000, "c0": 0, "rate": 1.0, "end": 500, "sm": 0,
            "records": [(150, w_beg, 0), (250, w_end, 0)]},
    }
    tl_mix = decode.timeline_of(make(segs_mix, 4), 2, PLAN)
    pc_mix = figure.layout(tl_mix, PROBE, Selection((0,), (0,)), sm_count=1)[1]
    assert pc_mix.panel_cta is None and pc_mix.cta_count == 2
    assert {s.row: s.max_depth for s in pc_mix.async_strips} == {0: 1, 1: 1}
    assert pc_mix.async_rail_spans == ((0, 0.0, 1.0), (0, 2.0, 2.5), (1, 0.0, 1.0))

    # Crossed-slot mismatch & same-warp issue inside [wait_start, wait_end] both rejected cleanly
    for bad_segs in (
        {
            0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                "records": [(100, iss, 0), (200, w_beg, 1), (300, w_end, 1)]},
            1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                "records": [(100, iss, 1), (200, w_beg, 0), (300, w_end, 0)]},
        },
        {
            0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                "records": [(100, w_beg, 0), (150, iss, 0), (200, w_end, 0)]},
            1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
                "records": [(100, iss, 0), (150, w_beg, 0), (200, w_end, 0)]},
        },
        # Cross-warp causal violation: W0 issues 100 & 8000, W1 waits end at 300 & 600
        {
            0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 10_000, "sm": 0,
                "records": [(100, iss, 0), (8000, iss, 0)]},
            1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 10_000, "sm": 0,
                "records": [(200, w_beg, 0), (300, w_end, 0), (500, w_beg, 0), (600, w_end, 0)]},
        },
    ):
        tl_b = decode.timeline_of(make(bad_segs, 2), 2, PLAN)
        pc_b = figure.layout(tl_b, PROBE, Selection((0,), (0,)), sm_count=1)[1]
        assert pc_b.async_rail_spans == ()
        assert all(s.segments == () for s in pc_b.async_strips)

    # Many-wave mixed geometry: Panel C draws the anchor's full-duration serial chain
    # (9 CTAs), and the WAIT band (0.05) stays above the depth strip (0.07) on every row.
    pytest.importorskip("matplotlib")
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure

    wpc_f = 16
    segs_f = {
        cta * wpc_f + w: {
            "t0": (cta // 2) * 1000, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0,
            "records": [(50, A, 0), (100, iss, 0), (200, w_beg, 0), (400, w_end, 0), (800, A_, 0)],
        }
        for cta in range(18)
        for w in range(wpc_f)
    }
    tl_f = decode.timeline_of(make(segs_f, 18 * wpc_f, size_log2=8), wpc_f, PLAN)
    pc_f = figure.layout(tl_f, PROBE, Selection((0,), (0,)), sm_count=1)[1]
    assert not pc_f.folded and pc_f.cta_count == 9 and pc_f.async_strips
    assert len(pc_f.rows) == wpc_f
    assert all(s.max_depth == 1 for s in pc_f.async_strips)
    fig_f = Figure(figsize=(8, 3), dpi=100)
    ax_f = fig_f.add_subplot(111)
    figure._draw_warp_panel(
        ax_f, pc_f, PROBE, figure._region_colours(PROBE.regions),
        is_zoom=False, yt_fs=8.0, plot_w_px=800.0,
    )
    exp_w = np.asarray(to_rgba("#475569"), dtype=np.float64)
    exp_d = np.asarray(to_rgba(figure._depth_color(1)), dtype=np.float64)
    w_bots, d_tops = [], []
    for coll in ax_f.collections:
        if not isinstance(coll, PolyCollection) or not len(coll.get_facecolors()):
            continue
        fc0 = np.asarray(coll.get_facecolors()[0], dtype=np.float64)
        for pth in coll.get_paths():
            ymn, ymx = float(pth.vertices[:, 1].min()), float(pth.vertices[:, 1].max())
            if ymn < 0.5:  # row 0
                if np.allclose(fc0, exp_w, atol=1e-3):
                    w_bots.append(ymx)
                elif np.allclose(fc0, exp_d, atol=1e-3):
                    d_tops.append(ymn)
    assert w_bots and d_tops and max(w_bots) < min(d_tops) - 0.01


def test_panel_b_wait_dominance_keeps_active_warp_specialized_compute_visible():
    """Panel B stays on active compute when specialized roles wait while another computes
    (total_wait <= 3x total_work), and still shows wait when >75% of role weight stalls."""
    # Three specialized roles: mma (1.0 work) vs sched (1.0 wait) + epilogue (1.0 wait)
    # -> total_wait = 2.0 > total_work = 1.0 (old code turned 100% sand), yet 2.0 <= 3.0 * 1.0.
    probe_ws = PROBE.model_copy(
        update={"warp_roles": {"0": "mma", "1": "sched", "2-4": "epilogue"}}
    )
    recs_w0 = [(0, B, 0), (80_000, B_, 0), (80_000, C, 0), (100_000, C_, 0)]
    recs_wait = [(0, C, 0), (100_000, C_, 0)]
    segs = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs_w0},
        **{
            w: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs_wait}
            for w in range(1, 5)
        },
    }
    tl = decode.timeline_of(make(segs, 5, size_log2=10), 5, PLAN)
    pb = figure.layout(tl, probe_ws, Selection((0,), (0,)), sm_count=2)[0]
    assert pb.raster is not None
    hexes = figure._region_hex_colours(probe_ws.regions)
    math_rgb = np.array(figure._hex_to_rgb_u8(hexes[1]), dtype=np.uint8)
    wait_rgb = np.array(figure._hex_to_rgb_u8(hexes[2]), dtype=np.uint8)
    # Steady-state mainloop bins [100..1500]: math stays 100% visible despite 2 waiting roles
    assert np.all(pb.raster[0, 100:1500, :] == math_rgb)
    # Tail stall bins [1650..1950]: all roles waiting -> wait color dominates
    assert np.all(pb.raster[0, 1650:1950, :] == wait_rgb)


def test_async_legend_compact_omits_discrete_depth_buckets(tmp_path):
    """When async depth is present, the top legend keeps compact `Async Issue` + `async in-flight`
    without the redundant `d=0..d=7+` swatches or a boxed second legend."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig

    iss, w_beg, w_end = 7, 8, 9 | END
    tl = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0, "c0": 0, "rate": 1.0, "end": 2_000, "sm": 0,
                    "records": [(100, iss, 0), (500, iss, 0)],
                },
                1: {
                    "t0": 0, "c0": 0, "rate": 1.0, "end": 2_000, "sm": 0,
                    "records": [
                        (100, A, 0), (200, w_beg, 0), (350, w_end, 0),
                        (600, w_beg, 0), (800, w_end, 0), (1_800, A_, 0),
                    ],
                },
            },
            2,
        ),
        2,
        PLAN,
    )
    panels = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=1)
    legend_labels: list[str] = []
    boxed_legends: int = 0
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal boxed_legends
        for leg in self_fig.legends:
            if leg.get_frame_on():
                boxed_legends += 1
            legend_labels.extend(t.get_text() for t in leg.get_texts())
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure._draw(panels, tl, PROBE, None, tmp_path / "compact_async_legend.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    assert "Async Issue" in legend_labels
    assert "async in-flight" in legend_labels
    assert boxed_legends == 0
    for lbl, _ in figure.ASYNC_DEPTH_STOPS:
        assert lbl not in legend_labels


def test_panel_b_wait_dominance_exact_3x_boundary():
    """Verify the strict `total_wait > 3.0 * total_work` boundary:
    exact 3:1 wait:work stays on active compute, while 4:1 switches to wait."""
    # Exact 3:1 (1 compute role vs 3 waiting roles) -> must keep compute color
    probe_3to1 = PROBE.model_copy(
        update={"warp_roles": {"0": "mma", "1": "w1", "2": "w2", "3": "w3"}}
    )
    recs_b = [(0, B, 0), (100_000, B_, 0)]
    recs_c = [(0, C, 0), (100_000, C_, 0)]
    segs_3to1 = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs_b},
        **{
            w: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs_c}
            for w in range(1, 4)
        },
    }
    tl_3to1 = decode.timeline_of(make(segs_3to1, 4, size_log2=10), 4, PLAN)
    pb_3to1 = figure.layout(tl_3to1, probe_3to1, Selection((0,), (0,)), sm_count=1)[0]
    hexes = figure._region_hex_colours(probe_3to1.regions)
    math_rgb = np.array(figure._hex_to_rgb_u8(hexes[1]), dtype=np.uint8)
    wait_rgb = np.array(figure._hex_to_rgb_u8(hexes[2]), dtype=np.uint8)
    assert pb_3to1.raster is not None
    assert np.all(pb_3to1.raster[0, 200:1800, :] == math_rgb)

    # Strictly above 3:1 (1 compute role vs 4 waiting roles -> 4 > 3) -> must show wait color
    probe_4to1 = PROBE.model_copy(
        update={"warp_roles": {"0": "mma", "1": "w1", "2": "w2", "3": "w3", "4": "w4"}}
    )
    segs_4to1 = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs_b},
        **{
            w: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs_c}
            for w in range(1, 5)
        },
    }
    tl_4to1 = decode.timeline_of(make(segs_4to1, 5, size_log2=10), 5, PLAN)
    pb_4to1 = figure.layout(tl_4to1, probe_4to1, Selection((0,), (0,)), sm_count=1)[0]
    assert pb_4to1.raster is not None
    assert np.all(pb_4to1.raster[0, 200:1800, :] == wait_rgb)


def test_panel_b_overflow_9_ctas_uses_dedicated_overflow_lane_no_collision(tmp_path):
    """When peak concurrency exceeds PANEL_B_MAX_SUBLANES (8), lanes 0..6 stay collision-free
    and lanes >= 7 aggregate into the dedicated bottom overflow lane (never wrapping to lane 0)."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig

    # CTA 0: [0, 100us) load (A); CTAs 1..7: [0, 10us) math (B); CTA 8: [1us, 100us) math (B)
    recs_a = [(0, A, 0), (100_000, A_, 0)]
    segs: dict[int, dict[str, Any]] = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs_a},
    }
    for c in range(1, 8):
        segs[c] = {
            "t0": 0, "c0": 0, "rate": 1.0, "end": 10_000, "sm": 0,
            "records": [(0, B, 0), (10_000, B_, 0)],
        }
    segs[8] = {
        "t0": 1_000, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0,
        "records": [(0, B, 0), (99_000, B_, 0)],
    }
    tl = decode.timeline_of(make(segs, 9, size_log2=6), 1, PLAN)
    panels = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=1)
    pb = panels[0]
    assert pb.max_concurrency == 9.0
    assert pb.raster is not None and pb.raster.shape == (8, figure.PANEL_B_IMG_W, 3)

    hexes = figure._region_hex_colours(PROBE.regions)
    a_rgb = np.array(figure._hex_to_rgb_u8(hexes[0]), dtype=np.uint8)
    b_rgb = np.array(figure._hex_to_rgb_u8(hexes[1]), dtype=np.uint8)
    # In tail [30..90] us (x in [600..1800]): CTA 0 stays pure on lane 0, lanes 1..6 pure white,
    # and overflow CTA 8 appears cleanly on dedicated overflow lane 7 (NO collision with lane 0!).
    assert np.all(pb.raster[0, 600:1800, :] == a_rgb)
    assert np.all(pb.raster[1:7, 600:1800, :] == 255)
    assert np.all(pb.raster[7, 600:1800, :] == b_rgb)

    texts: list[str] = []
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for ax in self_fig.axes:
            texts.extend(t.get_text() for t in ax.texts)
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure._draw(panels, tl, PROBE, None, tmp_path / "overflow_9cta.png")
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]
    assert any("7 CTA lanes + overflow (9 max)" in t for t in texts)


def test_panel_b_high_concurrency_rendered_png_sublanes_visible(tmp_path):
    """Rendered 200 DPI PNG at 148 SMs × 8 concurrent CTAs/SM scales Panel B height and caps
    white SM separators so all 8 sub-lanes (including edge lanes 0 & 7 across a major SM divider)
    remain distinctly visible as solid stage pixels."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig
    import matplotlib.image as mpimg

    # Place 8 concurrent CTAs on SM 15 and SM 16 (straddling the major white divider at SM 16)
    segs: dict[int, dict[str, Any]] = {}
    seg_id = 0
    for sm in (15, 16):
        for lane in range(8):
            beg, end = (A, A_) if (lane % 2 == 0) else (B, B_)
            segs[seg_id] = {
                "t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": sm,
                "records": [(0, beg, 0), (100_000, end, 0)],
            }
            seg_id += 1
    tl = decode.timeline_of(make(segs, seg_id, size_log2=6), 1, PLAN)
    panels = figure.layout(tl, PROBE, Selection((15,), (0,)), sm_count=148)
    pb = panels[0]
    assert pb.raster is not None and pb.raster.shape == (148 * 8, figure.PANEL_B_IMG_W, 3)

    bbox_px: dict[str, Any] = {}
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        # Panel B heatmap is the axes whose y-limits span (147.5, -0.5)
        for ax in self_fig.axes:
            y0, y1 = ax.get_ylim()
            if abs(y0 - 147.5) < 0.1 and abs(y1 + 0.5) < 0.1:
                bb = ax.get_window_extent()
                bbox_px["x0"] = int(round(bb.x0))
                bbox_px["x1"] = int(round(bb.x1))
                bbox_px["y_top"] = int(round(self_fig.bbox.height - bb.y1))
                bbox_px["y_bot"] = int(round(self_fig.bbox.height - bb.y0))
        return orig_savefig(self_fig, *args, **kwargs)

    out_png = tmp_path / "panel_b_148sm_8cta.png"
    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure._draw(panels, tl, PROBE, None, out_png)
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    arr = (mpimg.imread(out_png)[:, :, :3] * 255.0).round().astype(np.uint8)
    x_mid = (bbox_px["x0"] + bbox_px["x1"]) // 2
    hm_h = bbox_px["y_bot"] - bbox_px["y_top"]
    # Verify every single sub-lane 0..7 on BOTH SM 15 and SM 16 has solid non-white pixels
    for sm in (15, 16):
        for lane in range(8):
            frac_c = (sm + (lane + 0.5) / 8.0) / 148.0
            y_px = bbox_px["y_top"] + int(round(frac_c * hm_h))
            rgb = arr[y_px, x_mid]
            assert not np.all(rgb >= 245), (
                f"SM {sm} lane {lane} (y={y_px}) occluded by white separator: rgb={rgb.tolist()}"
            )


def test_top_legend_collapses_minor_stages_keeps_flagged_and_preserves_compact_probes(tmp_path):
    """When > LEGEND_FILTER_MIN_REGIONS (6) regions are declared:
    - Regions >= 1.5% on any Panel C/D row (or Panel B pixels) stay in the legend;
    - Flagged regions always stay with `*` even if tiny;
    - Unexecuted 0-event regions are hidden without inflating the minor count;
    - >= 2 executed <1.5% regions collapse into one `+N minor (<1.5%)` swatch;
    - Only 1 executed minor region is kept directly (never replaced with `+1 minor`)."""
    pytest.importorskip("matplotlib")

    # 9 regions: 4 major (>=5%), 3 tiny executed (<0.5%), 1 tiny flagged (<0.5%), 1 dead (0 exec)
    names = [
        "load_main",
        "mma_core",
        "epi_store",
        "load_prol",
        "tiny_a",
        "tiny_b",
        "tiny_c",
        "tiny_flagged",
        "dead_branch",
    ]
    probe = ProbeSpec.model_validate(
        {
            "kernel": "legend_filter_9reg",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": nm, "file": "k.cu", "lines": [2 * i + 1, 2 * i + 2], "role": "worker"}
                for i, nm in enumerate(names)
            ],
        }
    )
    sites = tuple(
        s
        for i in range(len(names))
        for s in (
            ProbeSite(
                2 * i + 1,
                "k.cu",
                2 * i + 1,
                True,
                (Mark(SiteKind.REGION_BEGIN, f"/regions/{i}", ""),),
                None,
                (),
            ),
            ProbeSite(
                2 * i + 2,
                "k.cu",
                2 * i + 2,
                False,
                (Mark(SiteKind.REGION_END, f"/regions/{i}", ""),),
                None,
                (),
            ),
        )
    )
    plan = InjectionPlan("cu", sites, (), {})

    # 100 us kernel: load_main 40us, mma_core 35us, epi_store 15us, load_prol 5us;
    # tiny_a/b/c/flagged each 0.2us (0.2% < 1.5%); dead_branch 0 events.
    recs_w0 = [
        (0, 1, 0), (40_000, 2 | END, 0),           # load_main (40%)
        (40_000, 3, 0), (75_000, 4 | END, 0),      # mma_core (35%)
        (75_000, 5, 0), (90_000, 6 | END, 0),      # epi_store (15%)
        (90_000, 7, 0), (95_000, 8 | END, 0),      # load_prol (5%)
        (95_000, 9, 0), (95_200, 10 | END, 0),     # tiny_a (0.2%)
        (95_500, 11, 0), (95_700, 12 | END, 0),    # tiny_b (0.2%)
        (96_000, 13, 0), (96_200, 14 | END, 0),    # tiny_c (0.2%)
        (96_500, 15, 0), (96_700, 16 | END, 0),    # tiny_flagged (0.2%)
    ]
    tl = decode.timeline_of(
        make(
            {0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0, "records": recs_w0}},
            1,
            size_log2=6,
        ),
        1,
        plan,
    )
    panels = figure.layout(tl, probe, Selection((0,), (0,)), sm_count=2)
    info = figure._draw(
        panels, tl, probe, None, tmp_path / "legend_collapsed.png", flagged=frozenset({7})
    )
    labels = info["legend1_labels"]
    for major in ("load_main", "mma_core", "epi_store", "load_prol"):
        assert major in labels
    assert "tiny_flagged *" in labels
    assert "+3 minor (<1.5%)" in labels
    for hidden in ("tiny_a", "tiny_b", "tiny_c", "dead_branch"):
        assert hidden not in labels

    # Only 1 executed minor region (tiny_a) + 3 dead -> keep tiny_a directly, no "+1 minor"
    recs_one_minor = [
        (0, 1, 0), (40_000, 2 | END, 0),
        (40_000, 3, 0), (75_000, 4 | END, 0),
        (75_000, 5, 0), (90_000, 6 | END, 0),
        (90_000, 7, 0), (95_000, 8 | END, 0),
        (95_000, 9, 0), (95_200, 10 | END, 0),
    ]
    tl_one = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 0,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 100_000,
                    "sm": 0,
                    "records": recs_one_minor,
                }
            },
            1,
            size_log2=6,
        ),
        1,
        plan,
    )
    panels_one = figure.layout(tl_one, probe, Selection((0,), (0,)), sm_count=2)
    kept_one, omitted_one = figure._select_legend_regions(panels_one, tl_one, probe, frozenset())
    assert omitted_one == 0
    assert kept_one == (0, 1, 2, 3, 4)

    # Controlled all-minor fallback tests (Panel B stage_shares empty so fallback actually runs!)
    def _bar_arr(rows_kinds_spans: list[tuple[int, int, float, float]]) -> np.ndarray:
        arr = np.zeros(len(rows_kinds_spans), figure.BAR)
        for idx, (r, k, s, e) in enumerate(rows_kinds_spans):
            arr["row"][idx], arr["kind"][idx] = r, k
            arr["start"][idx], arr["end"][idx] = s, e
        return arr

    empty_tl = decode.timeline_of(
        make({0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 1000, "sm": 0, "records": []}}, 1, 6),
        1,
        plan,
    )
    panel_b_empty = figure.Panel(
        title="(B)", rows=("SM 0",), bars=_bar_arr([]), ticks=figure._no_ticks(),
        span=(0.0, 1.0), kind="sm_waterfall", stage_shares=(),
    )

    # (a) 9 declared, 0 executed -> returns (), 0 (never resurrects dead branches)
    panel_c_zero = figure.Panel(
        title="(C)", rows=("W00",), bars=_bar_arr([]), ticks=figure._no_ticks(),
        span=(0.0, 1.0), kind="warps",
    )
    assert figure._select_legend_regions(
        [panel_b_empty, panel_c_zero], empty_tl, probe, frozenset()
    ) == ((), 0)

    # (b) 7 executed minor stages (<1.5%) -> keeps top 5 + collapses 2 (respects <=6 AND no +1)
    bars_7 = _bar_arr([(0, i, i * 0.05, i * 0.05 + (0.010 - i * 0.001)) for i in range(7)])
    panel_c_7 = figure.Panel(
        title="(C)", rows=("W00",), bars=bars_7, ticks=figure._no_ticks(),
        span=(0.0, 1.0), kind="warps",
    )
    assert figure._select_legend_regions(
        [panel_b_empty, panel_c_7], empty_tl, probe, frozenset()
    ) == ((0, 1, 2, 3, 4), 2)

    # (c) 8 executed minor stages -> keeps top 6 + collapses 2
    bars_8 = _bar_arr([(0, i, i * 0.05, i * 0.05 + (0.012 - i * 0.001)) for i in range(8)])
    panel_c_8 = figure.Panel(
        title="(C)", rows=("W00",), bars=bars_8, ticks=figure._no_ticks(),
        span=(0.0, 1.0), kind="warps",
    )
    assert figure._select_legend_regions(
        [panel_b_empty, panel_c_8], empty_tl, probe, frozenset()
    ) == ((0, 1, 2, 3, 4, 5), 2)

    # (d) IEEE-754 exact 1.5% boundary: 0.815 - 0.800 = 0.014999999999999902 MUST be kept,
    #     while 0.0149 MUST be collapsed as minor; Panel B-only & Panel D-only >=1.5% kept!
    bars_ieee = _bar_arr([
        (0, 0, 0.800, 0.815),      # exact 1.5% (IEEE-754 slightly < 0.015) -> KEPT
        (0, 1, 0.100, 0.1149),     # 1.49% -> minor
        (0, 2, 0.200, 0.205),      # 0.5% -> minor
    ])
    panel_b_only3 = figure.Panel(
        title="(B)", rows=("SM 0",), bars=_bar_arr([]), ticks=figure._no_ticks(),
        span=(0.0, 1.0), kind="sm_waterfall", stage_shares=((3, 0.02),),
    )
    panel_c_ieee = figure.Panel(
        title="(C)", rows=("W00",), bars=bars_ieee, ticks=figure._no_ticks(),
        span=(0.0, 1.0), kind="warps",
    )
    panel_d_only4 = figure.Panel(
        title="(D)", rows=("W00",), bars=_bar_arr([(0, 4, 0.0, 0.002)]),
        ticks=figure._no_ticks(), span=(0.0, 0.1), kind="zoom",  # 0.002 / 0.1 = 2.0% in Panel D!
    )
    assert figure._select_legend_regions(
        [panel_b_only3, panel_c_ieee, panel_d_only4], empty_tl, probe, frozenset()
    ) == ((0, 3, 4), 2)

    # (e) <= 6 declared regions (compact probe, even with dead branches) -> all 6 kept
    probe_6 = ProbeSpec.model_validate(
        {
            "kernel": "compact_6",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": f"r{i}", "file": "k.cu", "lines": [2 * i + 1, 2 * i + 2]}
                for i in range(6)
            ],
        }
    )
    assert figure._select_legend_regions(
        [panel_b_empty, panel_c_zero], empty_tl, probe_6, frozenset()
    ) == ((0, 1, 2, 3, 4, 5), 0)


def test_back_to_back_tile_separators_and_multistage_dense_p85_guard(tmp_path):
    """Back-to-back touching same-region tiles render crisp white vertical boundaries in Panel C,
    and multi-stage tile rows (wide wait + two narrow sub-stages where median < 3.6 px) are NOT
    collapsed by dense-row binning when p85 >= 3.6 px."""
    pytest.importorskip("matplotlib")
    import matplotlib.image as mpimg

    spec = ProbeSpec.model_validate(
        {
            "kernel": "tile_sep_kernel",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "warp_roles": {"0": "mma", "1": "epilogue"},
            "regions": [
                {"name": "mma_tile", "file": "k.cu", "lines": [10, 20], "role": "compute"},
                {
                    "name": "wait_acc", "file": "k.cu", "lines": [30, 35],
                    "role": "wait", "waiting": True,
                },
                {"name": "epi_s0", "file": "k.cu", "lines": [36, 40], "role": "store"},
                {"name": "epi_s1", "file": "k.cu", "lines": [41, 45], "role": "store"},
            ],
        }
    )
    sites = tuple(
        ProbeSite(
            2 * i + (1 if before else 2), "k.cu", 10 + 10 * i + (0 if before else 5), before,
            (Mark(SiteKind.REGION_BEGIN if before else SiteKind.REGION_END, f"/regions/{i}", ""),),
            None, ((5, 50),),
        )
        for i in range(4)
        for before in (True, False)
    )
    plan = InjectionPlan("cuda_cpp", sites, (), {})

    # 60 back-to-back tiles across 600 us (10 us/tile = ~65 px/tile at 18in * 260 DPI):
    # - Warp 0: 60 touching mma_tile spans (5 ns gap) -> must have white separator columns!
    # - Warp 1: 60 * 3 = 180 spans (>= PANEL_C_DENSE_MIN_BARS=120) where each tile has 9.8 us wait
    #   + two 0.08 us stores (median = 0.08 us < 3.6 px, p85 = 9.8 us >> 3.6 px) -> NOT binned!
    recs_w0, recs_w1 = [], []
    for it in range(60):
        base = it * 10_000
        # Include a sub-pixel 4 ns waiting region (tag 3..4) between mma_tile iterations so we
        # verify sub-pixel waits never block white anti-fusion tile boundaries on mma_tile!
        recs_w0 += [
            (base, 3, 0), (base + 4, 4 | END, 0),
            (base + 5, 1, 0), (base + 9_995, 2 | END, 0),
        ]
        recs_w1 += [
            (base, 3, 0), (base + 9_800, 4 | END, 0),
            (base + 9_805, 5, 0), (base + 9_895, 6 | END, 0),
            (base + 9_900, 7, 0), (base + 9_995, 8 | END, 0),
        ]
    segs = {
        0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 600_000, "sm": 0, "records": recs_w0},
        1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 600_000, "sm": 0, "records": recs_w1},
    }
    tl = decode.timeline_of(make(segs, 2, size_log2=10), 2, plan)
    panels = figure.layout(tl, spec, Selection((0,), (0,)), sm_count=1)
    out = tmp_path / "tile_seps.png"
    import matplotlib.figure as mpl_fig

    c_box: dict[str, int] = {}
    c_xlabel: list[str] = []
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for ax in self_fig.axes:
            if (ax.get_title() or "").startswith("(C)"):
                bb = ax.get_window_extent()
                c_box["x0"] = int(round(bb.x0))
                c_box["x1"] = int(round(bb.x1))
                c_box["y0"] = int(round(self_fig.bbox.height - bb.y1))
                c_box["y1"] = int(round(self_fig.bbox.height - bb.y0))
                c_xlabel.append(ax.get_xlabel() or "")
        return orig_savefig(self_fig, *args, **kwargs)

    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure._draw(panels, tl, spec, None, out)
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]

    assert c_xlabel and "stage-share ribbon" not in c_xlabel[0]
    img = (mpimg.imread(out)[:, :, :3] * 255.0).round().astype(np.uint8)
    c_img = img[c_box["y0"] : c_box["y1"], c_box["x0"] + 6 : c_box["x1"] - 6]
    # Row 0 (upper half of Panel C: mma_tile #3B83B8) must show crisp white tile boundaries!
    top_half = c_img[: c_img.shape[0] // 2]
    blue_mask = (
        (np.abs(top_half[:, :, 0].astype(int) - 59) <= 16)
        & (np.abs(top_half[:, :, 1].astype(int) - 131) <= 16)
        & (np.abs(top_half[:, :, 2].astype(int) - 184) <= 16)
    )
    best_y = int(np.argmax(blue_mask.sum(axis=1)))
    row_slice = top_half[best_y]
    bright_cols = int((row_slice.mean(axis=1) > 185.0).sum())
    assert bright_cols >= 45, f"expected >=45 white tile boundaries in Panel C, got {bright_cols}"
    # Row 1 (lower half of Panel C: epilogue wide wait + 2 narrow stores) must render coral ticks!
    bot_half = c_img[c_img.shape[0] // 2 :]
    store_mask = (
        (bot_half[:, :, 0].astype(int) > 165)
        & (bot_half[:, :, 1].astype(int) < 120)
        & (bot_half[:, :, 2].astype(int) < 110)
    )
    assert int(store_mask.sum()) >= 80, "narrow store ticks vanished or row was dense-binned"


def _make_multi_gpu_timeline(
    dur_ns: int, wait_ns: int = 0, *, also_async_wait: bool = False
) -> decode.Timeline:
    """Synthetic single-SM Timeline for testing the hierarchical multi-GPU overview layer."""
    n = 4
    warps = np.zeros(n, dtype=decode.WARP)
    for w in range(n):
        warps[w] = (w, 0, w, 0, 0, 0.0, float(dur_ns), True, 0, 2, 1, False, False, 0, 1.0, 1)
    compute_end = float(max(dur_ns - wait_ns, 0))
    wait_rows = [(w, compute_end, float(dur_ns), 1, -1) for w in range(n)] if wait_ns > 0 else []
    spans = {
        "/regions/0": np.array([(w, 0.0, compute_end, 0, -1) for w in range(n)], dtype=decode.SPAN),
        "/regions/1": np.array(wait_rows, dtype=decode.SPAN),
    }
    if also_async_wait and wait_rows:
        spans["/async/0/wait/0"] = np.array(wait_rows, dtype=decode.SPAN)
    return decode.Timeline(
        warps_per_cta=n, warps=warps, spans=spans,
        nested=np.zeros(0, dtype=decode.NEST), refs=("/regions/0", "/regions/1"),
        issues={}, unpaired=0, out_of_order=0, unknown_tags=0,
        waits_without_issue=0, first_out_of_order=None, back_to_back_issues=0,
        grid=(1, 1, 1), block=(n * 32, 1, 1), n_segments=n, dynamic_shared=0,
    )


def test_multi_gpu_layout_none_for_single_gpu():
    tl = _make_multi_gpu_timeline(200_000)
    assert figure.multi_gpu_layout([tl], PROBE) is None


def test_multi_gpu_overview_gate_refuses_single_or_partial_gpu_bypass(tmp_path):
    """Fail-closed multi-GPU overview gate: neither `figure.write()` nor `figure._draw()`
    may emit a PNG when `n_gpus > 1`, `capture.kernels`, or `gpu_windows_ns` indicate
    multiple GPUs without providing timelines for every GPU to draw Panel (A)."""
    tl = _make_multi_gpu_timeline(200_000)
    shown = Selection(sms=(0,), ctas=(0,))

    # 1. Single timeline claiming n_gpus=32 (classic single-rank bypass) must fail closed.
    out1 = tmp_path / "bypass_single.png"
    with pytest.raises(ValueError, match="Panel \\(A\\) multi-GPU overview"):
        figure.write([tl], PROBE, None, shown, out1, sm_count=1, n_gpus=32, gpu_index=22)
    assert not out1.exists()

    # 2. Partial subset (2 timelines claiming n_gpus=4) must fail closed.
    out2 = tmp_path / "bypass_partial.png"
    with pytest.raises(ValueError, match="requires timelines for all 4 GPUs"):
        figure.write(
            [tl, tl], PROBE, None, shown, out2,
            sm_count=1, n_gpus=4, gpu_index=0, gpu_labels=["0", "1"],
        )
    assert not out2.exists()

    # 3. Lying n_gpus=1 while CaptureData observed 4 GPUs for probe.kernel must fail closed.
    k_dt = np.dtype([("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")])
    kerns = np.array([(i, 1000, 201_000, 0) for i in range(4)], dtype=k_dt)
    cap4 = CaptureData("collector", "0,1,2,3", kerns, (PROBE.kernel,), (PROBE.kernel,))
    out3 = tmp_path / "bypass_capture.png"
    with pytest.raises(ValueError, match="Capture observed 4 GPUs"):
        figure.write([tl], PROBE, cap4, shown, out3, sm_count=1, n_gpus=1, gpu_index=0)
    assert not out3.exists()

    # 4. More gpu_windows_ns entries than timelines must fail closed.
    out4 = tmp_path / "bypass_windows.png"
    with pytest.raises(ValueError, match="gpu_windows_ns"):
        figure.write(
            [tl], PROBE, None, shown, out4,
            sm_count=1, n_gpus=1, gpu_windows_ns={"0": (0, 200_000), "1": (0, 200_000)},
        )
    assert not out4.exists()

    # 5. Direct internal `_draw(..., n_gpus=4, multi_gpu=None)` must also fail closed.
    panels = figure.layout(tl, PROBE, shown, sm_count=1)
    out5 = tmp_path / "bypass_draw.png"
    with pytest.raises(ValueError, match="MultiGpuOverview"):
        figure._draw(panels, tl, PROBE, None, out5, n_gpus=4, gpu_index=0, multi_gpu=None)
    assert not out5.exists()


def test_multi_gpu_layout_skew_chronological_and_strict_axis_alignment(tmp_path, monkeypatch):
    """Shown GPU is anchored at t=0 (earlier peers negative, later peers positive), panels
    drill down strictly top-down (A: All GPUs -> B: GPU HW/Clock/Power -> C: GPU SMs ->
    D: SM Warps -> E: Zoom), and rendered `transData` X-pixels align within <0.5 px."""
    from types import SimpleNamespace

    from matplotlib.figure import Figure

    tls = [
        _make_multi_gpu_timeline(220_000, wait_ns=20_000),  # GPU 2 (shown, t=0..220)
        _make_multi_gpu_timeline(180_000, wait_ns=0),       # GPU 0 (fastest, t=-3..177)
        _make_multi_gpu_timeline(200_000, wait_ns=10_000),  # GPU 1 (t=-1..199)
        _make_multi_gpu_timeline(270_000, wait_ns=60_000),  # GPU 3 (slowest, t=+2..272)
    ]
    labels = ["2", "0", "1", "3"]
    k_dt = np.dtype([("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")])
    kernels = np.array(
        [
            (0, 1_000_000, 1_180_000, 0),
            (1, 1_002_000, 1_202_000, 0),
            (2, 1_003_000, 1_223_000, 0),
            (3, 1_005_000, 1_275_000, 0),
        ],
        dtype=k_dt,
    )
    cap = CaptureData("collector", "0,1,2,3", kernels, (PROBE.kernel,), (PROBE.kernel,))
    wait_probe = PROBE.model_copy(
        update={
            "regions": (
                PROBE.regions[0],
                PROBE.regions[1].model_copy(update={"waiting": True}),
            )
        }
    )
    mgpu = figure.multi_gpu_layout(tls, wait_probe, gpu_labels=labels, shown_gpu="2", capture=cap)
    assert mgpu is not None
    assert [r.gpu_label for r in mgpu.rows] == ["0", "1", "2", "3"]
    assert mgpu.shared_clock is True
    assert mgpu.launch_stagger_us == pytest.approx(5.0)
    assert [r.start_us for r in mgpu.rows] == pytest.approx([-3.0, -1.0, 0.0, 2.0])
    assert [r.end_us for r in mgpu.rows] == pytest.approx([177.0, 199.0, 220.0, 272.0])
    assert mgpu.span_us == pytest.approx((-3.0, 272.0))
    assert mgpu.fastest_gpu == "0" and mgpu.slowest_gpu == "3" and mgpu.shown_gpu == "2"
    assert mgpu.min_us == pytest.approx(180.0) and mgpu.max_us == pytest.approx(270.0)
    assert mgpu.p50_us == pytest.approx(210.0) and mgpu.skew_ratio == pytest.approx(1.5)
    assert mgpu.rows[2].is_shown and mgpu.rows[2].start_us == pytest.approx(0.0)

    hw_dt = [
        ("time", "<i8"), ("tensor_active_pct", "<f8"),
        ("sm_clock_mhz", "<f8"), ("sm_clock_max_mhz", "<f8"),
    ]
    hw = np.zeros(12, dtype=hw_dt)
    hw["time"] = np.linspace(0, 220_000, 12, dtype=np.int64)
    hw["tensor_active_pct"], hw["sm_clock_mhz"], hw["sm_clock_max_mhz"] = 82.0, 1850.0, 1980.0
    curves = (SimpleNamespace(name="tensor_active_pct", label="Tensor Active %", short=None),)
    pw = np.zeros(3, dtype=[("time", "<i8"), ("power_w", "<f8"), ("power_limit_w", "<f8")])
    pw["time"], pw["power_w"], pw["power_limit_w"] = [20_000, 110_000, 200_000], 880.0, 1000.0

    captured_x: dict[float, list[float]] = {}
    captured_xlims: dict[str, tuple[float, float]] = {}
    captured_y: list[tuple[str, float, float]] = []
    captured_titles: list[str] = []
    overlap_gap_px: list[float] = []
    real_savefig = Figure.savefig

    def spy_savefig(self, *args, **kwargs):
        rnd = self.canvas.get_renderer()
        full_axes = [ax for ax in self.axes if "(E)" not in ax.get_title()]
        for ax in self.axes:
            bb = ax.get_position()
            title = ax.get_title(loc="left") or ax.get_title()
            key = ax.get_ylabel() or title
            captured_y.append((key, float(bb.y0), float(bb.y1)))
            if title:
                captured_titles.append(title)
        gpu_ax = next(ax for ax in self.axes if ax.get_ylabel().startswith("GPUs"))
        hw_ax = next(ax for ax in self.axes if ax.get_ylabel() == "Utilization (%)")
        gpu_bot = float(gpu_ax.get_tightbbox(rnd).y0)
        hw_top = float(hw_ax.title.get_window_extent(rnd).y1)
        overlap_gap_px.append(gpu_bot - hw_top)
        for ax in full_axes:
            key = ax.get_ylabel() or ax.get_title()
            captured_xlims[key] = ax.get_xlim()
        for t in (-3.0, 0.0, 100.0, 220.0, 272.0):
            captured_x[t] = [float(ax.transData.transform((t, 0.0))[0]) for ax in full_axes]
        return real_savefig(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", spy_savefig)
    out = tmp_path / "overview_4gpu.png"
    shown = Selection(sms=(0,), ctas=(0,))
    meta = figure.write(
        tls, wait_probe, cap, shown, out,
        sm_count=1, hardware=hw, curves=curves, hw_freq_hz=200_000,
        power=pw, power_block={"available": True, "limit_kind": "enforced"},
        zoom_window=(20.0, 80.0), n_gpus=4, gpu_index=2, gpu_labels=labels,
    )
    assert out.exists() and out.stat().st_size > 10_000
    assert meta["clock_drawn"] is True and meta["power_drawn"] is True
    assert meta["panel_gpus"]["shown_gpu"] == "2" and meta["panel_gpus"]["shared_clock"] is True
    assert meta["panel_gpus"]["launch_stagger_us"] == pytest.approx(5.0)
    assert meta["panel_a_title"] == "(B) Aligned Hardware Utilization Curves (GPU 2)"
    # Strict top-down hierarchy: All GPUs (A) -> Rep GPU HW/Clock/Power (B) -> SMs (C) ->
    # Warps (D) -> Micro-Zoom (E), with zero overlap between (A) ticks and (B) title/legend.
    assert [t[:3] for t in captured_titles] == ["(A)", "(B)", "(C)", "(D)", "(E)"]
    y_by_key = {k: (y0, y1) for k, y0, y1 in captured_y}
    top_down = [
        "GPUs (4)", "Utilization (%)", "SM MHz", "Power W",
        "CTAs", "Physical SM (1)", "SM 0 warp", "SM 0 zoom",
    ]
    for upper, lower in zip(top_down[:-1], top_down[1:], strict=True):
        assert y_by_key[upper][0] > y_by_key[lower][1] - 0.01, (
            f"Expected {upper} above {lower}, got {y_by_key[upper]} vs {y_by_key[lower]}"
        )
    assert overlap_gap_px and overlap_gap_px[0] > 4.0, (
        f"Panel (A) ticks collide with Panel (B) title: gap={overlap_gap_px}"
    )
    # Every full-span axis (GPUs, Util, SM MHz, Power W, CTAs, SMs, Warps) shares (-3, 272)
    # and transforms every timestamp to within < 0.5 px!
    assert len(captured_xlims) == 7
    for name, xl in captured_xlims.items():
        assert xl == pytest.approx((-3.0, 272.0)), f"{name} xlim mismatch: {xl}"
    for t, xs in captured_x.items():
        assert len(xs) == 7 and (max(xs) - min(xs)) < 0.5, f"t={t} px drift: {xs}"


def test_multi_gpu_unmatched_kernel_decoupled_wait_union_and_exclusive_stages():
    """Unmatched kernel names or decoupled runs disable shared_clock; overlapping waiting
    region + async wait uses per-warp interval union (9.09%, not 18.18%); and stage binning
    weights by exclusive duration rather than raw span count."""
    wait_probe = PROBE.model_copy(
        update={
            "regions": (
                PROBE.regions[0],
                PROBE.regions[1].model_copy(update={"waiting": True}),
            )
        }
    )
    tls = [
        _make_multi_gpu_timeline(220_000, wait_ns=20_000, also_async_wait=True),
        _make_multi_gpu_timeline(220_000, wait_ns=20_000, also_async_wait=True),
    ]
    k_dt = np.dtype([("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")])
    kerns = np.array([(0, 1_000, 221_000, 0), (1, 9_000, 229_000, 0)], dtype=k_dt)
    # Unrelated or prefix-extended name (`{kernel}_init`) must NOT match!
    for bad_name in ("completely_other_kernel", f"{PROBE.kernel}_init"):
        bad_cap = CaptureData("collector", "0,1", kerns, (bad_name,), (bad_name,))
        mg_bad = figure.multi_gpu_layout(tls, wait_probe, gpu_labels=["0", "1"], capture=bad_cap)
        assert mg_bad is not None and mg_bad.shared_clock is False
        assert mg_bad.launch_stagger_us is None
        # Equal durations -> neither GPU marked fastest or slowest
        assert not any(r.is_fastest or r.is_slowest for r in mg_bad.rows)
        # Per-warp union of [200, 220] us waiting region + [200, 220] us async wait = 20/220 = 9.09%
        assert mg_bad.rows[0].wait_pct == pytest.approx(100.0 * 20.0 / 220.0, rel=1e-3)

    # Decoupled execution disables shared_clock even when verified windows are supplied.
    mg_dec = figure.multi_gpu_layout(
        tls, wait_probe, gpu_labels=["0", "1"],
        gpu_windows_ns={"0": (1_000, 221_000), "1": (8_000, 228_000)}, same_execution=False,
    )
    assert mg_dec is not None and mg_dec.shared_clock is False and mg_dec.launch_stagger_us is None

    # Exclusive stage shares + time-weighted binning: outer [0, 100us] enclosing inner [10, 90us],
    # plus 8 tiny 0.1us spans on warp 1 inside a 9us compute span on warp 0.
    warps = np.zeros(2, dtype=decode.WARP)
    warps[0] = (0, 0, 0, 0, 0, 0.0, 100_000.0, True, 0, 2, 1, False, False, 0, 1.0, 1)
    warps[1] = (1, 0, 1, 0, 0, 0.0, 100_000.0, True, 0, 2, 1, False, False, 0, 1.0, 1)
    tiny_loads = [(1, float(k * 1_000), float(k * 1_000 + 100), 1, -1) for k in range(8)]
    tl_nest = decode.Timeline(
        warps_per_cta=2, warps=warps,
        spans={
            "/regions/0": np.array([(0, 0.0, 100_000.0, 0, -1)], dtype=decode.SPAN),
            "/regions/1": np.array([(0, 10_000.0, 90_000.0, 1, -1), *tiny_loads], decode.SPAN),
        },
        nested=np.zeros(0, dtype=decode.NEST), refs=("/regions/0", "/regions/1"),
        issues={}, unpaired=0, out_of_order=0, unknown_tags=0,
        waits_without_issue=0, first_out_of_order=None, back_to_back_issues=0,
        grid=(1, 1, 1), block=(64, 1, 1), n_segments=2, dynamic_shared=0,
    )
    _, _, shares, _ = figure._timeline_gpu_overview_stats(tl_nest, PROBE)
    sh_map = dict(shares)
    # Total warp lifetime = 200us; outer self = 20us (0.10), inner + 0.8us = 80.8us (0.404)
    assert sh_map[0] == pytest.approx(0.10) and sh_map[1] == pytest.approx(0.404)
    segs = figure._timeline_gpu_segments(tl_nest, PROBE, 0.0, 100.0, n_bins=10)
    # Bin 0 ([0, 10us]): 10us of region 0 beats 8 * 0.1us = 0.8us of region 1!
    assert segs[0][2] == 0 and any(k == 1 for _, _, k in segs)


def test_multi_gpu_layout_64_gpu_compact_renders_and_aligns(tmp_path, monkeypatch):
    """64-GPU compact multi-GPU layer renders cleanly with zero Fleet or fake N0· node naming."""
    from matplotlib.figure import Figure

    tls = [
        _make_multi_gpu_timeline(
            200_000 + (i % 8) * 2_000 + (40_000 if i == 51 else 0),
            wait_ns=15_000 if i == 51 else 2_000,
        )
        for i in range(64)
    ]
    labels = [str(i) for i in range(64)]
    seen_yticks: list[str] = []
    seen_titles: list[str] = []
    real_savefig = Figure.savefig

    def spy_savefig(self, *args, **kwargs):
        for ax in self.axes:
            seen_titles.append(ax.get_title())
            if ax.get_ylabel().startswith("GPUs"):
                seen_yticks.extend(t.get_text() for t in ax.get_yticklabels())
        return real_savefig(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", spy_savefig)
    out = tmp_path / "overview_64gpu.png"
    meta = figure.write(
        tls, PROBE, None, Selection(sms=(0,), ctas=(0,)), out,
        sm_count=1, n_gpus=64, gpu_index=0, gpu_labels=labels,
    )
    assert out.exists() and out.stat().st_size > 20_000
    assert meta["panel_gpus"]["n_gpus"] == 64 and meta["panel_gpus"]["slowest_gpu"] == "51"
    assert seen_yticks and all(lbl.startswith("GPU ") for lbl in seen_yticks)
    assert not any("N0·" in s or "Fleet" in s for s in [*seen_yticks, *seen_titles])


@pytest.mark.parametrize("count", [None, 3, 80])
def test_sparse_cu_numbers_are_identifiers_not_row_counts(count):
    tl = five_ctas()
    tl.warps["sm"] = np.array([0, 33, 245])[tl.warps["sm"]]
    shown = Selection((33,), (3,))
    panels = figure.layout(
        tl, PROBE, shown, sm_count=count, unit_name="CU", zoom_window=(.31, .41)
    )
    b, c, d = panels
    assert b.rows == ("Row 1", "Row 2", "Row 3")
    assert b.unit_ids == (0, 33, 245)
    assert sorted(b.bars["row"]) == [0, 1, 1, 1, 2]
    assert "Row 2 · CU ID 33" in c.title and "Row 2 · CU ID 33" in d.title
    meta = figure._build_figure_metadata(panels, shown)
    assert meta["panel_b"] == {"first_row": 1, "row_unit_ids": [0, 33, 245]}
    assert meta["panel_c"]["sm"] == meta["panel_d"]["sm"] == 33


def test_dense_cu_and_standard_sm_labels_keep_physical_ids():
    for unit in ("SM", "CU"):
        panel = figure.layout(five_ctas(), PROBE, Selection((1,), (3,)), 4, unit_name=unit)[0]
        assert panel.rows == tuple(f"{unit} {i}" for i in range(4))
        assert not panel.unit_ids


def test_hbm_total_and_compute_share_one_axis_without_duplicate_directions():
    from matplotlib.figure import Figure

    names = ("tensor_active_pct", "sm_active_pct", "memory_bw_pct",
             "hbm_read_pct", "hbm_write_pct")
    data = np.array([(0, 61, 98, 30, 22, 8), (1000, 52, 97, 50, 37, 13)],
                    dtype=[("time", "i8")] + [(n, "f8") for n in names])
    original = data.copy()
    curves = figure._prepare_hardware_curves(data)
    assert {c.name for c in curves} == set(names[:3])
    fig = Figure()
    ax = fig.subplots()
    figure._draw_curves(ax, curves, (0.0, 1.0))
    assert fig.axes == [ax] and ax.get_ylim()[1] >= 100
    for line, curve in zip(ax.lines[:3], curves, strict=True):
        np.testing.assert_array_equal(line.get_ydata(), data[curve.name])
    np.testing.assert_array_equal(original, data)
    data["memory_bw_pct"] = np.nan
    assert {c.name for c in figure._prepare_hardware_curves(data)} == set(names) - {names[2]}


def test_compute_and_directional_dram_share_one_percent_axis():
    from matplotlib.figure import Figure

    names = ("fp32_pipe_pct", "sm_active_pct", "dram_read_pct", "dram_write_pct")
    data = np.array([(0, 47, 98, 1.1, .3), (1000, 33, 77, .6, 1.2)],
                    dtype=[("time", "i8")] + [(n, "f8") for n in names])
    fig = Figure()
    compute = fig.subplots()
    curves = figure._prepare_hardware_curves(data)
    figure._draw_curves(compute, curves, (0.0, 1.0), zoom_span=(0.1, 0.2))
    assert fig.axes == [compute]
    assert compute.get_ylim()[1] >= 100
    assert len({c.color for c in curves}) == 4
    for line, curve in zip(compute.lines[:4], curves, strict=True):
        np.testing.assert_allclose(line.get_ydata(), data[curve.name])
    labels = {text.get_text() for text in compute.get_legend().get_texts()}
    assert len(labels) == 4
    assert {"DRAM Read %", "DRAM Write %"} <= labels
    assert {"DRAM Read", "DRAM Write"} <= {c.short for c in curves}
