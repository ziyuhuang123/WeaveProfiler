"""The overview figure: which SM and CTA are shown, and what each panel holds."""

import json
import os
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from tests.unit.test_decode import A_, B_, END, PLAN, PROBE, A, B, make, site, two_warps
from weaveprof import decode, export
from weaveprof.export import Selection, figure
from weaveprof.formats.probe import ProbeSpec
from weaveprof.frontends.base import InjectionPlan, ScopeSite, SiteKind
from weaveprof.model import CaptureData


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
    assert export.select([t], Selection(None, (0,))) == Selection((1,), (0,))


def test_ctas_at_the_same_time_on_one_sm_get_rows_of_their_own():
    place = figure._places(np.array([0.0, 0.0, 300.0]), np.array([300.0, 100.0, 500.0]))
    assert list(place) == [0, 1, 0]
    panel = figure.layout(five_ctas(), PROBE, Selection((1,), (3,)))[1]
    assert panel.rows == ("Slot 0 · W00 · idle", "Slot 1 · W00 · idle")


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
    # Sparse 4-span timeline has delta_px >= 28: Panel D is omitted rather than duplicated.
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
    """The pipeline hands the figure the trace (kernel windows only): that is not
    hardware curves collected (seen on H20, PR 12b)."""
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
from weaveprof import decode, export
from weaveprof.export import Selection, figure
from weaveprof.formats import paths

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
    """Acceptance 5's first half for the one dependency that writes in a person's home.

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


def test_panel_b_raster_draw_priority_and_subpixel_short_wait_suppression():
    """Panel B builds a (n_sms * n_sub, 2400, 3) uint8 RGB bitmap where:
    - Idle SMs remain pure white (255, 255, 255);
    - Higher-priority stages (gemm/epilogue) paint over lower-priority (load);
    - Sub-pixel (< 0.45 px) waits do NOT overwrite compute blue blocks, while wide waits show."""
    probe, plan = _dense_spec_and_plan(with_async=False)
    # Total duration = 1000 us = 1_000_000 ns -> 1 px ≈ 416.8 ns; 0.45 px ≈ 187.6 ns.
    # On SM 0, warp 0 runs gemm_mma across [100_000, 900_000] ns and has:
    # - 100 ns (< 0.45 px) short wait_data spans nested inside -> MUST be suppressed
    # - one 40_000 ns (~96 px) wide wait_data span at [500_000, 540_000] -> MUST be drawn
    # On SM 0, warp 1 runs overlapping load_a (outer) and epilogue_store (inner) -> epilogue wins.
    recs_w0 = [(100_000, 3, 0)]
    for t in range(120_000, 420_000, 500):
        recs_w0.append((t, 5, 0))
        recs_w0.append((t + 100, 6 | END, 0))  # 100 ns < 0.45 px
    recs_w0.append((500_000, 5, 0))
    recs_w0.append((540_000, 6 | END, 0))  # 40_000 ns >> 0.45 px
    recs_w0.append((900_000, 4 | END, 0))

    recs_w1 = [
        (100_000, 1, 0),  # load_a (lower priority)
        (200_000, 7, 0),  # epilogue_store (higher priority, nested inside load_a)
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
    assert panel_b.raster.shape == (3 * 2, figure.PANEL_B_IMG_W, 3)

    hexes = figure._region_hex_colours(probe.regions)
    gemm_rgb = np.array(figure._hex_to_rgb_u8(hexes[1]), dtype=np.uint8)
    wait_rgb = np.array(figure._hex_to_rgb_u8(hexes[2]), dtype=np.uint8)
    epilogue_rgb = np.array(figure._hex_to_rgb_u8(hexes[3]), dtype=np.uint8)

    # Idle SMs 1 and 2 (pixel rows 2..5) remain pure white.
    assert np.all(panel_b.raster[2:, :, :] == 255)
    # In [120_000, 420_000] ns (pixels ~288..1008) on row 0, short waits are suppressed: all gemm!
    short_slice = panel_b.raster[0, 300:980, :]
    assert np.all(short_slice == gemm_rgb)
    # In [500_000, 540_000] ns (pixels ~1200..1296) on row 0, the wide wait IS visible!
    wide_slice = panel_b.raster[0, 1210:1285, :]
    assert np.all(wide_slice == wait_rgb)
    # On row 1 in [200_000, 400_000] ns (pixels ~480..960), epilogue paints over load_a!
    prio_slice = panel_b.raster[1, 500:940, :]
    assert np.all(prio_slice == epilogue_rgb)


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
    assert panel_c_same.rows == ("W00 · tile", "W01 · idle")
    assert len(panel_c_same.async_strips) == 1
    strip0 = panel_c_same.async_strips[0]
    assert strip0.row == 0 and strip0.max_depth == 1 and strip0.avg_depth == pytest.approx(1.0)
    assert "1 ops · d=1.0 (max 1)" in panel_c_same.right_stats[0]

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
    """Dense persistent kernels trigger Panel D (delta_px < 28), anchor 32-iter zoom on the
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
        # 5 sequential CTAs on SM 0, each 20 iters × 1000 ns (total 100 us -> delta_px ~24 < 28)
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

    # Without waits -> Panel D picks median-duration CTA 2 ("steady-state p50 CTA").
    tl_clean = _multi_cta_tl(inject_wait_on_cta=None)
    panels_clean = figure.layout(tl_clean, probe, Selection((0,), (0,)), sm_count=1)
    assert len(panels_clean) == 3
    assert panels_clean[2].zoom_cta == 2
    assert "p50 CTA" in panels_clean[2].title


def test_panel_a_duck_typed_curves_link_autohide_legend_above_card_and_200_dpi(tmp_path):
    """Panel A passes duck-typed curve label/short through, hides near-zero link_tx/rx (<0.5%),
    places its legend strictly above axes (no curve occlusion), draws the bottom Hardware Summary
    Card, formats the top header, and writes PNG at 200 DPI."""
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
    )
    raw_png = out.read_bytes()
    assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert _png_dpi(raw_png) == (200, 200)
    assert info["hw_card_drawn"] is True
    assert "link_tx_pct" not in info["hw_curves"]
    assert "link_rx_pct" in info["hw_curves"]
    assert "Custom Tensor Pipe %" in info["panel_a_legend_labels"]
    assert "Custom Link TX %" not in info["panel_a_legend_labels"]
    # Panel A legend sits strictly above the Panel A plot area (never occludes curves).
    assert info["panel_a_legend_y0"] >= info["panel_a_axes_y1"] - 1.0
    assert "dense_pipeline (Demo-GPU)" in info["main_title"]
    assert "4 GPUs" in info["main_title"]
    assert "arch_90" in info["subtitle"] and "200 kHz HW metrics" in info["subtitle"]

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
    # Exact per-CTA wait ratios confirm union semantics: CTA 0 = 6.0% (< CTA 1 = 8.0%).
    cta0_exact = figure.layout(tl_ov, spec, Selection((0,), (0,)), zoom_window=(0.0, 100.0))[-1]
    cta1_exact = figure.layout(tl_ov, spec, Selection((0,), (1,)), zoom_window=(100.0, 200.0))[-1]
    assert cta0_exact.right_stats == ("wait 6.0%",)
    assert cta1_exact.right_stats == ("wait 8.0%",)
    # Padded auto-zoom window (96..200 us = 104 us) reports 8 / 104 = 7.7%.
    assert panels_ov[2].right_stats == ("wait 7.7%",)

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

    # Case 2: 60 distinct one-off regions (count=1 each, delta_px < 28, no repeating loop)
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
    assert panels_c[1].rows == ("Slot 0 · W00 · producer", "Slot 1 · W00 · consumer")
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


# --- Wave 5 Final Polish Stage 1 regressions (P1-6 async strips & figure.write metadata) ---


def test_independent_and_pingpong_async_warps_suppress_depth_strips_matching_decode(tmp_path):
    """When waiting warps do not wait for every issue of an op in their CTA (independent
    per-warp issue/wait or pingpong consumers — matching `decode._consumer()` `in_flight: null`),
    no cross-warp depth segments are drawn, while main-track `WAIT` bars stay intact and valid
    sibling CTAs on the same row are unaffected."""
    # 1. Independent per-warp async: W0 issues 4x & waits 4x, W1 issues 4x & waits 4x (total 8 > 4)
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
    assert all(c["in_flight"] is None for c in summary_indep["async"][0]["consumers"])

    panel_c_indep = figure.layout(indep_tl, PROBE, Selection((0,), (0,)))[1]
    assert all(s.segments == () and s.max_depth == 0 for s in panel_c_indep.async_strips)
    assert (panel_c_indep.bars["kind"] == figure.WAIT).sum() == 8
    assert all("d=" not in st for st in panel_c_indep.right_stats)

    # Drawing still succeeds cleanly without emitting depth legend entries
    pytest.importorskip("matplotlib")
    out_indep = tmp_path / "indep.png"
    meta_indep = figure.write([indep_tl], PROBE, None, Selection((0,), (0,)), out_indep)
    assert out_indep.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert meta_indep == {}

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

    # 3. Multi-CTA sharing rows on SM 0: CTA 0 valid ([0, 1000] ns), CTA 1 invalid ([5000, 6000] ns)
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
                # CTA 1 (sequential on SM 0 -> shares rows 0, 1): independent per-warp (invalid)
                2: {
                    "t0": 5000,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 6000,
                    "sm": 0,
                    "records": [(5100, 7, 0), (5200, 8, 0), (5300, 9 | END, 0)],
                },
                3: {
                    "t0": 5000,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 6000,
                    "sm": 0,
                    "records": [(5150, 7, 0), (5250, 8, 0), (5350, 9 | END, 0)],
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
    assert meta_dense == {
        "zoom_cta": int(panel_d.zoom_cta),
        "zoom_reason": panel_d.zoom_reason,
    }
    assert "32-iter" in meta_dense["zoom_reason"]

    # 2. Sparse kernel -> Panel D omitted -> returns `{}`
    tl_sparse = decode.timeline_of(two_warps(), 2, PLAN)
    shown_sparse = export.select([tl_sparse], Selection(None, None))
    meta_sparse = figure.write(
        [tl_sparse], PROBE, None, shown_sparse, tmp_path / "sparse.png", sm_count=4
    )
    assert meta_sparse == {}


def test_subtitle_omits_hw_freq_when_no_hardware_curves_are_plotted(tmp_path):
    """Subtitle appends `kHz HW metrics` only when valid hardware curves are actually plotted."""
    pytest.importorskip("matplotlib")

    tl = decode.timeline_of(two_warps(), 2, PLAN)
    shown = export.select([tl], Selection(None, None))
    panels = figure.layout(tl, PROBE, shown, sm_count=2)
    info = figure._draw(
        panels,
        tl,
        PROBE,
        None,
        tmp_path / "no_hw_subtitle.png",
        hardware=None,
        hardware_why="not collected",
        hw_freq_hz=200_000,
    )
    assert "HW metrics" not in info["subtitle"]
    assert "200 kHz" not in info["subtitle"]
