"""Regressions for the six Astra P0 defects: each one fails on the pre-fix engine."""

import json
import os
import subprocess
import sys
import time
from dataclasses import replace as dc_replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests.unit.test_checks import CALLS, H20, INST_KERNEL, ORIG_KERNEL
from tests.unit.test_decode import A_, B_, ISSUE, PLAN, PROBE, WAIT, WAIT_, A, B, make, two_warps
from tests.unit.test_pipeline import call  # noqa: F401 - the profile fixture
from weaveprof import backends as platforms
from weaveprof.engine import capture, checks, decode, model, pipeline
from weaveprof.engine.checks._output import output_with_recorded
from weaveprof.engine.checks._output_arrays import _load_once, _Saved
from weaveprof.engine.checks._output_compare import _size_mismatch
from weaveprof.engine.export import CTA, Selection, figure
from weaveprof.engine.formats import run as run_format
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.vocab import Check, ExitCode, HardwareMode
from weaveprof.engine.model import CaptureData, HardwareData, Instance

# --- P0.1: identically truncated outputs must not pass the output gate ---------


def _saving_process(directory: Path, raw: bytes, declared: int | None, calls=(4, 5), dtype="<f4"):
    directory.mkdir(parents=True)
    saved = {}
    for number in calls:
        file = f"C.{number}.bin"
        (directory / file).write_bytes(raw)
        entry = {"file": file, "dtype": dtype, "shape": [4]}
        if declared is not None:
            entry["bytes"] = declared
        saved[str(number)] = {"C": entry}
    result = {"pid": 1, "device": {"ordinal": 0}, "call_us": list(CALLS), "outputs": saved}
    return checks.Process(directory, result)


def _truncated_evidence(tmp_path: Path, raw: bytes, declared: int | None, dtype="<f4"):
    """Runs 1/5/3 save calls 4 and 5, run 4 saves nothing, run 6 saves call 4."""
    runs = {
        n: {"0": _saving_process(tmp_path / f"run{n}", raw, declared, dtype=dtype)}
        for n in (1, 3, 5)
    }
    runs[4] = {"0": _saving_process(tmp_path / "run4", raw, declared, calls=(), dtype=dtype)}
    recorded = {"0": _saving_process(tmp_path / "run6", raw, declared, calls=(4,), dtype=dtype)}
    timeline = dc_replace(decode.timeline_of(two_warps(), 2, PLAN), block=(64, 1, 1))
    evidence = checks.Evidence(
        probe=PROBE,
        plan=PLAN,
        tolerance=None,
        warmup=3,
        original=(runs[1], runs[5]),
        instrumented=(runs[3], runs[4]),
        records={"0": timeline},
        platform=H20,
        kernel=(ORIG_KERNEL, INST_KERNEL),
    )
    return evidence, recorded


@pytest.mark.parametrize("nbytes", [16, 4, 0])
def test_identically_truncated_float32_outputs_fail_the_output_gate(tmp_path, nbytes):
    """float32[4] is 16 bytes: two runs truncated the same way are still not whole."""
    evidence, recorded = _truncated_evidence(tmp_path, b"\x01" * nbytes, nbytes)
    result = output_with_recorded(evidence, recorded, recorded_call=4)
    if nbytes == 16:
        assert result.passed and result.summary["recorded_call_verified"] is True
        return
    assert not result.passed
    assert result.summary["recorded_call_verified"] is False
    (problem,) = result.problems
    assert "truncated or mis-sized" in problem.what
    assert problem.measured["size_mismatch"]["bytes_actual"] == nbytes
    assert problem.measured["size_mismatch"]["bytes_expected"] == 16
    assert result.summary["orig_vs_orig"]["size_mismatches"]


def test_declared_bytes_metadata_is_kept_and_enforced_for_unreadable_dtypes(tmp_path):
    """bfloat16 has no numpy dtype: only the helper's declared `bytes` can catch this."""
    whole = b"\x02" * 8
    ok, rec_ok = _truncated_evidence(tmp_path / "ok", whole, 8, dtype="torch.bfloat16")
    assert output_with_recorded(ok, rec_ok, recorded_call=4).passed
    cut, rec_cut = _truncated_evidence(tmp_path / "cut", whole[:4], 8, dtype="torch.bfloat16")
    result = output_with_recorded(cut, rec_cut, recorded_call=4)
    assert not result.passed and result.summary["recorded_call_verified"] is False
    assert result.problems[0].measured["size_mismatch"]["bytes_declared"] == 8


# --- P0.2: category classification must not depend on PYTHONHASHSEED -----------

_SEED_PROBE = """
import json
from types import SimpleNamespace
from weaveprof.engine.export import figure
cats = ["load_compute", "compute_store", "memory_compute", "store_load", "wait_compute"]
regions = [SimpleNamespace(category=c, name="r", role=None, waiting=False) for c in cats]
print(json.dumps({
    "families": [figure._region_family(r) for r in regions],
    "colours": figure._region_hex_colours(regions),
    "tokens": [list(figure._tokenize_ident(c)) for c in cats],
}))
"""


def test_region_family_and_colours_are_identical_under_every_hash_seed():
    answers = []
    for run_seed in (1, 7, 42):
        ran = subprocess.run(
            [sys.executable, "-c", _SEED_PROBE],
            env={**os.environ, "PYTHONHASHSEED": str(run_seed)},
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert ran.returncode == 0, ran.stderr
        answers.append(json.loads(ran.stdout))
    assert all(a == answers[0] for a in answers)
    assert answers[0]["families"] == ["load", "compute", "load", "store", "wait"]
    assert answers[0]["tokens"][0] == ["load", "compute"]


def test_tokenize_ident_keeps_declaration_order_and_deduplicates():
    from weaveprof.engine.export import figure

    assert figure._tokenize_ident("load_compute_load") == ("load", "compute")
    assert figure._tokenize_ident("mma2") == ("mma2", "mma")
    assert figure._tokenize_ident("") == ()


# --- P0.3: the left-margin rescue must visit every colliding axis --------------


def test_left_margin_rescue_repairs_every_colliding_axis_in_one_pass(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from weaveprof.engine.export import figure

    fig = Figure(figsize=(8.0, 6.0), dpi=100)
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.30, right=0.95, top=0.95, bottom=0.05, hspace=0.6)
    for i in range(4):
        ax = fig.add_subplot(4, 1, i + 1)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.linspace(0.0, 1.0, 24))
        ax.set_yticklabels([f"r{j}" for j in range(24)], fontsize=8.0)
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    assert figure._min_ytick_vertical_gap(fig.axes, rnd) < figure.MIN_YTICK_GAP_PX
    figure._apply_left_margin_rescue(fig, 0.30, [], [])
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    assert figure._min_ytick_vertical_gap(fig.axes, rnd) >= figure.MIN_YTICK_GAP_PX
    for ax in fig.axes:
        assert figure._min_ytick_vertical_gap([ax], rnd) >= figure.MIN_YTICK_GAP_PX


# --- P0.4: run.json's `binary` really constrains the candidates ----------------


def _instance(name: str) -> Instance:
    return Instance(Path(name), "_Z1kPf", "sm_90a", 32, 0, {}, frozenset())


def test_declared_binary_resolves_ambiguity_by_name_path_and_absolute_path(tmp_path):
    copy = tmp_path / "inst"
    a, b = _instance(str(copy / "a.o")), _instance(str(copy / "build" / "b.o"))
    assert pipeline._declared_binary([a, b], "b.o", copy, "instrumented") == [b]
    assert pipeline._declared_binary([a, b], "build/b.o", copy, "instrumented") == [b]
    assert pipeline._declared_binary([a, b], str(copy / "a.o"), copy, "instrumented") == [a]


def test_a_declared_binary_that_matches_nothing_is_refused_not_ignored(tmp_path):
    copy = tmp_path / "inst"
    with pytest.raises(Rejected) as caught:
        pipeline._declared_binary([_instance(str(copy / "a.o"))], "ghost.o", copy, "original")
    (problem,) = caught.value.problems
    assert problem.check is Check.INPUT and problem.who == "agent"
    assert problem.where == "run.json:/binary"
    assert "ghost.o" in problem.what and problem.measured["build"] == "original"


def test_profile_honours_run_json_binary_and_stops_when_it_names_nothing(call):  # noqa: F811
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"binary": "no-such-binary.o"}))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.AGENT_CAN_FIX
    feedback = json.loads((out / "feedback.json").read_text())
    assert any(p["where"] == "run.json:/binary" for p in feedback["problems"])


# --- P0.5: one (PID, device) rule, and one async causality rule ----------------

_KERNEL_ROWS = np.dtype(
    [("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")]
)


def _two_device_capture() -> CaptureData:
    rows = np.array(
        [(42, 0, i * 1000, i * 1000 + 300, 0) for i in range(pipeline.TIMED)]
        + [(42, 1, 500_000 + i * 1000, 500_000 + i * 1000 + 900, 0) for i in range(pipeline.TIMED)],
        dtype=_KERNEL_ROWS,
    )
    return CaptureData("trace", None, rows, ("k",), ("k",), None)


def test_launch_attribution_shares_one_pid_device_rule():
    data = _two_device_capture()
    assert capture.process_durations(data, "k", 42, device=0).tolist() == [300] * pipeline.TIMED
    assert capture.process_durations(data, "k", 42, device=1).tolist() == [900] * pipeline.TIMED
    assert capture.process_durations(data, "k", 42).tolist() == []
    assert capture.profiled_windows(data, "k", 42, device=0)[0] == (0, 300)
    assert capture.profiled_windows(data, "k", 42) == []


def test_with_kernel_times_does_not_mix_another_devices_launches(tmp_path):
    probe = PROBE
    processes = {
        "0": checks.Process(tmp_path / "p0", {"pid": 42, "device": {"ordinal": 0}}),
    }
    out, problems = pipeline._with_kernel_times(
        [(processes, _two_device_capture())], ("k",), probe, run_names=("run1-orig",)
    )
    assert problems == []
    assert out[0][0]["0"].kernel_ns.tolist() == [300] * pipeline.TIMED


def test_with_kernel_times_refuses_attribution_when_the_device_is_unknown(tmp_path):
    processes = {"0": checks.Process(tmp_path / "p0", {"pid": 42})}
    out, problems = pipeline._with_kernel_times(
        [(processes, _two_device_capture())], ("k",), PROBE, run_names=("run1-orig",)
    )
    assert problems and out[0][0]["0"].kernel_ns is None


def _cross_warp_timeline(wait_end_ns: float):
    """One issue on warp 0, one wait on warp 1 of the same CTA, slot 0."""
    issue = np.zeros(1, decode.ISSUE)
    issue[0] = (0, 1000.0, 0)
    wait = np.zeros(1, decode.SPAN)
    wait[0] = (1, 1010.0, wait_end_ns, 0, -1)
    base = decode.timeline_of(two_warps(), 2, PLAN)
    spans = {k: v for k, v in base.spans.items() if "/wait/" not in k}
    spans["/async/0/wait/0"] = wait
    return dc_replace(base, issues={"/async/0": issue}, spans=spans)


@pytest.mark.parametrize(
    ("wait_end", "causal"), [(968.0, True), (936.0, True), (935.0, False), (2000.0, True)]
)
def test_cross_warp_async_causality_is_one_rule_for_summary_and_figure(wait_end, causal):
    assert bool(model.async_pair_causal(1000.0, 1010.0, wait_end, False)) is causal
    tl = _cross_warp_timeline(wait_end)
    stats, _ = decode._reconstructed_depth_stats(
        tl.spans["/async/0/wait/0"], tl.issues["/async/0"], 2, 400.0, "consumer"
    )
    analysis = figure_analysis(tl)
    assert (stats is not None) is causal
    assert (0 in analysis.valid_xwarp_ctas.get("/async/0", frozenset())) is causal
    assert (0 in analysis.invalid_any_ctas) is not causal


def figure_analysis(tl):
    from weaveprof.engine.export import figure

    return figure._analyze_async_ops(tl, PROBE, {0})


def test_same_warp_async_causality_stays_strict():
    assert model.async_pair_causal(1000.0, 999.0, 2000.0, True) is False
    assert model.async_pair_causal(1000.0, 1000.0, 1000.0, True) is False
    assert model.async_pair_causal(1000.0, 1000.0, 1001.0, True) is True
    same = np.array([True, False])
    got = model.async_pair_causal(
        np.array([1000.0, 1000.0]), np.array([999.0, 1010.0]), np.array([2000.0, 968.0]), same
    )
    assert got.tolist() == [False, True]


# --- P0.6: the bundled skill says what the engine does -------------------------


def test_the_skill_seal_reference_matches_the_engines_keyless_pass():
    from weaveprof.integrations import install

    text = (install.SKILL_SOURCE / "references" / "seal.md").read_text(encoding="utf-8")
    assert "Every passing" not in text
    assert "code == 0" in text and "notice" in text
    skill = (install.SKILL_SOURCE / "SKILL.md").read_text(encoding="utf-8")
    assert "both original runs" in skill and ">=65% of warp lifetime" in skill


# --- Astra re-audit P0-A: storage width is not numeric parsability -------------


@pytest.mark.parametrize(
    ("dtype", "whole", "cut"),
    [
        ("torch.bfloat16", 8, 4),
        ("bfloat16", 8, 4),
        ("bf16", 8, 4),
        ("torch.float8_e4m3fn", 4, 2),
        ("float8_e5m2", 4, 2),
        ("fp8_e4m3", 4, 2),
        ("complex64", 32, 8),
        ("torch.complex64", 32, 8),
        ("complex128", 64, 16),
    ],
)
def test_a_wrong_declared_length_is_still_caught_by_the_storage_width(tmp_path, dtype, whole, cut):
    """BF16[4] is 8 bytes, FP8[4] is 4, complex64[4] is 32: a helper declaring the truncated
    length (or nothing at all) must not turn two identically truncated runs into a pass."""
    ok, rec_ok = _truncated_evidence(tmp_path / "ok", b"\x02" * whole, whole, dtype=dtype)
    answer = output_with_recorded(ok, rec_ok, recorded_call=4)
    assert answer.passed and answer.summary["recorded_call_verified"] is True
    for declared in (cut, None):
        bad, rec_bad = _truncated_evidence(
            tmp_path / f"cut-{declared}", b"\x02" * cut, declared, dtype=dtype
        )
        result = output_with_recorded(bad, rec_bad, recorded_call=4)
        assert not result.passed, (dtype, declared)
        assert result.summary["recorded_call_verified"] is False
        size = result.problems[0].measured["size_mismatch"]
        assert size["bytes_actual"] == cut and size["bytes_expected"] == whole


def test_a_width_nobody_can_derive_and_no_declared_length_refuses_verification(tmp_path):
    """Nothing to cross-check means nothing verified: equality of two unknown-length files
    is not evidence that either is whole."""
    evidence, recorded = _truncated_evidence(tmp_path, b"\x03" * 4, None, dtype="opaque_t")
    result = output_with_recorded(evidence, recorded, recorded_call=4)
    assert not result.passed and result.summary["recorded_call_verified"] is False
    size = result.problems[0].measured["size_mismatch"]
    assert size["bytes_expected"] is None and size["bytes_declared"] is None


# --- Astra re-audit P0-B: the byte cache never carries another call's metadata --


def test_load_once_caches_only_the_bytes_and_keeps_every_calls_declaration(tmp_path, monkeypatch):
    path = tmp_path / "C.4.bin"
    path.write_bytes(b"\x01" * 16)
    reads: list[Path] = []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: (reads.append(self), real(self))[1])
    seen: dict[Path, bytes] = {}
    first = _load_once(_Saved(path, "<f4", (4,), 16), seen)
    second = _load_once(_Saved(path, "<f4", (4,), 32), seen)
    assert len(reads) == 1  # the single-read optimisation survives
    assert seen == {path: b"\x01" * 16}
    assert (first.nbytes, second.nbytes) == (16, 32)
    assert _size_mismatch(first) is None and _size_mismatch(second) is not None


def test_two_calls_sharing_one_output_file_are_refused_not_merged(tmp_path):
    """call 4 (C.4.bin, bytes=16) + call 5 (C.4.bin, bytes=32) over a 16-byte file:
    one file cannot hold two outputs, and neither rejected entry is accepted as verified."""
    evidence, recorded = _truncated_evidence(tmp_path, b"\x01" * 16, 16)
    run3 = evidence.instrumented[0]["0"]
    outputs = {
        "4": {"C": {"file": "C.4.bin", "dtype": "<f4", "shape": [4], "bytes": 16}},
        "5": {"C": {"file": "C.4.bin", "dtype": "<f4", "shape": [4], "bytes": 32}},
    }
    shared = checks.Process(run3.directory, {**run3.result, "outputs": outputs})
    evidence = dc_replace(evidence, instrumented=({"0": shared}, evidence.instrumented[1]))
    result = output_with_recorded(evidence, recorded, recorded_call=4)
    assert not result.passed and result.summary["recorded_call_verified"] is False
    assert any("one file cannot hold two saved outputs" in p.what for p in result.problems)
    assert all(p.check is Check.OUTPUT and p.who == "user" for p in result.problems)


# --- Astra re-audit P0-C: a declared device is never handed another device's work ---


def _other_device_capture() -> CaptureData:
    """PID 42 runs other_kernel on device 0 and the profiled kernel only on device 1."""
    rows = np.array(
        [(42, 0, i * 1000, i * 1000 + 300, 1) for i in range(pipeline.TIMED)]
        + [(42, 1, 500_000 + i * 1000, 500_000 + i * 1000 + 900, 0) for i in range(pipeline.TIMED)],
        dtype=_KERNEL_ROWS,
    )
    return CaptureData("trace", None, rows, ("k", "other"), ("k", "other"), None)


def test_a_single_candidate_device_is_still_filtered_by_the_declared_device(tmp_path):
    data = _other_device_capture()
    assert capture.process_durations(data, "k", 42, device=0).tolist() == []
    assert capture.profiled_windows(data, "k", 42, device=0) == []
    processes = {"0": checks.Process(tmp_path / "p0", {"pid": 42, "device": {"ordinal": 0}})}
    out, problems = pipeline._with_kernel_times(
        [(processes, data)], ("k",), PROBE, run_names=("run1-orig",)
    )
    assert problems and out[0][0]["0"].kernel_ns is None
    assert "0 matched" in problems[0].what or "0 traced kernels" in problems[0].what


def test_one_pid_on_two_devices_keeps_each_gpus_own_durations(tmp_path):
    processes = {
        "0": checks.Process(tmp_path / "p0", {"pid": 42, "device": {"ordinal": 0}}),
        "1": checks.Process(tmp_path / "p1", {"pid": 42, "device": {"ordinal": 1}}),
    }
    out, problems = pipeline._with_kernel_times(
        [(processes, _two_device_capture())], ("k",), PROBE, run_names=("run1-orig",)
    )
    assert problems == []
    assert out[0][0]["0"].kernel_ns.tolist() == [300] * pipeline.TIMED
    assert out[0][0]["1"].kernel_ns.tolist() == [900] * pipeline.TIMED


# --- Astra re-audit P1-A: `binary` names one file, not a suffix ------------------


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_a_blank_binary_declaration_is_refused_by_the_schema(tmp_path, blank):
    (tmp_path / "run.json").write_text(json.dumps({"binary": blank}))
    with pytest.raises(Rejected):
        run_format.load(tmp_path)


def test_a_declared_relative_path_is_matched_whole_not_by_suffix(tmp_path):
    copy = tmp_path / "inst"
    wrong = _instance(str(copy / "extra" / "build" / "k.so"))
    right = _instance(str(copy / "build" / "k.so"))
    assert pipeline._declared_binary([wrong, right], "build/k.so", copy, "instrumented") == [right]
    with pytest.raises(Rejected):
        pipeline._declared_binary([wrong], "build/k.so", copy, "instrumented")


# --- Astra re-audit P1-B: async causality stays in raw ns across boundary ------


def _boundary_timeline():
    """Warp 0 issues at 4001 ns; warp 1 waits [3917, 3937] ns in the same CTA."""
    return decode.timeline_of(
        make(
            {
                0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 5000, "sm": 0,
                    "records": [(4001, ISSUE, 0)]},
                1: {"t0": 0, "c0": 0, "rate": 1.0, "end": 5000, "sm": 0,
                    "records": [(3917, WAIT, 0), (3937, WAIT_, 0)]},
            },
            2,
        ),
        2,
        PLAN,
    )


def test_async_causality_at_the_64ns_boundary_agrees_between_decode_and_figure():
    """3937 + 64 == 4001 exactly: converting to µs first loses the boundary in float."""
    tl = _boundary_timeline()
    assert tl.issues["/async/0"]["time"].tolist() == [4001.0]
    wait = tl.spans["/async/0/wait/0"]
    assert (float(wait["start"][0]), float(wait["end"][0])) == (3917.0, 3937.0)
    assert model.async_pair_causal(4001.0, 3917.0, 3937.0, False) is True
    summary = decode.summarize(tl, PLAN, PROBE, None)
    consumer = summary["async"][0]["consumers"][0]
    assert consumer["unpaired"] == 0 and consumer["in_flight"] is not None
    analysis = figure_analysis(tl)
    assert 0 in analysis.valid_xwarp_ctas.get("/async/0", frozenset())
    assert 0 not in analysis.invalid_any_ctas


# --- Astra re-audit P1-C: Panel A's drawable filters gate overview.png -------


@pytest.mark.parametrize(
    ("column", "value"), [("sm_clock_mhz", 1500.0), ("link_tx_pct", 0.1)]
)
def test_panel_a_with_only_an_undrawable_curve_refuses_overview_png(
    tmp_path, monkeypatch, column, value
):
    """An aligned array is not a curve: clock-only or near-zero link samples leave Panel A
    empty, so the figure must be refused with the old picture removed."""
    from weaveprof.engine.export import Selection, figure
    from weaveprof.engine.formats import probe as probe_format

    platform = platforms.load("h20")
    hardware = np.zeros(3, dtype=[("time", "<i8"), (column, "<f8")])
    hardware["time"] = [0, 1_000, 2_000]
    hardware[column] = value
    assert figure._prepare_hardware_curves(hardware, platform.curves) == []
    assert figure.has_panel_a_curves(hardware, platform) is False
    drawable = np.zeros(3, dtype=[("time", "<i8"), ("sm_active_pct", "<f8")])
    drawable["time"] = [0, 1_000, 2_000]
    drawable["sm_active_pct"] = 8.0
    assert figure.has_panel_a_curves(drawable, platform) is True

    probe = probe_format.ProbeSpec.model_validate(
        {
            "kernel": "k",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [{"name": "work", "file": "k.cu", "lines": [1, 2]}],
        }
    )
    artifacts = tmp_path / "art"
    artifacts.mkdir()
    stale = artifacts / "overview.png"
    stale.write_bytes(b"an earlier call's picture")

    def never_write(*args, **kwargs):
        raise AssertionError("figure.write must not draw an empty Panel A")

    monkeypatch.setattr(pipeline.figure, "write", never_write)
    one = pipeline._Call(
        tmp_path / "src", tmp_path / "in", HardwareMode.DIRECT, artifacts, tmp_path / "work"
    )
    problem = one._draw(
        [], probe, None, Selection(None, None), platform,
        {"0": (hardware, {"available": True})}, chosen_gpu="0",
    )
    assert problem is not None and problem.who == "user"
    assert "no aligned curve" in problem.what
    assert not stale.exists()
    assert any("overview.png was not drawn" in notice for notice in one.notices)


# --- Astra re-audit P1-D: Panel C warp truth on one CTA, many waves, and 2 concurrents ---


def _cta_timeline(ctas):
    """`ctas`: `(t0_ns, duration_ns, sm, warps)`; all CTAs share one warps-per-CTA."""
    wpc = ctas[0][3]
    segments = {}
    count = 0
    for t0, duration, sm, warps in ctas:
        for _w in range(warps):
            segments[count] = {
                "t0": t0, "c0": 0, "rate": 1.0, "end": duration, "sm": sm,
                "records": [(0, 1, 0), (duration, 2 | 0x8000_0000, 0)],
            }
            count += 1
    return decode.timeline_of(make(segments, count, size_log2=6), wpc, PLAN)


def test_panel_c_unfolds_all_32_warps_of_a_single_cta():
    """One CTA is never a concurrency summary: all 32 real warps must be drawn."""
    tl = _cta_timeline([(0, 1_000, 0, 32)])
    panel = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=1)[1]
    assert panel.folded is False and panel.folded_mode == ""
    assert panel.panel_cta is None and panel.cta_count == 1
    assert len(panel.rows) == 32
    assert panel.rows[0].startswith("W00") and panel.rows[-1].startswith("W31")
    assert "CTA 0 — 32 warps" in panel.title
    assert "concurrent CTAs" not in panel.title and "Lane " not in panel.title


def test_panel_c_thirty_serial_one_warp_ctas_draw_all_on_one_warp_row():
    """Serial waves share the real warp row in time: all 30 CTAs are drawn across the
    full window, never hidden behind one representative and never packed/aliased."""
    tl = _cta_timeline([(i * 1_000, 1_000, 0, 1) for i in range(30)])
    panel = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=1)[1]
    assert panel.folded is False and panel.panel_cta is None
    assert panel.cta_count == 30
    assert len(panel.rows) == 1 and panel.rows[0].startswith("W00")
    assert "CTA 1+" not in panel.rows[0] and "Lane " not in panel.title
    assert "(C) SM 0 — 30 CTAs, 1 warp" in panel.title
    assert "not drawn" not in panel.x_label
    bars = panel.bars[panel.bars["kind"] >= 0]
    assert len(bars) == 30
    assert float(bars["start"].min()) == 0.0
    assert float(bars["end"].max()) == 30.0


def test_panel_c_two_true_concurrent_ctas_still_fold_one_summary_row_each():
    """per_cta_summary requires at least two genuinely concurrent CTAs."""
    tl = _cta_timeline([(0, 1_000, 0, 16), (0, 1_000, 0, 16)])
    panel = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=1)[1]
    assert panel.folded is True and panel.folded_mode == "per_cta"
    assert panel.rows == ("CTA 0", "CTA 1")
    assert "2 concurrent CTAs" in panel.title


# --- Astra round-3 P1: a CTA spanning the representative chain must never blank Panel C ---


def test_astra_spanning_cta_keeps_full_core_activity_above_the_serial_chain(tmp_path):
    """Astra's counterexample: one physical core runs A=[0,1000), B=[1,80), C=[81,160) with
    16 warps each (places=2, places*16=32>24, 3 CTAs>places). The representative is B, whose
    place chain is {B,C}; the long A spans B and C and can never be gap-filled into the warp
    rows. A top full-core activity union row must carry A's [160,1000) tail so Panel C shows no
    84% blank, the metadata honestly accounts the omitted busy time, no "full-duration" promise
    is made, and Panel D still magnifies exactly B."""
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig
    import matplotlib.image as mpimg

    tl = _cta_timeline([(0, 1_000_000, 0, 16), (1_000, 79_000, 0, 16), (81_000, 79_000, 0, 16)])
    panels = figure.layout(tl, PROBE, Selection((0,), (1,)), sm_count=1, zoom_window=(1.0, 80.0))
    pc, pd = panels[1], panels[2]
    assert pc.folded is False and pc.panel_cta == 1 and pc.cta_count == 2
    assert len(pc.rows) == 16 and all(lbl.startswith(f"W{w:02d}") for w, lbl in enumerate(pc.rows))

    # The top union row covers the whole core life [0,1000) with no interior hole.
    assert pc.core_activity
    assert float(pc.core_activity[0][0]) == 0.0 and float(pc.core_activity[-1][1]) == 1000.0
    assert pc.core_activity[-1][1] - pc.core_activity[0][0] == pytest.approx(pc.core_busy_us)
    for (_s0, e0, _k0), (s1, _e1, _k1) in zip(pc.core_activity, pc.core_activity[1:], strict=False):
        assert s1 <= e0 + 1e-9

    meta = figure._build_figure_metadata(panels, Selection((0,), (1,)))
    mc = meta["panel_c"]
    assert mc["scope"] == "serial_chain_on_sm"
    assert mc["core_busy_us"] == 1000.0
    assert mc["displayed_chain_busy_us"] == 158.0  # B 79 + C 79
    assert mc["omitted_busy_us"] == pytest.approx(842.0) and mc["omitted_busy_us"] > 0.0
    assert mc["displayed_cta_ids"] == [1, 2] and mc["total_cta_count"] == 3

    # No false "full-duration" promise while core busy time is omitted from the warp rows.
    assert "full-duration" not in pc.x_label and "full-duration" not in pc.title
    assert "top row shows full-core activity" in pc.x_label
    assert "dominant stage" in pc.x_label and "instantaneous phase" in pc.x_label
    # Panel D still focuses exactly the representative CTA B.
    assert pd.zoom_cta == 1 and pd.cta_count == 1 and len(pd.rows) == 16

    # Exported-PNG proof: the top core-activity row paints across the full window width.
    box: dict[str, Any] = {}
    orig_savefig = mpl_fig.Figure.savefig

    def _hook(self_fig: Any, *args: Any, **kwargs: Any) -> Any:
        for ax in self_fig.axes:
            if (ax.get_title() or "").startswith("(C)"):
                bb = ax.get_window_extent()
                box["x0"] = int(round(bb.x0))
                box["x1"] = int(round(bb.x1))
                px = ax.transData.transform((0.0, -1.25))  # core union row centre
                box["core_y"] = int(round(self_fig.bbox.height - px[1]))
                box["labels"] = [t.get_text() for t in ax.get_yticklabels()]
        return orig_savefig(self_fig, *args, **kwargs)

    out = tmp_path / "astra_span.png"
    mpl_fig.Figure.savefig = _hook  # type: ignore[method-assign]
    try:
        figure._draw(panels, tl, PROBE, None, out)
    finally:
        mpl_fig.Figure.savefig = orig_savefig  # type: ignore[method-assign]
    assert box["labels"][0] == "Core activity (3 CTAs) — dominant stage per busy stretch"
    img = (mpimg.imread(out)[:, :, :3] * 255.0).round().astype(np.uint8)
    cy = box["core_y"]
    band = img[cy - 3 : cy + 4, box["x0"] + 6 : box["x1"] - 6]
    painted_frac = float((band.astype(int).sum(axis=2) < 720).any(axis=0).mean())
    assert painted_frac > 0.95, f"core activity row left a blank tail ({painted_frac:.2f} painted)"


# --- Astra round-4 P1: _core_activity sweeps once, never rescans every segment per stretch ---


def test_core_activity_sweep_matches_the_exact_union_dominant_on_random_ctas():
    """The monotone-pointer sweep must reproduce the exact union and every stretch's dominant
    innermost stage against a brute-force O(U*E) reference built from the construction itself,
    including a busy stretch no probe ever observed (neutral kind -1)."""
    rng = np.random.default_rng(20261219)
    n = 4
    specs = [(int(rng.integers(0, 40_000)), int(rng.integers(2_000, 12_000))) for _ in range(24)]
    shift = min(t0 for t0, _dur in specs)  # decode anchors time at the earliest entry
    specs = [(t0 - shift, dur) for t0, dur in specs]
    specs.append((200_000, 5_000))  # a lone unprobed CTA: busy, but no observed stage
    segs: dict[int, Any] = {}
    ctas = []
    inner_ref: list[tuple[float, float, int]] = []
    count = 0
    for cta, (t0, dur) in enumerate(specs):
        cut = int(rng.integers(1, dur)) if cta < 24 else 0
        for _w in range(n):
            recs = [(0, A, 0), (cut, A_, 0), (cut, B, 0), (dur, B_, 0)] if cta < 24 else []
            segs[count] = {"t0": t0, "c0": 0, "rate": 1.0, "end": dur, "sm": 0, "records": recs}
            count += 1
            if cta < 24:
                inner_ref.append((t0 / 1e3, (t0 + cut) / 1e3, 0))
                inner_ref.append(((t0 + cut) / 1e3, (t0 + dur) / 1e3, 1))
        ctas.append((cta, 0, float(t0), float(t0 + dur)))
    tl = decode.timeline_of(make(segs, count, size_log2=6), n, PLAN)
    on_sm = np.array(ctas, dtype=CTA)
    activity, busy = figure._core_activity(tl, PROBE, on_sm, n)

    union_ref: list[tuple[float, float]] = []
    for s, e in sorted((s / 1e3, e / 1e3) for _, _, s, e in ctas):  # ns -> µs, as the renderer
        if union_ref and s <= union_ref[-1][1]:
            union_ref[-1] = (union_ref[-1][0], max(union_ref[-1][1], e))
        else:
            union_ref.append((s, e))
    expected = []
    for s, e in union_ref:
        acc: dict[int, float] = {}
        for a, b, k in inner_ref:
            cs, ce = max(s, a), min(e, b)
            if ce > cs:
                acc[k] = acc.get(k, 0.0) + (ce - cs)
        expected.append((s, e, min(acc, key=lambda k: (-acc[k], k)) if acc else -1))
    assert activity == tuple(expected)
    assert any(k == -1 for _, _, k in activity)  # the unprobed stretch stays neutral busy
    assert busy == pytest.approx(sum(e - s for s, e in union_ref))


def test_core_activity_500_batch_separated_ctas_stays_linear_and_exact():
    """M=500 batch-separated CTAs (250 disjoint busy stretches x 2 concurrent CTAs x 16 warps,
    two stages per warp): the sweep must finish well under 0.5 s — the old O(U*E) loop rescanned
    all 16,000 inner segments for each of the 250 stretches — and still return the exact union
    with each stretch's analytically known dominant stage."""
    n = 16
    batches = 250
    segs: dict[int, Any] = {}
    ctas = []
    count = 0
    for i in range(batches):
        t0 = i * 1_000_000  # 1 ms between batches: 250 disjoint union stretches
        for place, a_ns in enumerate((60_000, 30_000)):
            for _w in range(n):
                segs[count] = {
                    "t0": t0, "c0": 0, "rate": 1.0, "end": 100_000, "sm": 0,
                    "records": [(0, A, 0), (a_ns, A_, 0), (a_ns, B, 0), (100_000, B_, 0)],
                }
                count += 1
            ctas.append((2 * i + place, 0, float(t0), float(t0 + 100_000)))
    tl = decode.timeline_of(make(segs, count, size_log2=6), n, PLAN)
    on_sm = np.array(ctas, dtype=CTA)
    t_start = time.perf_counter()
    activity, busy = figure._core_activity(tl, PROBE, on_sm, n)
    elapsed = time.perf_counter() - t_start
    assert elapsed < 0.5, f"_core_activity took {elapsed:.3f}s on 500 batch-separated CTAs"
    # Each stretch merges both concurrent CTAs: stage 0 owns 16*(60+30) µs of self-time,
    # stage 1 owns 16*(40+70) µs, so stage 1 dominates every stretch exactly.
    expected = tuple((float(i * 1_000), float(i * 1_000 + 100), 1) for i in range(batches))
    assert activity == expected
    assert busy == pytest.approx(batches * 100.0)


# --- Astra final P0-B: one physical file is one output, whatever it is called ----


def test_hardlinked_outputs_of_two_calls_are_one_file_not_two_evidences(tmp_path):
    """call 4 (C.4.bin) and call 5 (C.5.bin) hardlinked to one inode: same dtype, shape,
    bytes and content, yet the second call overwrote the first call's only evidence."""
    evidence, recorded = _truncated_evidence(tmp_path, b"\x01" * 16, 16)
    assert output_with_recorded(evidence, recorded, recorded_call=4).passed  # two real files
    run3 = evidence.instrumented[0]["0"]
    fourth, fifth = run3.directory / "C.4.bin", run3.directory / "C.5.bin"
    fifth.unlink()
    os.link(fourth, fifth)
    assert fifth.stat().st_ino == fourth.stat().st_ino
    result = output_with_recorded(evidence, recorded, recorded_call=4)
    assert not result.passed and result.summary["recorded_call_verified"] is False
    (hit,) = [p for p in result.problems if "one file cannot hold two saved outputs" in p.what]
    assert hit.measured["call"] == 5 and hit.measured["first_call"] == 4
    assert hit.measured["file"] == "C.5.bin" and hit.measured["first_file"] == "C.4.bin"
    assert hit.measured["inode"] == fourth.stat().st_ino


@pytest.mark.parametrize("kind", ["symlink", "escape"])
def test_a_symlinked_or_escaping_output_is_refused_by_the_output_gate(tmp_path, kind):
    evidence, recorded = _truncated_evidence(tmp_path, b"\x01" * 16, 16)
    run3 = evidence.instrumented[0]["0"]
    if kind == "symlink":
        fifth = run3.directory / "C.5.bin"
        fifth.unlink()
        fifth.symlink_to(run3.directory / "C.4.bin")
        why = "symbolic link"
    else:
        (tmp_path / "escaped.bin").write_bytes(b"\x01" * 16)
        outputs = {**run3.result["outputs"]}
        outputs["5"] = {"C": {**outputs["5"]["C"], "file": "../escaped.bin"}}
        run3 = checks.Process(run3.directory, {**run3.result, "outputs": outputs})
        evidence = dc_replace(evidence, instrumented=({"0": run3}, evidence.instrumented[1]))
        why = "outside the process directory"
    result = output_with_recorded(evidence, recorded, recorded_call=4)
    assert not result.passed and result.summary["recorded_call_verified"] is False
    assert any(why in p.what for p in result.problems)
    assert all(p.check is Check.OUTPUT and p.who == "user" for p in result.problems)


# --- Astra final P0-C: one (pid, device) belongs to one GPU ----------------------


def _crossed_hardware() -> HardwareData:
    """Collector indices crossed against the helper's ordinals: hw 0 is GPU "1", hw 1 GPU "0"."""
    return HardwareData(
        "hw", 1_000_000, {0: None, 1: None}, {0: "GPU-AAAA-0000", 1: "GPU-BBBB-1111"}, ()
    )


def _crossed_processes(tmp_path):
    """One PID 42 driving two GPUs: GPU "0" candidates [0, 1], GPU "1" candidates [1, 0]."""
    return {
        "0": checks.Process(
            tmp_path / "p0", {"pid": 42, "device": {"ordinal": 0, "uuid": "BBBB-1111"}}
        ),
        "1": checks.Process(
            tmp_path / "p1", {"pid": 42, "device": {"ordinal": 1, "uuid": "AAAA-0000"}}
        ),
    }


def test_two_gpus_sharing_one_pid_never_both_claim_the_same_trace_device(tmp_path):
    """Only device 1 holds the profiled symbol, and both GPUs' fallbacks reach it: the
    conflict is refused, so neither GPU reads device 1's launches as its own."""
    data = dc_replace(_other_device_capture(), hardware=_crossed_hardware())
    processes = _crossed_processes(tmp_path)

    def live(gpu: str, device: int | None) -> bool:
        return len(capture.process_durations(data, "k", 42, device=device)) > 0

    assert live("0", 1) and live("1", 1) and not live("0", 0)
    attribution = pipeline._device_attribution({"0": 42, "1": 42}, {"0": [0, 1], "1": [1, 0]}, live)
    assert attribution == {"0": [], "1": []}
    out, problems = pipeline._with_kernel_times(
        [(processes, data)], ("k",), PROBE, run_names=("run1-orig",)
    )
    assert problems
    assert out[0][0]["0"].kernel_ns is None and out[0][0]["1"].kernel_ns is None


@pytest.mark.parametrize("count", [1, 2, 3])
def test_single_marked_call_requires_the_recorded_number_of_launches(count):
    base = [(2000, 4000), (12000, 14000)]
    windows = {1: base[1:], 2: base, 3: [(500, 1500), *base]}[count]
    rows = np.array([(42, 0, start, end, 0) for start, end in windows], dtype=_KERNEL_ROWS)
    data = CaptureData("trace", None, rows, ("k",), ("k",), None)
    timeline = SimpleNamespace(warps=np.array([(2,)], dtype=[("launches", "i8")]))
    for i, expected in enumerate(base):
        probe = SimpleNamespace(launch=i)
        win = pipeline._recorded_window(data, "k", 42, probe, timeline, 1, 0, 0)
        assert win == (expected if count == 2 else None)
    # Legacy timelines without launch counters can still select a non-overlapping ordinal.
    assert pipeline._recorded_window(
        data, "k", 42, SimpleNamespace(launch=0), None, 1, 0, 0
    ) == windows[0]


def test_concurrent_windows_cannot_be_attributed_by_start_order_alone():
    rows = np.array([(42, 0, 0, 300, 0), (42, 0, 200, 500, 0)], dtype=_KERNEL_ROWS)
    data = CaptureData("trace", None, rows, ("k",), ("k",), None)
    for i in (0, 1):
        assert pipeline._recorded_window(
            data, "k", 42, SimpleNamespace(launch=i), None, 1, 0, 0
        ) is None


def test_coincident_dispatches_are_distinguished_only_by_a_proven_device():
    ids = np.array([(42, 0, 100, 400, 7, 8), (42, 1, 100, 400, 9, 10)], dtype=[
        ("pid", "i8"), ("device", "i8"), ("start", "i8"), ("end", "i8"),
        ("dispatch_id", "i8"), ("correlation_id", "i8"),
    ])
    data = SimpleNamespace(dispatch_ids=ids)
    assert pipeline._dispatch_identity(data, 42, (100, 400), device=0) == (7, 8)
    assert pipeline._dispatch_identity(data, 42, (100, 400), device=1) == (9, 10)
    assert pipeline._dispatch_identity(data, 42, (100, 400), device=2) is None
    assert pipeline._dispatch_identity(data, 42, (100, 400)) is None
    data.dispatch_ids = ids[["pid", "start", "end", "dispatch_id", "correlation_id"]]
    assert pipeline._dispatch_identity(data, 42, (100, 400), device=1) is None


def test_window_assessment_requires_one_exact_match():
    rows = [(42, 1, 2, None), (8, 3, 4, None)]
    hw = SimpleNamespace(metadata={"window_quality": {0: rows}})
    assert pipeline._window_quality_error(hw, 0, 42, (1, 2)) is None
    assert "got 0" in pipeline._window_quality_error(hw, 0, 42, (3, 4))
    rows.append(rows[0])
    assert "got 2" in pipeline._window_quality_error(hw, 0, 42, (1, 2))


def test_recorded_windows_refuse_a_device_two_gpus_would_share(tmp_path):
    data = dc_replace(_other_device_capture(), hardware=_crossed_hardware())
    processes = _crossed_processes(tmp_path)
    timelines = {"0": None, "1": None}
    assert pipeline._resolve_recorded_windows((processes, data), "k", timelines, PROBE) == {}


def test_two_gpus_sharing_one_pid_keep_disjoint_devices_when_both_really_ran(tmp_path):
    data = dc_replace(_two_device_capture(), hardware=_crossed_hardware())
    processes = _crossed_processes(tmp_path)
    out, problems = pipeline._with_kernel_times(
        [(processes, data)], ("k",), PROBE, run_names=("run1-orig",)
    )
    assert problems == []
    assert out[0][0]["0"].kernel_ns.tolist() == [300] * pipeline.TIMED
    assert out[0][0]["1"].kernel_ns.tolist() == [900] * pipeline.TIMED
    wins = pipeline._resolve_recorded_windows(
        (processes, data), "k", {"0": None, "1": None}, PROBE
    )
    assert wins == {"0": (0, 300), "1": (500_000, 500_900)}


def test_a_shared_pid_reports_gpu_labels_without_colliding_with_pid_zero(tmp_path):
    rows = np.array([(42, 0, i * 1000, i * 1000 + 300, 1) for i in range(3)], dtype=_KERNEL_ROWS)
    data = CaptureData("trace", None, rows, ("k", "other"), ("k", "other"), None)
    processes = {
        "0": checks.Process(tmp_path / "p0", {"pid": 42, "device": {"ordinal": 0}}),
        "1": checks.Process(tmp_path / "p1", {"pid": 42, "device": {"ordinal": 1}}),
    }
    out, problems = pipeline._with_kernel_times(
        [(processes, data)], ("k",), PROBE, run_names=("run1-orig",)
    )
    assert out[0][0]["0"].kernel_ns is None and out[0][0]["1"].kernel_ns is None
    assert len(problems) == 2
    by_gpu = {p.measured["gpu"]: p for p in problems}
    assert set(by_gpu) == {"0", "1"}
    for gpu, problem in sorted(by_gpu.items()):
        assert "pid" not in problem.measured
        assert problem.what.startswith(f"GPU {gpu} ")
        assert problem.measured["origin"] == "symbol_mismatch"
        assert problem.measured["diagnostics"]["total_kernels"] == 3
        assert problem.measured["diagnostics"]["matched_kernels"] == 0


def test_launch_counts_keep_gpu_labels_and_pids_in_separate_key_namespaces():
    diag = {
        0: {"seen_in_trace": True, "total_kernels": 999, "matched_kernels": 0},
        "0": {"seen_in_trace": True, "total_kernels": 5, "matched_kernels": 0},
        42: {"seen_in_trace": False, "total_kernels": 0, "matched_kernels": 0},
    }
    n, problems = checks.launches_per_call({"0": 0, 42: 0}, 16, None, diagnostics=diag)
    assert n is None and len(problems) == 2
    pid_problem, gpu_problem = problems  # PIDs sort before GPU labels, deterministically
    assert pid_problem.measured["pid"] == 42 and "gpu" not in pid_problem.measured
    assert pid_problem.measured["origin"] == "capture_missing"
    assert gpu_problem.measured["gpu"] == "0" and "pid" not in gpu_problem.measured
    assert gpu_problem.measured["origin"] == "symbol_mismatch"
    assert gpu_problem.measured["diagnostics"]["total_kernels"] == 5  # never PID 0's 999
    assert gpu_problem.what.startswith("GPU 0 ")
    assert checks.launches_per_call({"0": 16, 42: 16}, 16, None) == (1, [])


# --- Astra final P1-A: `binary` names one file, not a normalised suffix ----------


@pytest.mark.parametrize(
    ("declared", "matches", "misses"),
    [
        ("./k.so", ("k.so",), ("extra/k.so",)),
        ("build/../k.so", ("k.so",), ("extra/k.so",)),
        ("build/k.so", ("build/k.so",), ("extra/build/k.so",)),
        ("k.so", ("k.so", "extra/k.so", "build/k.so", "extra/build/k.so"), ()),
    ],
)
def test_a_declared_binary_path_is_matched_whole_from_the_copy_root(
    tmp_path, declared, matches, misses
):
    copy = tmp_path / "inst"
    files = {rel: copy / rel for rel in ("k.so", "extra/k.so", "build/k.so", "extra/build/k.so")}
    for rel in matches:
        assert pipeline._binary_matches(files[rel], declared, copy), (declared, rel)
    for rel in misses:
        assert not pipeline._binary_matches(files[rel], declared, copy), (declared, rel)
    kept = pipeline._declared_binary(
        [_instance(str(files[rel])) for rel in files], declared, copy, "instrumented"
    )
    assert [i.file for i in kept] == [files[rel] for rel in matches]


def test_a_declared_binary_never_climbs_out_of_the_copy_and_may_name_the_run_home(tmp_path):
    copy = tmp_path / "inst"
    outside = tmp_path / "k.so"
    assert not pipeline._binary_matches(outside, "../k.so", copy)
    assert not pipeline._binary_matches(outside, "build/../../k.so", copy)
    home = pipeline._home(copy)
    assert pipeline._binary_matches(home / "build" / "k.so", "build/k.so", copy)


# --- Astra final P1-D: two busy stretches have no interior steady state -----------


def test_two_asymmetric_waves_pick_the_true_median_duration_cta():
    """[0,100000), [110000,111000), [110000,112000): two stretches, so the median is taken
    over every CTA — CTA 2 (2000 ns), never the 50x longer CTA 0 of the first stretch."""
    on_sm = np.zeros(3, dtype=[("start", "<f8"), ("end", "<f8"), ("cta", "<i8")])
    on_sm["start"] = [0.0, 110_000.0, 110_000.0]
    on_sm["end"] = [100_000.0, 111_000.0, 112_000.0]
    on_sm["cta"] = [0, 1, 2]
    assert figure._cta_waves(on_sm, [0, 1, 2]) == [[0], [1, 2]]
    assert figure._representative_cta(on_sm, None) == (2, "median-duration CTA")
    # 2 places x 1 warp fit the row budget: every CTA is drawn, no anchor needed.
    assert figure._panel_c_single_cta(on_sm, 2, 1, None) == (None, None)
    # Extreme concurrency (2 places x 32 warps > 24) anchors the chain on the median CTA.
    assert figure._panel_c_single_cta(on_sm, 2, 32, None) == (2, "median-duration CTA")


# --- Astra #3 closeout B1/B2/B3: read guards, global inode identity, concrete devices ---


@pytest.mark.parametrize("kind", ["missing", "directory", "unreadable_orig", "unreadable_inst"])
def test_unusable_or_unreadable_outputs_become_output_problems_and_never_crash(
    tmp_path, monkeypatch, kind
):
    """B1: missing files, directories, and read failures return Check.OUTPUT without raising,
    and files rejected during inspection are never passed to `_load` or `_load_once`."""
    evidence, recorded = _truncated_evidence(tmp_path, b"\x01" * 16, 16)
    run1_c4 = evidence.original[0]["0"].directory / "C.4.bin"
    run3_c4 = evidence.instrumented[0]["0"].directory / "C.4.bin"
    loaded_paths: list[Path] = []
    real_load = checks._output._load
    real_load_once = checks._output._load_once

    def spy_load(saved):
        loaded_paths.append(saved.path)
        if kind == "unreadable_orig" and saved.path == run1_c4:
            raise PermissionError("simulated chmod 000 on run 1 output")
        return real_load(saved)

    def spy_load_once(saved, seen):
        loaded_paths.append(saved.path)
        if kind == "unreadable_inst" and saved.path == run3_c4:
            raise PermissionError("simulated chmod 000 on run 3 output")
        return real_load_once(saved, seen)

    monkeypatch.setattr(checks._output, "_load", spy_load)
    monkeypatch.setattr(checks._output, "_load_once", spy_load_once)

    if kind == "missing":
        run1_c4.unlink()
        expect_text = "cannot be inspected"
    elif kind == "directory":
        run1_c4.unlink()
        run1_c4.mkdir()
        expect_text = "not a regular file"
    else:
        expect_text = "cannot be read (PermissionError:"

    result = output_with_recorded(evidence, recorded, recorded_call=4)
    assert not result.passed and result.summary["recorded_call_verified"] is False
    assert any(expect_text in p.what for p in result.problems)
    assert all(p.check is Check.OUTPUT and p.who == "user" for p in result.problems)
    if kind in ("missing", "directory"):
        assert run1_c4 not in loaded_paths
        assert result.summary["orig_rerun_identical"] is False
    elif kind == "unreadable_orig":
        assert result.summary["orig_rerun_identical"] is False
    else:
        # Once run 3 C.4.bin fails to read, _instrumented_agrees must not retry it.
        assert loaded_paths.count(run3_c4) == 1


def test_rejected_symlink_and_escaped_files_are_never_read(tmp_path, monkeypatch):
    """B1: once inspection flags a symlink or escaping path, its bytes are never read."""
    evidence, recorded = _truncated_evidence(tmp_path, b"\x01" * 16, 16)
    outside = tmp_path / "escaped.bin"
    outside.write_bytes(b"\x01" * 16)
    run3 = evidence.instrumented[0]["0"]
    outputs = {**run3.result["outputs"]}
    outputs["5"] = {"C": {**outputs["5"]["C"], "file": "../escaped.bin"}}
    run3 = checks.Process(run3.directory, {**run3.result, "outputs": outputs})
    evidence = dc_replace(evidence, instrumented=({"0": run3}, evidence.instrumented[1]))

    touched: list[Path] = []
    real_load_once = checks._output._load_once

    def spy_load_once(saved, seen):
        touched.append(saved.path)
        return real_load_once(saved, seen)

    monkeypatch.setattr(checks._output, "_load_once", spy_load_once)
    result = output_with_recorded(evidence, recorded, recorded_call=4)
    assert not result.passed and result.summary["recorded_call_verified"] is False
    assert all(p.resolve() != outside.resolve() for p in touched)


def test_uninspectable_process_directory_becomes_output_problem_without_reading(
    tmp_path, monkeypatch
):
    """B1: an OSError from `process.directory.resolve()` turns into Check.OUTPUT and skips reads."""
    evidence, recorded = _truncated_evidence(tmp_path, b"\x01" * 16, 16)
    bad_dir = evidence.original[0]["0"].directory
    real_resolve = Path.resolve

    def flaky_resolve(self, *args, **kwargs):
        if self == bad_dir:
            raise OSError("simulated ELOOP on process directory")
        return real_resolve(self, *args, **kwargs)

    loaded: list[Path] = []
    real_load = checks._output._load
    monkeypatch.setattr(Path, "resolve", flaky_resolve)
    monkeypatch.setattr(
        checks._output, "_load", lambda s: (loaded.append(s.path), real_load(s))[1]
    )

    result = output_with_recorded(evidence, recorded, recorded_call=4)
    assert not result.passed and result.summary["recorded_call_verified"] is False
    assert result.summary["orig_rerun_identical"] is False
    assert any(
        "output directory" in p.what and "cannot be inspected" in p.what for p in result.problems
    )
    assert all(p.parent != bad_dir for p in loaded)


def test_cross_run_and_cross_gpu_hardlinks_are_rejected_globally(tmp_path):
    """B2: physical file identity `(st_dev, st_ino)` spans every run and every GPU."""
    # Cross-run hardlink: run 5 reuses run 1's physical files (Astra B2 counterexample).
    ev_run, rec_run = _truncated_evidence(tmp_path / "xrun", b"\x01" * 16, 16)
    for call_num in (4, 5):
        r1 = ev_run.original[0]["0"].directory / f"C.{call_num}.bin"
        r5 = ev_run.original[1]["0"].directory / f"C.{call_num}.bin"
        r5.unlink()
        os.link(r1, r5)
    res_run = output_with_recorded(ev_run, rec_run, recorded_call=4)
    assert not res_run.passed and res_run.summary["recorded_call_verified"] is False
    assert res_run.summary["orig_rerun_identical"] is False
    hits = [p for p in res_run.problems if "one file cannot hold two saved outputs" in p.what]
    assert len(hits) == 2
    assert {h.measured["run"] for h in hits} == {5}
    assert {h.measured["first_run"] for h in hits} == {1}

    # Cross-GPU hardlink: GPU "1" run 1 reuses GPU "0" run 1's physical file.
    base = tmp_path / "xgpu"
    runs = {
        n: {
            g: _saving_process(base / f"run{n}_g{g}", b"\x01" * 16, 16)
            for g in ("0", "1")
        }
        for n in (1, 3, 5)
    }
    runs[4] = {
        g: _saving_process(base / f"run4_g{g}", b"\x01" * 16, 16, calls=())
        for g in ("0", "1")
    }
    rec_gpu = {
        g: _saving_process(base / f"run6_g{g}", b"\x01" * 16, 16, calls=(4,))
        for g in ("0", "1")
    }
    g0_f = runs[1]["0"].directory / "C.4.bin"
    g1_f = runs[1]["1"].directory / "C.4.bin"
    g1_f.unlink()
    os.link(g0_f, g1_f)
    tl = dc_replace(decode.timeline_of(two_warps(), 2, PLAN), block=(64, 1, 1))
    ev_gpu = checks.Evidence(
        probe=PROBE,
        plan=PLAN,
        tolerance=None,
        warmup=3,
        original=(runs[1], runs[5]),
        instrumented=(runs[3], runs[4]),
        records={"0": tl, "1": tl},
        platform=H20,
        kernel=(ORIG_KERNEL, INST_KERNEL),
    )
    res_gpu = output_with_recorded(ev_gpu, rec_gpu, recorded_call=4)
    assert not res_gpu.passed and res_gpu.summary["recorded_call_verified"] is False
    (gpu_hit,) = [p for p in res_gpu.problems if "one file cannot hold two saved outputs" in p.what]
    assert gpu_hit.measured["first_gpu"] == "0" and gpu_hit.measured["gpu"] == "1"


def test_shared_pid_never_aliases_unknown_none_device_with_concrete_device(tmp_path):
    """B3: `[None]` and `[1]` on one shared PID must never both consume device 1's launches
    or recorded window (Astra B3 counterexample), while single-GPU `[None]` keeps working."""
    data = _other_device_capture()  # only device 1 ran `k` 16 times under PID 42
    mixed_procs = {
        "0": checks.Process(tmp_path / "p0", {"pid": 42}),  # missing ordinal -> [None]
        "1": checks.Process(tmp_path / "p1", {"pid": 42, "device": {"ordinal": 1}}),  # [1]
    }
    out, problems = pipeline._with_kernel_times(
        [(mixed_procs, data)], ("k",), PROBE, run_names=("run1-orig",)
    )
    assert problems
    assert out[0][0]["0"].kernel_ns is None and out[0][0]["1"].kernel_ns is None
    assert (
        pipeline._resolve_recorded_windows((mixed_procs, data), "k", {"0": None, "1": None}, PROBE)
        == {}
    )

    # A trace without a `device` column cannot disambiguate a shared PID even with [0] & [1].
    no_dev_dt = np.dtype(
        [("pid", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")]
    )
    no_dev_rows = np.array(
        [(42, i * 1000, i * 1000 + 900, 0) for i in range(pipeline.TIMED)], dtype=no_dev_dt
    )
    no_dev_data = CaptureData("trace", None, no_dev_rows, ("k",), ("k",), None)
    distinct_procs = {
        "0": checks.Process(tmp_path / "d0", {"pid": 42, "device": {"ordinal": 0}}),
        "1": checks.Process(tmp_path / "d1", {"pid": 42, "device": {"ordinal": 1}}),
    }
    out_nd, probs_nd = pipeline._with_kernel_times(
        [(distinct_procs, no_dev_data)], ("k",), PROBE, run_names=("run1-orig",)
    )
    assert probs_nd
    assert out_nd[0][0]["0"].kernel_ns is None and out_nd[0][0]["1"].kernel_ns is None
    assert (
        pipeline._resolve_recorded_windows(
            (distinct_procs, no_dev_data), "k", {"0": None, "1": None}, PROBE
        )
        == {}
    )

    # Single-GPU `[None]` fallback still attributes when only one device ran.
    solo = {"0": checks.Process(tmp_path / "solo", {"pid": 42})}
    out_solo, probs_solo = pipeline._with_kernel_times(
        [(solo, data)], ("k",), PROBE, run_names=("run1-orig",)
    )
    assert probs_solo == []
    assert out_solo[0][0]["0"].kernel_ns.tolist() == [900] * pipeline.TIMED
    assert pipeline._resolve_recorded_windows((solo, data), "k", {"0": None}, PROBE) == {
        "0": (500_000, 500_900)
    }

    # B3 edge: `only_gpus` must not drop sibling GPUs before shared-PID attribution.
    assert (
        pipeline._resolve_recorded_windows(
            (mixed_procs, data), "k", {"0": None, "1": None}, PROBE, only_gpus={"0"}
        )
        == {}
    )
    assert (
        pipeline._resolve_recorded_windows(
            (distinct_procs, no_dev_data), "k", {"0": None, "1": None}, PROBE, only_gpus={"0"}
        )
        == {}
    )


def test_escaped_path_reusing_run1_file_blocks_both_sides_and_nul_filename_is_handled(
    tmp_path, monkeypatch
):
    """B1+B2 edges: run 3 referencing run 1's valid file via an escaping path blocks BOTH
    files from ever being read; a NUL-byte filename becomes Check.OUTPUT without raising."""
    evidence, recorded = _truncated_evidence(tmp_path / "esc_reuse", b"\x01" * 16, 16)
    run1_c4 = evidence.original[0]["0"].directory / "C.4.bin"
    run3 = evidence.instrumented[0]["0"]
    outputs = {**run3.result["outputs"]}
    outputs["4"] = {"C": {**outputs["4"]["C"], "file": str(run1_c4)}}
    run3 = checks.Process(run3.directory, {**run3.result, "outputs": outputs})
    evidence = dc_replace(evidence, instrumented=({"0": run3}, evidence.instrumented[1]))

    read_paths: list[Path] = []
    real_load = checks._output._load
    real_load_once = checks._output._load_once
    monkeypatch.setattr(
        checks._output, "_load", lambda s: (read_paths.append(s.path), real_load(s))[1]
    )
    monkeypatch.setattr(
        checks._output,
        "_load_once",
        lambda s, seen: (read_paths.append(s.path), real_load_once(s, seen))[1],
    )
    res = output_with_recorded(evidence, recorded, recorded_call=4)
    assert not res.passed and res.summary["recorded_call_verified"] is False
    assert res.summary["orig_rerun_identical"] is False
    assert all(p.resolve() != run1_c4.resolve() for p in read_paths)

    # NUL byte in filename raises ValueError in lstat() -> converted to Check.OUTPUT.
    ev_nul, rec_nul = _truncated_evidence(tmp_path / "nul", b"\x01" * 16, 16)
    r3_nul = ev_nul.instrumented[0]["0"]
    out_nul = {**r3_nul.result["outputs"]}
    out_nul["5"] = {"C": {**out_nul["5"]["C"], "file": "bad\x00.bin"}}
    r3_nul = checks.Process(r3_nul.directory, {**r3_nul.result, "outputs": out_nul})
    ev_nul = dc_replace(ev_nul, instrumented=({"0": r3_nul}, ev_nul.instrumented[1]))
    res_nul = output_with_recorded(ev_nul, rec_nul, recorded_call=4)
    assert not res_nul.passed and res_nul.summary["recorded_call_verified"] is False
    assert any("cannot be inspected" in p.what for p in res_nul.problems)


def test_instrumented_agrees_reuses_loaded_arrays_without_second_resolve(tmp_path, monkeypatch):
    """B1 edge: `_instrumented_agrees` reuses arrays `_compare_runs` already loaded without
    re-resolving on disk, both on identical runs and when diagnosing a stateful call."""
    evidence, recorded = _truncated_evidence(tmp_path / "same", b"\x01" * 16, 16)
    # Also construct a stateful case (`call 4 != call 5` consistently across runs) so
    # `_instrumented_agrees` actually executes and must still reuse `loaded_arrs`.
    ev_st, rec_st = _truncated_evidence(tmp_path / "stateful", b"\x01" * 16, 16)
    for proc in (
        ev_st.original[0]["0"],
        ev_st.original[1]["0"],
        ev_st.instrumented[0]["0"],
    ):
        (proc.directory / "C.5.bin").write_bytes(b"\x02" * 16)
    targets = {
        evidence.instrumented[0]["0"].directory / "C.4.bin",
        ev_st.instrumented[0]["0"].directory / "C.4.bin",
    }
    resolves = {p: 0 for p in targets}
    real_resolve = Path.resolve

    def fail_on_third_resolve(self, *args, **kwargs):
        if self in resolves:
            resolves[self] += 1
            if resolves[self] >= 3:  # 1: _validate_output_files, 2: _load_once in _compare_runs
                raise PermissionError("unexpected second resolve() in _instrumented_agrees")
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", fail_on_third_resolve)
    result = output_with_recorded(evidence, recorded, recorded_call=4)
    assert result.passed and result.summary["recorded_call_verified"] is True
    res_st = output_with_recorded(ev_st, rec_st, recorded_call=4)
    assert not res_st.passed
    assert any("differs between calls 4 and 5" in p.what for p in res_st.problems)
    assert all(count == 2 for count in resolves.values())


@pytest.mark.parametrize("bad_side", ["second_run", "first_run"])
def test_uninspectable_dir_still_registers_absolute_file_identity_in_both_orders(
    tmp_path, monkeypatch, bad_side
):
    """B2-E: failing `directory.resolve()` must not skip `(st_dev, st_ino)` registration of
    absolute paths referencing another run's valid file — neither end may ever be read."""
    evidence, recorded = _truncated_evidence(tmp_path / bad_side, b"\x01" * 16, 16)
    if bad_side == "second_run":
        # Run 1 valid (scanned first), run 3 dir fails resolve() & points at run 1 C.4.bin.
        valid_file = evidence.original[0]["0"].directory / "C.4.bin"
        r3 = evidence.instrumented[0]["0"]
        bad_dir = r3.directory
        c4 = {**r3.result["outputs"]["4"]["C"], "file": str(valid_file)}
        outs = {**r3.result["outputs"], "4": {"C": c4}}
        proc = checks.Process(bad_dir, {**r3.result, "outputs": outs})
        evidence = dc_replace(evidence, instrumented=({"0": proc}, evidence.instrumented[1]))
    else:
        # Run 1 dir fails resolve() (scanned first) & points at run 5 C.4.bin (scanned later).
        valid_file = evidence.original[1]["0"].directory / "C.4.bin"
        r1 = evidence.original[0]["0"]
        bad_dir = r1.directory
        c4 = {**r1.result["outputs"]["4"]["C"], "file": str(valid_file)}
        outs = {**r1.result["outputs"], "4": {"C": c4}}
        proc = checks.Process(bad_dir, {**r1.result, "outputs": outs})
        evidence = dc_replace(evidence, original=({"0": proc}, evidence.original[1]))
    real_resolve, read_paths = Path.resolve, []
    real_load, real_load_once = checks._output._load, checks._output._load_once

    def flaky_dir(self, *args, **kwargs):
        if self == bad_dir:
            raise PermissionError("dir")
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", flaky_dir)
    monkeypatch.setattr(
        checks._output, "_load", lambda s: (read_paths.append(s.path), real_load(s))[1]
    )
    monkeypatch.setattr(
        checks._output,
        "_load_once",
        lambda s, seen: (read_paths.append(s.path), real_load_once(s, seen))[1],
    )
    res = output_with_recorded(evidence, recorded, recorded_call=4)
    assert not res.passed and res.summary["recorded_call_verified"] is False
    assert any("one file cannot hold two saved outputs" in p.what for p in res.problems)
    assert valid_file not in read_paths
