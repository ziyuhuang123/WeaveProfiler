"""Unit tests for Run-6 board-power orchestration, seal binding, and overview strip/card drawing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.test_decode import PLAN, PROBE, two_warps
from weaveprof.engine import capture, decode, pipeline, seal
from weaveprof.engine.export import Selection, figure
from weaveprof.engine.formats import artifacts
from weaveprof.engine.formats.seal import Status
from weaveprof.engine.model import CaptureData, PowerData


def _hw_with_clock(span_ns: int, n: int = 12) -> np.ndarray:
    dtype = [
        ("time", "<i8"), ("tensor_active_pct", "<f8"),
        ("sm_clock_mhz", "<f8"), ("sm_clock_max_mhz", "<f8"), ("effective_tensor_pct", "<f8"),
    ]
    hw = np.zeros(n, dtype=dtype)
    hw["time"] = np.linspace(0, span_ns, n, dtype=np.int64)
    hw["tensor_active_pct"] = 80.0
    hw["sm_clock_mhz"] = 1800.0
    hw["sm_clock_max_mhz"] = 2000.0
    hw["effective_tensor_pct"] = 72.0
    return hw


def _power_curve(span_ns: int, limit_w: float = 1100.0) -> np.ndarray:
    arr = np.zeros(3, dtype=[("time", "<i8"), ("power_w", "<f8"), ("power_limit_w", "<f8")])
    arr["time"] = [span_ns // 6, span_ns // 2, (5 * span_ns) // 6]
    arr["power_w"] = [680.0, 1140.0, 1085.0]
    arr["power_limit_w"] = [limit_w, limit_w, limit_w]
    return arr


def test_figure_write_draws_both_clock_and_power_strips_zoom_low_limit_and_turbo(tmp_path: Path):
    pytest.importorskip("matplotlib")
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    span_ns = int(tl.warps["end"].max())
    span_us = span_ns / 1e3
    curves = (SimpleNamespace(name="tensor_active_pct", label="Tensor Active %", short=None),)
    p_arr = _power_curve(span_ns, limit_w=500.0)
    p_block = {"available": True, "limit_kind": "enforced"}
    out = tmp_path / "both.png"
    meta = figure.write(
        [tl], PROBE, None, Selection((0,), (0,)), out, sm_count=2,
        hardware=_hw_with_clock(span_ns), curves=curves, hw_freq_hz=200_000,
        zoom_window=(0.15 * span_us, 0.75 * span_us), power=p_arr, power_block=p_block,
    )
    assert out.is_file() and meta["clock_drawn"] is True
    assert meta["power_drawn"] is True and meta["power_samples"] == 3

    panels = figure.layout(
        tl, PROBE, Selection((0,), (0,)), sm_count=2, zoom_window=(0.15 * span_us, 0.75 * span_us)
    )
    hw_turbo = _hw_with_clock(span_ns)
    hw_turbo["tensor_active_pct"] = 100.0
    hw_turbo["sm_clock_mhz"] = 2060.0
    hw_turbo["effective_tensor_pct"] = 103.0
    info = figure._draw(
        panels, tl, PROBE, None, tmp_path / "inspect.png",
        hardware=hw_turbo, curves=curves, hw_freq_hz=200_000, power=p_arr, power_block=p_block,
    )
    assert info["power_ylim"] is not None and info["power_ylim"][0] < 500.0
    assert info["power_ylim"][1] > 1140.0 and info["power_patches"] >= 3
    assert info["panel_a_ylim"] is not None and info["panel_a_ylim"][1] >= 103.0

    # Pre-refresh cached readings before `first_verified_ns` must not pollute card peak/mean!
    pre_plotted = (
        np.array([5.0, 30.0, 130.0]),
        np.array([1500.0, 600.0, 700.0]),
        np.array([1100.0, 1100.0, 1100.0]),
    )
    card_item = figure._prepare_power_card_item(
        pre_plotted, {"first_verified_ns": 30_000}, span=(0.0, 230.0)
    )
    assert card_item is not None and card_item.peak == pytest.approx(700.0)
    assert card_item.mean == pytest.approx(650.0)


def test_short_kernel_omits_power_strip_and_renders_honest_run_power_in_card(tmp_path: Path):
    pytest.importorskip("matplotlib")
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    span_ns = int(tl.warps["end"].max())
    panels = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=2)
    curves = (SimpleNamespace(name="tensor_active_pct", label="Tensor Active %", short=None),)
    run_pw = {"mean_w": 1090.0, "peak_w": 1160.0, "limit_w": 1100.0, "samples": 8}
    info = figure._draw(
        panels, tl, PROBE, None, tmp_path / "short.png", hardware=_hw_with_clock(span_ns),
        curves=curves, hw_freq_hz=200_000, power=None,
        power_block={"available": False, "run_power_w": run_pw},
    )
    card = " | ".join(info["hw_card_texts"])
    assert info["clock_drawn"] is True and info["power_drawn"] is False
    assert "Power (run)" in card and "1,090 W" in card

    # Verified full-run trace renders independent-axis Run-6 Power W strip + launch pin
    base_trace = {
        "verified": True, "canonical_samples": 1855,
        "time_ns": [0, 400_000_000, 800_000_000, 1_200_000_000, 1_600_000_000],
        "power_w": [240.0, 380.0, 426.5, 310.0, 255.0],
        "limit_w": [1100.0, 1100.0, None, 950.0, 950.0],
        "kernel_at_ns": 820_123_456, "duration_ns": 1_600_000_000,
    }
    good_blk = {
        "available": False, "alignment_error_pct": 2.4,
        "run_power_w": {**run_pw, "limit_kind": "enforced", "trace": base_trace},
    }
    info_full = figure._draw(
        panels, tl, PROBE, None, tmp_path / "short_full_run_pwr.png",
        hardware=_hw_with_clock(span_ns), curves=curves, hw_freq_hz=200_000, power=None,
        power_block=good_blk,
    )
    assert info_full["power_drawn"] is True and info_full["power_scope"] == "full_run"
    assert info_full["power_samples"] == 1855 and info_full["power_plot_points"] == 5
    assert info_full["power_shares_hw_xlim"] is False and info_full["power_ylim"][1] > 1100.0
    # Verify exact launch pin x-coord, steps-post dynamic/gapped limits, and tiny 0.0005W delta
    from matplotlib.figure import Figure
    for lim_seq in (
        [1100.0, 1100.0, None, 1100.0, 1100.0],
        [1100.0, 1100.0, None, 950.0, 950.0],
        [350.0, 350.0005, 350.0, 350.0, 350.0],
    ):
        st = figure._prepare_run_power_strip({
            **good_blk, "run_power_w": {**good_blk["run_power_w"],
                                        "trace": {**base_trace, "limit_w": lim_seq}},
        })
        assert st is not None
        ax_t = Figure().add_subplot(111)
        figure._draw_run_power_strip(ax_t, st, 254.7, gpu_index=0)
        lim_ln = next(ln for ln in ax_t.lines if ln.get_label().startswith("Power limit"))
        pin_ln = next(ln for ln in ax_t.lines if ln.get_label().startswith("Profiled launch"))
        assert lim_ln.get_drawstyle() == "steps-post"
        if None in lim_seq:
            assert bool(np.isnan(lim_ln.get_ydata()[2]))
        assert tuple(float(x) for x in pin_ln.get_xdata()) == (0.820123456, 0.820123456)
    # Long kernel with BOTH in-window power and full-run trace MUST prefer in-window curve!
    info_pref = figure._draw(
        panels, tl, PROBE, None, tmp_path / "pref_inwin.png", hardware=_hw_with_clock(span_ns),
        curves=curves, hw_freq_hz=200_000, power=_power_curve(span_ns),
        power_block={**good_blk, "available": True, "limit_kind": "enforced"},
    )
    assert info_pref["power_scope"] == "kernel_window" and info_pref["power_shares_hw_xlim"] is True
    # Single-field mutation matrix from valid `good_blk`: every rejection branch verified cleanly!
    no_err = {k: v for k, v in good_blk.items() if k != "alignment_error_pct"}
    no_kat = {k: v for k, v in base_trace.items() if k != "kernel_at_ns"}
    for bad_blk in (
        no_err,
        {**good_blk, "alignment_error_pct": None},
        {**good_blk, "alignment_error_pct": "2.4"},
        {**good_blk, "alignment_error_pct": True},
        {**good_blk, "alignment_error_pct": -0.1},
        {**good_blk, "alignment_error_pct": 8.5},
        {**good_blk, "alignment_error_pct": 10**400},
        {**good_blk, "alignment_error_pct": float("nan")},
        {**good_blk, "run_power_w": {**good_blk["run_power_w"],
                                     "trace": {**base_trace, "verified": False}}},
        {**good_blk, "run_power_w": {**good_blk["run_power_w"], "trace": no_kat}},
        {**good_blk, "run_power_w": {**good_blk["run_power_w"],
                                     "trace": {**base_trace, "kernel_at_ns": -1}}},
        {**good_blk, "run_power_w": {**good_blk["run_power_w"],
                                     "trace": {**base_trace, "kernel_at_ns": 9_999_999_999}}},
    ):
        assert figure._prepare_run_power_strip(bad_blk) is None
    # decode.align_power: lossless >400 changes element-by-element + rejects >3%/skew/mixed/oob
    s_mono, s_unix = 10_000_000_000, 1_700_000_000_000_000_000
    dt_p = [
        ("mono_ns", "<i8"), ("unix_ns", "<i8"), ("query_ns", "<i8"), ("sensor_ts_us", "<i8"),
        ("power_w", "<f8"), ("power_limit_w", "<f8"), ("limit_code", "<i1"), ("sensor_code", "<i1"),
    ]
    n_chg = 450
    raw = np.zeros(n_chg, dtype=dt_p)
    offs = np.arange(n_chg, dtype=np.int64) * 10_000_000
    raw["mono_ns"], raw["unix_ns"] = s_mono + offs, s_unix + offs
    raw["query_ns"] = 50_000
    raw["power_w"] = 250.0 + (np.arange(n_chg) % 7) * 15.125
    raw["power_limit_w"] = 1100.0
    raw["limit_code"], raw["sensor_code"] = 1, 1
    k_start = 2_000_123_456
    al_pw, blk = decode.align_power(
        tl, (k_start, k_start + span_ns), raw, source="test", interval_s=0.02,
        session_start_mono_ns=s_mono, session_start_unix_ns=s_unix, min_refresh_ns=90_000_000,
    )
    assert al_pw is None and json.dumps(blk, allow_nan=False)
    tr = blk["run_power_w"]["trace"]
    assert tr["verified"] is True and tr["kernel_at_ns"] == k_start
    assert tr["time_ns"] == offs.tolist() and tr["power_w"] == raw["power_w"].tolist()
    assert tr["limit_w"] == raw["power_limit_w"].tolist()
    _, blk_big = decode.align_power(
        tl, (k_start, k_start + int(span_ns * 1.25)), raw, source="test", interval_s=0.02,
        session_start_mono_ns=s_mono, session_start_unix_ns=s_unix, min_refresh_ns=90_000_000,
    )
    assert "trace" not in blk_big.get("run_power_w", {})
    _, blk_oob = decode.align_power(
        tl, (9_000_000_000, 9_000_000_000 + span_ns), raw, source="test", interval_s=0.02,
        session_start_mono_ns=s_mono, session_start_unix_ns=s_unix, min_refresh_ns=90_000_000,
    )
    assert "trace" not in blk_oob.get("run_power_w", {})
    raw_skew = raw.copy()
    raw_skew["unix_ns"] += 5_000_000
    _, blk_skew = decode.align_power(
        tl, (k_start, k_start + span_ns), raw_skew, source="test", interval_s=0.02,
        session_start_mono_ns=s_mono, session_start_unix_ns=s_unix, min_refresh_ns=90_000_000,
    )
    assert "run_power_w" not in blk_skew
    raw_mix = raw.copy()
    raw_mix["sensor_code"][0] = 2
    _, blk_mix = decode.align_power(
        tl, (k_start, k_start + span_ns), raw_mix, source="test", interval_s=0.02,
        session_start_mono_ns=s_mono, session_start_unix_ns=s_unix, min_refresh_ns=90_000_000,
    )
    assert "run_power_w" not in blk_mix


def test_power_capture_isolates_close_exception_and_passes_env():
    seen_env = []

    class _BoomCloseSampler:
        why = None
        start = staticmethod(lambda: (_ for _ in ()).throw(RuntimeError("driver busy")))
        stop = staticmethod(lambda: None)
        close = staticmethod(lambda: (_ for _ in ()).throw(OSError("shutdown failed too")))

    def _factory(env):
        seen_env.append(dict(env or {}))
        return _BoomCloseSampler()

    with pipeline._power_capture(SimpleNamespace(power_sampler=_factory), {"K": "V"}) as box:
        pass
    assert seen_env == [{"K": "V"}] and "driver busy" in str(box["why"])


def test_commit_power_artifact_retracts_all_claims_when_os_replace_or_json_fails(
    tmp_path: Path, monkeypatch
):
    rows_in = {"0": (_power_curve(1000), {"available": True, "run_power_w": {"mean_w": 900.0}})}
    sum_in = {"available": True, "raw_file": None, "gpus": {"0": {"available": True}}}
    r1, s1 = pipeline._commit_power_artifact(
        tmp_path, {"0": None}, rows_in, dict(sum_in), {"schema": 1, "bad": float("nan")}
    )
    assert r1["0"][0] is None and "run_power_w" not in r1["0"][1]
    assert s1["available"] is False and s1["raw_file"] is None
    assert not (tmp_path / artifacts.POWER).exists()

    # P1-08: even when power_payload is None (unmatched UUID), NaN in summary is retracted
    r_nan, s_nan = pipeline._commit_power_artifact(
        tmp_path, {"0": None}, {"0": (None, {"available": False})},
        {"available": False, "sample_interval_s": float("nan"), "gpus": {}}, None,
    )
    assert s_nan["available"] is False and s_nan["sample_interval_s"] is None

    monkeypatch.setattr(pipeline.os, "replace", lambda *_a: (_ for _ in ()).throw(OSError("perm")))
    r2, s2 = pipeline._commit_power_artifact(
        tmp_path, {"0": None}, rows_in, dict(sum_in), {"schema": 1}
    )
    assert r2["0"][0] is None and s2["available"] is False and s2["gpus"]["0"]["available"] is False
    assert not (tmp_path / artifacts.POWER).exists() and not list(tmp_path.glob(".*tmp"))


def test_production_files_helper_registers_power_json_and_seal_detects_tamper_or_removal(
    tmp_path: Path, monkeypatch
):
    key_path = tmp_path / "key.bin"
    monkeypatch.setattr(seal.paths, "seal_key", lambda: key_path)
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    kern = src_dir / "k.cu"
    kern.write_bytes(b"__global__ void k() {}\n")
    h = "sha256:" + hashlib.sha256(kern.read_bytes()).hexdigest()

    art = tmp_path / "art"
    (art / artifacts.INPUT).mkdir(parents=True)
    probe_json = {"kernel": "k", "sources": {"k.cu": h}, "regions": []}
    (art / artifacts.INPUT / "probe.json").write_text(json.dumps(probe_json), encoding="utf-8")
    (art / artifacts.INPUT / "run.json").write_text(
        json.dumps({"build": ["true"], "run": ["true"]}), encoding="utf-8"
    )
    (art / artifacts.DIFF).write_text("", encoding="utf-8")
    (art / artifacts.FIGURE).write_bytes(b"\x89PNG\r\n")
    (art / artifacts.POWER).write_text(json.dumps({"schema": 1, "stage": "run6"}), encoding="utf-8")

    prod_files = pipeline._files(art)
    assert artifacts.POWER in prod_files and isinstance(prod_files[artifacts.POWER], int)
    summary = {"code": 0, "env": {"hardware": {"mode": "direct"}}, "files": prod_files}
    (art / artifacts.SUMMARY).write_text(json.dumps(summary), encoding="utf-8")

    assert seal.seal(art, src_dir) is None
    ok = seal.verify(art, src_dir)
    assert ok.produced is Status.OK and ok.required is Status.OK and ok.signature is Status.OK

    (art / artifacts.POWER).write_text(json.dumps({"schema": 1, "stage": "forged"}), "utf-8")
    tampered = seal.verify(art, src_dir)
    assert tampered.produced is Status.DIFFERS and artifacts.POWER in tampered.changed

    (art / artifacts.POWER).unlink()
    seal_obj = json.loads((art / artifacts.SEAL).read_text(encoding="utf-8"))
    seal_obj["files"].pop(artifacts.POWER, None)
    (art / artifacts.SEAL).write_text(json.dumps(seal_obj), encoding="utf-8")
    stripped = seal.verify(art, src_dir)
    assert stripped.required is Status.DIFFERS and stripped.signature is Status.DIFFERS


def _timeline_ms(span_ns: int) -> decode.Timeline:
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    warps = tl.warps.copy()
    warps["start"], warps["end"] = 0, span_ns
    return decode.Timeline(
        tl.warps_per_cta, warps, tl.spans, tl.nested, tl.refs, tl.issues,
        tl.unpaired, tl.out_of_order, tl.unknown_tags, tl.waits_without_issue,
        tl.first_out_of_order, tl.back_to_back_issues, tl.grid, tl.block,
        tl.n_segments, tl.dynamic_shared,
    )


def _replay_from_power_json(pw_path: Path, gpu: str = "0"):
    """Standalone deterministic replay from `power.json` ONLY (no external Timeline object)."""
    obj = json.loads(pw_path.read_text(encoding="utf-8"))
    gblock = obj["gpus"][gpu]
    dev = next(d for d in obj["devices"] if d["gpu_uuid"] == gblock["gpu_uuid"])
    rows = dev["samples"]
    dtype = [
        ("mono_ns", "<i8"), ("unix_ns", "<i8"), ("query_ns", "<i8"), ("sensor_ts_us", "<i8"),
        ("power_w", "<f8"), ("power_limit_w", "<f8"), ("limit_code", "<i1"), ("sensor_code", "<i1"),
    ]
    arr = np.zeros(len(rows), dtype=dtype)
    for i, r in enumerate(rows):
        arr[i] = (
            r["mono_ns"], r["unix_ns"], r["query_ns"], r["sensor_ts_us"],
            np.nan if r["power_w"] is None else r["power_w"],
            np.nan if r["power_limit_w"] is None else r["power_limit_w"],
            r["limit_code"], r["sensor_code"],
        )
    clk, cwin = obj["collector_clock"], obj["capture_window_mono_ns"]
    kwin = gblock.get("kernel_window_ns")
    return decode.align_power(
        None, tuple(kwin) if kwin else None, arr, source=dev["source"],
        interval_s=obj["sample_interval_s"],
        session_start_mono_ns=clk["session_start_mono_ns"],
        session_start_unix_ns=clk["session_start_unix_ns"],
        min_refresh_ns=dev["min_refresh_ns"],
        capture_window_mono_ns=tuple(cwin) if cwin else None,
        sampling_complete=obj["sampling_complete"],
        truncated=dev["truncated"], sampling_error=obj["thread_error"],
        timeline_last_ns=gblock.get("timeline_last_ns"),
        max_query_ns=obj["max_query_ns"], align_limit_pct=obj["align_limit_pct"],
    )


def test_power_json_standalone_replay_preserves_query_ns_timeline_last_and_multigpu_order(
    tmp_path: Path, monkeypatch
):
    span_ns, s_mono, s_unix = 200_000_000, 1_000_000_000, 2_000_000_000
    monkeypatch.setattr(pipeline.capture, "profiled_windows", lambda *_a, **_k: [(0, span_ns)])

    def _run_two_gpus(name: str, q_130_ns: int, q_155_ns: int, last_ns: int):
        tl = _timeline_ms(last_ns)
        dtype = [
            ("mono_ns", "<i8"), ("unix_ns", "<i8"), ("query_ns", "<i8"), ("sensor_ts_us", "<i8"),
            ("power_w", "<f8"), ("power_limit_w", "<f8"),
            ("limit_code", "<i1"), ("sensor_code", "<i1"),
        ]
        spec_a = [(10, 600.0, 1_000), (30, 900.0, 1_000), (130, 1000.0, q_130_ns),
                  (155, 1000.0, q_155_ns), (180, 1000.0, 1_000)]
        spec_b = [(15, 500.0, 1_000), (45, 820.0, 1_000), (199, 1080.0, 1_999_600)]
        arr_a, arr_b = np.zeros(len(spec_a), dtype=dtype), np.zeros(len(spec_b), dtype=dtype)
        for i, (tm, w, q) in enumerate(spec_a):
            off = tm * 1_000_000
            arr_a[i] = (s_mono + off, s_unix + off, q, 0, w, 1100.0, 1, 1)
        for i, (tm, w, q) in enumerate(spec_b):
            off = 199_000_000 if tm == 199 else tm * 1_000_000
            arr_b[i] = (s_mono + off, s_unix + off, q, 0, w, 1100.0, 1, 1)
        # Reversed UUID insertion order ("GPU-B" first, "GPU-A" second) tests P1-04C
        pdata = PowerData(
            source="board_power_instant", interval_s=0.02,
            samples={"GPU-B": arr_b, "GPU-A": arr_a},
            sources={"GPU-A": "inst", "GPU-B": "inst"},
            sensor_kinds={"GPU-A": "instant", "GPU-B": "instant"},
            min_refresh_by_uuid={"GPU-A": 90_000_000, "GPU-B": 90_000_000},
            capture_window_mono_ns=(s_mono, s_mono + span_ns + 10_000_000),
        )
        procs = {
            "0": SimpleNamespace(result={"pid": 41, "device": {"uuid": "GPU-A", "ordinal": 0}}),
            "1": SimpleNamespace(result={"pid": 42, "device": {"uuid": "GPU-B", "ordinal": 1}}),
        }
        data = SimpleNamespace(session_start_mono_ns=s_mono, session_start_unix_ns=s_unix)
        art = tmp_path / name
        art.mkdir()
        call = pipeline._Call(art, art, pipeline.HardwareMode.OFF, art, art)
        rows, summ, payload = call._power(
            (procs, data), {"data": pdata, "why": None}, {"0": tl, "1": tl}, "k", PROBE
        )
        rows, summ = pipeline._commit_power_artifact(art, {"0": tl, "1": tl}, rows, summ, payload)
        for g in ("0", "1"):
            replayed, rep_block = _replay_from_power_json(art / artifacts.POWER, gpu=g)
            live_core = {k: v for k, v in rows[g][1].items() if k != "gpu_uuid"}
            assert rep_block == live_core
            assert (rows[g][0] is None and replayed is None) or np.array_equal(rows[g][0], replayed)
        return rows

    ra = _run_two_gpus("exp_a", q_130_ns=6_000_000, q_155_ns=1_000, last_ns=199_999_000)
    rb = _run_two_gpus("exp_b", q_130_ns=1_000, q_155_ns=6_000_000, last_ns=200_001_000)
    assert list(ra["0"][0]["time"]) == [10_000_000, 30_000_000, 155_000_000, 180_000_000]
    assert list(rb["0"][0]["time"]) == [10_000_000, 30_000_000, 130_000_000, 180_000_000]
    # P1-04A: q_end = 199_999_800 ns rejected when timeline_last_ns=199.999ms, accepted at 200.001ms
    assert ra["1"][0] is None and rb["1"][0] is not None


def test_power_payload_fault_missing_limit_and_same_pid_multigpu_disambiguation(
    tmp_path: Path, monkeypatch
):
    # P1-05: same PID launching kernel on device 0 and device 1 disambiguates by ordinal
    kdtype = [("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")]
    kern = np.array([(42, 0, 0, 300_000_000, 0), (42, 1, 400_000_000, 700_000_000, 0)], kdtype)
    cdata = CaptureData("trace", None, kern, ("k",), ("k",), None, 5_000_000_000, 6_000_000_000)
    assert capture.profiled_windows(cdata, "k", 42, device=0) == [(0, 300_000_000)]
    assert capture.profiled_windows(cdata, "k", 42, device=1) == [(400_000_000, 700_000_000)]
    assert capture.profiled_windows(cdata, "k", 42, device=None) == []

    tl = _timeline_ms(300_000_000)
    s_mono, s_unix = 5_000_000_000, 6_000_000_000
    min_arr = np.zeros(
        3, dtype=[("mono_ns", "<i8"), ("unix_ns", "<i8"), ("query_ns", "<i8"),
                  ("power_w", "<f8"), ("sensor_code", "<i1")],
    )
    for i, (tm, w) in enumerate([(410, 600.0), (440, 900.0), (560, 1050.0)]):
        off = tm * 1_000_000
        min_arr[i] = (s_mono + off, s_unix + off, 1_000, w, 1)
    pdata = PowerData(
        source="board_power_instant", interval_s=0.02, samples={"GPU-1": min_arr},
        sources={"GPU-1": "inst"}, sensor_kinds={"GPU-1": "instant"},
        min_refresh_by_uuid={"GPU-1": 90_000_000},
    )
    proc = SimpleNamespace(result={"pid": 42, "device": {"uuid": "GPU-1", "ordinal": 1}})

    # 1. Missing optional `power_limit_w` + ordinal=1 window [400, 700] ms succeeds cleanly
    art_ok = tmp_path / "ok"
    art_ok.mkdir()
    call_ok = pipeline._Call(art_ok, art_ok, pipeline.HardwareMode.OFF, art_ok, art_ok)
    r_ok, s_ok, p_ok = call_ok._power(
        ({"0": proc}, cdata), {"data": pdata, "why": None}, {"0": tl}, "k", PROBE
    )
    r_ok, s_ok = pipeline._commit_power_artifact(art_ok, {"0": tl}, r_ok, s_ok, p_ok)
    assert s_ok["available"] is True and s_ok["raw_file"] == artifacts.POWER
    assert s_ok["gpus"]["0"]["kernel_window_ns"] == [400_000_000, 700_000_000]
    assert s_ok["gpus"]["0"]["run_power_w"]["limit_w"] is None

    # 2. Late exception during payload creation (socket.gethostname) retracts ALL power claims
    monkeypatch.setattr(
        pipeline.socket, "gethostname", lambda: (_ for _ in ()).throw(OSError("no host"))
    )
    art_err = tmp_path / "err"
    art_err.mkdir()
    call_err = pipeline._Call(art_err, art_err, pipeline.HardwareMode.OFF, art_err, art_err)
    r_err, s_err, p_err = call_err._power(
        ({"0": proc}, cdata), {"data": pdata, "why": None}, {"0": tl}, "k", PROBE
    )
    r_err, s_err = pipeline._commit_power_artifact(art_err, {"0": tl}, r_err, s_err, p_err)
    assert p_err is None and r_err["0"][0] is None
    assert s_err["available"] is False and s_err["raw_file"] is None
    assert s_err["gpus"]["0"]["available"] is False and "run_power_w" not in s_err["gpus"]["0"]
    assert not (art_err / artifacts.POWER).exists()
