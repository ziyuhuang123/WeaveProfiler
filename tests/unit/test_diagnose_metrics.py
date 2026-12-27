"""Unit tests for `diagnose._metrics` extraction and digest helpers."""

from __future__ import annotations

import hashlib

from weaveprof.engine.diagnose import _metrics as dm


def _gpu(
    gid=0, *, curves=None, available=True, decoupled=False, same_exec=True,
    align="ok", phases=None, groups=None, async_ops=None, sm=None, window=(0.0, 1000.0),
):
    return {
        "gpu": gid,
        "kernel_window_us": list(window) if window is not None else None,
        "groups": (
            groups if groups is not None
            else [{"name": "all", "warps": "0-7", "waiting_pct": 0.0}]
        ),
        "phases": phases or [],
        "async": async_ops or [],
        "sm": sm or {"busy_pct": {"min": 95.0, "median": 98.0, "max": 99.0}},
        "hardware": {
            "available": available,
            "decoupled": decoupled,
            "same_execution": same_exec,
            "alignment_confidence": align,
            "curves": curves or {},
        },
    }


def test_extract_cross_vendor_and_rejection_guards():
    g = _gpu(curves={
        "aic_mac_ratio": {"mean": 68.0},
        "aiv_vec_ratio": {"mean": 82.0},
        "sm_clock_mhz": {"mean": 1600.0},
        "sm_clock_max_mhz": {"mean": 1800.0},
    })
    m = dm.extract_gpu(g, {"power": {"gpus": {}}})
    assert m["hw_ok"] is True
    assert m["act_unit"] == "aic_mac_ratio"
    assert m["vec"] == 82.0
    assert m["eff_prov"] == "estimated_mean_product"
    assert m["peak_comp"] == 82.0

    rej = dm.extract_gpu(
        _gpu(align="rejected", curves={"sm_clock_mhz": {"mean": 500.0}}),
        {"power": {"gpus": {}}},
    )
    assert rej["hw_ok"] is False and rej["clk"] is None

    # Strict booleans: truthy string "false" must NOT pass availability or decoupled checks
    str_bool = dm.extract_gpu(
        _gpu(available="false", decoupled="false", curves={"sm_clock_mhz": {"mean": 900.0}}),
        {"power": {"gpus": {"0": {"available": "false", "decoupled": "true"}}}},
    )
    assert str_bool["hw_ok"] is False
    assert str_bool["decoupled"] is False
    assert str_bool["power"]["available"] is False
    assert str_bool["power"]["decoupled"] is False

    bad = dm.extract_gpu(
        _gpu(curves={"sm_clock_mhz": {"mean": float("nan")}, "memory_bw_pct": {"mean": True}}),
        {"power": {"gpus": {}}},
    )
    assert bad["clk"] is None and bad["bw"] is None

    assert dm.is_staging({"name": "payload_compute", "category": "compute"}) is False
    assert dm.is_staging({"name": "l1_to_l0_copy", "category": "compute"}) is True
    assert dm.is_staging({"name": "load_tile", "waiting": True}) is False


def test_group_weighted_compute_share_and_missing_waits():
    # Distinct group durations with the same compute share give the same global share.
    groups = [{"name": "g0", "warps": "0-3"}, {"name": "g1", "warps": "4-7"}]
    phases = [
        {"name": "c0", "category": "compute", "warps": "0-3",
         "exclusive_ns": 30, "denominator_ns": 100, "self_pct": 30.0},
        {"name": "c1", "category": "compute", "warps": "4-7",
         "exclusive_ns": 60, "denominator_ns": 200, "self_pct": 30.0},
    ]
    m = dm.extract_gpu(_gpu(groups=groups, phases=phases), {})
    assert m["cshare"] == 30.0
    # Missing waiting_pct must remain None rather than silently turning into 0.0
    assert m["gw_w"] is None and m["pw"] is None and m["aw"] is None and m["wait_pct"] is None
    assert m["wait_complete"] is False
    assert "waiting_pct" in dm.missing_signals([m])

    # Partial or malformed group list (e.g., [valid, None]) must mark wait_complete=False
    partial_groups = [{"name": "g0", "warps": "0-3", "waiting_pct": 0.0},
                      {"name": "g1", "warps": "4-7"}]
    mp = dm.extract_gpu(_gpu(groups=partial_groups, phases=phases), {})
    assert mp["gw_w"] is None and mp["wait_complete"] is False
    assert "waiting_pct" in dm.missing_signals([mp])

    malformed_groups = [{"name": "g0", "warps": "0-3", "waiting_pct": 0.0}, None]
    mm = dm.extract_gpu(_gpu(groups=malformed_groups, phases=phases), {})
    assert mm["wait_complete"] is False
    assert "waiting_pct" in dm.missing_signals([mm])

    # Unicode superscript digits like "²" must never raise ValueError
    assert dm.warps_count("²") == 1 and dm.warps_count("0-²") == 1
    m_uni = dm.extract_gpu(
        _gpu(groups=[], phases=[{"name": "c", "warps": "²", "self_pct": 10}]), {}
    )
    assert m_uni["cshare"] is None


def test_confidence_isolation_spread_and_malformed_nested_inputs():
    # Unavailable decoupled power must NOT downgrade same_execution hardware confidence
    m_hw = dm.extract_gpu(
        _gpu(curves={"sm_clock_mhz": {"mean": 1800.0}}),
        {"power": {"gpus": {"0": {"available": False, "decoupled": True}}}},
    )
    assert dm.confidence_level([m_hw]) == "same_execution"

    # SM busy 5/95/100 has spread=95 >= 20 even though max/median=1.05 < 1.20
    m_sp = dm.extract_gpu(
        _gpu(available=False, sm={"busy_pct": {"min": 5.0, "median": 95.0, "max": 100.0}}), {}
    )
    assert dm.sm_spread([m_sp]) == 95.0
    assert dm.has_strong_software([m_sp]) is True

    # Malformed nested structures must never raise uncaught exceptions
    weird = {
        "gpu": 0, "hardware": "bad", "sm": 123, "phases": "oops", "groups": 42, "async": "x",
    }
    m_weird = dm.extract_gpu(weird, {"power": "not-a-dict"})
    assert m_weird["hw_ok"] is False and m_weird["wait_pct"] is None


def test_paired_async_wait_and_skew_helpers():
    async_ops = [{"name": "tma", "consumers": [
        {"exposed_wait": {"share_of_group_pct": 12.0}, "in_flight": {"mean": 0.5}},
        {"exposed_wait": {"share_of_group_pct": 35.0}, "in_flight": {"mean": 3.0}},
    ]}]
    m0 = dm.extract_gpu(_gpu(0, async_ops=async_ops, window=(0.0, 1000.0)), {})
    m1 = dm.extract_gpu(_gpu(1, window=(0.0, 1450.0)), {})
    assert m0["aw"] == 35.0 and m0["adepth"] == 3.0
    assert dm.dur_skew([m0, m1]) == 1.45
    assert dm.has_strong_software([m0]) is True


def test_check_summary_digest_binds_authenticated_digest():
    raw = b'{"schema":1,"code":0}'
    sha = f"sha256:{hashlib.sha256(raw).hexdigest()}"
    assert dm.check_summary_digest(sha, raw) is None
    assert dm.check_summary_digest(None, raw) is not None
    assert dm.check_summary_digest(sha, b'{"schema":1,"code":0,"tampered":true}') is not None


def test_mixed_gpu_missing_coverage_notes_per_card():
    from weaveprof.engine import diagnose

    curves = {
        "tensor_active_pct": {"mean": 80.0, "peak": 90.0},
        "effective_tensor_pct": {"mean": 70.0, "peak": 75.0},
        "sm_clock_mhz": {"mean": 1800.0},
        "sm_clock_max_mhz": {"mean": 1850.0},
        "memory_bw_pct": {"mean": 20.0},
    }
    g0 = _gpu(0, curves=curves)
    g0["warp_time"] = {
        "total_ns": 1000, "compute_exclusive_ns": 800, "waiting_union_ns": 0,
    }
    g1 = _gpu(1, available=False, curves={})
    power = {"gpus": {"0": {
        "available": True, "decoupled": False, "alignment_confidence": "ok",
        "run_power_w": {"peak_w": 500.0, "mean_w": 300.0, "limit_w": 1000.0},
    }}}
    summary = {"power": power}
    m0 = dm.extract_gpu(g0, summary)
    m1 = dm.extract_gpu(g1, summary)

    # Global missing_signals stays a union across cards, so GPU0 coverage hides GPU1 gaps.
    assert dm.missing_signals([m0]) == []
    assert dm.missing_signals([m0, m1]) == []
    assert dm.confidence_level([m0, m1]) == "same_execution"
    card1_missing = dm.missing_signals([m1])
    assert card1_missing == [
        "hardware_curves", "compute_activity", "compute_share_pct", "sm_clock_mhz",
        "memory_bw_pct", "effective_compute_pct", "power",
    ]
    note = "gpu 1: signals missing relative to global coverage: " + ", ".join(card1_missing)
    assert dm.collect_notes([m0, m1], "same_execution") == [note]

    report = diagnose.diagnose({
        "schema": 1, "code": 0, "kernel": {"name": "k"},
        "per_gpu": [g0, g1], "power": power,
    })
    assert report["schema"] == diagnose.SCHEMA
    assert report["evidence_confidence"] == "same_execution"
    assert report["missing_signals"] == []
    assert report["notes"] == [note]

    # Single card, all-complete, and all-missing cases must not gain coverage notes.
    assert dm.collect_notes([m0], "same_execution") == []
    assert dm.collect_notes([m1], "software_only") == []
    g2 = _gpu(2, curves=curves)
    g2["warp_time"] = g0["warp_time"]
    full_summary = {"power": {"gpus": {
        "0": power["gpus"]["0"], "2": power["gpus"]["0"],
    }}}
    m2 = dm.extract_gpu(g2, full_summary)
    assert dm.collect_notes([m0, m2], "same_execution") == []
    no_hw_a = dm.extract_gpu(_gpu(1, available=False, curves={}), {})
    no_hw_b = dm.extract_gpu(_gpu(2, available=False, curves={}), {})
    assert dm.missing_signals([no_hw_a, no_hw_b]) == dm.missing_signals([no_hw_a])
    assert dm.collect_notes([no_hw_a, no_hw_b], "software_only") == []

    # A signal missing globally is not repeated as a per-card deviation.
    partial_curves = {k: v for k, v in curves.items() if k != "memory_bw_pct"}
    g0_partial = _gpu(0, curves=partial_curves)
    g0_partial["warp_time"] = g0["warp_time"]
    m0_partial = dm.extract_gpu(g0_partial, summary)
    assert dm.missing_signals([m0_partial, m1]) == ["memory_bw_pct"]
    assert dm.collect_notes([m0_partial, m1], "same_execution") == [
        "gpu 1: signals missing relative to global coverage: "
        + ", ".join(s for s in card1_missing if s != "memory_bw_pct")
    ]
