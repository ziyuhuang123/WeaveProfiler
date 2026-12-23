"""Unit tests for `diagnose._metrics` extraction and digest helpers."""

from __future__ import annotations

import hashlib
import json

from weaveprof.engine.diagnose import _metrics as dm


def _gpu(
    gid=0, *, curves=None, available=True, decoupled=False, same_exec=True,
    align="ok", phases=None, groups=None, async_ops=None, sm=None, window=(0.0, 1000.0),
):
    return {
        "gpu": gid,
        "kernel_window_us": list(window) if window is not None else None,
        "groups": groups or [{"name": "all", "warps": "0-7", "waiting_pct": 0.0}],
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

    rej = dm.extract_gpu(
        _gpu(align="rejected", curves={"sm_clock_mhz": {"mean": 500.0}}),
        {"power": {"gpus": {}}},
    )
    assert rej["hw_ok"] is False and rej["clk"] is None

    bad = dm.extract_gpu(
        _gpu(curves={"sm_clock_mhz": {"mean": float("nan")}, "memory_bw_pct": {"mean": True}}),
        {"power": {"gpus": {}}},
    )
    assert bad["clk"] is None and bad["bw"] is None

    assert dm.is_staging({"name": "payload_compute", "category": "compute"}) is False
    assert dm.is_staging({"name": "l1_to_l0_copy", "category": "compute"}) is True
    assert dm.is_staging({"name": "load_tile", "waiting": True}) is False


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


def test_check_summary_digest_binds_exact_bytes(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    raw = b'{"schema":1,"code":0}'
    sha = f"sha256:{hashlib.sha256(raw).hexdigest()}"
    (out / "seal.json").write_text(json.dumps({"files": {"summary.json": sha}}), encoding="utf-8")

    assert dm.check_summary_digest(out, raw) is None
    assert dm.check_summary_digest(out, b'{"schema":1,"code":0,"tampered":true}')
