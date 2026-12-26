"""Unit tests for the deterministic bottleneck diagnosis engine."""

from __future__ import annotations

import json

from weaveprof.engine import diagnose


def _gpu(
    gid=0, *, curves=None, available=True, decoupled=False, same_exec=True,
    align="ok", phases=None, groups=None, async_ops=None, sm=None, window=(0.0, 1000.0),
    warp_time=None,
):
    return {
        "gpu": gid,
        "kernel_window_us": list(window) if window is not None else None,
        "groups": (
            groups if groups is not None
            else [{"name": "all", "warps": "0-7", "waiting_pct": 0.0}]
        ),
        "phases": phases or [],
        **({"warp_time": warp_time} if warp_time is not None else {}),
        "async": async_ops or [],
        "sm": sm or {"busy_pct": {"min": 95.0, "median": 98.0, "max": 99.0}},
        "hardware": {
            "available": available, "decoupled": decoupled,
            "same_execution": same_exec, "alignment_confidence": align,
            "curves": curves or {},
        },
    }


def _summary(per_gpu, *, schema=1, code=0, power=None, name="k"):
    return {"schema": schema, "code": code, "kernel": {"name": name},
            "per_gpu": per_gpu, "power": {"gpus": power or {}}}


def _find(report, tp, sub=None):
    return [
        c for c in report["candidates"]
        if c["type"] == tp and (sub is None or c["subtype"] == sub)
    ]


def _b300_cublas():
    return _summary(
        [_gpu(
            curves={
                "tensor_active_pct": {"mean": 98.0, "peak": 100.0},
                "effective_tensor_pct": {"mean": 55.4, "peak": 79.0},
                "sm_active_pct": {"mean": 98.2, "peak": 100.0},
                "memory_bw_pct": {"mean": 42.3, "peak": 59.0},
                "sm_clock_mhz": {"mean": 1146.0, "peak": 1605.0},
                "sm_clock_max_mhz": {"mean": 2032.0, "peak": 2032.0},
            },
            decoupled=True, same_exec=False, window=(0.0, 78473.9),
            phases=[
                {"name": "mma_mainloop", "category": "compute", "waiting": False, "self_pct": 94.0}
            ],
        )],
        power={"0": {"available": True, "decoupled": True, "alignment_confidence": "ok",
                     "run_power_w": {"peak_w": 1487.0, "mean_w": 315.0, "limit_w": 1100.0}}},
        name="nvjet_sm103_cublas",
    )


def _mi308x_mfma():
    return _summary(
        [_gpu(
            curves={
                "tensor_active_pct": {"mean": 58.0, "peak": 62.0},
                "effective_mfma_pct": {"mean": 43.2, "peak": 46.3},
                "sm_active_pct": {"mean": 97.7, "peak": 100.0},
                "memory_bw_pct": {"mean": 20.8, "peak": 41.8},
                "sm_clock_mhz": {"mean": 1380.0, "peak": 1380.0},
                "sm_clock_max_mhz": {"mean": 1850.0, "peak": 1850.0},
            },
            window=(0.0, 4197.24),
            phases=[{"name": "mma", "category": "compute", "waiting": False, "self_pct": 93.9}],
        )],
        name="gemm_mfma",
    )


def _ascend_catlass():
    return _summary(
        [_gpu(
            curves={"aic_mac_ratio": {"mean": 68.0, "peak": 72.0},
                    "memory_bw_pct": {"mean": 31.0, "peak": 40.0}},
            window=(0.0, 53300.0),
            phases=[
                {"name": "l1_to_l0_copy", "category": "memory", "waiting": False, "self_pct": 88.3},
                {"name": "cube_mmad", "category": "compute", "waiting": False, "self_pct": 11.7},
            ],
        )],
        name="catlass_gemm_18432",
    )


def test_real_hardware_fixtures():
    b300 = diagnose.diagnose(_b300_cublas())
    assert b300["status"] == "diagnosed" and b300["evidence_confidence"] == "decoupled_cross_run"
    pc = _find(b300, "power_clock_throttled")
    assert pc and pc[0]["severity"] == "high"
    assert any(e["hypothesis"] == "raw_active_alone_proves_full_throughput"
               for e in pc[0]["excluded_explanations"])

    amd = diagnose.diagnose(_mi308x_mfma())
    assert amd["status"] == "diagnosed" and amd["evidence_confidence"] == "same_execution"
    assert _find(amd, "power_clock_throttled", "clock_below_max")

    asc = diagnose.diagnose(_ascend_catlass())
    mc = _find(asc, "memory_or_conflict_bound", "on_chip_memory_or_conflict")
    assert mc and any(
        e["hypothesis"] == "hbm_bandwidth_wall" for e in mc[0]["excluded_explanations"]
    )


def test_detector_families_and_exclusions():
    r_lds = diagnose.diagnose(_summary([_gpu(curves={
        "sm_active_pct": {"mean": 99.1}, "effective_mfma_pct": {"mean": 5.4},
        "memory_bw_pct": {"mean": 5.5},
    })]))
    mc = _find(r_lds, "memory_or_conflict_bound", "on_chip_memory_or_conflict")
    assert mc and {e["hypothesis"] for e in mc[0]["excluded_explanations"]} == {
        "hbm_bandwidth_wall", "compute_saturated_by_instructions"
    }

    r_hbm = diagnose.diagnose(_summary([_gpu(curves={
        "memory_bw_pct": {"mean": 88.0}, "effective_tensor_pct": {"mean": 22.0},
    })]))
    assert _find(r_hbm, "memory_or_conflict_bound", "hbm_bandwidth_bound")[0]["severity"] == "high"

    async_ops = [{"name": "tma", "consumers": [
        {"exposed_wait": {"share_of_group_pct": 12.0}, "in_flight": {"mean": 0.5}},
        {"exposed_wait": {"share_of_group_pct": 35.0}, "in_flight": {"mean": 3.0}},
    ]}]
    r_sw = diagnose.diagnose(_summary([_gpu(
        curves={"effective_tensor_pct": {"mean": 30.0}}, async_ops=async_ops,
        groups=[{"name": "all", "warps": "0-7", "waiting_pct": 0.0}],
    )]))
    sw = _find(r_sw, "sync_wait_bound")
    assert sw and sw[0]["evidence"]["async_paired_in_flight_depth"] == 3.0

    g0 = _gpu(0, available=False, window=(0.0, 1000.0))
    g1 = _gpu(1, available=False, window=(0.0, 1450.0))
    ra, rb = diagnose.diagnose(_summary([g0, g1])), diagnose.diagnose(_summary([g1, g0]))
    assert _find(ra, "load_imbalance", "multi_gpu_skew") and ra == rb

    r_vec = diagnose.diagnose(_summary([_gpu(
        curves={"aiv_vec_ratio": {"mean": 82.0}, "sm_clock_mhz": {"mean": 1800.0},
                "sm_clock_max_mhz": {"mean": 1850.0}, "memory_bw_pct": {"mean": 25.0}},
        phases=[{"name": "vec_add", "category": "compute", "waiting": False, "self_pct": 85.0}],
        warp_time={"total_ns": 100, "compute_exclusive_ns": 85, "waiting_union_ns": 0},
    )]))
    assert _find(r_vec, "compute_bound", "vector_compute_roof")


def test_compute_needs_measured_time_and_reports_the_observed_curve():
    gpu = _gpu(
        curves={
            "aiv_vec_pct": {"mean": 82.0}, "sm_clock_mhz": {"mean": 1800.0},
            "sm_clock_max_mhz": {"mean": 1850.0},
        },
        phases=[{"name": "vec", "category": "compute", "self_pct": 90.0}],
    )
    unknown = diagnose.diagnose(_summary([gpu]))
    assert not _find(unknown, "compute_bound")
    assert unknown["observed_metrics"]["per_gpu"][0]["compute_share_pct"] is None
    gpu["warp_time"] = {"total_ns": 100, "compute_exclusive_ns": 85, "waiting_union_ns": 0}
    report = diagnose.diagnose(_summary([gpu]))
    candidate = _find(report, "compute_bound", "vector_compute_roof")[0]
    assert candidate["quantified_indicator"]["metric"] == "aiv_vec_pct"
    assert candidate["evidence"]["compute_share_pct"] == 85.0


def test_mixed_matrix_vector_isolation_and_suppression_fixes():
    # Mixed matrix=0 / vector=90 at nominal clocks -> vector_compute_roof, NO false conflict!
    r_mix = diagnose.diagnose(_summary([_gpu(
        curves={
            "aic_mac_ratio": {"mean": 0.0}, "aiv_vec_ratio": {"mean": 90.0},
            "sm_active_pct": {"mean": 98.0}, "memory_bw_pct": {"mean": 20.0},
            "sm_clock_mhz": {"mean": 1800.0}, "sm_clock_max_mhz": {"mean": 1850.0},
        },
        phases=[{"name": "vec_op", "category": "compute", "waiting": False, "self_pct": 80.0}],
        warp_time={"total_ns": 100, "compute_exclusive_ns": 80, "waiting_union_ns": 0},
    )]))
    assert _find(r_mix, "compute_bound", "vector_compute_roof")
    assert not _find(r_mix, "memory_or_conflict_bound")

    # Aligned power_at_limit without hardware curves must NOT be discarded as insufficient_evidence
    # AND rejected phase hardware must NOT be consulted when choosing affected_phases
    r_pwr = diagnose.diagnose(_summary(
        [_gpu(
            available=True, align="rejected",
            curves={"sm_clock_mhz": {"mean": 500.0}, "sm_clock_max_mhz": {"mean": 1800.0}},
            phases=[
                {
                    "name": "p_good",
                    "hardware": {"sm_clock_mhz": 1800.0, "sm_clock_max_mhz": 1800.0},
                },
                {
                    "name": "p_bad",
                    "hardware": {"sm_clock_mhz": 500.0, "sm_clock_max_mhz": 1800.0},
                },
            ],
        )],
        power={"0": {"available": True, "decoupled": False, "alignment_confidence": "ok",
                     "run_power_w": {"peak_w": 1080.0, "limit_w": 1100.0}}},
    ))
    assert r_pwr["status"] == "diagnosed"
    pc = _find(r_pwr, "power_clock_throttled", "power_at_limit")
    assert pc and pc[0]["affected_phases"] == ["p_good", "p_bad"]

    # SM busy 5/95/100 without hardware curves must NOT be discarded by has_strong_software
    r_sp = diagnose.diagnose(_summary([_gpu(
        available=False, sm={"busy_pct": {"min": 5.0, "median": 95.0, "max": 100.0}}
    )]))
    assert r_sp["status"] == "diagnosed"
    imb = _find(r_sp, "load_imbalance", "sm_busy_skew")
    assert imb and imb[0]["severity"] == "high"

    # Missing waits must NOT fabricate sync_wait_bound exclusion in compute_bound
    r_nowait = diagnose.diagnose(_summary([_gpu(
        groups=[{"name": "all", "warps": "0-7"}],
        curves={"effective_tensor_pct": {"mean": 80.0}, "sm_clock_mhz": {"mean": 1800.0},
                "sm_clock_max_mhz": {"mean": 1850.0}, "memory_bw_pct": {"mean": 20.0}},
        phases=[{"name": "mma", "category": "compute", "waiting": False, "self_pct": 85.0}],
        warp_time={"total_ns": 100, "compute_exclusive_ns": 85, "waiting_union_ns": None},
    )]))
    cb = _find(r_nowait, "compute_bound", "compute_roof")
    assert cb and cb[0]["evidence"]["waiting_pct"] is None
    assert all(e["hypothesis"] != "sync_wait_bound" for e in cb[0]["excluded_explanations"])

    # Two equal warp groups at 30% compute each -> weighted 30% < 50%, NO false compute_bound
    r_two = diagnose.diagnose(_summary([_gpu(
        groups=[{"name": "g0", "warps": "0-3", "waiting_pct": 0.0},
                {"name": "g1", "warps": "4-7", "waiting_pct": 0.0}],
        curves={"effective_tensor_pct": {"mean": 80.0}, "sm_clock_mhz": {"mean": 1800.0},
                "sm_clock_max_mhz": {"mean": 1850.0}},
        phases=[
            {"name": "c0", "category": "compute", "warps": "0-3", "self_pct": 30.0,
             "denominator_ns": 100, "exclusive_ns": 30},
            {"name": "c1", "category": "compute", "warps": "4-7", "self_pct": 30.0,
             "denominator_ns": 100, "exclusive_ns": 30},
        ],
    )]))
    assert not _find(r_two, "compute_bound")
    assert r_two["observed_metrics"]["per_gpu"][0]["compute_share_pct"] == 30.0


def test_security_schema_and_honesty_invariants():
    # Rejects unsupported schema, bool schema, bool code, and non-zero code
    assert diagnose.diagnose(_summary([_gpu()], schema=2))["status"] == "rejected_unsealed"
    assert diagnose.diagnose(_summary([_gpu()], schema=True))["status"] == "rejected_unsealed"
    assert diagnose.diagnose(_summary([_gpu()], code=False))["status"] == "rejected_unsealed"
    assert diagnose.diagnose(_summary([_gpu()], code=1))["status"] == "rejected_unsealed"

    # Malformed top-level per_gpu and nested objects never raise uncaught exceptions
    r_bad = diagnose.diagnose({"schema": 1, "code": 0, "per_gpu": "bad", "power": 123})
    assert r_bad["status"] == "insufficient_evidence"

    # Rejects unavailable / alignment-rejected hardware curves
    r_rej = diagnose.diagnose(_summary([_gpu(
        available=True, align="rejected",
        curves={"sm_clock_mhz": {"mean": 500.0}, "sm_clock_max_mhz": {"mean": 1800.0}},
    )]))
    assert r_rej["status"] == "insufficient_evidence" and r_rej["candidates"] == []

    # Never excludes HBM wall when memory_bw_pct is unmeasured
    r_nobw = diagnose.diagnose(_summary([_gpu(
        curves={"sm_active_pct": {"mean": 96.0}, "effective_tensor_pct": {"mean": 20.0}}
    )]))
    mc = _find(r_nobw, "memory_or_conflict_bound", "on_chip_memory_or_conflict")[0]
    assert all(e["hypothesis"] != "hbm_bandwidth_wall" for e in mc["excluded_explanations"])

    # Unavailable process-scope power never triggers throttling and never downgrades confidence
    r_pw = diagnose.diagnose(_summary(
        [_gpu(curves={"sm_clock_mhz": {"mean": 1800.0}, "sm_clock_max_mhz": {"mean": 1850.0}})],
        power={"0": {"available": False, "decoupled": True, "alignment_confidence": "low",
                     "run_power_w": {"peak_w": 1500.0, "limit_w": 1100.0}}},
    ))
    assert not _find(r_pw, "power_clock_throttled")
    assert r_pw["evidence_confidence"] == "same_execution"

    # Word-boundary staging tokenizer (payload != load)
    r_pay = diagnose.diagnose(_summary([_gpu(
        curves={"memory_bw_pct": {"mean": 10.0}},
        phases=[
            {"name": "payload_compute", "category": "compute", "waiting": False, "self_pct": 90.0}
        ],
    )]))
    assert not _find(r_pay, "memory_or_conflict_bound")

    # Power-only trigger at nominal clocks (1800/1800/1800, 98% limit) -> power_at_limit (NOT clock)
    r_pnom = diagnose.diagnose(_summary(
        [_gpu(curves={
            "sm_clock_mhz": {"mean": 1800.0, "peak": 1800.0},
            "sm_clock_max_mhz": {"mean": 1800.0, "peak": 1800.0},
        })],
        power={"0": {"available": True, "decoupled": False, "alignment_confidence": "ok",
                     "run_power_w": {"peak_w": 980.0, "limit_w": 1000.0}}},
    ))
    pc_nom = _find(r_pnom, "power_clock_throttled", "power_at_limit")
    assert pc_nom and pc_nom[0]["quantified_indicator"]["value"] == 98.0

    # Partial or malformed group wait list ([valid, None]) -> NO sync_wait_bound exclusion
    for bad_groups in (
        [{"name": "g0", "warps": "0-3", "waiting_pct": 0.0}, {"name": "g1", "warps": "4-7"}],
        [{"name": "g0", "warps": "0-3", "waiting_pct": 0.0}, None],
    ):
        r_part = diagnose.diagnose(_summary([_gpu(
            groups=bad_groups,
            curves={"effective_tensor_pct": {"mean": 80.0}, "sm_clock_mhz": {"mean": 1800.0},
                    "sm_clock_max_mhz": {"mean": 1850.0}, "memory_bw_pct": {"mean": 20.0}},
            phases=[{"name": "mma", "category": "compute", "waiting": False, "self_pct": 85.0}],
            warp_time={"total_ns": 100, "compute_exclusive_ns": 85, "waiting_union_ns": None},
        )]))
        cb_part = _find(r_part, "compute_bound", "compute_roof")
        assert cb_part and all(
            e["hypothesis"] != "sync_wait_bound" for e in cb_part[0]["excluded_explanations"]
        )

    # Non-finite values in kernel.name / gpu / curves & unicode warps stay JSON-safe
    r_nan = diagnose.diagnose(_summary(
        [_gpu(
            gid=float("inf"),
            curves={"sm_clock_mhz": {"mean": float("nan")},
                    "sm_clock_max_mhz": {"mean": float("inf")}},
            phases=[{"name": "c", "category": "compute", "warps": "²", "self_pct": 50.0}],
        )],
        name=float("inf"),
    ))
    assert r_nan["kernel"] is None
    assert json.dumps(r_nan, allow_nan=False)
