"""Unit tests for Correctness CI and Performance CI gating (`weaveprof gate`)."""

import json
from typing import Any

import pytest

from weaveprof.engine import checks, pipeline
from weaveprof.engine.formats import policy as policy_format
from weaveprof.engine.formats.seal import Status, VerifyResult
from weaveprof.engine.formats.vocab import ExitCode
from weaveprof.integrations import cli


def _ok_verify() -> VerifyResult:
    return VerifyResult(
        produced=Status.OK,
        supplied=Status.OK,
        signature=Status.OK,
        required=Status.OK,
        changed=(),
        missing=(),
        unexpected=(),
        stale=(),
        why=None,
    )


def _summary(
    *,
    code: int = 0,
    orig_us: float = 2400.0,
    eff_compute: float = 72.0,
    mem_bw: float = 50.0,
    wait_pct: float = 12.0,
    sm_min: float = 95.0,
    sm_max: float = 100.0,
    clock_mhz: float = 1900.0,
    clock_max_mhz: float = 2032.0,
    power_peak_w: float = 420.0,
    power_mean_w: float = 350.0,
    power_limit_w: float = 1100.0,
    occ_orig: int = 5,
    occ_inst: int = 5,
    main_orig: int = 6,
    main_inst: int = 6,
    loop_spills: int = 0,
    phase_count: int = 1000,
    phase_role: str = "compute",
    gpu_windows: list[list[float]] | None = None,
) -> dict[str, Any]:
    windows = gpu_windows or [[0.0, orig_us]]
    per_gpu = []
    for idx, win in enumerate(windows):
        per_gpu.append(
            {
                "gpu": idx,
                "kernel_window_us": win,
                "groups": [{"name": "compute", "warps": "0-7", "waiting_pct": wait_pct}],
                "phases": [
                    {
                        "name": "wait",
                        "role": phase_role,
                        "waiting": True,
                        "self_pct": wait_pct,
                        "count": phase_count,
                    }
                ],
                "sm": {"busy_pct": {"min": sm_min, "median": 98.0, "max": sm_max}},
                "hardware": {
                    "available": True,
                    "curves": {
                        "effective_tensor_pct": {"mean": eff_compute, "peak": eff_compute + 5.0},
                        "memory_bw_pct": {"mean": mem_bw, "peak": mem_bw + 8.0},
                        "sm_clock_mhz": {"mean": clock_mhz, "peak": clock_mhz + 20.0},
                        "sm_clock_max_mhz": {"mean": clock_max_mhz, "peak": clock_max_mhz},
                    },
                },
            }
        )
    return {
        "schema": 1,
        "code": code,
        "kernel": {"name": "demo_gemm"},
        "env": {"device": "DEV0"},
        "time": {
            "call_us": {"orig_median": orig_us + 20.0, "inst_median": orig_us + 50.0},
            "kernel_us": {"orig": orig_us, "inst": orig_us + 30.0},
            "overhead_pct": {"kernel": 1.25},
        },
        "checks": {
            "output": {"pass": True},
            "records": {"pass": True},
            "overhead": {"pass": True},
            "structure": {
                "pass": True,
                "main_instructions": {"orig": main_orig, "inst": main_inst},
            },
            "occupancy": {"pass": True, "ctas_per_sm": {"orig": occ_orig, "inst": occ_inst}},
        },
        "spill": {"loop_flags": loop_spills, "total_flags": loop_spills},
        "power": {
            "gpus": {
                "0": {
                    "run_power_w": {
                        "peak_w": power_peak_w,
                        "mean_w": power_mean_w,
                        "limit_w": power_limit_w,
                    }
                }
            }
        },
        "per_gpu": per_gpu,
    }


def _orig_timing(summary: dict[str, Any], basis: str, us: float) -> dict[str, Any]:
    """Keep only one original-run timing scope, as summaries of other versions may."""
    t = summary["time"]
    t.pop("call_us" if basis == "kernel" else "kernel_us", None)
    if basis == "kernel":
        t["kernel_us"]["orig"] = us
    else:
        t["call_us"]["orig_median"] = us
    return summary


def _latency_item(res: policy_format.GateResult) -> policy_format.GateCheckItem:
    return next(i for i in res.checks if i.name == "latency_regression")


def test_gate_passes_clean_pr_and_renders_markdown():
    base = _summary(orig_us=2410.0, eff_compute=71.4, wait_pct=14.2)
    cand = _summary(orig_us=2362.0, eff_compute=72.8, wait_pct=12.9)
    res = checks.evaluate_gate(cand, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    assert res.code == ExitCode.PASS and res.passed is True
    assert not res.failed_checks and not res.throttle_suspected
    md = checks.render_markdown(res)
    assert "PASS" in md and "latency_regression" in md and "in_kernel_wait" in md


def test_correctness_ci_blocks_seal_occupancy_spill_and_instruction_drift():
    bad_verify = VerifyResult(
        produced=Status.DIFFERS,
        supplied=Status.OK,
        signature=Status.OK,
        required=Status.OK,
        changed=("summary.json",),
        missing=(),
        unexpected=(),
        stale=(),
        why="summary.json changed",
    )
    cand = _summary(occ_orig=5, occ_inst=4, main_orig=6, main_inst=5, loop_spills=2)
    res = checks.evaluate_gate(cand, bad_verify, policy_format.CiPolicy())
    assert res.code == ExitCode.STOP and res.passed is False
    assert {
        "seal_integrity",
        "occupancy_preserved",
        "main_instructions",
        "loop_spill_budget",
    } <= set(res.failed_checks)


def test_performance_ci_catches_hidden_wait_tail_and_multigpu_skew():
    base = _summary(
        orig_us=2400.0,
        wait_pct=10.0,
        gpu_windows=[[0.0, 2400.0], [0.0, 2500.0]],
    )
    # Total latency only grew +1.5% (passes macro timer!), but wait jumped +7 pp,
    # SM tail dropped to 0.72, and multi-GPU skew worsened to 1.33x.
    cand = _summary(
        orig_us=2436.0,
        wait_pct=17.0,
        sm_min=72.0,
        sm_max=100.0,
        gpu_windows=[[0.0, 2400.0], [0.0, 3192.0]],
    )
    res = checks.evaluate_gate(cand, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    assert res.code == ExitCode.STOP
    assert "latency_regression" not in res.failed_checks
    assert {"in_kernel_wait", "sm_balance", "multi_gpu_skew"} <= set(res.failed_checks)


def test_thermal_power_throttle_triggers_retest_by_default_and_honors_policies():
    base = _summary(orig_us=2400.0, eff_compute=75.0, clock_mhz=1905.0)
    # Identical code throttled by 1100W board power cap (1905 -> 1146 MHz).
    cand = _summary(
        orig_us=3120.0,
        eff_compute=55.4,
        clock_mhz=1146.0,
        power_peak_w=1120.0,
        power_limit_w=1100.0,
    )
    # Default policy ("retest") must NOT blindly pass under throttle.
    retest_res = checks.evaluate_gate(cand, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    assert retest_res.throttle_suspected is True
    assert retest_res.decision == "retest"
    assert retest_res.code == ExitCode.STOP and retest_res.passed is False
    assert "RETEST REQUIRED" in checks.render_markdown(retest_res)

    warn_policy = policy_format.CiPolicy(
        performance=policy_format.PerformancePolicy(throttle_policy="warn")
    )
    warn_res = checks.evaluate_gate(cand, _ok_verify(), warn_policy, baseline=base)
    assert warn_res.decision == "pass"
    assert warn_res.code == ExitCode.PASS and warn_res.passed is True
    assert any("latency_regression" in w for w in warn_res.warnings)

    strict = policy_format.CiPolicy(
        performance=policy_format.PerformancePolicy(throttle_policy="fail")
    )
    fail_res = checks.evaluate_gate(cand, _ok_verify(), strict, baseline=base)
    assert fail_res.decision == "block" and fail_res.code == ExitCode.STOP
    assert "latency_regression" in fail_res.failed_checks


def test_missing_power_peak_is_shown_as_unmeasured_and_never_presumed_at_the_cap():
    # Same low clock on both sides (no clock drop) with mean power near the limit:
    # only a measured peak at the cap may suspect throttling.
    base = _summary(clock_mhz=1700.0)
    capped = _summary(
        clock_mhz=1700.0, power_peak_w=1120.0, power_mean_w=1050.0, power_limit_w=1100.0
    )
    capped_res = checks.evaluate_gate(capped, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    assert capped_res.throttle_suspected is True and capped_res.decision == "retest"

    cand = _summary(clock_mhz=1700.0, power_mean_w=1050.0, power_limit_w=1100.0)
    del cand["power"]["gpus"]["0"]["run_power_w"]["peak_w"]
    res = checks.evaluate_gate(cand, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    env = next(i for i in res.checks if i.name == "clock_and_power")
    assert res.throttle_suspected is False and res.throttle_reason is None
    assert env.status == "pass" and res.decision == "pass" and res.code == ExitCode.PASS
    assert env.measured["cand_power_peak_w"] is None
    assert "1050W" in (env.candidate or "") and "peak n/a/1100W" in (env.candidate or "")
    assert "not measured" in (env.detail or "")
    assert "power hit" not in (env.detail or "")
    md = checks.render_markdown(res)
    assert "peak n/a/1100W" in md and "PASS" in md


def test_cross_revision_probe_correspondence_catches_silent_semantic_shift():
    # Two individually admissible profiles A(P0) & A(P1) where candidate's named
    # "wait" region silently drifted to cover only half the loop iterations (count 1000->500),
    # making wait_pct look 50% better (-6 pp fake speedup!). D3 must refuse comparison.
    base = _summary(orig_us=2400.0, wait_pct=12.0, phase_count=1000)
    cand = _summary(orig_us=2400.0, wait_pct=6.0, phase_count=500)
    res = checks.evaluate_gate(cand, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    assert res.decision == "inconclusive"
    assert res.code == ExitCode.STOP and res.passed is False
    assert "wait" in res.incomparable_regions
    assert "INCONCLUSIVE" in checks.render_markdown(res)


def test_latency_prefers_the_common_kernel_basis_when_both_sides_traced_it():
    base = _summary(orig_us=2400.0)
    base["time"]["call_us"]["orig_median"] = 5000.0
    cand = _summary(orig_us=2400.0)
    cand["time"]["call_us"]["orig_median"] = 2600.0
    res = checks.evaluate_gate(cand, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    lat = _latency_item(res)
    assert res.decision == "pass" and lat.status == "pass"
    assert lat.measured["basis"] == "kernel"
    assert lat.measured["baseline_us"] == 2400.0 and lat.measured["candidate_us"] == 2400.0
    assert lat.measured["delta_pct"] == 0.0

    # A real kernel regression still blocks while the call timings look flat.
    slower = _summary(orig_us=2600.0)
    slower["time"]["call_us"]["orig_median"] = 2600.0
    res2 = checks.evaluate_gate(slower, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    lat2 = _latency_item(res2)
    assert res2.decision == "block" and lat2.status == "fail"
    assert lat2.measured["basis"] == "kernel"


def test_latency_uses_the_common_call_basis_and_labels_it_in_measured():
    base = _orig_timing(_summary(), "call", 2600.0)
    cand = _orig_timing(_summary(), "call", 2600.0)
    res = checks.evaluate_gate(cand, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    lat = _latency_item(res)
    assert res.decision == "pass" and lat.status == "pass"
    assert lat.measured["basis"] == "call"
    assert lat.measured["baseline_us"] == 2600.0 and lat.measured["candidate_us"] == 2600.0

    worse = _orig_timing(_summary(), "call", 2800.0)
    res2 = checks.evaluate_gate(worse, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    lat2 = _latency_item(res2)
    assert res2.decision == "block" and lat2.status == "fail"
    assert lat2.measured["basis"] == "call" and lat2.measured["delta_pct"] == 7.692


def test_candidate_with_only_call_timings_is_not_a_false_kernel_regression():
    # The baseline traced the kernel (2400 us) and timed the whole call (2600 us); the
    # candidate only reports the call. Kernel against call invented a +8.3% regression.
    base = _summary(orig_us=2400.0)
    base["time"]["call_us"]["orig_median"] = 2600.0
    cand = _orig_timing(_summary(orig_us=2400.0), "call", 2600.0)
    res = checks.evaluate_gate(cand, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    lat = _latency_item(res)
    assert res.decision == "pass" and res.code == ExitCode.PASS
    assert lat.status == "pass" and lat.measured["basis"] == "call"
    assert lat.measured["delta_pct"] == 0.0

    # Mirror image: the baseline only timed the call, the candidate traced both.
    res2 = checks.evaluate_gate(base, _ok_verify(), policy_format.CiPolicy(), baseline=cand)
    assert res2.decision == "pass" and _latency_item(res2).measured["basis"] == "call"


@pytest.mark.parametrize(
    ("base_basis", "base_us", "cand_basis", "cand_us"),
    [("kernel", 2400.0, "call", 2600.0), ("call", 2600.0, "kernel", 2400.0)],
)
def test_latency_is_incomparable_when_the_sides_timed_different_scopes(
    base_basis: str, base_us: float, cand_basis: str, cand_us: float
):
    base = _orig_timing(_summary(), base_basis, base_us)
    cand = _orig_timing(_summary(), cand_basis, cand_us)
    res = checks.evaluate_gate(cand, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    assert res.decision == "inconclusive"
    assert res.code == ExitCode.STOP and res.passed is False
    assert "latency_regression" not in res.failed_checks
    lat = _latency_item(res)
    assert lat.status == "incomparable"
    assert lat.measured["basis"] is None
    assert lat.measured["baseline_basis"] == base_basis
    assert lat.measured["candidate_basis"] == cand_basis
    assert lat.measured["baseline_us"] == base_us and lat.measured["candidate_us"] == cand_us
    assert "delta_pct" not in lat.measured
    assert any("latency_regression" in w for w in res.warnings)
    md = checks.render_markdown(res)
    assert "INCONCLUSIVE" in md and "INCOMPARABLE" in md


@pytest.mark.parametrize("missing", ["both", "baseline", "candidate"])
def test_latency_without_timings_keeps_the_current_skip_behavior(missing: str):
    base, cand = _summary(), _summary()
    for summary in {"both": (base, cand), "baseline": (base,), "candidate": (cand,)}[missing]:
        summary["time"].pop("kernel_us", None)
        summary["time"].pop("call_us", None)
    res = checks.evaluate_gate(cand, _ok_verify(), policy_format.CiPolicy(), baseline=base)
    assert all(i.name != "latency_regression" for i in res.checks)
    assert res.decision == "pass" and res.code == ExitCode.PASS


def test_cli_gate_writes_markdown_and_blocks_inside_artifact_dir(tmp_path, monkeypatch, capsys):
    src = tmp_path / "src"
    out = tmp_path / "out"
    base = tmp_path / "base"
    src.mkdir()
    out.mkdir()
    base.mkdir()
    (out / "summary.json").write_text(json.dumps(_summary(orig_us=2400.0)), encoding="utf-8")
    (base / "summary.json").write_text(json.dumps(_summary(orig_us=2400.0)), encoding="utf-8")
    monkeypatch.setattr(pipeline.seal, "verify", lambda d, s=None: _ok_verify())

    md_ok = tmp_path / "pr_comment.md"
    rc = cli.main(
        ["gate", str(out), str(src), "--baseline", str(base), "--markdown", str(md_ok)]
    )
    assert rc == ExitCode.PASS
    assert md_ok.is_file() and "PASS" in md_ok.read_text(encoding="utf-8")
    last_line = capsys.readouterr().out.strip().splitlines()[-1]
    assert json.loads(last_line)["passed"] is True

    # Writing markdown inside a sealed artifact directory must be refused.
    rc_bad = cli.main(["gate", str(out), str(src), "--markdown", str(out / "bad.md")])
    assert rc_bad == ExitCode.STOP
