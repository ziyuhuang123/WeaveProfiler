"""Unit tests for Correctness CI and Performance CI gating (`weaveprof gate`)."""

import json
from typing import Any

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
    panel_gpus_n: int | None = None,
    omit_panel_gpus: bool = False,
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
        **(
            {
                "shown_in_figure": {
                    "gpu": 0,
                    **(
                        {}
                        if omit_panel_gpus
                        else {"panel_gpus": {"n_gpus": panel_gpus_n or len(windows)}}
                    ),
                }
            }
            if len(windows) > 1
            else {}
        ),
    }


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


def test_correctness_ci_blocks_missing_or_partial_multi_gpu_overview():
    """Multi-GPU runs MUST include Panel (A) covering every observed GPU; missing or
    partial `shown_in_figure.panel_gpus` blocks the correctness gate."""
    cand_missing = _summary(
        orig_us=2400.0,
        gpu_windows=[[0.0, 2400.0], [0.0, 2450.0], [0.0, 2420.0], [0.0, 2460.0]],
        omit_panel_gpus=True,
    )
    res_missing = checks.evaluate_gate(cand_missing, _ok_verify(), policy_format.CiPolicy())
    assert res_missing.code == ExitCode.STOP and res_missing.decision == "block"
    assert "multi_gpu_overview" in res_missing.failed_checks

    cand_partial = _summary(
        orig_us=2400.0,
        gpu_windows=[[0.0, 2400.0], [0.0, 2450.0], [0.0, 2420.0], [0.0, 2460.0]],
        panel_gpus_n=2,
    )
    res_partial = checks.evaluate_gate(cand_partial, _ok_verify(), policy_format.CiPolicy())
    assert res_partial.code == ExitCode.STOP and res_partial.decision == "block"
    assert "multi_gpu_overview" in res_partial.failed_checks

    cand_ok = _summary(
        orig_us=2400.0,
        gpu_windows=[[0.0, 2400.0], [0.0, 2450.0], [0.0, 2420.0], [0.0, 2460.0]],
        panel_gpus_n=4,
    )
    res_ok = checks.evaluate_gate(cand_ok, _ok_verify(), policy_format.CiPolicy())
    assert res_ok.code == ExitCode.PASS and res_ok.passed is True
    assert "multi_gpu_overview" not in res_ok.failed_checks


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
