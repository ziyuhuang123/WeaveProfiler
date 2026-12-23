"""Unit tests for the deterministic bottleneck diagnosis engine and CLI."""

from __future__ import annotations

import hashlib
import json

from weaveprof.engine import diagnose, pipeline
from weaveprof.engine.formats.seal import Status, VerifyResult
from weaveprof.engine.formats.vocab import ExitCode
from weaveprof.integrations import cli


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
            "available": available, "decoupled": decoupled,
            "same_execution": same_exec, "alignment_confidence": align,
            "curves": curves or {},
        },
    }


def _summary(per_gpu, *, code=0, power=None, name="k"):
    return {"schema": 1, "code": code, "kernel": {"name": name},
            "per_gpu": per_gpu, "power": {"gpus": power or {}}}


def _find(report, tp, sub=None):
    return [
        c for c in report["candidates"]
        if c["type"] == tp and (sub is None or c["subtype"] == sub)
    ]


# --- Real-hardware compact summary fixtures (B300 / MI308X / Ascend 910B1) ---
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
    # On-chip conflict (SW busy, low effective MFMA, low HBM)
    r_lds = diagnose.diagnose(_summary([_gpu(curves={
        "sm_active_pct": {"mean": 99.1}, "effective_mfma_pct": {"mean": 5.4},
        "memory_bw_pct": {"mean": 5.5},
    })]))
    mc = _find(r_lds, "memory_or_conflict_bound", "on_chip_memory_or_conflict")
    assert mc and {e["hypothesis"] for e in mc[0]["excluded_explanations"]} == {
        "hbm_bandwidth_wall", "compute_saturated_by_instructions"
    }

    # HBM wall
    r_hbm = diagnose.diagnose(_summary([_gpu(curves={
        "memory_bw_pct": {"mean": 88.0}, "effective_tensor_pct": {"mean": 22.0},
    })]))
    assert _find(r_hbm, "memory_or_conflict_bound", "hbm_bandwidth_bound")[0]["severity"] == "high"

    # Sync wait + paired async depth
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

    # Multi-GPU skew + GPU permutation invariance
    g0 = _gpu(0, available=False, window=(0.0, 1000.0))
    g1 = _gpu(1, available=False, window=(0.0, 1450.0))
    ra, rb = diagnose.diagnose(_summary([g0, g1])), diagnose.diagnose(_summary([g1, g0]))
    assert _find(ra, "load_imbalance", "multi_gpu_skew") and ra == rb

    # Ascend AIV vector compute roof
    r_vec = diagnose.diagnose(_summary([_gpu(
        curves={"aiv_vec_ratio": {"mean": 82.0}, "sm_clock_mhz": {"mean": 1800.0},
                "sm_clock_max_mhz": {"mean": 1850.0}, "memory_bw_pct": {"mean": 25.0}},
        phases=[{"name": "vec_add", "category": "compute", "waiting": False, "self_pct": 85.0}],
    )]))
    assert _find(r_vec, "compute_bound", "vector_compute_roof")


def test_security_and_honesty_invariants():
    # Rejects bool code=False and non-zero code
    assert diagnose.diagnose(_summary([_gpu()], code=False))["status"] == "rejected_unsealed"
    assert diagnose.diagnose(_summary([_gpu()], code=1))["status"] == "rejected_unsealed"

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

    # Unavailable process-scope power never triggers throttling
    r_pw = diagnose.diagnose(_summary(
        [_gpu(curves={"sm_clock_mhz": {"mean": 1800.0}, "sm_clock_max_mhz": {"mean": 1850.0}})],
        power={"0": {"available": False, "alignment_confidence": "low",
                     "run_power_w": {"peak_w": 1500.0, "limit_w": 1100.0}}},
    ))
    assert not _find(r_pw, "power_clock_throttled")

    # Word-boundary staging tokenizer (payload != load)
    r_pay = diagnose.diagnose(_summary([_gpu(
        curves={"memory_bw_pct": {"mean": 10.0}},
        phases=[
            {"name": "payload_compute", "category": "compute", "waiting": False, "self_pct": 90.0}
        ],
    )]))
    assert not _find(r_pay, "memory_or_conflict_bound")

    # Non-finite values stay JSON-safe
    r_nan = diagnose.diagnose(_summary([_gpu(
        curves={"sm_clock_mhz": {"mean": float("nan")}, "sm_clock_max_mhz": {"mean": float("inf")}}
    )]))
    assert json.dumps(r_nan, allow_nan=False)


def _sealed_dir(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    raw = json.dumps(_mi308x_mfma()).encode("utf-8")
    (out_dir / "summary.json").write_bytes(raw)
    sha = f"sha256:{hashlib.sha256(raw).hexdigest()}"
    (out_dir / "seal.json").write_text(
        json.dumps({"files": {"summary.json": sha}}), encoding="utf-8"
    )
    ok = VerifyResult(
        produced=Status.OK, supplied=Status.NOT_CHECKED, signature=Status.OK, required=Status.OK,
        changed=(), missing=(), unexpected=(), stale=(), why=None,
    )
    monkeypatch.setattr(pipeline.seal, "verify", lambda od, sd=None: ok)
    return out_dir


def _snap(d):
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()}


def test_cli_diagnose_seal_immutability_and_out_guards(tmp_path, monkeypatch, capsys):
    out_dir = _sealed_dir(tmp_path, monkeypatch)
    before = _snap(out_dir)

    assert cli.main(["diagnose", str(out_dir)]) == ExitCode.PASS
    assert _snap(out_dir) == before
    assert json.loads(capsys.readouterr().out)["status"] == "diagnosed"

    # Reject writing inside sealed dir or overwriting existing file
    rc_in = cli.main(["diagnose", str(out_dir), "--out", str(out_dir / "r.json")])
    assert rc_in == ExitCode.AGENT_CAN_FIX
    ext = tmp_path / "existing.json"
    ext.write_text("keep", encoding="utf-8")
    assert cli.main(["diagnose", str(out_dir), "--out", str(ext)]) == ExitCode.AGENT_CAN_FIX
    assert ext.read_text(encoding="utf-8") == "keep"

    # Allow writing a brand-new report outside sealed dir
    target = tmp_path / "reports" / "diag.json"
    assert cli.main(["diagnose", str(out_dir), "--out", str(target)]) == ExitCode.PASS
    assert _snap(out_dir) == before
    assert json.loads(target.read_text(encoding="utf-8"))["status"] == "diagnosed"
    capsys.readouterr()

    # Tampered summary bytes vs seal.json files digest -> rejected_unsealed
    (out_dir / "summary.json").write_text(json.dumps(_b300_cublas()), encoding="utf-8")
    rep = pipeline.diagnose_dir(out_dir, require_seal=True)
    assert rep["status"] == "rejected_unsealed"
