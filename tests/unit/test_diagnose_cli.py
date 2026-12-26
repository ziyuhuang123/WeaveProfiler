"""Unit tests for `pipeline.diagnose_dir` and the read-only `weaveprof diagnose` CLI."""

from __future__ import annotations

import hashlib
import json
import os

from weaveprof.engine import pipeline
from weaveprof.engine.formats.seal import Status, VerifyResult
from weaveprof.engine.formats.vocab import ExitCode
from weaveprof.integrations import cli


def _sample_summary(*, schema=1, code=0):
    return {
        "schema": schema,
        "code": code,
        "kernel": {"name": "gemm_mfma"},
        "per_gpu": [{
            "gpu": 0,
            "kernel_window_us": [0.0, 4197.24],
            "groups": [{"name": "all", "warps": "0-7", "waiting_pct": 0.0}],
            "phases": [{"name": "mma", "category": "compute", "waiting": False, "self_pct": 93.9}],
            "async": [],
            "sm": {"busy_pct": {"min": 95.0, "median": 98.0, "max": 99.0}},
            "hardware": {
                "available": True, "decoupled": False,
                "same_execution": True, "alignment_confidence": "ok",
                "curves": {
                    "tensor_active_pct": {"mean": 58.0, "peak": 62.0},
                    "effective_mfma_pct": {"mean": 43.2, "peak": 46.3},
                    "sm_active_pct": {"mean": 97.7, "peak": 100.0},
                    "memory_bw_pct": {"mean": 20.8, "peak": 41.8},
                    "sm_clock_mhz": {"mean": 1380.0, "peak": 1380.0},
                    "sm_clock_max_mhz": {"mean": 1850.0, "peak": 1850.0},
                },
            },
        }],
        "power": {"gpus": {}},
    }


def _sealed_dir(tmp_path, monkeypatch, *, summary=None, supplied=Status.NOT_CHECKED):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    raw = json.dumps(summary if summary is not None else _sample_summary()).encode("utf-8")
    (out_dir / "summary.json").write_bytes(raw)
    sha = f"sha256:{hashlib.sha256(raw).hexdigest()}"
    ok = VerifyResult(
        produced=Status.OK, supplied=supplied, signature=Status.OK, required=Status.OK,
        changed=(), missing=(), unexpected=(), stale=(), why=None, summary_sha256=sha,
    )
    monkeypatch.setattr(pipeline.seal, "verify", lambda od, sd=None: ok)
    return out_dir, sha


def _snap(d):
    return {
        str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(d.rglob("*")) if p.is_file()
    }


def test_cli_reports_global_warp_time_and_scaled_compute_curves(tmp_path, monkeypatch, capsys):
    summary = _sample_summary()
    gpu = summary["per_gpu"][0]
    gpu["warp_time"] = {
        "total_ns": 79_081_240, "compute_exclusive_ns": 57_934_340, "waiting_union_ns": 3_157_060,
    }
    gpu["hardware"]["curves"] = {"aic_cube_pct": {"mean": 37.4}, "aiv_vec_pct": {"mean": 62.2}}
    out_dir, _ = _sealed_dir(tmp_path, monkeypatch, summary=summary)
    assert cli.main(["diagnose", str(out_dir)]) == ExitCode.PASS
    row = json.loads(capsys.readouterr().out)["observed_metrics"]["per_gpu"][0]
    assert row["compute_share_pct"] == 73.26
    assert row["waiting_pct"] == 3.99
    assert row["compute_active_pct"] == 37.4
    assert row["vec_active_pct"] == 62.2


def test_cli_diagnose_immutability_and_out_guards(tmp_path, monkeypatch, capsys):
    out_dir, _ = _sealed_dir(tmp_path, monkeypatch)
    before = _snap(out_dir)

    assert cli.main(["diagnose", str(out_dir)]) == ExitCode.PASS
    assert _snap(out_dir) == before
    assert json.loads(capsys.readouterr().out)["status"] == "diagnosed"

    # Reject writing inside sealed dir or overwriting existing file
    assert cli.main(["diagnose", str(out_dir), "--out", str(out_dir / "r.json")]) == (
        ExitCode.AGENT_CAN_FIX
    )
    ext = tmp_path / "existing.json"
    ext.write_text("keep", encoding="utf-8")
    assert cli.main(["diagnose", str(out_dir), "--out", str(ext)]) == ExitCode.AGENT_CAN_FIX
    assert ext.read_text(encoding="utf-8") == "keep"

    # Allow writing a brand-new report in a new subdirectory outside sealed dir
    target = tmp_path / "reports" / "nested" / "diag.json"
    assert cli.main(["diagnose", str(out_dir), "--out", str(target)]) == ExitCode.PASS
    assert _snap(out_dir) == before
    assert json.loads(target.read_text(encoding="utf-8"))["status"] == "diagnosed"
    capsys.readouterr()

    # Existing symlink component in parent path (both into out_dir and outside) must be rejected
    if hasattr(os, "symlink"):
        sym_parent = tmp_path / "link_to_out"
        try:
            sym_parent.symlink_to(out_dir, target_is_directory=True)
        except OSError:
            pass
        else:
            rc = cli.main(["diagnose", str(out_dir), "--out", str(sym_parent / "evil.json")])
            assert rc == ExitCode.AGENT_CAN_FIX
            assert _snap(out_dir) == before

        if os.open in os.supports_dir_fd and hasattr(os, "O_DIRECTORY"):
            ext_dir = tmp_path / "real_reports"
            ext_dir.mkdir()
            sym_ext = tmp_path / "sym_reports"
            sym_ext.symlink_to(ext_dir, target_is_directory=True)
            rc_sym = cli.main(["diagnose", str(out_dir), "--out", str(sym_ext / "r.json")])
            assert rc_sym == ExitCode.AGENT_CAN_FIX
            assert not (ext_dir / "r.json").exists()

            not_a_dir = tmp_path / "plain_file"
            not_a_dir.write_text("x", encoding="utf-8")
            rc_nd = cli.main(["diagnose", str(out_dir), "--out", str(not_a_dir / "r.json")])
            assert rc_nd == ExitCode.AGENT_CAN_FIX


def test_cli_diagnose_exit_stop_and_authenticated_seal_binding(tmp_path, monkeypatch, capsys):
    out_dir, _ = _sealed_dir(tmp_path, monkeypatch)

    # Note: no seal.json file even exists on disk — proves diagnose_dir binds strictly to
    # VerifyResult.summary_sha256 from seal.verify() without rereading seal.json!
    assert not (out_dir / "seal.json").exists()
    assert cli.main(["diagnose", str(out_dir)]) == ExitCode.PASS
    capsys.readouterr()

    # Tampering summary.json after seal.verify() produced the digest -> rejected_unsealed + STOP
    (out_dir / "summary.json").write_text(
        json.dumps(_sample_summary(code=0)) + " ", encoding="utf-8"
    )
    rc_tamper = cli.main(["diagnose", str(out_dir)])
    assert rc_tamper == ExitCode.STOP
    assert json.loads(capsys.readouterr().out)["status"] == "rejected_unsealed"

    # VerifyResult without authenticated summary_sha256 -> rejected_unsealed + STOP
    no_digest = VerifyResult(
        produced=Status.OK, supplied=Status.NOT_CHECKED, signature=Status.OK, required=Status.OK,
        changed=(), missing=(), unexpected=(), stale=(), why=None, summary_sha256=None,
    )
    monkeypatch.setattr(pipeline.seal, "verify", lambda od, sd=None: no_digest)
    assert cli.main(["diagnose", str(out_dir)]) == ExitCode.STOP
    assert json.loads(capsys.readouterr().out)["status"] == "rejected_unsealed"

    # --source with stale supplied half (using MATCHING summary digest) -> STOP + source note
    cur_sha = f"sha256:{hashlib.sha256((out_dir / 'summary.json').read_bytes()).hexdigest()}"
    stale = VerifyResult(
        produced=Status.OK, supplied=Status.DIFFERS, signature=Status.OK, required=Status.OK,
        changed=(), missing=(), unexpected=(), stale=("k.cu",), why="sources changed",
        summary_sha256=cur_sha,
    )
    monkeypatch.setattr(pipeline.seal, "verify", lambda od, sd=None: stale)
    assert cli.main(["diagnose", str(out_dir), "--source", str(tmp_path)]) == ExitCode.STOP
    stale_rep = json.loads(capsys.readouterr().out)
    assert stale_rep["status"] == "rejected_unsealed"
    assert any("supplied sources" in n for n in stale_rep["notes"])

    # Output-write race error after rejected_unsealed MUST preserve ExitCode.STOP (never 1)
    race_target = tmp_path / "race_out.json"

    def _fail_exists(target, od, text):
        raise FileExistsError("raced")

    monkeypatch.setattr(cli, "_write_report_outside", _fail_exists)
    rc_race = cli.main(
        ["diagnose", str(out_dir), "--source", str(tmp_path), "--out", str(race_target)]
    )
    assert rc_race == ExitCode.STOP
    assert json.loads(capsys.readouterr().out)["status"] == "rejected_unsealed"

    # --allow-unsealed bypasses seal check and records an explicit note
    assert cli.main(["diagnose", str(out_dir), "--allow-unsealed"]) == ExitCode.PASS
    rep = json.loads(capsys.readouterr().out)
    assert rep["status"] == "diagnosed"
    assert any("bypassed" in n for n in rep["notes"])

    # Unsupported schema with --allow-unsealed still returns rejected_unsealed + STOP
    (out_dir / "summary.json").write_text(json.dumps(_sample_summary(schema=2)), encoding="utf-8")
    assert cli.main(["diagnose", str(out_dir), "--allow-unsealed"]) == ExitCode.STOP
    assert json.loads(capsys.readouterr().out)["status"] == "rejected_unsealed"
