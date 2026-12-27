"""Regression tests for diagnosis evidence wording and missing-signal reporting."""

from __future__ import annotations

from weaveprof.engine.diagnose import diagnose


def _summary(gpu):
    return {
        "schema": 1,
        "code": 0,
        "kernel": {"name": "evidence_kernel"},
        "per_gpu": [gpu],
        "power": {"gpus": {}},
    }


def _gpu(*, curves=None, available=True, phases=None, sm=None):
    return {
        "gpu": 0,
        "kernel_window_us": [0.0, 1000.0],
        "groups": [{"name": "all", "warps": "0-7", "waiting_pct": 0.0}],
        "phases": phases or [],
        "async": [],
        "sm": sm or {},
        "hardware": {
            "available": available,
            "decoupled": False,
            "same_execution": True,
            "alignment_confidence": "ok",
            "curves": curves or {},
        },
    }


def test_staging_share_only_candidate_describes_staging_and_low_bandwidth():
    report = diagnose(_summary(_gpu(
        curves={"memory_bw_pct": {"mean": 20.0, "peak": 40.0}},
        phases=[
            {"name": "l1_to_l0_copy", "category": "memory", "waiting": False, "self_pct": 80.0},
        ],
    )))

    candidates = [
        c for c in report["candidates"]
        if c["type"] == "memory_or_conflict_bound"
        and c["subtype"] == "on_chip_memory_or_conflict"
    ]
    assert len(candidates) == 1
    indicator = candidates[0]["quantified_indicator"]
    assert indicator["metric"] == "staging_phase_self_pct"
    assert indicator["value"] == 80.0
    assert indicator["unit"] == "percent"
    assert indicator["kind"] == "phase_share_pct"
    note = indicator["note"].lower()
    assert "staging" in note
    assert "low external bandwidth" in note
    assert "busy" not in note
    assert "compute" not in note


def test_insufficient_evidence_keeps_missing_hardware_curves_signal():
    report = diagnose(_summary(_gpu(available=False)))

    assert report["status"] == "insufficient_evidence"
    assert report["candidates"] == []
    assert report["missing_signals"][0] == "hardware_curves"
    assert report["missing_signals"].count("hardware_curves") == 1
    assert any("no usable hardware curves" in note for note in report["notes"])
