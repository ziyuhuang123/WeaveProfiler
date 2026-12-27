"""Regression tests for UUID hardware-index matching and diagnose_dir input cleanup."""

from __future__ import annotations

import json
from types import SimpleNamespace

from weaveprof.engine import pipeline


def _match(procs, hw_uuids, samples=None):
    processes = {
        gpu: SimpleNamespace(result={"device": {"uuid": uuid}})
        for gpu, uuid in procs.items()
    }
    hw = SimpleNamespace(
        uuids=hw_uuids, samples={0: []} if samples is None else samples
    )
    return pipeline._match_hardware_indices(processes, processes, hw)


def test_exact_matches_win_and_suffix_matches_require_no_exact_match():
    assert _match({"0": "bbbb"}, {1: "aaaa1111bbbb", 2: "bbbb"}) == {"0": 2}
    assert _match({"0": "bbbb"}, {1: "aaaa1111bbbb", 2: "cccc"}) == {"0": 1}
    assert _match({"0": "aaaa", "1": "bbbb"}, {0: "xaaaa", 1: "ybbbb"}) == {
        "0": 0, "1": 1
    }


def test_ambiguous_or_duplicate_candidates_are_rejected_regardless_of_order():
    for uuids in ({0: "uu", 1: "uu", 2: "xxuu"}, {2: "xxuu", 1: "uu", 0: "uu"}):
        assert _match({"0": "uu"}, uuids) == {"0": None}
    for uuids in ({0: "aaaabbbb", 1: "ccccbbbb"}, {1: "ccccbbbb", 0: "aaaabbbb"}):
        assert _match({"0": "bbbb"}, uuids) == {"0": None}


def test_shared_index_keeps_only_a_single_exact_matcher():
    hw = {0: "full-uuid-aaaa", 1: "other"}
    assert _match({"0": "aaaa", "1": "full-uuid-aaaa"}, hw) == {"0": None, "1": 0}
    assert _match({"0": "full-uuid-aaaa", "1": "full-uuid-aaaa"}, hw) == {
        "0": None, "1": None
    }
    assert _match({"0": "aaaa", "1": "aaaa"}, hw) == {"0": None, "1": None}
    assert _match({"0": "aaaa", "1": "aaaa", "2": "full-uuid-aaaa"}, hw) == {
        "0": None, "1": None, "2": 0
    }
    assert _match({"0": "full-uuid-aaaa", "1": "full-uuid-aaaa", "2": "aaaa"}, hw) == {
        "0": None, "1": None, "2": None
    }


def test_fallback_only_for_single_timeline_without_a_uuid_match():
    assert pipeline._match_hardware_indices({}, {"0": object()}, None) == {"0": None}
    assert _match({"0": ""}, {0: "aaaa"}) == {"0": 0}
    assert _match({"0": ""}, {}, samples={3: []}) == {"0": 3}
    assert _match({"0": "bbbb"}, {0: "aaaa"}) == {"0": None}
    assert _match({"0": ""}, {0: "aaaa"}, samples={0: [], 1: []}) == {"0": None}
    assert _match({"0": "", "1": ""}, {0: "aaaa"}) == {"0": None, "1": None}


def test_diagnose_dir_ignores_probe_json_and_passes_only_summary(tmp_path, monkeypatch):
    out = tmp_path / "out"
    (out / "input").mkdir(parents=True)
    (out / "input" / "probe.json").write_text("{broken", encoding="utf-8")
    summary = {"schema": 1, "code": 0, "kernel": {"name": "k"}, "per_gpu": []}
    (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    calls = []

    def read_bytes(path):
        assert path.name != "probe.json", "diagnose_dir must not read probe.json"
        return path.read_bytes()

    def diagnose(given, *args):
        calls.append((given, args))
        return {"notes": []}

    monkeypatch.setattr(pipeline, "_read_regular_bytes", read_bytes)
    monkeypatch.setattr(pipeline.diagnose, "diagnose", diagnose)
    report = pipeline.diagnose_dir(out, require_seal=False)
    assert calls == [(summary, ())]
    assert report["notes"] == ["seal verification bypassed by caller (require_seal=False)"]
