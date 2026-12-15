"""goal.json: optional user red-line locks and static probe coverage validation."""

import hashlib
import json

import pytest

from weaveprof.formats import goal, probe
from weaveprof.formats.feedback import Rejected
from weaveprof.formats.vocab import Action, Check

SRC_TEXT = "__global__ void k(float* x) { x[0] = 1.0f; x[1] = 2.0f; }\n"
SRC_HASH = hashlib.sha256(SRC_TEXT.encode()).hexdigest()


def _setup_case(tmp_path, *, regions=None, async_ops=None, launch=None, kernel="k", run_doc=None):
    src = tmp_path / "src"
    inp = tmp_path / "in"
    src.mkdir(parents=True, exist_ok=True)
    inp.mkdir(parents=True, exist_ok=True)
    (src / "k.cu").write_bytes(SRC_TEXT.encode("utf-8"))
    probe_doc = {
        "kernel": kernel,
        "sources": {"k.cu": f"sha256:{SRC_HASH}"},
        "regions": regions
        if regions is not None
        else [
            {"name": "load", "file": "k.cu", "lines": [1, 1], "category": "load"},
            {"name": "compute", "file": "k.cu", "lines": [1, 1], "category": "compute"},
        ],
    }
    if async_ops is not None:
        probe_doc["async"] = async_ops
    if launch is not None:
        probe_doc["launch"] = launch
    (inp / "probe.json").write_text(json.dumps(probe_doc), encoding="utf-8")
    if run_doc is not None:
        (inp / "run.json").write_text(json.dumps(run_doc), encoding="utf-8")
    loaded_probe = probe.load(inp, src)
    return src, inp, loaded_probe


def test_goal_absent_returns_none(tmp_path):
    assert goal.load_optional(tmp_path) is None


@pytest.mark.parametrize("raw", ["{not json", json.dumps({"unknown_key": 1})])
def test_malformed_goal_json_is_user_stop(tmp_path, raw):
    (tmp_path / "goal.json").write_text(raw, encoding="utf-8")
    with pytest.raises(Rejected) as caught:
        goal.load_optional(tmp_path)
    assert all(p.who == "user" and p.action == Action.NONE for p in caught.value.problems)
    assert all(p.where and p.where.startswith("goal.json:") for p in caught.value.problems)


def test_goal_red_line_locks_pass_and_reject_mismatches_as_user_stop(tmp_path):
    src, inp, loaded_probe = _setup_case(tmp_path, run_doc={"build": ["true"]})
    run_sha = hashlib.sha256((inp / "run.json").read_bytes()).hexdigest()

    # Exact match passes (accepts both bare 64-hex and `sha256:`-prefixed digests).
    valid_goal = goal.GoalSpec.model_validate(
        {
            "locked_run_sha256": run_sha,
            "locked_kernel": "k",
            "locked_launch": 0,
            "locked_sources": {"k.cu": f"sha256:{SRC_HASH}"},
            "must_cover": ["load", "compute"],
            "forbid_single_region_only": True,
            "min_warp_coverage_pct": 50.0,
        }
    )
    goal.check_static(valid_goal, loaded_probe, inp, src)

    # Mutated run.json (e.g. agent relaxed tolerance) -> who="user" stop at run.json:
    (inp / "run.json").write_text(
        json.dumps({"build": ["true"], "tolerance": {"rtol": 1.0, "atol": 1.0}}),
        encoding="utf-8",
    )
    with pytest.raises(Rejected) as run_err:
        goal.check_static(valid_goal, loaded_probe, inp, src)
    (p_run,) = run_err.value.problems
    assert p_run.who == "user" and p_run.check == Check.INPUT and p_run.where == "run.json:"

    # Wrong kernel and wrong launch -> both reported with who="user"
    bad_kl = goal.GoalSpec.model_validate({"locked_kernel": "other_k", "locked_launch": 2})
    with pytest.raises(Rejected) as kl_err:
        goal.check_static(bad_kl, loaded_probe, inp, src)
    assert [p.where for p in kl_err.value.problems] == [
        "probe.json:/kernel",
        "probe.json:/launch",
    ]
    assert all(p.who == "user" for p in kl_err.value.problems)

    # Source file changed against locked_sources -> who="user"
    bad_src = goal.GoalSpec.model_validate({"locked_sources": {"k.cu": "sha256:" + "a" * 64}})
    with pytest.raises(Rejected) as src_err:
        goal.check_static(bad_src, loaded_probe, inp, src)
    assert src_err.value.problems[0].who == "user"
    assert src_err.value.problems[0].where == "goal.json:/locked_sources/k.cu"


def test_goal_must_cover_and_single_region_reject_as_agent_fixable(tmp_path):
    src, inp, loaded_probe = _setup_case(
        tmp_path,
        regions=[{"name": "whole", "file": "k.cu", "lines": [1, 1], "category": "compute"}],
    )
    spec = goal.GoalSpec.model_validate(
        {"must_cover": ["comm", "compute", "wait"], "forbid_single_region_only": True}
    )
    with pytest.raises(Rejected) as caught:
        goal.check_static(spec, loaded_probe, inp, src)
    assert len(caught.value.problems) == 2
    assert all(p.who == "agent" and p.action == Action.FIX_INPUT for p in caught.value.problems)
    assert caught.value.problems[0].measured["missing_categories"] == ["comm", "wait"]
    assert caught.value.problems[1].where == "probe.json:/regions"

    # AsyncOp category also satisfies must_cover and single-region guard.
    src2, inp2, probe_with_async = _setup_case(
        tmp_path / "with_async",
        regions=[{"name": "mma", "file": "k.cu", "lines": [1, 1], "category": "compute"}],
        async_ops=[
            {
                "name": "comm_op",
                "issue": {"file": "k.cu", "line": 1},
                "wait": [{"file": "k.cu", "line": 1}],
                "category": "comm",
            }
        ],
    )
    spec2 = goal.GoalSpec.model_validate(
        {"must_cover": ["comm", "compute"], "forbid_single_region_only": True}
    )
    goal.check_static(spec2, probe_with_async, inp2, src2)
