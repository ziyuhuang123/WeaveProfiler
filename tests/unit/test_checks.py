"""The output, records and overhead checks on made-up runs, and on runs broken on purpose."""

import json
from dataclasses import replace as dataclasses_replace
from pathlib import Path

import numpy as np
import pytest

from tests.unit.test_decode import (
    A_,
    B_,
    C_,
    END,
    ISSUE,
    PLAN,
    PROBE,
    WAIT,
    WAIT_,
    A,
    B,
    C,
    make,
    shared_wait_plan,
    site,
    two_warps,
)
from weaveprof import backends as platforms
from weaveprof.engine import checks, decode
from weaveprof.engine.formats import records
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.probe import FileLine
from weaveprof.engine.formats.run import Tolerance
from weaveprof.engine.formats.vocab import Action, Check
from weaveprof.engine.frontends.base import ScopeSite, SiteKind
from weaveprof.engine.model import Instance, Op

X = np.arange(12, dtype="<f4").reshape(3, 4)
NO_SLOT = PROBE.model_copy(
    update={"async_ops": (PROBE.async_ops[0].model_copy(update={"slot": None}),)}
)
CALLS = [500.0, 400.0, 300.0] + [100.0] * 16  # three warm-up calls, then sixteen timed
H20 = platforms.load("h20")
TAGS = frozenset(s.id | (0 if s.before else records.TAG_END) for s in PLAN.sites)
# The profiled kernel as two builds compiled it: the probes add instructions,
# but no main ones, and no registers or shared memory.
ORIG_KERNEL = Instance(
    Path("k.o"), "_Z1kPf", "sm_90a", 128, 0, {"HGMMA": 4, "FFMA": 10}, frozenset()
)
INST_KERNEL = Instance(
    Path("k.o"), "_Z1kPf", "sm_90a", 128, 0, {"HGMMA": 4, "FFMA": 10, "STG": 6}, TAGS
)


def process(directory: Path, outputs: dict | None = None, call_us=CALLS, dtype=None):
    """A process directory as the helper leaves it: outputs[call][name] = array."""
    directory.mkdir(parents=True)
    saved = {}
    for call, arrays in (outputs or {}).items():
        saved[str(call)] = {}
        for name, array in arrays.items():
            file = f"{name}.{call}.bin"
            (directory / file).write_bytes(np.ascontiguousarray(array).tobytes())
            saved[str(call)][name] = {
                "file": file,
                "dtype": dtype or array.dtype.str,
                "shape": list(array.shape),
                "bytes": array.nbytes,
            }
    result = {"pid": 1, "device": {"ordinal": 0}, "call_us": list(call_us), "outputs": saved}
    json.dumps(result)  # what the helper writes is JSON
    return checks.Process(directory, result)


def evidence(tmp_path, orig=((X, X), (X, X)), inst=(X, X), times=None, gpus=None, **fields):
    """Runs 1 and 5 save outputs (calls 4, 5), run 3 saves them, run 4 only times."""
    times = times or {}
    runs = []
    for number, pair in ((1, orig[0]), (5, orig[1]), (3, inst), (4, None)):
        outputs = {4: {"C": pair[0]}, 5: {"C": pair[1]}} if pair else None
        runs.append(
            {
                "0": process(
                    tmp_path / f"run{number}",
                    outputs,
                    times.get(number, CALLS),
                    fields.pop(f"dtype{number}", None) or fields.get("dtype"),
                )
            }
        )
    fields.pop("dtype", None)
    timeline = dataclasses_replace(
        decode.timeline_of(two_warps(), 2, PLAN),
        block=(64, 1, 1),
        dynamic_shared=fields.pop("dynamic_shared", 0),
    )
    return checks.Evidence(
        probe=fields.pop("probe", PROBE),
        plan=fields.pop("plan", PLAN),
        tolerance=fields.pop("tolerance", None),
        warmup=3,
        original=(runs[0], runs[1]),
        instrumented=(runs[2], runs[3]),
        records=gpus if gpus is not None else {"0": timeline},
        platform=H20,
        kernel=fields.pop("kernel", (ORIG_KERNEL, INST_KERNEL)),
    )


def changed(array, at, value):
    out = array.copy()
    out[at] = value
    return out


# --- the list of checks ------------------------------------------------------


def test_each_check_is_named_by_its_word_and_listed_in_order(tmp_path):
    names = ["output", "records", "overhead", "structure", "occupancy"]
    assert [c.__name__ for c in checks.CHECKS] == names
    found = evidence(tmp_path)
    results = [check(found) for check in checks.CHECKS]
    assert [r.check for r in results] == [Check(n) for n in names]
    assert all(r.passed and r.summary["pass"] and r.next is None for r in results)


# --- output -------------------------------------------------------------------


def test_identical_outputs_pass_bit_for_bit(tmp_path):
    result = checks.output(evidence(tmp_path))
    assert result.passed
    assert result.summary == {
        "pass": True,
        "mode": "bitwise",
        "orig_repeat_identical": True,
        "orig_rerun_identical": True,
        "orig_vs_orig": {
            "max_abs_diff": 0.0,
            "max_rel_diff": 0.0,
            "elements_differing": 0,
            "of": 48,
        },
        "inst_vs_orig": {
            "max_abs_diff": 0.0,
            "max_rel_diff": 0.0,
            "elements_differing": 0,
            "of": 24,
        },
        "recorded_call_verified": False,
        "verified_tensors": [
            {
                "name": "C",
                "dtype": "<f4",
                "shape": [3, 4],
                "elements": 12,
                "comparisons": 6,
            }
        ],
        "degenerate_outputs": [],
    }


def test_a_call_that_changes_its_input_is_the_agents_to_fix(tmp_path):
    """Broken on purpose: each call adds to C. Both runs agree call for call."""
    later = X + 1
    result = checks.output(evidence(tmp_path, orig=((X, later), (X, later)), inst=(X, later)))
    (problem,) = result.problems
    assert problem.action == Action.MAKE_CALL_REPEATABLE and problem.who == "agent"
    assert problem.where == "run_once.py" and problem.measured["calls"] == [4, 5]
    assert problem.measured["elements_differing"] == 12 and problem.measured["max_abs_diff"] == 1.0
    assert result.summary["orig_repeat_identical"] is False
    assert result.summary["orig_rerun_identical"] is True
    assert "restore" in result.next


def test_runs_of_the_original_that_differ_are_the_users_to_judge(tmp_path):
    other = changed(X, (2, 3), 99.0)
    result = checks.output(evidence(tmp_path, orig=((X, X), (other, other))))
    (problem,) = result.problems
    assert problem.action == Action.DECLARE_TOLERANCE and problem.who == "user"
    assert problem.where == "run.json:/tolerance" and problem.measured["at"] == [2, 3]


def test_each_saved_output_is_read_once_per_name_not_once_per_question(tmp_path, monkeypatch):
    """The run-to-run comparison and the stateful-call agreement check ask about the same
    saved files. An output can be hundreds of megabytes, so each is read from disk once
    per name, and the answer is unchanged."""
    found = evidence(tmp_path)
    reads: list[Path] = []
    real_read_bytes = Path.read_bytes

    def counting(self):
        reads.append(self)
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", counting)
    result = checks.output(found)
    assert result.passed
    twice = sorted({p.name for p in reads if reads.count(p) > 1})
    assert twice == [], f"read more than once: {twice}"
    assert len(reads) == 6  # two original runs x two calls, plus the instrumented run


def test_outputs_flipping_between_two_results_are_not_called_stateful(tmp_path):
    """UI 1.6: a kernel jumping between two results (AMD MegaMoE) must not be
    taken for a stateful call; that needs both runs to agree call for call."""
    other = changed(X, 0, 5.0)
    result = checks.output(evidence(tmp_path, orig=((X, other), (other, X))))
    (problem,) = result.problems
    assert problem.action == Action.DECLARE_TOLERANCE and problem.who == "user"


def test_probes_that_change_the_output_stop_the_call(tmp_path):
    """Broken on purpose: the instrumented build writes a different value."""
    wrong = changed(X, (1, 2), 0.5)
    result = checks.output(evidence(tmp_path, inst=(X, wrong)))
    (problem,) = result.problems
    assert problem.action == Action.NONE and problem.who == "user" and problem.check == Check.OUTPUT
    m = problem.measured
    assert m["call"] == 5 and m["at"] == [1, 2] and m["values"] == [6.0, 0.5]
    assert m["max_abs_diff"] == 5.5 and m["elements_differing"] == 1 and m["of"] == 12
    assert "do not change the kernel" in result.next and result.summary["orig_rerun_identical"]


def test_a_declared_tolerance_lets_small_differences_pass_and_says_so(tmp_path):
    near = X * (1 + 1e-4)
    tolerance = Tolerance(rtol=1e-3, atol=0.0)
    result = checks.output(evidence(tmp_path, inst=(near, near), tolerance=tolerance))
    assert result.passed and result.summary["mode"] == "tolerance"
    assert result.summary["tolerance"] == {"rtol": 1e-3, "atol": 0.0}
    far = checks.output(evidence(tmp_path / "far", inst=(X * 1.01, X), tolerance=tolerance))
    assert not far.passed and far.problems[0].measured["max_rel_diff"] > 1e-3


def test_bit_for_bit_tells_minus_zero_and_zero_apart_and_a_tolerance_does_not(tmp_path):
    zero, minus = np.zeros(4, "<f4"), np.array([-0.0, 0, 0, 0], "<f4")
    assert not checks.output(
        evidence(tmp_path / "a", orig=((zero, zero),) * 2, inst=(minus, zero))
    ).passed
    tolerance = Tolerance(rtol=0.0, atol=0.0)
    assert checks.output(
        evidence(tmp_path / "b", orig=((zero, zero),) * 2, inst=(minus, zero), tolerance=tolerance)
    ).passed


def test_nan_in_the_same_place_is_equal(tmp_path):
    a = np.array([1.0, np.nan], "<f4")
    other_nan = a.copy()
    other_nan.view("<u4")[1] += 1  # another NaN payload: equal only within a tolerance
    assert checks.output(evidence(tmp_path / "a", orig=((a, a),) * 2, inst=(a, a))).passed
    tolerance = Tolerance(rtol=0.0, atol=0.0)
    kwargs = {"orig": ((a, a),) * 2, "inst": (other_nan, a), "tolerance": tolerance}
    assert checks.output(evidence(tmp_path / "b", **kwargs)).passed


def test_bfloat16_is_read_as_numbers(tmp_path):
    def bf16(values):  # the top half of each float32
        return (np.asarray(values, "<f4").view("<u4") >> 16).astype("<u2")

    good, bad = bf16([1.0, 2.0, 3.0]), bf16([1.0, 2.0, 3.5])
    result = checks.output(
        evidence(tmp_path, orig=((good, good),) * 2, inst=(bad, good), dtype="torch.bfloat16")
    )
    (problem,) = result.problems
    assert problem.measured["values"] == [3.0, 3.5] and problem.measured["at"] == [2]


def test_a_type_numpy_cannot_read_is_compared_bit_for_bit_even_with_a_tolerance(tmp_path):
    good = np.array([1, 2, 3, 4], np.uint8)
    bad = changed(good, 2, 9)
    result = checks.output(
        evidence(
            tmp_path,
            orig=((good, good),) * 2,
            inst=(bad, good),
            dtype="torch.float8_e4m3fn",
            tolerance=Tolerance(rtol=1.0, atol=1.0),
        )
    )
    (problem,) = result.problems
    assert problem.measured["compared"] == "bytes" and problem.measured["first_at"] == [2]


def test_an_output_whose_shape_changed_is_reported_with_both_shapes(tmp_path):
    result = checks.output(evidence(tmp_path, inst=(X.reshape(4, 3), X)))
    (problem,) = result.problems
    assert problem.measured["shape"] == [[3, 4], [4, 3]]


# --- records ------------------------------------------------------------------


def timeline(segments, n=2):
    return decode.timeline_of(make(segments, n), 2, PLAN)


def test_records_of_a_well_formed_run_pass_with_their_numbers(tmp_path):
    result = checks.records(evidence(tmp_path))
    assert result.passed
    assert result.summary == {
        "pass": True,
        "total": 14,
        "unpaired": 0,
        "full_warps": 0,
        "warps_without_exit_anchor": 0,
        "never_executed": [],
        "out_of_order": 0,
        "unknown": 0,
        "unwrapped_warps": 0,
        "stale_warps": 0,
        "mixed_launch_gpus": [],
        "back_to_back_issues": 0,
        "flags": [],
    }


PRODUCER = {"records": [(110, A, 0), (120, ISSUE, 0), (130, A_, 0)], "end": 200}


def test_a_declaration_that_never_ran_is_named_and_entry_gets_a_reminder(tmp_path):
    consumer = {"records": [(105, B, 0), (170, B_, 0)], "end": 200}  # no wait_data, no wait
    gpus = {"0": timeline({0: PRODUCER, 1: consumer})}
    result = checks.records(evidence(tmp_path, gpus=gpus))
    assert result.summary["never_executed"] == ["/regions/2", "/async/0/wait/0"]
    assert [p.where for p in result.problems] == [
        "probe.json:/regions/2",
        "probe.json:/async/0/wait/0",
    ]
    assert all(p.action == Action.MOVE and p.who == "agent" for p in result.problems)
    assert "wait_data" in result.problems[0].what and "entry" not in result.next
    with_entry = PROBE.model_copy(update={"entry": FileLine(file="k.cu", line=9)})
    again = checks.records(evidence(tmp_path / "e", gpus=gpus, probe=with_entry))
    assert "`entry`" in again.next


def test_a_declaration_run_on_one_gpu_only_counts_as_run(tmp_path):
    consumer = {"records": [(105, B, 0), (170, B_, 0)], "end": 200}
    gpus = {
        "0": timeline({0: PRODUCER, 1: consumer}),
        "1": decode.timeline_of(two_warps(), 2, PLAN),
    }
    assert checks.records(evidence(tmp_path, gpus=gpus)).passed


def test_begins_without_ends_fail(tmp_path):
    broken = {"records": [(110, A, 0), (115, A, 0), (120, ISSUE, 0), (130, A_, 0)], "end": 200}
    consumer = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: broken, 1: consumer})}))
    (problem,) = result.problems
    assert problem.where == "probe.json:/regions/0" and problem.measured == {
        "unpaired": 1,
        "executions": 1,
    }
    assert result.summary["unpaired"] == 1


def test_waits_with_no_issue_in_their_cta_fail(tmp_path):
    """Two waits on slot 0, one issue on it: the issue point runs too rarely."""
    consumer = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (151, WAIT, 0),
            (155, WAIT_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: PRODUCER, 1: consumer})}))
    (problem,) = result.problems
    assert problem.where == "probe.json:/async/0/issue" and problem.action == Action.MOVE
    assert problem.measured["issued"] == 1 and problem.measured["waits"] == 2
    assert problem.measured["without_issue"] == 1 and result.summary["unpaired"] == 1


def test_more_issues_than_waits_is_not_a_failure_without_a_slot(tmp_path):
    """Consumers that take turns (pingpong) each wait for part of the issues;
    with no `slot`, counts alone cannot tell that apart from an issue point in
    a loop (with a slot they can: see the back-to-back tests)."""
    producer = {
        "records": [(110, A, 0), (120, ISSUE, 0), (121, ISSUE, 0), (130, A_, 0)],
        "end": 200,
    }
    consumer = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    gpus = {"0": timeline({0: producer, 1: consumer})}
    assert checks.records(evidence(tmp_path, gpus=gpus, probe=NO_SLOT)).passed


def test_a_full_segment_asks_to_record_less_and_names_what_wrote_most(tmp_path):
    two = make(
        {
            0: {**PRODUCER, "closed": False, "full": True, "lost": 6},
            1: {
                "records": [
                    (105, B, 0),
                    (125, C, 0),
                    (126, WAIT, 0),
                    (135, WAIT_, 0),
                    (150, C_, 0),
                    (170, B_, 0),
                ],
                "end": 200,
            },
        },
        2,
    )
    result = checks.records(evidence(tmp_path, gpus={"0": decode.timeline_of(two, 2, PLAN)}))
    (problem,) = result.problems
    assert problem.action == Action.WIDEN and problem.who == "agent"
    assert problem.measured["most_lost"] == [{"gpu": "0", "cta": 0, "warp": 0, "lost": 6}]
    most = problem.measured["most_records"]
    assert most[0] == {"declaration": "probe.json:/regions/0", "records": 2, "loops": []}
    assert result.summary["full_warps"] == 1 and result.summary["warps_without_exit_anchor"] == 0


def test_a_warp_without_exit_anchor_is_the_users_to_look_at(tmp_path):
    cut = make({0: {**PRODUCER, "closed": False}, 1: {"records": [], "end": 200}}, 2)
    result = checks.records(evidence(tmp_path, gpus={"0": decode.timeline_of(cut, 2, PLAN)}))
    problems = {p.action: p for p in result.problems}
    assert problems[Action.NONE].who == "user"
    assert problems[Action.NONE].measured == {
        "warps": 1,
        "first": [{"gpu": "0", "cta": 0, "warp": 0}],
    }
    assert "show the user" in result.next


def test_the_recorders_flags_fail_the_check(tmp_path):
    flagged = make(
        {
            0: {**PRODUCER, "flags": records.FLAG_UNWRAPPED},
            1: {"records": [], "end": 200, "flags": records.FLAG_STALE},
        },
        2,
    )
    result = checks.records(evidence(tmp_path, gpus={"0": decode.timeline_of(flagged, 2, PLAN)}))
    moved = [p for p in result.problems if p.action == Action.MOVE and "warps" in p.measured]
    assert {p.measured["warps"] for p in moved} == {1}
    assert any("did not wrap" in p.what for p in moved) and any("lambda" in p.what for p in moved)
    assert result.summary["unwrapped_warps"] == 1 and result.summary["stale_warps"] == 1


def test_warps_that_saw_different_launches_fail_only_with_entry(tmp_path):
    uneven = make(
        {0: {**PRODUCER, "launches": 1}, 1: {"records": [], "end": 200, "launches": 2}}, 2
    )
    gpus = {"0": decode.timeline_of(uneven, 2, PLAN)}
    with_entry = PROBE.model_copy(update={"entry": FileLine(file="k.cu", line=9)})
    result = checks.records(evidence(tmp_path, gpus=gpus, probe=with_entry))
    entry = [p for p in result.problems if p.where == "probe.json:/entry"]
    assert entry and entry[0].action == Action.FIX_INPUT
    assert entry[0].measured == {"warps_by_launches": {"0": {"1": 1, "2": 1}}}
    without = checks.records(evidence(tmp_path / "n", gpus=gpus))
    assert not [p for p in without.problems if p.where == "probe.json:/entry"]


def test_records_out_of_time_order_name_the_probes_around_the_first(tmp_path):
    backwards = {"records": [(110, A, 0), (120, ISSUE, 0), (115, A_, 0)], "end": 200}
    consumer = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: backwards, 1: consumer})}))
    (problem,) = result.problems
    assert problem.measured["first_between"] == [
        "k.cu:14 (issue /async/0/issue)",
        "k.cu:12 (region_end /regions/0)",
    ]


def test_ids_the_build_did_not_plant_are_the_users_to_look_at(tmp_path):
    odd = {"records": [*PRODUCER["records"], (140, 0x55, 0)], "end": 200}
    consumer = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: odd, 1: consumer})}))
    (problem,) = result.problems
    assert problem.who == "user" and problem.measured == {"records": 1}


# --- overhead -----------------------------------------------------------------


def test_overhead_within_the_limit_passes_on_the_call_basis(tmp_path):
    result = checks.overhead(evidence(tmp_path, times={3: CALLS[:3] + [105.0] * 16}))
    assert result.passed
    assert result.summary == {
        "pass": True,
        "limit_pct": 10.0,
        "drift_limit_pct": 5.0,
        "basis": "call",
        "overhead_pct": 2.5,  # the median of 16 x 105 and 16 x 100 is 102.5
        "orig_drift_pct": 0.0,
        "inst_drift_pct": -4.76,
        "call_overhead_pct": 2.5,
        "by_gpu": {
            "0": {
                "orig_median_us": 100.0,
                "inst_median_us": 102.5,
                "orig_medians_us": [100.0, 100.0],
                "inst_medians_us": [105.0, 100.0],
                "overhead_pct": 2.5,
                "orig_drift_pct": 0.0,
                "inst_drift_pct": -4.76,
                "against_each_run_pct": [2.5, 2.5],
            }
        },
    }


def test_warm_up_calls_do_not_count(tmp_path):
    slow_start = [9000.0] * 3 + [100.0] * 16
    assert checks.overhead(evidence(tmp_path, times={3: slow_start, 4: slow_start})).passed


def test_overhead_over_the_limit_does_not_blame_the_probe_that_records_most(tmp_path):
    """Broken on purpose: the instrumented build is 15% slower. Because overhead
    is not proportional to record counts, the feedback must not blame the busiest
    probe and must mention the per-CTA cost."""
    slow = CALLS[:3] + [115.0] * 16
    result = checks.overhead(evidence(tmp_path, times={3: slow, 4: slow}))
    (problem,) = result.problems
    assert problem.check == Check.OVERHEAD and problem.who == "agent"
    assert problem.action == Action.REMOVE and problem.to is None
    assert "15.0% longer" in problem.what
    assert problem.measured["basis"] == "call" and problem.measured["ctas_started"] == 1
    assert (
        "records_by_declaration" not in problem.measured
        and "async_with_slot" not in problem.measured
    )
    assert "cannot be read off the record counts" in result.next and "per CTA" in result.next


def test_faster_by_more_than_the_limit_also_fails(tmp_path):
    fast = CALLS[:3] + [80.0] * 16
    result = checks.overhead(evidence(tmp_path, times={3: fast, 4: fast}))
    assert not result.passed and "20.0% shorter" in result.problems[0].what


def test_an_original_that_varies_beyond_the_limit_is_reported_instead(tmp_path):
    result = checks.overhead(
        evidence(tmp_path, times={5: CALLS[:3] + [120.0] * 16, 3: CALLS[:3] + [140.0] * 16})
    )
    (problem,) = result.problems
    assert problem.who == "user" and problem.action == Action.NONE
    assert "+20.0%" in problem.what and result.summary["orig_drift_pct"] == 20.0


# --- launch shape, slot ordering and overhead drift -----------------------------


CONSUMER = {
    "records": [
        (105, B, 0),
        (125, C, 0),
        (126, WAIT, 0),
        (135, WAIT_, 0),
        (150, C_, 0),
        (170, B_, 0),
    ],
    "end": 200,
}


def test_grid_and_block_are_read_from_the_buffer():
    t = decode.timeline_of(make({0: PRODUCER}, 4, grid=(2, 1, 1), block=(64, 1, 1)), 2, PLAN)
    assert t.grid == (2, 1, 1) and t.block == (64, 1, 1) and t.n_segments == 4


def test_a_launch_that_matches_the_builds_constants_passes(tmp_path):
    buffer = make({0: PRODUCER, 1: CONSUMER}, 2, grid=(1, 1, 1), block=(64, 1, 1))
    gpus = {"0": decode.timeline_of(buffer, 2, PLAN)}
    assert checks.records(evidence(tmp_path, gpus=gpus)).passed


def test_blocks_of_more_warps_than_the_build_was_made_for_fail(tmp_path):
    """Three warps a block, built for two: warp 2 of CTA 0 writes into warp 0 of
    CTA 1's segment, and nothing else says so."""
    buffer = make({0: PRODUCER, 1: CONSUMER}, 4, grid=(1, 1, 1), block=(96, 1, 1))
    result = checks.records(evidence(tmp_path, gpus={"0": decode.timeline_of(buffer, 2, PLAN)}))
    (problem,) = result.problems
    assert problem.who == "user" and problem.action == Action.NONE
    assert problem.measured == {"gpu": "0", "block": [96, 1, 1], "warps_per_cta": 3, "built_for": 2}


def test_a_grid_with_more_warps_than_segments_fails(tmp_path):
    """Six warps, four segments: the warps of the third CTA record nothing."""
    buffer = make({0: PRODUCER, 1: CONSUMER}, 4, grid=(3, 1, 1), block=(64, 1, 1))
    result = checks.records(evidence(tmp_path, gpus={"0": decode.timeline_of(buffer, 2, PLAN)}))
    (problem,) = result.problems
    assert problem.measured == {"gpu": "0", "grid": [3, 1, 1], "warps": 6, "segments": 4}


def test_two_issues_on_one_slot_with_no_wait_between_fail(tmp_path):
    """With a slot, a slot is refilled only after a wait on it ended: two issues
    in a row on one slot mean the issue point runs more often than the slot is
    filled (UI 4.3's example: the issue inside a loop)."""
    producer = {
        "records": [(110, A, 0), (120, ISSUE, 0), (121, ISSUE, 0), (130, A_, 0)],
        "end": 200,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: producer, 1: CONSUMER})}))
    (problem,) = result.problems
    assert problem.where == "probe.json:/async/0/issue" and problem.action == Action.MOVE
    assert problem.measured["back_to_back"] == 1 and problem.measured["issued"] == 2
    assert result.summary["back_to_back_issues"] == 1
    # Two other causes, and the counts that tell them apart.
    assert "not declared in `wait`" in problem.what and "tell the slots apart" in problem.what
    assert problem.measured["issued_per_cta"] == {"min": 2, "median": 2, "max": 2}
    assert problem.measured["waits_per_warp"] == {"min": 1, "median": 1, "max": 1}


def test_consumers_taking_turns_refill_a_slot_only_after_a_wait(tmp_path):
    """Pingpong with a slot: warp 1 and warp 2 each wait for every other issue on slot 0."""
    producer = {
        "records": [(110, A, 0), (120, ISSUE, 0), (140, ISSUE, 0), (160, A_, 0)],
        "end": 200,
    }
    first = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    second = {
        "records": [
            (105, B, 0),
            (141, C, 0),
            (142, WAIT, 0),
            (150, WAIT_, 0),
            (155, C_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    buffer = make({0: producer, 1: first, 2: second}, 3)
    gpus = {"0": decode.timeline_of(buffer, 3, PLAN)}
    result = checks.records(evidence(tmp_path, gpus=gpus))
    assert result.passed and result.summary["back_to_back_issues"] == 0


def test_without_a_slot_an_issue_point_inside_a_loop_is_marked_not_failed(tmp_path):
    """No slot: two issues per CTA for one wait per warp, and a loop around the
    issue point that is not around the wait point. Marked, not failed."""
    import dataclasses

    sites = tuple(dataclasses.replace(s, loops=((13, 15),)) if s.id == 7 else s for s in PLAN.sites)
    plan = dataclasses.replace(PLAN, sites=sites)
    producer = {
        "records": [(110, A, 0), (120, ISSUE, 0), (121, ISSUE, 0), (130, A_, 0)],
        "end": 200,
    }
    gpus = {"0": timeline({0: producer, 1: CONSUMER})}
    result = checks.records(evidence(tmp_path, gpus=gpus, probe=NO_SLOT, plan=plan))
    assert result.passed
    assert result.summary["flags"] == [
        {
            "flag": "issued_more_often_than_waited",
            "declaration": "probe.json:/async/0/issue",
            "issued_per_cta": 2,
            "waits_per_warp": 1,
            "loops_around_the_issue_only": [[13, 15]],
        }
    ]
    plain = checks.records(evidence(tmp_path / "p", gpus=gpus, probe=NO_SLOT))
    assert plain.passed and plain.summary["flags"] == []


def test_overhead_lists_declarations_in_probe_order_with_what_bears_on_cost(tmp_path):
    slow = CALLS[:3] + [115.0] * 16
    result = checks.overhead(evidence(tmp_path, times={3: slow, 4: slow}))
    rows = result.problems[0].measured["declarations"]
    assert [r["declaration"] for r in rows] == [
        "probe.json:/regions/0",
        "probe.json:/regions/1",
        "probe.json:/regions/2",
        "probe.json:/async/0/issue",
        "probe.json:/async/0/wait/0",
    ]
    assert rows[0] == {
        "declaration": "probe.json:/regions/0",
        "loops": 0,
        "slot": False,
        "per_cta": 2.0,
    }
    assert rows[3]["slot"] is True and rows[3]["per_cta"] == 2.0


def test_overhead_fails_only_when_beyond_the_limit_against_both_original_runs(tmp_path):
    """Run 1 at 100 µs, run 5 at 104.5 µs (drift 4.5%), instrumented at 113 µs:
    +10.5% against the two together, but only +8.1% against run 5. Noise."""
    times = {5: CALLS[:3] + [104.5] * 16, 3: CALLS[:3] + [113.0] * 16, 4: CALLS[:3] + [113.0] * 16}
    result = checks.overhead(evidence(tmp_path, times=times))
    assert result.passed
    assert result.summary["by_gpu"]["0"]["against_each_run_pct"] == [13.0, 8.13]
    assert "pooled median" in result.summary["near_limit_warning"]
    assert "+13.00%, +8.13%" in result.summary["near_limit_warning"]


def test_an_original_that_drifts_beyond_half_the_limit_is_not_judged(tmp_path):
    """6% of drift exceeds half the 10% overhead limit (the 5% drift bound)."""
    times = {5: CALLS[:3] + [106.0] * 16}
    result = checks.overhead(evidence(tmp_path, times=times))
    (problem,) = result.problems
    assert problem.who == "user" and "half the limit" in problem.what
    assert result.summary["orig_drift_pct"] == 6.0


def test_with_the_trace_the_kernels_own_times_are_compared(tmp_path):
    """UI 1.7: the kernel's durations from the trace decide; the calls are still shown.
    Calls +2.5% (diluted), the kernel itself +12% against both runs: fails."""
    found = evidence(tmp_path, times={3: CALLS[:3] + [105.0] * 16})
    with_trace = []
    runs = (*found.original, *found.instrumented)
    for run, ns in zip(runs, (50_000, 50_000, 56_000, 56_000), strict=True):
        with_trace.append(
            {g: dataclasses_replace(p, kernel_ns=np.full(16, ns)) for g, p in run.items()}
        )
    traced = dataclasses_replace(
        found, original=tuple(with_trace[:2]), instrumented=tuple(with_trace[2:])
    )
    result = checks.overhead(traced)
    assert result.summary["basis"] == "kernel" and result.summary["overhead_pct"] == 12.0
    assert result.summary["call_overhead_pct"] == 2.5
    assert result.summary["by_gpu"]["0"]["orig_median_us"] == 50.0
    (problem,) = result.problems
    assert problem.measured["basis"] == "kernel" and "the kernel" in problem.what


def test_a_stateful_call_needs_the_instrumented_build_to_agree_too(tmp_path):
    """Third witness: a stateful call makes the instrumented build's calls 4 and
    5 equal the original's 4 and 5. Here they come in the other order: random."""
    later = X + 1
    result = checks.output(evidence(tmp_path, orig=((X, later), (X, later)), inst=(later, X)))
    (problem,) = result.problems
    assert problem.action == Action.DECLARE_TOLERANCE and "never writes" in problem.what


def test_a_process_that_saved_too_few_calls_or_a_missing_gpu_is_a_problem(tmp_path):
    found = evidence(tmp_path)
    first, second = found.original
    short = checks.Process(
        first["0"].directory,
        {**first["0"].result, "outputs": {"4": first["0"].result["outputs"]["4"]}},
    )
    broken = dataclasses_replace(found, original=({"0": short}, second))
    (problem,) = checks.output(broken).problems
    assert problem.who == "user" and problem.measured == {"gpu": "0", "run": 1, "calls": [4]}
    missing = dataclasses_replace(found, original=(first, {}))
    (problem,) = checks.output(missing).problems
    assert problem.measured == {"gpu": "0", "run": 5}
    (problem,) = checks.overhead(missing).problems
    assert problem.measured == {"gpu": "0", "run": 5}


def test_unpaired_records_and_disorder_say_they_may_follow_from_a_flag(tmp_path):
    broken = {
        "records": [(110, A, 0), (115, A, 0), (120, ISSUE, 0), (130, A_, 0)],
        "end": 200,
        "flags": records.FLAG_UNWRAPPED,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: broken, 1: CONSUMER})}))
    unpaired = next(p for p in result.problems if "did not pair" in p.what)
    assert "may follow from" in unpaired.what


def test_waits_with_no_issue_mention_issues_from_another_cta(tmp_path):
    consumer = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (151, WAIT, 0),
            (155, WAIT_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: PRODUCER, 1: consumer})}))
    assert "another CTA" in result.problems[0].what


def test_with_full_segments_declarations_without_records_are_named_in_that_problem(tmp_path):
    """Capacity 64 on H20: `store` comes last, so its records were the ones lost. That is
    not a reason to move it: say so in the full-segment problem instead of apart."""
    full = make(
        {
            0: {**PRODUCER, "closed": False, "full": True, "lost": 6},
            1: {"records": [(105, B, 0), (170, B_, 0)], "end": 200},
        },
        2,
    )
    result = checks.records(evidence(tmp_path, gpus={"0": decode.timeline_of(full, 2, PLAN)}))
    (problem,) = result.problems
    assert problem.action == Action.WIDEN
    assert "without records" in problem.what and "lost" in problem.what
    # Capacity is sized from the counting run; say what the agent can do.
    assert "counting run" in problem.what and "out of that loop" in problem.what
    assert "more room" not in problem.what
    assert problem.measured["no_records"] == ["probe.json:/regions/2", "probe.json:/async/0/wait/0"]
    assert result.summary["never_executed"] == ["/regions/2", "/async/0/wait/0"]


# --- the compiled kernel: which instance, structure, occupancy ----------------


def kernel(**changes):
    return dataclasses_replace(INST_KERNEL, **changes)


def test_the_probed_instance_is_found_by_its_probes_not_by_its_name():
    """UI 2.4 item 9: with `entry`, every instance of the library's kernel has the
    name; only the one running the probed function holds this plan's probes. The
    same code in an object and in the program it is linked into is one instance."""
    library = [
        kernel(name="_Z13device_kernelI1AEvv", probes=frozenset()),
        kernel(name="_Z13device_kernelI1BEvv", probes=frozenset({0x7FF0})),  # not this plan's
        kernel(name="_Z13device_kernelI1CEvv"),
        kernel(name="_Z13device_kernelI1CEvv", file=Path("prog")),  # linked: same code
        kernel(name="_Z13device_kernelI1CEvv", arch="sm_80"),  # never runs on the device
    ]
    original = [
        dataclasses_replace(k, probes=frozenset(), instructions=ORIG_KERNEL.instructions)
        for k in library
    ]
    orig, inst = checks.compiled_kernel(original, library, PLAN, H20)
    assert inst.name == orig.name == "_Z13device_kernelI1CEvv"
    assert (inst.arch, inst.probes, orig.probes) == ("sm_90a", TAGS, frozenset())
    # The best architecture the device runs wins over the others.
    plain = [kernel(arch="sm_90"), kernel(arch="sm_90a", registers=120)]
    assert checks.compiled_kernel([ORIG_KERNEL], plain, PLAN, H20)[1].registers == 120


def test_an_instance_that_only_calls_an_instrumented_function_is_not_the_profiled_one():
    """Another kernel calling the instrumented function holds this
    plan's probes too. The profiled kernel runs the entry function: it holds the
    entry anchor, or a probe of the entry function."""
    # The entry function (lines 5-9) holds no probe: only the anchor tells them apart.
    plan = dataclasses_replace(PLAN, scopes=(ScopeSite("k", "k.cu", 5, True, (), (5, 9), 0),))
    entry = kernel(probes=TAGS | {records.TAG_OPEN})
    caller = kernel(name="_Z2l2v")
    assert checks.compiled_kernel([ORIG_KERNEL], [caller, entry], plan, H20)[1] is entry
    with pytest.raises(Rejected) as rejected:
        checks.compiled_kernel([ORIG_KERNEL], [caller], plan, H20)
    (problem,) = rejected.value.problems
    assert "0 compiled kernels" in problem.what
    assert [c["name"] for c in problem.measured["not_running_the_entry"]] == [caller.name]
    # The entry function holds probe 1 (line 10): that tells them apart as well.
    plan = dataclasses_replace(PLAN, scopes=(ScopeSite("k", "k.cu", 5, True, (), (5, 10), 0),))
    calls_only = kernel(name="_Z2l2v", probes=TAGS - {1})
    assert checks.compiled_kernel([ORIG_KERNEL], [calls_only, INST_KERNEL], plan, H20)[1] is (
        INST_KERNEL
    )


def test_more_than_one_probed_instance_or_none_is_reported_not_guessed():
    two = [kernel(name="_Z1kILi1EEvv"), kernel(name="_Z1kILi2EEvv")]
    with pytest.raises(Rejected) as rejected:
        checks.compiled_kernel([ORIG_KERNEL], two, PLAN, H20)
    (problem,) = rejected.value.problems
    assert (problem.check, problem.action, problem.who) == (Check.INPUT, Action.NONE, "agent")
    assert [c["name"] for c in problem.measured["candidates"]] == ["_Z1kILi1EEvv", "_Z1kILi2EEvv"]
    assert "2 compiled kernels hold this run's probes" in problem.what
    with pytest.raises(Rejected, match="0 compiled kernels"):
        checks.compiled_kernel([ORIG_KERNEL], [kernel(probes=frozenset())], PLAN, H20)
    # Same name, different code in two files: not one instance either.
    with pytest.raises(Rejected, match="2 compiled kernels"):
        checks.compiled_kernel(
            [ORIG_KERNEL], [kernel(), kernel(file=Path("old.o"), registers=90)], PLAN, H20
        )
    with pytest.raises(Rejected) as rejected:
        checks.compiled_kernel([], [INST_KERNEL], PLAN, H20)
    assert rejected.value.problems[0].measured["build"] == "original"


def test_structure_counts_only_main_instructions(tmp_path):
    result = checks.structure(evidence(tmp_path))
    assert result.passed
    assert result.summary["main_instructions"] == {"orig": 4, "inst": 4}
    assert result.summary["by_instruction"] == {"HGMMA": {"orig": 4, "inst": 4}}
    # Shown, never checked: barriers, and probes compiled away.
    assert result.summary["sync_instructions"] == {
        "SYNCS": {"orig": 0, "inst": 0},
        "BAR": {"orig": 0, "inst": 0},
    }
    assert result.summary["missing_probes"] == []
    assert result.summary["static_unmatched_but_observed"] == []
    moved = kernel(instructions={"HGMMA": 4, "SYNCS": 3}, probes=TAGS - {1})
    # Without runtime records, a statically unmatched probe stays in `missing_probes`.
    static_only = checks.structure(evidence(tmp_path / "s0", kernel=(ORIG_KERNEL, moved), gpus={}))
    assert static_only.passed
    assert static_only.summary["sync_instructions"]["SYNCS"] == {"orig": 0, "inst": 3}
    assert static_only.summary["missing_probes"] == [
        {"id": 1, "file": "k.cu", "line": 10, "before": True}
    ]
    assert static_only.summary["static_unmatched_but_observed"] == []
    # With runtime records observing /regions/0 twice, it moves to `static_unmatched_but_observed`.
    shown = checks.structure(evidence(tmp_path / "s", kernel=(ORIG_KERNEL, moved)))
    assert shown.passed and shown.summary["sync_instructions"]["SYNCS"] == {"orig": 0, "inst": 3}
    assert shown.summary["missing_probes"] == []
    assert shown.summary["static_unmatched_but_observed"] == [
        {"id": 1, "file": "k.cu", "line": 10, "before": True, "observed_count": 2}
    ]
    fewer = kernel(instructions={"HGMMA": 3, "UTMALDG": 1})
    result = checks.structure(evidence(tmp_path / "b", kernel=(ORIG_KERNEL, fewer)))
    assert not result.passed and result.next
    assert [(p.check, p.who, p.measured) for p in result.problems] == [
        (Check.STRUCTURE, "user", {"instruction": "HGMMA", "orig": 4, "inst": 3}),
        (Check.STRUCTURE, "user", {"instruction": "UTMALDG", "orig": 0, "inst": 1}),
    ]


def test_occupancy_with_the_launchs_shared_memory_is_exact(tmp_path):
    """64 threads a CTA, 128 registers a thread: 8 CTAs by registers. 136 registers
    fit 7. With 25 KB of dynamic shared memory 8 fit by shared memory: fewer. With
    40 KB only 5 fit by shared memory either way: the same."""
    more = kernel(registers=136)
    tight = checks.occupancy(
        evidence(tmp_path, kernel=(ORIG_KERNEL, more), dynamic_shared=25 << 10)
    )
    assert tight.summary["ctas_per_sm"] == {"orig": 8, "inst": 7}
    (problem,) = tight.problems
    assert (problem.check, problem.who, problem.measured["resource"]) == (
        Check.OCCUPANCY,
        "user",
        "registers",
    )
    assert "7 CTAs fit on a compute unit, 8 before" in problem.what
    loose = checks.occupancy(
        evidence(tmp_path / "b", kernel=(ORIG_KERNEL, more), dynamic_shared=40 << 10)
    )
    assert loose.passed and loose.summary["ctas_per_sm"] == {"orig": 5, "inst": 5}


def test_occupancy_counts_with_the_recorded_launchs_shared_memory(tmp_path):
    """The records carry the launch's shared memory: 126 -> 128 registers
    is the same allocation; 16 more bytes of static shared memory with no dynamic
    fit as many CTAs (8 by registers), so it passes: only fewer fails."""
    same = checks.occupancy(evidence(tmp_path, kernel=(kernel(registers=126), INST_KERNEL)))
    assert same.passed and same.summary["dynamic_shared"] == 0
    shared = checks.occupancy(evidence(tmp_path / "c", kernel=(ORIG_KERNEL, kernel(shared=16))))
    assert shared.passed and shared.summary["ctas_per_sm"] == {"orig": 8, "inst": 8}


def test_occupancy_needs_a_block_size(tmp_path):
    zeros = decode.timeline_of(two_warps(), 2, PLAN)
    result = checks.occupancy(evidence(tmp_path, gpus={"0": zeros}))
    assert not result.passed and "no block size" in result.problems[0].what


def test_more_registers_outweighed_by_another_limit_pass(tmp_path):
    """100 KB of static shared memory fits 2 CTAs; 136 registers would still fit 7 by
    registers. Fewer is not the result."""
    big = 100 << 10
    pair = (dataclasses_replace(ORIG_KERNEL, shared=big), kernel(registers=136, shared=big))
    result = checks.occupancy(evidence(tmp_path, kernel=pair))
    assert result.passed and result.summary["ctas_per_sm"] == {"orig": 2, "inst": 2}


# --- the profiled kernel's launches in the trace (UI 1.8 item 1) -----------------


def test_launches_fit_the_traced_calls_or_are_reported():
    assert checks.launches_per_call({7: 16, 8: 16}, 16, None) == (1, [])
    assert checks.launches_per_call({7: 32}, 16, 1) == (2, [])
    n, problems = checks.launches_per_call({7: 16, 8: 15, 9: 0}, 16, None)
    assert n is None
    assert [(p.check, p.who, p.measured["pid"]) for p in problems] == [
        (Check.OVERHEAD, "user", 8),
        (Check.OVERHEAD, "user", 9),
    ]
    n, problems = checks.launches_per_call({7: 16, 8: 32}, 16, None)
    assert n is None and "different number" in problems[0].what
    # More than one a call: `launch` must say which, and be below that number.
    n, (problem,) = checks.launches_per_call({7: 32}, 16, None)
    assert (n, problem.check, problem.who, problem.where) == (
        2,
        Check.INPUT,
        "agent",
        "probe.json:/launch",
    )
    assert "launch 2" in checks.launches_per_call({7: 32}, 16, 2)[1][0].what


# --- the register-spill flags (they mark, they do not block) ------------------

# The two probes of /regions/0, as the injector tags them: site 1 goes before its line,
# site 2 after its, and the end bit is what tells them apart (`decode` reads it the same way).
BEGIN_0 = 1
END_0 = 2 | records.TAG_END


def _kernels(original, instrumented):
    """The two builds with the instructions the flags read, nothing else changed."""
    return (
        dataclasses_replace(ORIG_KERNEL, code=tuple(original)),
        dataclasses_replace(INST_KERNEL, code=tuple(instrumented)),
    )


def test_both_levels_of_the_spill_flags_on_evidence_made_for_them(tmp_path):
    """One case of each level, and one instruction that must not be flagged at all.

    The stack write the original already had is in both builds: instrumenting did not
    add it, so no flag may name it. What instrumenting added is one write inside each
    probe's own instructions, and one read in the loop between the two probes.
    """
    original = [Op("FFMA", False), Op("STL", False), Op("FFMA", True), Op("FFMA", True)]
    instrumented = [
        Op("FFMA", False),
        Op("STL", False),  # the kernel's own
        Op("CS2R", True, BEGIN_0),
        Op("STL", True, BEGIN_0),
        Op("STG", True, BEGIN_0),
        Op("FFMA", True),
        Op("LDL", True),  # elsewhere, in the loop, between the two probes
        Op("FFMA", True),
        Op("CS2R", True, END_0),
        Op("STL", True, END_0),
        Op("STG", True, END_0),
    ]
    found = evidence(tmp_path, kernel=_kernels(original, instrumented))
    flags = checks.stack_flags(found)

    probes = [flag for flag in flags if flag["level"] == "probe"]
    assert [(f["declaration"], f["probe"], f["inside"]) for f in probes] == [
        ("probe.json:/regions/0", "region_begin", True),
        ("probe.json:/regions/0", "region_end", False),
    ]
    for flag in probes:
        assert flag["copies"] == 1 and flag["per_execution"] == 1.0
        assert flag["executions"] > 0 and flag["total"] == flag["executions"]
        assert flag["in_loop"] is True
        assert flag["attribution"] == "heuristic"

    (elsewhere,) = [flag for flag in flags if flag["level"] == "elsewhere"]
    assert elsewhere == {
        "level": "elsewhere",
        "count": 1,
        "in_loop": True,
        "between": [
            "probe.json:/regions/0 (region_begin)",
            "probe.json:/regions/0 (region_end)",
        ],
        "declaration": "probe.json:/regions/0",
        "attribution": "heuristic",
    }


def test_an_instruction_between_two_probes_of_different_declarations_is_attributed_to_none(
    tmp_path,
):
    """The rule is deliberately narrow: only when the probe before
    is a declaration's begin and the probe after is that same declaration's end is the
    instruction inside that span. Between one region's end and another's begin it is in
    neither, and guessing the nearest region over-attributes."""
    original = [Op("FFMA", False)]
    instrumented = [
        Op("CS2R", False, END_0),
        Op("STG", False, END_0),
        Op("STL", False),  # between /regions/0's end and /regions/1's begin
        Op("CS2R", False, 3),  # site 3: /regions/1's begin
        Op("STG", False, 3),
        Op("FFMA", False),
    ]
    found = evidence(tmp_path, kernel=_kernels(original, instrumented))
    (flag,) = [f for f in checks.stack_flags(found) if f["level"] == "elsewhere"]
    assert flag["declaration"] is None
    assert flag["between"] == [
        "probe.json:/regions/0 (region_end)",
        "probe.json:/regions/1 (region_begin)",
    ]


def test_what_the_alignment_gets_wrong_when_the_compiler_moves_a_stack_instruction(tmp_path):
    """The known wrong answers, pinned, because they are not on the safe side.

    The two builds are lined up by their mnemonics, and anything the alignment does not
    match counts as added. So two things the compiler does by itself read as additions:

    [measured] **a reordering**: the original's stack write and read swapped places and
    nothing was added, and one of them is flagged (this test).
    [measured] **a replacement**: a stack write where the original had a read - one
    instruction for one, no more stack traffic than before - is flagged as added too
    (`["FFMA", "STL", "FFMA"]` against `["FFMA", "LDL", "FFMA"]` gives one flag).

    Both over-report, and over-reporting at a place where nothing changed is not the
    safe side the way over-marking a loop is: a reader goes to look at a declaration
    that is no worse than it was. So this flag says where stack traffic appears to have
    appeared and nothing about what it costs, and the count is not a count of new stack
    traffic when the compiler has moved things about.

    Pinned rather than fixed: telling a moved instruction from a new one needs more than
    the mnemonics, and whole-function heuristics are noisier than this alignment.
    """
    original = [Op("STL", True), Op("LDL", True)]
    instrumented = [Op("LDL", True), Op("STL", True)]  # swapped; nothing added
    found = evidence(tmp_path, kernel=_kernels(original, instrumented))
    flags = checks.stack_flags(found)
    assert [(flag["level"], flag["count"]) for flag in flags] == [("elsewhere", 1)]
    assert flags[0]["between"] == [None, None]  # no probe on either side of it


def test_nothing_is_flagged_when_nothing_was_read_or_nothing_was_added(tmp_path):
    """`flags: []` is the ordinary answer in the default single-register mode,
    and the three ways of getting there must not be told apart by a reader of the
    field: there is nothing to report in all of them."""
    added_none = [
        Op("FFMA", False),
        Op("CS2R", False, BEGIN_0),
        Op("STG", False, BEGIN_0),
    ]
    nothing = evidence(tmp_path, kernel=_kernels([Op("FFMA", False)], added_none))
    assert checks.stack_flags(nothing) == ()

    unread = evidence(tmp_path / "b", kernel=(ORIG_KERNEL, INST_KERNEL))  # no code kept
    assert unread.kernel[1].code == () and checks.stack_flags(unread) == ()

    with_stack = [Op("CS2R", False, BEGIN_0), Op("STL", False, BEGIN_0)]
    unnamed = dataclasses_replace(
        evidence(tmp_path / "c", kernel=_kernels([Op("FFMA", False)], with_stack)),
        platform=H20.model_copy(update={"stack_instructions": ()}),
    )
    assert checks.stack_flags(unnamed) == ()


def test_overhead_guards_against_zero_original_duration(tmp_path):
    """A zero original duration must not raise ZeroDivisionError; it reports a
    clean blocking problem with finite JSON-serializable summary numbers."""
    zero = CALLS[:3] + [0.0] * 16
    both_zero = checks.overhead(
        evidence(tmp_path / "a", times={1: zero, 5: zero, 3: zero, 4: zero})
    )
    assert not both_zero.passed
    assert both_zero.problems[0].check == Check.OVERHEAD
    assert both_zero.problems[0].who == "user" and both_zero.problems[0].action == Action.NONE
    json.dumps(both_zero.summary, allow_nan=False)

    inst_nonzero = checks.overhead(evidence(tmp_path / "b", times={1: zero, 5: zero}))
    assert not inst_nonzero.passed
    assert inst_nonzero.summary["by_gpu"]["0"]["overhead_pct"] == 0.0
    json.dumps(inst_nonzero.summary, allow_nan=False)

    # One original run at 0.0 us also must not divide by zero in drift or against_each_run_pct
    one_zero = checks.overhead(evidence(tmp_path / "c", times={1: zero}))
    assert not one_zero.passed
    json.dumps(one_zero.summary, allow_nan=False)


def test_records_launch_shape_uses_platform_warp_size(tmp_path):
    """`_launch_shape` must compute warps per block from `evidence.platform.warp_size`
    rather than hardcoding 32 (e.g. 64-lane wavefront architectures)."""
    wave64 = H20.model_copy(update={"warp_size": 64})
    # 128 threads / 64 = 2 warps -> fits warps_per_cta=2 (hardcoded 32 would falsely claim 4)
    buf_ok = make({0: PRODUCER, 1: CONSUMER}, 4, grid=(1, 1, 1), block=(128, 1, 1))
    ok = dataclasses_replace(
        evidence(tmp_path / "ok", gpus={"0": decode.timeline_of(buf_ok, 2, PLAN)}),
        platform=wave64,
    )
    assert checks.records(ok).passed

    # 192 threads / 64 = 3 warps -> exceeds warps_per_cta=2
    buf_bad = make({0: PRODUCER, 1: CONSUMER}, 6, grid=(1, 1, 1), block=(192, 1, 1))
    bad = dataclasses_replace(
        evidence(tmp_path / "bad", gpus={"0": decode.timeline_of(buf_bad, 2, PLAN)}),
        platform=wave64,
    )
    (problem,) = checks.records(bad).problems
    assert problem.measured["warps_per_cta"] == 3 and problem.measured["built_for"] == 2


def test_records_rejects_outer_loop_monolith_shell_with_agent_move_and_allows_per_tile(tmp_path):
    """Option A: a loop-depth-0 region wrapping a loop into 1 full-warp monolith span with no inner
    probes fails Check.RECORDS (`who='agent'`, `action=Action.MOVE`), while per-tile probes inside
    the loop pass cleanly."""
    import hashlib

    from weaveprof.engine.formats.probe import ProbeSpec
    from weaveprof.engine.frontends import get as frontend_of

    cu = (
        "__global__ void tile_kern(float* out, int n) {\n"
        "    int tid = threadIdx.x;\n"
        "    float acc = 0.0f;\n"
        "    while (tid < n) {\n"
        "        for (int k = 0; k < 64; ++k) {\n"
        "            acc += out[k];\n"
        "        }\n"
        "        out[tid] = acc;\n"
        "        tid += blockDim.x;\n"
        "    }\n"
        "}\n"
    )
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "k.cu").write_text(cu, encoding="utf-8")
    digest = "sha256:" + hashlib.sha256(cu.encode("utf-8")).hexdigest()

    # 1. Bad outer-loop shell: lines [4, 10] wrap the outer `while` loop -> 1 execution spanning 95%
    bad_spec = ProbeSpec.model_validate(
        {
            "kernel": "tile_kern",
            "sources": {"k.cu": digest},
            "regions": [{"name": "whole_loop", "file": "k.cu", "lines": [4, 10]}],
        }
    )
    bad_plan = frontend_of("cuda_cpp").plan(bad_spec, src_dir)
    assert bad_plan.enclosed_loops == {"/regions/0": (4, 10)}
    bad_buf = make(
        {
            0: {
                "t0": 0, "c0": 0, "rate": 1.0, "end": 200_000, "sm": 0,
                "records": [(2_000, 1, 0), (196_000, 2 | END, 0)],
            }
        },
        1,
        grid=(1, 1, 1),
        block=(32, 1, 1),
    )
    bad_ev = dataclasses_replace(
        evidence(tmp_path / "shell_bad", gpus={"0": decode.timeline_of(bad_buf, 1, bad_plan)}),
        probe=bad_spec,
        plan=bad_plan,
    )
    res_bad = checks.records(bad_ev)
    assert not res_bad.passed
    (prob,) = res_bad.problems
    assert (prob.check, prob.action, prob.who, prob.where) == (
        Check.RECORDS, Action.MOVE, "agent", "probe.json:/regions/0/lines"
    )
    assert prob.measured["enclosed_loop_lines"] == [4, 10]

    # 2. Good per-tile probe: lines [5, 7] wrap the inner K-loop INSIDE `while (tid < n)` -> passes!
    good_spec = ProbeSpec.model_validate(
        {
            "kernel": "tile_kern",
            "sources": {"k.cu": digest},
            "regions": [{"name": "tile_k_loop", "file": "k.cu", "lines": [5, 7]}],
        }
    )
    good_plan = frontend_of("cuda_cpp").plan(good_spec, src_dir)
    assert good_plan.enclosed_loops == {}
    good_recs = [
        pt
        for it in range(16)
        for pt in ((it * 12_000 + 500, 1, 0), (it * 12_000 + 11_000, 2 | END, 0))
    ]
    good_buf = make(
        {0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 200_000, "sm": 0, "records": good_recs}},
        1,
        grid=(1, 1, 1),
        block=(32, 1, 1),
    )
    good_ev = dataclasses_replace(
        evidence(tmp_path / "shell_good", gpus={"0": decode.timeline_of(good_buf, 1, good_plan)}),
        probe=good_spec,
        plan=good_plan,
    )
    assert checks.records(good_ev).passed

    # 3. No false positive on `small_loop + expensive_call()` or cross-function inner helper probes
    cu_helper = (
        "__device__ void do_tile(float* out, int tid) {\n"
        "    out[tid] += 1.0f;\n"
        "}\n"
        "__global__ void helper_kern(float* out, int n) {\n"
        "    int tid = threadIdx.x;\n"
        "    for (int i = 0; i < 4; ++i) {\n"
        "        out[tid] += 0.5f;\n"
        "    }\n"
        "    do_tile(out, tid);\n"
        "    while (tid < n) {\n"
        "        do_tile(out, tid);\n"
        "        tid += blockDim.x;\n"
        "    }\n"
        "}\n"
    )
    h_dir = tmp_path / "src_h"
    h_dir.mkdir()
    (h_dir / "h.cu").write_text(cu_helper, encoding="utf-8")
    h_sha = "sha256:" + hashlib.sha256(cu_helper.encode("utf-8")).hexdigest()
    h_spec = ProbeSpec.model_validate(
        {
            "kernel": "helper_kern",
            "sources": {"h.cu": h_sha},
            "regions": [
                {"name": "loop_plus_call", "file": "h.cu", "lines": [6, 9]},
                {"name": "outer_with_helper", "file": "h.cu", "lines": [10, 13]},
                {"name": "inner_helper", "file": "h.cu", "lines": [2, 2]},
            ],
        }
    )
    h_plan = frontend_of("cuda_cpp").plan(h_spec, h_dir)
    # `loop_plus_call` has a sibling call outside the loop -> NOT in enclosed_loops!
    assert "/regions/0" not in h_plan.enclosed_loops
    assert h_plan.enclosed_loops == {"/regions/1": (10, 13)}
    # At runtime `inner_helper` executes inside `outer_with_helper` -> NOT rejected!
    h_recs = [
        (500, 1, 0), (5_000, 5, 0), (8_000, 6 | END, 0), (9_000, 2 | END, 0),
        (10_000, 3, 0),
        (12_000, 5, 0), (50_000, 6 | END, 0),
        (52_000, 5, 0), (90_000, 6 | END, 0),
        (195_000, 4 | END, 0),
    ]
    h_buf = make(
        {0: {"t0": 0, "c0": 0, "rate": 1.0, "end": 200_000, "sm": 0, "records": h_recs}},
        1,
        grid=(1, 1, 1),
        block=(32, 1, 1),
    )
    h_ev = dataclasses_replace(
        evidence(tmp_path / "shell_helper", gpus={"0": decode.timeline_of(h_buf, 1, h_plan)}),
        probe=h_spec,
        plan=h_plan,
    )
    assert checks.records(h_ev).passed


# --- Diagnostic checks: launches, overhead, and binary inspection -----------


def test_launches_per_call_separates_zero_matches_and_classifies_diagnostics():
    """Zero-match launch counts are reported apart from non-multiples, attach
    pre-filter trace diagnostics (`capture_missing` vs `symbol_mismatch`), and never
    nudge `probe.launch`, while preserving strict 15/16, 16/16, and 32/16 gates."""
    # 1. Zero match without diagnostics: explicit 0-launch wording, never "not the same number".
    n, (p_plain,) = checks.launches_per_call({9: 0}, 16, None)
    assert n is None
    assert (p_plain.check, p_plain.action, p_plain.who, p_plain.where) == (
        Check.OVERHEAD,
        Action.NONE,
        "user",
        None,
    )
    assert "0 launches" in p_plain.what and "not the same number" not in p_plain.what
    assert p_plain.measured == {"pid": 9, "launches": 0, "calls": 16}

    # 2. Zero match with diagnostics: PID absent or 0 total kernels -> capture_missing.
    diag_missing = {
        7: {
            "seen_in_trace": np.bool_(False),
            "total_kernels": np.int64(0),
            "matched_kernels": np.int64(0),
            "trace_devices": (),
            "sample_names": (),
        },
        8: {
            "seen_in_trace": True,
            "total_kernels": 0,
            "matched_kernels": 0,
            "trace_devices": [0],
            "sample_names": [],
        },
    }
    n, problems = checks.launches_per_call(
        {7: 0, 8: 0}, 16, None, diagnostics=diag_missing, run_name="run1-orig"
    )
    assert n is None and len(problems) == 2
    for prob, pid in zip(problems, (7, 8), strict=True):
        assert (prob.check, prob.action, prob.who, prob.where) == (
            Check.OVERHEAD,
            Action.NONE,
            "user",
            None,
        )
        assert "0 traced kernels" in prob.what and "outside capture range" in prob.what
        assert prob.measured["pid"] == pid
        assert prob.measured["run"] == "run1-orig"
        assert prob.measured["origin"] == "capture_missing"
        assert prob.measured["cause"] == "capture_missing"
        assert prob.measured["diagnostics"]["total_kernels"] == 0
        json.dumps(prob.measured)  # JSON-serializable even when input had numpy scalars

    # 3. Zero match with diagnostics: other kernels seen, 0 matched -> symbol_mismatch.
    diag_mismatch = {
        11: {
            "seen_in_trace": True,
            "total_kernels": 24,
            "matched_kernels": 0,
            "trace_devices": [0],
            "sample_names": ["_Z3fooPf", "_Z3barPf"],
        }
    }
    n, (p_sym,) = checks.launches_per_call(
        {11: 0}, 16, None, diagnostics=diag_mismatch, run_name="run3-inst"
    )
    assert n is None
    assert (p_sym.check, p_sym.action, p_sym.who, p_sym.where) == (
        Check.OVERHEAD,
        Action.NONE,
        "user",
        None,
    )
    assert "24 other traced kernels" in p_sym.what and "0 matched" in p_sym.what
    assert p_sym.measured["origin"] == "symbol_mismatch"
    assert p_sym.measured["cause"] == "symbol_mismatch"
    assert p_sym.measured["run"] == "run3-inst"
    assert p_sym.measured["diagnostics"]["sample_names"] == ["_Z3fooPf", "_Z3barPf"]

    # 4. Non-multiple (15/16), exact multiple (16/16), and multi-launch (32/16) stay strict.
    n_bad, (p_nonmult,) = checks.launches_per_call(
        {5: 15}, 16, None, diagnostics={5: {"seen_in_trace": True, "total_kernels": 15}},
        run_name="run5-orig",
    )
    assert n_bad is None and "not the same number in each call" in p_nonmult.what
    assert p_nonmult.measured["run"] == "run5-orig"
    assert p_nonmult.measured["diagnostics"]["total_kernels"] == 15
    assert checks.launches_per_call({5: 16}, 16, None) == (1, [])
    n_two, (p_need_launch,) = checks.launches_per_call({5: 32}, 16, None)
    assert (n_two, p_need_launch.check, p_need_launch.where, p_need_launch.action) == (
        2,
        Check.INPUT,
        "probe.json:/launch",
        Action.FIX_INPUT,
    )
    assert checks.launches_per_call({5: 32}, 16, 1) == (2, [])
    with pytest.raises(ValueError, match="positive"):
        checks.launches_per_call({5: 16}, 0, None)


def test_overhead_drift_wording_distinguishes_call_vs_kernel_and_records_per_run_medians(
    tmp_path,
):
    """`basis == 'call'` reports call-level variance (not kernel variance), `basis == 'kernel'`
    keeps kernel-level variance wording, `by_gpu` exposes exact `orig_medians_us` /
    `inst_medians_us`, and ±5% drift / ±10% overhead gates remain strictly enforced."""
    # 1. Call-basis drift > 5%: wording says calls, not kernel; per-run medians recorded.
    call_drift = checks.overhead(
        evidence(
            tmp_path / "call_drift",
            times={
                1: CALLS[:3] + [100.125] * 16,
                5: CALLS[:3] + [106.25] * 16,
                3: CALLS[:3] + [101.5] * 16,
                4: CALLS[:3] + [102.75] * 16,
            },
        )
    )
    assert not call_drift.passed
    (p_call,) = call_drift.problems
    assert "the calls vary too much to measure the probes' cost" in p_call.what
    assert "the kernel varies" not in p_call.what
    assert "the timed calls themselves vary" in call_drift.next
    assert "the kernel itself varies" not in call_drift.next
    gpu_call = call_drift.summary["by_gpu"]["0"]
    assert gpu_call["orig_medians_us"] == [100.125, 106.25]
    assert gpu_call["inst_medians_us"] == [101.5, 102.75]

    # 2. Kernel-basis drift > 5%: wording keeps kernel variance; both by_gpu & call_by_gpu have
    # per-run medians.
    base = evidence(tmp_path / "kern_drift")
    runs = (*base.original, *base.instrumented)
    traced_runs = [
        {g: dataclasses_replace(p, kernel_ns=np.full(16, ns)) for g, p in run.items()}
        for run, ns in zip(runs, (50_125, 53_250, 50_500, 51_250), strict=True)
    ]
    kern_ev = dataclasses_replace(
        base, original=tuple(traced_runs[:2]), instrumented=tuple(traced_runs[2:])
    )
    kern_drift = checks.overhead(kern_ev)
    assert not kern_drift.passed
    (p_kern,) = kern_drift.problems
    assert "the kernel varies too much to measure the probes' cost" in p_kern.what
    assert "the kernel itself varies" in kern_drift.next
    assert kern_drift.summary["by_gpu"]["0"]["orig_medians_us"] == [50.125, 53.25]
    assert kern_drift.summary["by_gpu"]["0"]["inst_medians_us"] == [50.5, 51.25]
    assert kern_drift.summary["call_by_gpu"]["0"]["orig_medians_us"] == [100.0, 100.0]

    # 3. Strict ±5% drift and ±10% overhead boundaries remain unchanged.
    at_drift = checks.overhead(evidence(tmp_path / "d5", times={5: CALLS[:3] + [105.0] * 16}))
    assert at_drift.passed
    over_drift = checks.overhead(evidence(tmp_path / "d51", times={5: CALLS[:3] + [105.1] * 16}))
    assert not over_drift.passed
    at_lim = checks.overhead(
        evidence(tmp_path / "o10", times={3: CALLS[:3] + [110.0] * 16, 4: CALLS[:3] + [110.0] * 16})
    )
    assert at_lim.passed
    over_lim_calls = CALLS[:3] + [110.1] * 16
    over_lim = checks.overhead(
        evidence(tmp_path / "o101", times={3: over_lim_calls, 4: over_lim_calls})
    )
    assert not over_lim.passed


def test_structure_cross_checks_unmatched_static_probes_against_runtime_records(tmp_path):
    """Static unmatched probes observed at runtime move into `static_unmatched_but_observed`
    with exact summed `observed_count`, truly unobserved ones remain in `missing_probes`,
    ambiguous unpaired spans do not clear an end probe, and raw Buffers work too."""
    # Omit tags for: site 1 (/regions/0 begin), site 2 (/regions/0 end),
    # site 7 (/async/0 issue), and site 5 (/regions/2 begin).
    omitted = {1, 2 | records.TAG_END, 7, 5}
    inst_partial = kernel(probes=TAGS - omitted)

    # Multi-GPU runtime records: /regions/0 ran 1x on GPU 0 and 2x on GPU 1 (= 3 total);
    # /async/0 issued 1x on GPU 0 and 2x on GPU 1 (= 3 total); /regions/2 ran 0x on both.
    consumer_no_c = {"records": [(105, B, 0), (170, B_, 0)], "end": 200}
    gpu0 = timeline({0: PRODUCER, 1: consumer_no_c})
    prod2 = {
        "records": [
            (110, A, 0),
            (120, ISSUE, 0),
            (130, A_, 0),
            (140, A, 0),
            (145, ISSUE, 1),
            (155, A_, 0),
        ],
        "end": 200,
    }
    gpu1 = timeline({0: prod2, 1: consumer_no_c})
    res = checks.structure(
        evidence(
            tmp_path / "multi", kernel=(ORIG_KERNEL, inst_partial), gpus={"0": gpu0, "1": gpu1}
        )
    )
    assert res.passed
    assert res.summary["missing_probes"] == [
        {"id": 5, "file": "k.cu", "line": 22, "before": True}
    ]
    assert res.summary["static_unmatched_but_observed"] == [
        {"id": 1, "file": "k.cu", "line": 10, "before": True, "observed_count": 3},
        {"id": 2, "file": "k.cu", "line": 12, "before": False, "observed_count": 3},
        {"id": 7, "file": "k.cu", "line": 14, "before": True, "observed_count": 3},
    ]

    # Unpaired begins (0 paired spans) must NOT falsely clear a missing END probe.
    unpaired_only = timeline({0: {"records": [(110, A, 0)], "end": 200}, 1: consumer_no_c})
    res_unp = checks.structure(
        evidence(
            tmp_path / "unpaired",
            kernel=(ORIG_KERNEL, kernel(probes=TAGS - {2 | records.TAG_END})),
            gpus={"0": unpaired_only},
        )
    )
    assert res_unp.summary["missing_probes"] == [
        {"id": 2, "file": "k.cu", "line": 12, "before": False}
    ]
    assert res_unp.summary["static_unmatched_but_observed"] == []

    # Empty records keeps 100% backward compatibility.
    res_empty = checks.structure(
        evidence(tmp_path / "empty", kernel=(ORIG_KERNEL, inst_partial), gpus={})
    )
    assert [p["id"] for p in res_empty.summary["missing_probes"]] == [1, 2, 5, 7]
    assert res_empty.summary["static_unmatched_but_observed"] == []

    # Raw Buffer fallback counts exact non-system probe tags directly.
    raw_buf = make({0: PRODUCER, 1: consumer_no_c}, 2)
    res_raw = checks.structure(
        evidence(tmp_path / "raw", kernel=(ORIG_KERNEL, inst_partial), gpus={"0": raw_buf})
    )
    assert [p["id"] for p in res_raw.summary["missing_probes"]] == [5]
    assert res_raw.summary["static_unmatched_but_observed"] == [
        {"id": 1, "file": "k.cu", "line": 10, "before": True, "observed_count": 1},
        {"id": 2, "file": "k.cu", "line": 12, "before": False, "observed_count": 1},
        {"id": 7, "file": "k.cu", "line": 14, "before": True, "observed_count": 1},
    ]


def test_launches_per_call_normalizes_numpy_scalars_and_bytes_for_json_and_pydantic():
    """Outer numeric inputs (`counts`, `calls`, `launch`) and bytes/numpy values inside
    `diagnostics` are normalized so both `json.dumps` and `Problem.model_dump_json()` succeed."""
    diag = {
        3: {
            "seen_in_trace": np.bool_(True),
            "total_kernels": np.int64(5),
            "matched_kernels": np.int32(0),
            "trace_devices": (np.int64(1),),
            "sample_names": (np.str_("sym_str"), np.bytes_(b"sym_bytes"), b"raw_bytes"),
        }
    }
    cases = [
        ({np.int64(3): 0}, 16, None),
        ({3: np.int64(15)}, 16, None),
        ({3: 0}, np.int32(16), None),
        ({3: np.int32(32)}, 16, None),
        ({3: 16}, 16, np.int64(-1)),
        ({np.int64(1): np.int32(16), np.int64(2): np.int32(32)}, np.int16(16), None),
    ]
    for counts, calls, launch in cases:
        n, problems = checks.launches_per_call(counts, calls, launch, diag, "run5")
        assert n is None or type(n) is int
        assert problems
        for p in problems:
            json.dumps(p.measured, allow_nan=False)
            dumped = p.model_dump_json()
            assert isinstance(dumped, str)
    _, (p_sym,) = checks.launches_per_call({np.int64(3): 0}, np.int32(16), None, diag, "run1")
    assert p_sym.measured["diagnostics"]["sample_names"] == ["sym_str", "sym_bytes", "raw_bytes"]


def test_overhead_per_run_medians_preserve_exact_half_nanosecond_even_sample_values(tmp_path):
    """Even-length sample sets with different middle values preserve exact half-nanosecond
    per-run medians in `orig_medians_us` / `inst_medians_us` without 3-decimal truncation."""
    base = evidence(
        tmp_path / "exact_med",
        times={
            1: CALLS[:3] + [100.125, 100.126] * 8,
            5: CALLS[:3] + [106.25] * 16,
            3: CALLS[:3] + [101.5, 101.501] * 8,
            4: CALLS[:3] + [102.75] * 16,
        },
    )
    runs = (*base.original, *base.instrumented)
    kernel_runs = [
        {g: dataclasses_replace(p, kernel_ns=np.array(ns)) for g, p in run.items()}
        for run, ns in zip(
            runs,
            ([50_125, 50_126] * 8, [53_250] * 16, [50_500, 50_501] * 8, [51_250] * 16),
            strict=True,
        )
    ]
    traced = dataclasses_replace(
        base, original=tuple(kernel_runs[:2]), instrumented=tuple(kernel_runs[2:])
    )
    res = checks.overhead(traced)
    assert not res.passed
    assert res.summary["by_gpu"]["0"]["orig_medians_us"] == [50.1255, 53.25]
    assert res.summary["by_gpu"]["0"]["inst_medians_us"] == [50.5005, 51.25]
    assert res.summary["call_by_gpu"]["0"]["orig_medians_us"] == [100.1255, 106.25]
    assert res.summary["call_by_gpu"]["0"]["inst_medians_us"] == [101.5005, 102.75]


def test_structure_shared_site_event_dedup_handles_cross_segment_same_segment_and_repeats(
    tmp_path,
):
    """Multi-mark shared sites deduplicate by `(segment, endpoint_time)` multiset union:
    - marks sharing one physical record count once (`shared_begin_all`, `shared_wait`);
    - split pairings across segments or distinct times in one segment each count;
    - repeated same-timestamp events preserve multiplicity;
    - unpaired records never infer the missing other endpoint."""
    a, b_ref = "/regions/0", "/regions/1"
    beg, end = SiteKind.REGION_BEGIN, SiteKind.REGION_END
    shared_beg = dataclasses_replace(
        PLAN,
        sites=(
            site(1, 10, True, (beg, a), (beg, b_ref)),
            site(2, 11, False, (end, a)),
            site(3, 12, False, (end, b_ref)),
        ),
    )
    shared_end = dataclasses_replace(
        PLAN,
        sites=(
            site(1, 10, True, (beg, a)),
            site(2, 11, True, (beg, b_ref)),
            site(3, 12, False, (end, a), (end, b_ref)),
        ),
    )
    no_static = (ORIG_KERNEL, kernel(probes=frozenset()))

    def _obs(sub_name, plan, groups, custom_records=None):
        segs = (
            custom_records
            if custom_records is not None
            else {
                i: {"records": [(110 + 10 * j, tag, 0) for j, tag in enumerate(tags)], "end": 200}
                for i, tags in enumerate(groups)
            }
        )
        buf = make(segs, len(segs))
        tl = decode.timeline_of(buf, 1, plan)
        r_tl = checks.structure(
            evidence(tmp_path / f"{sub_name}_tl", plan=plan, kernel=no_static, gpus={"0": tl})
        )
        r_raw = checks.structure(
            evidence(tmp_path / f"{sub_name}_raw", plan=plan, kernel=no_static, gpus={"0": buf})
        )
        tl_obs = r_tl.summary["static_unmatched_but_observed"]
        raw_obs = r_raw.summary["static_unmatched_but_observed"]
        tl_out = (
            [(x["id"], x["before"], x["observed_count"]) for x in tl_obs],
            [x["id"] for x in r_tl.summary["missing_probes"]],
        )
        raw_out = (
            [(x["id"], x["before"], x["observed_count"]) for x in raw_obs],
            [x["id"] for x in r_raw.summary["missing_probes"]],
        )
        return tl_out, raw_out

    # 1. Shared begin pairing both ends in each of 2 segments -> 2 physical executions of site 1
    tl_all, raw_all = _obs("sb_all", shared_beg, [[1, 2 | END, 3 | END], [1, 2 | END, 3 | END]])
    assert tl_all == raw_all == ([(1, True, 2), (2, False, 2), (3, False, 2)], [])

    # 2. Cross-segment split pairing: seg 0 pairs /regions/0, seg 1 pairs /regions/1 -> site 1 = 2
    tl_bx, raw_bx = _obs("sb_xseg", shared_beg, [[1, 2 | END], [1, 3 | END]])
    assert tl_bx == raw_bx == ([(1, True, 2), (2, False, 1), (3, False, 1)], [])

    # 3. Same-segment different-time split pairing -> site 1 = 2
    tl_bs, raw_bs = _obs("sb_sseg", shared_beg, [[1, 2 | END, 1, 3 | END]])
    assert tl_bs == raw_bs == ([(1, True, 2), (2, False, 1), (3, False, 1)], [])

    # 4. Shared end split across segments AND within same segment -> site 3 = 2
    tl_ex, raw_ex = _obs("se_xseg", shared_end, [[1, 3 | END], [2, 3 | END]])
    assert tl_ex == raw_ex == ([(1, True, 1), (2, True, 1), (3, False, 2)], [])
    tl_es, raw_es = _obs("se_sseg", shared_end, [[1, 3 | END, 2, 3 | END]])
    assert tl_es == raw_es == ([(1, True, 1), (2, True, 1), (3, False, 2)], [])

    # 5. Shared wait (2 async ops on one wait begin/end pair) -> 1 execution each, not 2
    wait_plan, _ = shared_wait_plan()
    tl_w, raw_w = _obs("shared_wait", wait_plan, [[7, 10, 8, 9 | END]])
    assert tl_w == raw_w == ([(7, True, 1), (10, True, 1), (8, True, 1), (9, False, 1)], [])

    # 6. Repeated same-timestamp events preserve multiplicity (count = 2)
    dup_recs = [(110, 1, 0), (110, 2 | END, 0), (110, 1, 0), (110, 2 | END, 0)]
    tl_rep, raw_rep = _obs(
        "same_ts", shared_beg, [], custom_records={0: {"records": dup_recs, "end": 200}}
    )
    assert tl_rep == raw_rep == ([(1, True, 2), (2, False, 2)], [3])


# --- Diagnostic checks: output tolerance, multi-GPU drift, and launches -----


def test_compiled_kernel_splits_zero_hit_from_multi_hit_with_scan_counts():
    """0-hit rejections use a dedicated troubleshooting `next` (compiler arch flags,
    `run.json:/binary`, JIT cache outside isolated `HOME`) and report `binaries_scanned` /
    `files_scanned`, while >1-hit rejections keep the multi-candidate non-selection `next`."""
    # 1. Instrumented 0-hit: empty scan
    with pytest.raises(Rejected) as rej_empty:
        checks.compiled_kernel([ORIG_KERNEL], [], PLAN, H20)
    (p_empty,) = rej_empty.value.problems
    assert "0 compiled kernels" in p_empty.what
    assert p_empty.measured["binaries_scanned"] == 0
    assert p_empty.measured["files_scanned"] == 0
    assert "run.json:/binary" in rej_empty.value.next
    assert "HOME" in rej_empty.value.next
    assert "does not choose among several" not in rej_empty.value.next
    json.dumps(p_empty.measured, allow_nan=False)
    assert isinstance(p_empty.model_dump_json(), str)

    # 2. Instrumented 0-hit: 3 instances across 2 files, none matching probes/arch
    scanned_inst = [
        kernel(file=Path("a.o"), name="_Z1av", probes=frozenset()),
        kernel(file=Path("a.o"), name="_Z1bv", probes=frozenset()),
        kernel(file=Path("b.o"), name="_Z1cv", arch="sm_80"),
    ]
    with pytest.raises(Rejected) as rej_inst_none:
        checks.compiled_kernel([ORIG_KERNEL], scanned_inst, PLAN, H20)
    (p_inst_none,) = rej_inst_none.value.problems
    assert "0 compiled kernels" in p_inst_none.what
    assert p_inst_none.measured["build"] == "instrumented"
    assert p_inst_none.measured["binaries_scanned"] == 3
    assert p_inst_none.measured["files_scanned"] == 2
    assert rej_inst_none.value.next == rej_empty.value.next

    # 3. Original 0-hit: 2 non-matching instances in 1 file
    scanned_orig = [
        dataclasses_replace(ORIG_KERNEL, file=Path("orig.o"), name="_Z5otherv"),
        dataclasses_replace(ORIG_KERNEL, file=Path("orig.o"), arch="sm_80"),
    ]
    with pytest.raises(Rejected) as rej_orig_none:
        checks.compiled_kernel(scanned_orig, [INST_KERNEL], PLAN, H20)
    (p_orig_none,) = rej_orig_none.value.problems
    assert "0 compiled kernels" in p_orig_none.what
    assert p_orig_none.measured["build"] == "original"
    assert p_orig_none.measured["binaries_scanned"] == 2
    assert p_orig_none.measured["files_scanned"] == 1
    assert rej_orig_none.value.next == rej_empty.value.next

    # 4. >1-hit (instrumented & original): distinct multi-candidate `next`
    two_inst = [kernel(name="_Z1kILi1EEvv"), kernel(name="_Z1kILi2EEvv")]
    with pytest.raises(Rejected) as rej_inst_multi:
        checks.compiled_kernel([ORIG_KERNEL], two_inst, PLAN, H20)
    assert "does not choose among several" in rej_inst_multi.value.next
    assert rej_inst_multi.value.next != rej_empty.value.next

    two_orig = [ORIG_KERNEL, dataclasses_replace(ORIG_KERNEL, file=Path("k2.o"), registers=96)]
    with pytest.raises(Rejected) as rej_orig_multi:
        checks.compiled_kernel(two_orig, [INST_KERNEL], PLAN, H20)
    assert rej_orig_multi.value.problems[0].measured["build"] == "original"
    assert "does not choose among several" in rej_orig_multi.value.next
    assert rej_orig_multi.value.next != rej_orig_none.value.next


def test_output_rtol_scales_by_reference_and_instrumented_agrees_uses_reference_first(tmp_path):
    """`rtol` and `max_rel_diff` both use reference `a` (`x`) as denominator; non-finite
    reference values never pass tolerance against finite outputs; `_instrumented_agrees` passes
    `(original, inst)` in reference-first order."""
    ref = np.array([10.0], "<f4")
    # 1. y < x: |10 - 9| = 1.0 <= 0.1 * |10.0| = 1.0 -> PASS (old rtol*|y| = 0.9 failed!)
    low = np.array([9.0], "<f4")
    res_pass = checks.output(
        evidence(
            tmp_path / "low",
            orig=((ref, ref), (ref, ref)),
            inst=(low, ref),
            tolerance=Tolerance(rtol=0.1, atol=0.0),
        )
    )
    assert res_pass.passed
    assert res_pass.summary["inst_vs_orig"]["max_abs_diff"] == pytest.approx(1.0)
    assert res_pass.summary["inst_vs_orig"]["max_rel_diff"] == pytest.approx(0.1)

    # 2. y > x: |10 - 12| = 2.0 > 0.18 * |10.0| = 1.8 -> FAIL (old rtol*|y| = 2.16 passed!)
    high = np.array([12.0], "<f4")
    res_fail = checks.output(
        evidence(
            tmp_path / "high",
            orig=((ref, ref), (ref, ref)),
            inst=(high, ref),
            tolerance=Tolerance(rtol=0.18, atol=0.0),
        )
    )
    assert not res_fail.passed
    assert res_fail.problems[0].measured["max_rel_diff"] == pytest.approx(0.2)

    # 3. Card example: x=10.0, y=10.2, rtol=0.015 -> FAIL with rel diff against x=10.0 (~0.02)
    slight = np.array([10.2], "<f4")
    res_slight = checks.output(
        evidence(
            tmp_path / "slight",
            orig=((ref, ref), (ref, ref)),
            inst=(slight, ref),
            tolerance=Tolerance(rtol=0.015, atol=0.0),
        )
    )
    assert not res_slight.passed
    expected_rel = abs(float(slight[0]) - float(ref[0])) / float(ref[0])
    assert res_slight.problems[0].measured["max_rel_diff"] == pytest.approx(expected_rel)

    # 4. `_instrumented_agrees` passes (original, inst): stateful call with call 4 = 10.0 -> 9.0
    # agrees within rtol=0.1 ONLY when original=10.0 is reference `a`.
    late = np.array([20.0], "<f4")
    res_stateful = checks.output(
        evidence(
            tmp_path / "stateful",
            orig=((ref, late), (ref, late)),
            inst=(low, late),
            tolerance=Tolerance(rtol=0.1, atol=0.0),
        )
    )
    assert not res_stateful.passed
    assert res_stateful.problems[0].action == Action.MAKE_CALL_REPEATABLE

    # 5. Infinite reference vs finite output must NOT pass tolerance (`inf <= rtol * inf`).
    inf_ref = np.array([1.0, np.inf], "<f4")
    fin_inst = np.array([1.0, 2.0], "<f4")
    res_inf = checks.output(
        evidence(
            tmp_path / "inf",
            orig=((inf_ref, inf_ref), (inf_ref, inf_ref)),
            inst=(fin_inst, inf_ref),
            tolerance=Tolerance(rtol=0.1, atol=1.0),
        )
    )
    assert not res_inf.passed
    json.dumps(res_inf.summary, allow_nan=False)
    json.dumps(res_inf.problems[0].measured, allow_nan=False)


def test_output_reports_distinct_max_abs_and_max_rel_coordinates_and_values(tmp_path):
    """`max_rel_at` and `max_rel_values` pinpoint the largest relative error independently of
    `at` and `values` (the largest absolute error), and zero-reference diffs still point to a
    differing element."""
    ref = np.array([[10.0, 1000.0], [0.25, 4.0]], "<f4")
    # [0, 1]: abs=5.0, rel=0.005 (max abs); [1, 0]: abs=0.25, rel=1.0 (max rel).
    cand = np.array([[10.0, 1005.0], [0.5, 4.0]], "<f4")
    res = checks.output(
        evidence(tmp_path / "split", orig=((ref, ref), (ref, ref)), inst=(cand, ref))
    )
    assert not res.passed
    m = res.problems[0].measured
    assert m["at"] == [0, 1] and m["values"] == [1000.0, 1005.0] and m["max_abs_diff"] == 5.0
    assert m["max_rel_at"] == [1, 0] and m["max_rel_values"] == [0.25, 0.5]
    assert m["max_rel_diff"] == pytest.approx(1.0)
    json.dumps(m, allow_nan=False)
    assert isinstance(res.problems[0].model_dump_json(), str)

    # Only differing element has reference x == 0.0 -> max_rel_at still points to [1], not [0].
    ref_z = np.array([1.0, 0.0], "<f4")
    cand_z = np.array([1.0, 0.5], "<f4")
    res_z = checks.output(
        evidence(tmp_path / "zero_ref", orig=((ref_z, ref_z), (ref_z, ref_z)), inst=(cand_z, ref_z))
    )
    mz = res_z.problems[0].measured
    assert mz["at"] == [1] and mz["max_rel_at"] == [1]
    assert mz["max_rel_values"] == [0.0, 0.5] and mz["max_rel_diff"] == 0.0


def test_output_tolerance_keeps_strict_bitwise_flags_reports_summaries_and_orig_noise(tmp_path):
    """In tolerance mode, `orig_*_identical` stays strictly bitwise while `*_within_tolerance`
    tracks tolerance pass, `orig_vs_orig`/`inst_vs_orig` expose exact error magnitudes, and an
    out-of-tolerance instrumented failure attaches `orig_vs_orig_bitwise` only when original
    itself has non-zero bitwise noise."""
    base = np.array([10.0, 20.0, 30.0, 40.0], "<f4")
    orig_noise = changed(base, 1, 20.5)  # abs=0.5, rel=0.025 (within atol=1.0)
    inst_ok = changed(base, 2, 30.25)  # abs=0.25, rel=0.25/30 (within atol=1.0)
    tol = Tolerance(rtol=0.0, atol=1.0)

    # 1. Both original and instrumented within tolerance, but neither bitwise identical
    res_ok = checks.output(
        evidence(
            tmp_path / "ok",
            orig=((base, orig_noise), (orig_noise, base)),
            inst=(inst_ok, base),
            tolerance=tol,
        )
    )
    assert res_ok.passed
    s = res_ok.summary
    assert s["mode"] == "tolerance"
    assert s["orig_repeat_identical"] is False
    assert s["orig_rerun_identical"] is False
    assert s["orig_repeat_within_tolerance"] is True
    assert s["orig_rerun_within_tolerance"] is True
    assert s["orig_vs_orig"]["max_abs_diff"] == pytest.approx(0.5)
    assert s["orig_vs_orig"]["max_rel_diff"] == pytest.approx(0.5 / 20.0)
    assert s["orig_vs_orig"]["elements_differing"] == 4
    assert s["orig_vs_orig"]["of"] == 16
    assert s["orig_vs_orig"]["max_abs_gpu"] == "0" and s["orig_vs_orig"]["max_abs_output"] == "C"
    assert s["orig_vs_orig"]["max_rel_gpu"] == "0" and s["orig_vs_orig"]["max_rel_output"] == "C"
    # Call-aligned inst_vs_orig: call 4 (inst_ok vs base=0.25), call 5 (base vs orig_noise=0.5)
    assert s["inst_vs_orig"]["max_abs_diff"] == pytest.approx(0.5)
    assert s["inst_vs_orig"]["max_rel_diff"] == pytest.approx(0.5 / 20.5)
    assert s["inst_vs_orig"]["elements_differing"] == 2
    assert s["inst_vs_orig"]["of"] == 8
    assert s["inst_vs_orig"]["max_abs_gpu"] == "0" and s["inst_vs_orig"]["max_abs_output"] == "C"
    assert s["inst_vs_orig"]["max_rel_gpu"] == "0" and s["inst_vs_orig"]["max_rel_output"] == "C"
    json.dumps(s, allow_nan=False)

    # 2. Instrumented exceeds tolerance while original has non-zero bitwise noise -> attach summary
    inst_bad = changed(base, 0, 12.0)  # abs=2.0 > atol=1.0
    res_bad_noisy = checks.output(
        evidence(
            tmp_path / "bad_noisy",
            orig=((base, orig_noise), (orig_noise, base)),
            inst=(inst_bad, base),
            tolerance=tol,
        )
    )
    assert not res_bad_noisy.passed
    (p_noisy,) = res_bad_noisy.problems
    assert "orig_vs_orig_bitwise" in p_noisy.measured
    bw = p_noisy.measured["orig_vs_orig_bitwise"]
    assert bw["max_abs_diff"] == pytest.approx(0.5)
    assert bw["elements_differing"] == 4 and bw["of"] == 16
    json.dumps(p_noisy.measured, allow_nan=False)
    assert isinstance(p_noisy.model_dump_json(), str)

    # 3. Instrumented exceeds tolerance while original is bitwise identical -> omit bitwise summary
    res_bad_clean = checks.output(
        evidence(
            tmp_path / "bad_clean",
            orig=((base, base), (base, base)),
            inst=(inst_bad, base),
            tolerance=tol,
        )
    )
    assert not res_bad_clean.passed
    (p_clean,) = res_bad_clean.problems
    assert "orig_vs_orig_bitwise" not in p_clean.measured


def test_output_summaries_handle_byte_dtypes_and_shape_mismatches_without_crashing(tmp_path):
    """Non-numeric dtypes (`torch.float8_e4m3fn`) and shape mismatches never crash summary
    aggregation and stay strictly JSON-serializable."""
    good = np.array([1, 2, 3, 4], np.uint8)
    bad = changed(good, 2, 9)
    res_fp8 = checks.output(
        evidence(
            tmp_path / "fp8",
            orig=((good, good), (good, bad)),
            inst=(bad, good),
            dtype="torch.float8_e4m3fn",
            tolerance=Tolerance(rtol=1.0, atol=1.0),
        )
    )
    assert not res_fp8.passed
    assert res_fp8.summary["orig_vs_orig"]["compared"] == "bytes"
    assert res_fp8.summary["orig_vs_orig"]["max_abs_diff"] is None
    assert res_fp8.summary["orig_vs_orig"]["max_rel_diff"] is None
    assert res_fp8.summary["orig_vs_orig"]["bytes_elements_differing"] == 2
    assert res_fp8.summary["orig_vs_orig"]["bytes_of"] == 16
    assert res_fp8.summary["orig_vs_orig"]["bytes_outputs_differing"] == [
        {"gpu": "0", "output": "C"}
    ]
    assert res_fp8.summary["inst_vs_orig"]["compared"] == "bytes"
    assert res_fp8.summary["inst_vs_orig"]["max_abs_diff"] is None
    assert res_fp8.summary["inst_vs_orig"]["max_rel_diff"] is None
    assert res_fp8.summary["inst_vs_orig"]["bytes_elements_differing"] == 1
    assert res_fp8.summary["inst_vs_orig"]["bytes_of"] == 8
    json.dumps(res_fp8.summary, allow_nan=False)

    res_shape = checks.output(
        evidence(tmp_path / "shape", orig=((X, X), (X, X)), inst=(X.reshape(4, 3), X))
    )
    assert not res_shape.passed
    assert res_shape.summary["inst_vs_orig"]["shape_or_dtype_mismatches"] == [
        {"gpu": "0", "output": "C", "dtype": ["<f4", "<f4"], "shape": [[3, 4], [4, 3]]}
    ]
    # Unaligned shape-mismatched call is excluded from numeric `of` (only call 5's 12 count).
    assert res_shape.summary["inst_vs_orig"]["of"] == 12
    assert res_shape.summary["orig_vs_orig"]["elements_differing"] == 0
    json.dumps(res_shape.summary, allow_nan=False)


def test_overhead_multi_gpu_asymmetric_drift_emits_launch_skew_hint_without_false_positives(
    tmp_path,
):
    """Multi-GPU drift with at least one stable GPU (|drift| <= 2.5%) and all out-of-limit GPUs
    drifting in the same direction appends a cross-rank barrier hint; single-GPU, uniform
    multi-GPU, and opposite-sign multi-GPU drift do NOT emit it."""

    def _multi_gpu_evidence(
        sub: str, run1_us: dict[str, float], run5_us: dict[str, float], kernel_mode: bool = False
    ):
        base = tmp_path / sub
        runs = []
        for number, per_gpu in (
            (1, run1_us),
            (5, run5_us),
            (3, run1_us),
            (4, run1_us),
        ):
            procs = {}
            for gpu, us in per_gpu.items():
                p = process(base / f"run{number}" / f"gpu{gpu}", call_us=CALLS[:3] + [us] * 16)
                if kernel_mode:
                    p = dataclasses_replace(p, kernel_ns=np.full(16, int(round(us * 1e3))))
                procs[gpu] = p
            runs.append(procs)
        tl = dataclasses_replace(
            decode.timeline_of(two_warps(), 2, PLAN), block=(64, 1, 1), dynamic_shared=0
        )
        return checks.Evidence(
            probe=PROBE,
            plan=PLAN,
            tolerance=None,
            warmup=3,
            original=(runs[0], runs[1]),
            instrumented=(runs[2], runs[3]),
            records={g: tl for g in run1_us},
            platform=H20,
            kernel=(ORIG_KERNEL, INST_KERNEL),
        )

    # 1. 4-GPU asymmetric positive drift (GPU 0 stable +0.2%, GPUs 1-3 drifted +7..+9%)
    asym_pos = checks.overhead(
        _multi_gpu_evidence(
            "asym_pos",
            {"0": 100.0, "1": 100.0, "2": 100.0, "3": 100.0},
            {"0": 100.2, "1": 108.0, "2": 109.0, "3": 107.5},
        )
    )
    assert not asym_pos.passed
    assert "launch skew" in asym_pos.next
    assert (
        "`dist.barrier()`" in asym_pos.next
        and "wp.run" in asym_pos.next
        and "run_once.py" in asym_pos.next
    )

    # 2. 2-GPU asymmetric negative drift on kernel basis
    asym_neg = checks.overhead(
        _multi_gpu_evidence(
            "asym_neg",
            {"0": 100.0, "1": 100.0},
            {"0": 99.5, "1": 91.0},
            kernel_mode=True,
        )
    )
    assert not asym_neg.passed
    assert "the kernel itself varies" in asym_neg.next
    assert "launch skew" in asym_neg.next and "barrier" in asym_neg.next

    # 3. Single-GPU drift must NOT emit launch-skew hint
    single = checks.overhead(evidence(tmp_path / "single", times={5: CALLS[:3] + [108.0] * 16}))
    assert not single.passed
    assert "launch skew" not in single.next and "barrier" not in single.next

    # 4. Uniform multi-GPU drift (all GPUs drifted +7..+8.5%, none stable) must NOT emit hint
    uniform = checks.overhead(
        _multi_gpu_evidence(
            "uniform",
            {"0": 100.0, "1": 100.0, "2": 100.0, "3": 100.0},
            {"0": 107.0, "1": 108.0, "2": 107.5, "3": 108.5},
        )
    )
    assert not uniform.passed
    assert "launch skew" not in uniform.next and "barrier" not in uniform.next

    # 5. Opposite-sign multi-GPU drift (GPU 0 stable, +8% on GPU 1, -7.5% on GPU 2) -> no hint
    mixed = checks.overhead(
        _multi_gpu_evidence(
            "mixed",
            {"0": 100.0, "1": 100.0, "2": 100.0},
            {"0": 100.2, "1": 108.0, "2": 92.5},
        )
    )
    assert not mixed.passed
    assert "launch skew" not in mixed.next and "barrier" not in mixed.next

    # 6. Non-stable GPU with opposite sign inside 5% limit ([0, +7, -4] & [0, -7, +4]) -> no hint
    opp_pos = checks.overhead(
        _multi_gpu_evidence(
            "opp_pos",
            {"0": 100.0, "1": 100.0, "2": 100.0},
            {"0": 100.0, "1": 107.0, "2": 96.0},
        )
    )
    assert not opp_pos.passed
    assert "launch skew" not in opp_pos.next and "dist.barrier()" not in opp_pos.next

    opp_neg = checks.overhead(
        _multi_gpu_evidence(
            "opp_neg",
            {"0": 100.0, "1": 100.0, "2": 100.0},
            {"0": 100.0, "1": 93.0, "2": 104.0},
        )
    )
    assert not opp_neg.passed
    assert "launch skew" not in opp_neg.next and "dist.barrier()" not in opp_neg.next


# --- Regressions: int64, float overflow/inf, output keys, and mixed summaries ---


def test_output_int64_and_uint64_preserve_exact_64bit_differences(tmp_path):
    """64-bit integer comparisons must never lose precision through float64 conversion:
    `2**53` vs `2**53 + 1` and `2**63` vs `2**63 + 1` fail at `atol=0, rtol=0` and report
    exact integer differences and values."""
    i_ref = np.array([2**53], "<i8")
    i_plus1 = np.array([2**53 + 1], "<i8")
    zero_tol = Tolerance(rtol=0.0, atol=0.0)
    res_i0 = checks.output(
        evidence(
            tmp_path / "i64_zero_tol",
            orig=((i_ref, i_ref), (i_ref, i_ref)),
            inst=(i_plus1, i_ref),
            tolerance=zero_tol,
        )
    )
    assert not res_i0.passed
    m_i0 = res_i0.problems[0].measured
    assert m_i0["max_abs_diff"] == 1 and type(m_i0["max_abs_diff"]) is int
    assert m_i0["values"] == [2**53, 2**53 + 1]
    assert res_i0.summary["inst_vs_orig"]["max_abs_diff"] == 1
    json.dumps(res_i0.summary, allow_nan=False)
    json.dumps(m_i0, allow_nan=False)

    # Exact tolerance boundary on int64: atol=1.0 passes, atol < 1.0 fails
    assert checks.output(
        evidence(
            tmp_path / "i64_atol1",
            orig=((i_ref, i_ref), (i_ref, i_ref)),
            inst=(i_plus1, i_ref),
            tolerance=Tolerance(rtol=0.0, atol=1.0),
        )
    ).passed
    assert not checks.output(
        evidence(
            tmp_path / "i64_atol_just_under",
            orig=((i_ref, i_ref), (i_ref, i_ref)),
            inst=(i_plus1, i_ref),
            tolerance=Tolerance(rtol=0.0, atol=0.9999999999999999),
        )
    ).passed

    # uint64: 2**63 vs 2**63 + 1
    u_ref = np.array([2**63], "<u8")
    u_plus1 = np.array([2**63 + 1], "<u8")
    res_u0 = checks.output(
        evidence(
            tmp_path / "u64_zero_tol",
            orig=((u_ref, u_ref), (u_ref, u_ref)),
            inst=(u_plus1, u_ref),
            tolerance=zero_tol,
        )
    )
    assert not res_u0.passed
    assert res_u0.problems[0].measured["max_abs_diff"] == 1
    assert res_u0.problems[0].measured["values"] == [2**63, 2**63 + 1]
    assert not checks.output(
        evidence(
            tmp_path / "u64_rtol_low",
            orig=((u_ref, u_ref), (u_ref, u_ref)),
            inst=(u_plus1, u_ref),
            tolerance=Tolerance(rtol=2**-64, atol=0.0),
        )
    ).passed
    assert checks.output(
        evidence(
            tmp_path / "u64_rtol_exact",
            orig=((u_ref, u_ref), (u_ref, u_ref)),
            inst=(u_plus1, u_ref),
            tolerance=Tolerance(rtol=2**-63, atol=0.0),
        )
    ).passed

    # Signed extremes INT64_MIN vs INT64_MAX: exact diff 2**64 - 1 without signed overflow
    i_min = np.array([-(2**63)], "<i8")
    i_max = np.array([2**63 - 1], "<i8")
    res_ext = checks.output(
        evidence(tmp_path / "i64_ext", orig=((i_min, i_min), (i_min, i_min)), inst=(i_max, i_min))
    )
    assert not res_ext.passed
    assert res_ext.problems[0].measured["max_abs_diff"] == 2**64 - 1
    assert res_ext.problems[0].measured["values"] == [-(2**63), 2**63 - 1]
    json.dumps(res_ext.summary, allow_nan=False)


def test_output_large_float64_overflow_and_inf_diagnostics_are_exact(tmp_path):
    """Finite float64 extremes (`1.5e308` vs `-1.5e308`) scale safely so `rtol=1.5` rejects
    with exact `max_rel_diff=2.0`, and real `inf` is never clamped to `1.797e308` or zero rel."""
    pos = np.array([1.5e308], "<f8")
    neg = np.array([-1.5e308], "<f8")
    res_fail = checks.output(
        evidence(
            tmp_path / "f64_ovf_fail",
            orig=((pos, pos), (pos, pos)),
            inst=(neg, pos),
            tolerance=Tolerance(rtol=1.5, atol=0.0),
        )
    )
    assert not res_fail.passed
    m = res_fail.problems[0].measured
    assert m["max_abs_diff"] == "inf"
    assert m["max_rel_diff"] == pytest.approx(2.0)
    assert res_fail.summary["inst_vs_orig"]["max_abs_diff"] == "inf"
    assert res_fail.summary["inst_vs_orig"]["max_rel_diff"] == pytest.approx(2.0)
    json.dumps(res_fail.summary, allow_nan=False)
    json.dumps(m, allow_nan=False)

    res_pass = checks.output(
        evidence(
            tmp_path / "f64_ovf_pass",
            orig=((pos, pos), (pos, pos)),
            inst=(neg, pos),
            tolerance=Tolerance(rtol=2.0, atol=0.0),
        )
    )
    assert res_pass.passed
    assert res_pass.summary["inst_vs_orig"]["max_rel_diff"] == pytest.approx(2.0)

    # Real `inf` vs finite `2.0` (both directions): max_abs_diff == "inf", max_rel_diff == "inf"
    inf_arr = np.array([np.inf], "<f8")
    two_arr = np.array([2.0], "<f8")
    for tag, orig_a, inst_a in (("inf_ref", inf_arr, two_arr), ("inf_inst", two_arr, inf_arr)):
        res_inf = checks.output(
            evidence(
                tmp_path / tag,
                orig=((orig_a, orig_a), (orig_a, orig_a)),
                inst=(inst_a, orig_a),
                tolerance=Tolerance(rtol=1.0, atol=1.0),
            )
        )
        assert not res_inf.passed
        mi = res_inf.problems[0].measured
        assert mi["max_abs_diff"] == "inf" and mi["max_rel_diff"] == "inf"
        assert res_inf.summary["inst_vs_orig"]["max_abs_diff"] == "inf"
        assert res_inf.summary["inst_vs_orig"]["max_rel_diff"] == "inf"
        json.dumps(res_inf.summary, allow_nan=False)
        json.dumps(mi, allow_nan=False)


def test_output_early_return_summary_keys_and_missing_or_extra_output_keys(tmp_path):
    """Early returns include `orig_vs_orig`/`inst_vs_orig` (None) and tolerance keys when set;
    missing, extra, or empty output keys fail cleanly without KeyError or false pass."""
    # 1. Early return (missing GPU) keeps full summary keys in bitwise & tolerance modes
    base_bw = evidence(tmp_path / "early_bw")
    missing_bw = dataclasses_replace(base_bw, original=(base_bw.original[0], {}))
    r_early_bw = checks.output(missing_bw)
    assert not r_early_bw.passed
    assert r_early_bw.summary["orig_vs_orig"] is None
    assert r_early_bw.summary["inst_vs_orig"] is None
    assert "orig_repeat_within_tolerance" not in r_early_bw.summary

    base_tol = evidence(tmp_path / "early_tol", tolerance=Tolerance(rtol=0.1, atol=0.0))
    missing_tol = dataclasses_replace(base_tol, original=(base_tol.original[0], {}))
    r_early_tol = checks.output(missing_tol)
    assert not r_early_tol.passed
    assert r_early_tol.summary["orig_vs_orig"] is None
    assert r_early_tol.summary["inst_vs_orig"] is None
    assert r_early_tol.summary["orig_repeat_within_tolerance"] is None
    assert r_early_tol.summary["orig_rerun_within_tolerance"] is None
    json.dumps(r_early_tol.summary, allow_nan=False)

    def _custom_evidence(sub: str, run_outputs: dict[int, dict[int, dict[str, np.ndarray]]]):
        root = tmp_path / sub
        procs = {
            num: {"0": process(root / f"run{num}", run_outputs.get(num))}
            for num in (1, 5, 3, 4)
        }
        tl = dataclasses_replace(
            decode.timeline_of(two_warps(), 2, PLAN), block=(64, 1, 1), dynamic_shared=0
        )
        return checks.Evidence(
            probe=PROBE,
            plan=PLAN,
            tolerance=None,
            warmup=3,
            original=(procs[1], procs[5]),
            instrumented=(procs[3], procs[4]),
            records={"0": tl},
            platform=H20,
            kernel=(ORIG_KERNEL, INST_KERNEL),
        )

    # 2. Missing output key in original run 5 -> structured failure, no KeyError
    r_miss_orig = checks.output(
        _custom_evidence(
            "miss_orig",
            {1: {4: {"C": X}, 5: {"C": X}}, 5: {4: {"C": X}, 5: {}}, 3: {4: {"C": X}, 5: {"C": X}}},
        )
    )
    assert not r_miss_orig.passed
    assert any(p.measured.get("missing") == ["C"] for p in r_miss_orig.problems)
    assert r_miss_orig.summary["orig_rerun_identical"] is False

    # 3. Extra output key in instrumented run 3 -> structured failure, no false pass
    r_extra_inst = checks.output(
        _custom_evidence(
            "extra_inst",
            {
                1: {4: {"C": X}, 5: {"C": X}},
                5: {4: {"C": X}, 5: {"C": X}},
                3: {4: {"C": X, "EXTRA": X}, 5: {"C": X}},
            },
        )
    )
    assert not r_extra_inst.passed
    assert any(p.measured.get("extra") == ["EXTRA"] for p in r_extra_inst.problems)
    assert r_extra_inst.summary["inst_vs_orig"]["of"] == 24

    # 4. Missing output key in instrumented run 3 -> structured failure, no KeyError
    r_miss_inst = checks.output(
        _custom_evidence(
            "miss_inst",
            {1: {4: {"C": X}, 5: {"C": X}}, 5: {4: {"C": X}, 5: {"C": X}}, 3: {4: {}, 5: {"C": X}}},
        )
    )
    assert not r_miss_inst.passed
    assert any(p.measured.get("missing") == ["C"] for p in r_miss_inst.problems)

    # 5. Empty outputs in all saved calls -> fails (never passes vacuously with of=0)
    r_empty = checks.output(
        _custom_evidence("empty_keys", {1: {4: {}, 5: {}}, 5: {4: {}, 5: {}}, 3: {4: {}, 5: {}}})
    )
    assert not r_empty.passed
    assert r_empty.summary["orig_repeat_identical"] is False
    assert r_empty.summary["orig_rerun_identical"] is False

    # 6. Mismatched saved call numbers between original runs -> structured failure, no KeyError
    r_calls = checks.output(
        _custom_evidence(
            "mismatch_calls",
            {
                1: {4: {"C": X}, 5: {"C": X}},
                5: {4: {"C": X}, 6: {"C": X}},
                3: {4: {"C": X}, 5: {"C": X}},
            },
        )
    )
    assert not r_calls.passed
    assert r_calls.problems[0].measured["run1_calls"] == [4, 5]
    assert r_calls.problems[0].measured["run5_calls"] == [4, 6]


def test_output_stateful_call_alignment_multi_saved_runs_and_mixed_summary_attribution(tmp_path):
    """Stateful calls align `inst_vs_orig` by call number, `_instrumented_agrees` checks every
    instrumented run that saved outputs, and multi-GPU / mixed-type summaries separate
    `max_abs` vs `max_rel` attribution as well as byte-compared and shape-mismatched outputs."""
    # 1. Stateful call: orig ([10], [20]) and inst ([10], [20]) -> MAKE_CALL_REPEATABLE with
    # call-aligned inst_vs_orig showing 0 diff (not 10.0 from comparing call 5 against call 4!).
    c4 = np.array([10.0], "<f4")
    c5 = np.array([20.0], "<f4")
    r_state = checks.output(
        evidence(tmp_path / "state_align", orig=((c4, c5), (c4, c5)), inst=(c4, c5))
    )
    assert not r_state.passed
    assert r_state.problems[0].action == Action.MAKE_CALL_REPEATABLE
    assert r_state.summary["inst_vs_orig"] == {
        "max_abs_diff": 0.0,
        "max_rel_diff": 0.0,
        "elements_differing": 0,
        "of": 2,
    }

    # 2. Both instrumented runs save outputs: run 3 agrees ([10],[20]), run 4 disagrees ([20],[10])
    # -> `_instrumented_agrees` checks ALL saved runs and rejects stateful classification!
    root = tmp_path / "both_inst"
    r1 = {"0": process(root / "r1", {4: {"C": c4}, 5: {"C": c5}})}
    r5 = {"0": process(root / "r5", {4: {"C": c4}, 5: {"C": c5}})}
    r3 = {"0": process(root / "r3", {4: {"C": c4}, 5: {"C": c5}})}
    r4 = {"0": process(root / "r4", {4: {"C": c5}, 5: {"C": c4}})}
    tl = dataclasses_replace(
        decode.timeline_of(two_warps(), 2, PLAN), block=(64, 1, 1), dynamic_shared=0
    )
    ev_both = checks.Evidence(
        probe=PROBE,
        plan=PLAN,
        tolerance=None,
        warmup=3,
        original=(r1, r5),
        instrumented=(r3, r4),
        records={"0": tl},
        platform=H20,
        kernel=(ORIG_KERNEL, INST_KERNEL),
    )
    r_both = checks.output(ev_both)
    assert not r_both.passed
    assert r_both.problems[0].action == Action.DECLARE_TOLERANCE

    # 3. Multi-GPU & mixed numeric + byte-compared + shape-mismatched summary attribution
    mix_root = tmp_path / "mixed_summary"
    a_ref = np.array([1000.0, 10.0], "<f4")
    a_inst = np.array([1005.0, 10.0], "<f4")  # GPU 0, A: abs=5.0 (max abs), rel=0.005
    b_ref = np.array([0.25, 4.0], "<f4")
    b_inst = np.array([0.5, 4.0], "<f4")  # GPU 1, B: abs=0.25, rel=1.0 (max rel)
    fp8_good = np.array([1, 2, 3, 4], np.uint8)
    fp8_bad = changed(fp8_good, 1, 9)

    def _mixed_proc(name_dir: Path, a_arr, b_arr, fp8_arr, shape_arr):
        name_dir.mkdir(parents=True)
        saved = {}
        for call in (4, 5):
            saved[str(call)] = {}
            for out_name, arr, dt in (
                ("A", a_arr, "<f4"),
                ("FP8", fp8_arr, "torch.float8_e4m3fn"),
                ("SHP", shape_arr, "<f4"),
            ):
                if arr is None:
                    continue
                fname = f"{out_name}.{call}.bin"
                (name_dir / fname).write_bytes(np.ascontiguousarray(arr).tobytes())
                saved[str(call)][out_name] = {
                    "file": fname,
                    "dtype": dt,
                    "shape": list(arr.shape),
                    "bytes": arr.nbytes,
                }
            if b_arr is not None:
                fname = f"B.{call}.bin"
                (name_dir / fname).write_bytes(np.ascontiguousarray(b_arr).tobytes())
                saved[str(call)]["B"] = {
                    "file": fname,
                    "dtype": "<f4",
                    "shape": list(b_arr.shape),
                    "bytes": b_arr.nbytes,
                }
        return checks.Process(
            name_dir, {"pid": 1, "device": {"ordinal": 0}, "call_us": CALLS, "outputs": saved}
        )

    orig1 = {
        "0": _mixed_proc(mix_root / "r1g0", a_ref, None, fp8_good, X),
        "1": _mixed_proc(mix_root / "r1g1", None, b_ref, None, None),
    }
    orig5 = {
        "0": _mixed_proc(mix_root / "r5g0", a_ref, None, fp8_good, X),
        "1": _mixed_proc(mix_root / "r5g1", None, b_ref, None, None),
    }
    inst3 = {
        "0": _mixed_proc(mix_root / "r3g0", a_inst, None, fp8_bad, X.reshape(4, 3)),
        "1": _mixed_proc(mix_root / "r3g1", None, b_inst, None, None),
    }
    inst4 = {
        "0": process(mix_root / "r4g0"),
        "1": process(mix_root / "r4g1"),
    }
    ev_mix = checks.Evidence(
        probe=PROBE,
        plan=PLAN,
        tolerance=None,
        warmup=3,
        original=(orig1, orig5),
        instrumented=(inst3, inst4),
        records={"0": tl, "1": tl},
        platform=H20,
        kernel=(ORIG_KERNEL, INST_KERNEL),
    )
    r_mix = checks.output(ev_mix)
    assert not r_mix.passed
    inst_s = r_mix.summary["inst_vs_orig"]
    assert inst_s["max_abs_diff"] == pytest.approx(5.0)
    assert inst_s["max_abs_gpu"] == "0" and inst_s["max_abs_output"] == "A"
    assert inst_s["max_rel_diff"] == pytest.approx(1.0)
    assert inst_s["max_rel_gpu"] == "1" and inst_s["max_rel_output"] == "B"
    # Numeric `of` counts ONLY alignable numeric outputs (A: 2*2 + B: 2*2 = 8); excludes FP8 & SHP!
    assert inst_s["of"] == 8
    assert inst_s["elements_differing"] == 4
    assert inst_s["bytes_elements_differing"] == 2
    assert inst_s["bytes_of"] == 8
    assert inst_s["bytes_outputs_differing"] == [{"gpu": "0", "output": "FP8"}]
    assert inst_s["shape_or_dtype_mismatches"] == [
        {"gpu": "0", "output": "SHP", "dtype": ["<f4", "<f4"], "shape": [[3, 4], [4, 3]]}
    ]
    assert "compared" not in inst_s  # Mixed summary must not label everything as "bytes"
    json.dumps(r_mix.summary, allow_nan=False)


# --- Regressions: call sets, dual ref, int64 ratio tie, and inf tolerance ---


def test_output_empty_gpu_maps_and_complete_saved_call_set_validation(tmp_path):
    """Empty GPU maps fail cleanly; all saved calls participate in rerun/repeat checks;
    run 3 must match original calls; run 4 forbids extra calls and any overlapping call in
    run 4 is verified by `_instrumented_agrees`."""
    tl = dataclasses_replace(
        decode.timeline_of(two_warps(), 2, PLAN), block=(64, 1, 1), dynamic_shared=0
    )

    # 1. All 4 GPU process maps empty -> early-return failure, not pass: True / of: 0
    ev_empty = checks.Evidence(
        probe=PROBE,
        plan=PLAN,
        tolerance=None,
        warmup=3,
        original=({}, {}),
        instrumented=({}, {}),
        records={},
        platform=H20,
        kernel=(ORIG_KERNEL, INST_KERNEL),
    )
    r_empty = checks.output(ev_empty)
    assert not r_empty.passed
    assert r_empty.summary["orig_vs_orig"] is None
    assert r_empty.summary["inst_vs_orig"] is None
    json.dumps(r_empty.summary, allow_nan=False)

    def _ev(sub: str, per_run: dict[int, dict[int, dict[str, np.ndarray]]]):
        root = tmp_path / sub
        procs = {num: {"0": process(root / f"r{num}", per_run.get(num))} for num in (1, 5, 3, 4)}
        return checks.Evidence(
            probe=PROBE,
            plan=PLAN,
            tolerance=None,
            warmup=3,
            original=(procs[1], procs[5]),
            instrumented=(procs[3], procs[4]),
            records={"0": tl},
            platform=H20,
            kernel=(ORIG_KERNEL, INST_KERNEL),
        )

    v10 = np.array([10.0], "<f4")
    v20 = np.array([20.0], "<f4")
    v77 = np.array([77.0], "<f4")
    v999 = np.array([999.0], "<f4")

    # 2. 3 saved calls [4, 5, 6] where call 6 differs (10 vs 999) -> caught!
    r_third = checks.output(
        _ev(
            "third_call",
            {
                1: {4: {"C": v10}, 5: {"C": v10}, 6: {"C": v10}},
                5: {4: {"C": v10}, 5: {"C": v10}, 6: {"C": v999}},
                3: {4: {"C": v10}, 5: {"C": v10}, 6: {"C": v10}},
            },
        )
    )
    assert not r_third.passed
    assert r_third.summary["orig_rerun_identical"] is False
    assert r_third.problems[0].action == Action.DECLARE_TOLERANCE

    # 3. run 3 saved [5, 6] when original saved [4, 5] -> structured call-set failure
    r_r3 = checks.output(
        _ev(
            "r3_calls",
            {
                1: {4: {"C": v10}, 5: {"C": v10}},
                5: {4: {"C": v10}, 5: {"C": v10}},
                3: {5: {"C": v10}, 6: {"C": v10}},
            },
        )
    )
    assert not r_r3.passed
    assert any(
        p.measured.get("run") == 3
        and p.measured.get("missing_calls") == [4]
        and p.measured.get("extra_calls") == [6]
        for p in r_r3.problems
    )

    # 4. run 4 saved extra call 6 not in original [4, 5] -> structured call-set failure
    r_r4_extra = checks.output(
        _ev(
            "r4_extra",
            {
                1: {4: {"C": v10}, 5: {"C": v10}},
                5: {4: {"C": v10}, 5: {"C": v10}},
                3: {4: {"C": v10}, 5: {"C": v10}},
                4: {6: {"C": v10}},
            },
        )
    )
    assert not r_r4_extra.passed
    assert any(
        p.measured.get("run") == 4 and p.measured.get("extra_calls") == [6]
        for p in r_r4_extra.problems
    )

    # 5. run 4 saved only single overlapping call {4: 77} contradicting stateful [10, 20]
    r_r4_contra = checks.output(
        _ev(
            "r4_single_contra",
            {
                1: {4: {"C": v10}, 5: {"C": v20}},
                5: {4: {"C": v10}, 5: {"C": v20}},
                3: {4: {"C": v10}, 5: {"C": v20}},
                4: {4: {"C": v77}},
            },
        )
    )
    assert not r_r4_contra.passed
    assert r_r4_contra.problems[0].action == Action.DECLARE_TOLERANCE


def test_output_dual_check_compares_both_same_call_and_first_call_references(tmp_path):
    """Instrumented outputs are checked against BOTH same-call original `a[call]` and first
    call `a1`, preventing tolerance-gate pass when same-call diff exceeds tolerance."""
    v9 = np.array([9.0], "<f4")
    v10 = np.array([10.0], "<f4")
    v11 = np.array([11.0], "<f4")
    v12 = np.array([12.0], "<f4")
    tol = Tolerance(rtol=0.1, atol=0.0)

    # 1. Counterexample: orig [10, 9], inst [10, 11] -> passes a1=10, FAILS same-call a[5]=9!
    r_same = checks.output(
        evidence(
            tmp_path / "same_call", orig=((v10, v9), (v10, v9)), inst=(v10, v11), tolerance=tol
        )
    )
    assert not r_same.passed
    (p_same,) = r_same.problems
    assert p_same.measured["call"] == 5
    assert p_same.measured["values"] == [9.0, 11.0]
    assert p_same.measured["max_rel_diff"] == pytest.approx(2.0 / 9.0)

    # 2. Reverse: orig [10, 11], inst [10, 12] -> passes a[5]=11 (1 <= 1.1), FAILS a1=10 (2 > 1.0)!
    r_first = checks.output(
        evidence(
            tmp_path / "first_call", orig=((v10, v11), (v10, v11)), inst=(v10, v12), tolerance=tol
        )
    )
    assert not r_first.passed
    (p_first,) = r_first.problems
    assert p_first.measured["call"] == 5
    assert p_first.measured["values"] == [10.0, 12.0]
    assert p_first.measured["max_rel_diff"] == pytest.approx(0.2)


def test_output_int64_max_rel_at_uses_exact_integer_cross_multiplication(tmp_path):
    """64-bit integer `max_rel_at` ranks candidates by exact integer cross-multiplication so
    float64 rounding ties like `[2**53 + 1, 2**53]` pick the true peak `[1]`."""
    a_i64 = np.array([2**53 + 1, 2**53], "<i8")
    b_i64 = a_i64 - 1
    r_i64 = checks.output(
        evidence(tmp_path / "i64_rel", orig=((a_i64, a_i64), (a_i64, a_i64)), inst=(b_i64, a_i64))
    )
    assert not r_i64.passed
    m_i64 = r_i64.problems[0].measured
    assert m_i64["max_rel_at"] == [1]
    assert m_i64["max_rel_values"] == [2**53, 2**53 - 1]

    a_u64 = np.array([2**64 - 1, 2**64 - 2], "<u8")
    b_u64 = a_u64 - np.uint64(1)
    r_u64 = checks.output(
        evidence(tmp_path / "u64_rel", orig=((a_u64, a_u64), (a_u64, a_u64)), inst=(b_u64, a_u64))
    )
    assert not r_u64.passed
    m_u64 = r_u64.problems[0].measured
    assert m_u64["max_rel_at"] == [1]
    assert m_u64["max_rel_values"] == [2**64 - 2, 2**64 - 3]

    # Exact rational tie (1/10 == 2/20) keeps smaller index [0]
    a_tie = np.array([10, 20], "<i8")
    b_tie = np.array([11, 22], "<i8")
    r_tie = checks.output(
        evidence(tmp_path / "i64_tie", orig=((a_tie, a_tie), (a_tie, a_tie)), inst=(b_tie, a_tie))
    )
    assert r_tie.problems[0].measured["max_rel_at"] == [0]


def test_output_non_finite_tolerance_is_rejected_and_json_safe(tmp_path):
    """Non-finite `rtol` or `atol` (e.g. JSON `1e309` parsed as `inf`) is rejected with a
    structured `Check.OUTPUT` problem and encoded safely with `allow_nan=False`."""
    bad = X + 1000.0
    for tag, tol in (
        ("inf_rtol", Tolerance(rtol=float("inf"), atol=0.0)),
        ("inf_atol", Tolerance(rtol=0.0, atol=float("inf"))),
    ):
        res = checks.output(evidence(tmp_path / tag, inst=(bad, bad), tolerance=tol))
        assert not res.passed
        (problem,) = res.problems
        assert problem.check == Check.OUTPUT
        assert problem.action == Action.DECLARE_TOLERANCE
        assert problem.who == "user"
        assert problem.where == "run.json:/tolerance"
        assert res.summary["orig_vs_orig"] is None
        assert res.summary["inst_vs_orig"] is None
        json.dumps(res.summary, allow_nan=False)
        json.dumps(problem.measured, allow_nan=False)
        assert isinstance(problem.model_dump_json(), str)


# --- Regressions: symbol normalization and bytes-only output checks ---------


def test_compiled_kernel_normalizes_anonymous_namespace_symbols_without_collisions():
    """Different build-directory path/TU hashes and Itanium length prefixes normalize identically
    for both hash-prefixed and `tmpxft` anonymous namespaces (including multiple anonymous segments
    and hex-leading following names), while distinct filenames, templates, or functions never
    collide."""
    from weaveprof.engine.checks._binary import _normalize_symbol

    # 1. Different path-hash lengths (Itanium length prefix 38 vs 46)
    s_short = "_ZN38_GLOBAL__N__6a1b2c3d_9_foo_cu_123456786kernelIfEEvPT_"
    s_long = "_ZN46_GLOBAL__N__deadbeefcafebabe_9_foo_cu_998877666kernelIfEEvPT_"
    assert _normalize_symbol(s_short) == _normalize_symbol(s_long)
    assert _normalize_symbol(s_short) == "_ZN_GLOBAL__N__<anon:foo_cu>6kernelIfEEvPT_"

    # 2. `tmpxft` temporary filenames with different PIDs, pass numbers, and lengths (65 vs 66)
    t_a = "_ZN65_GLOBAL__N__41_tmpxft_00001234_00000000_7_kernel_cpp1_ii_abcd12346kernelIfEEvPT_"
    t_b = "_ZN66_GLOBAL__N__42_tmpxft_00009999_00000000_12_kernel_cpp1_ii_deadbeef6kernelIfEEvPT_"
    assert _normalize_symbol(t_a) == _normalize_symbol(t_b)
    assert _normalize_symbol(t_a) == "_ZN_GLOBAL__N__<anon:kernel_cpp1_ii>6kernelIfEEvPT_"

    # 3. Multiple anonymous segments in one symbol + hex-leading next token (`4abcd`)
    m_a = (
        "_ZN38_GLOBAL__N__6a1b2c3d_9_foo_cu_12345678"
        "6kernelIN38_GLOBAL__N__6a1b2c3d_9_bar_cu_876543213TagEEEvv"
    )
    m_b = (
        "_ZN46_GLOBAL__N__deadbeefcafebabe_9_foo_cu_11223344"
        "6kernelIN46_GLOBAL__N__1111222233334444_9_bar_cu_556677883TagEEEvv"
    )
    assert _normalize_symbol(m_a) == _normalize_symbol(m_b)
    hex_next = "_ZN38_GLOBAL__N__6a1b2c3d_9_foo_cu_123456784abcdEv"
    assert _normalize_symbol(hex_next) == "_ZN_GLOBAL__N__<anon:foo_cu>4abcdEv"

    # 4. Bare (non-Itanium) `_GLOBAL__N__...` strings
    assert _normalize_symbol(
        "_GLOBAL__N__38_tmpxft_00001234_00000000_7_kernel_cpp1_ii_abcd1234"
    ) == _normalize_symbol(
        "_GLOBAL__N__40_tmpxft_00009999_00000000_12_kernel_cpp1_ii_deadbeef"
    )

    # 5. Distinct filenames, template args, or function names MUST NOT collide
    s_other_file = "_ZN38_GLOBAL__N__6a1b2c3d_9_bar_cu_123456786kernelIfEEvPT_"
    s_other_tpl = "_ZN38_GLOBAL__N__6a1b2c3d_9_foo_cu_123456786kernelIdEEvPT_"
    s_other_fn = "_ZN38_GLOBAL__N__6a1b2c3d_9_foo_cu_123456786helperIfEEvPT_"
    assert _normalize_symbol(s_short) != _normalize_symbol(s_other_file)
    assert _normalize_symbol(s_short) != _normalize_symbol(s_other_tpl)
    assert _normalize_symbol(s_short) != _normalize_symbol(s_other_fn)

    # 6. End-to-end `compiled_kernel` pairs original & instrumented across build-dir hashes
    orig_anon = dataclasses_replace(ORIG_KERNEL, name=s_short)
    orig_other = dataclasses_replace(ORIG_KERNEL, name=s_other_file)
    inst_anon = kernel(name=s_long)
    matched_orig, matched_inst = checks.compiled_kernel(
        [orig_other, orig_anon], [inst_anon], PLAN, H20
    )
    assert matched_orig is orig_anon and matched_inst is inst_anon


def test_compiled_kernel_disambiguates_multi_templates_via_observed_symbols():
    """When multiple probed template instantiations exist, `observed_inst` / `observed_orig`
    narrow to a unique winner (exact first, then normalized anonymous namespace), while 0 or >1
    observed matches still reject and list all candidates."""
    k_f32 = kernel(name="_Z6gemm_kIfEvPT_")
    k_f16 = kernel(name="_Z6gemm_kI6__halfEvPT_")
    o_f32 = dataclasses_replace(ORIG_KERNEL, name=k_f32.name)
    o_f16 = dataclasses_replace(ORIG_KERNEL, name=k_f16.name)

    # 1. Exact disambiguation via `observed_inst`
    orig, inst = checks.compiled_kernel(
        [o_f32, o_f16], [k_f32, k_f16], PLAN, H20, observed_inst=[k_f16.name]
    )
    assert (orig, inst) == (o_f16, k_f16)

    # 2. Fallback disambiguation via `observed_orig` when `observed_inst` has no match
    orig2, inst2 = checks.compiled_kernel(
        [o_f32, o_f16],
        [k_f32, k_f16],
        PLAN,
        H20,
        observed_inst=["_Z9unrelatedv"],
        observed_orig=[o_f32.name],
    )
    assert (orig2, inst2) == (o_f32, k_f32)

    # 3. Normalized anonymous-namespace disambiguation via `observed_inst` & `observed_orig`
    anon_f32_inst = kernel(name="_ZN38_GLOBAL__N__6a1b2c3d_9_foo_cu_123456786kernelIfEEvPT_")
    anon_f64_inst = kernel(name="_ZN38_GLOBAL__N__6a1b2c3d_9_foo_cu_123456786kernelIdEEvPT_")
    anon_f32_orig_live = dataclasses_replace(
        ORIG_KERNEL, name="_ZN46_GLOBAL__N__deadbeefcafebabe_9_foo_cu_998877666kernelIfEEvPT_"
    )
    anon_f32_orig_stale = dataclasses_replace(
        ORIG_KERNEL,
        file=Path("stale.o"),
        registers=96,
        name="_ZN42_GLOBAL__N__112233445566_9_foo_cu_aabbccdd6kernelIfEEvPT_",
    )
    orig3, inst3 = checks.compiled_kernel(
        [anon_f32_orig_stale, anon_f32_orig_live],
        [anon_f32_inst, anon_f64_inst],
        PLAN,
        H20,
        observed_inst=["_ZN46_GLOBAL__N__fedcba9876543210_9_foo_cu_001122336kernelIfEEvPT_"],
        observed_orig=[anon_f32_orig_live.name],
    )
    assert orig3 is anon_f32_orig_live and inst3 is anon_f32_inst

    # 4. Ambiguous (>=2 matched) or unmatched (0 matched) observations still reject all candidates
    with pytest.raises(Rejected) as rej_both:
        checks.compiled_kernel(
            [o_f32, o_f16], [k_f32, k_f16], PLAN, H20, observed_inst=[k_f32.name, k_f16.name]
        )
    assert [c["name"] for c in rej_both.value.problems[0].measured["candidates"]] == [
        k_f32.name,
        k_f16.name,
    ]
    with pytest.raises(Rejected) as rej_none:
        checks.compiled_kernel(
            [o_f32, o_f16], [k_f32, k_f16], PLAN, H20, observed_inst=["_Z9unrelatedv"]
        )
    assert len(rej_none.value.problems[0].measured["candidates"]) == 2


def test_output_bytes_only_v2_reports_none_for_numeric_diffs_not_zero(tmp_path):
    """Opaque raw-byte dtypes like `<V2` have no numeric comparisons, so `max_abs_diff` and
    `max_rel_diff` must be `None` (not misleading `0.0`), while empty numeric arrays keep `0.0`."""
    raw_ok = np.array([b"\x01\x02", b"\x03\x04", b"\x05\x06"], dtype="<V2")
    raw_bad = raw_ok.copy()
    raw_bad[1] = b"\x99\x88"

    # 1. Pure `<V2` with differing bytes
    res_diff = checks.output(
        evidence(
            tmp_path / "v2_diff",
            orig=((raw_ok, raw_ok), (raw_ok, raw_ok)),
            inst=(raw_bad, raw_ok),
            dtype="<V2",
        )
    )
    assert not res_diff.passed
    assert res_diff.summary["orig_vs_orig"]["max_abs_diff"] is None
    assert res_diff.summary["orig_vs_orig"]["max_rel_diff"] is None
    assert res_diff.summary["orig_vs_orig"]["compared"] == "bytes"
    assert res_diff.summary["orig_vs_orig"]["bytes_of"] == 12
    assert res_diff.summary["inst_vs_orig"]["max_abs_diff"] is None
    assert res_diff.summary["inst_vs_orig"]["max_rel_diff"] is None
    assert res_diff.summary["inst_vs_orig"]["compared"] == "bytes"
    assert res_diff.summary["inst_vs_orig"]["bytes_elements_differing"] == 1
    assert res_diff.summary["inst_vs_orig"]["bytes_of"] == 6
    json.dumps(res_diff.summary, allow_nan=False)

    # 2. Pure `<V2` bitwise identical -> passes, numeric diff fields still None (not 0.0)
    res_same = checks.output(
        evidence(
            tmp_path / "v2_same",
            orig=((raw_ok, raw_ok), (raw_ok, raw_ok)),
            inst=(raw_ok, raw_ok),
            dtype="<V2",
        )
    )
    assert res_same.passed
    assert res_same.summary["orig_vs_orig"]["max_abs_diff"] is None
    assert res_same.summary["orig_vs_orig"]["max_rel_diff"] is None
    assert res_same.summary["inst_vs_orig"]["max_abs_diff"] is None
    assert res_same.summary["inst_vs_orig"]["max_rel_diff"] is None
    json.dumps(res_same.summary, allow_nan=False)

    # 3. Empty numeric array (`shape=(0,)`, `<f4`) keeps numeric 0.0 (distinguished from bytes-only)
    empty_f32 = np.zeros((0,), dtype="<f4")
    res_empty_num = checks.output(
        evidence(
            tmp_path / "empty_f32",
            orig=((empty_f32, empty_f32), (empty_f32, empty_f32)),
            inst=(empty_f32, empty_f32),
        )
    )
    assert res_empty_num.passed
    assert res_empty_num.summary["orig_vs_orig"]["max_abs_diff"] == 0.0
    assert res_empty_num.summary["orig_vs_orig"]["max_rel_diff"] == 0.0
    assert res_empty_num.summary["inst_vs_orig"]["max_abs_diff"] == 0.0
    assert res_empty_num.summary["inst_vs_orig"]["max_rel_diff"] == 0.0


# --- Regressions: anon hex stems, ns1, observed_orig, and empty+bytes -------


def test_compiled_kernel_preserves_hex_stems_and_parses_digit_ending_namespaces_forward():
    """Single-pass stripping never eats hex-like suffixes inside filenames (`foo_deadbeef` vs
    `foo_cafebabe` or pure-hex filenames), forward Itanium parsing handles digit-ending
    enclosing namespaces like `3ns1`, and 4-char short path hashes match identically."""
    from weaveprof.engine.checks._binary import _normalize_symbol

    # 1. `foo_deadbeef` vs `foo_cafebabe` (both standard and `tmpxft`) MUST NOT collide
    dead = "_ZN45_GLOBAL__N__6a1b2c3d_12_foo_deadbeef_123456786kernelIfEEvPT_"
    cafe = "_ZN45_GLOBAL__N__6a1b2c3d_12_foo_cafebabe_123456786kernelIfEEvPT_"
    assert _normalize_symbol(dead) == "_ZN_GLOBAL__N__<anon:foo_deadbeef>6kernelIfEEvPT_"
    assert _normalize_symbol(cafe) == "_ZN_GLOBAL__N__<anon:foo_cafebabe>6kernelIfEEvPT_"
    assert _normalize_symbol(dead) != _normalize_symbol(cafe)
    with pytest.raises(Rejected):
        checks.compiled_kernel(
            [dataclasses_replace(ORIG_KERNEL, name=cafe)], [kernel(name=dead)], PLAN, H20
        )

    # Pure-hex filenames (`deadbeef` vs `cafebabe`) and `tmpxft` hex stems also stay distinct
    pure_a = "_ZN36_GLOBAL__N__abcd_8_deadbeef_123456786kernelEv"
    pure_b = "_ZN36_GLOBAL__N__abce_8_cafebabe_876543216kernelEv"
    assert _normalize_symbol(pure_a) == "_ZN_GLOBAL__N__<anon:deadbeef>6kernelEv"
    assert _normalize_symbol(pure_b) == "_ZN_GLOBAL__N__<anon:cafebabe>6kernelEv"
    assert _normalize_symbol(pure_a) != _normalize_symbol(pure_b)

    tmp_dead = "_GLOBAL__N__38_tmpxft_00001234_00000000_7_foo_deadbeef_abcd1234"
    tmp_cafe = "_GLOBAL__N__38_tmpxft_00001234_00000000_7_foo_cafebabe_abcd1234"
    assert _normalize_symbol(tmp_dead) == "_GLOBAL__N__<anon:foo_deadbeef>"
    assert _normalize_symbol(tmp_cafe) == "_GLOBAL__N__<anon:foo_cafebabe>"

    # 2. Digit-ending namespace (`3ns1`) + 4-char short prefix hashes (`abcd`/`abce`)
    ns1_short = "_ZN3ns134_GLOBAL__N__abcd_9_foo_cu_123456786kernelIfEEvPT_"
    ns1_other = "_ZN3ns134_GLOBAL__N__abce_9_foo_cu_876543216kernelIfEEvPT_"
    ns1_long = "_ZN3ns138_GLOBAL__N__6a1b2c3d_9_foo_cu_998877666kernelIfEEvPT_"
    expected_ns1 = "_ZN3ns1_GLOBAL__N__<anon:foo_cu>6kernelIfEEvPT_"
    assert _normalize_symbol(ns1_short) == expected_ns1
    assert _normalize_symbol(ns1_other) == expected_ns1
    assert _normalize_symbol(ns1_long) == expected_ns1

    # CV-qualified + nested template arg inside digit-ending namespace `3ns2` + int literal `Li128E`
    nested_a = (
        "_ZNK3ns134_GLOBAL__N__abcd_9_foo_cu_12345678"
        "6kernelILi128EN3ns234_GLOBAL__N__abcd_9_bar_cu_112233443TagEEEvv"
    )
    nested_b = (
        "_ZNK3ns138_GLOBAL__N__6a1b2c3d_9_foo_cu_87654321"
        "6kernelILi128EN3ns238_GLOBAL__N__9f8e7d6c_9_bar_cu_556677883TagEEEvv"
    )
    assert _normalize_symbol(nested_a) == _normalize_symbol(nested_b)

    # End-to-end `compiled_kernel` pairs across `3ns1` + 4-char short hashes
    o_ns1 = dataclasses_replace(ORIG_KERNEL, name=ns1_short)
    i_ns1 = kernel(name=ns1_other)
    assert checks.compiled_kernel([o_ns1], [i_ns1], PLAN, H20) == (o_ns1, i_ns1)


def test_compiled_kernel_cross_build_observed_orig_normalizes_full_candidate_set():
    """Cross-build `observed_orig` never short-circuits on accidental exact string overlap:
    candidates `[x, y, z]` (with `norm(x) == norm(y)`) against `observed_orig=[x]` and
    `[x, z, q]` against `observed_orig=[z, y]` both reject instead of picking an ambiguous match."""
    x_name = "_ZN38_GLOBAL__N__6a1b2c3d_9_foo_cu_123456786kernelIfEEvPT_"
    y_name = "_ZN46_GLOBAL__N__deadbeefcafebabe_9_foo_cu_998877666kernelIfEEvPT_"
    z_name = "_ZN38_GLOBAL__N__6a1b2c3d_9_bar_cu_123456786kernelIfEEvPT_"
    q_name = "_ZN38_GLOBAL__N__6a1b2c3d_9_baz_cu_123456786kernelIfEEvPT_"

    kx = kernel(name=x_name, registers=120)
    ky = kernel(name=y_name, registers=124)
    kz = kernel(name=z_name, registers=128)
    kq = kernel(name=q_name, registers=132)
    origs = [dataclasses_replace(ORIG_KERNEL, name=n) for n in (x_name, y_name, z_name, q_name)]

    # 1. [x, y, z] with observed_orig=[x]: norm(x)==norm(y) matches BOTH x and y -> MUST reject!
    with pytest.raises(Rejected) as rej1:
        checks.compiled_kernel(origs, [kx, ky, kz], PLAN, H20, observed_orig=[x_name])
    assert len(rej1.value.problems[0].measured["candidates"]) == 3

    # 2. [x, z, q] with observed_orig=[z, y]: matches BOTH x (via norm(y)) and z -> MUST reject!
    with pytest.raises(Rejected) as rej2:
        checks.compiled_kernel(origs, [kx, kz, kq], PLAN, H20, observed_orig=[z_name, y_name])
    assert len(rej2.value.problems[0].measured["candidates"]) == 3

    # 3. Same-build `observed_inst=[x]` on [x, y, z] still allows exact match when unique
    o_x = origs[0]
    assert checks.compiled_kernel([o_x], [kx, ky, kz], PLAN, H20, observed_inst=[x_name]) == (
        o_x,
        kx,
    )


def test_output_empty_numeric_combined_with_bytes_reports_none_and_bytes_in_both_orders(tmp_path):
    """When `of == 0` (from empty numeric arrays) coexists with non-empty byte-compared outputs
    (`void <V2` + `empty <f4(0,)` or `empty <f4(0,)` + `fp8`), `max_abs_diff`/`max_rel_diff`
    must be `None` and `compared` must be `'bytes'` regardless of output order."""
    tl = dataclasses_replace(
        decode.timeline_of(two_warps(), 2, PLAN), block=(64, 1, 1), dynamic_shared=0
    )

    def _pair_ev(sub: str, outputs_spec: list[tuple[str, np.ndarray, np.ndarray, str]]):
        root = tmp_path / sub
        procs = {}
        for num in (1, 5, 3, 4):
            pdir = root / f"r{num}"
            pdir.mkdir(parents=True)
            saved: dict[str, dict[str, dict]] = {}
            if num != 4:
                for call in (4, 5):
                    saved[str(call)] = {}
                    for name, orig_arr, inst_arr, dt in outputs_spec:
                        arr = inst_arr if (num == 3 and call == 4) else orig_arr
                        fname = f"{name}.{call}.bin"
                        (pdir / fname).write_bytes(np.ascontiguousarray(arr).tobytes())
                        saved[str(call)][name] = {
                            "file": fname,
                            "dtype": dt,
                            "shape": list(arr.shape),
                            "bytes": arr.nbytes,
                        }
            procs[num] = {
                "0": checks.Process(
                    pdir,
                    {"pid": 1, "device": {"ordinal": 0}, "call_us": CALLS, "outputs": saved},
                )
            }
        return checks.Evidence(
            probe=PROBE,
            plan=PLAN,
            tolerance=None,
            warmup=3,
            original=(procs[1], procs[5]),
            instrumented=(procs[3], procs[4]),
            records={"0": tl},
            platform=H20,
            kernel=(ORIG_KERNEL, INST_KERNEL),
        )

    empty_f32 = np.zeros((0,), dtype="<f4")
    void_ok = np.array([b"\x01\x02", b"\x03\x04"], dtype="<V2")
    void_bad = void_ok.copy()
    void_bad[0] = b"\xaa\xbb"
    fp8_ok = np.array([1, 2, 3, 4], dtype=np.uint8)
    fp8_bad = changed(fp8_ok, 1, 9)

    # Order 1: void (<V2) first, empty (<f4, shape=(0,)) second
    r1 = checks.output(
        _pair_ev(
            "void_then_empty",
            [("void", void_ok, void_bad, "<V2"), ("empty", empty_f32, empty_f32, "<f4")],
        )
    )
    assert not r1.passed
    for key in ("orig_vs_orig", "inst_vs_orig"):
        block = r1.summary[key]
        assert block["of"] == 0 and block["bytes_of"] > 0
        assert block["max_abs_diff"] is None and block["max_rel_diff"] is None
        assert block["compared"] == "bytes"
    assert r1.summary["inst_vs_orig"]["bytes_elements_differing"] == 1
    json.dumps(r1.summary, allow_nan=False)

    # Order 2: empty (<f4, shape=(0,)) first, fp8 (torch.float8_e4m3fn) second
    r2 = checks.output(
        _pair_ev(
            "empty_then_fp8",
            [
                ("empty", empty_f32, empty_f32, "<f4"),
                ("fp8", fp8_ok, fp8_bad, "torch.float8_e4m3fn"),
            ],
        )
    )
    assert not r2.passed
    for key in ("orig_vs_orig", "inst_vs_orig"):
        block = r2.summary[key]
        assert block["of"] == 0 and block["bytes_of"] > 0
        assert block["max_abs_diff"] is None and block["max_rel_diff"] is None
        assert block["compared"] == "bytes"
    assert r2.summary["inst_vs_orig"]["bytes_elements_differing"] == 1
    json.dumps(r2.summary, allow_nan=False)


# --- Regressions: run 6 output verification, degenerate outputs, overhead, binary, stack ---


def test_output_with_recorded_verifies_run6_and_blocks_mismatch_or_missing(tmp_path):
    """Recording run 6 outputs are verified against original without entering timing runs:
    matching run 6 sets recorded_call_verified=True and populates verified_tensors; run 6
    mismatch, missing call, or missing key blocks with Check.OUTPUT."""
    from weaveprof.engine.checks._output import output_with_recorded

    ev_ok = evidence(tmp_path / "ok")
    rec_ok = {"0": process(tmp_path / "ok" / "run6", {4: {"C": X}})}
    res_ok = output_with_recorded(ev_ok, rec_ok, recorded_call=4)
    assert res_ok.passed
    assert res_ok.summary["recorded_call_verified"] is True
    assert res_ok.summary["inst_vs_orig"]["of"] == 36  # calls 4,5 of run 3 + call 4 of run 6
    assert res_ok.summary["verified_tensors"] == [
        {"name": "C", "dtype": "<f4", "shape": [3, 4], "elements": 12, "comparisons": 7}
    ]
    assert res_ok.summary["degenerate_outputs"] == []

    # Run 3 agrees, ONLY run 6 diverges -> blocking Check.OUTPUT failure citing run 6.
    ev_bad = evidence(tmp_path / "bad")
    wrong = changed(X, (0, 1), 999.0)
    rec_bad = {"0": process(tmp_path / "bad" / "run6", {4: {"C": wrong}})}
    res_bad = output_with_recorded(ev_bad, rec_bad, recorded_call=4)
    assert not res_bad.passed
    assert res_bad.summary["recorded_call_verified"] is False
    (problem,) = res_bad.problems
    assert problem.check == Check.OUTPUT and problem.who == "user"
    assert problem.measured["run"] == 6 and problem.measured["call"] == 4
    assert problem.measured["at"] == [0, 1] and "run 6" in problem.what

    # Within declared tolerance -> passes and marks recorded_call_verified=True.
    tol = Tolerance(rtol=1e-3, atol=0.0)
    ev_tol = evidence(tmp_path / "tol", tolerance=tol)
    rec_tol = {"0": process(tmp_path / "tol" / "run6", {4: {"C": X * (1 + 1e-4)}})}
    res_tol = output_with_recorded(ev_tol, rec_tol, recorded_call=4)
    assert res_tol.passed and res_tol.summary["recorded_call_verified"] is True

    # Run 6 missing saved call 4 -> blocking failure and recorded_call_verified=False.
    ev_miss = evidence(tmp_path / "miss")
    rec_miss = {"0": process(tmp_path / "miss" / "run6", None)}
    res_miss = output_with_recorded(ev_miss, rec_miss, recorded_call=4)
    assert not res_miss.passed and res_miss.summary["recorded_call_verified"] is False
    assert any(p.measured.get("run") == 6 for p in res_miss.problems)

    # Run 6 saving an unexpected extra call (even one present in original calls) blocks and
    # only compares the planned recorded_call (comparisons == 7, not 8).
    ev_extra = evidence(tmp_path / "extra")
    rec_extra = {"0": process(tmp_path / "extra" / "run6", {4: {"C": X}, 5: {"C": X}})}
    res_extra = output_with_recorded(ev_extra, rec_extra, recorded_call=4)
    assert not res_extra.passed and res_extra.summary["recorded_call_verified"] is False
    (extra_p,) = res_extra.problems
    assert extra_p.measured["run"] == 6 and extra_p.measured["expected_calls"] == [4]
    assert extra_p.measured["extra_calls"] == [5]
    assert res_extra.summary["verified_tensors"][0]["comparisons"] == 7

    # Original runs 1/3/5 missing planned recorded_call (saved [3, 5] only, no call 4) while
    # run 6 saves {4: C}: must NEVER fall back to call 3 or increment comparisons.
    base_35 = tmp_path / "no_ref_call4"
    ev_35 = dataclasses_replace(
        evidence(base_35 / "tpl"),
        original=(
            {"0": process(base_35 / "r1", {3: {"C": X}, 5: {"C": X}})},
            {"0": process(base_35 / "r5", {3: {"C": X}, 5: {"C": X}})},
        ),
        instrumented=(
            {"0": process(base_35 / "r3", {3: {"C": X}, 5: {"C": X}})},
            {"0": process(base_35 / "r4", None)},
        ),
    )
    rec_4 = {"0": process(base_35 / "r6", {4: {"C": X}})}
    res_no_ref = output_with_recorded(ev_35, rec_4, recorded_call=4)
    assert not res_no_ref.passed
    assert res_no_ref.summary["recorded_call_verified"] is False
    assert res_no_ref.summary["inst_vs_orig"]["of"] == 24  # run 3 calls 3 & 5 only (no run 6)
    assert res_no_ref.summary["verified_tensors"] == [
        {"name": "C", "dtype": "<f4", "shape": [3, 4], "elements": 12, "comparisons": 6}
    ]
    assert any(
        p.measured.get("run") == 6
        and p.measured.get("expected_call") == 4
        and p.measured.get("orig_calls") == [3, 5]
        for p in res_no_ref.problems
    )

    # Run 6 missing GPU process -> blocking failure.
    res_nogpu = output_with_recorded(evidence(tmp_path / "nogpu"), {}, recorded_call=4)
    assert not res_nogpu.passed and res_nogpu.summary["recorded_call_verified"] is False


def test_output_flags_degenerate_all_zero_and_all_nan_without_failing_bitwise(
    tmp_path, monkeypatch
):
    """All-zero (including -0.0) and all-NaN bitwise matches stay PASS while reporting
    explicit entries in `degenerate_outputs` (scanning each tensor at most once); normal
    or partially-NaN outputs stay clean."""
    from weaveprof.engine.checks import _output as output_mod

    real_deg = output_mod._degenerate_kind
    deg_calls = 0

    def spy_deg(arr):
        nonlocal deg_calls
        deg_calls += 1
        return real_deg(arr)

    monkeypatch.setattr(output_mod, "_degenerate_kind", spy_deg)

    zeros = np.zeros((2, 3), dtype="<f4")
    res_zero = checks.output(
        evidence(tmp_path / "z", orig=((zeros, zeros),) * 2, inst=(zeros, zeros))
    )
    assert res_zero.passed
    assert deg_calls == 1  # scanned once across 6 comparisons of the same (gpu, output)
    assert res_zero.summary["degenerate_outputs"] == [
        {
            "gpu": "0",
            "output": "C",
            "reason": "all_zero",
            "dtype": "<f4",
            "shape": [2, 3],
            "elements": 6,
        }
    ]

    neg_zeros = np.full((2, 2), -0.0, dtype="<f4")
    res_nz = checks.output(
        evidence(tmp_path / "nz", orig=((neg_zeros, neg_zeros),) * 2, inst=(neg_zeros, neg_zeros))
    )
    assert res_nz.passed and res_nz.summary["degenerate_outputs"][0]["reason"] == "all_zero"

    all_nan = np.full((2, 2), np.nan, dtype="<f4")
    res_nan = checks.output(
        evidence(tmp_path / "nan", orig=((all_nan, all_nan),) * 2, inst=(all_nan, all_nan))
    )
    assert res_nan.passed and res_nan.summary["degenerate_outputs"] == [
        {
            "gpu": "0",
            "output": "C",
            "reason": "all_nan",
            "dtype": "<f4",
            "shape": [2, 2],
            "elements": 4,
        }
    ]

    bf16_nan = np.full((4,), 0x7FC0, dtype="<u2")
    res_bf16 = checks.output(
        evidence(
            tmp_path / "bf16",
            orig=((bf16_nan, bf16_nan),) * 2,
            inst=(bf16_nan, bf16_nan),
            dtype="torch.bfloat16",
        )
    )
    assert res_bf16.passed and res_bf16.summary["degenerate_outputs"][0]["reason"] == "all_nan"

    fp8_nan = np.array([127, 255], dtype=np.uint8)
    res_fp8 = checks.output(
        evidence(
            tmp_path / "fp8_e4m3_nan",
            orig=((fp8_nan, fp8_nan),) * 2,
            inst=(fp8_nan, fp8_nan),
            dtype="torch.float8_e4m3fn",
        )
    )
    assert res_fp8.passed and res_fp8.summary["degenerate_outputs"][0]["reason"] == "all_nan"

    fp8_e4m3_z = np.array([0, 128], dtype=np.uint8)
    res_fp8_z = checks.output(
        evidence(
            tmp_path / "fp8_e4m3_zero",
            orig=((fp8_e4m3_z, fp8_e4m3_z),) * 2,
            inst=(fp8_e4m3_z, fp8_e4m3_z),
            dtype="torch.float8_e4m3fn",
        )
    )
    assert res_fp8_z.passed and res_fp8_z.summary["degenerate_outputs"][0]["reason"] == "all_zero"

    fp8_e5m2_nan = np.array([125, 126, 253, 255], dtype=np.uint8)
    res_e5_nan = checks.output(
        evidence(
            tmp_path / "fp8_e5m2_nan",
            orig=((fp8_e5m2_nan, fp8_e5m2_nan),) * 2,
            inst=(fp8_e5m2_nan, fp8_e5m2_nan),
            dtype="torch.float8_e5m2",
        )
    )
    assert res_e5_nan.passed and res_e5_nan.summary["degenerate_outputs"][0]["reason"] == "all_nan"

    fp8_e5m2_z = np.array([0, 128], dtype=np.uint8)
    res_e5_z = checks.output(
        evidence(
            tmp_path / "fp8_e5m2_zero",
            orig=((fp8_e5m2_z, fp8_e5m2_z),) * 2,
            inst=(fp8_e5m2_z, fp8_e5m2_z),
            dtype="torch.float8_e5m2",
        )
    )
    assert res_e5_z.passed and res_e5_z.summary["degenerate_outputs"][0]["reason"] == "all_zero"

    # Non-degenerate FP8: e4m3 [NaN, nonzero] and e5m2 [+inf, NaN] stay clean.
    fp8_e4_mix = np.array([127, 1], dtype=np.uint8)
    assert (
        checks.output(
            evidence(
                tmp_path / "fp8_e4_mix",
                orig=((fp8_e4_mix, fp8_e4_mix),) * 2,
                inst=(fp8_e4_mix, fp8_e4_mix),
                dtype="torch.float8_e4m3fn",
            )
        ).summary["degenerate_outputs"]
        == []
    )
    fp8_e5_inf = np.array([124, 125], dtype=np.uint8)
    assert (
        checks.output(
            evidence(
                tmp_path / "fp8_e5_inf",
                orig=((fp8_e5_inf, fp8_e5_inf),) * 2,
                inst=(fp8_e5_inf, fp8_e5_inf),
                dtype="torch.float8_e5m2",
            )
        ).summary["degenerate_outputs"]
        == []
    )

    # Mixed [1.0, nan] and empty (0,) arrays are NOT degenerate.
    mixed = np.array([1.0, np.nan], dtype="<f4")
    res_mix = checks.output(
        evidence(tmp_path / "mix", orig=((mixed, mixed),) * 2, inst=(mixed, mixed))
    )
    assert res_mix.passed and res_mix.summary["degenerate_outputs"] == []

    empty = np.zeros((0,), dtype="<f4")
    res_empty = checks.output(
        evidence(tmp_path / "emp", orig=((empty, empty),) * 2, inst=(empty, empty))
    )
    assert res_empty.passed and res_empty.summary["degenerate_outputs"] == []


def test_overhead_unrounded_gates_near_threshold_inst_drift_and_multipass_guidance(tmp_path):
    """Exact unrounded ±5%/±10% gating, near-limit cliff warning (9.96%), inst_drift_pct
    between Run 3 and Run 4, and anti-shell-degradation multi-pass guidance."""
    # 1. Sub-rounding over-limit: 5.004% drift rounds to 5.00% but MUST fail!
    over_drift = checks.overhead(
        evidence(tmp_path / "d5004", times={5: CALLS[:3] + [105.004] * 16})
    )
    assert not over_drift.passed
    assert "+5.004%" in over_drift.problems[0].what

    # 2. Sub-rounding over-limit: 10.004% overhead rounds to 10.00% but MUST fail!
    over_10004 = checks.overhead(
        evidence(
            tmp_path / "o10004",
            times={3: CALLS[:3] + [110.004] * 16, 4: CALLS[:3] + [110.004] * 16},
        )
    )
    assert not over_10004.passed
    assert "10.004%" in over_10004.problems[0].what

    # 3. Exact 9.96% cliff passes with near_limit_warning and inst_drift_pct.
    cliff = checks.overhead(
        evidence(
            tmp_path / "cliff",
            times={3: CALLS[:3] + [109.96] * 16, 4: CALLS[:3] + [109.96] * 16},
        )
    )
    assert cliff.passed
    assert cliff.summary["overhead_pct"] == 9.96
    assert cliff.summary["inst_drift_pct"] == 0.0
    assert "near_limit_warning" in cliff.summary
    assert "+9.96%" in cliff.summary["near_limit_warning"]

    # 4. Run 3 vs Run 4 drift is reported in inst_drift_pct (top-level & by_gpu).
    drifting_inst = checks.overhead(
        evidence(
            tmp_path / "idrift",
            times={3: CALLS[:3] + [100.0] * 16, 4: CALLS[:3] + [106.0] * 16},
        )
    )
    assert drifting_inst.passed
    assert drifting_inst.summary["inst_drift_pct"] == 6.0
    assert drifting_inst.summary["by_gpu"]["0"]["inst_drift_pct"] == 6.0
    assert "near_limit_warning" not in drifting_inst.summary

    # 5. Over-overhead guidance never tells agent to widen probes into a coarse outer shell,
    #    and recommends keeping core-warp inner-loop probes + multi-pass profiling.
    slow = CALLS[:3] + [115.0] * 16
    over = checks.overhead(evidence(tmp_path / "over", times={3: slow, 4: slow}))
    assert not over.passed
    assert "around its loop" not in over.next
    assert "widen it" not in over.next
    assert "multi-pass profiling" in over.next
    assert "inner-loop probes" in over.next
    assert "cannot be read off the record counts" in over.next and "per CTA" in over.next


def test_overhead_instrumented_drift_beyond_half_the_limit_is_explained_not_judged(tmp_path):
    """Runs 3 and 4 at 95 and 125 us drift +31.58% between themselves, far beyond the ±5% the
    original's two runs are held to, while their pooled median sits at the +10% limit. The
    verdict stays PASS and the drift is explained (which GPU, how much, re-measure) beside the
    near-limit warning, never instead of it."""
    result = checks.overhead(
        evidence(
            tmp_path / "idrift3158",
            times={3: CALLS[:3] + [95.0] * 16, 4: CALLS[:3] + [125.0] * 16},
        )
    )
    assert result.passed and result.problems == () and result.next is None
    assert result.summary["overhead_pct"] == 10.0
    assert result.summary["inst_drift_pct"] == 31.58
    warning = result.summary["inst_drift_warning"]
    assert "GPU 0 +31.58%" in warning
    assert "3 and 4" in warning and "±5%" in warning and "re-measure" in warning
    near = result.summary["near_limit_warning"]
    assert "+10.00%" in near and "close to the ±10% limit" in near
    assert warning != near


def test_overhead_instrumented_drift_on_the_kernel_basis_is_explained_too(tmp_path):
    """With the trace the kernel's own durations decide: 47.5 vs 62.5 us is the same +31.58%
    between runs 3 and 4, and the pooled 55 us is still +10% against the original's 50 us."""
    found = evidence(
        tmp_path / "kernel3158",
        times={3: CALLS[:3] + [95.0] * 16, 4: CALLS[:3] + [125.0] * 16},
    )
    runs = (*found.original, *found.instrumented)
    with_trace = [
        {g: dataclasses_replace(p, kernel_ns=np.full(16, ns)) for g, p in run.items()}
        for run, ns in zip(runs, (50_000, 50_000, 47_500, 62_500), strict=True)
    ]
    result = checks.overhead(
        dataclasses_replace(
            found, original=tuple(with_trace[:2]), instrumented=tuple(with_trace[2:])
        )
    )
    assert result.passed and result.summary["basis"] == "kernel"
    assert result.summary["inst_drift_pct"] == 31.58
    assert "GPU 0 +31.58%" in result.summary["inst_drift_warning"]
    assert "+10.00%" in result.summary["near_limit_warning"]


def test_overhead_instrumented_drift_names_every_unstable_gpu_and_keeps_near_limit(tmp_path):
    """Three GPUs: one stable, one at +31.58%, one at -6%. One notice names both unstable GPUs
    (not the stable one), and the worst GPU's near-limit warning survives it."""

    def four_runs(sub, per_gpu):
        base = tmp_path / sub
        runs = [
            {
                gpu: process(
                    base / f"run{number}" / f"gpu{gpu}", call_us=CALLS[:3] + [us[number]] * 16
                )
                for gpu, us in per_gpu.items()
            }
            for number in (1, 5, 3, 4)
        ]
        tl = dataclasses_replace(
            decode.timeline_of(two_warps(), 2, PLAN), block=(64, 1, 1), dynamic_shared=0
        )
        return checks.Evidence(
            probe=PROBE,
            plan=PLAN,
            tolerance=None,
            warmup=3,
            original=(runs[0], runs[1]),
            instrumented=(runs[2], runs[3]),
            records={gpu: tl for gpu in per_gpu},
            platform=H20,
            kernel=(ORIG_KERNEL, INST_KERNEL),
        )

    result = checks.overhead(
        four_runs(
            "three",
            {
                "0": {1: 100.0, 5: 100.0, 3: 100.0, 4: 100.0},
                "1": {1: 100.0, 5: 100.0, 3: 95.0, 4: 125.0},
                "2": {1: 100.0, 5: 100.0, 3: 100.0, 4: 94.0},
            },
        )
    )
    assert result.passed and result.problems == ()
    warning = result.summary["inst_drift_warning"]
    assert "GPU 1 +31.58%" in warning and "GPU 2 -6.00%" in warning
    assert "GPU 0" not in warning and warning.count("GPU") == 2
    assert result.summary["by_gpu"]["0"]["inst_drift_pct"] == 0.0
    near = result.summary["near_limit_warning"]
    assert "+10.00%" in near and "instrumented run drift +31.58%" in near


def test_overhead_instrumented_drift_within_half_the_limit_stays_silent(tmp_path):
    """±5% exactly is inside the bound (no notice); 5.004% is beyond it and is shown with
    enough digits not to read back as 5.00%."""
    for sub, us in (("plus5", 105.0), ("minus5", 95.0)):
        inside = checks.overhead(evidence(tmp_path / sub, times={4: CALLS[:3] + [us] * 16}))
        assert inside.passed
        assert "inst_drift_warning" not in inside.summary
    for sub, us, text in (("plus5004", 105.004, "+5.004%"), ("minus5004", 94.996, "-5.004%")):
        over = checks.overhead(evidence(tmp_path / sub, times={4: CALLS[:3] + [us] * 16}))
        assert over.passed
        assert text in over.summary["inst_drift_warning"]


def test_overhead_instrumented_drift_does_not_soften_a_failing_verdict(tmp_path):
    """Runs 3 and 4 at 115 and 150 us: +30.43% between themselves and +32.5% against both
    original runs. The agent-facing failure and its guidance stay as they were."""
    times = {3: CALLS[:3] + [115.0] * 16, 4: CALLS[:3] + [150.0] * 16}
    result = checks.overhead(evidence(tmp_path / "fail", times=times))
    assert not result.passed
    (problem,) = result.problems
    assert problem.who == "agent" and problem.action == Action.REMOVE
    assert "32.5% longer" in problem.what
    assert "multi-pass profiling" in result.next
    assert "GPU 0 +30.43%" in result.summary["inst_drift_warning"]


def test_overhead_instrumented_drift_is_said_even_when_the_original_stops_the_check(tmp_path):
    """The original's own 6% drift still stops the check with the user-facing problem; the
    instrumented drift is explained alongside it, not merged into it."""
    times = {5: CALLS[:3] + [106.0] * 16, 3: CALLS[:3] + [95.0] * 16, 4: CALLS[:3] + [125.0] * 16}
    result = checks.overhead(evidence(tmp_path / "both", times=times))
    assert not result.passed
    (problem,) = result.problems
    assert problem.who == "user" and problem.action == Action.NONE
    assert "+6.0%" in problem.what and "half the limit" in problem.what
    assert "GPU 0 +31.58%" in result.summary["inst_drift_warning"]


def test_structure_scalar_kernel_coverage_none_and_sync_change_warnings(tmp_path):
    """Scalar kernels with 0 main instructions report coverage='none' with scalar_families
    while staying PASS; sync instruction shifts emit explicit non-blocking warnings."""
    orig_scalar = Instance(
        Path("k.o"),
        "_Z4topkPf",
        "sm_90a",
        64,
        0,
        {"FFMA": 20, "LDG": 8, "STG": 4, "ATOMG": 2, "SHFL": 6, "BAR": 2, "SYNCS": 4},
        frozenset(),
    )
    inst_scalar = Instance(
        Path("k.o"),
        "_Z4topkPf",
        "sm_90a",
        64,
        0,
        {"FFMA": 20, "LDG": 8, "STG": 10, "ATOMG": 2, "SHFL": 6, "BAR": 2, "SYNCS": 6},
        TAGS - {1},
    )
    res_scalar = checks.structure(evidence(tmp_path / "sc", kernel=(orig_scalar, inst_scalar)))
    assert res_scalar.passed
    assert res_scalar.summary["coverage"] == "none"
    assert res_scalar.summary["main_instructions"] == {"orig": 0, "inst": 0}
    assert res_scalar.summary["sync_changes"] == {"SYNCS": {"orig": 4, "inst": 6, "delta": 2}}
    assert any("coverage=none" in w for w in res_scalar.summary["warnings"])
    assert any("SYNCS (4 -> 6)" in w for w in res_scalar.summary["warnings"])
    fams = res_scalar.summary["scalar_families"]
    assert fams["memory"]["orig"] == 12 and fams["memory"]["inst"] == 18
    assert fams["atomic"]["orig"] == 2 and fams["shuffle"]["orig"] == 6
    assert fams["sync"]["orig"] == 6 and fams["sync"]["inst"] == 8
    # Preserves static_unmatched_but_observed semantics!
    assert len(res_scalar.summary["static_unmatched_but_observed"]) == 1
    assert res_scalar.summary["missing_probes"] == []

    # Matrix kernel with matching main and unchanged sync reports main_instructions, no warnings.
    res_mat = checks.structure(evidence(tmp_path / "mat"))
    assert res_mat.passed
    assert res_mat.summary["coverage"] == "main_instructions"
    assert res_mat.summary["sync_changes"] == {}
    assert res_mat.summary["warnings"] == []
    assert "scalar_families" not in res_mat.summary


def test_stack_parse_build_log_spills_and_severity_classification(tmp_path):
    """Build-log spill parser isolates functions/architectures and spill_summary assigns
    none/low/high severity with heuristic attribution and actionable recommendation."""
    from weaveprof.engine.checks._stack import parse_build_log_spills, spill_summary

    orig_log = """\
compiler info : Compiling entry function '_Z1kPf' for 'sm_80'
compiler info : Function properties for _Z1kPf
    32 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads
compiler info : Compiling entry function '_Z1kPf' for 'sm_90a'
compiler info : Function properties for _Z1kPf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
compiler info : Function properties for _Z6helperv
    64 bytes stack frame, 128 bytes spill stores, 64 bytes spill loads
"""
    inst_log = """\
compiler info : Compiling entry function '_Z1kPf' for 'sm_90a'
compiler info : Function properties for _Z1kPf
    64 bytes stack frame, 156 bytes spill stores, 84 bytes spill loads
"""
    parsed_orig = parse_build_log_spills(orig_log, "_Z1kPf", arch="sm_90a", short_name="k")
    assert parsed_orig == {
        "function": "_Z1kPf",
        "arch": "sm_90a",
        "stack_frame_bytes": 0,
        "spill_stores_bytes": 0,
        "spill_loads_bytes": 0,
        "total_bytes": 0,
    }
    # Short-name fallback matches ONLY the function's own base name (excluding namespaces,
    # template args, and parameter types), and cross-arch logs never mismatch a target arch.
    from weaveprof.engine.checks._stack import _has_short_name

    for bad_sym in (
        "_Z14my_matrix_1k_vEv",
        "_Z3foo1k",
        "_ZN1k3fooEv",
        "_Z3fooI1kEvv",
        "_ZNK3ns13fooI1kEEv",
        "k::foo(int)",
        "foo<k>()",
        "void foo(k)",
    ):
        assert not _has_short_name(bad_sym, "k"), bad_sym
    for good_sym in (
        "_Z1kPf",
        "_ZN5flash1kILi128EEEvP6Params",
        "ns::k<float>(float*)",
    ):
        assert _has_short_name(good_sym, "k"), good_sym
    assert not _has_short_name("_ZN3ns16kernelILi2E3TagEEvv", "Tag")
    assert _has_short_name("_ZN3ns16kernelILi2E3TagEEvv", "kernel")
    assert _has_short_name("_ZN3ns15OuterILi2EE6kernelEv", "kernel")
    assert _has_short_name("_ZN3ns16kernelILin2E3TagEEvv", "kernel")

    unrelated_log = """\
compiler info : Compiling entry function '_Z5other21kernelv' for 'sm_90a'
compiler info : Function properties for _Z5other21kernelv
    16 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
compiler info : Compiling entry function '_Z3foo1k' for 'sm_90a'
compiler info : Function properties for _Z3foo1k
    16 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
compiler info : Compiling entry function '_ZN1k3fooEv' for 'sm_90a'
compiler info : Function properties for _ZN1k3fooEv
    16 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
compiler info : Compiling entry function '_Z3fooI1kEvv' for 'sm_90a'
compiler info : Function properties for _Z3fooI1kEvv
    16 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
"""
    assert (
        parse_build_log_spills(unrelated_log, "_Z9missingPf", arch="sm_90a", short_name="k") is None
    )

    # Cross-arch conflict: log only has sm_80 when target arch is sm_90a -> None (no mismatch).
    sm80_only_log = """\
compiler info : Compiling entry function '_Z1kPf' for 'sm_80'
compiler info : Function properties for _Z1kPf
    32 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads
"""
    assert parse_build_log_spills(sm80_only_log, "_Z1kPf", arch="sm_90a", short_name="k") is None
    assert (
        spill_summary(
            evidence(tmp_path / "xarch", kernel=(ORIG_KERNEL, INST_KERNEL)),
            orig_build_log=sm80_only_log,
            inst_build_log=sm80_only_log,
        )["build_log_available"]
        is False
    )
    # Qualified `k::foo` (with or without arch header, with or without trailing colon/template)
    # preserves its full qualified name so base name `foo` never collides with `short_name="k"`.
    k_foo_arch_orig = """\
compiler info : Compiling entry function 'k::foo' for 'sm_90a'
compiler info : Function properties for k::foo
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
"""
    k_foo_arch_inst = """\
compiler info : Compiling entry function 'k::foo' for 'sm_90a'
compiler info : Function properties for k::foo:
    0 bytes stack frame, 12 bytes spill stores, 0 bytes spill loads
"""
    k_foo_no_arch = """\
compiler info : Function properties for k::foo
    0 bytes stack frame, 12 bytes spill stores, 0 bytes spill loads
"""
    assert parse_build_log_spills(k_foo_arch_inst, "_Z1kPf", arch="sm_90a", short_name="k") is None
    assert parse_build_log_spills(k_foo_no_arch, "_Z1kPf", arch="sm_90a", short_name="k") is None
    assert parse_build_log_spills(k_foo_no_arch, "_Z1kPf", arch=None, short_name="k") is None
    s_kfoo = spill_summary(
        evidence(tmp_path / "kfoo", kernel=(ORIG_KERNEL, INST_KERNEL)),
        orig_build_log=k_foo_arch_orig,
        inst_build_log=k_foo_arch_inst,
    )
    assert s_kfoo["build_log_available"] is False and s_kfoo["severity"] == "none"
    # Qualified template function whose own base name IS `k` still matches under matching arch.
    ns_k_log = """\
compiler info : Compiling entry function 'ns::k<float>(float*)' for 'sm_90a'
compiler info : Function properties for ns::k<float>(float*)
    0 bytes stack frame, 8 bytes spill stores, 4 bytes spill loads
"""
    assert parse_build_log_spills(ns_k_log, "_Z9missingPf", arch="sm_90a", short_name="k") == {
        "function": "ns::k<float>(float*)",
        "arch": "sm_90a",
        "stack_frame_bytes": 0,
        "spill_stores_bytes": 8,
        "spill_loads_bytes": 4,
        "total_bytes": 12,
    }

    # Strict arch matching: when target arch is specified (sm_90a), arch-less build logs are
    # rejected (never promoted to severity='high'); arch=None still accepts arch-less logs.
    archless_orig = """\
compiler info : Function properties for _Z1kPf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
"""
    archless_inst = """\
compiler info : Function properties for _Z1kPf
    16 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
"""
    assert parse_build_log_spills(archless_inst, "_Z1kPf", arch="sm_90a", short_name="k") is None
    s_archless = spill_summary(
        evidence(tmp_path / "archless", kernel=(ORIG_KERNEL, INST_KERNEL)),
        orig_build_log=archless_orig,
        inst_build_log=archless_inst,
    )
    assert s_archless["build_log_available"] is False and s_archless["severity"] == "none"
    assert parse_build_log_spills(archless_inst, "_Z1kPf", arch=None, short_name="k") == {
        "function": "_Z1kPf",
        "arch": None,
        "stack_frame_bytes": 16,
        "spill_stores_bytes": 8,
        "spill_loads_bytes": 8,
        "total_bytes": 16,
    }

    # 1. Original 0 B -> Instrumented 240 B with loop flag -> severity == 'high'.
    original_code = [Op("FFMA", True)]
    inst_code = [Op("CS2R", True, BEGIN_0), Op("STL", True, BEGIN_0), Op("STG", True, BEGIN_0)]
    ev_loop = evidence(tmp_path / "loop", kernel=_kernels(original_code, inst_code))
    s_high = spill_summary(ev_loop, orig_build_log=orig_log, inst_build_log=inst_log)
    assert s_high["analysis_available"] is True
    assert s_high["build_log_available"] is True
    assert s_high["attribution"] == "heuristic"
    assert s_high["original_spill_bytes"]["total_bytes"] == 0
    assert s_high["instrumented_spill_bytes"]["spill_stores_bytes"] == 156
    assert s_high["instrumented_spill_bytes"]["spill_loads_bytes"] == 84
    assert s_high["delta_spill_bytes"]["total_bytes"] == 240
    assert s_high["loop_flags"] == 1
    assert s_high["severity"] == "high"
    assert "multi-pass profiling" in s_high["recommendation"]

    # 2. Original 0 B -> Instrumented 0 B with compiler-reordered stack op -> severity == 'low'.
    ev_reord = evidence(
        tmp_path / "reord",
        kernel=_kernels([Op("STL", True), Op("LDL", True)], [Op("LDL", True), Op("STL", True)]),
    )
    s_reord = spill_summary(ev_reord, orig_build_log=orig_log, inst_build_log=orig_log)
    assert s_reord["severity"] == "low"
    assert s_reord["delta_spill_bytes"]["total_bytes"] == 0
    assert "recommendation" not in s_reord

    # 3. Original 0 B -> Instrumented 0 B with 0 flags -> severity == 'none'.
    ev_clean = evidence(
        tmp_path / "clean",
        kernel=_kernels([Op("FFMA", True)], [Op("FFMA", True)]),
    )
    s_none = spill_summary(ev_clean, orig_build_log=orig_log, inst_build_log=orig_log)
    assert s_none["severity"] == "none" and s_none["analysis_available"] is True

    # 4. Out-of-loop spill only (0 B -> 240 B, loop_flags == 0, code analyzed) -> severity == 'low'.
    ev_nonloop = evidence(
        tmp_path / "nonloop",
        kernel=_kernels(
            [Op("FFMA", False)],
            [Op("CS2R", False, BEGIN_0), Op("STL", False, BEGIN_0), Op("STG", False, BEGIN_0)],
        ),
    )
    s_nonloop = spill_summary(ev_nonloop, orig_build_log=orig_log, inst_build_log=inst_log)
    assert s_nonloop["loop_flags"] == 0 and s_nonloop["severity"] == "low"

    # 5. High severity without disassembly (loop_flags == 0) must not claim "inside a hot loop".
    ev_nocode = evidence(tmp_path / "nocode", kernel=(ORIG_KERNEL, INST_KERNEL))
    s_nocode = spill_summary(ev_nocode, orig_build_log=orig_log, inst_build_log=inst_log)
    assert s_nocode["severity"] == "high" and s_nocode["loop_flags"] == 0
    assert "inside a hot loop" not in s_nocode["recommendation"]
    assert "multi-pass profiling" in s_nocode["recommendation"]

    # 6. No build log and no code -> analysis_available == False, severity == 'none'.
    ev_empty = evidence(tmp_path / "empty", kernel=(ORIG_KERNEL, INST_KERNEL))
    s_empty = spill_summary(ev_empty)
    assert s_empty["analysis_available"] is False and s_empty["severity"] == "none"


def test_overhead_exact_ns_boundaries_and_over_limit_formatting(tmp_path):
    """Exact integer/half-integer ns medians pass all 991 exact ±5%/±10% boundaries,
    strictly fail sub-rounding over-limits, and format tiny over-limits cleanly."""
    from fractions import Fraction

    from weaveprof.engine.checks._overhead import _format_over_limit

    base = evidence(tmp_path / "exact_ns")
    runs = (*base.original, *base.instrumented)

    def with_ns(r1, r5, r3, r4):
        updated = [
            {
                g: dataclasses_replace(p, kernel_ns=np.asarray(ns, dtype=np.int64))
                for g, p in r.items()
            }
            for r, ns in zip(runs, (r1, r5, r3, r4), strict=True)
        ]
        return dataclasses_replace(
            base, original=tuple(updated[:2]), instrumented=tuple(updated[2:])
        )

    # 1. All 991 exact integer ns boundaries (1000..100000 ns in 100 ns steps): ±5% drift & ±10%
    # overhead must ALL pass without float-division false rejection.
    for k in range(10, 1001):
        b = 100 * k
        assert checks.overhead(with_ns([b] * 4, [105 * k] * 4, [b] * 4, [b] * 4)).passed
        assert checks.overhead(with_ns([b] * 4, [95 * k] * 4, [b] * 4, [b] * 4)).passed
        assert checks.overhead(with_ns([b] * 4, [b] * 4, [110 * k] * 4, [110 * k] * 4)).passed
        assert checks.overhead(with_ns([b] * 4, [b] * 4, [90 * k] * 4, [90 * k] * 4)).passed

    # 2. Exact half-integer ns medians at ±5% and ±10% boundaries must also pass.
    assert checks.overhead(
        with_ns([1010] * 4, [1060, 1061] * 2, [1010] * 4, [1010] * 4)
    ).passed
    assert checks.overhead(
        with_ns([1010] * 4, [959, 960] * 2, [1010] * 4, [1010] * 4)
    ).passed
    assert checks.overhead(
        with_ns([1005] * 4, [1005] * 4, [1105, 1106] * 2, [1105, 1106] * 2)
    ).passed
    assert checks.overhead(
        with_ns([1005] * 4, [1005] * 4, [904, 905] * 2, [904, 905] * 2)
    ).passed

    # 3. Kernel-basis 100000 -> 105004 ns (+5.004%) and 100000 -> 110004 ns (+10.004%) FAIL.
    res_d = checks.overhead(with_ns([100_000] * 4, [105_004] * 4, [100_000] * 4, [100_000] * 4))
    assert not res_d.passed and "+5.004%" in res_d.problems[0].what
    res_o = checks.overhead(with_ns([100_000] * 4, [100_000] * 4, [110_004] * 4, [110_004] * 4))
    assert not res_o.passed and "10.004%" in res_o.problems[0].what

    # 4. Tiny over-limits never emit "+>5%" or "->5%"; they use "> +5%" / "< -5%" / ">10%".
    assert _format_over_limit(Fraction(50_000_001, 10_000_000), 5.0, signed=True) == "> +5%"
    assert _format_over_limit(Fraction(-50_000_001, 10_000_000), 5.0, signed=True) == "< -5%"
    assert _format_over_limit(Fraction(100_000_001, 10_000_000), 10.0, signed=False) == ">10%"

    tiny_pos = checks.overhead(
        with_ns([1_000_000_000] * 4, [1_050_000_001] * 4, [1_000_000_000] * 4, [1_000_000_000] * 4)
    )
    assert not tiny_pos.passed
    assert "> +5%" in tiny_pos.problems[0].what and "+>5%" not in tiny_pos.problems[0].what
    tiny_neg = checks.overhead(
        with_ns([1_000_000_000] * 4, [949_999_999] * 4, [1_000_000_000] * 4, [1_000_000_000] * 4)
    )
    assert not tiny_neg.passed
    assert "< -5%" in tiny_neg.problems[0].what and "->5%" not in tiny_neg.problems[0].what
