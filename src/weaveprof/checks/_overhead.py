"""The overhead check (UI 1.7)."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from weaveprof.checks._common import (
    Evidence,
    Process,
    _absent,
    _blocking,
    _declared,
    _executions,
    _Found,
    _loops,
    _problem,
)
from weaveprof.formats.vocab import Action, Check
from weaveprof.model import Timeline

LIMIT_PCT = 10.0  # how far the kernel's time may move either way (Spec 4.4)
# How far the original's two runs may differ before nothing is judged: half the limit,
# so that its drift can move the verdict by at most that much.
DRIFT_LIMIT_PCT = LIMIT_PCT / 2
# Absolute floor (us) below which short-kernel original drift is treated as jitter.
DRIFT_FLOOR_US = 5.0


@_blocking
def overhead(evidence: Evidence) -> _Found:
    """The kernel's steady-state duration changed by less than the limit, in either direction.

    With the collector's trace (UI 1.7, `"basis": "kernel"`) the profiled kernel's own
    durations are compared; without it the time of the whole `call` (`"basis": "call"`),
    which anything else in `call` dilutes. The call times are reported either way. The
    median of each build's two timed runs is compared; the original's own drift is the
    difference between its two runs, and when that alone is beyond half the limit the
    kernel varies too much to tell anything. The instrumented build fails only when it is
    beyond the limit against each original run on its own as well: an original that
    drifts would otherwise decide which side of the limit is measured.
    """
    missing = _absent(evidence, Check.OVERHEAD)
    if missing:
        unknown = {"limit_pct": LIMIT_PCT, "basis": "call", "overhead_pct": None}
        return unknown, missing, "A run ended early or lost a GPU: read that run's run.log."
    runs = (*evidence.original, *evidence.instrumented)
    kernel = all(p.kernel_ns is not None and len(p.kernel_ns) for r in runs for p in r.values())
    basis = "kernel" if kernel else "call"
    by_gpu = _compare(evidence, basis)
    calls = by_gpu if basis == "call" else _compare(evidence, "call")
    worst = max(by_gpu.values(), key=lambda row: abs(row["overhead_pct"]))
    drift = max(by_gpu.values(), key=lambda row: abs(row["orig_drift_pct"]))
    summary = {
        "limit_pct": LIMIT_PCT,
        "drift_limit_pct": DRIFT_LIMIT_PCT,
        "drift_floor_us": DRIFT_FLOOR_US,
        "basis": basis,
        "overhead_pct": worst["overhead_pct"],
        "orig_drift_pct": drift["orig_drift_pct"],
        "call_overhead_pct": max((r["overhead_pct"] for r in calls.values()), key=abs),
        "by_gpu": by_gpu,
    }
    if basis == "kernel":
        summary["call_by_gpu"] = calls
    zero_orig = _zero_original_gpus(evidence, basis)
    if zero_orig:
        problem = _problem(
            Check.OVERHEAD,
            f"the original's median {'kernel' if basis == 'kernel' else 'call'} duration "
            "is 0 us, so the probes' overhead cannot be measured",
            Action.NONE,
            "user",
            measured={"by_gpu": by_gpu, "basis": basis, "gpus": zero_orig},
        )
        return (
            summary,
            [problem],
            "Stop and check why the original build recorded a 0 us duration.",
        )
    drifted = [row for row in by_gpu.values() if _exceeds_drift(row)]
    if drifted:
        drift = max(drifted, key=lambda row: abs(row["orig_drift_pct"]))
        drift_us = abs(float(drift["orig_medians_us"][1]) - float(drift["orig_medians_us"][0]))
        varies = "the kernel varies" if basis == "kernel" else "the calls vary"
        how_much = (
            "the kernel itself varies" if basis == "kernel" else "the timed calls themselves vary"
        )
        problem = _problem(
            Check.OVERHEAD,
            f"the original's two runs differ by {drift['orig_drift_pct']:+.1f}% "
            f"({drift_us:.1f} us), more than ±{DRIFT_LIMIT_PCT:g}% and {DRIFT_FLOOR_US:g} us "
            f"(half the limit): {varies} too much to measure the probes' cost",
            Action.NONE,
            "user",
            measured={
                "by_gpu": by_gpu,
                "basis": basis,
                "reason": "orig_drift",
                "orig_drift_us": round(drift_us, 3),
                "drift_floor_us": DRIFT_FLOOR_US,
            },
        )
        then = f"Stop and show the user how much {how_much}."
        if _asymmetric_multi_gpu_drift(by_gpu, drift["orig_drift_pct"]):
            then += _MULTI_GPU_DRIFT_HINT
        return summary, [problem], then
    beyond = [
        row for row in by_gpu.values() if min(map(abs, row["against_each_run_pct"])) > LIMIT_PCT
    ]
    if not beyond:
        return summary, [], ""
    worst = max(beyond, key=lambda row: abs(row["overhead_pct"]))
    longer = "longer" if worst["overhead_pct"] > 0 else "shorter"
    ctas = _ctas(evidence.records)
    problem = _problem(
        Check.OVERHEAD,
        f"{'the kernel' if basis == 'kernel' else 'calls'} of the instrumented build took "
        f"{abs(worst['overhead_pct']):.1f}% {longer} than the original's; the limit is "
        f"±{LIMIT_PCT:g}%",
        Action.REMOVE,
        "agent",
        measured={
            "by_gpu": by_gpu,
            "basis": basis,
            **ctas,
            "declarations": _declarations(evidence, ctas.get("ctas_started")),
        },
    )
    then = (
        "Which probe costs the most cannot be read off the record counts: a probe's cost is not "
        "proportional to how often it records. Remove one region or async operation from "
        "probe.json at a time and call again to see which one the overhead goes with; then "
        "widen it (around its loop instead of inside) or leave it out. Recording a `slot` costs "
        "more than not. Part of the overhead is a fixed cost per CTA for opening and closing its "
        "records, which no choice of probes removes: a kernel of many short CTAs pays more of it."
    )
    return summary, [problem], then


_MULTI_GPU_DRIFT_HINT = (
    " Some GPUs were stable while others drifted in the same direction, which is typical of "
    "multi-process launch skew: add a cross-rank synchronization barrier (for example, a "
    "process-group barrier such as `dist.barrier()`) before calling `wp.run` in `run_once.py`, "
    "and check for background host load."
)


def _exceeds_drift(row: Mapping[str, Any]) -> bool:
    """True when original drift exceeds both the relative (%) and absolute (us) floors."""
    medians = row["orig_medians_us"]
    abs_diff_us = abs(float(medians[1]) - float(medians[0]))
    return abs(float(row["orig_drift_pct"])) > DRIFT_LIMIT_PCT and abs_diff_us > DRIFT_FLOOR_US


def _asymmetric_multi_gpu_drift(
    by_gpu: Mapping[str, Mapping[str, Any]], worst_drift: float
) -> bool:
    """True when multi-GPU original drift shows at least one stable GPU, at least one
    out-of-limit GPU, and every non-stable GPU drifted in the same direction as the worst GPU."""
    if len(by_gpu) <= 1:
        return False
    stable_limit = DRIFT_LIMIT_PCT / 2
    drifts = [float(row["orig_drift_pct"]) for row in by_gpu.values()]
    has_stable = any(abs(d) <= stable_limit for d in drifts)
    has_out_of_limit = any(_exceeds_drift(row) for row in by_gpu.values())
    non_stable = [d for d in drifts if abs(d) > stable_limit]
    return bool(
        has_stable
        and has_out_of_limit
        and non_stable
        and all((d > 0) == (worst_drift > 0) for d in non_stable)
    )


def _declarations(evidence: Evidence, ctas: int | None) -> list[dict[str, Any]]:
    """Each declaration in probe.json's order (not by how much it records: that is not
    what costs time), with what bears on its cost: the loops around it, whether it
    records a `slot`, and how often a CTA runs it."""
    rows = []
    for ref, _ in _declared(evidence.probe):
        executions = sum(_executions(t, ref) for t in evidence.records.values())
        is_async = ref.startswith("/async/")
        op = evidence.probe.async_ops[int(ref.split("/")[2])] if is_async else None
        rows.append(
            {
                "declaration": f"probe.json:{ref}",
                "loops": len(_loops(evidence.plan, ref)),
                "slot": bool(op and op.slot),
                "per_cta": round(executions / ctas, 1) if ctas else None,
            }
        )
    return rows


def _compare(evidence: Evidence, basis: str) -> dict[str, dict[str, Any]]:
    """Per GPU: each build's combined median and per-run medians (us), the overhead,
    the original's drift, and the instrumented median against each original run."""
    by_gpu = {}
    for gpu in sorted(evidence.original[0]):
        orig = [_timed(run[gpu], evidence.warmup, basis) for run in evidence.original]
        inst = [_timed(run[gpu], evidence.warmup, basis) for run in evidence.instrumented]
        orig_medians = [float(np.median(o)) for o in orig]
        inst_medians = [float(np.median(i)) for i in inst]
        orig_us = float(np.median(np.concatenate(orig)))
        inst_us = float(np.median(np.concatenate(inst)))
        by_gpu[gpu] = {
            "orig_median_us": round(orig_us, 1),
            "inst_median_us": round(inst_us, 1),
            "orig_medians_us": orig_medians,
            "inst_medians_us": inst_medians,
            "overhead_pct": _pct(inst_us, orig_us),
            "orig_drift_pct": _pct(orig_medians[1], orig_medians[0]),
            "against_each_run_pct": [_pct(inst_us, m) for m in orig_medians],
        }
    return by_gpu


def _zero_original_gpus(evidence: Evidence, basis: str) -> list[str]:
    """GPUs whose original build had a zero (or non-positive) median duration on `basis`."""
    found = []
    for gpu in sorted(evidence.original[0]):
        orig = [_timed(run[gpu], evidence.warmup, basis) for run in evidence.original]
        if float(np.median(np.concatenate(orig))) <= 0.0 or any(
            float(np.median(o)) <= 0.0 for o in orig
        ):
            found.append(gpu)
    return found


def _pct(after: float, before: float) -> float:
    if before <= 0.0:
        return 0.0
    return round((after / before - 1) * 100, 2)


def _timed(process: Process, warmup: int, basis: str = "call") -> np.ndarray:
    """The timed calls' times (us), or the profiled kernel's in them: the trace
    covers the timed calls only, so nothing of it is warm-up."""
    if basis == "kernel":
        return np.asarray(process.kernel_ns, float) / 1e3
    return np.asarray(process.result["call_us"][warmup:], float)


def _ctas(gpus: Mapping[str, Timeline]) -> dict[str, Any]:
    """How many CTAs started and how long one took: what the fixed cost per CTA scales with."""
    spans = []
    for t in gpus.values():
        w = t.warps
        if len(w):
            ctas, at = np.unique(w["cta"], return_inverse=True)
            start = np.full(len(ctas), np.inf)
            end = np.full(len(ctas), -np.inf)
            np.minimum.at(start, at.ravel(), w["start"])
            np.maximum.at(end, at.ravel(), w["end"])
            spans.append(end - start)
    if not spans:
        return {}
    every = np.concatenate(spans)
    return {
        "ctas_started": int(len(every)),
        "cta_median_us": round(float(np.median(every)) / 1e3, 2),
    }
