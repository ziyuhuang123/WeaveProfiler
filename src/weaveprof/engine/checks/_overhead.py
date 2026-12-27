"""The overhead check (UI 1.7)."""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import numpy as np

from weaveprof.engine.checks._common import (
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
from weaveprof.engine.formats.vocab import Action, Check
from weaveprof.engine.model import Timeline

LIMIT_PCT = 10.0  # how far the kernel's time may move either way (Spec 4.4)
# How far the original's two runs may differ before nothing is judged: half the limit,
# so that its drift can move the verdict by at most that much.
DRIFT_LIMIT_PCT = LIMIT_PCT / 2
NEAR_LIMIT_PCT = 8.5  # passing overhead at or above this triggers a near-limit warning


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
    drifts would otherwise decide which side of the limit is measured. Its own drift
    beyond half the limit is explained as a warning, never as a verdict.
    """
    missing = _absent(evidence, Check.OVERHEAD)
    if missing:
        unknown = {"limit_pct": LIMIT_PCT, "basis": "call", "overhead_pct": None}
        return unknown, missing, "A run ended early or lost a GPU: read that run's run.log."
    runs = (*evidence.original, *evidence.instrumented)
    kernel = all(p.kernel_ns is not None and len(p.kernel_ns) for r in runs for p in r.values())
    basis = "kernel" if kernel else "call"
    by_gpu, raw_by_gpu = _compare(evidence, basis)
    calls, raw_calls = (by_gpu, raw_by_gpu) if basis == "call" else _compare(evidence, "call")
    worst_gpu = max(raw_by_gpu, key=lambda g: abs(raw_by_gpu[g]["overhead_pct"]))
    drift_gpu = max(raw_by_gpu, key=lambda g: abs(raw_by_gpu[g]["orig_drift_pct"]))
    inst_drift_gpu = max(raw_by_gpu, key=lambda g: abs(raw_by_gpu[g]["inst_drift_pct"]))
    call_worst_gpu = max(raw_calls, key=lambda g: abs(raw_calls[g]["overhead_pct"]))
    worst = by_gpu[worst_gpu]
    drift = by_gpu[drift_gpu]
    inst_drift = by_gpu[inst_drift_gpu]
    summary: dict[str, Any] = {
        "limit_pct": LIMIT_PCT,
        "drift_limit_pct": DRIFT_LIMIT_PCT,
        "basis": basis,
        "overhead_pct": worst["overhead_pct"],
        "orig_drift_pct": drift["orig_drift_pct"],
        "inst_drift_pct": inst_drift["inst_drift_pct"],
        "call_overhead_pct": calls[call_worst_gpu]["overhead_pct"],
        "by_gpu": by_gpu,
    }
    if basis == "kernel":
        summary["call_by_gpu"] = calls
    inst_drift_warning = _inst_drift_warning(by_gpu, raw_by_gpu)
    if inst_drift_warning:
        summary["inst_drift_warning"] = inst_drift_warning
    zero_orig = [gpu for gpu in sorted(raw_by_gpu) if raw_by_gpu[gpu]["zero_orig"]]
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
    raw_drift_val = raw_by_gpu[drift_gpu]["orig_drift_pct"]
    if raw_by_gpu[drift_gpu]["orig_drift_exceeds"]:
        varies = "the kernel varies" if basis == "kernel" else "the calls vary"
        how_much = (
            "the kernel itself varies" if basis == "kernel" else "the timed calls themselves vary"
        )
        drift_text = _format_over_limit(raw_drift_val, DRIFT_LIMIT_PCT, signed=True)
        problem = _problem(
            Check.OVERHEAD,
            f"the original's two runs differ by {drift_text}, more than "
            f"±{DRIFT_LIMIT_PCT:g}% (half the limit): {varies} too much to measure "
            "the probes' cost",
            Action.NONE,
            "user",
            measured={"by_gpu": by_gpu, "basis": basis},
        )
        then = f"Stop and show the user how much {how_much}."
        if _asymmetric_multi_gpu_drift(raw_by_gpu, raw_drift_val):
            then += _MULTI_GPU_DRIFT_HINT
        return summary, [problem], then
    beyond = [
        gpu
        for gpu, raw_row in raw_by_gpu.items()
        if all(raw_row["against_each_run_exceeds"])
    ]
    if not beyond:
        if raw_by_gpu[worst_gpu]["near_limit"]:
            comparison = f"is close to the ±{LIMIT_PCT:g}% limit"
            if abs(raw_by_gpu[worst_gpu]["overhead_pct"]) > LIMIT_PCT:
                comparison = (
                    f"exceeds ±{LIMIT_PCT:g}% against the pooled median. The check passes "
                    f"because at least one original run is within the limit "
                    f"({', '.join(f'{v:+.2f}%' for v in worst['against_each_run_pct'])})"
                )
            summary["near_limit_warning"] = (
                f"overhead ({worst['overhead_pct']:+.2f}%) {comparison} "
                f"(instrumented run drift {inst_drift['inst_drift_pct']:+.2f}%); "
                "consider verifying stability or splitting into multi-pass profiling"
            )
        return summary, [], ""
    worst_beyond_gpu = max(beyond, key=lambda g: abs(raw_by_gpu[g]["overhead_pct"]))
    raw_worst_val = raw_by_gpu[worst_beyond_gpu]["overhead_pct"]
    longer = "longer" if raw_worst_val > 0 else "shorter"
    overhead_text = _format_over_limit(raw_worst_val, LIMIT_PCT, signed=False)
    ctas = _ctas(evidence.records)
    problem = _problem(
        Check.OVERHEAD,
        f"{'the kernel' if basis == 'kernel' else 'calls'} of the instrumented build took "
        f"{overhead_text} {longer} than the original's; the limit is "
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
        "proportional to how often it records. Do not collapse inner-loop probes into a coarse "
        "outer-loop shell: keep the inner-loop probes on the core warps, trim secondary or "
        "low-information probes (or omit `slot` where not needed), or split the instrumentation "
        "into multiple focused passes (multi-pass profiling) on the same workload to keep each "
        "pass within the overhead limit. Part of the overhead is a fixed cost per CTA for "
        "opening and closing its records, which no choice of probes removes: a kernel of many "
        "short CTAs pays more of it."
    )
    return summary, [problem], then


_MULTI_GPU_DRIFT_HINT = (
    " Some GPUs were stable while others drifted in the same direction, which is typical of "
    "multi-process launch skew: add a cross-rank synchronization barrier (for example, a "
    "process-group barrier such as `dist.barrier()`) before calling `wp.run` in `run_once.py`, "
    "and check for background host load."
)


def _asymmetric_multi_gpu_drift(
    by_gpu: Mapping[str, Mapping[str, Any]], worst_drift: Fraction | float
) -> bool:
    """True when multi-GPU original drift shows at least one stable GPU, at least one
    out-of-limit GPU, and every non-stable GPU drifted in the same direction as the worst GPU."""
    if len(by_gpu) <= 1:
        return False
    stable_limit = Fraction(str(DRIFT_LIMIT_PCT)) / 2
    drifts = [row["orig_drift_pct"] for row in by_gpu.values()]
    has_stable = any(abs(d) <= stable_limit for d in drifts)
    has_out_of_limit = any(
        bool(row["orig_drift_exceeds"])
        if "orig_drift_exceeds" in row
        else abs(row["orig_drift_pct"]) > DRIFT_LIMIT_PCT
        for row in by_gpu.values()
    )
    non_stable = [d for d in drifts if abs(d) > stable_limit]
    return bool(
        has_stable
        and has_out_of_limit
        and non_stable
        and all((d > 0) == (worst_drift > 0) for d in non_stable)
    )


def _inst_drift_warning(
    by_gpu: Mapping[str, Mapping[str, Any]], raw_by_gpu: Mapping[str, Mapping[str, Any]]
) -> str | None:
    """The instrumented build's own two timed runs (3 and 4) differing by more than the drift
    bound: which GPUs, by how much, and that the timing needs repeating. One notice for every
    affected GPU, and no verdict: the gates above decide on the pooled median either way."""
    unstable = [gpu for gpu in sorted(raw_by_gpu) if raw_by_gpu[gpu]["inst_drift_exceeds"]]
    if not unstable:
        return None
    affected = []
    for gpu in unstable:
        shown = by_gpu[gpu]["inst_drift_pct"]
        text = (
            f"{shown:+.2f}%"
            if abs(shown) > DRIFT_LIMIT_PCT
            else _format_over_limit(raw_by_gpu[gpu]["inst_drift_pct"], DRIFT_LIMIT_PCT, signed=True)
        )
        affected.append(f"GPU {gpu} {text}")
    return (
        f"the instrumented build's own two timed runs (3 and 4) differ by more than "
        f"±{DRIFT_LIMIT_PCT:g}% ({', '.join(affected)}): the probes' cost is measured against "
        "an unstable instrumented median, so re-measure those two runs before trusting this "
        "overhead"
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


def _compare(
    evidence: Evidence, basis: str
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Per GPU: rounded display stats and exact rational values for strict threshold gating.

    Kernel-basis medians are computed directly on raw integer `ns` as exact integers or
    half-integers (`Fraction`) without float division; call-basis values use decimal `Fraction`.
    """
    by_gpu: dict[str, dict[str, Any]] = {}
    raw_by_gpu: dict[str, dict[str, Any]] = {}
    us_scale = Fraction(1000) if basis == "kernel" else Fraction(1)
    for gpu in sorted(evidence.original[0]):
        orig = [_exact_values(run[gpu], evidence.warmup, basis) for run in evidence.original]
        inst = [_exact_values(run[gpu], evidence.warmup, basis) for run in evidence.instrumented]
        orig_meds = [_exact_median(o) for o in orig]
        inst_meds = [_exact_median(i) for i in inst]
        orig_med = _exact_median([v for o in orig for v in o])
        inst_med = _exact_median([v for i in inst for v in i])
        raw_overhead = _exact_pct(inst_med, orig_med)
        raw_orig_drift = _exact_pct(orig_meds[1], orig_meds[0])
        raw_inst_drift = _exact_pct(inst_meds[1], inst_meds[0])
        raw_against = [_exact_pct(inst_med, m) for m in orig_meds]
        raw_by_gpu[gpu] = {
            "overhead_pct": raw_overhead,
            "orig_drift_pct": raw_orig_drift,
            "inst_drift_pct": raw_inst_drift,
            "against_each_run_pct": raw_against,
            "zero_orig": orig_med <= 0 or any(m <= 0 for m in orig_meds),
            "orig_drift_exceeds": _exceeds_pct_limit(orig_meds[1], orig_meds[0], DRIFT_LIMIT_PCT),
            "inst_drift_exceeds": _exceeds_pct_limit(inst_meds[1], inst_meds[0], DRIFT_LIMIT_PCT),
            "against_each_run_exceeds": [
                _exceeds_pct_limit(inst_med, m, LIMIT_PCT) for m in orig_meds
            ],
            "near_limit": _at_least_pct_limit(inst_med, orig_med, NEAR_LIMIT_PCT),
        }
        by_gpu[gpu] = {
            "orig_median_us": round(float(orig_med / us_scale), 1),
            "inst_median_us": round(float(inst_med / us_scale), 1),
            "orig_medians_us": [float(m / us_scale) for m in orig_meds],
            "inst_medians_us": [float(m / us_scale) for m in inst_meds],
            "overhead_pct": round(float(raw_overhead), 2),
            "orig_drift_pct": round(float(raw_orig_drift), 2),
            "inst_drift_pct": round(float(raw_inst_drift), 2),
            "against_each_run_pct": [round(float(val), 2) for val in raw_against],
        }
    return by_gpu, raw_by_gpu


def _exact_values(process: Process, warmup: int, basis: str) -> list[Fraction]:
    """Timed durations as exact rationals (integer ns on kernel basis, decimal us on call basis)."""
    if basis == "kernel":
        raw = process.kernel_ns
        vals = raw.tolist() if hasattr(raw, "tolist") else raw
        return [
            Fraction(int(v))
            if isinstance(v, (int, np.integer)) and not isinstance(v, bool)
            else Fraction(str(float(v)))
            for v in vals
        ]
    return [Fraction(str(float(v))) for v in process.result["call_us"][warmup:]]


def _exact_median(values: Sequence[Fraction]) -> Fraction:
    """Exact median as a Fraction (exact integer or half-integer for integer inputs)."""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _exact_pct(after: Fraction, before: Fraction) -> Fraction:
    if before <= 0:
        return Fraction(0)
    return (after - before) * 100 / before


def _exceeds_pct_limit(after: Fraction, before: Fraction, limit_pct: float) -> bool:
    """Exact rational cross-multiply check for `|after - before| / before * 100 > limit_pct`."""
    if before <= 0:
        return False
    return abs(after - before) * 100 > Fraction(str(limit_pct)) * before


def _at_least_pct_limit(after: Fraction, before: Fraction, limit_pct: float) -> bool:
    """Exact rational cross-multiply check for `|after - before| / before * 100 >= limit_pct`."""
    if before <= 0:
        return False
    return abs(after - before) * 100 >= Fraction(str(limit_pct)) * before


def _format_over_limit(raw_val: Fraction | float, limit: float, *, signed: bool) -> str:
    """Format an over-limit percentage without rounding back down to `limit`."""
    fval = float(raw_val)
    mag = abs(fval)
    val = fval if signed else mag
    sign = "+" if signed else ""
    for digits in (1, 3, 4, 6):
        if round(mag, digits) > limit:
            return f"{val:{sign}.{digits}f}%"
    if signed:
        return f"> +{limit:g}%" if raw_val >= 0 else f"< -{limit:g}%"
    return f">{limit:g}%"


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
