"""The output check (UI 1.6)."""

import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.checks._common import (
    Evidence,
    Process,
    _absent,
    _blocking,
    _Found,
    _problem,
)
from weaveprof.formats.run import Tolerance
from weaveprof.formats.vocab import Action, Check


@_blocking
def output(evidence: Evidence) -> _Found:
    """Instrumented outputs equal the original's, bit for bit or within the declared tolerance.

    Tells "the call is stateful" apart from "the kernel is not deterministic"
    (UI 1.6): the original runs twice and saves two calls each time. Only when
    both runs agree call for call, the two calls differ, and the instrumented
    build's two calls (where it saved them) agree with the original's, is it
    the call: an output that jumps between two values at random rarely lines
    up three times.
    """
    tolerance = evidence.tolerance
    mode = {"mode": "tolerance" if tolerance else "bitwise"}
    problems = _absent(evidence, Check.OUTPUT) + _too_few(evidence)
    if not evidence.original[0] and not problems:
        problems.append(
            _problem(
                Check.OUTPUT,
                "no GPU processes recorded outputs in any run",
                Action.NONE,
                "user",
                measured={"gpus": []},
            )
        )
    non_finite_tol = tolerance is not None and not (
        math.isfinite(tolerance.rtol) and math.isfinite(tolerance.atol)
    )
    if non_finite_tol:
        problems.append(
            _problem(
                Check.OUTPUT,
                "declared tolerance must have finite non-negative rtol and atol",
                Action.DECLARE_TOLERANCE,
                "user",
                where="run.json:/tolerance",
                measured=_tolerance_summary(tolerance),
            )
        )
    if problems:
        unknown: dict[str, Any] = {
            "orig_repeat_identical": None,
            "orig_rerun_identical": None,
        }
        if tolerance is not None:
            unknown["orig_repeat_within_tolerance"] = None
            unknown["orig_rerun_within_tolerance"] = None
            unknown["tolerance"] = _tolerance_summary(tolerance)
        unknown["orig_vs_orig"] = None
        unknown["inst_vs_orig"] = None
        then = (
            "Stop and show the user the problems marked who: user. Set finite non-negative "
            "values for `rtol` and `atol` in run.json:/tolerance."
            if non_finite_tol and len(problems) == 1
            else _ENDED_EARLY
        )
        return mode | unknown, problems, then
    repeat_identical = rerun_identical = True
    repeat_within_tol = rerun_within_tol = True
    orig_stats = _Stats()
    inst_stats = _Stats()
    first, second = evidence.original
    for gpu in sorted(first):
        a, b = _saved(first[gpu]), _saved(second[gpu])
        inst_saved_runs = [_saved(run[gpu]) for run in evidence.instrumented]
        a_calls, b_calls = sorted(a), sorted(b)
        if a_calls != b_calls:
            problems.append(
                _problem(
                    Check.OUTPUT,
                    f"original runs 1 and 5 saved different calls on GPU {gpu}: "
                    f"{a_calls} vs {b_calls}",
                    Action.NONE,
                    "user",
                    measured={"gpu": gpu, "run1_calls": a_calls, "run5_calls": b_calls},
                )
            )
            rerun_identical = False
            rerun_within_tol = False
            continue
        r3_calls = sorted(inst_saved_runs[0])
        if r3_calls != a_calls:
            problems.append(
                _problem(
                    Check.OUTPUT,
                    f"instrumented run 3 saved calls {r3_calls} on GPU {gpu}, expected {a_calls}",
                    Action.NONE,
                    "user",
                    measured={
                        "gpu": gpu,
                        "run": 3,
                        "expected_calls": a_calls,
                        "actual_calls": r3_calls,
                        "missing_calls": sorted(set(a_calls) - set(r3_calls)),
                        "extra_calls": sorted(set(r3_calls) - set(a_calls)),
                    },
                )
            )
        for run_number, saved in enumerate(inst_saved_runs[1:], start=4):
            extra_calls = sorted(set(saved) - set(a_calls))
            if extra_calls:
                problems.append(
                    _problem(
                        Check.OUTPUT,
                        f"instrumented run {run_number} saved unexpected calls {extra_calls} "
                        f"on GPU {gpu} not in original calls {a_calls}",
                        Action.NONE,
                        "user",
                        measured={
                            "gpu": gpu,
                            "run": run_number,
                            "expected_calls": a_calls,
                            "actual_calls": sorted(saved),
                            "extra_calls": extra_calls,
                        },
                    )
                )
        early, late = a_calls[0], a_calls[1]
        key_problems, keys_repeat_ok, keys_rerun_ok = _validate_gpu_keys(
            gpu, a, b, a_calls, inst_saved_runs
        )
        problems.extend(key_problems)
        if not keys_repeat_ok:
            repeat_identical = False
            repeat_within_tol = False
        if not keys_rerun_ok:
            rerun_identical = False
            rerun_within_tol = False

        common_names = [
            name for name in a[early] if all(name in a[c] and name in b[c] for c in a_calls)
        ]
        for name in common_names:
            a_arrs = {c: _load(a[c][name]) for c in a_calls}
            b_arrs = {c: _load(b[c][name]) for c in a_calls}
            a1, b1 = a_arrs[early], b_arrs[early]
            across_bw = [
                (a_arrs[c], b_arrs[c], _difference(a_arrs[c], b_arrs[c], None)) for c in a_calls
            ]
            within_bw = [
                (c, a1, a_arrs[c], _difference(a1, a_arrs[c], None)) for c in a_calls[1:]
            ] + [(c, b1, b_arrs[c], _difference(b1, b_arrs[c], None)) for c in a_calls[1:]]
            orig_item_stats = _Stats()
            for ref, _, diff in across_bw:
                orig_item_stats.record(ref, diff, gpu, name)
                orig_stats.record(ref, diff, gpu, name)
            for _, ref, _, diff in within_bw:
                orig_item_stats.record(ref, diff, gpu, name)
                orig_stats.record(ref, diff, gpu, name)
            rerun_identical = rerun_identical and all(diff is None for _, _, diff in across_bw)
            repeat_identical = repeat_identical and all(
                diff is None for _, _, _, diff in within_bw
            )
            if tolerance is None:
                across = next((diff for _, _, diff in across_bw if diff is not None), None)
                within_hit = next(
                    ((c, diff) for c, _, _, diff in within_bw if diff is not None), None
                )
            else:
                across = next(
                    (
                        d_tol
                        for ref, cand, d_bw in across_bw
                        if d_bw is not None
                        and (d_tol := _difference(ref, cand, tolerance)) is not None
                    ),
                    None,
                )
                within_hit = next(
                    (
                        (c, d_tol)
                        for c, ref, cand, d_bw in within_bw
                        if d_bw is not None
                        and (d_tol := _difference(ref, cand, tolerance)) is not None
                    ),
                    None,
                )
                rerun_within_tol = rerun_within_tol and across is None
                repeat_within_tol = repeat_within_tol and within_hit is None
            within = within_hit[1] if within_hit is not None else None
            diff_call = within_hit[0] if within_hit is not None else late

            inst_problem_found: tuple[int, dict[str, Any]] | None = None
            for saved in inst_saved_runs:
                for call in sorted(saved):
                    if name not in saved[call]:
                        continue
                    inst_arr = _load(saved[call][name])
                    stats_ref = a_arrs.get(call, a1)
                    stats_bw = _difference(stats_ref, inst_arr, None)
                    inst_stats.record(stats_ref, stats_bw, gpu, name)
                    if not (across or within) and inst_problem_found is None:
                        same_call_diff = (
                            None
                            if stats_bw is None
                            else (
                                stats_bw
                                if tolerance is None
                                else _difference(stats_ref, inst_arr, tolerance)
                            )
                        )
                        first_call_diff = (
                            None
                            if same_call_diff is not None or stats_ref is a1
                            else _difference(a1, inst_arr, tolerance)
                        )
                        found = same_call_diff or first_call_diff
                        if found is not None:
                            inst_problem_found = (call, found)

            measured = {"gpu": gpu, "output": name}
            again = _instrumented_agrees(
                evidence, gpu, name, *((c, a_arrs[c]) for c in a_calls)
            )
            if within and not across and again:
                problems.append(
                    _problem(
                        Check.OUTPUT,
                        f"output {name!r} differs between calls {early} and {diff_call} of one "
                        "run, while the two runs of the original agree call for call",
                        Action.MAKE_CALL_REPEATABLE,
                        "agent",
                        where="run_once.py",
                        why="`call` changes something it reads, so each call starts from what the "
                        "one before left (UI 1.2 rule 1)",
                        measured={**measured, "calls": [early, diff_call], **within},
                    )
                )
            elif across or within:
                beyond = " beyond the declared tolerance" if tolerance else ""
                problems.append(
                    _problem(
                        Check.OUTPUT,
                        f"the original kernel's output {name!r} differs{beyond} between runs "
                        "given the same input, or holds memory the kernel never writes "
                        "(allocated with `empty`)",
                        Action.DECLARE_TOLERANCE,
                        "user",
                        where="run.json:/tolerance",
                        measured={**measured, **(across or within)},
                    )
                )
            elif inst_problem_found is not None:
                problem_measured: dict[str, Any] = {
                    **measured,
                    "call": inst_problem_found[0],
                    **inst_problem_found[1],
                }
                if tolerance is not None and orig_item_stats.has_diff:
                    problem_measured["orig_vs_orig_bitwise"] = orig_item_stats.to_dict(
                        include_location=False
                    )
                problems.append(
                    _problem(
                        Check.OUTPUT,
                        f"the instrumented build's output {name!r} differs from the "
                        "original's, which agrees with itself",
                        Action.NONE,
                        "user",
                        measured=problem_measured,
                    )
                )
    summary: dict[str, Any] = {
        **mode,
        "orig_repeat_identical": repeat_identical,
        "orig_rerun_identical": rerun_identical,
    }
    if tolerance is not None:
        summary["orig_repeat_within_tolerance"] = repeat_within_tol
        summary["orig_rerun_within_tolerance"] = rerun_within_tol
        summary["tolerance"] = _tolerance_summary(tolerance)
    summary["orig_vs_orig"] = orig_stats.to_dict()
    summary["inst_vs_orig"] = inst_stats.to_dict()
    if any(p.who == "user" for p in problems):
        then = (
            "Stop and show the user the problems marked who: user. The probes do not change "
            "a kernel's results by design: do not change the kernel, and do not set or loosen "
            "a tolerance yourself."
        )
    else:
        then = "Make `call` in run_once.py restore what it changes, then call again."
    return summary, problems, then


_ENDED_EARLY = "A run ended early or lost a GPU: read that run's run.log before calling again."


def _validate_gpu_keys(
    gpu: str,
    orig_first: dict[int, dict[str, "_Saved"]],
    orig_second: dict[int, dict[str, "_Saved"]],
    orig_calls: list[int],
    inst_saved_runs: list[dict[int, dict[str, "_Saved"]]],
) -> tuple[list, bool, bool]:
    """Check that all saved calls on `gpu` have non-empty, matching output key sets."""
    found = []
    repeat_ok = rerun_ok = True
    early = orig_calls[0]
    expected = set(orig_first[early])
    if not expected:
        found.append(
            _problem(
                Check.OUTPUT,
                f"run 1 call {early} saved no outputs on GPU {gpu}",
                Action.NONE,
                "user",
                measured={"gpu": gpu, "run": 1, "call": early, "outputs": []},
            )
        )
        repeat_ok = False
        rerun_ok = False

    def _check_call(run_number: int, call: int, keys: set[str], label: str) -> bool:
        if keys == expected:
            return True
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        found.append(
            _problem(
                Check.OUTPUT,
                f"{label} run {run_number} call {call} saved different output keys than "
                f"original run 1 call {early}",
                Action.NONE,
                "user",
                measured={
                    "gpu": gpu,
                    "run": run_number,
                    "call": call,
                    "expected": sorted(expected),
                    "actual": sorted(keys),
                    "missing": missing,
                    "extra": extra,
                },
            )
        )
        return False

    for call in orig_calls[1:]:
        if not _check_call(1, call, set(orig_first[call]), "original"):
            repeat_ok = False
    for call in orig_calls:
        keys = set(orig_second[call])
        if not _check_call(5, call, keys, "original"):
            rerun_ok = False
        if call != early and keys != set(orig_second[early]):
            repeat_ok = False
    for idx, saved in enumerate(inst_saved_runs):
        run_number = 3 + idx
        for call in sorted(saved):
            _check_call(run_number, call, set(saved[call]), "instrumented")
    return found, repeat_ok, rerun_ok


def _too_few(evidence: Evidence) -> list:
    """Runs that should have saved two calls' outputs and saved fewer."""
    found = []
    first, second = evidence.original
    for number, run in ((1, first), (3, evidence.instrumented[0]), (5, second)):
        for gpu, process in sorted(run.items()):
            calls = sorted(_saved(process))
            if len(calls) < 2:
                found.append(
                    _problem(
                        Check.OUTPUT,
                        f"run {number} saved the outputs of calls {calls} only, not of two calls",
                        Action.NONE,
                        "user",
                        measured={"gpu": gpu, "run": number, "calls": calls},
                    )
                )
    return found


def _tolerance_summary(tolerance: Tolerance) -> dict[str, int | float | str]:
    return {"rtol": _number(tolerance.rtol), "atol": _number(tolerance.atol)}


def _instrumented_agrees(evidence: Evidence, gpu: str, name: str, *calls) -> bool:
    """Whether every instrumented run agrees with the original's outputs for `name` on every
    call that the run saved: what a stateful call does. True when none saved any."""
    for run in evidence.instrumented:
        saved = _saved(run[gpu])
        for call, original in calls:
            if call not in saved:
                continue
            if name not in saved[call]:
                return False
            if _difference(original, _load(saved[call][name]), evidence.tolerance):
                return False
    return True


@dataclass(frozen=True)
class _Saved:
    path: Path
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class _Array:
    raw: bytes
    dtype: str
    shape: tuple[int, ...]


@dataclass
class _Stats:
    """Compact bitwise error summary aggregated across compared output pairs."""

    max_abs_diff: int | float = 0.0
    max_rel_diff: float = 0.0
    elements_differing: int = 0
    total: int = 0
    has_numeric: bool = False
    max_abs_at: tuple[str, str] | None = None
    max_rel_at: tuple[str, str] | None = None
    bytes_elements_differing: int = 0
    bytes_total: int = 0
    bytes_outputs_differing: list[dict[str, str]] = field(default_factory=list)
    shape_or_dtype_mismatches: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_diff(self) -> bool:
        return (
            self.elements_differing > 0
            or self.bytes_elements_differing > 0
            or bool(self.shape_or_dtype_mismatches)
        )

    def record(self, ref: _Array, diff: dict[str, Any] | None, gpu: str, output: str) -> None:
        if diff is not None and "dtype" in diff and "shape" in diff:
            entry = {
                "gpu": gpu,
                "output": output,
                "dtype": diff["dtype"],
                "shape": diff["shape"],
            }
            if entry not in self.shape_or_dtype_mismatches:
                self.shape_or_dtype_mismatches.append(entry)
            return
        n = math.prod(ref.shape)
        is_bytes = (diff is not None and diff.get("compared") == "bytes") or (
            diff is None and not _is_numeric_dtype(ref.dtype)
        )
        if is_bytes:
            self.bytes_total += n
            if diff is not None:
                self.bytes_elements_differing += int(diff["elements_differing"])
                loc = {"gpu": gpu, "output": output}
                if loc not in self.bytes_outputs_differing:
                    self.bytes_outputs_differing.append(loc)
            return
        self.has_numeric = True
        self.total += n
        if diff is None:
            return
        self.elements_differing += int(diff["elements_differing"])
        raw_abs = diff["max_abs_diff"]
        abs_val: int | float = (
            raw_abs
            if isinstance(raw_abs, int) and not isinstance(raw_abs, bool)
            else float(raw_abs)
        )
        rel_val = float(diff["max_rel_diff"])
        if _larger(abs_val, self.max_abs_diff):
            self.max_abs_diff = abs_val
            self.max_abs_at = (gpu, output)
        if _larger(rel_val, self.max_rel_diff):
            self.max_rel_diff = rel_val
            self.max_rel_at = (gpu, output)

    def to_dict(self, *, include_location: bool = True) -> dict[str, Any]:
        bytes_only = self.total == 0 and self.bytes_total > 0
        show_numeric = self.has_numeric and not bytes_only
        out: dict[str, Any] = {
            "max_abs_diff": _number(self.max_abs_diff) if show_numeric else None,
            "max_rel_diff": _number(self.max_rel_diff) if show_numeric else None,
            "elements_differing": self.elements_differing,
            "of": self.total,
        }
        if include_location:
            if self.max_abs_at is not None and _is_nonzero(self.max_abs_diff):
                out["max_abs_gpu"], out["max_abs_output"] = self.max_abs_at
            if self.max_rel_at is not None and _is_nonzero(self.max_rel_diff):
                out["max_rel_gpu"], out["max_rel_output"] = self.max_rel_at
        if self.bytes_total > 0:
            out["bytes_elements_differing"] = self.bytes_elements_differing
            out["bytes_of"] = self.bytes_total
            if self.bytes_outputs_differing and include_location:
                out["bytes_outputs_differing"] = list(self.bytes_outputs_differing)
            if bytes_only and not self.shape_or_dtype_mismatches:
                out["compared"] = "bytes"
        if self.shape_or_dtype_mismatches:
            out["shape_or_dtype_mismatches"] = list(self.shape_or_dtype_mismatches)
        return out


def _larger(candidate: int | float, current: int | float) -> bool:
    c_nan = isinstance(candidate, float) and math.isnan(candidate)
    cur_nan = isinstance(current, float) and math.isnan(current)
    if c_nan:
        return not cur_nan
    if cur_nan:
        return False
    return candidate > current


def _is_nonzero(value: int | float) -> bool:
    if isinstance(value, int) and not isinstance(value, bool):
        return value != 0
    return value > 0.0 or math.isnan(value)


def _saved(process: Process) -> dict[int, dict[str, _Saved]]:
    """The outputs one process saved: call number -> output name -> where it is."""
    return {
        int(call): {
            name: _Saved(process.directory / entry["file"], entry["dtype"], tuple(entry["shape"]))
            for name, entry in outputs.items()
        }
        for call, outputs in process.result.get("outputs", {}).items()
    }


def _load(saved: _Saved) -> _Array:
    return _Array(saved.path.read_bytes(), saved.dtype, saved.shape)


# Element types as the helper writes them (torch's names, or an array interface's
# typestr) that numpy reads directly.
_TORCH = {
    "torch.float64": "<f8",
    "torch.float32": "<f4",
    "torch.float16": "<f2",
    "torch.int64": "<i8",
    "torch.int32": "<i4",
    "torch.int16": "<i2",
    "torch.int8": "|i1",
    "torch.uint64": "<u8",
    "torch.uint32": "<u4",
    "torch.uint16": "<u2",
    "torch.uint8": "|u1",
    "torch.bool": "|b1",
}


def _dtype_of(dtype: str) -> np.dtype | None:
    if dtype == "torch.bfloat16":
        return None
    try:
        kind = np.dtype(_TORCH.get(dtype, dtype))
    except TypeError:
        return None
    return kind if kind.kind in "fiub" else None


def _is_numeric_dtype(dtype: str) -> bool:
    return dtype == "torch.bfloat16" or _dtype_of(dtype) is not None


def _values(array: _Array) -> np.ndarray | None:
    """The elements as float64, or None for a type numpy cannot read (fp8, complex)."""
    if array.dtype == "torch.bfloat16":  # the top half of a float32
        return (np.frombuffer(array.raw, "<u2").astype(np.uint32) << 16).view("<f4").astype(float)
    kind = _dtype_of(array.dtype)
    return np.frombuffer(array.raw, kind).astype(float) if kind is not None else None


def _int64_difference(
    a: _Array,
    b: _Array,
    kind: np.dtype,
    same: np.ndarray,
    tolerance: Tolerance | None,
) -> dict[str, Any] | None:
    """Exact comparison for 64-bit integer arrays without float64 precision loss."""
    raw_a = np.frombuffer(a.raw, kind)
    raw_b = np.frombuffer(b.raw, kind)
    if kind.kind == "u":
        ua = np.asarray(raw_a, dtype=np.uint64)
        ub = np.asarray(raw_b, dtype=np.uint64)
        exact_diff = np.where(ua >= ub, ua - ub, ub - ua)
        abs_a = ua
    else:
        ia = np.asarray(raw_a, dtype=np.int64)
        ib = np.asarray(raw_b, dtype=np.int64)
        sign_bit = np.uint64(1 << 63)
        ua = ia.view(np.uint64) ^ sign_bit
        ub = ib.view(np.uint64) ^ sign_bit
        exact_diff = np.where(ua >= ub, ua - ub, ub - ua)
        with np.errstate(over="ignore"):
            abs_a = np.where(ia >= 0, ia.astype(np.uint64), np.uint64(0) - ia.view(np.uint64))

    if tolerance is not None and (tolerance.atol > 0.0 or tolerance.rtol > 0.0):
        atol, rtol = tolerance.atol, tolerance.rtol
        if math.isinf(atol):
            return None
        diff_f = exact_diff.astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            rhs_f = atol + rtol * abs_a.astype(np.float64)
        margin = 1e-12
        finite_rhs = np.isfinite(rhs_f)
        def_near = (~same) & finite_rhs & (diff_f < rhs_f * (1.0 - margin) - margin)
        def_far = (~same) & finite_rhs & (diff_f > rhs_f * (1.0 + margin) + margin)
        same = same | def_near
        uncertain = np.flatnonzero((~same) & (~def_far))
        if len(uncertain):
            f_atol = Fraction(atol)
            rtol_inf = math.isinf(rtol)
            f_rtol = None if rtol_inf else Fraction(rtol)
            for idx in uncertain.tolist():
                d_val = int(exact_diff[idx])
                r_val = int(abs_a[idx])
                if rtol_inf:
                    if r_val > 0 or Fraction(d_val) <= f_atol:
                        same[idx] = True
                elif Fraction(d_val) <= f_atol + f_rtol * r_val:
                    same[idx] = True
    if same.all():
        return None
    differ = ~same
    n = math.prod(a.shape)
    masked_diff = np.where(differ, exact_diff, np.uint64(0))
    at = int(np.argmax(masked_diff))
    nonzero_ref = differ & (abs_a != 0)
    if nonzero_ref.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            relative = np.where(
                nonzero_ref,
                exact_diff.astype(np.float64) / abs_a.astype(np.float64),
                -1.0,
            )
        max_float = float(relative.max())
        candidates = np.flatnonzero(nonzero_ref & (relative >= max_float * (1.0 - 1e-12)))
        best_idx = int(candidates[0])
        best_num = int(exact_diff[best_idx])
        best_den = int(abs_a[best_idx])
        for idx in candidates[1:].tolist():
            cand_num = int(exact_diff[idx])
            cand_den = int(abs_a[idx])
            if cand_num * best_den > best_num * cand_den:
                best_idx = idx
                best_num = cand_num
                best_den = cand_den
        rel_at = best_idx
        max_rel = float(best_num / best_den)
    else:
        rel_at = int(np.argmax(differ))
        max_rel = 0.0
    return {
        "elements_differing": int(differ.sum()),
        "of": n,
        "max_abs_diff": int(exact_diff[at]),
        "max_rel_diff": _number(max_rel),
        "at": _index(at, a.shape),
        "values": [int(raw_a[at]), int(raw_b[at])],
        "max_rel_at": _index(rel_at, a.shape),
        "max_rel_values": [int(raw_a[rel_at]), int(raw_b[rel_at])],
    }


def _float_near(x: np.ndarray, y: np.ndarray, tolerance: Tolerance) -> np.ndarray:
    """Overflow-safe `|x - y| <= atol + rtol * |x|` on finite elements."""
    both_finite = np.isfinite(x) & np.isfinite(y)
    atol, rtol = tolerance.atol, tolerance.rtol
    if math.isinf(atol):
        return both_finite
    if math.isinf(rtol):
        return both_finite & ((x != 0) | (np.abs(y) <= atol))
    with np.errstate(invalid="ignore", over="ignore"):
        raw_gap = np.abs(x - y)
        rhs = atol + rtol * np.abs(x)
        direct = both_finite & np.isfinite(raw_gap) & np.isfinite(rhs) & (raw_gap <= rhs)
        need_scale = both_finite & (~np.isfinite(raw_gap) | ~np.isfinite(rhs))
        if not need_scale.any():
            return direct
        scale = np.where(need_scale, np.maximum(np.maximum(np.abs(x), np.abs(y)), 1.0), 1.0)
        scaled_gap = np.abs(x / scale - y / scale)
        scaled_rhs = (atol / scale) + rtol * np.abs(x / scale)
        return direct | (need_scale & (scaled_gap <= scaled_rhs))


def _difference(a: _Array, b: _Array, tolerance: Tolerance | None) -> dict[str, Any] | None:
    """None when equal: bit for bit, or within the tolerance. Otherwise where and by how much.

    `a` is the reference output and `b` is the output being checked against it, so both the
    relative tolerance bound and the reported relative difference scale by `|a|`.
    """
    if (a.dtype, a.shape) != (b.dtype, b.shape) or len(a.raw) != len(b.raw):
        return {"dtype": [a.dtype, b.dtype], "shape": [list(a.shape), list(b.shape)]}
    if a.raw == b.raw:
        return None
    n = math.prod(a.shape)
    same = (
        np.frombuffer(a.raw, np.uint8).reshape(n, -1)
        == np.frombuffer(b.raw, np.uint8).reshape(n, -1)
    ).all(axis=1)
    kind = _dtype_of(a.dtype)
    if kind is not None and kind.kind in "iu" and kind.itemsize >= 8:
        return _int64_difference(a, b, kind, same, tolerance)
    x, y = _values(a), _values(b)
    if tolerance and x is not None and y is not None:
        same |= _float_near(x, y, tolerance) | (np.isnan(x) & np.isnan(y))
    if same.all():
        return None
    differ = ~same
    found: dict[str, Any] = {"elements_differing": int(differ.sum()), "of": n}
    if (
        x is None or y is None
    ):  # a type numpy cannot read: compared bit for bit, any tolerance aside
        at = int(np.argmax(differ))
        return {**found, "first_at": _index(at, a.shape), "compared": "bytes"}
    both_finite = np.isfinite(x) & np.isfinite(y)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        raw_gap = np.abs(x - y)
        gap = np.where(differ, np.where(both_finite, raw_gap, np.inf), 0.0)
        gap = np.nan_to_num(gap, nan=np.inf, posinf=np.inf, neginf=np.inf)
        scale_rel = np.where(both_finite & (x != 0), np.maximum(np.abs(x), np.abs(y)), 1.0)
        scaled_rel = np.abs(x / scale_rel - y / scale_rel) / np.abs(x / scale_rel)
        direct_rel = np.where(x != 0, raw_gap / np.abs(x), 0.0)
        finite_rel = np.where(x == 0, 0.0, np.where(np.isfinite(raw_gap), direct_rel, scaled_rel))
        relative = np.where(differ, np.where(both_finite, finite_rel, np.inf), 0.0)
        relative = np.nan_to_num(relative, nan=np.inf, posinf=np.inf, neginf=np.inf)
    at = int(np.argmax(np.where(differ, gap, -1.0)))
    rel_at = int(np.argmax(np.where(differ, relative, -1.0)))
    return {
        **found,
        "max_abs_diff": _number(gap[at]),
        "max_rel_diff": _number(relative[rel_at]),
        "at": _index(at, a.shape),
        "values": [_number(x[at]), _number(y[at])],
        "max_rel_at": _index(rel_at, a.shape),
        "max_rel_values": [_number(x[rel_at]), _number(y[rel_at])],
    }


def _index(flat: int, shape: tuple[int, ...]) -> list[int]:
    return [int(i) for i in np.unravel_index(flat, shape)] if shape else []


def _number(value: int | float) -> int | float | str:
    """An int or float JSON can hold: inf and nan as text, exact ints preserved."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    value = float(value)
    return value if math.isfinite(value) else str(value)
