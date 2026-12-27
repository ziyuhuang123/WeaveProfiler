"""The output check (UI 1.6).

The array plumbing lives in `_output_arrays` and the comparison arithmetic in
`_output_compare`; this module keeps the gate, its problems, and the stateful-call
agreement check, and re-exports every name the two siblings own.
"""

import math
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from weaveprof.engine.checks._common import (
    CheckResult,
    Evidence,
    Process,
    Run,
    _absent,
    _blocking,
    _Found,
    _problem,
)
from weaveprof.engine.checks._output_arrays import _TORCH as _TORCH

# Re-exported so every existing `module.<name>` reference keeps working.
from weaveprof.engine.checks._output_arrays import _Array as _Array
from weaveprof.engine.checks._output_arrays import _dtype_of as _dtype_of
from weaveprof.engine.checks._output_arrays import _index as _index
from weaveprof.engine.checks._output_arrays import _is_nonzero as _is_nonzero
from weaveprof.engine.checks._output_arrays import _is_numeric_dtype as _is_numeric_dtype
from weaveprof.engine.checks._output_arrays import _larger as _larger
from weaveprof.engine.checks._output_arrays import _load as _load
from weaveprof.engine.checks._output_arrays import _load_once as _load_once
from weaveprof.engine.checks._output_arrays import _number as _number
from weaveprof.engine.checks._output_arrays import _Saved as _Saved
from weaveprof.engine.checks._output_arrays import _saved as _saved
from weaveprof.engine.checks._output_arrays import _Stats as _Stats
from weaveprof.engine.checks._output_arrays import _storage_itemsize as _storage_itemsize
from weaveprof.engine.checks._output_arrays import _values as _values
from weaveprof.engine.checks._output_compare import _degenerate_kind as _degenerate_kind
from weaveprof.engine.checks._output_compare import _difference as _difference
from weaveprof.engine.checks._output_compare import _float_near as _float_near
from weaveprof.engine.checks._output_compare import _int64_difference as _int64_difference
from weaveprof.engine.checks._output_compare import _size_mismatch as _size_mismatch
from weaveprof.engine.formats.run import Tolerance
from weaveprof.engine.formats.vocab import Action, Check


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
    return _evaluate_output(evidence)


def output_with_recorded(
    evidence: Evidence,
    recorded: Run | None,
    *,
    recorded_call: int | None = None,
) -> CheckResult:
    """Run the blocking output check and verify the final recording run's saved call outputs.

    Keeps the recording run outside `evidence.instrumented` so it never perturbs timing checks,
    while enforcing the exact same bitwise/tolerance contract strictly on the planned
    `recorded_call` (defaulting to the first original saved call). Each `verified_tensors`
    entry's `comparisons` counts all pairwise comparisons across `orig_vs_orig` (repeat and
    rerun) plus `inst_vs_orig` (timed instrumented runs and run 6's `recorded_call`).
    """
    summary, problems, then = _evaluate_output(
        evidence, recorded=recorded, recorded_call=recorded_call
    )
    passed = not problems
    return CheckResult(
        Check.OUTPUT,
        passed,
        {"pass": passed, **summary},
        tuple(problems),
        None if passed else then,
    )


def _evaluate_output(
    evidence: Evidence,
    *,
    recorded: Run | None = None,
    recorded_call: int | None = None,
) -> _Found:
    tolerance = evidence.tolerance
    mode = {"mode": "tolerance" if tolerance else "bitwise"}
    problems, non_finite_tol = _early_output_problems(evidence, recorded)
    if problems:
        then = (
            "Stop and show the user the problems marked who: user. Set finite non-negative "
            "values for `rtol` and `atol` in run.json:/tolerance."
            if non_finite_tol and len(problems) == 1
            else _ENDED_EARLY
        )
        return mode | _unknown_summary(tolerance), problems, then
    repeat_identical = rerun_identical = True
    repeat_within_tol = rerun_within_tol = True
    orig_stats = _Stats()
    inst_stats = _Stats()
    verified_map: dict[tuple[str, str, tuple[int, ...]], dict[str, Any]] = {}
    degenerate_checked: set[tuple[str, str]] = set()
    degenerate_outputs: list[dict[str, Any]] = []
    recorded_ok = recorded is not None
    recorded_checked_gpus = 0
    recorded_tensors_checked = 0

    def _record_verified(name: str, ref: _Array) -> None:
        # Count every pairwise comparison for this tensor across orig_vs_orig (repeat/rerun)
        # and inst_vs_orig (timed instrumented runs + recorded run 6 when provided).
        key = (name, ref.dtype, ref.shape)
        entry = verified_map.get(key)
        if entry is None:
            verified_map[key] = {
                "name": name,
                "dtype": ref.dtype,
                "shape": list(ref.shape),
                "elements": int(math.prod(ref.shape)),
                "comparisons": 1,
            }
        else:
            entry["comparisons"] += 1

    def _check_degenerate(gpu_id: str, name: str, ref: _Array) -> None:
        tensor_key = (gpu_id, name)
        if tensor_key in degenerate_checked:
            return
        degenerate_checked.add(tensor_key)
        if (reason := _degenerate_kind(ref)) is not None:
            degenerate_outputs.append(
                {
                    "gpu": gpu_id,
                    "output": name,
                    "reason": reason,
                    "dtype": ref.dtype,
                    "shape": list(ref.shape),
                    "elements": int(math.prod(ref.shape)),
                }
            )

    def _read_output(
        gpu_id: str,
        run_number: int,
        call: int,
        name: str,
        one: _Saved,
        seen: dict[Path, bytes] | None = None,
    ) -> _Array | None:
        nonlocal recorded_ok
        if (gpu_id, run_number, call, name) in unusable:
            return None
        try:
            return _load(one) if seen is None else _load_once(one, seen)
        except (OSError, RuntimeError, ValueError) as error:
            unusable.add((gpu_id, run_number, call, name))
            recorded_ok = False
            problems.append(
                _unusable_output_problem(
                    gpu_id,
                    run_number,
                    call,
                    name,
                    one,
                    f"cannot be read ({type(error).__name__}: {error})",
                )
            )
            return None

    def _compare_runs(
        saved_runs: list[tuple[int, dict[int, dict[str, _Saved]]]],
        name: str,
        gpu_id: str,
        a_arrs: dict[int, _Array],
        a1: _Array,
        check_diff: bool,
        seen: dict[Path, bytes],
        loaded_arrs: dict[tuple[str, int, int, str], _Array],
    ) -> tuple[tuple[int, dict[str, Any]] | None, set[int]]:
        first_hit: tuple[int, dict[str, Any]] | None = None
        calls_seen: set[int] = set()
        for run_number, saved in saved_runs:
            for call in sorted(saved):
                if name not in saved[call] or call not in a_arrs:
                    continue
                cand = _read_output(gpu_id, run_number, call, name, saved[call][name], seen)
                if cand is None:
                    continue
                loaded_arrs[(gpu_id, run_number, call, name)] = cand
                calls_seen.add(call)
                ref = a_arrs[call]
                bw = _difference(ref, cand, None)
                inst_stats.record(ref, bw, gpu_id, name)
                _record_verified(name, ref)
                if bw is None:
                    _check_degenerate(gpu_id, name, ref)
                if check_diff and first_hit is None:
                    same_call = (
                        None
                        if bw is None
                        else (bw if tolerance is None else _difference(ref, cand, tolerance))
                    )
                    first_call = (
                        None
                        if same_call is not None or ref is a1
                        else _difference(a1, cand, tolerance)
                    )
                    if (found := same_call or first_call) is not None:
                        first_hit = (call, found)
        return first_hit, calls_seen

    first, second = evidence.original
    all_numbered: list[tuple[str, int, Process]] = []
    for gpu in sorted(first):
        all_numbered.append((gpu, 1, first[gpu]))
        for i, run in enumerate(evidence.instrumented):
            all_numbered.append((gpu, 3 + i, run[gpu]))
        all_numbered.append((gpu, 5, second[gpu]))
        if recorded is not None:
            all_numbered.append((gpu, 6, recorded[gpu]))
    file_problems, unusable = _validate_output_files(all_numbered)
    if file_problems:
        problems.extend(file_problems)
        recorded_ok = False
    for gpu in sorted(first):
        a, b = _saved(first[gpu]), _saved(second[gpu])
        inst_saved_runs = [_saved(run[gpu]) for run in evidence.instrumented]
        rec_saved = _saved(recorded[gpu]) if recorded is not None else None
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
            recorded_ok = False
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
            if (extra_p := _extra_calls_problem(gpu, run_number, "instrumented", a_calls, saved)):
                problems.append(extra_p)
        expected_rec_call = recorded_call if recorded_call is not None else a_calls[0]
        rec_target: dict[int, dict[str, _Saved]] | None = None
        if rec_saved is not None:
            call_problems, rec_target, call_ok = _validate_planned_call(
                gpu, expected_rec_call, a, a_calls, rec_saved
            )
            problems.extend(call_problems)
            if not call_ok:
                recorded_ok = False
            if rec_target:
                recorded_checked_gpus += 1
        early, late = a_calls[0], a_calls[1]
        key_problems, keys_repeat_ok, keys_rerun_ok, keys_rec_ok = _validate_gpu_keys(
            gpu, a, b, a_calls, inst_saved_runs, rec_target
        )
        problems.extend(key_problems)
        if not keys_repeat_ok:
            repeat_identical = False
            repeat_within_tol = False
        if not keys_rerun_ok:
            rerun_identical = False
            rerun_within_tol = False
        if not keys_rec_ok:
            recorded_ok = False

        common_names = [
            name for name in a[early] if all(name in a[c] and name in b[c] for c in a_calls)
        ]
        for name in common_names:
            seen: dict[Path, bytes] = {}
            a_arrs: dict[int, _Array] = {}
            b_arrs: dict[int, _Array] = {}
            orig_unreadable = False
            for c in a_calls:
                arr_a = _read_output(gpu, 1, c, name, a[c][name])
                arr_b = _read_output(gpu, 5, c, name, b[c][name])
                if arr_a is None or arr_b is None:
                    orig_unreadable = True
                else:
                    a_arrs[c] = arr_a
                    b_arrs[c] = arr_b
            if orig_unreadable:
                rerun_identical = False
                repeat_identical = False
                rerun_within_tol = False
                repeat_within_tol = False
                recorded_ok = False
                continue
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
                _record_verified(name, ref)
                if diff is None:
                    _check_degenerate(gpu, name, ref)
            for _, ref, _, diff in within_bw:
                orig_item_stats.record(ref, diff, gpu, name)
                orig_stats.record(ref, diff, gpu, name)
                _record_verified(name, ref)
                if diff is None:
                    _check_degenerate(gpu, name, ref)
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

            loaded_arrs: dict[tuple[str, int, int, str], _Array] = {}
            inst_problem_found, _ = _compare_runs(
                [(3 + i, saved) for i, saved in enumerate(inst_saved_runs)],
                name,
                gpu,
                a_arrs,
                a1,
                not (across or within),
                seen,
                loaded_arrs,
            )
            rec_problem_found: tuple[int, dict[str, Any]] | None = None
            if rec_target is not None:
                rec_problem_found, rec_calls_seen = _compare_runs(
                    [(6, rec_target)],
                    name,
                    gpu,
                    a_arrs,
                    a1,
                    not (across or within),
                    seen,
                    loaded_arrs,
                )
                if expected_rec_call in rec_calls_seen:
                    recorded_tensors_checked += 1
                if rec_problem_found is not None:
                    recorded_ok = False

            measured = {"gpu": gpu, "output": name}
            again = bool(within and not across) and _instrumented_agrees(
                evidence,
                gpu,
                name,
                *((c, a_arrs[c]) for c in a_calls),
                recorded=recorded,
                recorded_call=expected_rec_call if rec_saved is not None else None,
                seen=seen,
                unusable=unusable,
                loaded_arrs=loaded_arrs,
                reader=_read_output,
            )
            if within and not across and again:
                recorded_ok = False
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
            elif (hit := across or within) is not None:
                recorded_ok = False
                if (size := hit.get("size_mismatch")) is not None:
                    problems.append(
                        _problem(
                            Check.OUTPUT,
                            f"output {name!r} is truncated or mis-sized: {size['bytes_actual']} "
                            f"bytes on disk, {size['bytes_expected']} implied by {size['dtype']}"
                            f"{size['shape']}, {size['bytes_declared']} declared by the helper",
                            Action.NONE,
                            "user",
                            where="run_once.py",
                            measured={**measured, **hit},
                        )
                    )
                else:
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
                            measured={**measured, **hit},
                        )
                    )
            else:
                if inst_problem_found is not None:
                    problems.append(
                        _mismatch_problem(
                            measured,
                            f"the instrumented build's output {name!r} differs from the "
                            "original's, which agrees with itself",
                            inst_problem_found,
                            orig_item_stats,
                            tolerance,
                        )
                    )
                if rec_problem_found is not None:
                    problems.append(
                        _mismatch_problem(
                            measured,
                            f"the recorded run's output {name!r} (run 6, call "
                            f"{rec_problem_found[0]}) differs from the original's, "
                            "which agrees with itself",
                            rec_problem_found,
                            orig_item_stats,
                            tolerance,
                            run=6,
                        )
                    )
    recorded_call_verified = bool(
        recorded is not None
        and recorded_ok
        and not problems
        and recorded_checked_gpus == len(first)
        and recorded_tensors_checked > 0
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
    summary["recorded_call_verified"] = recorded_call_verified
    summary["verified_tensors"] = list(verified_map.values())
    summary["degenerate_outputs"] = degenerate_outputs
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


def _early_output_problems(evidence: Evidence, recorded: Run | None) -> tuple[list, bool]:
    """Rejections decided before any saved output is read: a run that never produced one, a
    GPU run 6 does not cover, or a declared tolerance that cannot be applied. The boolean
    reports the last case, which the stopping advice has to name."""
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
    if recorded is not None and evidence.original[0]:
        orig_gpus = set(evidence.original[0])
        for gpu, msg in [
            *((g, f"run 6 has no process for GPU {g}") for g in sorted(orig_gpus - set(recorded))),
            *(
                (g, f"run 6 has unexpected process for GPU {g}")
                for g in sorted(set(recorded) - orig_gpus)
            ),
        ]:
            problems.append(
                _problem(Check.OUTPUT, msg, Action.NONE, "user", measured={"gpu": gpu, "run": 6})
            )
    tolerance = evidence.tolerance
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
    return problems, non_finite_tol


def _unknown_summary(tolerance: Tolerance | None) -> dict[str, Any]:
    """Verdicts for a run rejected before any output was compared: every one is unknown."""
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
    unknown["recorded_call_verified"] = False
    unknown["verified_tensors"] = []
    unknown["degenerate_outputs"] = []
    return unknown


def _unusable_output_problem(
    gpu: str, run_number: int, call: int, name: str, one: _Saved, why: str, **extra: Any
):
    return _problem(
        Check.OUTPUT,
        f"run {run_number} on GPU {gpu} saves output {name!r} of call {call} to "
        f"{one.path.name}, which {why}",
        Action.NONE,
        "user",
        where="run_once.py",
        measured={
            "gpu": gpu,
            "run": run_number,
            "call": call,
            "output": name,
            "file": one.path.name,
            **extra,
        },
    )


def _validate_output_files(
    numbered: Sequence[tuple[str, int, Process]],
) -> tuple[list, set[tuple[str, int, int, str]]]:
    """One physical file holds one output of one call across every GPU and every run.

    Identity is the physical file `(st_dev, st_ino)`, not the spelling of a path: a hard
    link across calls, across runs, or across GPUs is that same file under another name.
    A symbolic link, a non-regular file (directory, FIFO, device), and a path resolving
    outside its process directory are refused too, and any directory or file that cannot
    be inspected becomes a stated problem rather than an exception. Every rejected entry
    is returned in `unusable` so later comparison code never opens or reads it.
    """
    found: list = []
    unusable: set[tuple[str, int, int, str]] = set()
    owner: dict[tuple[int, int], tuple[str, int, int, str, str]] = {}
    for gpu, run_number, process in numbered:
        saved_calls = _saved(process)
        root: Path | None
        try:
            root = process.directory.resolve()
        except (OSError, RuntimeError, ValueError) as error:
            root = None
            found.append(
                _problem(
                    Check.OUTPUT,
                    f"run {run_number} on GPU {gpu} output directory {process.directory} "
                    f"cannot be inspected ({type(error).__name__}: {error})",
                    Action.NONE,
                    "user",
                    where="run_once.py",
                    measured={"gpu": gpu, "run": run_number, "directory": str(process.directory)},
                )
            )
            for call, outputs in sorted(saved_calls.items()):
                for name in outputs:
                    unusable.add((gpu, run_number, call, name))
        for call, outputs in sorted(saved_calls.items()):
            for name, one in sorted(outputs.items()):
                entry_id = (gpu, run_number, call, name)
                try:
                    st = one.path.lstat()
                except (OSError, RuntimeError, ValueError) as error:
                    unusable.add(entry_id)
                    if root is not None:
                        found.append(
                            _unusable_output_problem(
                                gpu, run_number, call, name, one,
                                f"cannot be inspected ({type(error).__name__}: {error})",
                            )
                        )
                    continue
                if stat.S_ISLNK(st.st_mode):
                    unusable.add(entry_id)
                    if root is not None:
                        found.append(
                            _unusable_output_problem(
                                gpu, run_number, call, name, one,
                                "is a symbolic link, not a saved file of its own",
                            )
                        )
                    continue
                if not stat.S_ISREG(st.st_mode):
                    unusable.add(entry_id)
                    if root is not None:
                        found.append(
                            _unusable_output_problem(
                                gpu, run_number, call, name, one, "is not a regular file"
                            )
                        )
                    continue
                # Register physical identity for every regular file even if its process
                # directory failed to resolve or its path escapes `root`, so any cross-run
                # reference to another run's valid file blocks both ends from being read.
                key = (st.st_dev, st.st_ino)
                first = owner.get(key)
                if first is None:
                    owner[key] = (gpu, run_number, call, name, one.path.name)
                else:
                    first_gpu, first_run, first_call, first_name, first_file = first
                    unusable.add(entry_id)
                    unusable.add((first_gpu, first_run, first_call, first_name))
                    first_where = (
                        f"call {first_call}"
                        if first_gpu == gpu and first_run == run_number
                        else f"run {first_run} on GPU {first_gpu} call {first_call}"
                    )
                    found.append(
                        _problem(
                            Check.OUTPUT,
                            f"run {run_number} on GPU {gpu} saves output {name!r} of call {call} "
                            f"to {one.path.name}, which {first_where} output {first_name!r} "
                            f"already saved to {first_file}: "
                            "one file cannot hold two saved outputs",
                            Action.NONE,
                            "user",
                            where="run_once.py",
                            measured={
                                "gpu": gpu,
                                "run": run_number,
                                "call": call,
                                "output": name,
                                "file": one.path.name,
                                "first_gpu": first_gpu,
                                "first_run": first_run,
                                "first_call": first_call,
                                "first_output": first_name,
                                "first_file": first_file,
                                "device": key[0],
                                "inode": key[1],
                            },
                        )
                    )
                if root is None:
                    continue
                try:
                    resolved = one.path.resolve(strict=True)
                except (OSError, RuntimeError, ValueError) as error:
                    unusable.add(entry_id)
                    found.append(
                        _unusable_output_problem(
                            gpu, run_number, call, name, one,
                            f"cannot be inspected ({type(error).__name__}: {error})",
                        )
                    )
                    continue
                if not resolved.is_relative_to(root):
                    unusable.add(entry_id)
                    found.append(
                        _unusable_output_problem(
                            gpu, run_number, call, name, one,
                            f"resolves to {resolved}, outside the process directory {root}",
                            resolved=str(resolved),
                        )
                    )
                    continue
    return found, unusable


def _extra_calls_problem(
    gpu: str,
    run_number: int,
    label: str,
    expected_calls: list[int],
    saved: Mapping[int, Any],
):
    extra_calls = sorted(set(saved) - set(expected_calls))
    if not extra_calls:
        return None
    return _problem(
        Check.OUTPUT,
        f"{label} run {run_number} saved unexpected calls {extra_calls} "
        f"on GPU {gpu} not in expected calls {expected_calls}",
        Action.NONE,
        "user",
        measured={
            "gpu": gpu,
            "run": run_number,
            "expected_calls": expected_calls,
            "actual_calls": sorted(saved),
            "extra_calls": extra_calls,
        },
    )


def _validate_planned_call(
    gpu: str,
    expected_call: int,
    orig: Mapping[int, dict[str, _Saved]],
    orig_calls: list[int],
    rec_saved: Mapping[int, dict[str, _Saved]],
) -> tuple[list, dict[int, dict[str, _Saved]], bool]:
    """Run 6 has to save the planned call on a GPU whose two original runs saved it too, and
    no other call. Returns the problems, the saved outputs that are worth comparing against
    the original's, and whether the recorded call stayed verifiable."""
    found: list = []
    orig_has_call = expected_call in orig
    if not orig_has_call:
        found.append(
            _problem(
                Check.OUTPUT,
                f"original runs 1 and 5 did not save outputs for planned recorded call "
                f"{expected_call} on GPU {gpu} (saved calls {orig_calls})",
                Action.NONE,
                "user",
                measured={
                    "gpu": gpu,
                    "run": 6,
                    "expected_call": expected_call,
                    "orig_calls": orig_calls,
                    "actual_calls": sorted(rec_saved),
                },
            )
        )
    if expected_call not in rec_saved:
        found.append(
            _problem(
                Check.OUTPUT,
                f"recorded run 6 did not save outputs for call {expected_call} "
                f"on GPU {gpu}",
                Action.NONE,
                "user",
                measured={
                    "gpu": gpu,
                    "run": 6,
                    "expected_call": expected_call,
                    "actual_calls": sorted(rec_saved),
                },
            )
        )
    extra_p = _extra_calls_problem(gpu, 6, "recorded", [expected_call], rec_saved)
    if extra_p is not None:
        found.append(extra_p)
    target = (
        {expected_call: rec_saved[expected_call]}
        if orig_has_call and expected_call in rec_saved
        else {}
    )
    return found, target, orig_has_call and expected_call in rec_saved and extra_p is None


def _mismatch_problem(
    base_measured: dict[str, Any],
    what: str,
    hit: tuple[int, dict[str, Any]],
    orig_item_stats: "_Stats",
    tolerance: Tolerance | None,
    *,
    run: int | None = None,
):
    measured: dict[str, Any] = {
        **base_measured,
        **({"run": run} if run is not None else {}),
        "call": hit[0],
        **hit[1],
    }
    if tolerance is not None and orig_item_stats.has_diff:
        measured["orig_vs_orig_bitwise"] = orig_item_stats.to_dict(include_location=False)
    return _problem(Check.OUTPUT, what, Action.NONE, "user", measured=measured)


def _validate_gpu_keys(
    gpu: str,
    orig_first: dict[int, dict[str, "_Saved"]],
    orig_second: dict[int, dict[str, "_Saved"]],
    orig_calls: list[int],
    inst_saved_runs: list[dict[int, dict[str, "_Saved"]]],
    rec_saved: dict[int, dict[str, "_Saved"]] | None = None,
) -> tuple[list, bool, bool, bool]:
    """Check that all saved calls on `gpu` have non-empty, matching output key sets."""
    found = []
    repeat_ok = rerun_ok = rec_ok = True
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
        rec_ok = False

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
    if rec_saved is not None:
        for call in sorted(rec_saved):
            if not _check_call(6, call, set(rec_saved[call]), "recorded"):
                rec_ok = False
    return found, repeat_ok, rerun_ok, rec_ok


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


def _instrumented_agrees(
    evidence: Evidence,
    gpu: str,
    name: str,
    *calls,
    recorded: Run | None = None,
    recorded_call: int | None = None,
    seen: dict[Path, bytes] | None = None,
    unusable: set[tuple[str, int, int, str]] | None = None,
    loaded_arrs: Mapping[tuple[str, int, int, str], _Array] | None = None,
    reader: Any,
) -> bool:
    """Whether every instrumented run (and planned call of recorded run 6) agrees with the
    original's outputs for `name` on every call that the run saved: what a stateful call does.

    `loaded_arrs` reuses arrays `_compare_runs` already read so a second `resolve()` or
    `read_bytes()` is never issued; any remaining entry goes through `reader` (`_read_output`)
    so read failures always record a `Check.OUTPUT` problem instead of failing silently.
    """
    loaded = {} if seen is None else seen
    blocked = unusable or set()

    def _fetch(run_number: int, call: int, one: _Saved) -> _Array | None:
        key = (gpu, run_number, call, name)
        if key in blocked:
            return None
        if loaded_arrs is not None and key in loaded_arrs:
            return loaded_arrs[key]
        return reader(gpu, run_number, call, name, one, loaded)

    for idx, run in enumerate(evidence.instrumented):
        run_number = 3 + idx
        if gpu not in run:
            return False
        saved = _saved(run[gpu])
        for call, original in calls:
            if call not in saved:
                continue
            if name not in saved[call]:
                return False
            cand = _fetch(run_number, call, saved[call][name])
            if cand is None or _difference(original, cand, evidence.tolerance):
                return False
    if recorded is not None and recorded_call is not None:
        if gpu not in recorded:
            return False
        saved = _saved(recorded[gpu])
        if recorded_call in saved:
            orig_ref = next((orig for c, orig in calls if c == recorded_call), None)
            if orig_ref is None or name not in saved[recorded_call]:
                return False
            cand = _fetch(6, recorded_call, saved[recorded_call][name])
            if cand is None or _difference(orig_ref, cand, evidence.tolerance):
                return False
    return True
