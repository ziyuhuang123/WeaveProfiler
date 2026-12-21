"""Whether the profiled kernel's launches fit the traced range (UI 1.8 item 1).

Not a check of its own: its problems go with the overhead check, whose kernel times
come from these launches, and with the input when `launch` is missing or too large.
"""

from collections.abc import Mapping
from typing import Any

from weaveprof.engine.checks._common import _problem
from weaveprof.engine.formats.feedback import Problem
from weaveprof.engine.formats.vocab import Action, Check


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    # Handle numpy scalars/arrays without importing numpy in this module.
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_safe(tolist())
    return value


def _compact_diagnostics(diag: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a caller-supplied per-PID trace diagnostics mapping into a JSON-safe dict."""
    return {str(k): _json_safe(v) for k, v in diag.items()}


def _count_key(raw: Any) -> int | str:
    """A PID stays an int and a GPU label stays a string: GPU "0" is never read as PID 0."""
    return str(raw) if isinstance(raw, str) else int(raw)


def launches_per_call(
    counts: Mapping[int | str, int],
    calls: int,
    launch: int | None,
    diagnostics: Mapping[int | str, Mapping[str, Any]] | None = None,
    run_name: str | None = None,
) -> tuple[int | None, list[Problem]]:
    """How many times each traced call launched the profiled kernel, from each
    process's count over `calls` traced calls, and the problems.

    Every process must have launched it the same whole number of times per call, at
    least once: anything else is said, never guessed around (a range edge that cut a
    launch off, or a process that did other work). Zero matches are reported apart
    from non-multiple launch counts and, when `diagnostics` are supplied, distinguish
    a missing process/empty capture (`capture_missing`) from a process that ran other
    kernels without matching the profiled symbol (`symbol_mismatch`). More than one a
    call needs probe.json's `launch`, below that number (UI 1.8 item 1).

    A key is a PID, or the GPU label when several GPUs share one PID. Its type is kept:
    a label is never coerced to a number, so GPU "0" neither collides with PID 0 nor
    misses its own `diagnostics` entry, and every problem says which kind it names.
    """
    calls = int(calls)
    launch = int(launch) if launch is not None else None
    if calls <= 0:
        raise ValueError(f"calls must be positive, got {calls}")
    problems: list[Problem] = []
    per_call: dict[int | str, int] = {}
    items = sorted(
        ((_count_key(raw), int(raw_count)) for raw, raw_count in counts.items()),
        key=lambda item: (isinstance(item[0], str), item[0]),
    )
    for key, count in items:
        raw_diag = diagnostics.get(key) if diagnostics is not None else None
        diag = _compact_diagnostics(raw_diag) if raw_diag is not None else None
        named = f"GPU {key}" if isinstance(key, str) else f"process {key}"
        ident: dict[str, Any] = {"gpu": key} if isinstance(key, str) else {"pid": key}
        if count == 0:
            measured: dict[str, Any] = {**ident, "launches": 0, "calls": calls}
            if run_name is not None:
                measured["run"] = run_name
            if diag is not None:
                seen = bool(diag.get("seen_in_trace", False))
                total = int(diag.get("total_kernels", 0) or 0)
                if not seen or total <= 0:
                    origin = "capture_missing"
                    what = (
                        f"{named} had 0 traced kernels in {calls} traced calls "
                        "(PID absent or outside capture range)"
                    )
                else:
                    origin = "symbol_mismatch"
                    what = (
                        f"{named} ran {total} other traced kernels in {calls} traced "
                        "calls but 0 matched the profiled kernel symbol"
                    )
                measured["origin"] = origin
                measured["cause"] = origin
                measured["diagnostics"] = diag
            else:
                what = (
                    f"{named} matched 0 launches of the profiled kernel in "
                    f"{calls} traced calls"
                )
            problems.append(_problem(Check.OVERHEAD, what, Action.NONE, "user", measured=measured))
        elif count < 0 or count % calls:
            measured = {**ident, "launches": count, "calls": calls}
            if run_name is not None:
                measured["run"] = run_name
            if diag is not None:
                measured["diagnostics"] = diag
            problems.append(
                _problem(
                    Check.OVERHEAD,
                    f"{named} launched the profiled kernel {count} times in "
                    f"{calls} traced calls: not the same number in each call",
                    Action.NONE,
                    "user",
                    measured=measured,
                )
            )
        else:
            per_call[key] = count // calls
    if len(set(per_call.values())) > 1:
        diff_measured: dict[str, Any] = {"per_call": {str(p): n for p, n in per_call.items()}}
        if run_name is not None:
            diff_measured["run"] = run_name
        problems.append(
            _problem(
                Check.OVERHEAD,
                "the processes launched the profiled kernel a different number of times a call",
                Action.NONE,
                "user",
                measured=diff_measured,
            )
        )
    if problems or not per_call:
        return None, problems
    (n,) = set(per_call.values())
    if n > 1 and launch is None:
        problems.append(
            _problem(
                Check.INPUT,
                f"`call` launches the profiled kernel {n} times; probe.json does not say "
                "which one to profile",
                Action.FIX_INPUT,
                "agent",
                measured={"launches_per_call": n},
                where="probe.json:/launch",
            )
        )
    elif launch is not None and (launch < 0 or launch >= n):
        problems.append(
            _problem(
                Check.INPUT,
                f"probe.json asks for launch {launch}, but `call` launches the profiled "
                f"kernel {n} times (counted from 0)",
                Action.FIX_INPUT,
                "agent",
                measured={"launches_per_call": n, "launch": launch},
                where="probe.json:/launch",
            )
        )
    return n, problems
