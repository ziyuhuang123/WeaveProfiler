"""Request-scoped gates: the hardware and board-power curves the caller asked for.

Responsible for: deciding, per GPU, whether a `--hardware sudo|direct` call really
produced the curves it asked for, and reporting a blocking problem when it did not.
A curve that was not collected, came back empty, or was omitted because the records
and the collector window disagree beyond the alignment tolerance is not a curve:
the call must not pass on a notice alone.
Not responsible for: collecting or aligning anything (capture and decode do), or
retrying; the pipeline gathers the per-GPU rows and orchestrates.

These are plain functions over the collected rows, not members of CHECKS: their
evidence is run 6's per-GPU hardware/power rows rather than the Evidence the five
blocking checks share, and board power is only demanded of a platform whose backend
declares a power sampler. An explicit `--hardware off` asks for no curves and is
never gated here. GPUs deliberately left unsampled by the primary-only device scope
(`skipped_first`) are out of scope, not failures.
"""

from collections.abc import Callable, Collection, Mapping
from typing import Any

from weaveprof.formats.feedback import Problem
from weaveprof.formats.vocab import Action, Check, HardwareMode

# One GPU's row as decode and the pipeline leave it: (aligned curve or None, block).
Row = tuple[Any, Mapping[str, Any]]
Renderable = Callable[[Any, Mapping[str, Any]], bool]


def _skipped_first(block: Mapping[str, Any]) -> bool:
    return bool(block.get("skipped_first") or block.get("_skipped_first"))


def _missing(
    check: Check,
    mode: HardwareMode,
    rows: Mapping[str, Row],
    asked: str,
    skipped: Collection[str],
    renderable: Renderable,
) -> tuple[Problem, ...]:
    problems = []
    for gpu in sorted(rows, key=int):
        aligned, block = rows[gpu]
        if gpu in skipped or _skipped_first(block) or renderable(aligned, block):
            continue
        why = str(
            block.get("why")
            or (
                "aligned samples contain no renderable curve"
                if aligned is not None
                else "no curve was produced for this GPU"
            )
        )
        measured: dict[str, Any] = {"gpu": gpu, "hardware_mode": mode.value, "why": why}
        error = block.get("alignment_error_pct")
        if error is not None:
            measured["alignment_error_pct"] = error
        problems.append(
            Problem(
                check=check,
                what=(
                    f"overview.png was not drawn: {asked} ({mode.value}) but GPU {gpu} "
                    f"has no usable curve: {why}"
                ),
                measured=measured,
                action=Action.NONE,
                who="user",
            )
        )
    return tuple(problems)


def hardware_gate(
    mode: HardwareMode, rows: Mapping[str, Row], *, renderable: Renderable
) -> tuple[Problem, ...]:
    """Block requested hardware metrics that are absent or cannot survive Panel A's filters."""
    if mode == HardwareMode.OFF:
        return ()
    return _missing(
        Check.HARDWARE, mode, rows, "hardware curves were requested", (), renderable
    )


def power_gate(
    mode: HardwareMode,
    rows: Mapping[str, Row],
    *,
    supported: bool,
    renderable: Renderable,
    skipped: Collection[str] = (),
) -> tuple[Problem, ...]:
    """Block when a requested, supported board-power curve cannot be rendered.

    `supported` is the platform backend's declaration (a callable power sampler);
    `renderable` is the figure's own in-window-or-full-run predicate, supplied by the
    pipeline so this capability never imports its sibling export capability;
    `skipped` names the GPUs the primary-only device scope deliberately left out.
    """
    if mode == HardwareMode.OFF or not supported:
        return ()
    return _missing(
        Check.POWER,
        mode,
        rows,
        "hardware was requested on a platform that samples board power",
        skipped,
        renderable,
    )
