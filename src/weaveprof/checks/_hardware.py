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
(`skipped_first`) are out of scope, not failures. An empty row set is never a pass:
`expected` names the GPUs the recording run ran on, and an expected GPU whose whole
row is missing blocks just like a row that came back empty.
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
    expected: Collection[str] | None = None,
) -> tuple[Problem, ...]:
    if expected is None:
        keys = sorted(rows, key=int)
    else:
        keys = sorted(set(expected) | set(rows), key=int)
    if not keys:
        return (
            Problem(
                check=check,
                what=(
                    f"overview.png was not drawn: {asked} ({mode.value}) "
                    "but no GPU rows were produced"
                ),
                measured={
                    "gpu": None,
                    "hardware_mode": mode.value,
                    "why": "no GPU rows were produced",
                },
                action=Action.NONE,
                who="user",
            ),
        )
    problems = []
    for gpu in keys:
        if gpu in skipped:
            continue
        if gpu not in rows:
            aligned, block = None, {
                "available": False,
                "why": "no curve row was produced for this GPU",
            }
        else:
            aligned, block = rows[gpu]
            if _skipped_first(block) or renderable(aligned, block):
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
    mode: HardwareMode,
    rows: Mapping[str, Row],
    *,
    renderable: Renderable,
    expected: Collection[str] | None = None,
) -> tuple[Problem, ...]:
    """Block requested hardware metrics that are absent or cannot survive Panel A's filters.

    `expected` names the GPU labels the recording run ran on: an expected GPU with no
    row at all blocks, and an empty row set never passes.
    """
    if mode == HardwareMode.OFF:
        return ()
    return _missing(
        Check.HARDWARE, mode, rows, "hardware curves were requested", (), renderable, expected
    )


def power_gate(
    mode: HardwareMode,
    rows: Mapping[str, Row],
    *,
    supported: bool,
    renderable: Renderable,
    skipped: Collection[str] = (),
    expected: Collection[str] | None = None,
) -> tuple[Problem, ...]:
    """Block when a requested, supported board-power curve cannot be rendered.

    `supported` is the platform backend's declaration (a callable power sampler);
    `renderable` is the figure's own in-window-or-full-run predicate, supplied by the
    pipeline so this capability never imports its sibling export capability;
    `skipped` names the GPUs the primary-only device scope deliberately left out;
    `expected` names the GPU labels the recording run ran on, so a missing whole row
    blocks instead of passing on an empty set.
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
        expected,
    )
