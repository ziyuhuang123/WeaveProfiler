"""The register-spill flags: stack traffic instrumenting added (Spec 4.4).

This one marks and does not block. It is not in `CHECKS`, it has no problems and
no `next` sentence, and a non-empty answer does not change the exit code: the
measurement is still the measurement, and what a spill costs is for a person to
look at. Spec 4.4 made it a mark rather than a gate because as a gate it refused
calls that were fine.

Two levels, because attribution is certain on one and a guess on the other:

  on a probe   the instruction is one of a probe's own, so it belongs to that
               probe's declaration exactly. Reported with how many extra
               instructions run each time and that number times how often the
               records show the declaration ran.
  elsewhere    the instruction is in the kernel's own code. Reported with the
               two probes it sits between, and attributed to a declaration only
               when those two are exactly that declaration's begin and end.

Both levels are about the instrumented build only. What makes an instruction
"added" is that it does not line up with the original build's instructions, and
that alignment is a heuristic - see `_added`.
"""

import difflib
from collections.abc import Mapping, Sequence
from typing import Any

from weaveprof.checks._common import Evidence, _executions
from weaveprof.formats.records import TAG_END
from weaveprof.frontends.base import SiteKind
from weaveprof.model import Op, Timeline

# The probes that open a span: an instruction of one of these runs inside the span it
# opens, while an end probe's (and an issue's, which opens nothing) runs outside it.
# The rule is the one measured while this was designed (design note 1, part A).
_OPENS = (SiteKind.REGION_BEGIN, SiteKind.WAIT_BEGIN)
_ENDS = {SiteKind.REGION_BEGIN: SiteKind.REGION_END, SiteKind.WAIT_BEGIN: SiteKind.WAIT_END}


def stack_flags(evidence: Evidence) -> tuple[dict[str, Any], ...]:
    """Stack reads and writes the instrumented build added, on the two levels above.

    Empty is the ordinary answer, not a missing check: in the one-register mode the
    spec makes the default, a typical kernel adds none inside a loop. It is also
    what comes back when the reader of the compiled files did not keep the
    instructions, or when the device description names no stack instruction - and
    in those two cases there is nothing to report either, because nothing was
    looked at.
    """
    original, instrumented = evidence.kernel
    stack = set(evidence.platform.stack_instructions)
    if not stack or not instrumented.code or not original.code:
        return ()
    code = instrumented.code
    added = [i for i in _added(original.code, code) if code[i].mnemonic in stack]
    if not added:
        return ()
    marks = _marks(evidence)
    windows = _window_copies(code)
    return tuple(
        [
            *_on_probes(added, code, marks, windows, evidence.records),
            *_elsewhere(added, code, marks),
        ]
    )


def _added(original: Sequence[Op], instrumented: Sequence[Op]) -> list[int]:
    """Indices into `instrumented` of the instructions that do not line up with the
    original build's, by their mnemonics.

    [heuristic] The two mnemonic sequences are aligned the way two files are diffed,
    and whatever the alignment does not match counts as added. Two things the compiler
    does by itself therefore read as additions, both measured and both pinned in
    `test_checks`: a stack instruction it **reordered** (the write and the read swap
    places, nothing is added, one of them is flagged), and one it **replaced** (a write
    where the original had a read: one instruction for one, still flagged). Mnemonics
    repeat heavily in a kernel, which is what leaves the alignment that freedom.

    **Those errors are not on the safe side** the way over-marking a loop is: they send
    a reader to look at a declaration that is no worse than it was. So this flag says
    where stack traffic appears to have appeared and nothing about what it costs, and
    its count is not a count of new stack traffic wherever the compiler moved code.

    On reference builds read by this reader, the histogram difference reported 418
    added stack instructions and this alignment found 420 that did not line up -
    within 2 of 418. Device and tool names stay in the descriptions layer
    (`test_layering` enforces this boundary).
    """
    found: list[int] = []
    one = [op.mnemonic for op in original]
    two = [op.mnemonic for op in instrumented]
    # autojunk off: it drops elements that make up more than 1% of a long sequence,
    # which in a kernel is exactly the common instructions - and then everything around
    # them stops matching.
    aligned = difflib.SequenceMatcher(None, one, two, autojunk=False)
    for what, _i1, _i2, j1, j2 in aligned.get_opcodes():
        if what != "equal":
            found.extend(range(j1, j2))
    return found


def _marks(evidence: Evidence) -> dict[int, tuple[tuple[str, SiteKind], ...]]:
    """Probe tag -> the declarations that probe stands for, as (pointer, kind).

    The tag is built the way the injector builds it and the decoder reads it. Several
    declarations can share one probe (UI 2.5), and then they share its instructions
    too: each one is reported, because each one's numbers include the cost.
    """
    found: dict[int, list[tuple[str, SiteKind]]] = {}
    for site in evidence.plan.sites:
        # The tag the injector writes and the decoder reads, from the one place that
        # defines the bit (`formats.records`), never a second spelling of it.
        tag = site.id | (0 if site.before else TAG_END)
        for mark in site.marks:
            found.setdefault(tag, []).append((mark.ref, mark.kind))
    return {tag: tuple(sorted(marks)) for tag, marks in found.items()}


def _window_copies(code: Sequence[Op]) -> dict[int, int]:
    """Probe tag -> how many times its own instructions appear in the code.

    A probe in a loop is compiled into several copies (measured: three, for the loops
    of the kernel this was designed against), and "how many extra instructions run each
    time" is about one copy, not all of them.
    """
    copies: dict[int, int] = {}
    previous = None
    for op in code:
        if op.probe is not None and op.probe != previous:
            copies[op.probe] = copies.get(op.probe, 0) + 1
        previous = op.probe
    return copies


def _on_probes(
    added: Sequence[int],
    code: Sequence[Op],
    marks: Mapping[int, tuple[tuple[str, SiteKind], ...]],
    windows: Mapping[int, int],
    records: Mapping[str, Timeline],
) -> list[dict[str, Any]]:
    """One flag per declaration whose probe carries added stack instructions."""
    per_tag: dict[int, list[int]] = {}
    for i in added:
        if code[i].probe is not None:
            per_tag.setdefault(code[i].probe, []).append(i)
    flags = []
    for tag, these in per_tag.items():
        copies = max(1, windows.get(tag, 1))
        each = round(len(these) / copies, 1)
        for ref, kind in marks.get(tag, ()):
            executions = sum(_executions(timeline, ref) for timeline in records.values())
            flags.append(
                {
                    "level": "probe",
                    "declaration": f"probe.json:{ref}",
                    "probe": kind.value,
                    # Whether they run inside the span this probe bounds: see _OPENS.
                    "inside": kind in _OPENS,
                    "in_loop": any(code[i].in_loop for i in these),
                    "copies": copies,
                    "per_execution": each,
                    "executions": executions,
                    "total": round(each * executions),
                }
            )
    return sorted(flags, key=lambda flag: (-flag["total"], flag["declaration"], flag["probe"]))


def _elsewhere(
    added: Sequence[int],
    code: Sequence[Op],
    marks: Mapping[int, tuple[tuple[str, SiteKind], ...]],
) -> list[dict[str, Any]]:
    """One flag per (the two probes it is between, in a loop or not), with how many.

    Grouped rather than one flag per instruction: a reader acts on "14 of them, in the
    loop, between these two probes", and fourteen flags saying one each would bury the
    one place that matters.
    """
    groups: dict[tuple[int | None, int | None, bool], int] = {}
    for i in added:
        if code[i].probe is not None:
            continue
        key = (_probe_before(code, i), _probe_after(code, i), code[i].in_loop)
        groups[key] = groups.get(key, 0) + 1
    flags = []
    for (after, before, in_loop), count in groups.items():
        flags.append(
            {
                "level": "elsewhere",
                "count": count,
                "in_loop": in_loop,
                "between": [_named(after, marks), _named(before, marks)],
                "declaration": _bounded(after, before, marks),
            }
        )
    return sorted(flags, key=lambda flag: (-flag["count"], str(flag["between"])))


def _probe_before(code: Sequence[Op], i: int) -> int | None:
    return next((code[k].probe for k in range(i - 1, -1, -1) if code[k].probe is not None), None)


def _probe_after(code: Sequence[Op], i: int) -> int | None:
    return next(
        (code[k].probe for k in range(i + 1, len(code)) if code[k].probe is not None), None
    )


def _named(tag: int | None, marks: Mapping[int, tuple[tuple[str, SiteKind], ...]]) -> str | None:
    """How a sentence names the probe with this tag: its declarations and what it is.

    None when there is no probe on that side at all, which is a fact about the place
    and not a missing value: the instruction is before the first probe or after the
    last one.
    """
    if tag is None:
        return None
    these = marks.get(tag, ())
    if not these:
        return f"an unknown probe (tag {tag})"
    return ", ".join(f"probe.json:{ref} ({kind.value})" for ref, kind in these)


def _bounded(
    after: int | None,
    before: int | None,
    marks: Mapping[int, tuple[tuple[str, SiteKind], ...]],
) -> str | None:
    """The declaration these instructions belong to, or None.

    Only when the probe before is a declaration's begin and the probe after is that
    same declaration's end: then the instructions are inside that span, whatever else
    the compiler did with them. Anything looser over-attributes across unrelated
    regions.
    """
    for ref, kind in marks.get(after, ()):
        if kind in _OPENS and (ref, _ENDS[kind]) in marks.get(before, ()):
            return f"probe.json:{ref}"
    return None

