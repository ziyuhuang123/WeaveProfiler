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
import re
from collections.abc import Mapping, Sequence
from typing import Any

from weaveprof.engine.checks._common import Evidence, _executions
from weaveprof.engine.formats.records import TAG_END
from weaveprof.engine.frontends.base import SiteKind
from weaveprof.engine.model import Op, Timeline

# The probes that open a span: an instruction of one of these runs inside the span it
# opens, while an end probe's (and an issue's, which opens nothing) runs outside it.
# The rule is the one measured while this was designed (design note 1, part A).
_OPENS = (SiteKind.REGION_BEGIN, SiteKind.WAIT_BEGIN)
_ENDS = {SiteKind.REGION_BEGIN: SiteKind.REGION_END, SiteKind.WAIT_BEGIN: SiteKind.WAIT_END}


_COMPILING_RE = re.compile(
    r"Compiling\s+(?:entry\s+)?function\s+"
    r"(?:['\"`]([^'\"`]+)['\"`]|(.+?))"
    r"(?:\s+for\s+['\"`]?([A-Za-z0-9_.-]+)['\"`]?)?\s*$",
    re.IGNORECASE,
)
_FUNC_PROPS_RE = re.compile(
    r"Function\s+properties\s+for\s+"
    r"(?:['\"`]([^'\"`]+)['\"`]|(.+?)(?:\s*:\s*(?=\d+\s+bytes?\b|$)|\s*$))",
    re.IGNORECASE,
)
_SPILL_BYTES_RE = re.compile(
    r"(\d+)\s+bytes?\s+stack\s+frame\s*,\s*"
    r"(\d+)\s+bytes?\s+spill\s+stores\s*,\s*"
    r"(\d+)\s+bytes?\s+spill\s+loads\b",
    re.IGNORECASE,
)


def parse_build_log_spills(
    log_text: str | None,
    kernel_name: str,
    *,
    arch: str | None = None,
    short_name: str | None = None,
) -> dict[str, Any] | None:
    """Parse compiler stack-frame and spill-byte statistics for `kernel_name` from a build log.

    Returns `{stack_frame_bytes, spill_stores_bytes, spill_loads_bytes, total_bytes, arch,
    function}` when a unique entry matches, or `None` when the log carries no matching stats.
    """
    if not log_text or not kernel_name:
        return None
    records_found: list[dict[str, Any]] = []
    current_arch: str | None = None
    current_func: str | None = None
    for line in log_text.splitlines():
        if m := _COMPILING_RE.search(line):
            current_func = (m.group(1) or m.group(2)).strip()
            current_arch = m.group(3)
        elif m := _FUNC_PROPS_RE.search(line):
            current_func = (m.group(1) or m.group(2)).strip()
        if m := _SPILL_BYTES_RE.search(line):
            if current_func is None:
                continue
            frame_b, stores_b, loads_b = int(m.group(1)), int(m.group(2)), int(m.group(3))
            records_found.append(
                {
                    "function": current_func,
                    "arch": current_arch,
                    "stack_frame_bytes": frame_b,
                    "spill_stores_bytes": stores_b,
                    "spill_loads_bytes": loads_b,
                    "total_bytes": stores_b + loads_b,
                }
            )
            current_func = None
    if not records_found:
        return None

    def _pick(cands: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
        if not cands:
            return None
        if arch:
            arch_hits = [c for c in cands if c["arch"] == arch]
            return dict(arch_hits[-1]) if arch_hits else None
        return dict(cands[-1])

    exact = [r for r in records_found if r["function"] == kernel_name]
    if exact:
        return _pick(exact)

    if short_name:
        short_hits = [
            r
            for r in records_found
            if _has_short_name(r["function"], short_name) and (not arch or r["arch"] == arch)
        ]
        distinct_funcs = {r["function"] for r in short_hits}
        if len(distinct_funcs) == 1:
            return _pick(short_hits)
    return None


_SPILL_KEYS = ("stack_frame_bytes", "spill_stores_bytes", "spill_loads_bytes", "total_bytes")


def _read_itanium_ident(name: str, pos: int) -> tuple[str | None, int]:
    """Read `<len><ident>` starting at `pos`; return `(ident, next_pos)` or `(None, pos)`."""
    n = len(name)
    if pos >= n or not name[pos].isdigit() or name[pos] == "0":
        return None, pos
    j = pos
    while j < n and name[j].isdigit():
        j += 1
    seg_len = int(name[pos:j])
    if j + seg_len > n:
        return None, j
    return name[j : j + seg_len], j + seg_len


def _skip_itanium_group(name: str, pos: int) -> int:
    """Skip balanced Itanium group (`I...E`, `N...E`, `L...E`, etc.) starting right after opener."""
    n = len(name)
    depth = 1
    while pos < n and depth > 0:
        ch = name[pos]
        if ch.isdigit() and ch != "0":
            j = pos
            while j < n and name[j].isdigit():
                j += 1
            prev = name[pos - 1] if pos > 0 else ""
            is_non_ident = prev in "AST" or (
                pos >= 2 and name[pos - 2] == "L" and prev.islower()
            )
            seg_len = int(name[pos:j])
            pos = j + seg_len if (not is_non_ident and j + seg_len <= n) else j
        elif ch == "L" and pos + 1 < n and name[pos + 1].islower():
            # Primitive literal (`L<builtin>[n]<value>E`, e.g. `Li2E`, `Lin2E`, `Lf3f800000E`).
            end_lit = name.find("E", pos + 2)
            pos = end_lit + 1 if end_lit != -1 else n
        elif name.startswith(("Ul", "Dt", "DT"), pos):
            depth += 1
            pos += 2
        elif ch in "NILXJF":
            depth += 1
            pos += 1
        elif ch == "E":
            depth -= 1
            pos += 1
        elif ch == "S":
            if pos + 1 < n and name[pos + 1] in "tabsiod":
                pos += 2
            else:
                pos += 1
                while pos < n and name[pos] != "_":
                    pos += 1
                pos += pos < n
        elif ch == "T":
            pos += 1
            while pos < n and name[pos] != "_":
                pos += 1
            pos += pos < n
        else:
            pos += 1
    return pos


def _itanium_base_name(func_name: str) -> str | None:
    """Extract the function base name (last scope identifier before templates/params)."""
    pos = 3 if func_name.startswith("__Z") else 2
    n = len(func_name)
    if pos < n and func_name[pos] == "L":
        pos += 1
    if pos >= n:
        return None
    if func_name[pos] != "N":
        ident, _ = _read_itanium_ident(func_name, pos)
        return ident
    pos += 1
    while pos < n and func_name[pos] in "rVKRO":
        pos += 1
    last_ident: str | None = None
    while pos < n and func_name[pos] != "E":
        ch = func_name[pos]
        if ch.isdigit() and ch != "0":
            ident, pos = _read_itanium_ident(func_name, pos)
            if ident is None:
                return None
            last_ident = ident
        elif ch == "I":
            pos = _skip_itanium_group(func_name, pos + 1)
        elif ch == "B":
            _, pos = _read_itanium_ident(func_name, pos + 1)
        elif ch == "L":
            pos += 1
        elif ch == "S":
            if pos + 1 < n and func_name[pos + 1] in "tabsiod":
                pos += 2
            else:
                pos += 1
                while pos < n and func_name[pos] != "_":
                    pos += 1
                pos += pos < n
        elif ch == "T":
            pos += 1
            while pos < n and func_name[pos] != "_":
                pos += 1
            pos += pos < n
        elif ch in "CD" and pos + 1 < n and func_name[pos + 1] in "01235":
            pos += 2
        elif func_name.startswith("Ul", pos):
            pos = _skip_itanium_group(func_name, pos + 2)
            while pos < n and func_name[pos] != "_":
                pos += 1
            pos += pos < n
            last_ident = None
        else:
            pos += 1
    return last_ident


def _plain_base_name(func_name: str) -> str | None:
    """Extract the function base name from a plain or demangled C++ signature."""
    head = func_name.split("(", 1)[0].strip()
    if not head:
        return None
    # Strip balanced `<...>` template argument lists outside identifiers.
    out: list[str] = []
    depth = 0
    for ch in head:
        if ch == "<":
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
        elif depth == 0:
            out.append(ch)
    cleaned = "".join(out).strip()
    if not cleaned:
        return None
    tail = cleaned.split()[-1].rsplit("::", 1)[-1].lstrip("*&")
    return tail if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tail) else None


def _has_short_name(func_name: str, short_name: str) -> bool:
    """True iff `short_name` equals the function's own base name (excluding namespaces/params)."""
    base = (
        _itanium_base_name(func_name)
        if func_name.startswith(("_Z", "__Z"))
        else _plain_base_name(func_name)
    )
    return base == short_name


def spill_summary(
    evidence: Evidence,
    flags: Sequence[Mapping[str, Any]] | None = None,
    *,
    orig_build_log: str | None = None,
    inst_build_log: str | None = None,
) -> dict[str, Any]:
    """Correlate compiler build-log spill bytes with heuristic stack-instruction flags."""
    original, instrumented = evidence.kernel
    resolved_flags = stack_flags(evidence) if flags is None else tuple(flags)
    code_analyzed = bool(
        evidence.platform.stack_instructions and original.code and instrumented.code
    )

    orig_parsed = parse_build_log_spills(
        orig_build_log, original.name, arch=original.arch, short_name=evidence.probe.kernel
    )
    inst_parsed = parse_build_log_spills(
        inst_build_log, instrumented.name, arch=instrumented.arch, short_name=evidence.probe.kernel
    )
    orig_bytes = {k: orig_parsed[k] for k in _SPILL_KEYS} if orig_parsed else None
    inst_bytes = {k: inst_parsed[k] for k in _SPILL_KEYS} if inst_parsed else None
    build_log_available = bool(orig_bytes and inst_bytes)
    delta_bytes = (
        {k: inst_bytes[k] - orig_bytes[k] for k in _SPILL_KEYS}
        if orig_bytes and inst_bytes
        else None
    )

    loop_flags = sum(1 for f in resolved_flags if f.get("in_loop"))
    total_flags = len(resolved_flags)
    severity = "none"
    recommendation: str | None = None
    if orig_bytes and inst_bytes and delta_bytes:
        delta_total = delta_bytes["total_bytes"]
        if delta_total > 0 and (
            loop_flags > 0 or (orig_bytes["total_bytes"] == 0 and not code_analyzed)
        ):
            severity = "high"
            where = " inside a hot loop" if loop_flags > 0 else ""
            recommendation = (
                f"Instrumentation introduced stack spills{where} "
                f"(original {orig_bytes['total_bytes']} B -> instrumented "
                f"{inst_bytes['total_bytes']} B, +{delta_total} B); "
                "consider trimming secondary probes or splitting into multi-pass profiling."
            )
        elif delta_total > 0 or total_flags > 0:
            severity = "low"
    elif total_flags > 0:
        severity = "low"

    out: dict[str, Any] = {
        "analysis_available": build_log_available or code_analyzed,
        "build_log_available": build_log_available,
        "original_spill_bytes": orig_bytes,
        "instrumented_spill_bytes": inst_bytes,
        "delta_spill_bytes": delta_bytes,
        "loop_flags": loop_flags,
        "total_flags": total_flags,
        "attribution": "heuristic",
        "severity": severity,
    }
    if recommendation is not None:
        out["recommendation"] = recommendation
    return out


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
                    "attribution": "heuristic",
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
                "attribution": "heuristic",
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

