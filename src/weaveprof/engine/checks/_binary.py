"""The checks on the compiled kernel: structure and occupancy (Spec 4.4), and which
compiled instance is the profiled one (UI 2.4 item 9)."""

import re
from collections.abc import Sequence
from math import ceil
from typing import Any

from weaveprof.backends.base import Platform
from weaveprof.engine.checks._common import Evidence, _blocking, _executions, _Found, _problem
from weaveprof.engine.formats.feedback import Problem, Rejected
from weaveprof.engine.formats.records import TAG_CLOCK, TAG_CLOSE, TAG_END, TAG_OPEN
from weaveprof.engine.formats.vocab import Action, Check
from weaveprof.engine.frontends.base import InjectionPlan, Mark, SiteKind
from weaveprof.engine.model import Instance


def compiled_kernel(
    original: Sequence[Instance],
    instrumented: Sequence[Instance],
    plan: InjectionPlan,
    platform: Platform,
    *,
    observed_inst: Sequence[str] = (),
    observed_orig: Sequence[str] = (),
) -> tuple[Instance, Instance]:
    """The instrumented build's instance that holds this plan's probes, and the
    original build's instance of the same name, for the best architecture the
    device runs.

    Found by the probes' tags, not by the kernel's name: with `entry`, every
    instance of a library's kernel has that name and only the ones that run the
    probed function hold probes. And not every instance holding probes: another
    kernel may call an instrumented function too. The profiled one runs the entry
    function, so it also holds the entry anchor (the recorder's scope object
    writes it) or a probe in the entry function. The same code under the same
    name in several files (an object and the program it is linked into) is one
    instance. When multiple template instantiations carry probes, optional
    runtime-observed launch symbols (`observed_inst`, `observed_orig`) narrow
    candidates only if they identify one unique instance. Anonymous-namespace
    build-path hashes are normalized only when exact name matching finds none.
    Not exactly one: rejected with the candidates, never guessed.
    """
    tags = {_tag(site) for site in plan.sites}
    original = _fold_engines(original, platform)
    instrumented = _fold_engines(instrumented, platform)
    entry = [s for s in plan.scopes if s.is_kernel_entry]
    in_entry = {
        _tag(site)
        for site in plan.sites
        for e in entry
        if site.file == e.file and e.lines[0] <= site.line <= e.lines[1]
    }
    holding = [i for i in instrumented if i.probes & tags]
    runs_entry = [i for i in holding if TAG_OPEN in i.probes or i.probes & in_entry]
    ranked = [(_rank(i, platform), i) for i in runs_entry]
    best = min((rank for rank, _ in ranked if rank is not None), default=None)
    probed = [] if best is None else _distinct(i for rank, i in ranked if rank == best)
    if len(probed) > 1 and (observed_inst or observed_orig):
        probed = _narrow_by_observed(probed, observed_inst, observed_orig)
    if len(probed) != 1:
        others = _distinct(i for i in holding if i not in runs_entry)
        next_step = _NONE_NEXT if not probed else _NEXT
        raise Rejected(
            [_ambiguous(probed, "instrumented", others=others, scanned=instrumented)],
            next_step,
        )
    (chosen,) = probed
    same = _distinct(i for i in original if (i.name, i.arch) == (chosen.name, chosen.arch))
    if not same:
        chosen_norm = _normalize_symbol(chosen.name)
        same = _distinct(
            i
            for i in original
            if i.arch == chosen.arch and _normalize_symbol(i.name) == chosen_norm
        )
        if len(same) > 1 and observed_orig:
            orig_set = {s for s in observed_orig if s}
            narrowed = _distinct(i for i in same if i.name in orig_set)
            if len(narrowed) == 1:
                same = narrowed
    if len(same) != 1:
        next_step = _NONE_NEXT if not same else _NEXT
        raise Rejected(
            [_ambiguous(same, "original", chosen.name, scanned=original)],
            next_step,
        )
    return same[0], chosen


_ANON_MARKER = "_GLOBAL__N__"
_ANON_TMPXFT_RE = re.compile(
    r"^(?:(?:[0-9a-fA-F]{4,}_)?\d+_)?tmpxft_[0-9a-fA-F]+_[0-9a-fA-F]+_\d+_(.+)_[0-9a-fA-F]{6,}$"
)
_ANON_TMPXFT_NOTAIL_RE = re.compile(
    r"^(?:(?:[0-9a-fA-F]{4,}_)?\d+_)?tmpxft_[0-9a-fA-F]+_[0-9a-fA-F]+_\d+_(.+)$"
)
_ANON_STD_RE = re.compile(r"^(?:[0-9a-fA-F]{4,}_)?(\d+)_(.+)_[0-9a-fA-F]{6,}$")
_ANON_HEX_TAIL_RE = re.compile(r"^(?:(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{4,}_)?(.+)_[0-9a-fA-F]{6,}$")
_BARE_ANON_RE = re.compile(r"_GLOBAL__N__[0-9A-Za-z_]*?_[0-9a-fA-F]{6,}(?=$|[^0-9A-Za-z_])")
_ITANIUM_STD_SUBS = frozenset({"t", "a", "b", "s", "i", "o", "d"})


_ANON_STD_HEADER_RE = re.compile(r"^(?:[0-9a-fA-F]{4,}_)?(\d+)_(.+)$")


def _normalize_anon_body(body: str) -> str:
    """Strip at most one compiler-generated path/temp prefix and one trailing TU hash,
    preserving the entire source-file stem (including any hex-like tokens inside it)."""
    for pat in (_ANON_TMPXFT_RE, _ANON_TMPXFT_NOTAIL_RE):
        match = pat.match(body)
        if match is not None:
            return f"{_ANON_MARKER}<anon:{match.group(1)}>"
    hdr = _ANON_STD_HEADER_RE.match(body)
    if hdr is not None:
        declared_len = int(hdr.group(1))
        rest = hdr.group(2)
        if len(rest) == declared_len:
            return f"{_ANON_MARKER}<anon:{rest}>"
    std = _ANON_STD_RE.match(body)
    if std is not None:
        return f"{_ANON_MARKER}<anon:{std.group(2)}>"
    hex_tail = _ANON_HEX_TAIL_RE.match(body)
    if hex_tail is not None:
        return f"{_ANON_MARKER}<anon:{hex_tail.group(1)}>"
    if re.fullmatch(r"[0-9a-fA-F]{6,}", body):
        return f"{_ANON_MARKER}<anon>"
    if hdr is not None:
        return f"{_ANON_MARKER}<anon:{hdr.group(2)}>"
    return f"{_ANON_MARKER}<anon:{body}>"


def _read_itanium_source_name(name: str, pos: int, out: list[str]) -> int | None:
    """Read `<len><ident>` at `pos`; replace `_GLOBAL__N__...` with its canonical form."""
    n = len(name)
    if pos >= n or not name[pos].isdigit() or name[pos] == "0":
        return None
    num_end = pos
    while num_end < n and name[num_end].isdigit():
        num_end += 1
    seg_len = int(name[pos:num_end])
    seg_end = num_end + seg_len
    if seg_end > n:
        return None
    ident = name[num_end:seg_end]
    if ident.startswith(_ANON_MARKER) and len(ident) > len(_ANON_MARKER):
        out.append(_normalize_anon_body(ident[len(_ANON_MARKER) :]))
    else:
        out.append(name[pos:seg_end])
    return seg_end


def _scan_seq_id(name: str, pos: int, out: list[str], *, allow_upper: bool) -> int:
    """Read `<base36/digits>_` (Itanium substitution/template-param back-reference)."""
    n = len(name)
    cur = pos
    while cur < n and (
        name[cur].isdigit() or (allow_upper and "A" <= name[cur] <= "Z")
    ):
        cur += 1
    if cur < n and name[cur] == "_":
        cur += 1
    out.append(name[pos:cur])
    return cur


def _scan_itanium_nested(name: str, pos: int, out: list[str]) -> int:
    """Forward-parse Itanium `<nested-name>` body right after `N` through its closing `E`."""
    n = len(name)
    while pos < n and name[pos] in "rVKRO":
        out.append(name[pos])
        pos += 1
    while pos < n and name[pos] != "E":
        ch = name[pos]
        if ch.isdigit() and ch != "0":
            nxt = _read_itanium_source_name(name, pos, out)
            if nxt is None:
                out.append(name[pos:])
                return n
            pos = nxt
        elif ch == "I":
            out.append("I")
            pos = _scan_itanium_types(name, pos + 1, out, stop_at_e=True)
        elif ch in "BL":
            out.append(ch)
            pos += 1
        elif ch == "S":
            if pos + 1 < n and name[pos + 1] in _ITANIUM_STD_SUBS:
                out.append(name[pos : pos + 2])
                pos += 2
            else:
                out.append("S")
                pos = _scan_seq_id(name, pos + 1, out, allow_upper=True)
        elif ch == "T":
            out.append("T")
            pos = _scan_seq_id(name, pos + 1, out, allow_upper=False)
        elif ch in "CD" and pos + 1 < n:
            out.append(name[pos : pos + 2])
            pos += 2
        elif ch == "U" and pos + 1 < n:
            if name[pos + 1] == "l":
                out.append("Ul")
                pos = _scan_itanium_types(name, pos + 2, out, stop_at_e=True)
                pos = _scan_seq_id(name, pos, out, allow_upper=False)
            else:
                out.append(name[pos : pos + 2])
                pos = _scan_seq_id(name, pos + 2, out, allow_upper=False)
        elif ch.islower() and pos + 1 < n and name[pos + 1].islower():
            out.append(name[pos : pos + 2])
            pos += 2
        else:
            out.append(ch)
            pos += 1
    if pos < n and name[pos] == "E":
        out.append("E")
        pos += 1
    return pos


def _scan_itanium_one_type(name: str, pos: int, out: list[str]) -> int:
    """Forward-parse one Itanium type or template-arg token starting at `pos`."""
    n = len(name)
    if pos >= n:
        return pos
    ch = name[pos]
    if ch == "N":
        out.append("N")
        return _scan_itanium_nested(name, pos + 1, out)
    if ch == "I":
        out.append("I")
        return _scan_itanium_types(name, pos + 1, out, stop_at_e=True)
    if ch.isdigit() and ch != "0":
        nxt = _read_itanium_source_name(name, pos, out)
        if nxt is None:
            out.append(name[pos:])
            return n
        return nxt
    if ch == "L":
        out.append("L")
        pos += 1
        if name.startswith(("_Z", "__Z"), pos):
            z_len = 3 if name.startswith("__Z", pos) else 2
            out.append(name[pos : pos + z_len])
            pos += z_len
            if pos < n and name[pos] == "L":
                out.append("L")
                pos += 1
            return _scan_itanium_types(name, pos, out, stop_at_e=True)
        if pos < n and name[pos] != "E":
            pos = _scan_itanium_one_type(name, pos, out)
        while pos < n and name[pos] != "E":
            out.append(name[pos])
            pos += 1
        if pos < n and name[pos] == "E":
            out.append("E")
            pos += 1
        return pos
    if ch == "A":
        out.append("A")
        pos += 1
        if pos < n and name[pos].isdigit():
            pos = _scan_seq_id(name, pos, out, allow_upper=False)
            return _scan_itanium_one_type(name, pos, out)
        return pos
    if ch == "S":
        if pos + 1 < n and name[pos + 1] in _ITANIUM_STD_SUBS:
            out.append(name[pos : pos + 2])
            return pos + 2
        out.append("S")
        return _scan_seq_id(name, pos + 1, out, allow_upper=True)
    if ch == "T":
        out.append("T")
        return _scan_seq_id(name, pos + 1, out, allow_upper=False)
    if ch in "JFX":
        out.append(ch)
        return _scan_itanium_types(name, pos + 1, out, stop_at_e=True)
    if ch == "U" and pos + 1 < n and name[pos + 1] == "l":
        out.append("Ul")
        pos = _scan_itanium_types(name, pos + 2, out, stop_at_e=True)
        return _scan_seq_id(name, pos, out, allow_upper=False)
    if ch == "D" and pos + 1 < n:
        nxt_ch = name[pos + 1]
        if nxt_ch in "tT":
            out.append(name[pos : pos + 2])
            return _scan_itanium_types(name, pos + 2, out, stop_at_e=True)
        if nxt_ch == "F":
            end = pos + 2
            while end < n and name[end] != "_":
                end += 1
            if end < n:
                end += 1
            out.append(name[pos:end])
            return end
        out.append(name[pos : pos + 2])
        return pos + 2
    if ch in "PRKVOGr" or ch == "u":
        out.append(ch)
        return _scan_itanium_one_type(name, pos + 1, out)
    out.append(ch)
    return pos + 1


def _scan_itanium_types(name: str, pos: int, out: list[str], *, stop_at_e: bool) -> int:
    n = len(name)
    while pos < n:
        if stop_at_e and name[pos] == "E":
            out.append("E")
            return pos + 1
        pos = _scan_itanium_one_type(name, pos, out)
    return pos


def _normalize_bare_anon(name: str) -> str:
    out: list[str] = []
    pos = 0
    while True:
        idx = name.find(_ANON_MARKER, pos)
        if idx == -1:
            out.append(name[pos:])
            break
        match = _BARE_ANON_RE.match(name, idx)
        if match is not None:
            out.append(name[pos:idx])
            out.append(_normalize_anon_body(match.group(0)[len(_ANON_MARKER) :]))
            pos = match.end()
        else:
            out.append(name[pos : idx + len(_ANON_MARKER)])
            pos = idx + len(_ANON_MARKER)
    return "".join(out)


def _normalize_symbol(name: str) -> str:
    """Canonicalize compiler-generated anonymous-namespace path/TU hashes while
    preserving source file stems, enclosing namespaces, function names, and templates."""
    if _ANON_MARKER not in name:
        return name
    if name.startswith(("_Z", "__Z")):
        prefix_len = 3 if name.startswith("__Z") else 2
        out = [name[:prefix_len]]
        pos = prefix_len
        if pos < len(name) and name[pos] == "L":
            out.append("L")
            pos += 1
        _scan_itanium_types(name, pos, out, stop_at_e=False)
        return "".join(out)
    return _normalize_bare_anon(name)


def _narrow_by_observed(
    candidates: list[Instance],
    observed_inst: Sequence[str],
    observed_orig: Sequence[str],
) -> list[Instance]:
    """Narrow ambiguous probed instances using runtime-observed launch symbols.

    Returns the narrowed list only when it resolves to a single distinct instance;
    otherwise returns `candidates` unchanged so rejection reports all candidates.
    """
    inst_set = {s for s in observed_inst if s}
    orig_set = {s for s in observed_orig if s}
    if not inst_set and not orig_set:
        return candidates
    if inst_set:
        exact = _distinct(i for i in candidates if i.name in inst_set)
        if len(exact) == 1:
            return exact
        if len(exact) > 1:
            return candidates
        inst_norm = {_normalize_symbol(s) for s in inst_set}
        norm = _distinct(i for i in candidates if _normalize_symbol(i.name) in inst_norm)
        if len(norm) == 1:
            return norm
        if len(norm) > 1:
            return candidates
    if orig_set:
        # Cross-build matching against original launches normalizes across all candidates
        # rather than short-circuiting on exact string overlap.
        orig_norm = {_normalize_symbol(s) for s in orig_set}
        norm_o = _distinct(i for i in candidates if _normalize_symbol(i.name) in orig_norm)
        if len(norm_o) == 1:
            return norm_o
    return candidates


_NEXT = (
    "Tell the user which compiled kernels the probes ended up in; "
    "the tool measures one kernel and does not choose among several."
)

_NONE_NEXT = (
    "No compiled kernel matching this run's probes and target device architecture was found in "
    "the scanned build artifacts. Check target-architecture compiler flags, `run.json:/binary`, "
    "or confirm that JIT compiler cache directories are not redirected via environment variables "
    "outside the isolated `HOME`."
)


def _fold_engines(instances: Sequence[Instance], platform: Platform) -> list[Instance]:
    """One instance per logical kernel, where the compiler emits one binary per engine.

    A heterogeneous block runs its lanes on different engines, and the compiler may
    name each engine's binary after the kernel plus a suffix the description declares.
    Those binaries are one computation: their instruction counts add up, their probe
    tags unite, and the limits a launch must fit are the strictest of the group.
    """
    suffixes = platform.kernel_engine_suffixes
    if not suffixes:
        return list(instances)
    kept: list[Instance] = []
    groups: dict[tuple, list[tuple[str, Instance]]] = {}
    for i in instances:
        matched = next(((i.name[: -len(s)], s) for s in suffixes if i.name.endswith(s)), None)
        if matched is None:
            kept.append(i)
        else:
            base, suffix = matched
            groups.setdefault((base, i.arch, i.file), []).append((suffix, i))
    for (base, arch, file), tagged in groups.items():
        if len(tagged) == 1:
            kept.append(tagged[0][1])
            continue
        tagged.sort(key=lambda item: item[0])
        parts = [p for _s, p in tagged]
        instructions: dict[str, int] = {}
        for p in parts:
            for name, n in p.instructions.items():
                instructions[name] = instructions.get(name, 0) + n
        kept.append(Instance(
            file=file, name=base, arch=arch,
            registers=_max_known(p.registers for p in parts),
            shared=_max_known(p.shared for p in parts),
            instructions=instructions,
            probes=frozenset().union(*(p.probes for p in parts)),
            code=tuple(op for p in parts for op in p.code),
            engine_parts=tuple((s, dict(p.instructions)) for s, p in tagged),
            engine_resources=tuple((s, p.registers, p.shared) for s, p in tagged),
        ))
    return kept


def _max_known(values) -> int | None:
    """The strictest limit every engine really reported; None when any did not.

    An unmeasured resource is not a zero: folding `[32, None]` into 32 would report a
    measured limit for an engine that reported nothing, so the fold stays None unless
    every engine reported a number. An empty group has no limit to report either.
    """
    known = list(values)
    if not known or any(v is None for v in known):
        return None
    return max(known)


def _tag(site) -> int:
    return site.id | (0 if site.before else TAG_END)


def _rank(instance: Instance, platform: Platform) -> int | None:
    """Its place in the device's architectures; code for none of them never runs."""
    if instance.arch is None:  # the file does not say: it holds code for one architecture
        return len(platform.archs)
    return platform.archs.index(instance.arch) if instance.arch in platform.archs else None


def _distinct(instances) -> list[Instance]:
    seen: dict[Any, Instance] = {}
    for i in instances:
        key = (i.name, i.arch, i.registers, i.shared, tuple(sorted(i.instructions.items())))
        seen.setdefault((key, i.probes), i)
    return list(seen.values())


def _ambiguous(
    found: list[Instance],
    build: str,
    name: str | None = None,
    others: Sequence[Instance] = (),
    scanned: Sequence[Instance] = (),
) -> Problem:
    measured: dict[str, Any] = {}
    if not found:
        measured["binaries_scanned"] = len(scanned)
        measured["files_scanned"] = len({i.file for i in scanned})
    if build == "instrumented":
        if not found:
            what = (
                "0 compiled kernels hold this run's probes and run the entry function "
                "for a device-supported architecture"
            )
        else:
            what = (
                f"{len(found)} compiled kernels hold this run's probes and run the entry "
                "function, not exactly one"
            )
        # They call an instrumented function but hold neither the entry anchor nor a
        # probe of the entry function: other kernels, never the profiled one.
        measured["not_running_the_entry"] = [_named(i) for i in others]
    else:
        if not found:
            what = (
                "the original build has 0 compiled kernels matching the probed kernel's "
                "name and architecture"
            )
        else:
            what = f"the original build has {len(found)} compiled kernels named like the probed one"
    return _problem(
        Check.INPUT,
        what,
        Action.NONE,
        "agent",
        measured={
            "build": build,
            "name": name,
            "candidates": [_named(i) for i in found],
        }
        | measured,
        where="probe.json:/kernel",
    )


def _named(i: Instance) -> dict[str, Any]:
    return {"name": i.name, "arch": i.arch, "file": str(i.file)}


def _mark_observed_count(timeline: Any, mark: Mark) -> int:
    """Count runtime observations backing `mark` on one decoded `Timeline`."""
    if mark.kind == SiteKind.ISSUE:
        op_ref = mark.ref.removesuffix("/issue")
        return len(timeline.issues.get(op_ref, ()))
    return _executions(timeline, mark.ref)


def _mark_event_counts(timeline: Any, mark: Mark) -> dict[tuple[int, float], int]:
    """Count `(segment, endpoint_time_ns)` occurrences for one mark on a decoded `Timeline`.

    Uses `start` for begin marks, `end` for end marks, and `time` for issue marks so
    multiple marks attached to the same physical probe record share one key while
    distinct executions (across segments or at different times in one segment) and
    repeated same-timestamp events stay intact.
    """
    if mark.kind == SiteKind.ISSUE:
        rows = timeline.issues.get(mark.ref.removesuffix("/issue"))
        time_col = "time"
    elif mark.kind in (SiteKind.REGION_BEGIN, SiteKind.WAIT_BEGIN):
        rows = timeline.spans.get(mark.ref)
        time_col = "start"
    else:
        rows = timeline.spans.get(mark.ref)
        time_col = "end"
    if rows is None or not len(rows):
        return {}
    counts: dict[tuple[int, float], int] = {}
    for seg, ts in zip(rows["segment"].tolist(), rows[time_col].tolist(), strict=True):
        key = (int(seg), float(ts))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _site_observed_count(timeline: Any, site: Any) -> int:
    """Observed runtime executions of `site` on one decoded `Timeline`.

    Single-mark sites count directly; multi-mark shared sites take the per-`(segment,
    endpoint_time)` multiset union so marks sharing one physical record are counted
    once while split pairings across segments or distinct times all count.
    """
    if not site.marks:
        return 0
    if len(site.marks) == 1:
        return _mark_observed_count(timeline, site.marks[0])
    merged: dict[tuple[int, float], int] = {}
    for mark in site.marks:
        for key, mult in _mark_event_counts(timeline, mark).items():
            if mult > merged.get(key, 0):
                merged[key] = mult
    return sum(merged.values())


def _buffer_tag_counts(buf: Any) -> dict[int, int]:
    """Count non-system probe tags from a raw record buffer, if passed directly."""
    import numpy as np

    counts: dict[int, int] = {}
    opened = np.nonzero(buf.state != 0)[0]
    if not len(opened):
        return counts
    recs = buf.records
    if recs.ndim != 2:
        return counts
    for seg in opened.tolist():
        cnt = min(int(buf.count[seg]), recs.shape[1])
        if cnt <= 3:
            continue
        row = recs[seg]
        stop = cnt
        if (
            cnt >= 5
            and int(row[cnt - 2]["tag"]) == TAG_CLOSE
            and int(row[cnt - 1]["tag"]) == TAG_CLOCK
        ):
            stop = cnt - 2
        if stop <= 3:
            continue
        tags = row[3:stop]["tag"]
        uniq, freqs = np.unique(tags, return_counts=True)
        for raw_tag, freq in zip(uniq.tolist(), freqs.tolist(), strict=True):
            tag = int(raw_tag)
            if 0 < (tag & ~TAG_END) < TAG_CLOSE:
                counts[tag] = counts.get(tag, 0) + int(freq)
    return counts


def _observed_probe_counts(evidence: Evidence) -> dict[int, int]:
    """Aggregate runtime observation counts per probe tag across `evidence.records`.

    Decoded `Timeline` objects prove runtime execution of a site through its paired
    spans or async issues (never counting ambiguous unpaired records); raw record
    buffers, if supplied directly, are counted by exact non-system probe tag.
    """
    counts: dict[int, int] = {}
    if not evidence.records:
        return counts
    for item in evidence.records.values():
        if hasattr(item, "spans") and hasattr(item, "issues"):
            for site in evidence.plan.sites:
                seen = _site_observed_count(item, site)
                if seen > 0:
                    tag = _tag(site)
                    counts[tag] = counts.get(tag, 0) + seen
        elif hasattr(item, "records") and hasattr(item, "state") and hasattr(item, "count"):
            for tag, freq in _buffer_tag_counts(item).items():
                counts[tag] = counts.get(tag, 0) + freq
    return counts


_SCALAR_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("memory", ("LDG", "STG", "LDS", "STS", "LD", "ST")),
    ("atomic", ("ATOM", "RED")),
    ("shuffle", ("SHFL", "VOTE", "MATCH")),
)


def _scalar_families(
    original: Instance, instrumented: Instance, platform: Platform
) -> dict[str, dict[str, Any]]:
    """Summarize common non-matrix instruction families for scalar kernels."""
    main_set = set(platform.main_instructions)
    sync_set = set(platform.sync_instructions)
    stack_set = set(platform.stack_instructions)
    sync_by = {
        n: {"orig": original.instructions.get(n, 0), "inst": instrumented.instructions.get(n, 0)}
        for n in platform.sync_instructions
        if original.instructions.get(n, 0) or instrumented.instructions.get(n, 0)
    }
    families: dict[str, dict[str, Any]] = {
        "sync": {
            "orig": sum(v["orig"] for v in sync_by.values()),
            "inst": sum(v["inst"] for v in sync_by.values()),
            "by_instruction": sync_by,
        }
    }
    grouped: dict[str, dict[str, dict[str, int]]] = {name: {} for name, _ in _SCALAR_FAMILIES}
    all_mnemonics = sorted(set(original.instructions) | set(instrumented.instructions))
    for mnemonic in all_mnemonics:
        if mnemonic in main_set or mnemonic in sync_set or mnemonic in stack_set:
            continue
        orig_c = original.instructions.get(mnemonic, 0)
        inst_c = instrumented.instructions.get(mnemonic, 0)
        if not (orig_c or inst_c):
            continue
        for fam, prefixes in _SCALAR_FAMILIES:
            if mnemonic.startswith(prefixes):
                grouped[fam][mnemonic] = {"orig": orig_c, "inst": inst_c}
                break
    for fam, by_inst in grouped.items():
        families[fam] = {
            "orig": sum(v["orig"] for v in by_inst.values()),
            "inst": sum(v["inst"] for v in by_inst.values()),
            "by_instruction": by_inst,
        }
    return families


@_blocking
def structure(evidence: Evidence) -> _Found:
    """The main instructions are equal in number before and after. Also shown,
    never blocking: synchronization instruction counts (with an explicit warning
    when counts shift), scalar-family summaries when a kernel has zero main
    instructions (`coverage="none"`), and the plan's probes the instrumented
    kernel does not hold statically (cross-checked against runtime records so
    probes actually observed at runtime are separated from genuinely missing ones).

    What it cannot say, written down because a limit nobody wrote down gets read as
    coverage: it compares COUNTS of each mnemonic over the whole kernel, so a problem
    from here names the instruction and the two numbers and nothing about where those
    instructions came from - not a declaration, not a line. There is no `where` on it
    for that reason, rather than by omission. The instructions of the probes themselves
    are attributed to declarations, by the register-spill flags (`checks._stack`), which
    work from the instruction sequence instead of from counts; the extra instructions
    this check finds are usually not those, and placing them is not done yet.
    """
    original, instrumented = evidence.kernel
    counts = {
        name: (original.instructions.get(name, 0), instrumented.instructions.get(name, 0))
        for name in evidence.platform.main_instructions
    }
    observed = _observed_probe_counts(evidence)
    missing_probes: list[dict[str, Any]] = []
    static_unmatched_but_observed: list[dict[str, Any]] = []
    for s in evidence.plan.sites:
        tag = _tag(s)
        if tag in instrumented.probes:
            continue
        entry: dict[str, Any] = {
            "id": s.id,
            "file": s.file,
            "line": s.line,
            "before": s.before,
        }
        obs_count = observed.get(tag, 0)
        if obs_count > 0:
            static_unmatched_but_observed.append({**entry, "observed_count": obs_count})
        else:
            missing_probes.append(entry)
    orig_main = sum(o for o, _ in counts.values())
    inst_main = sum(i for _, i in counts.values())
    coverage = "none" if (orig_main == 0 and inst_main == 0) else "main_instructions"
    sync_instructions = {
        n: {
            "orig": original.instructions.get(n, 0),
            "inst": instrumented.instructions.get(n, 0),
        }
        for n in evidence.platform.sync_instructions
    }
    sync_changes = {
        n: {
            "orig": row["orig"],
            "inst": row["inst"],
            "delta": row["inst"] - row["orig"],
        }
        for n, row in sync_instructions.items()
        if row["orig"] != row["inst"]
    }
    warnings: list[str] = []
    orig_parts = dict(original.engine_parts)
    inst_parts = dict(instrumented.engine_parts)
    engine_mismatch = bool(
        (orig_parts or inst_parts) and set(orig_parts) != set(inst_parts)
    )
    partial_engine_one_sided: list[str] = []
    both_missing_engines: list[str] = []
    per_engine_diffs: list[tuple[str, str, int, int]] = []
    if orig_parts and inst_parts and not engine_mismatch:
        for suf in sorted(orig_parts):
            od, id_ = orig_parts[suf], inst_parts[suf]
            o_ok = any(v > 0 for v in od.values())
            i_ok = any(v > 0 for v in id_.values())
            if o_ok != i_ok:
                partial_engine_one_sided.append(suf)
            elif not o_ok and not i_ok:
                both_missing_engines.append(suf)
            for name in evidence.platform.main_instructions:
                oc, ic = od.get(name, 0), id_.get(name, 0)
                if oc != ic:
                    per_engine_diffs.append((suf, name, oc, ic))

    decoded = (
        any(v > 0 for v in original.instructions.values()),
        any(v > 0 for v in instrumented.instructions.values()),
    )
    if engine_mismatch:
        instruction_evidence = "engine_mismatch"
    elif partial_engine_one_sided or (decoded[0] != decoded[1]):
        instruction_evidence = "one_build_only"
    elif both_missing_engines and any(decoded):
        instruction_evidence = "partial_engines"
    elif all(decoded):
        instruction_evidence = "disassembled"
    elif not evidence.platform.disassembly_available:
        instruction_evidence = "unavailable_by_platform"
    else:
        instruction_evidence = "unavailable"
    if coverage == "none":
        warnings.append(
            "no platform main instructions were decoded from either build "
            f"(coverage=none, instruction_evidence={instruction_evidence}); "
            "structural parity did not constrain scalar computation"
        )
    if sync_changes:
        changed = ", ".join(
            f"{n} ({d['orig']} -> {d['inst']})" for n, d in sync_changes.items()
        )
        warnings.append(f"synchronization instruction counts changed between builds: {changed}")
    summary: dict[str, Any] = {
        "coverage": coverage,
        "instruction_evidence": instruction_evidence,
        "main_instructions": {
            "orig": orig_main,
            "inst": inst_main,
        },
        "by_instruction": {n: {"orig": o, "inst": i} for n, (o, i) in counts.items() if o or i},
        "sync_instructions": sync_instructions,
        "sync_changes": sync_changes,
        "warnings": warnings,
        "missing_probes": missing_probes,
        "static_unmatched_but_observed": static_unmatched_but_observed,
        "kernel": instrumented.name,
    }
    if coverage == "none":
        summary["scalar_families"] = _scalar_families(original, instrumented, evidence.platform)
    problems = [
        _problem(
            Check.STRUCTURE,
            f"the instrumented kernel has {i} {name} instructions, the original {o}; "
            "which declarations they belong to is not something this check can say",
            Action.NONE,
            "user",
            measured={"instruction": name, "orig": o, "inst": i},
        )
        for name, (o, i) in counts.items()
        if o != i
    ]
    reported_main = {n for n, (o, i) in counts.items() if o != i}
    for suf, name, oc, ic in per_engine_diffs:
        if name not in reported_main:
            problems.append(_problem(
                Check.STRUCTURE,
                f"engine {suf} has {ic} {name} instructions in the instrumented build, "
                f"{oc} in the original",
                Action.NONE,
                "user",
                measured={"engine": suf, "instruction": name, "orig": oc, "inst": ic},
            ))
    if instruction_evidence == "engine_mismatch":
        problems.append(_problem(
            Check.STRUCTURE,
            "the two builds do not contain the same compiled engine binaries",
            Action.NONE,
            "user",
            measured={"orig_engines": sorted(orig_parts), "inst_engines": sorted(inst_parts)},
        ))
    elif instruction_evidence == "one_build_only":
        problems.append(_problem(
            Check.STRUCTURE,
            "only one of the two builds could be disassembled, so the instruction counts "
            "are not comparable: structural parity is unverified",
            Action.NONE,
            "user",
            measured={
                "original_decoded": decoded[0],
                "instrumented_decoded": decoded[1],
                **({"engines": partial_engine_one_sided} if partial_engine_one_sided else {}),
            },
        ))
    elif instruction_evidence == "partial_engines":
        problems.append(_problem(
            Check.STRUCTURE,
            "one or more compiled engines could not be disassembled in either build, "
            "so structural parity is incomplete",
            Action.NONE,
            "user",
            measured={"missing_engines": both_missing_engines},
        ))
    elif instruction_evidence == "unavailable":
        problems.append(_problem(
            Check.STRUCTURE,
            "neither build could be disassembled, so structural parity is unverified",
            Action.NONE,
            "user",
            measured={"original_decoded": False, "instrumented_decoded": False},
        ))
    then = (
        "Tell the user which main instructions the probes changed: the instrumented "
        "kernel is not the same computation, and moving probes is the user's call."
    )
    return summary, problems, then


@_blocking
def occupancy(evidence: Evidence) -> _Found:
    """Each compute unit still fits as many CTAs as before.

    The block size and the shared memory the launch adds (dynamic, the same for
    both builds and not in the compiled file) are the recorded launch's: the
    recorder writes them on the device, so no collector is needed.
    """
    original, instrumented = evidence.kernel
    launch = next((t for t in evidence.records.values() if all(t.block)), None)
    if launch is None or launch.dynamic_shared is None:
        problem = _problem(
            Check.OCCUPANCY,
            "how many CTAs fit cannot be worked out: the records give no block size",
            Action.NONE,
            "user",
        )
        return {"ctas_per_sm": None}, [problem], _OCCUPANCY_NEXT
    block, dynamic = launch.block, launch.dynamic_shared
    threads = block[0] * block[1] * block[2]
    fits = [
        _fits(
            evidence.platform, threads, k.registers,
            k.shared + dynamic if k.shared is not None else None,
        )
        for k in (original, instrumented)
    ]
    before, after = (min(f.values()) for f in fits)
    used = {w: (getattr(original, w), getattr(instrumented, w)) for w in ("registers", "shared")}
    orig_res = {s: (r, sh) for s, r, sh in original.engine_resources}
    inst_res = {s: (r, sh) for s, r, sh in instrumented.engine_resources}
    asym_engines: dict[str, list[str]] = {"registers": [], "shared": []}
    if orig_res or inst_res:
        for suf in sorted(set(orig_res) | set(inst_res)):
            o_r, o_s = orig_res.get(suf, (None, None))
            i_r, i_s = inst_res.get(suf, (None, None))
            if (o_r is None) != (i_r is None):
                asym_engines["registers"].append(suf)
            if (o_s is None) != (i_s is None):
                asym_engines["shared"].append(suf)
    evidence_kind = {
        w: (
            "one_build_only" if asym_engines[w]
            else "measured" if o is not None and i is not None
            else "not_reported_by_toolchain" if o is None and i is None
            else "one_build_only"
        )
        for w, (o, i) in used.items()
    }
    summary: dict[str, Any] = {
        "ctas_per_sm": {"orig": before, "inst": after},
        **{w: {"orig": o, "inst": i} for w, (o, i) in used.items()},
        "dynamic_shared": dynamic,
        "resource_evidence": evidence_kind,
        "limits_applied": {"orig": sorted(fits[0]), "inst": sorted(fits[1])},
    }
    if any(kind == "not_reported_by_toolchain" for kind in evidence_kind.values()):
        summary["resource_note"] = (
            "the compiled image reports no per-thread register allocation or on-chip "
            "memory reservation for this architecture; residency is bounded by the "
            "device description's thread and CTA limits, not by a measured resource"
        )
    # The counts are exact: fewer is fewer, and it is what grew. An asymmetric missing
    # resource or zero residency is never allowed to pass silently.
    grew = [
        (w, o, i) for w, (o, i) in used.items()
        if o is not None and i is not None and i > o
    ] if after < before else []
    problems = [
        _problem(
            Check.OCCUPANCY,
            f"the instrumented kernel uses more {what} ({o} before, {i} after): "
            f"{after} CTAs fit on a compute unit, {before} before",
            Action.NONE,
            "user",
            measured={
                "resource": what,
                "orig": o,
                "inst": i,
                "ctas_per_sm": summary["ctas_per_sm"],
            },
        )
        for what, o, i in grew
    ]
    for what, kind in evidence_kind.items():
        if kind == "one_build_only":
            o, i = used[what]
            problems.append(_problem(
                Check.OCCUPANCY,
                f"only one build reported {what} ({o} before, {i} after): "
                "residency cannot be compared safely",
                Action.NONE,
                "user",
                measured={
                    "resource": what,
                    "orig": o,
                    "inst": i,
                    "ctas_per_sm": summary["ctas_per_sm"],
                },
            ))
    if orig_res and inst_res:
        for suf in sorted(set(orig_res) & set(inst_res)):
            o_r, o_s = orig_res[suf]
            i_r, i_s = inst_res[suf]
            o_fit = min(_fits(
                evidence.platform, threads, o_r,
                o_s + dynamic if o_s is not None else None,
            ).values())
            i_fit = min(_fits(
                evidence.platform, threads, i_r,
                i_s + dynamic if i_s is not None else None,
            ).values())
            if i_fit < o_fit or i_fit <= 0:
                problems.append(_problem(
                    Check.OCCUPANCY,
                    f"engine {suf} residency dropped ({o_fit} -> {i_fit} CTAs per compute unit)",
                    Action.NONE,
                    "user",
                    measured={"engine": suf, "orig": o_fit, "inst": i_fit},
                ))
    if (after < before or before <= 0 or after <= 0) and not problems:
        problems.append(_problem(
            Check.OCCUPANCY,
            f"residency dropped or became non-positive ({before} -> {after} CTAs per compute unit)",
            Action.NONE,
            "user",
            measured={"ctas_per_sm": summary["ctas_per_sm"]},
        ))
    return summary, problems, _OCCUPANCY_NEXT


_OCCUPANCY_NEXT = (
    "Tell the user that the probes changed how many CTAs fit on a compute unit, "
    "and by which resource; the measurement would not be of the same kernel."
)


def _fits(
    platform: Platform, threads: int, registers: int | None, shared: int | None
) -> dict[str, int]:
    """How many CTAs fit on one compute unit, by each limit that was really measured."""
    unit, warp = platform.unit, platform.warp_size
    warps = ceil(threads / warp)
    limits = {
        "threads": unit.threads // (warps * warp),
        "ctas": unit.ctas,
    }
    if registers is not None:
        per_warp = ceil(registers * warp / unit.register_unit) * unit.register_unit
        limits["registers"] = (unit.registers // per_warp) // warps if per_warp else unit.ctas
    if shared is not None:
        per_cta = ceil((shared + unit.shared_reserved) / unit.shared_unit) * unit.shared_unit
        limits["shared"] = unit.shared // per_cta if per_cta else unit.ctas
    return limits
