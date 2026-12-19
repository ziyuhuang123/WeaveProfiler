"""Capability: turn raw records into a timeline and its numbers (Spec 4.1 item 5).

Responsible for: pairing the begin and end of each region; pairing each wait
of an async operation with its issue, within a warp and across warps;
grouping warps by the regions they actually executed; the software metrics
of the summary.
Not responsible for: judging the result (checks) or showing it (export).

Numbers with a provable bound are asserted, not printed. Where the way a
number was computed proves a limit on it -- a percentage of a whole that
contains it, a part that cannot outgrow its whole, counts that must add up to
a total -- this module raises `Impossible` instead of writing the number out.
The point of this tool is that the picture and the numbers do not lie, so it
checks its own arithmetic before anyone reads it.

Everything is array arithmetic: one kernel can write more than ten million
records. Metrics live in one table, name to function; adding a metric is
adding a function (Spec 9).

How records become times: each warp's records carry its SM's cycle counter;
its entry and exit anchors carry both the cycle counter and the global
timer, so each warp gets its own straight line from cycles to nanoseconds.
Where the rate (ns per cycle) of a warp comes from, in this order:
1. its own two anchors;
2. without an exit anchor (its segment filled up, or the kernel stopped it):
   the warps of one SM read one cycle counter, so the entry anchors of all
   warps that started on its SM lie on one line, and its slope is the rate.
   Only with at least three of them, spread over at least 10 us (the global
   timer measured moved in 32 ns steps);
3. otherwise the median of the warps that got one of the two above, and the
   warp is counted as having an unreliable rate;
4. nothing measured at all: 1 ns per cycle, said as such.
Each warp keeps where its rate came from (`rate_from`); the summary counts them.

How a region pairs up: in one warp, a begin and the end right after it make
one execution. Anything else (a begin with no end, two begins in a row) is
counted as unpaired and left out. Regions nest but do not cross (UI 2.4
rule 7), which is what makes "the region a region is directly inside"
well defined.
"""

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.formats import records
from weaveprof.formats.feedback import Problem
from weaveprof.formats.probe import (
    ProbeSpec,
    WarpRoleState,
    expand_warp_roles,
    resolve_warp_roles,
)
from weaveprof.formats.vocab import Action, Check
from weaveprof.frontends.base import InjectionPlan, RecorderConstants, SiteKind
from weaveprof.model import (
    RATE_NONE,
    RATE_OTHERS,
    RATE_OWN,
    RATE_SM_FIT,
    CaptureData,
    Timeline,
    bimodal_empty_stats,
    local_async_ctas,
    warp_anchor_sets,
)

END = 0x8000_0000
_FIRST = 3  # records 0..2 of a segment: header, entry anchor, its cycle counter
WARP = np.dtype(
    [
        ("segment", "<i8"),
        ("cta", "<i8"),
        ("warp", "<i8"),
        ("sm", "<i8"),
        ("start", "<f8"),
        ("end", "<f8"),
        ("closed", "?"),
        ("lost", "<i8"),
        ("records", "<i8"),
        ("launches", "<i8"),
        ("unwrapped", "?"),
        ("stale", "?"),
        ("start_cycles", "<i8"),
        ("rate", "<f8"),
        ("rate_from", "<i1"),
    ]
)
_FIT_MIN_WARPS = 3
_FIT_MIN_SPAN_NS = 10_000.0
_GLOBAL_TIMER_STEP_NS = 32.0
# Two warps calibrate independently against a 32 ns quantized global timer, so their
# decoded timestamps can sit up to two timer steps apart around a tick boundary.
_CROSS_WARP_JITTER_NS = 2.0 * _GLOBAL_TIMER_STEP_NS
SPAN = np.dtype(
    [("segment", "<i8"), ("start", "<f8"), ("end", "<f8"), ("slot", "<u4"), ("parent", "<i8")]
)
NEST = np.dtype(
    [("ref", "<i8"), ("segment", "<i8"), ("start", "<f8"), ("end", "<f8"), ("parent", "<i8")]
)
ISSUE = np.dtype([("segment", "<i8"), ("time", "<f8"), ("slot", "<u4")])
_PAIRS = {
    SiteKind.REGION_BEGIN: SiteKind.REGION_END,
    SiteKind.WAIT_BEGIN: SiteKind.WAIT_END,
}


class Impossible(Exception):
    """A number this module computed lies outside a bound its own arithmetic proves.

    Raised, never written into the summary. A bound that is provable is a statement
    about the engine, so breaking one means the engine is broken and not that the
    input was bad -- and this exception is the one place entitled to say so. It
    carries its own `Problem` and its own `next`, and `pipeline.profile` routes it
    (`except decode.Impossible`, before the catch-all) so that the sentence comes
    from here. It used to be said by that catch-all for every exception, which could
    not know it; that handler now claims nothing, and the claim moved here, where it
    is true. Still code 3, and still not a `Rejected`: nothing about the input needs
    changing.

    The numbers are carried twice on purpose: formatted into the message, because a
    run that prints only "impossible" costs the next reader the whole derivation
    again, and as numbers in `measured`, so that reader does not have to parse them
    back out of prose.

    `check=ENVIRONMENT` is borrowed, and this is the THIRD place that borrows it:
    a vendor module's missing-collection problem and `pipeline`'s catch-all are
    the other two, and the three borrow it for three different reasons. There the
    fact really is about the surroundings of the run; in the catch-all it is borrowed
    because nothing can be known at all. Here is the sharpest of the three: this step
    KNOWS the cause -- the engine's own arithmetic broke -- and borrows a value that
    says "surroundings" only because `Check` has no value for "the engine itself".
    Not "borrowed because unknown" but "borrowed although known", which is what makes
    this site the argument for adding that value (after the first version).

    `who="user"` is NOT borrowed here, unlike in the catch-all: an engine that broke
    its own bound cannot be fixed by an agent changing its input, so a person is
    genuinely the one to tell. `action=NONE` is true as well -- the engine suggests
    nothing -- since what has to change is the engine.
    """

    def __init__(self, what: str, measured: dict[str, Any] | None = None) -> None:
        super().__init__(what)
        self.measured = measured or {}

    def problem(self) -> Problem:
        """The one problem this failure is reported as."""
        return Problem(
            check=Check.ENVIRONMENT,
            what=f"the engine broke a bound its own arithmetic proves: {self}",
            measured=self.measured,
            action=Action.NONE,
            who="user",
        )

    @property
    def next(self) -> str:
        """What to do about it: the one sentence feedback.json ends with."""
        return (
            "Tell the user the engine broke a bound its own arithmetic proves, so none "
            "of this run's numbers are used; the numbers behind it are in `measured`. "
            "Changing the input will not help."
        )


# How much slack the bounds below allow. Their sums run over millions of records, so
# the last bits differ; the one break of these bounds we have seen was four orders of
# magnitude (a group reporting 1640617.6% waiting), not one part in a million.
_SLACK = 1e-6


def _kept(value: float) -> float | str:
    """A number for `measured`, or the word for it when it is not finite.

    [measured, pydantic 2.14.4] `model_dump_json` writes a non-finite float as `null`,
    and the file still parses, so a reader sees `"part": null` and cannot tell whether
    the number was missing or was `nan`. The word survives, and arithmetic on a word
    fails where someone does it, which is visible; `null` is not. Of the three ways
    this could have gone -- invalid JSON, a silent `null`, or an exception while
    writing the report -- the measured one is the middle, and it is the one that does
    not announce itself.
    """
    return value if math.isfinite(value) else str(value)  # "nan", "inf", "-inf"


def _at_most(part: float, whole: float, what: str, where: str = "") -> None:
    """`part` cannot exceed `whole`, by the way both were computed."""
    part, whole = float(part), float(whole)
    if part <= whole + abs(whole) * _SLACK + _SLACK:
        return
    times = f", {part / whole:.6g}x" if whole else ""
    measured: dict[str, Any] = {
        "bound": "at_most",
        "part": _kept(part),
        "whole": _kept(whole),
        "over_by": _kept(part - whole),
    }
    if whole:
        measured["times"] = _kept(part / whole)
    if where:
        measured["where"] = where
    measured["slack"] = _SLACK
    raise Impossible(
        f"{what}{f' ({where})' if where else ''}: {part:.6g} is more than {whole:.6g} "
        f"(over by {part - whole:.6g}{times})",
        measured,
    )


def _at_least(value: float, floor: float, what: str, where: str = "") -> None:
    """`value` cannot fall below `floor`, by the way both were computed."""
    value, floor = float(value), float(floor)
    if value >= floor - abs(floor) * _SLACK - _SLACK:
        return
    measured: dict[str, Any] = {
        "bound": "at_least",
        "value": _kept(value),
        "floor": _kept(floor),
        "under_by": _kept(floor - value),
    }
    if where:
        measured["where"] = where
    measured["slack"] = _SLACK
    raise Impossible(
        f"{what}{f' ({where})' if where else ''}: {value:.6g} is below {floor:.6g} "
        f"(under by {floor - value:.6g})",
        measured,
    )


def _many(n: int, word: str) -> str:
    """ "1 warp", "2 warps". These strings are read when something has gone wrong."""
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _exactly(got: int, want: int, what: str, where: str = "") -> None:
    """Parts that must add up to a whole, by the way they were counted."""
    if got == want:
        return
    # No slack: this one compares integers for equality, so there is no threshold to
    # report. The other two allow `_SLACK`, and a reader cannot see that from the
    # sentence, which is why they carry it and this one must not.
    measured: dict[str, Any] = {"bound": "exactly", "got": got, "want": want, "off_by": got - want}
    if where:
        measured["where"] = where
    raise Impossible(
        f"{what}{f' ({where})' if where else ''}: {got} instead of {want} (off by {got - want})",
        measured,
    )


def read_timeline(
    records_file: Path, constants: RecorderConstants, plan: InjectionPlan
) -> Timeline:
    """Decode one GPU's record buffer. Unpaired or out-of-order records are
    counted in the timeline, not raised: judging them is the records check's."""
    raw = records_file.read_bytes()
    buffer = records.split(raw, constants.segment_log2, constants.n_segments)
    return timeline_of(buffer, constants.warps_per_cta, plan)


def timeline_of(buffer: records.Buffer, warps_per_cta: int, plan: InjectionPlan) -> Timeline:
    """One GPU's records, decoded into its timeline (Spec 4.1 item 5).

    Does: give every warp that opened a segment its own line from cycles to nanoseconds
    (where a rate can come from is the ordered list in this module's docstring); pair
    each region's begin with its end, and each wait of an async operation with its
    issue, within a warp and across warps; group the warps by the declarations they
    actually executed; and work out the software numbers of the summary.
    Does not: judge any of it (`checks`) or show it (`export`). Where the arithmetic
    proves a bound on a number it raises `Impossible` rather than writing the number
    out, which is this module's rule and applies here like everywhere in it.

    `warps_per_cta` is the recorded launch's, as the recorder wrote it down, and it is
    the only thing that turns a segment's number into a CTA and a warp within it: a
    segment is one warp, and nothing in the buffer says which CTA it belonged to.
    """
    opened = np.nonzero(buffer.state != 0)[0]
    flat = buffer.records.reshape(-1)
    size = buffer.records.shape[1]
    base = opened * size
    count = _record_count(buffer, opened)
    # Closed with its exit anchor: the last two records are the anchor and its cycle count. A
    # full segment is marked closed too, but has no room for them: its last records are probes.
    last = base + np.maximum(count - 1, 2)
    closed = (
        (count >= _FIRST + 2)
        & (flat["tag"][last - 1] == records.TAG_CLOSE)
        & (flat["tag"][last] == records.TAG_CLOCK)
    )
    # Each warp's line from cycles to ns: the entry anchor and, if there is one, the exit anchor.
    # The global timer counts ns since the epoch (about 1.8e18): subtract the earliest entry as
    # integers first, or a float64 would keep it only to the nearest 256 ns.
    wall0 = flat["clock"][base + 1].astype(np.int64)
    origin = wall0.min() if len(opened) else 0
    t0 = (wall0 - origin).astype(np.float64)
    t1 = np.where(closed, flat["clock"][last - 1].astype(np.int64) - origin, 0).astype(np.float64)
    c0 = flat["clock"][base + 2].astype(np.int64)
    c1 = np.where(closed, flat["clock"][last], 0).astype(np.int64)
    sm = flat["aux"][base + 1].astype(np.int64)
    rate, rate_from = _rates(closed, t0, t1, c0, c1, sm)
    # The probes' records, all warps after one another, in each warp's order.
    stop = np.where(closed, count - 2, count)
    lengths = np.maximum(stop - _FIRST, 0)
    row = np.repeat(np.arange(len(opened)), lengths)
    offset = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    chosen = flat[base[row] + _FIRST + offset]
    cycles = chosen["clock"].astype(np.int64)
    time = t0[row] + (cycles - c0[row]) * rate[row]
    tags = chosen["tag"]
    same = row[1:] == row[:-1]
    # Before changing this mask, or anything that makes `c0` vary inside one warp,
    # note numpy temporary elision: `cycles` above may be modified in place by
    # `cycles - c0[row]` on an affected numpy build, and this line still gets the
    # right answer only because `same` selects pairs within one warp (where the
    # same `c0` is subtracted from both sides in int64, so it cancels). Widening
    # the mask across warps or letting `c0` vary within a warp breaks that
    # cancellation and silently corrupts `out_of_order`.
    backwards = np.nonzero((np.diff(cycles) < 0) & same)[0]
    first_out_of_order = (
        (int(tags[backwards[0]]), int(tags[backwards[0] + 1])) if len(backwards) else None
    )
    warps = np.zeros(len(opened), WARP)
    warps["segment"] = opened
    warps["cta"], warps["warp"] = opened // warps_per_cta, opened % warps_per_cta
    warps["sm"] = sm
    warps["start"] = t0
    end_cycles = np.where(closed, c1, flat["clock"][last].astype(np.int64))
    warps["end"] = np.where(closed, t1, t0 + (end_cycles - c0) * rate)
    warps["closed"], warps["lost"], warps["records"] = closed, buffer.lost[opened], lengths
    warps["launches"] = buffer.launches[opened]
    warps["unwrapped"], warps["stale"] = buffer.unwrapped[opened], buffer.stale[opened]
    warps["start_cycles"], warps["rate"], warps["rate_from"] = c0, rate, rate_from

    tag_of = {
        (mark.ref, mark.kind): site.id | (0 if site.before else END)
        for site in plan.sites
        for mark in site.marks
    }
    spans, unpaired, nested, refs = {}, {}, [], []
    for (ref, kind), begin in sorted(tag_of.items()):
        if kind not in _PAIRS:
            continue
        pairs, lost = _pair(tags, begin, tag_of[(ref, _PAIRS[kind])], row)
        span = np.zeros(len(pairs), SPAN)
        span["segment"] = opened[row[pairs[:, 0]]]
        span["start"], span["end"] = time[pairs[:, 0]], time[pairs[:, 1]]
        span["slot"] = chosen["aux"][pairs[:, 0]]
        span["parent"] = -1
        spans[ref], unpaired[ref] = span, lost
        if kind == SiteKind.REGION_BEGIN:
            nested.append((len(refs), pairs, span))
            refs.append(ref)
    table = _nest(nested)
    for index, ref in enumerate(refs):
        spans[ref]["parent"] = table["parent"][table["ref"] == index]
    unknown = int((~np.isin(tags, np.fromiter(tag_of.values(), np.uint32, len(tag_of)))).sum())
    issues = {}
    for (ref, kind), tag in sorted(tag_of.items()):
        if kind == SiteKind.ISSUE:
            hit = np.nonzero(tags == tag)[0]
            issue = np.zeros(len(hit), ISSUE)
            issue["segment"], issue["time"] = opened[row[hit]], time[hit]
            issue["slot"] = chosen["aux"][hit]
            issues[ref.rsplit("/", 1)[0]] = issue
    waits_without_issue, back_to_back = {}, {}
    for op in sorted({ref.split("/wait/")[0] for ref in spans if "/wait/" in ref} | set(issues)):
        waits, issue = _waits_of(spans, op), issues.get(op, np.zeros(0, ISSUE))
        loc_ctas = local_async_ctas(waits, issue, warps_per_cta)
        waits_without_issue[op] = int(_beyond_issues(waits, issue, warps_per_cta, loc_ctas).sum())
        back_to_back[op] = _back_to_back(issue, waits, warps_per_cta)
    return Timeline(
        warps_per_cta,
        warps,
        spans,
        table,
        tuple(refs),
        issues,
        unpaired,
        len(backwards),
        unknown,
        waits_without_issue,
        first_out_of_order,
        back_to_back,
        buffer.grid,
        buffer.block,
        len(buffer.state),
        buffer.dynamic_shared if any(buffer.grid) else None,
    )


def _waits_of(spans: dict[str, np.ndarray], op: str) -> np.ndarray:
    """All waits on one async operation, from all its wait points, in time order in each warp."""
    found = [span for ref, span in spans.items() if ref.startswith(op + "/wait/")]
    waits = np.concatenate(found) if found else np.zeros(0, SPAN)
    return waits[np.lexsort((waits["start"], waits["segment"]))]


def _async_scope(
    segments: np.ndarray, warps_per_cta: int, local_ctas: frozenset[int]
) -> np.ndarray:
    """Encode pairing scope: odd `(seg << 1) | 1` for warp-local CTAs, even `cta << 1` for CTA."""
    ctas = segments // warps_per_cta
    if not local_ctas:
        return ctas << 1
    is_loc = np.isin(ctas, list(local_ctas))
    return np.where(is_loc, (segments << 1) | 1, ctas << 1)


def _beyond_issues(
    waits: np.ndarray,
    issue: np.ndarray,
    warps_per_cta: int,
    local_ctas: frozenset[int] = frozenset(),
) -> np.ndarray:
    """Which waits have no issue to pair with: a warp's k-th wait on slot s, when its
    pairing scope issued fewer than k on s. `waits` in time order within each warp."""
    issued = _counts(
        _key(_async_scope(issue["segment"], warps_per_cta, local_ctas), issue["slot"]),
        _key(_async_scope(waits["segment"], warps_per_cta, local_ctas), waits["slot"]),
    )
    return _rank_within(_key(waits["segment"], waits["slot"])) >= issued


def _back_to_back(issue: np.ndarray, waits: np.ndarray, warps_per_cta: int) -> int:
    """Issues on a slot of a CTA that come right after another issue on that slot, with
    no wait on it ending in between. A slot is refilled only once it was waited for, so
    with a declared `slot` this is an issue point that runs more often than the slot is
    filled. Issue and wait times are on different warps' lines: a wait ending at the
    very time of the issue counts as before it."""
    cta = np.concatenate([issue["segment"], waits["segment"]]) // warps_per_cta
    slot = np.concatenate([issue["slot"], waits["slot"]]).astype(np.int64)
    time = np.concatenate([issue["time"], waits["end"]])
    is_issue = np.concatenate([np.ones(len(issue), bool), np.zeros(len(waits), bool)])
    order = np.lexsort((is_issue, time, slot, cta))
    kind, cta, slot = is_issue[order], cta[order], slot[order]
    same = (cta[1:] == cta[:-1]) & (slot[1:] == slot[:-1])
    return int((kind[1:] & kind[:-1] & same).sum())


def _rates(closed, t0, t1, c0, c1, sm) -> tuple[np.ndarray, np.ndarray]:
    """Each warp's ns per cycle and where it came from (see the module's description)."""
    rate = np.full(len(t0), 1.0)
    rate_from = np.full(len(t0), RATE_NONE, np.int8)
    own = closed & (c1 > c0)
    rate[own] = (t1 - t0)[own] / (c1 - c0)[own]
    rate_from[own] = RATE_OWN
    fit, reliable = _sm_rates(sm, t0, c0)
    use = ~own & reliable
    rate[use], rate_from[use] = fit[use], RATE_SM_FIT
    known = rate_from <= RATE_SM_FIT
    if known.any() and (~known).any():
        rate[~known], rate_from[~known] = np.median(rate[known]), RATE_OTHERS
    return rate, rate_from


def _sm_rates(sm: np.ndarray, t: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per warp: the slope of its SM's line through the entry anchors of all warps that
    started there (global time in ns against cycles), and whether there were enough of
    them, far enough apart, to trust it."""
    if not len(sm):
        return np.zeros(0), np.zeros(0, bool)
    ids, at = np.unique(sm, return_inverse=True)
    at = at.ravel()
    n = np.bincount(at).astype(float)
    c = c.astype(float)
    dc = c - (np.bincount(at, c) / n)[at]
    dt = t - (np.bincount(at, t) / n)[at]
    sxx, sxy = np.bincount(at, dc * dc), np.bincount(at, dc * dt)
    slope = np.divide(sxy, sxx, out=np.full(len(ids), np.nan), where=sxx > 0)
    low, high = np.full(len(ids), np.inf), np.full(len(ids), -np.inf)
    np.minimum.at(low, at, t)
    np.maximum.at(high, at, t)
    reliable = (n >= _FIT_MIN_WARPS) & (high - low >= _FIT_MIN_SPAN_NS) & (slope > 0)
    return slope[at], reliable[at]


def _record_count(buffer: records.Buffer, opened: np.ndarray) -> np.ndarray:
    """Where each opened warp's records end. A closed segment's header says so. A
    segment left open (the kernel stopped by trap or exit) still holds the count
    of its last hand-over or opening; the buffer was cleared before the call, so
    its records end at the first all-zero one (probe ids start at 1)."""
    count = buffer.count[opened].astype(np.int64)
    for i in np.nonzero(buffer.state[opened] == records.STATE_OPEN)[0]:
        rows = buffer.records[opened[i]]
        empty = np.nonzero((rows["tag"][count[i] :] == 0) & (rows["clock"][count[i] :] == 0))[0]
        count[i] += empty[0] if len(empty) else len(rows) - count[i]
    return count


def _pair(tags: np.ndarray, begin: int, end: int, row: np.ndarray) -> tuple[np.ndarray, int]:
    """Positions of (begin, end) records that make an execution, and how many were left over."""
    at = np.nonzero((tags == begin) | (tags == end))[0]
    is_end = tags[at] == end
    ok = ~is_end[:-1] & is_end[1:] & (row[at[:-1]] == row[at[1:]])
    first = np.nonzero(ok)[0]
    return np.stack([at[first], at[first + 1]], axis=1), int(len(at) - 2 * len(first))


def _nest(nested: list[tuple[int, np.ndarray, np.ndarray]]) -> np.ndarray:
    """All region executions in one table, each with the row of the execution
    it is directly inside. Several may share a begin or an end record (UI 2.5):
    then the longer one is the outer one."""
    if not nested:
        return np.zeros(0, NEST)
    table = np.concatenate([np.zeros(len(span), NEST) for _, _, span in nested])
    table["ref"] = np.concatenate([np.full(len(span), ref) for ref, _, span in nested])
    for field in ("segment", "start", "end"):
        table[field] = np.concatenate([span[field] for _, _, span in nested])
    opens = np.concatenate([pairs[:, 0] for _, pairs, _ in nested])
    closes = np.concatenate([pairs[:, 1] for _, pairs, _ in nested])
    n = len(table)
    # Events in record order; at one record, outer begins first and inner ends first.
    # Two executions meet at one record only when they share a probe (UI 2.5): on a
    # shared begin the one that closes later is outer, so begins sort by -close; on a
    # shared end the one that opened later is inner, so ends sort by -open.
    position = np.concatenate([opens, closes])
    kind = np.concatenate([np.zeros(n), np.ones(n)])
    tie = np.concatenate([-closes, -opens])
    order = np.lexsort((tie, kind, position))
    step = np.where(order < n, 1, -1)
    depth_before = np.cumsum(step) - step
    rank = np.empty(2 * n, np.int64)
    rank[order] = np.arange(2 * n)
    depth = depth_before[rank[:n]]
    table["parent"] = -1
    for level in range(1, int(depth.max(initial=0)) + 1):
        inner, outer = np.nonzero(depth == level)[0], np.nonzero(depth == level - 1)[0]
        outer = outer[np.argsort(rank[outer])]
        found = np.searchsorted(rank[outer], rank[inner]) - 1
        table["parent"][inner] = np.where(found >= 0, outer[np.maximum(found, 0)], -1)
    return table


@dataclass
class _Facts:
    """What every metric works from: the timeline, the inputs, and the groups."""

    timeline: Timeline
    plan: InjectionPlan
    probe: ProbeSpec
    group_of_warp: dict[int, str]
    warp_time: np.ndarray  # per row of timeline.warps: end - start
    hardware: np.ndarray | None = None  # aligned samples (`align_hardware`), or None
    flags: tuple[Mapping[str, Any], ...] = ()  # register-spill flags attributed to phases


def summarize(
    timeline: Timeline,
    plan: InjectionPlan,
    probe: ProbeSpec,
    capture: CaptureData | None,
    hardware: np.ndarray | None = None,
    flags: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """What summary.json says about one GPU from its records (UI 4.2): the
    kernel's window, the groups of warps, each region, each async operation,
    and the SMs. Times and checks come from elsewhere; given this GPU's hardware
    samples aligned to the records (`align_hardware`), each region also gets the
    curves while it ran (`region_hardware`). When `flags` (from `checks.stack_flags`)
    are supplied, matching spill flags are populated into each phase's `flags` list."""
    facts = _Facts(
        timeline,
        plan,
        probe,
        _groups(timeline, probe),
        timeline.warps["end"] - timeline.warps["start"],
        hardware,
        tuple(flags),
    )
    return {name: metric(facts) for name, metric in METRICS.items()}


ALIGN_LIMIT_PCT = 1.0  # high-confidence relative duration mismatch limit (%)
ALIGN_RELAXED_LIMIT_PCT = 3.0  # upper relative cap for short-kernel joint tolerance (%)
ALIGN_ABS_FLOOR_NS = 5_000.0  # minimum absolute boundary slack (ns) for short kernels
ALIGN_PERIOD_FACTOR = 1.5  # sample-period multiplier for joint boundary slack

_PAIR_KEY = np.dtype([("cta", "<i8"), ("slot", "<u4"), ("rank", "<i8")])
_INTERVAL = np.dtype([("segment", "<i8"), ("start", "<f8"), ("end", "<f8")])


def _sample_period_ns(samples: np.ndarray) -> float | None:
    """Median positive timestamp spacing (ns) across hardware samples, or None."""
    if len(samples) < 2:
        return None
    times = np.sort(samples["time"].astype(np.int64))
    diffs = np.diff(times)
    positive = diffs[diffs > 0]
    return float(np.median(positive)) if len(positive) else None


def align_hardware(
    timeline: Timeline,
    window_ns: tuple[int, int] | None,
    samples: np.ndarray | None,
    source: str,
    *,
    reference_columns: Collection[str] = (),
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """One GPU's hardware samples on the records' time axis (ns from the first warp's
    start), within the kernel's window, and summary.json's `hardware` part for it.

    The records' clock is the GPU's global timer; the samples and the kernel's launch are
    on the collector's clock. The two differ by a constant: the kernel's start on the
    collector's clock is taken as the first warp's start. Samples are sliced to the
    intersection `[0, min(span, last)]` of the collector kernel window and the recorded
    software span (falling back to `[0, span]` only if the intersection holds no sample),
    so trailing post-kernel spillover samples are excluded identically to the overview
    figure. The sliced window is checked for at least one finite curve value first (so
    empty or all-NaN captures report `not_collected=True` rather than looking like pure
    alignment skew), then duration agreement is checked against `ALIGN_LIMIT_PCT` (1%,
    `confidence="ok"`) or the short-kernel joint tolerance (`<= ALIGN_RELAXED_LIMIT_PCT`
    and `<= max(ALIGN_PERIOD_FACTOR * sample_period, ALIGN_ABS_FLOOR_NS)`,
    `confidence="low"`). Nothing is stretched, only moved.
    """
    block: dict[str, Any] = {"available": False, "source": source}
    if samples is None:
        block["why"] = "no hardware samples for this GPU"
        return None, block
    if window_ns is None:
        block["why"] = "the profiled launch is not in the collector's trace"
        return None, block
    start, end = window_ns
    span = float(end - start)
    last = float(timeline.warps["end"].max()) if len(timeline.warps) else 0.0
    delta_ns = last - span
    abs_err_ns = abs(delta_ns)
    error = abs_err_ns / span * 100.0 if span > 0.0 else float("inf")
    mismatch_pct = round(error, 3)
    period_ns = _sample_period_ns(samples)
    block["alignment_error_pct"] = mismatch_pct
    block["window_duration_mismatch_pct"] = mismatch_pct
    block["duration_delta_ns"] = round(delta_ns, 1)
    block["sample_period_ns"] = round(period_ns, 1) if period_ns is not None else None

    t = samples["time"] - start
    end_bound = min(span, last) if last > 0.0 else span
    inside = (t >= 0) & (t <= end_bound)
    if not inside.any() and end_bound < span:
        end_bound = span
        inside = (t >= 0) & (t <= span)
    if not inside.any():  # PR 14c, S3: one of four GPUs had none in its window
        if len(t) and t.min() < 0 < t.max():  # on both sides: the sampling stopped in between
            where = (
                f"samples lie both before and after it ({int(t.min())} to {int(t.max())} ns from "
                "the kernel's start): the sampling had a gap over this stretch"
            )
        elif len(t):
            where = f"its {len(t)} samples lie from {int(t.min())} to {int(t.max())} ns from it"
        else:
            where = "this GPU has no sample at all"
        block["why"] = (
            f"not collected: no sample falls in the kernel's window (0 to {int(span)} ns): {where}"
        )
        block["samples_in_window"] = 0
        block["not_collected"] = True  # treated the same as a GPU with no metrics at all (code 2)
        return None, block
    curve_names = [name for name in (samples.dtype.names or ()) if name != "time"]
    ref_set = set(reference_columns)
    sampled_names = [name for name in curve_names if name not in ref_set]
    if ref_in_curves := tuple(name for name in curve_names if name in ref_set):
        block["_reference_curves"] = ref_in_curves
    if not sampled_names or not any(
        np.isfinite(samples[name][inside]).any() for name in sampled_names
    ):
        n_in = int(inside.sum())
        block["why"] = (
            f"not collected: {n_in} samples fall in the kernel's window "
            f"(0 to {int(end_bound)} ns), but all curve values are NaN/non-finite"
        )
        block["samples_in_window"] = n_in
        block["not_collected"] = True
        return None, block

    abs_tol_ns = max(ALIGN_PERIOD_FACTOR * (period_ns or 0.0), ALIGN_ABS_FLOOR_NS)
    if error <= ALIGN_LIMIT_PCT:
        confidence = "ok"
    elif error <= ALIGN_RELAXED_LIMIT_PCT and abs_err_ns <= abs_tol_ns:
        confidence = "low"
    else:
        block["alignment_confidence"] = "rejected"
        if error > ALIGN_RELAXED_LIMIT_PCT:
            block["why"] = (
                f"the records' window and the kernel's duration differ by {error:.2f}% "
                f"({delta_ns:+.0f} ns) of the kernel's duration, more than "
                f"{ALIGN_RELAXED_LIMIT_PCT:g}%: the curves are not placed"
            )
        else:
            block["why"] = (
                f"the records' window and the kernel's duration differ by {error:.2f}% "
                f"({delta_ns:+.0f} ns), exceeding both {ALIGN_LIMIT_PCT:g}% and the "
                f"{abs_tol_ns:.0f} ns sampling-period tolerance: the curves are not placed"
            )
        return None, block

    aligned = samples[inside].copy()
    aligned["time"] = t[inside]
    block.update(
        available=True,
        samples_in_window=int(inside.sum()),
        alignment_confidence=confidence,
    )
    if confidence == "low":
        block["alignment_note"] = (
            f"window duration mismatch ({error:.2f}%, {delta_ns:+.0f} ns) exceeded "
            f"{ALIGN_LIMIT_PCT:g}% but stayed within the short-kernel sampling tolerance "
            f"(<= {abs_tol_ns:.0f} ns and <= {ALIGN_RELAXED_LIMIT_PCT:g}%)"
        )
    block["curves"] = {name: _curve_stats(aligned[name]) for name in curve_names}
    return aligned, block


POWER_MIN_SAMPLES = 2
POWER_CLOCK_SKEW_LIMIT_NS = 1_000_000
POWER_SKEW_FLOOR_NS = 50_000
POWER_MAX_QUERY_NS = 5_000_000
_LIMIT_CODE_NAMES = {1: "enforced", 2: "management"}


def _limit_kind_of(codes: np.ndarray) -> str:
    kinds = {_LIMIT_CODE_NAMES[int(c)] for c in codes.tolist() if int(c) in _LIMIT_CODE_NAMES}
    return next(iter(kinds)) if len(kinds) == 1 else ("mixed" if kinds else "unavailable")


def _select_verified_power_indices(
    q_begin: np.ndarray, q_end: np.ndarray, power_w: np.ndarray, order: np.ndarray, min_ref: int
) -> np.ndarray | None:
    """Return independent in-window refresh anchors spaced by `q_begin(b) - q_end(a) >= min_ref`."""
    if min_ref <= 0:
        return None
    w_round = np.round(power_w[order], 3)
    anchors: list[int] = []
    for j in range(1, len(order)):
        if w_round[j] != w_round[j - 1]:
            idx = int(order[j])
            if not anchors or int(q_begin[idx]) - int(q_end[anchors[-1]]) >= min_ref:
                anchors.append(idx)
    return np.array(anchors, dtype=np.int64) if len(anchors) >= POWER_MIN_SAMPLES else None


def _build_run_power_trace(
    t_ns: np.ndarray, power_w: np.ndarray, limit_w: np.ndarray
) -> dict[str, Any] | None:
    """Lossless step-change Run-6 board-power trace in exact integer nanoseconds."""
    n = len(t_ns)
    if n < 2:
        return None
    t0, t_last = int(t_ns[0]), int(t_ns[-1])
    dur_ns = t_last - t0
    if dur_ns <= 0 or not (t0 <= 0 <= t_last):
        return None
    kept = [0]
    prev_w = float(power_w[0])
    prev_l = float(limit_w[0]) if math.isfinite(float(limit_w[0])) else None
    for i in range(1, n - 1):
        cur_w = float(power_w[i])
        cur_l = float(limit_w[i]) if math.isfinite(float(limit_w[i])) else None
        if cur_w != prev_w or cur_l != prev_l:
            kept.append(i)
            prev_w, prev_l = cur_w, cur_l
    kept.append(n - 1)
    return {
        "verified": True,
        "time_ns": [int(t_ns[i]) - t0 for i in kept],
        "power_w": [float(power_w[i]) for i in kept],
        "limit_w": [
            float(limit_w[i]) if math.isfinite(float(limit_w[i])) else None for i in kept
        ],
        "kernel_at_ns": int(-t0),
        "duration_ns": int(dur_ns),
        "canonical_samples": int(n),
    }


def align_power(
    timeline: Timeline | None, window_ns: tuple[int, int] | None, samples: np.ndarray | None, *,
    source: str, interval_s: float, session_start_mono_ns: int | None,
    session_start_unix_ns: int | None, min_refresh_ns: int | None = None,
    capture_window_mono_ns: tuple[int, int] | None = None, sampling_complete: bool = True,
    truncated: bool = False, sampling_error: str | None = None,
    timeline_last_ns: float | None = None, max_query_ns: int = POWER_MAX_QUERY_NS,
    align_limit_pct: float = ALIGN_LIMIT_PCT, gpu_uuid: str | None = None,
    sensor_kind: str | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Align board-power samples to the kernel window with verified in-window sensor refreshes."""
    safe_iv = (
        float(interval_s)
        if isinstance(interval_s, (int, float)) and math.isfinite(interval_s) and interval_s > 0
        else None
    )
    max_q, lim_pct = int(max_query_ns), float(align_limit_pct)
    min_ref = int(min_refresh_ns) if min_refresh_ns is not None else None
    block: dict[str, Any] = {
        "available": False, "source": source, "sample_interval_s": safe_iv,
        "sampling_complete": bool(sampling_complete), "truncated": bool(truncated),
        "max_query_ns": max_q, "align_limit_pct": lim_pct, "min_refresh_ns": min_ref,
    }
    if gpu_uuid is not None:
        block["gpu_uuid"] = gpu_uuid
    if sensor_kind:
        block["sensor_kind"] = sensor_kind
    if window_ns is not None:
        block["kernel_window_ns"] = [int(window_ns[0]), int(window_ns[1])]
    if sampling_error:
        block["thread_error"] = sampling_error
    if not sampling_complete or truncated:
        reason = sampling_error or "sample buffer reached capacity before run finished"
        return None, block | {"why": f"no power curve: incomplete power sampling ({reason})"}
    if window_ns is None:
        return None, block | {"why": "no power curve: profiled launch not in collector trace"}
    if session_start_mono_ns is None or session_start_unix_ns is None:
        return None, block | {"why": "no power curve: collector has no session clock anchor"}
    names = set(samples.dtype.names or ()) if samples is not None else set()
    if samples is None or not len(samples) or not {"mono_ns", "unix_ns", "power_w"} <= names:
        return None, block | {"why": "no power curve: no valid power samples for this GPU"}
    start, end = int(window_ns[0]), int(window_ns[1])
    span = float(end - start)
    if timeline_last_ns is not None:
        last = float(timeline_last_ns)
    else:
        last = float(timeline.warps["end"].max()) if (timeline and len(timeline.warps)) else 0.0
    if not (math.isfinite(span) and span > 0.0 and math.isfinite(last) and last > 0.0):
        return None, block | {"why": "no power curve: degenerate kernel or timeline window"}
    error = abs(last - span) / span * 100.0
    block.update(
        alignment_error_pct=round(error, 3), kernel_window_ns=[start, end], timeline_last_ns=last,
        session_start_mono_ns=int(session_start_mono_ns),
        session_start_unix_ns=int(session_start_unix_ns),
    )
    raw_mono = samples["mono_ns"].astype(np.int64)
    has_query, has_scode = "query_ns" in names, "sensor_code" in names
    if capture_window_mono_ns is not None and not has_query:
        return None, block | {"why": "no power curve: query_ns required for capture-window bound"}
    q_ns = samples["query_ns"].astype(np.int64) if has_query else np.zeros(len(samples), "<i8")
    q_lo, q_hi = q_ns // 2, (q_ns + 1) // 2
    in_cap = np.ones(len(samples), dtype=bool)
    if capture_window_mono_ns is not None:
        c0, c1 = int(capture_window_mono_ns[0]), int(capture_window_mono_ns[1])
        in_cap = (raw_mono - q_lo >= c0) & (raw_mono + q_hi <= c1)
    if not in_cap.any():
        return None, block | {"why": "no power curve: no samples inside Run-6 capture window"}
    t_ns = raw_mono - (int(session_start_mono_ns) + start)
    t_utc = samples["unix_ns"].astype(np.int64) - (int(session_start_unix_ns) + start)
    skew = int(np.max(np.abs(t_utc[in_cap] - t_ns[in_cap])))
    skew_limit = int(min(POWER_CLOCK_SKEW_LIMIT_NS, max(POWER_SKEW_FLOOR_NS, 0.25 * span)))
    block.update(clock_mapping_skew_ns=skew, clock_skew_limit_ns=skew_limit)
    if skew > skew_limit:
        return None, block | {"why": f"no power curve: clock skew {skew} > {skew_limit} ns"}
    power_w = samples["power_w"].astype(np.float64)
    raw_lim = (
        samples["power_limit_w"].astype(np.float64) if "power_limit_w" in names
        else np.full(len(samples), np.nan)
    )
    limit_w = np.where(np.isfinite(raw_lim) & (raw_lim > 0.0), raw_lim, np.nan)
    codes = samples["limit_code"] if "limit_code" in names else np.zeros(len(samples), dtype="<i1")
    scodes = samples["sensor_code"] if has_scode else np.zeros(len(samples), dtype="<i1")
    valid_idx = np.flatnonzero(
        in_cap & np.isfinite(power_w) & (power_w > 0.0) & (q_ns >= 0) & (q_ns <= max_q)
    )
    if not len(valid_idx):
        return None, block | {"why": "no power curve: no positive in-bounds power readings"}
    raw_scodes = {int(c) for c in scodes[valid_idx].tolist()} if has_scode else set()
    if len(raw_scodes) > 1 or (raw_scodes - {1, 2}):
        kind = "mixed" if raw_scodes <= {1, 2} else "unknown"
        return None, block | {"sensor_kind": kind, "why": "no power curve: invalid sensor mode"}
    if raw_scodes in ({1}, {2}):
        block["sensor_kind"] = "instant" if raw_scodes == {1} else "average"
    sorted_idx = valid_idx[np.argsort(t_ns[valid_idx], kind="stable")]
    _, uniq_pos = np.unique(t_ns[sorted_idx], return_index=True)
    canon = sorted_idx[uniq_pos]
    fin_lim = limit_w[canon][np.isfinite(limit_w[canon])]
    run_pw: dict[str, Any] = {
        "scope": "run6_process", "peak_w": round(float(np.max(power_w[canon])), 2),
        "mean_w": round(float(np.mean(power_w[canon])), 2),
        "limit_w": round(float(np.median(fin_lim)), 2) if len(fin_lim) else None,
        "limit_kind": _limit_kind_of(codes[canon]), "samples": int(len(canon)),
        "first_sample_ns": int(t_ns[canon[0]]), "last_sample_ns": int(t_ns[canon[-1]]),
    }
    if error <= max(lim_pct, ALIGN_RELAXED_LIMIT_PCT) and raw_scodes in ({1}, {2}):
        run_trace = _build_run_power_trace(t_ns[canon], power_w[canon], limit_w[canon])
        if run_trace is not None:
            run_trace["launch_alignment_confidence"] = "ok" if error <= lim_pct else "low"
            run_pw["trace"] = run_trace
    block["run_power_w"] = run_pw
    if not (error <= lim_pct):
        why = f"no power curve: window mismatch {error:.2f}% exceeds {lim_pct:g}%"
        return None, block | {"alignment_confidence": "rejected", "why": why}
    if raw_scodes == {2}:
        why = "no power curve: averaged sensor spans pre-kernel activity; run_power_w only"
        return None, block | {"why": why}
    if not has_query or raw_scodes != {1}:
        return None, block | {"why": "no power curve: instant sensor_code and query_ns required"}
    if min_ref is None or min_ref <= 0:
        return None, block | {"why": "no power curve: verified positive refresh period required"}
    end_bound, q_begin, q_end = min(span, last), t_ns - q_lo, t_ns + q_hi
    order = canon[(q_begin[canon] >= 0) & (q_end[canon] <= end_bound)]
    block["polled_samples_in_window"] = int(len(order))
    if len(order) < POWER_MIN_SAMPLES:
        why = f"no power curve: {len(order)} sample(s) in window; need {POWER_MIN_SAMPLES}"
        return None, block | {"samples_in_window": 0, "why": why}
    verified = _select_verified_power_indices(q_begin, q_end, power_w, order, min_ref)
    if verified is None:
        why = "no power curve: <2 verified sensor refreshes inside kernel window"
        return None, block | {"samples_in_window": 0, "why": why}
    kept = np.zeros(
        len(order), dtype=[("time", "<i8"), ("power_w", "<f8"), ("power_limit_w", "<f8")]
    )
    kept["time"], kept["power_w"], kept["power_limit_w"] = (
        t_ns[order], power_w[order], limit_w[order],
    )
    block.update(
        available=True, alignment_confidence="ok", limit_kind=_limit_kind_of(codes[order]),
        samples_in_window=int(len(order)), verified_refreshes=int(len(verified)),
        verified_refresh_indices=[int(i) for i in verified.tolist()],
        accepted_sample_indices=[int(i) for i in order.tolist()],
        first_verified_ns=int(t_ns[verified[0]]),
        first_sample_ns=int(kept["time"][0]), last_sample_ns=int(kept["time"][-1]),
    )
    return kept, block


def region_hardware(timeline: Timeline, aligned: np.ndarray) -> dict[str, dict[str, Any]]:
    """Per region: each curve's mean while the region ran (question 3 of Spec 1).

    The curves are the whole GPU's; a region runs on some warps at a time. So each
    sample is weighted by the share of the region's warps that are inside it at that
    moment: weight = warps inside now / warps that ever run it. A region that no
    sample falls in gets None."""
    found = {}
    times = aligned["time"]
    curves = [name for name in aligned.dtype.names if name != "time"]
    for ref in timeline.refs:
        span = timeline.spans[ref]
        warps = len(np.unique(span["segment"]))
        if not warps:
            found[ref] = {name: None for name in curves}
            continue
        starts, ends = np.sort(span["start"]), np.sort(span["end"])
        inside = np.searchsorted(starts, times, "right") - np.searchsorted(ends, times, "right")
        weight = inside / warps
        row = {}
        for name in curves:
            value = aligned[name]
            ok = ~np.isnan(value) & (weight > 0)
            total = weight[ok].sum()
            if not total:
                row[name] = None
                continue
            at = float((weight[ok] * value[ok]).sum() / total)
            # Weights are counts of warps inside the region, so this is an average of
            # the samples it took, and an average lies between the least and the most.
            _at_least(at, float(value[ok].min()), f"a region's {name} is below every sample", ref)
            _at_most(at, float(value[ok].max()), f"a region's {name} is above every sample", ref)
            row[name] = round(at, 1)
        found[ref] = row
    return found


def _curve_stats(values: np.ndarray) -> dict[str, float] | None:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return None
    mean, peak = round(float(np.mean(finite)), 1), round(float(np.max(finite)), 1)
    # A mean of these samples lies at or below the largest of them (rounding keeps the
    # order). Not bounded by 100: what a curve counts as full scale is the device
    # description's business, not this module's.
    _at_most(mean, peak, "a curve's mean is above its own peak")
    return {"mean": mean, "peak": peak}


def _async_op_name(probe: ProbeSpec, op_ref: str) -> str:
    parts = op_ref.strip("/").split("/")
    if len(parts) >= 2 and parts[0] == "async" and parts[1].isdigit():
        idx = int(parts[1])
        if idx < len(probe.async_ops):
            return probe.async_ops[idx].name
    return op_ref


def _groups(timeline: Timeline, probe: ProbeSpec) -> dict[int, str]:
    """Warp number in the CTA -> group name.

    Shares `resolve_warp_roles` (with active async issues, async waits, and observed
    warp anchors) so `summary.json` stays aligned with the overview figure and Perfetto
    tracks, keeping wait-only warps distinct from unobserved `(no phase)` warps and
    disambiguating name collisions across distinct execution sets (UI 4.2 `groups`).
    """
    wpc = timeline.warps_per_cta
    explicit = expand_warp_roles(probe.warp_roles, warps_per_cta=wpc)
    if wpc <= 0:
        return {}
    observed_warps, unreliable_warps = warp_anchor_sets(timeline.warps)
    executed: dict[int, list[int]] = {w: [] for w in range(wpc)}
    durations: dict[tuple[int, int], float] = {}
    for ref in timeline.refs:
        parts = ref.strip("/").split("/")
        if len(parts) < 2 or parts[0] != "regions" or not parts[1].isdigit():
            continue
        reg_idx = int(parts[1])
        rows = timeline.spans.get(ref)
        if rows is None or not len(rows):
            continue
        warps_arr = (rows["segment"] % wpc).astype(np.int64)
        counts = np.bincount(warps_arr, minlength=wpc)
        dur_sums = np.bincount(
            warps_arr, weights=np.maximum(0.0, rows["end"] - rows["start"]), minlength=wpc
        )
        for w in range(wpc):
            if counts[w] > 0:
                executed[w].append(reg_idx)
                durations[(w, reg_idx)] = float(dur_sums[w])

    active_issues: dict[int, str] = {}
    for op_ref, rows in sorted(timeline.issues.items()):
        if len(rows):
            op_name = _async_op_name(probe, op_ref)
            for w in np.unique(rows["segment"] % wpc).tolist():
                active_issues.setdefault(int(w), op_name)

    active_waits: dict[int, str] = {}
    for span_ref, rows in sorted(timeline.spans.items()):
        if "/wait/" in span_ref and len(rows):
            op_name = _async_op_name(probe, span_ref.split("/wait/")[0])
            for w in np.unique(rows["segment"] % wpc).tolist():
                active_waits.setdefault(int(w), op_name)

    by_key: dict[tuple[str, Any], list[int]] = {}
    for warp, reg_list in executed.items():
        if warp in explicit:
            key: tuple[str, Any] = ("explicit", explicit[warp])
        elif reg_list:
            key = ("executed", frozenset(reg_list))
        elif warp in active_issues:
            key = ("async_issue", active_issues[warp])
        elif warp in active_waits:
            key = ("async_wait", active_waits[warp])
        else:
            key = ("unobserved", warp in observed_warps and warp not in unreliable_warps)
        by_key.setdefault(key, []).append(warp)

    # Aggregate durations per non-explicit group so warps sharing an execution set resolve
    # identically through the shared `resolve_warp_roles` function.
    group_durations = dict(durations)
    for (kind, _payload), warps in by_key.items():
        if kind != "executed" or len(warps) <= 1:
            continue
        for reg_idx in executed[warps[0]]:
            total_dur = sum(durations.get((w, reg_idx), 0.0) for w in warps)
            for w in warps:
                group_durations[(w, reg_idx)] = total_dur

    resolved = resolve_warp_roles(
        probe,
        wpc,
        executed,
        region_durations=group_durations,
        active_issue_warps=active_issues,
        active_wait_warps=active_waits,
        observed_warps=observed_warps,
        unreliable_warps=unreliable_warps,
    )

    names: dict[int, str] = {}
    for (kind, payload), warps in by_key.items():
        if kind == "explicit":
            name = str(payload)
        elif kind == "unobserved":
            name = "(no phase)" if payload else resolved.get(warps[0], WarpRoleState.MISSING.value)
        else:
            role_name = resolved.get(warps[0], "")
            name = role_name if role_name else f"warps {_warp_list(warps)}"
        names |= {warp: name for warp in warps}
    # Two groups with the same name but different definitions keep apart: add their warps.
    shared = [n for n in set(names.values()) if sum(names[w[0]] == n for w in by_key.values()) > 1]
    for warps in by_key.values():
        if names[warps[0]] in shared:
            names |= {warp: f"{names[warp]} (warps {_warp_list(warps)})" for warp in warps}
    return names


def _warp_list(warps) -> str:
    """[0, 1, 2, 5] -> "0-2,5"."""
    warps, parts, i = sorted(int(w) for w in warps), [], 0
    while i < len(warps):
        j = i
        while j + 1 < len(warps) and warps[j + 1] == warps[j] + 1:
            j += 1
        parts.append(str(warps[i]) if i == j else f"{warps[i]}-{warps[j]}")
        i = j + 1
    return ",".join(parts)


def _us(values: np.ndarray, q: float) -> float | None:
    return round(float(np.percentile(values, q)) / 1e3, 3) if len(values) else None


def _time_of(facts: _Facts, segments: np.ndarray) -> float:
    rows = np.isin(facts.timeline.warps["segment"], segments)
    return float(facts.warp_time[rows].sum())


def _kernel_window(facts: _Facts) -> list[float]:
    """From the earliest entry anchor to the latest exit, on the global timer."""
    end = facts.timeline.warps["end"]
    return [0.0, round(float(end.max()) / 1e3, 3) if len(end) else 0.0]


def _partial(facts: _Facts) -> dict | None:
    """When warps filled their segments: what the other numbers cover. A full warp's records
    stop where its segment filled, so the window, the regions' counts and times, the groups'
    shares and the SMs' busy time count only what came before: they are lower bounds."""
    w = facts.timeline.warps
    full = w["lost"] > 0
    if not full.any():
        return None
    _at_most(int(full.sum()), len(w), "more warps filled their segments than there are warps")
    _at_least(int(w["lost"].sum()), 0, "a negative number of records was lost")
    return {
        "full_warps": int(full.sum()),
        "lost_records": int(w["lost"].sum()),
        "covers": "only what each full warp recorded before its segment filled: the window, "
        "counts, times and shares here are lower bounds",
    }


def _rate_rows(facts: _Facts) -> dict:
    """How each warp's cycles became ns: the median rate, and how many warps got their
    rate from each source. Warps of the last two sources have an unreliable time line."""
    w = facts.timeline.warps
    measured = w["rate_from"] <= RATE_OTHERS
    names = ("own_anchors", "sm_fit", "other_warps", "none")
    by_source = {n: int((w["rate_from"] == i).sum()) for i, n in enumerate(names)}
    unreliable = int((w["rate_from"] >= RATE_OTHERS).sum())
    # Every warp got its rate from exactly one of the four, and the unreliable ones
    # are two of those four.
    _exactly(sum(by_source.values()), len(w), "the warps counted by rate source do not add up")
    _at_most(unreliable, len(w), "more warps have an unreliable rate than there are warps")
    return {
        "ns_per_cycle": round(float(np.median(w["rate"][measured])), 4) if measured.any() else None,
        "warps_by_source": by_source,
        "unreliable_warps": unreliable,
    }


def _group_rows(facts: _Facts) -> list[dict]:
    t = facts.timeline
    table = t.nested
    top = table["parent"] == -1
    waiting_refs = [i for i, ref in enumerate(t.refs) if _region(facts, ref).waiting]
    waiting = np.isin(table["ref"], waiting_refs)
    waits = [s for ref, s in t.spans.items() if "/wait/" in ref]
    # Everything that counts as waiting, as intervals: waiting regions and waits on async
    # operations. They overlap (a wait inside a waiting region, one wait point shared by two
    # operations, waiting regions inside one another): a union per warp counts each ns once.
    spans = [table[waiting][["segment", "start", "end"]]] + [
        w[["segment", "start", "end"]] for w in waits
    ]
    rows = []
    for name in dict.fromkeys(facts.group_of_warp.values()):
        warps = [w for w, g in facts.group_of_warp.items() if g == name]
        mine = np.isin(t.warps["warp"], warps)
        segments, total = t.warps["segment"][mine], facts.warp_time[mine].sum()
        in_group = np.isin(table["segment"], segments)
        length = table["end"] - table["start"]
        covered = length[top & in_group].sum()
        mine_waiting = [x[np.isin(x["segment"], segments)] for x in spans]
        waited = _union_length(np.concatenate(mine_waiting)) if spans else 0.0
        any_wait = any(len(x) for x in mine_waiting)
        # When one of these fires nothing writes summary.json, so the message is all
        # the next reader gets: it carries what they would otherwise have to derive
        # from the file that was never written -- how many warps the whole is summed
        # over, and how long the parts are on their own.
        here = f"{name}, {_many(int(mine.sum()), 'warp')}"
        if any_wait:
            joined = np.concatenate(mine_waiting)
            apart = float(np.maximum(0.0, joined["end"] - joined["start"]).sum())
            waiting_here = f"{here}, {_many(len(joined), 'waiting interval')}"
            # A union is never longer than what went into it, and each warp's waiting
            # lies between its own anchors, so a group cannot wait longer than it ran.
            _at_most(
                waited,
                apart,
                "the union of a group's waiting is longer than that waiting itself",
                waiting_here,
            )
            _at_most(
                waited,
                total,
                "a group waited longer than its warps ran",
                f"{waiting_here} adding up to {apart:.6g} on their own",
            )
            # And the other way: a union holds any one of its intervals, so it cannot
            # be shorter than the longest one each warp contributed. The only floor
            # among these bounds; everything else here is a ceiling.
            _at_least(
                waited,
                _longest_each(joined),
                "a group's waiting is shorter than the longest single wait in it",
                waiting_here,
            )
        # Regions nest but do not cross (UI 2.4 rule 7), so the top-level ones of one
        # warp do not overlap: their lengths cannot add up to more than the warp ran.
        _at_most(covered, total, "a group's phases cover more time than its warps ran", here)
        rows.append(
            {
                "name": name,
                "warps": _warp_list(warps),
                "ctas": int(len(np.unique(t.warps["cta"][mine]))),
                "covered_pct": _pct(covered, total),
                "waiting_pct": _pct(waited, total) if any_wait else None,
            }
        )
    return rows


def _pct(part: float, whole: float) -> float | None:
    """`part` as a percentage of `whole`, or None when there is no whole to divide by.

    None, not 0.0: "nothing of it was covered" and "there is nothing to measure
    it against" are different facts, and a reader cannot tell a 0.0 apart from
    either. `waiting_pct` already said None for "there was no waiting"; the rest
    of the summary now says it the same way.
    """
    return round(100 * float(part) / float(whole), 1) if whole else None


def _union_length(spans: np.ndarray) -> float:
    """Total length of the union of intervals, taken per warp (segment).

    Per warp: sort by start, sweep once keeping the furthest end reached. One
    running maximum serves every warp at once -- lift each warp's ends above the
    one before, take the running maximum, put it back down -- so the sweep is a
    handful of array operations rather than a loop over warps.

    The step that holds the warps apart spans the data: `max(end) - min(start) + 1`.
    `max(end) + 1` is only wider than the data when nothing starts before zero,
    which was an unwritten precondition of this function. Breaking it made the
    answer up to 97% short, and ceiling-only bounds could not catch an error
    that comes out too small. Warp boundaries are reset explicitly as well, so
    the answer rests on the sort order and nothing else -- in particular not on
    that step being wider than the data by any particular margin.
    """
    if not len(spans):
        return 0.0
    order = np.lexsort((spans["start"], spans["segment"]))
    seg = spans["segment"][order]
    first, last = spans["start"][order], spans["end"][order]
    opens = np.concatenate([[True], seg[1:] != seg[:-1]])  # where each warp's run starts
    step = float(last.max()) - float(first.min()) + 1.0
    lift = np.cumsum(opens) * step
    # `np.add`, not `last + lift`, and that is the whole reason it is written this
    # way. The `+` operator goes through numpy's temporary-elision hook, which on an
    # affected interpreter writes the sum into `last` -- and `last` is read again on
    # the last line, which is exactly the shape that made this function answer the
    # correct union plus its own internal offsets. A ufunc call does not go through
    # that hook: `np.maximum(a, b)` was measured clean at every dtype on both sides
    # of the threshold while `a + b` was not. Keeping `last` out of an operator WHILE
    # IT IS STILL NEEDED costs nothing and needs no bound on how large the arrays get.
    # Not "out of operators": the last line below still subtracts from `last`, and
    # still writes into it on an affected numpy -- harmlessly, because that is the
    # last read. The rule is about the order, not about the operator.
    reach = np.maximum.accumulate(np.add(last, lift)) - lift  # furthest end in this warp
    # What this warp reached before this interval; a warp's first interval reaches
    # back to nothing. Explicit, rather than relying on the lift to separate them.
    before = np.concatenate([[-np.inf], reach[:-1]])
    before[opens] = -np.inf
    return float(np.maximum(0.0, last - np.maximum(first, before)).sum())


def _longest_each(spans: np.ndarray) -> float:
    """Per warp, its longest single interval, added up over the warps.

    A union contains any one of the intervals that went into it, so this is a floor
    under `_union_length`. Ceiling-only bounds let a result that comes out too small
    walk past; this floor catches under-counting directly.
    """
    if not len(spans):
        return 0.0
    order = np.argsort(spans["segment"], kind="stable")
    seg = spans["segment"][order]
    length = np.maximum(0.0, spans["end"][order] - spans["start"][order])
    starts = np.nonzero(np.concatenate([[True], seg[1:] != seg[:-1]]))[0]
    return float(np.maximum.reduceat(length, starts).sum())


def _region(facts: _Facts, ref: str):
    return facts.probe.regions[int(ref.rsplit("/", 1)[1])]


def _phase_rows(facts: _Facts) -> list[dict]:
    t, rows = facts.timeline, []
    hardware_by_region = region_hardware(t, facts.hardware) if facts.hardware is not None else {}
    table = t.nested
    length = table["end"] - table["start"]
    inner = np.zeros(len(table))
    has_parent = table["parent"] >= 0
    np.add.at(inner, table["parent"][has_parent], length[has_parent])
    total_ctas = int(len(np.unique(t.warps["cta"]))) if len(t.warps) else 0
    for index, ref in enumerate(t.refs):
        region, span = _region(facts, ref), t.spans[ref]
        mine = table["ref"] == index
        warps = span["segment"] % t.warps_per_cta
        executed_by = np.unique(warps)
        scope_segments = t.warps["segment"][np.isin(t.warps["warp"], executed_by)]
        total = _time_of(facts, scope_segments)
        durations = length[mine]
        inclusive_ns = float(durations.sum())
        exclusive_ns = float((durations - inner[mine]).sum())
        where = f"{region.name}/{region.role}" if region.role else region.name
        where = f"{where}, {_many(len(span), 'execution')} by warps {_warp_list(executed_by)}"
        # One region's executions do not overlap inside one warp, and what nests inside
        # an execution lies within it, so neither can outgrow the warps that ran them.
        _at_most(inclusive_ns, total, "a phase ran longer than the warps that ran it", where)
        _at_most(
            inner[mine].sum(),
            inclusive_ns,
            "the phases nested inside a phase last longer than it does",
            where,
        )
        ctas = int(len(np.unique(span["segment"] // t.warps_per_cta)))
        _at_most(
            ctas,
            total_ctas,
            "a phase ran on more CTAs than ever started",
            where,
        )
        exec_segs, inv_seg = np.unique(span["segment"], return_inverse=True)
        n_exec_segs = int(len(exec_segs))
        n_scope_segs = int(len(scope_segments))
        _at_most(
            n_exec_segs,
            n_scope_segs,
            "a phase ran on more warp segments than started on its lanes",
            where,
        )
        effective_segs = n_exec_segs
        if n_exec_segs >= 2:
            seg_totals = np.bincount(inv_seg.ravel(), weights=durations)
            empty_info = bimodal_empty_stats(seg_totals)
            if empty_info is not None:
                effective_segs = int((seg_totals > float(empty_info["threshold_ns"])).sum())
        _at_most(
            effective_segs,
            n_scope_segs,
            "effective warp segments exceed lane segment count",
            where,
        )
        active_path_fraction = round(effective_segs / n_scope_segs, 4) if n_scope_segs else 0.0
        denominator_scope = (
            f"all {_many(n_scope_segs, 'recorded warp segment')} on lanes "
            f"{_warp_list(executed_by)} across {_many(total_ctas, 'started CTA')} "
            f"({_many(n_exec_segs, 'segment')} executed this phase)"
            if len(executed_by)
            else "no executing warp segments"
        )
        by_warp = {str(int(w)): int((warps == w).sum()) for w in executed_by}
        _exactly(sum(by_warp.values()), len(span), "a phase's counts per warp do not add up", where)
        begin, end = (
            _site(facts, ref, kind) for kind in (SiteKind.REGION_BEGIN, SiteKind.REGION_END)
        )
        rows.append(
            {
                "name": region.name,
                "role": region.role,
                "category": region.category,
                "waiting": region.waiting,
                "warps": _warp_list(executed_by),
                "ctas": ctas,
                "executing_ctas": ctas,
                "total_ctas": total_ctas,
                "executing_warps": n_exec_segs,
                "active_path_fraction": active_path_fraction,
                "call_sites": _call_sites(facts, begin),
                "first_line": _echo(begin, SiteKind.REGION_BEGIN, ref),
                "last_line": _echo(end, SiteKind.REGION_END, ref),
                "count": int(len(span)),
                "count_by_warp": by_warp,
                "inclusive_ns": round(inclusive_ns, 3),
                "exclusive_ns": round(exclusive_ns, 3),
                "denominator_ns": round(total, 3),
                "denominator_scope": denominator_scope,
                "total_pct": _pct(inclusive_ns, total),
                "self_pct": _pct(exclusive_ns, total),
                "mean_us": round(float(durations.mean()) / 1e3, 3) if len(durations) else None,
                "p50_us": _us(durations, 50),
                "p99_us": _us(durations, 99),
                "unpaired": t.unpaired[ref],
                "flags": _phase_flags(facts.flags, ref, region.name),
            }
        )
        if facts.hardware is not None:  # the whole GPU's curves, weighted by this region
            rows[-1]["hardware"] = hardware_by_region[ref]
    return rows


def _phase_flags(
    flags: Sequence[Mapping[str, Any]], ref: str, name: str
) -> list[dict[str, Any]]:
    """Select spill flags belonging to a phase by declaration pointer or phase name."""
    matched: list[dict[str, Any]] = []
    qualified = f"probe.json:{ref}"
    for flag in flags:
        decl = flag.get("declaration")
        if decl in (qualified, ref):
            matched.append(dict(flag))
        elif decl is None and flag.get("phase") == name:
            matched.append(dict(flag))
        elif isinstance(decl, str) and not decl.startswith(("probe.json:/", "/")) and decl == name:
            matched.append(dict(flag))
    return matched


def _site(facts: _Facts, ref: str, kind: SiteKind):
    return next(
        s for s in facts.plan.sites if any(m.ref == ref and m.kind == kind for m in s.marks)
    )


def _echo(site, kind: SiteKind, ref: str) -> str:
    text = next(m.text for m in site.marks if m.ref == ref and m.kind == kind)
    return f"{site.line}: {text}"


def _call_sites(facts: _Facts, site) -> int:
    """How many call sites the function holding the region has; the kernel's
    entry is launched, which counts as one."""
    for scope in facts.plan.scopes:
        if scope.file == site.file and scope.lines[0] <= site.line <= scope.lines[1]:
            return 1 if scope.is_kernel_entry else scope.called_from
    return 0


def _async_rows(facts: _Facts) -> list[dict]:
    t, rows = facts.timeline, []
    for index, op in enumerate(facts.probe.async_ops):
        ref = f"/async/{index}"
        issue = t.issues.get(ref, np.zeros(0, ISSUE))
        issuers = np.unique(issue["segment"] % t.warps_per_cta)
        consumers: dict[str, list[np.ndarray]] = {}
        for wait_ref, span in t.spans.items():
            if wait_ref.startswith(ref + "/wait/"):
                for warp in np.unique(span["segment"] % t.warps_per_cta):
                    group = facts.group_of_warp[int(warp)]
                    consumers.setdefault(group, []).append(
                        span[span["segment"] % t.warps_per_cta == warp]
                    )
        all_waits = _waits_of(t.spans, ref)
        local_ctas = local_async_ctas(all_waits, issue, t.warps_per_cta)
        rows.append(
            {
                "name": op.name,
                "issued_by": ",".join(dict.fromkeys(facts.group_of_warp[int(w)] for w in issuers))
                or None,
                "issued": int(len(issue)),
                "consumers": [
                    _consumer(facts, group, np.concatenate(spans), issue, ref, local_ctas)
                    for group, spans in consumers.items()
                ],
            }
        )
    return rows


def _consumer(
    facts: _Facts,
    group: str,
    waits: np.ndarray,
    issue: np.ndarray,
    ref: str,
    local_ctas: frozenset[int] = frozenset(),
) -> dict:
    """Waits of one group on one operation. A wait pairs with the issue of the
    same slot (all slots are 0 when none is given, which is pairing by order)
    in its pairing scope: per-warp for CTAs in `local_ctas`, per-CTA otherwise."""
    t = facts.timeline
    waits = waits[np.lexsort((waits["start"], waits["segment"]))]
    scope_i = _async_scope(issue["segment"], t.warps_per_cta, local_ctas)
    scope_w = _async_scope(waits["segment"], t.warps_per_cta, local_ctas)
    unpaired = int(_beyond_issues(waits, issue, t.warps_per_cta, local_ctas).sum())
    # In flight at a wait: issues so far in its scope, minus prior waits in this warp.
    rank = _rank_within(waits["segment"])
    so_far = _count_before(scope_i, issue["time"], scope_w, waits["start"])
    in_flight = so_far - rank
    # It means something only if each waiting warp waits for every issue of its scope; when
    # warps take turns (pingpong) it would grow without end, so it is left out.
    uniq_w_segs, inv_w = np.unique(waits["segment"], return_inverse=True)
    per_warp = np.bincount(inv_w.ravel())
    issues_of = _counts(scope_i, _async_scope(uniq_w_segs, t.warps_per_cta, local_ctas))
    every = bool(len(waits)) and bool((per_warp >= issues_of).all())
    duration = waits["end"] - waits["start"]
    total = _time_of(facts, uniq_w_segs)
    # One warp's waits on one operation do not overlap each other.
    _at_most(duration.sum(), total, "a group waited on one operation longer than it ran", group)
    in_flight_block: dict[str, Any] | None = None
    if every:
        clamped = 0
        neg = in_flight < 0
        if neg.any():
            # Cross-warp anchors read a 32 ns quantized global timer, so two different
            # warps' calibrated timestamps can differ by up to two timer steps around a
            # tick boundary. Same-warp issues share one clock basis with the wait and
            # receive zero jitter slack; only cross-warp issues (`issue["segment"] !=
            # waits["segment"]`) are allowed within `_CROSS_WARP_JITTER_NS`.
            waits_plus = waits["start"] + _CROSS_WARP_JITTER_NS
            scope_with_jitter = _count_before(scope_i, issue["time"], scope_w, waits_plus)
            same_exact = _count_before(
                issue["segment"], issue["time"], waits["segment"], waits["start"]
            )
            same_with_jitter = _count_before(
                issue["segment"], issue["time"], waits["segment"], waits_plus
            )
            in_flight_jitter = (scope_with_jitter - (same_with_jitter - same_exact)) - rank
            _at_least(
                in_flight_jitter.min(),
                0,
                "fewer than none of an operation were in flight",
                group,
            )
            clamped = int(neg.sum())
            in_flight = np.maximum(in_flight, 0)
        mean_at_wait = round(float(in_flight.mean()), 2)
        depth, causal_ok = _reconstructed_depth_stats(
            waits,
            issue,
            t.warps_per_cta,
            total,
            group,
            local_ctas=local_ctas,
            clamped=clamped,
        )
        if causal_ok:
            in_flight_block = {
                "mean": mean_at_wait,
                "max": int(in_flight.max()),
                "mean_in_flight_at_wait_begin": mean_at_wait,
                "mean_depth_while_active": depth[0] if depth is not None else None,
                "mean_depth_over_full_window": depth[1] if depth is not None else None,
            }
            if depth is not None:
                in_flight_block["depth_note"] = (
                    "reconstructed from issue-to-wait_end software probe timestamps; "
                    "reflects observed spans, not hardware completion time"
                )
            if clamped:
                verb = "was" if clamped == 1 else "were"
                in_flight_block["clamped_waits"] = clamped
                in_flight_block["calibration_note"] = (
                    f"{_many(clamped, 'wait')} had a slight negative in-flight count within the "
                    f"{int(_CROSS_WARP_JITTER_NS)} ns cross-warp global timer quantization window "
                    f"and {verb} clamped to 0"
                )
    return {
        "group": group,
        "waits": int(len(waits)),
        "unpaired": unpaired + _unpaired_waits(t, ref),
        "in_flight": in_flight_block,
        "exposed_wait": {
            "share_of_group_pct": _pct(duration.sum(), total),
            "mean_us": round(float(duration.mean()) / 1e3, 3) if len(duration) else None,
            "p99_us": _us(duration, 99),
        },
    }


def _reconstructed_depth_stats(
    waits: np.ndarray,
    issue: np.ndarray,
    warps_per_cta: int,
    total_warp_ns: float,
    group: str,
    *,
    local_ctas: frozenset[int] = frozenset(),
    clamped: int = 0,
) -> tuple[tuple[float, float] | None, bool]:
    """Time-weighted reconstructed in-flight depth while active and over the full warp window.

    Returns `(stats_or_None, same_warp_causal_ok)`. Pairs each consumer warp's k-th wait on
    `(scope, slot)` with the k-th issue on `(scope, slot)` where `scope` is per-warp for CTAs
    in `local_ctas` and per-CTA otherwise. Returns `(None, False)` on same-warp causal violation
    (`issue_time > wait_start` or `wait_end <= issue_time`), and `(None, True)` on non-bijective
    slot pairing.
    """
    if not len(waits) or not len(issue):
        return None, True
    i_major_raw = _async_scope(issue["segment"], warps_per_cta, local_ctas)
    issue_order = np.lexsort((issue["time"], issue["slot"], i_major_raw))
    i_major = i_major_raw[issue_order]
    i_slot = issue["slot"][issue_order]
    i_time = issue["time"][issue_order]
    i_seg = issue["segment"][issue_order]
    i_rank = _rank_within(_key(i_major, i_slot))

    i_keys = np.empty(len(issue), _PAIR_KEY)
    i_keys["cta"], i_keys["slot"], i_keys["rank"] = i_major, i_slot, i_rank

    w_major = _async_scope(waits["segment"], warps_per_cta, local_ctas)
    w_slot = waits["slot"]
    w_rank = _rank_within(_key(waits["segment"], w_slot))
    w_keys = np.empty(len(waits), _PAIR_KEY)
    w_keys["cta"], w_keys["slot"], w_keys["rank"] = w_major, w_slot, w_rank

    pos = np.searchsorted(i_keys, w_keys)
    valid = (pos < len(i_keys)) & (i_keys[np.minimum(pos, len(i_keys) - 1)] == w_keys)
    if valid.any():
        v_pos = pos[valid]
        v_starts = i_time[v_pos]
        v_ends = waits["end"][valid]
        v_same = waits["segment"][valid] == i_seg[v_pos]
        same_bad = v_same & ((v_starts > waits["start"][valid]) | (v_ends <= v_starts))
        if same_bad.any():
            return None, False
        xwarp_bad = (~v_same) & (v_ends + _CROSS_WARP_JITTER_NS < v_starts)
        if xwarp_bad.any():
            return None, bool(clamped)
    if not valid.all():
        return None, True
    uniq_segs, inv_segs = np.unique(waits["segment"], return_inverse=True)
    expected = _counts(i_major_raw, _async_scope(uniq_segs, warps_per_cta, local_ctas))
    if not (np.bincount(inv_segs.ravel()) == expected).all():
        return None, True
    starts = i_time[pos]
    ends = waits["end"]
    segs = waits["segment"]
    positive = ends > starts
    if not positive.any():
        return (0.0, 0.0), True
    paired = np.empty(int(positive.sum()), _INTERVAL)
    paired["segment"] = segs[positive]
    paired["start"] = starts[positive]
    paired["end"] = ends[positive]
    weighted_ns = float((paired["end"] - paired["start"]).sum())
    active_ns = _union_length(paired)
    if active_ns > 0.0:
        _at_least(
            weighted_ns,
            active_ns,
            "time-weighted async depth integral is below its active duration",
            group,
        )
    mean_active = round(weighted_ns / active_ns, 2) if active_ns > 0.0 else 0.0
    mean_full = round(weighted_ns / total_warp_ns, 2) if total_warp_ns > 0.0 else 0.0
    return (mean_active, mean_full), True


def _count_before(major: np.ndarray, time: np.ndarray, at_major: np.ndarray, at: np.ndarray):
    """For each (at_major, at): how many (major, time) have the same major and a time
    not after it. Sorted together, without packing the two into one float."""
    n = len(major)
    kind = np.concatenate([np.zeros(n), np.ones(len(at_major))])  # at equal times, issues first
    order = np.lexsort((kind, np.concatenate([time, at]), np.concatenate([major, at_major])))
    is_issue = order < n
    issues_so_far = np.cumsum(is_issue)
    keys = np.concatenate([major, at_major])[order]
    first = np.concatenate([[True], keys[1:] != keys[:-1]])
    group_start = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    before_group = np.where(group_start > 0, issues_so_far[group_start - 1], 0)
    counted = np.empty(len(at_major), np.int64)
    counted[order[~is_issue] - n] = (issues_so_far - before_group)[~is_issue]
    return counted


def _unpaired_waits(t: Timeline, ref: str) -> int:
    return sum(n for r, n in t.unpaired.items() if r.startswith(ref + "/wait/"))


def _key(major: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """One integer for a (segment or CTA, slot) pair."""
    return major.astype(np.int64) * (1 << 32) + slot.astype(np.int64)


def _rank_within(keys: np.ndarray) -> np.ndarray:
    """For keys whose equal values come in time order: 0, 1, 2 … within each value."""
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    starts = (
        np.concatenate([[0], np.nonzero(ordered[1:] != ordered[:-1])[0] + 1]) if len(keys) else []
    )
    sizes = np.diff(np.append(starts, len(keys))).astype(np.int64)
    rank = np.empty(len(keys), np.int64)
    rank[order] = np.arange(len(keys)) - np.repeat(np.asarray(starts, np.int64), sizes)
    return rank


def _counts(pool: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """How many values of `pool` equal each value of `keys`."""
    ordered = np.sort(pool)
    return np.searchsorted(ordered, keys, "right") - np.searchsorted(ordered, keys, "left")


def _sm_rows(facts: _Facts) -> dict:
    """Per SM: the share of the kernel's window with a CTA on it, and the most
    CTAs on it at once."""
    w = facts.timeline.warps
    if not len(w):
        return {"busy_pct": None, "ctas_per_sm": None}
    order, starts = np.argsort(w["cta"], kind="stable"), _starts(w["cta"])
    start = np.minimum.reduceat(w["start"][order], starts)  # one CTA: its first warp in,
    end = np.maximum.reduceat(w["end"][order], starts)  # its last warp out
    sm = w["sm"][order][starts]
    window = float(w["end"].max())
    busy, most = [], []
    for one in np.unique(sm):
        s, e = start[sm == one], end[sm == one]
        events = np.concatenate(
            [np.stack([s, np.ones_like(s)], 1), np.stack([e, -np.ones_like(e)], 1)]
        )
        events = events[np.lexsort((events[:, 1], events[:, 0]))]
        level = np.cumsum(events[:, 1])
        with_a_cta = float(np.diff(events[:, 0])[level[:-1] > 0].sum())
        # The CTAs of one SM run between the first warp in and the last warp out, so
        # the time it had one on it lies inside the kernel's window.
        _at_most(
            with_a_cta,
            window,
            "an SM had a CTA on it for longer than the kernel ran",
            f"SM {int(one)}",
        )
        busy.append(with_a_cta)
        most.append(int(level.max()))
    # Dividing by one positive window keeps the order, so these are the three shares.
    return {
        "busy_pct": {
            "min": _pct(min(busy), window),
            "median": _pct(float(np.median(busy)), window),
            "max": _pct(max(busy), window),
        },
        "ctas_per_sm": {"min": min(most), "max": max(most)},
    }


def _starts(keys: np.ndarray) -> np.ndarray:
    """Where each run of equal keys begins, once sorted."""
    ordered = np.sort(keys, kind="stable")
    return np.concatenate([[0], np.nonzero(ordered[1:] != ordered[:-1])[0] + 1])


def _diagnostic_quality(facts: _Facts) -> dict[str, Any]:
    """Multi-dimensional evaluation of probe diagnostic informativeness (separate from validity).

    Evaluates six independent signals across roles and phases rather than raw event
    density alone: low-granularity outer shells, single-phase exclusive monopoly,
    redundant parent-child wrappers, unobserved warp lanes, bimodal empty branches,
    and missing waiting/async visibility.
    """
    t = facts.timeline
    started_warps = len(t.warps)
    if started_warps == 0:
        return {
            "grade": "F",
            "events_per_warp": 0.0,
            "unobserved_warps": [],
            "missing_warps": [],
            "per_role": {},
            "signals": [
                {
                    "kind": "no_warps_recorded",
                    "severity": "critical",
                    "message": "no warp anchors were recorded in this timeline",
                    "measured": {"started_warps": 0},
                }
            ],
            "warnings": ["no_warps_recorded"],
        }

    wpc = max(int(t.warps_per_cta), 1)
    explicit = expand_warp_roles(facts.probe.warp_roles, warps_per_cta=wpc)
    w_lanes = t.warps["warp"].astype(np.int64)
    seg_time_map = dict(zip(t.warps["segment"].tolist(), facts.warp_time.tolist(), strict=True))
    observed_set, unreliable_set = warp_anchor_sets(t.warps)
    observed_lanes = sorted(observed_set)
    kernel_window_ns = float(t.warps["end"].max())

    lane_events = [0] * wpc
    lane_has_wait = [False] * wpc
    lane_max_ep = [0.0] * wpc
    total_events = 0
    max_ep_global = 0.0

    def _record_lanes(segments: np.ndarray, *, is_wait: bool) -> None:
        nonlocal total_events, max_ep_global
        cnt = len(segments)
        if not cnt:
            return
        total_events += cnt
        lanes = (segments % wpc).astype(np.int64)
        for wl in np.unique(lanes).tolist():
            mask = lanes == wl
            w_cnt = int(mask.sum())
            lane_events[wl] += w_cnt
            if is_wait:
                lane_has_wait[wl] = True
            ep = w_cnt / int(len(np.unique(segments[mask])))
            lane_max_ep[wl] = max(lane_max_ep[wl], ep)
            max_ep_global = max(max_ep_global, ep)

    table = t.nested
    length = np.maximum(0.0, table["end"] - table["start"]) if len(table) else np.zeros(0)
    inner = np.zeros(len(table))
    has_parent = table["parent"] >= 0 if len(table) else np.zeros(0, bool)
    child_dur_by_pair: dict[tuple[int, int], float] = {}
    if has_parent.any():
        np.add.at(inner, table["parent"][has_parent], length[has_parent])
        for p_r, c_r, dur in zip(
            table["ref"][table["parent"][has_parent]].tolist(),
            table["ref"][has_parent].tolist(),
            length[has_parent].tolist(),
            strict=True,
        ):
            key = (p_r, c_r)
            child_dur_by_pair[key] = child_dur_by_pair.get(key, 0.0) + dur

    phase_stats: list[dict[str, Any]] = []
    max_phase_exec_total_pct = 0.0
    for idx, ref in enumerate(t.refs):
        region, span = _region(facts, ref), t.spans[ref]
        count = len(span)
        mine = table["ref"] == idx
        durs = length[mine]
        inc_ns = float(durs.sum())
        exc_ns = float((durs - inner[mine]).sum())
        has_children = bool(inner[mine].sum() > 0.0)

        exec_segs, inv_seg = np.unique(span["segment"], return_inverse=True)
        n_exec_segs = len(exec_segs)
        exec_lanes = (
            sorted({int(w) for w in np.unique(span["segment"] % wpc).tolist()}) if count else []
        )
        exec_seg_time = sum(seg_time_map.get(s, 0.0) for s in exec_segs.tolist())
        exec_total_pct = (100.0 * inc_ns / exec_seg_time) if exec_seg_time > 0.0 else 0.0
        max_phase_exec_total_pct = max(max_phase_exec_total_pct, exec_total_pct)
        _record_lanes(span["segment"], is_wait=region.waiting)

        # Per-lane exclusive duration, child presence, and executing warp time so each role
        # computes its own dominant phase share without cross-role dilution.
        lane_exc_ns: dict[int, float] = {}
        lane_has_child: dict[int, bool] = {}
        lane_seg_time: dict[int, float] = {}
        if count:
            mine_lanes = (table["segment"][mine] % wpc).astype(np.int64)
            exc_by_lane = np.bincount(mine_lanes, weights=durs - inner[mine], minlength=wpc)
            inn_by_lane = np.bincount(mine_lanes, weights=inner[mine], minlength=wpc)
            for wl in exec_lanes:
                lane_exc_ns[wl] = float(exc_by_lane[wl])
                lane_has_child[wl] = bool(inn_by_lane[wl] > 0.0)
            for s in exec_segs.tolist():
                wl = s % wpc
                lane_seg_time[wl] = lane_seg_time.get(wl, 0.0) + seg_time_map.get(s, 0.0)

        best_empty: dict[str, Any] | None = None
        if count >= 2:
            uniq_c, inv_c = np.unique(span["segment"] // wpc, return_inverse=True)
            scopes: list[tuple[str, np.ndarray]] = []
            if len(uniq_c) >= 2:
                scopes.append(("cta", np.bincount(inv_c.ravel(), weights=durs)))
            if n_exec_segs >= 2:
                scopes.append(("warp", np.bincount(inv_seg.ravel(), weights=durs)))
            if count > n_exec_segs:
                scopes.append(("execution", durs))
            for scope_name, vals in scopes:
                st = bimodal_empty_stats(vals)
                if st and (
                    best_empty is None or float(st["empty_fraction"]) > best_empty["empty_fraction"]
                ):
                    best_empty = {"scope": scope_name, **st}

        direct_children = [
            (c_r, dur) for (p_r, c_r), dur in child_dur_by_pair.items() if p_r == idx
        ]
        top_child_idx, top_child_dur = (
            max(direct_children, key=lambda item: item[1])
            if direct_children and inc_ns > 0.0
            else (-1, 0.0)
        )
        phase_stats.append(
            {
                "index": idx,
                "ref": ref,
                "name": region.name,
                "count": count,
                "exec_lanes": exec_lanes,
                "inclusive_ns": inc_ns,
                "has_children": has_children,
                "lane_exc_ns": lane_exc_ns,
                "lane_has_child": lane_has_child,
                "lane_seg_time": lane_seg_time,
                "self_ratio": (exc_ns / inc_ns) if inc_ns > 0.0 else 1.0,
                "top_child_idx": top_child_idx,
                "max_child_share": (top_child_dur / inc_ns) if inc_ns > 0.0 else 0.0,
                "empty_branch": best_empty,
            }
        )

    # Async issues do NOT mark a producer lane as having wait probes; only waits do.
    for rows in t.issues.values():
        _record_lanes(rows["segment"], is_wait=False)
    for span_ref, rows in t.spans.items():
        if "/wait/" in span_ref:
            _record_lanes(rows["segment"], is_wait=True)

    events_per_warp = round(total_events / started_warps, 2)
    active_lanes = {w for w in observed_lanes if lane_events[w] > 0}
    unprobed_lanes = [
        w for w in observed_lanes if w not in active_lanes and explicit.get(w) != WarpRoleState.IDLE
    ]
    missing_warps = [w for w in unprobed_lanes if w in unreliable_set]
    unobserved_warps = [w for w in unprobed_lanes if w not in unreliable_set]
    missing_frac = len(missing_warps) / len(observed_lanes) if observed_lanes else 0.0
    unobserved_frac = len(unobserved_warps) / len(observed_lanes) if observed_lanes else 0.0

    redundant_parents = [
        p
        for p in phase_stats
        if p["has_children"]
        and p["inclusive_ns"] > 0.0
        and p["self_ratio"] < 0.02
        and p["max_child_share"] >= 0.90
    ]
    empty_branch_phases = [
        p
        for p in phase_stats
        if p["empty_branch"] is not None and float(p["empty_branch"]["empty_fraction"]) >= 0.25
    ]
    has_any_wait_or_async = any(r.waiting for r in facts.probe.regions) or bool(
        facts.probe.async_ops
    )
    missing_wait = (
        not has_any_wait_or_async
        and bool(t.refs)
        and total_events > 0
        and (
            kernel_window_ns >= 10_000.0
            or max_ep_global >= 4.0
            or max_phase_exec_total_pct >= 50.0
        )
    )

    def _role_row(
        grade: str,
        warps: list[int],
        *,
        epw: float = 0.0,
        dom_name: str | None = None,
        dom_self_pct: float | None = None,
        repeated: bool = False,
        has_wait: bool = False,
        unobserved: bool = False,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "grade": grade,
            "warps": _warp_list(warps),
            "events_per_warp": epw,
            "dominant_phase": dom_name,
            "dominant_self_pct": round(dom_self_pct, 1) if dom_self_pct is not None else None,
            "has_repeated_inner_work": repeated,
            "has_wait_probes": has_wait,
            "unobserved": unobserved,
            "warnings": warnings if warnings is not None else [],
        }

    # Per-role diagnostics so high-frequency warps cannot mask coarse or blind roles.
    per_role: dict[str, dict[str, Any]] = {}
    shell_roles: list[str] = []
    active_role_names: list[str] = []
    monopoly_hits: list[tuple[str, float, list[int]]] = []
    redundant_refs = {p["ref"] for p in redundant_parents}
    empty_by_ref = {p["ref"]: p for p in empty_branch_phases}
    unobs_set = set(unobserved_warps)
    miss_set = set(missing_warps)

    for role_name in dict.fromkeys(facts.group_of_warp.values()):
        role_warps = [
            w for w, g in facts.group_of_warp.items() if g == role_name and w in observed_set
        ]
        if not role_warps:
            continue
        unobs_w = [w for w in role_warps if w in unobs_set]
        miss_w = [w for w in role_warps if w in miss_set]
        idle_w = [
            w for w in role_warps if w not in active_lanes and explicit.get(w) == WarpRoleState.IDLE
        ]
        act_w = [w for w in role_warps if w in active_lanes]

        if not act_w:
            if miss_w and not unobs_w:
                per_role[role_name] = _role_row("F", miss_w, warnings=["missing_warps"])
            elif unobs_w and not miss_w:
                per_role[role_name] = _role_row(
                    "F", unobs_w, unobserved=True, warnings=["unobserved_warps"]
                )
            elif idle_w and not unobs_w and not miss_w:
                per_role[role_name] = _role_row("A", idle_w)
            else:
                for tag, lanes_sub, is_u in (
                    ("unobserved", unobs_w, True),
                    ("missing", miss_w, False),
                ):
                    if lanes_sub:
                        k = tag if tag not in per_role else f"{role_name}:{tag}"
                        per_role[k] = _role_row(
                            "F", lanes_sub, unobserved=is_u, warnings=[f"{tag}_warps"]
                        )
            continue
        for tag, lanes_sub, is_u in (("unobserved", unobs_w, True), ("missing", miss_w, False)):
            if lanes_sub:
                k = tag if tag not in per_role else f"{role_name}:{tag}"
                per_role[k] = _role_row(
                    "F", lanes_sub, unobserved=is_u, warnings=[f"{tag}_warps"]
                )
        role_warps = act_w

        role_seg_count = int(np.isin(w_lanes, role_warps).sum())
        role_epw = (
            round(sum(lane_events[w] for w in role_warps) / role_seg_count, 2)
            if role_seg_count
            else 0.0
        )
        role_set = set(role_warps)
        role_phases = [p for p in phase_stats if p["count"] > 0 and set(p["exec_lanes"]) & role_set]

        active_role_names.append(role_name)
        role_repeated = max((lane_max_ep[w] for w in role_warps), default=0.0) > 2.0
        role_wait = any(lane_has_wait[w] for w in role_warps)

        # Evaluate exclusive self% strictly on this role's executing lanes.
        role_entries: list[tuple[dict[str, Any], float, bool]] = []
        for p in role_phases:
            r_exc = sum(p["lane_exc_ns"].get(w, 0.0) for w in role_warps)
            r_time = sum(p["lane_seg_time"].get(w, 0.0) for w in role_warps)
            r_pct = (100.0 * r_exc / r_time) if r_time > 0.0 else 0.0
            r_has_child = any(p["lane_has_child"].get(w, False) for w in role_warps)
            role_entries.append((p, r_pct, r_has_child))
        leaf_entries = [(p, pct) for p, pct, hc in role_entries if not hc] or [
            (p, pct) for p, pct, _ in role_entries
        ]
        dom_entry = max(leaf_entries, key=lambda item: item[1], default=None)

        role_warnings: list[str] = []
        score = 100
        if role_epw <= 2.0 and not role_repeated:
            shell_roles.append(role_name)
            role_warnings.append("low_granularity_shell")
            score -= 45
        role_monopolies = [(p, pct) for p, pct, hc in role_entries if not hc and pct >= 90.0]
        if role_monopolies:
            role_warnings.append("single_phase_monopoly")
            score -= 40 if max(pct for _, pct in role_monopolies) >= 95.0 else 25
            for p, pct in role_monopolies:
                hit_lanes = [w for w in role_warps if w in p["lane_seg_time"]]
                monopoly_hits.append((p["name"], pct, hit_lanes))
        if any(p["ref"] in redundant_refs for p in role_phases):
            role_warnings.append("parent_child_redundant")
            score -= 20
        role_empties = [p for p in role_phases if p["ref"] in empty_by_ref]
        if role_empties:
            role_warnings.append("empty_branch_candidate")
            top_e = max(float(p["empty_branch"]["empty_fraction"]) for p in role_empties)
            score -= 25 if top_e >= 0.50 else 10
        if missing_wait and not role_wait:
            role_warnings.append("missing_wait_probes")
            score -= 10
        role_grade = "A" if score >= 85 else "B" if score >= 65 else "C" if score >= 40 else "F"
        per_role[role_name] = _role_row(
            role_grade,
            role_warps,
            epw=role_epw,
            dom_name=dom_entry[0]["name"] if dom_entry is not None else None,
            dom_self_pct=dom_entry[1] if dom_entry is not None else None,
            repeated=role_repeated,
            has_wait=role_wait,
            warnings=role_warnings,
        )

    signals: list[dict[str, Any]] = []

    def _sig(kind: str, severity: str, message: str, **measured: Any) -> None:
        signals.append(
            {"kind": kind, "severity": severity, "message": message, "measured": measured}
        )

    if shell_roles or (
        events_per_warp <= 2.0
        and not any(r["has_repeated_inner_work"] for r in per_role.values())
    ):
        all_shells = bool(active_role_names) and len(shell_roles) == len(active_role_names)
        _sig(
            "low_granularity_shell",
            "critical" if (all_shells or events_per_warp <= 2.0) else "warning",
            f"outer-shell granularity detected (events_per_warp={events_per_warp}, "
            f"shell roles={shell_roles or ['all']})",
            events_per_warp=events_per_warp,
            shell_roles=shell_roles,
            active_roles=len(active_role_names),
        )

    if monopoly_hits:
        by_name_m: dict[str, float] = {}
        monopoly_lanes: set[int] = set()
        for name, pct, hit_lanes in monopoly_hits:
            by_name_m[name] = max(by_name_m.get(name, 0.0), pct)
            monopoly_lanes.update(hit_lanes)
        top_name, top_pct = max(by_name_m.items(), key=lambda item: item[1])
        lane_share = len(monopoly_lanes) / len(active_lanes) if active_lanes else 0.0
        _sig(
            "single_phase_monopoly",
            "critical" if (top_pct >= 95.0 and lane_share >= 0.5) else "warning",
            f"phase {top_name!r} accounts for {top_pct:.1f}% exclusive "
            "time on its executing warps with no inner sub-phase breakdown",
            phases=[{"name": n, "self_pct": round(pct, 1)} for n, pct in by_name_m.items()],
            active_lane_fraction=round(lane_share, 3),
        )

    if redundant_parents:
        # Take the union of phase indices across multi-level nesting so intermediate
        # layers are never double-counted into event_share > 1.0.
        redundant_phase_idxs: set[int] = set()
        pairs_info = []
        for p in redundant_parents:
            redundant_phase_idxs.add(p["index"])
            c_idx = p["top_child_idx"]
            c_stat = phase_stats[c_idx] if 0 <= c_idx < len(phase_stats) else None
            if c_stat is not None:
                redundant_phase_idxs.add(c_idx)
            pairs_info.append(
                {
                    "parent": p["name"],
                    "child": c_stat["name"] if c_stat is not None else None,
                    "parent_self_ratio": round(p["self_ratio"], 4),
                    "child_share": round(p["max_child_share"], 4),
                }
            )
        redundant_ev = sum(phase_stats[i]["count"] for i in redundant_phase_idxs)
        ev_share = redundant_ev / total_events if total_events > 0 else 0.0
        _sig(
            "parent_child_redundant",
            "critical" if ev_share >= 0.80 else "warning",
            "nested parent region has < 2% self time and is dominated by a single child region",
            pairs=pairs_info,
            event_share=round(ev_share, 4),
        )

    if unobserved_warps:
        _sig(
            "unobserved_warps",
            "critical" if unobserved_frac >= 0.25 else "warning",
            f"{len(unobserved_warps)} of {len(observed_lanes)} started warp lanes "
            f"({unobserved_frac * 100:.1f}%) have anchors but 0 region or async probes",
            unobserved_warps=unobserved_warps,
            observed_warps=len(observed_lanes),
            unobserved_fraction=round(unobserved_frac, 4),
        )

    if missing_warps:
        _sig(
            "missing_warps",
            "critical" if missing_frac >= 0.25 else "warning",
            f"{len(missing_warps)} of {len(observed_lanes)} started warp lanes "
            f"({missing_frac * 100:.1f}%) have unreliable anchors and 0 region or async probes",
            missing_warps=missing_warps,
            observed_warps=len(observed_lanes),
            missing_fraction=round(missing_frac, 4),
        )

    if empty_branch_phases:
        top_e = max(empty_branch_phases, key=lambda p: float(p["empty_branch"]["empty_fraction"]))
        max_frac = float(top_e["empty_branch"]["empty_fraction"])
        _sig(
            "empty_branch_candidate",
            "critical" if max_frac >= 0.50 else "warning",
            f"phase {top_e['name']!r} shows a bimodal short empty-path cluster "
            f"({max_frac * 100:.1f}% of executing {top_e['empty_branch']['scope']}s)",
            phases=[
                {
                    "name": p["name"],
                    "scope": p["empty_branch"]["scope"],
                    "empty_fraction": round(float(p["empty_branch"]["empty_fraction"]), 4),
                    "short_median_ns": p["empty_branch"]["short_median_ns"],
                    "long_median_ns": p["empty_branch"]["long_median_ns"],
                }
                for p in empty_branch_phases
            ],
        )

    if missing_wait:
        _sig(
            "missing_wait_probes",
            "warning",
            "kernel has substantial active execution but 0 waiting regions and 0 async "
            "operations declared in probe.json",
            waiting_regions=0,
            async_ops=0,
            kernel_window_us=round(kernel_window_ns / 1e3, 3),
        )

    critical_kinds = {s["kind"] for s in signals if s["severity"] == "critical"}
    warning_kinds = {s["kind"] for s in signals if s["severity"] == "warning"}
    if (
        len(critical_kinds) >= 2
        or unobserved_frac >= 0.50
        or missing_frac >= 0.50
        or ("low_granularity_shell" in critical_kinds and events_per_warp <= 1.5)
    ):
        grade = "F"
    elif len(critical_kinds) == 1 or len(warning_kinds) >= 3:
        grade = "C"
    elif len(warning_kinds) >= 1:
        grade = "B"
    else:
        grade = "A"

    return {
        "grade": grade,
        "events_per_warp": events_per_warp,
        "unobserved_warps": unobserved_warps,
        "missing_warps": missing_warps,
        "per_role": per_role,
        "signals": signals,
        "warnings": list(dict.fromkeys(s["kind"] for s in signals)),
    }


METRICS: dict[str, Callable[[_Facts], Any]] = {
    "kernel_window_us": _kernel_window,
    "partial": _partial,
    "rates": _rate_rows,
    "groups": _group_rows,
    "phases": _phase_rows,
    "async": _async_rows,
    "sm": _sm_rows,
    "diagnostic_quality": _diagnostic_quality,
}
