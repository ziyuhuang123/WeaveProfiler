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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.formats import records
from weaveprof.formats.feedback import Problem
from weaveprof.formats.probe import ProbeSpec, expand_warp_roles, resolve_warp_roles
from weaveprof.formats.vocab import Action, Check
from weaveprof.frontends.base import InjectionPlan, RecorderConstants, SiteKind
from weaveprof.model import (
    RATE_NONE,
    RATE_OTHERS,
    RATE_OWN,
    RATE_SM_FIT,
    CaptureData,
    Timeline,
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
        waits_without_issue[op] = int(_beyond_issues(waits, issue, warps_per_cta).sum())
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


def _beyond_issues(waits: np.ndarray, issue: np.ndarray, warps_per_cta: int) -> np.ndarray:
    """Which waits have no issue to pair with: a warp's k-th wait on slot s, when its
    CTA issued fewer than k on s. `waits` in time order within each warp."""
    issued = _counts(
        _key(issue["segment"] // warps_per_cta, issue["slot"]),
        _key(waits["segment"] // warps_per_cta, waits["slot"]),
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


ALIGN_LIMIT_PCT = 1.0  # beyond max(1%, 10 us), curves are not placed on the records' axis
ALIGN_LIMIT_NS = 10_000  # 10 us absolute alignment floor for short kernels


def align_hardware(
    timeline: Timeline, window_ns: tuple[int, int] | None, samples: np.ndarray | None, source: str
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """One GPU's hardware samples on the records' time axis (ns from the first warp's
    start), within the kernel's window, and summary.json's `hardware` part for it.

    The records' clock is the GPU's global timer; the samples and the kernel's launch are
    on the collector's clock. The two differ by a constant: the kernel's start on the
    collector's clock is taken as the first warp's start. How well that holds is
    checked at the other end: the kernel's duration against the records' window. Beyond
    max(ALIGN_LIMIT_PCT of the kernel's duration, ALIGN_LIMIT_NS) the samples are not
    placed, and why is said. Nothing is stretched, only moved.
    """
    block: dict[str, Any] = {"available": False, "source": source}
    if samples is None:
        block["why"] = "no hardware samples for this GPU"
        return None, block
    if window_ns is None:
        block["why"] = "the profiled launch is not in the collector's trace"
        return None, block
    start, end = window_ns
    span = end - start
    last = float(timeline.warps["end"].max()) if len(timeline.warps) else 0.0
    diff_ns = abs(span - last)
    error = diff_ns / span * 100 if span > 0 else float("inf")
    limit_ns = max(span * ALIGN_LIMIT_PCT / 100.0, float(ALIGN_LIMIT_NS)) if span > 0 else 0.0
    block["alignment_error_pct"] = round(error, 3)
    if span <= 0 or diff_ns > limit_ns:
        limit_us = ALIGN_LIMIT_NS / 1e3
        block["why"] = (
            f"the records' window and the kernel's duration differ by {error:.2f}% "
            f"({diff_ns / 1e3:.1f} us), more than max({ALIGN_LIMIT_PCT:g}%, {limit_us:g} us): "
            "the curves are not placed"
        )
        block["_alignment_failed"] = True
        return None, block
    t = samples["time"] - start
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
            f"not collected: no sample falls in the kernel's window (0 to {span} ns): {where}"
        )
        block["samples_in_window"] = 0
        block["not_collected"] = True  # treated the same as a GPU with no metrics at all (code 2)
        return None, block
    aligned = samples[inside].copy()
    aligned["time"] = t[inside]
    block.update(available=True, samples_in_window=int(inside.sum()))
    block["curves"] = {
        name: _curve_stats(aligned[name]) for name in aligned.dtype.names if name != "time"
    }
    return aligned, block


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
    if not len(values) or np.isnan(values).all():
        return None
    mean, peak = round(float(np.nanmean(values)), 1), round(float(np.nanmax(values)), 1)
    # A mean of these samples lies at or below the largest of them (rounding keeps the
    # order). Not bounded by 100: what a curve counts as full scale is the device
    # description's business, not this module's.
    _at_most(mean, peak, "a curve's mean is above its own peak")
    return {"mean": mean, "peak": peak}


def _groups(timeline: Timeline, probe: ProbeSpec) -> dict[int, str]:
    """Warp number in the CTA -> group name.

    Uses the shared three-tier `resolve_warp_roles` rules (explicit `probe.warp_roles`,
    deduplicated order-preserving `Region.role`, and differentiated region fallback) so
    `summary.json` stays aligned with the overview figure and Perfetto tracks, while
    preserving `(no phase)` for idle warps, `warps X-Y` for uniform role-less kernels,
    and collision disambiguation when distinct execution sets share a role name
    (UI 4.2 `groups`).
    """
    wpc = timeline.warps_per_cta
    explicit = expand_warp_roles(probe.warp_roles, warps_per_cta=wpc)
    if wpc <= 0:
        return {}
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
        durs = np.maximum(0.0, rows["end"] - rows["start"])
        counts = np.bincount(warps_arr, minlength=wpc)
        dur_sums = np.bincount(warps_arr, weights=durs, minlength=wpc)
        for w in range(wpc):
            if counts[w] > 0:
                executed[w].append(reg_idx)
                durations[(w, reg_idx)] = float(dur_sums[w])

    active_issues: dict[int, str] = {}
    for op_ref, rows in sorted(timeline.issues.items()):
        if not len(rows):
            continue
        parts = op_ref.strip("/").split("/")
        if len(parts) >= 2 and parts[0] == "async" and parts[1].isdigit():
            idx = int(parts[1])
            op_name = probe.async_ops[idx].name if idx < len(probe.async_ops) else op_ref
        else:
            op_name = op_ref
        for w in np.unique(rows["segment"] % wpc).tolist():
            active_issues.setdefault(int(w), op_name)

    by_key: dict[tuple[str, Any], list[int]] = {}
    for warp, reg_list in executed.items():
        if warp in explicit:
            key: tuple[str, Any] = ("explicit", explicit[warp])
        elif reg_list:
            key = ("executed", frozenset(reg_list))
        elif warp in active_issues:
            key = ("async_issue", active_issues[warp])
        else:
            key = ("idle", ())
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
    )

    names: dict[int, str] = {}
    for (kind, payload), warps in by_key.items():
        if kind == "explicit":
            name = str(payload)
        elif kind == "idle":
            name = "(no phase)"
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
    for index, ref in enumerate(t.refs):
        region, span = _region(facts, ref), t.spans[ref]
        mine = table["ref"] == index
        warps = span["segment"] % t.warps_per_cta
        executed_by = np.unique(warps)
        total = _time_of(facts, t.warps["segment"][np.isin(t.warps["warp"], executed_by)])
        durations = length[mine]
        where = f"{region.name}/{region.role}" if region.role else region.name
        where = f"{where}, {_many(len(span), 'execution')} by warps {_warp_list(executed_by)}"
        # One region's executions do not overlap inside one warp, and what nests inside
        # an execution lies within it, so neither can outgrow the warps that ran them.
        _at_most(durations.sum(), total, "a phase ran longer than the warps that ran it", where)
        _at_most(
            inner[mine].sum(),
            durations.sum(),
            "the phases nested inside a phase last longer than it does",
            where,
        )
        ctas = int(len(np.unique(span["segment"] // t.warps_per_cta)))
        _at_most(
            ctas,
            int(len(np.unique(t.warps["cta"]))),
            "a phase ran on more CTAs than ever started",
            where,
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
                "waiting": region.waiting,
                "warps": _warp_list(executed_by),
                "ctas": ctas,
                "call_sites": _call_sites(facts, begin),
                "first_line": _echo(begin, SiteKind.REGION_BEGIN, ref),
                "last_line": _echo(end, SiteKind.REGION_END, ref),
                "count": int(len(span)),
                "count_by_warp": by_warp,
                "total_pct": _pct(durations.sum(), total),
                "self_pct": _pct((durations - inner[mine]).sum(), total),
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
        rows.append(
            {
                "name": op.name,
                "issued_by": ",".join(dict.fromkeys(facts.group_of_warp[int(w)] for w in issuers))
                or None,
                "issued": int(len(issue)),
                "consumers": [
                    _consumer(facts, group, np.concatenate(spans), issue, ref)
                    for group, spans in consumers.items()
                ],
            }
        )
    return rows


def _consumer(facts: _Facts, group: str, waits: np.ndarray, issue: np.ndarray, ref: str) -> dict:
    """Waits of one group on one operation. A wait pairs with the issue of the
    same slot (all slots are 0 when none is given, which is pairing by order)
    in the same CTA: the k-th wait of a warp on slot s with the k-th issue on s."""
    t = facts.timeline
    waits = waits[np.lexsort((waits["start"], waits["segment"]))]
    cta = waits["segment"] // t.warps_per_cta
    issue_cta = issue["segment"] // t.warps_per_cta
    unpaired = int(_beyond_issues(waits, issue, t.warps_per_cta).sum())
    # In flight at a wait: issues in its CTA so far, minus waits before it in this warp.
    rank = _rank_within(waits["segment"])
    so_far = _count_before(issue_cta, issue["time"], cta, waits["start"])
    in_flight = so_far - rank
    # It means something only if each waiting warp waits for every issue of its CTA; when
    # warps take turns (pingpong) it would grow without end, so it is left out.
    per_warp = np.bincount(np.unique(waits["segment"], return_inverse=True)[1].ravel())
    issues_of = _counts(issue_cta, np.unique(waits["segment"]) // t.warps_per_cta)
    every = bool(len(waits)) and bool((per_warp >= issues_of).all())
    duration = waits["end"] - waits["start"]
    total = _time_of(facts, np.unique(waits["segment"]))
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
            cta_with_jitter = _count_before(issue_cta, issue["time"], cta, waits_plus)
            same_exact = _count_before(
                issue["segment"], issue["time"], waits["segment"], waits["start"]
            )
            same_with_jitter = _count_before(
                issue["segment"], issue["time"], waits["segment"], waits_plus
            )
            in_flight_jitter = (cta_with_jitter - (same_with_jitter - same_exact)) - rank
            _at_least(
                in_flight_jitter.min(),
                0,
                "fewer than none of an operation were in flight",
                group,
            )
            clamped = int(neg.sum())
            in_flight = np.maximum(in_flight, 0)
        in_flight_block = {
            "mean": round(float(in_flight.mean()), 2),
            "max": int(in_flight.max()),
        }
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


METRICS: dict[str, Callable[[_Facts], Any]] = {
    "kernel_window_us": _kernel_window,
    "partial": _partial,
    "rates": _rate_rows,
    "groups": _group_rows,
    "phases": _phase_rows,
    "async": _async_rows,
    "sm": _sm_rows,
}
