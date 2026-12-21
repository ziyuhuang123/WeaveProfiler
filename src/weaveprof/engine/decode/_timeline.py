"""Records to times: the record layout, per-warp rates, and region/wait pairing.

Responsible for: reading `records.bin`, fitting each warp's cycles-to-nanoseconds line,
pairing region begins with ends and waits with issues, and the `Impossible` bound errors.
Not responsible for: aligning collector samples, or computing summary metrics.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.engine.formats import records
from weaveprof.engine.formats.feedback import Problem
from weaveprof.engine.formats.probe import (
    ProbeSpec,
)
from weaveprof.engine.formats.vocab import Action, Check
from weaveprof.engine.frontends.base import InjectionPlan, RecorderConstants, SiteKind
from weaveprof.engine.model import (
    CROSS_WARP_JITTER_NS,
    RATE_NONE,
    RATE_OTHERS,
    RATE_OWN,
    RATE_SM_FIT,
    Timeline,
    local_async_ctas,
)

END = 0x8000_0000


_FIRST = 3  # records 0..2 of a segment: header, entry anchor, its cycle counter


WARP = np.dtype(
    [
        ("segment", "<i8"),
        ("cta", "<i8"),
        ("warp", "<i8"),
        ("sm", "<i8"),  # the stable display row (see `cu_rows`)
        ("physical_id", "<i8"),  # the hardware identity the anchor carried, never re-ranked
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


_CROSS_WARP_JITTER_NS = CROSS_WARP_JITTER_NS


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


class Uncalibrated(Exception):
    """The wall-timer inputs cannot support one honest timeline across domains.

    Raised when an explicit timer rate or domain declaration is invalid, an observed
    unit belongs to no declared domain, or activity spans domains whose constant clock
    offsets were never calibrated. The decoder then refuses the unified timeline
    instead of zeroing each domain at its own earliest entry: that subtraction assumes
    every domain started work together, and turns real serial scheduling (domain A
    [0,100], domain B [200,300]) into fabricated concurrency.

    Carries its own `Problem` with `who="user"`: calibration is a capability of the
    machine and its platform backend, not something an agent's input can fix.
    `pipeline.profile` routes it to exit code 2 (STOP), and `export_trace` to a
    refusal of the post-hoc trace.
    """

    def __init__(self, what: str, measured: dict[str, Any] | None = None) -> None:
        super().__init__(what)
        self.measured = measured or {}

    def problem(self) -> Problem:
        """The one problem this failure is reported as."""
        return Problem(
            check=Check.ENVIRONMENT,
            what=f"the wall timer cannot support a unified timeline: {self}",
            measured=self.measured,
            action=Action.NONE,
            who="user",
        )

    @property
    def next(self) -> str:
        """What to do about it: the one sentence feedback.json ends with."""
        return (
            "Tell the user the wall-timer declaration or cross-domain calibration is "
            "insufficient for a unified timeline, so none of this decode is used. "
            "Calibrate the domain offsets on this machine, fix the device description, "
            "or profile a device whose activity stays in one timer domain."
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
    records_file: Path,
    constants: RecorderConstants,
    plan: InjectionPlan,
    cu_rows: Mapping[int, int] | None = None,
    *,
    timer_hz: int = 1_000_000_000,
    timer_domains: Sequence[Sequence[int]] = (),
    timer_domain_offsets_ticks: Mapping[int, int] | None = None,
    timer_domain_uncertainty_ns: int | None = None,
) -> Timeline:
    """Decode one GPU's record buffer. Unpaired or out-of-order records are
    counted in the timeline, not raised: judging them is the records check's.

    `timer_hz` is the device description's wall-anchor tick rate: the anchors are
    counts of that timer, and every time below is in nanoseconds. `timer_domains`
    are its groups of compute units with independent static timer zeros, and
    `timer_domain_offsets_ticks` the calibrated constant offset of each domain's
    timer relative to domain 0 (see `timeline_of`).
    """
    raw = records_file.read_bytes()
    buffer = records.split(raw, constants.segment_log2, constants.n_segments)
    return timeline_of(
        buffer, constants.warps_per_cta, plan, cu_rows,
        timer_hz=timer_hz, timer_domains=timer_domains,
        timer_domain_offsets_ticks=timer_domain_offsets_ticks,
        timer_domain_uncertainty_ns=timer_domain_uncertainty_ns,
    )


def timeline_of(
    buffer: records.Buffer,
    warps_per_cta: int,
    plan: InjectionPlan,
    cu_rows: Mapping[int, int] | None = None,
    *,
    timer_hz: int = 1_000_000_000,
    timer_domains: Sequence[Sequence[int]] = (),
    timer_domain_offsets_ticks: Mapping[int, int] | None = None,
    timer_domain_uncertainty_ns: int | None = None,
) -> Timeline:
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

    `cu_rows` is the device's persisted physical-unit -> display-row map. A warp keeps its
    `physical_id` exactly as the anchor carried it, and its `sm` is the row that map gives
    that unit (the unit's own id when the map has no row for it yet). Neither depends on
    which units this run happened to observe, so one physical unit is the same row in
    every subset of them.

    `timer_hz` is the wall-anchor tick rate the device description declares. The
    anchors count that timer, not nanoseconds: a timer slower than 1 GHz makes every
    duration below longer than its tick count, so the two anchor deltas are scaled
    once, here, before any rate is fitted from them.

    `timer_domains` are the device's groups of compute units whose wall timers have
    independent static zeros. The constant offset of each group's timer is NOT measured
    from the records: activity may reach the groups at genuinely different times, and
    zeroing each group at its own earliest entry would erase that scheduling delay.
    Instead `timer_domain_offsets_ticks` carries the offsets calibrated on the machine
    (`offset[d] = T_d(t_sync) - T_0(t_sync)`, domain 0 the reference, so `offset[0]` is
    0). Each anchor has its domain's offset subtracted as an integer, then ONE global
    origin -- the earliest adjusted entry -- is removed, preserving real cross-domain
    scheduling. When activity spans more than one declared domain and the offsets are
    missing or incomplete, `Uncalibrated` refuses the unified timeline; a single active
    domain needs no offsets. `timer_domain_uncertainty_ns` is the calibration's error
    bound, validated and carried for the metadata, not used in the arithmetic.
    """
    if not isinstance(timer_hz, int) or isinstance(timer_hz, bool) or timer_hz <= 0:
        raise Uncalibrated(
            f"timer_hz must be a positive integer, got {timer_hz!r}",
            {"timer_hz": timer_hz if isinstance(timer_hz, int) else str(timer_hz)},
        )
    if timer_domain_uncertainty_ns is not None and (
        not isinstance(timer_domain_uncertainty_ns, int)
        or isinstance(timer_domain_uncertainty_ns, bool)
        or timer_domain_uncertainty_ns < 0
    ):
        raise Uncalibrated(
            "timer_domain_uncertainty_ns must be a non-negative integer, "
            f"got {timer_domain_uncertainty_ns!r}",
            {"uncertainty_ns": str(timer_domain_uncertainty_ns)},
        )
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
    # The wall timer counts ticks since the epoch (about 1.8e18): subtract the earliest entry as
    # integers first, or a float64 would keep it only to the nearest 256 ticks.
    wall0 = flat["clock"][base + 1].astype(np.int64)
    anchor = flat["aux"][base + 1].astype(np.int64)
    sparse = (anchor & records.AUX_SPARSE_PHYSICAL) != 0
    if sparse.any():
        if not sparse.all():
            raise Impossible("mixed sparse and dense physical compute-unit anchor encodings")
    physical = np.where(sparse, anchor & ~records.AUX_SPARSE_PHYSICAL, anchor)
    is_sparse = bool(sparse.any())
    # The display row comes from the device's persisted map, never from ranking the units
    # this run observed: that ranking renumbers one physical unit in every subset of them.
    # A natively dense platform keeps its hardware numbering: the map is a sparse-only aid.
    sm = (
        physical
        if cu_rows is None or not is_sparse
        else np.array([cu_rows.get(int(p), int(p)) for p in physical], dtype=np.int64)
    )
    # Time domains and cycle counters belong to hardware units, independent of display rows.
    zero_shift = _domain_shifts(physical, timer_domains, timer_domain_offsets_ticks)
    wall0 = wall0 - zero_shift
    origin = wall0.min() if len(opened) else 0
    ns_per_tick = 1e9 / timer_hz
    t0 = (wall0 - origin).astype(np.float64) * ns_per_tick
    t1 = np.where(
        closed, flat["clock"][last - 1].astype(np.int64) - zero_shift - origin, 0
    ).astype(np.float64) * ns_per_tick
    c0 = flat["clock"][base + 2].astype(np.int64)
    c1 = np.where(closed, flat["clock"][last], 0).astype(np.int64)
    rate, rate_from = _rates(closed, t0, t1, c0, c1, physical)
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
    warps["sm"], warps["physical_id"] = sm, physical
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
    ordering = (
        _cross_domain_ordering(
            warps, spans, issues, _domain_map(timer_domains), timer_domain_uncertainty_ns
        )
        if timer_domain_uncertainty_ns and len(timer_domains) > 1
        else None
    )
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
        mixed_launch=buffer.mixed_launch,
        sparse_physical=is_sparse,
        cross_domain_ordering=ordering,
    )


def _domain_map(timer_domains: Sequence[Sequence[int]]) -> dict[int, int]:
    """Unit -> domain index, from declarations that must be non-empty, pairwise disjoint,
    and made of plain integers.

    A unit is a compute-unit number, so a `bool` or a fractional value is not one: `0.9`
    truncated to 0 would silently place a warp in the reference domain, and `True` would
    claim unit 1. Both are refused instead of coerced.
    """
    domain_of: dict[int, int] = {}
    for index, units in enumerate(timer_domains):
        if not len(units):
            raise Uncalibrated(
                f"timer domain {index} declares no units", {"domain": index}
            )
        for unit in units:
            if not isinstance(unit, int) or isinstance(unit, bool):
                raise Uncalibrated(
                    f"unit {unit!r} of timer domain {index} is not an integer compute-unit "
                    "number",
                    {"domain": index, "unit": str(unit)},
                )
            if unit in domain_of:
                raise Uncalibrated(
                    f"unit {unit} belongs to timer domains {domain_of[unit]} and {index}",
                    {"unit": unit, "domains": [domain_of[unit], index]},
                )
            domain_of[unit] = index
    return domain_of


_INT64_MIN, _INT64_MAX = -(1 << 63), (1 << 63) - 1


def _domain_shifts(
    sm: np.ndarray,
    timer_domains: Sequence[Sequence[int]],
    offsets: Mapping[int, int] | None,
) -> np.ndarray:
    """Per warp: the calibrated constant of its domain's wall timer, to subtract from
    both its anchors (integer ticks).

    The declarations must be non-empty and pairwise disjoint, and every observed unit
    must belong to exactly one declared domain. When the observed activity spans more
    than one domain, a calibrated offset must cover every active domain (domain 0 the
    reference, offset 0). Anything else raises `Uncalibrated`: the unified timeline is
    refused, never fabricated by zeroing each domain at its own earliest entry.
    """
    shift = np.zeros(len(sm), dtype=np.int64)
    if not len(timer_domains):
        return shift
    domain_of = _domain_map(timer_domains)
    if not len(sm):
        return shift
    unassigned = sorted({int(s) for s in sm} - set(domain_of))
    if unassigned:
        raise Uncalibrated(
            f"observed units {unassigned} belong to no declared timer domain",
            {"units": unassigned, "domains": [list(map(int, u)) for u in timer_domains]},
        )
    active = sorted({domain_of[int(s)] for s in sm})
    if len(active) < 2:
        return shift
    if offsets is None:
        raise Uncalibrated(
            f"activity spans timer domains {active} but no calibrated cross-domain "
            "offsets were provided; a unified timeline would fabricate concurrency",
            {"domains": active},
        )
    uncalibrated = [d for d in active if d not in offsets]
    if uncalibrated:
        raise Uncalibrated(
            f"timer domains {uncalibrated} have no calibrated offset (active: {active})",
            {"domains": active, "uncalibrated": uncalibrated},
        )
    for d in active:
        value = offsets[d]
        if not isinstance(value, int) or isinstance(value, bool):
            raise Uncalibrated(
                f"offset of timer domain {d} is not an integer: {value!r}",
                {"domain": d, "offset": str(value)},
            )
        if not _INT64_MIN <= value <= _INT64_MAX:
            raise Uncalibrated(
                f"offset of timer domain {d} does not fit the int64 tick arithmetic: "
                f"{value!r}",
                {"domain": d, "offset": str(value), "int64_max": _INT64_MAX},
            )
    if 0 in active and offsets[0] != 0:
        raise Uncalibrated(
            f"domain 0 is the calibration reference: its offset must be 0, got {offsets[0]}",
            {"offset_0": offsets[0]},
        )
    for i, s in enumerate(sm):
        shift[i] = offsets[domain_of[int(s)]]
    return shift


_ORDERING_EXAMPLES = 8  # named ambiguous pairs kept for the reader; the counts are complete


def _ordering_window(a: int, b: int, uncertainty_ns: int) -> int:
    """The error bound on a time DIFFERENCE between two domains: each non-reference
    domain's offset is known only to +/- `uncertainty_ns`, and the reference (domain 0)
    contributes nothing, so the two bounds add."""
    return uncertainty_ns * ((a != 0) + (b != 0))


def _cross_domain_ordering(
    warps: np.ndarray,
    spans: dict[str, np.ndarray],
    issues: dict[str, np.ndarray],
    domain_of: Mapping[int, int],
    uncertainty_ns: int,
) -> dict[str, Any] | None:
    """Which cross-domain orderings the calibration's error window cannot decide.

    A calibrated offset is not exact: it is the midpoint of the handshake's feasible
    interval, with `uncertainty_ns` on either side. Two events on different domains whose
    gap falls inside that window are therefore NOT provably ordered -- the measurement
    cannot say which came first -- and a reader who takes their printed order as causality
    claims more than was measured. This counts those pairs (warp entries, and the issue
    and wait events of each async operation) and names a few of them.

    None when there is nothing cross-domain to be unsure about: one active domain, no
    warps, or an exact calibration (`uncertainty_ns == 0`).
    """
    if uncertainty_ns <= 0 or not len(warps):
        return None
    dom = np.array([domain_of[int(s)] for s in warps["physical_id"]], dtype=np.int64)
    active = sorted(set(dom.tolist()))
    if len(active) < 2:
        return None
    by_domain = {d: np.nonzero(dom == d)[0] for d in active}
    examples: list[dict[str, Any]] = []
    starts, segments = warps["start"], warps["segment"]
    warp_pairs = warp_ambiguous = 0
    for i, a in enumerate(active):
        for b in active[i + 1:]:
            window = _ordering_window(a, b, uncertainty_ns)
            ia, ib = by_domain[a], by_domain[b]
            warp_pairs += len(ia) * len(ib)
            order = np.argsort(starts[ib], kind="stable")
            other = starts[ib][order]
            lo = np.searchsorted(other, starts[ia] - window, side="left")
            hi = np.searchsorted(other, starts[ia] + window, side="right")
            warp_ambiguous += int((hi - lo).sum())
            for k in np.nonzero(hi > lo)[0][: _ORDERING_EXAMPLES - len(examples)]:
                j = order[lo[k]]
                examples.append({
                    "kind": "warp_start",
                    "segments": [int(segments[ia[k]]), int(segments[ib[j]])],
                    "domains": [a, b],
                    "times_ns": [round(float(starts[ia[k]]), 3), round(float(starts[ib[j]]), 3)],
                    "gap_ns": round(float(starts[ib[j]] - starts[ia[k]]), 3),
                    "window_ns": window,
                })
    async_pairs = async_ambiguous = 0
    for op, issue in sorted(issues.items()):
        waits = _waits_of(spans, op)
        if not len(issue) or not len(waits):
            continue
        i_dom = dom[np.searchsorted(segments, issue["segment"])]
        w_dom = dom[np.searchsorted(segments, waits["segment"])]
        for a in active:
            times_a = np.sort(issue["time"][i_dom == a])
            if not len(times_a):
                continue
            for b in active:
                if a == b:
                    continue
                window = _ordering_window(a, b, uncertainty_ns)
                mine = waits["start"][w_dom == b]
                async_pairs += len(times_a) * len(mine)
                lo = np.searchsorted(times_a, mine - window, side="left")
                hi = np.searchsorted(times_a, mine + window, side="right")
                async_ambiguous += int((hi - lo).sum())
                for k in np.nonzero(hi > lo)[0][: _ORDERING_EXAMPLES - len(examples)]:
                    examples.append({
                        "kind": "async_issue_wait",
                        "op": op,
                        "domains": [a, b],
                        "wait_start_ns": round(float(mine[k]), 3),
                        "issue_time_ns": round(float(times_a[lo[k]]), 3),
                        "gap_ns": round(float(mine[k] - times_a[lo[k]]), 3),
                        "window_ns": window,
                    })
    return {
        "cross_domain_ordering_uncertainty_ns": uncertainty_ns,
        "domains_active": active,
        "widest_ordering_window_ns": max(
            _ordering_window(a, b, uncertainty_ns)
            for i, a in enumerate(active) for b in active[i + 1:]
        ),
        "cross_domain_warp_pairs": warp_pairs,
        "ordering_ambiguous_warp_pairs": warp_ambiguous,
        "cross_domain_async_pairs": async_pairs,
        "ordering_ambiguous_async_pairs": async_ambiguous,
        "examples": examples,
        "note": (
            "the cross-domain offsets are calibrated to +/- "
            f"{uncertainty_ns} ns each, so a gap between two domains smaller than the "
            "sum of their bounds is not a proven ordering: the pairs counted here may "
            "have happened in the other order, and are not evidence of causality"
        ),
    }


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
    hardware_resolution: str = "time_series"
    flags: tuple[Mapping[str, Any], ...] = ()  # register-spill flags attributed to phases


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
