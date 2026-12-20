"""Records to times: the record layout, per-warp rates, and region/wait pairing.

Responsible for: reading `records.bin`, fitting each warp's cycles-to-nanoseconds line,
pairing region begins with ends and waits with issues, and the `Impossible` bound errors.
Not responsible for: aligning collector samples, or computing summary metrics.
"""

import math
from typing import Any

import numpy as np

from weaveprof.formats.feedback import Problem
from weaveprof.formats.vocab import Action, Check
from weaveprof.frontends.base import SiteKind
from weaveprof.model import (
    CROSS_WARP_JITTER_NS,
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
