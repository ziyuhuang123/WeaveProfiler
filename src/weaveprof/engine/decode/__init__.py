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
The global timer's ticks are nanoseconds only when it runs at 1 GHz: the
device description's `timer_hz` says what it really runs at, and the two
anchor deltas are scaled by it before any rate is fitted.
A device whose compute units are grouped into timer domains with independent
static zeros needs calibrated cross-domain offsets (`timer_domain_offsets_ticks`,
measured on the machine by the platform backend): each anchor has its domain's
offset subtracted before one global origin is removed. Without them, activity
spanning domains is refused (`Uncalibrated`) -- never zeroed per domain, which
would fabricate concurrency out of real serial scheduling.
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

The internals live in sibling modules: `_timeline` (records to times and pairing),
`_alignment` (collector samples on that axis), `_statistics` (the summary metrics) and
`_quality` (the diagnostic grade). This facade keeps `summarize` and the metric table,
and re-exports every name they own so `decode.<name>` is unchanged.
"""

from collections.abc import Callable as Callable
from collections.abc import Mapping as Mapping
from collections.abc import Sequence as Sequence
from typing import Any as Any

import numpy as np

from weaveprof.engine.decode._alignment import _INTERVAL as _INTERVAL
from weaveprof.engine.decode._alignment import _LIMIT_CODE_NAMES as _LIMIT_CODE_NAMES
from weaveprof.engine.decode._alignment import _PAIR_KEY as _PAIR_KEY
from weaveprof.engine.decode._alignment import ALIGN_ABS_FLOOR_NS as ALIGN_ABS_FLOOR_NS
from weaveprof.engine.decode._alignment import ALIGN_LIMIT_PCT as ALIGN_LIMIT_PCT
from weaveprof.engine.decode._alignment import ALIGN_PERIOD_FACTOR as ALIGN_PERIOD_FACTOR
from weaveprof.engine.decode._alignment import ALIGN_RELAXED_LIMIT_PCT as ALIGN_RELAXED_LIMIT_PCT
from weaveprof.engine.decode._alignment import (
    POWER_CLOCK_SKEW_LIMIT_NS as POWER_CLOCK_SKEW_LIMIT_NS,
)
from weaveprof.engine.decode._alignment import POWER_MAX_QUERY_NS as POWER_MAX_QUERY_NS
from weaveprof.engine.decode._alignment import POWER_MIN_SAMPLES as POWER_MIN_SAMPLES
from weaveprof.engine.decode._alignment import POWER_SKEW_FLOOR_NS as POWER_SKEW_FLOOR_NS
from weaveprof.engine.decode._alignment import _build_run_power_trace as _build_run_power_trace
from weaveprof.engine.decode._alignment import _curve_stats as _curve_stats
from weaveprof.engine.decode._alignment import _limit_kind_of as _limit_kind_of
from weaveprof.engine.decode._alignment import _sample_period_ns as _sample_period_ns
from weaveprof.engine.decode._alignment import (
    _select_verified_power_indices as _select_verified_power_indices,
)
from weaveprof.engine.decode._alignment import align_hardware as align_hardware
from weaveprof.engine.decode._alignment import align_power as align_power
from weaveprof.engine.decode._alignment import region_hardware as region_hardware
from weaveprof.engine.decode._quality import (
    _diagnostic_quality as _diagnostic_quality,
)
from weaveprof.engine.decode._statistics import _async_op_name as _async_op_name
from weaveprof.engine.decode._statistics import _async_rows as _async_rows
from weaveprof.engine.decode._statistics import _call_sites as _call_sites
from weaveprof.engine.decode._statistics import _consumer as _consumer
from weaveprof.engine.decode._statistics import _count_before as _count_before
from weaveprof.engine.decode._statistics import _echo as _echo
from weaveprof.engine.decode._statistics import _group_rows as _group_rows
from weaveprof.engine.decode._statistics import _groups as _groups
from weaveprof.engine.decode._statistics import _kernel_window as _kernel_window
from weaveprof.engine.decode._statistics import _longest_each as _longest_each
from weaveprof.engine.decode._statistics import _partial as _partial
from weaveprof.engine.decode._statistics import _pct as _pct
from weaveprof.engine.decode._statistics import _phase_flags as _phase_flags
from weaveprof.engine.decode._statistics import _phase_rows as _phase_rows
from weaveprof.engine.decode._statistics import _rate_rows as _rate_rows
from weaveprof.engine.decode._statistics import (
    _reconstructed_depth_stats as _reconstructed_depth_stats,
)
from weaveprof.engine.decode._statistics import _region as _region
from weaveprof.engine.decode._statistics import _site as _site
from weaveprof.engine.decode._statistics import _sm_rows as _sm_rows
from weaveprof.engine.decode._statistics import _starts as _starts
from weaveprof.engine.decode._statistics import _time_of as _time_of
from weaveprof.engine.decode._statistics import _union_length as _union_length
from weaveprof.engine.decode._statistics import _unpaired_waits as _unpaired_waits
from weaveprof.engine.decode._statistics import _us as _us
from weaveprof.engine.decode._statistics import _warp_list as _warp_list
from weaveprof.engine.decode._statistics import _warp_totals
from weaveprof.engine.decode._timeline import _CROSS_WARP_JITTER_NS as _CROSS_WARP_JITTER_NS
from weaveprof.engine.decode._timeline import _FIRST as _FIRST
from weaveprof.engine.decode._timeline import _FIT_MIN_SPAN_NS as _FIT_MIN_SPAN_NS
from weaveprof.engine.decode._timeline import _FIT_MIN_WARPS as _FIT_MIN_WARPS
from weaveprof.engine.decode._timeline import _GLOBAL_TIMER_STEP_NS as _GLOBAL_TIMER_STEP_NS
from weaveprof.engine.decode._timeline import _PAIRS as _PAIRS
from weaveprof.engine.decode._timeline import _SLACK as _SLACK

# Re-exported so every existing `module.<name>` reference keeps working.
from weaveprof.engine.decode._timeline import END as END
from weaveprof.engine.decode._timeline import ISSUE as ISSUE
from weaveprof.engine.decode._timeline import NEST as NEST
from weaveprof.engine.decode._timeline import SPAN as SPAN
from weaveprof.engine.decode._timeline import WARP as WARP
from weaveprof.engine.decode._timeline import Impossible as Impossible
from weaveprof.engine.decode._timeline import Uncalibrated as Uncalibrated
from weaveprof.engine.decode._timeline import _async_scope as _async_scope
from weaveprof.engine.decode._timeline import _at_least as _at_least
from weaveprof.engine.decode._timeline import _at_most as _at_most
from weaveprof.engine.decode._timeline import _back_to_back as _back_to_back
from weaveprof.engine.decode._timeline import _beyond_issues as _beyond_issues
from weaveprof.engine.decode._timeline import _counts as _counts
from weaveprof.engine.decode._timeline import _exactly as _exactly
from weaveprof.engine.decode._timeline import _Facts as _Facts
from weaveprof.engine.decode._timeline import _kept as _kept
from weaveprof.engine.decode._timeline import _key as _key
from weaveprof.engine.decode._timeline import _many as _many
from weaveprof.engine.decode._timeline import _nest as _nest
from weaveprof.engine.decode._timeline import _pair as _pair
from weaveprof.engine.decode._timeline import _rank_within as _rank_within
from weaveprof.engine.decode._timeline import _rates as _rates
from weaveprof.engine.decode._timeline import _record_count as _record_count
from weaveprof.engine.decode._timeline import _sm_rates as _sm_rates
from weaveprof.engine.decode._timeline import _waits_of as _waits_of
from weaveprof.engine.decode._timeline import read_timeline as read_timeline
from weaveprof.engine.decode._timeline import timeline_of as timeline_of
from weaveprof.engine.formats.probe import ProbeSpec as ProbeSpec
from weaveprof.engine.frontends.base import InjectionPlan as InjectionPlan
from weaveprof.engine.model import RATE_NONE as RATE_NONE
from weaveprof.engine.model import RATE_OTHERS as RATE_OTHERS
from weaveprof.engine.model import RATE_OWN as RATE_OWN
from weaveprof.engine.model import RATE_SM_FIT as RATE_SM_FIT
from weaveprof.engine.model import CaptureData as CaptureData
from weaveprof.engine.model import Timeline as Timeline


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
    hw = getattr(capture, "hardware", None)
    resolution = getattr(hw, "resolution", "time_series")
    facts = _Facts(
        timeline,
        plan,
        probe,
        _groups(timeline, probe),
        timeline.warps["end"] - timeline.warps["start"],
        hardware,
        resolution,
        tuple(flags),
    )
    summary = {name: metric(facts) for name, metric in METRICS.items()}
    summary["warp_time"] = _warp_totals(facts, summary["phases"], summary["groups"])
    return summary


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
