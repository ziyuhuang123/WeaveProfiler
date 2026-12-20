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

from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.formats import records as records
from weaveprof.formats.feedback import Problem as Problem
from weaveprof.formats.probe import ProbeSpec as ProbeSpec
from weaveprof.formats.probe import WarpRoleState as WarpRoleState
from weaveprof.formats.probe import expand_warp_roles as expand_warp_roles
from weaveprof.formats.probe import resolve_warp_roles as resolve_warp_roles
from weaveprof.formats.vocab import Action as Action
from weaveprof.formats.vocab import Check as Check
from weaveprof.frontends.base import InjectionPlan as InjectionPlan
from weaveprof.frontends.base import RecorderConstants as RecorderConstants
from weaveprof.frontends.base import SiteKind as SiteKind
from weaveprof.model import RATE_NONE as RATE_NONE
from weaveprof.model import RATE_OTHERS as RATE_OTHERS
from weaveprof.model import RATE_OWN as RATE_OWN
from weaveprof.model import RATE_SM_FIT as RATE_SM_FIT
from weaveprof.model import CaptureData as CaptureData
from weaveprof.model import Timeline as Timeline
from weaveprof.model import bimodal_empty_stats as bimodal_empty_stats
from weaveprof.model import local_async_ctas as local_async_ctas
from weaveprof.model import warp_anchor_sets as warp_anchor_sets

# While this module still owns the public API, load the extracted components
# from its own package directory, without changing the global module search path.
__path__ = [str(Path(__file__).with_suffix(""))]

_timeline = import_module("weaveprof.decode._timeline")
_CROSS_WARP_JITTER_NS = _timeline._CROSS_WARP_JITTER_NS
_FIRST = _timeline._FIRST
_FIT_MIN_SPAN_NS = _timeline._FIT_MIN_SPAN_NS
_FIT_MIN_WARPS = _timeline._FIT_MIN_WARPS
_GLOBAL_TIMER_STEP_NS = _timeline._GLOBAL_TIMER_STEP_NS
_PAIRS = _timeline._PAIRS
_SLACK = _timeline._SLACK
END = _timeline.END
ISSUE = _timeline.ISSUE
NEST = _timeline.NEST
SPAN = _timeline.SPAN
WARP = _timeline.WARP
Impossible = _timeline.Impossible
_at_least = _timeline._at_least
_at_most = _timeline._at_most
_exactly = _timeline._exactly
_kept = _timeline._kept
_many = _timeline._many
_async_scope = _timeline._async_scope
_back_to_back = _timeline._back_to_back
_beyond_issues = _timeline._beyond_issues
_Facts = _timeline._Facts
_nest = _timeline._nest
_pair = _timeline._pair
_rates = _timeline._rates
_record_count = _timeline._record_count
_sm_rates = _timeline._sm_rates
_waits_of = _timeline._waits_of
_counts = _timeline._counts
_key = _timeline._key
_rank_within = _timeline._rank_within
Uncalibrated = _timeline.Uncalibrated
read_timeline = _timeline.read_timeline
timeline_of = _timeline.timeline_of

_alignment = import_module("weaveprof.decode._alignment")
_INTERVAL = _alignment._INTERVAL
_LIMIT_CODE_NAMES = _alignment._LIMIT_CODE_NAMES
_PAIR_KEY = _alignment._PAIR_KEY
ALIGN_ABS_FLOOR_NS = _alignment.ALIGN_ABS_FLOOR_NS
ALIGN_LIMIT_PCT = _alignment.ALIGN_LIMIT_PCT
ALIGN_PERIOD_FACTOR = _alignment.ALIGN_PERIOD_FACTOR
ALIGN_RELAXED_LIMIT_PCT = _alignment.ALIGN_RELAXED_LIMIT_PCT
POWER_CLOCK_SKEW_LIMIT_NS = _alignment.POWER_CLOCK_SKEW_LIMIT_NS
POWER_MAX_QUERY_NS = _alignment.POWER_MAX_QUERY_NS
POWER_MIN_SAMPLES = _alignment.POWER_MIN_SAMPLES
POWER_SKEW_FLOOR_NS = _alignment.POWER_SKEW_FLOOR_NS
_build_run_power_trace = _alignment._build_run_power_trace
_limit_kind_of = _alignment._limit_kind_of
_sample_period_ns = _alignment._sample_period_ns
_select_verified_power_indices = _alignment._select_verified_power_indices
align_power = _alignment.align_power
_curve_stats = _alignment._curve_stats
align_hardware = _alignment.align_hardware
region_hardware = _alignment.region_hardware

_statistics = import_module("weaveprof.decode._statistics")
_async_op_name = _statistics._async_op_name
_groups = _statistics._groups
_kernel_window = _statistics._kernel_window
_partial = _statistics._partial
_rate_rows = _statistics._rate_rows
_time_of = _statistics._time_of
_us = _statistics._us
_warp_list = _statistics._warp_list
_call_sites = _statistics._call_sites
_echo = _statistics._echo
_longest_each = _statistics._longest_each
_pct = _statistics._pct
_phase_flags = _statistics._phase_flags
_phase_rows = _statistics._phase_rows
_region = _statistics._region
_site = _statistics._site
_union_length = _statistics._union_length
_async_rows = _statistics._async_rows
_consumer = _statistics._consumer
_count_before = _statistics._count_before
_group_rows = _statistics._group_rows
_reconstructed_depth_stats = _statistics._reconstructed_depth_stats
_sm_rows = _statistics._sm_rows
_starts = _statistics._starts
_unpaired_waits = _statistics._unpaired_waits

_quality = import_module("weaveprof.decode._quality")
_diagnostic_quality = _quality._diagnostic_quality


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
    return {name: metric(facts) for name, metric in METRICS.items()}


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
