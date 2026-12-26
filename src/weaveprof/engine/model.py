"""Plain data passed between capability modules.

Responsible for: naming the in-memory records that one capability produces
and another consumes. They carry no behaviour, so that capability modules
never need to import each other (Spec 9).
Not responsible for: anything stored in a file (formats), or the injection
plan (frontends, because a frontend produces it).

Each record gets its fields from the change that first produces one.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from weaveprof.engine.formats.vocab import HardwareMode


@dataclass(frozen=True)
class RunPlan:
    """What one run of the program under test does inside the helper library (UI 1.5).

    The runner writes it, with where to write, into the file the helper reads.
    """

    calls: int  # how many times `call` is called
    save_outputs: tuple[int, ...] = ()  # after which calls the outputs are saved, counted from 1
    record_call: int | None = None  # after which call the record buffer is saved
    # The collector's markers: before call `first` and after call `last` (counted from 1).
    mark_calls: tuple[int, int] | None = None
    buffer_bytes: int | None = None  # size of the record buffer; None for the original build
    backend: str | None = None  # target-process runtime backend; None selects the default


@dataclass(frozen=True)
class RunOutcome:
    """What one run of the program under test left behind.

    `processes` holds only the result.json files that were written. The helper
    writes none when it fails before starting (a second wp.run, a bad output
    name, no plan): no process at all is a failed run, and run.log says why.
    """

    exit_code: int | None  # of the whole command, `wrap` included; None if it was killed
    started: bool  # whether the tested program started at all (`wrap` may have stopped first)
    timed_out: bool  # killed for running longer than run.json's timeout_s
    queued_s: float  # from starting the command until the tested program started
    ran_s: float  # from then until it ended
    processes: tuple[dict, ...]  # what each tested process reported (the helper's result.json)
    log: Path  # everything the command wrote, `wrap` included
    # Incomplete status.json entries from processes that entered wp.run but never wrote result.json.
    crashed: tuple[dict, ...] = ()
    # POSIX signal name (e.g. "SIGSEGV") inferred from exit status or run.log on abnormal exit.
    signal_name: str | None = None


@dataclass(frozen=True)
class HardwareData:
    """GPU-wide hardware curves sampled during the captured range (Spec 4.1 item 4; PR 14).

    The values are already converted as the device description says (percent of what
    this device can do); the collector's raw counters stay in the raw collection,
    which is deleted.
    """

    source: str  # what sampled them: the collector, the metric set, the frequency
    frequency_hz: int
    # Per device, by the collector's (physical) index: one row per sample: `time` (ns,
    # the collector's clock, the one the kernel launches are on) and one column per
    # curve of the device description, in percent; NaN where the collection lacked it.
    samples: dict[int, Any]
    uuids: dict[int, str]  # physical index -> the device's UUID, to match a process's device
    missing: tuple[str, ...]  # curves of the description that the collection did not have
    resolution: Literal["time_series", "per_dispatch"] = "time_series"
    # Objective collection metadata (e.g. the device-level observation scope of a merged
    # multi-process series). Never a place for guessed defaults.
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CapturePlan:
    """One collection decision, made once and never re-derived (Spec 4.1 item 4).

    The collector command and the collector environment are two halves of ONE decision:
    a vendor that arms an in-process sampling tool must drop its own counter flag exactly
    when that tool is armed, and a fresh random output name must be the same in both. So
    the vendor answers once with this object, and the launcher execs `command` with
    `environment` from it. Nothing downstream asks the vendor again, and neither half can
    be mutated afterwards: the sequences are tuples and the mapping is read-only.
    """

    command: tuple[str, ...]
    environment: Mapping[str, str]
    devices: tuple[tuple[int, str], ...]
    mode: HardwareMode
    freq_hz: int | None
    output_id: str  # the one output directory this plan's command and environment name
    configured_interval_ns: int | None = None  # quantized collector interval, when specified

    def __post_init__(self) -> None:
        object.__setattr__(self, "command", tuple(self.command))
        object.__setattr__(self, "environment", MappingProxyType(dict(self.environment)))
        object.__setattr__(self, "devices", tuple(tuple(d) for d in self.devices))


@dataclass(frozen=True)
class CaptureData:
    """Kernel windows and hardware counters collected around one run.

    Kernels are the launches inside the captured range (the call the helper
    marked), from every process of the run, on the collector's one time axis.
    """

    source: str  # what collected them, as the vendor names it
    visible_devices: str | None  # the vendor's visible-devices variable, seen inside the run
    # One row per kernel launch: pid, device (as the process numbered it), start and
    # end (ns on the collector's clock, shared by all processes), name (index into names
    # and mangled).
    kernels: Any
    names: tuple[str, ...]  # demangled, for people
    mangled: tuple[str, ...]  # the same kernels' mangled names: what a compiled file's symbols are
    # Hardware curves when requested and collected; None otherwise (both the figure
    # and the summary report "not collected" when this field is None).
    hardware: HardwareData | None = None
    # Collector session clock anchor (monotonic and wall epoch in ns): origin of kernel times.
    session_start_mono_ns: int | None = None
    session_start_unix_ns: int | None = None
    # The kernel trace's own dispatch identity, one row per launch of `kernels`:
    # pid, device, start, end, dispatch_id, correlation_id (older tables omit device).
    # A per-dispatch counter aggregate is
    # only adopted for the launch whose identity it carries, so alignment verifies these
    # instead of trusting a time window alone. None when the collector reports no ids.
    dispatch_ids: Any = None
    # One row per launch of `kernels`: pid, start, end, grid_x/y/z, block_x/y/z, shared.
    # The launch shape of a recordless pass, to prove it launched what the recorded one did.
    launch_geometry: Any = None


@dataclass(frozen=True)
class PowerData:
    """Board-level power readouts from the platform sensor around run 6."""

    source: str  # summary sensor label
    interval_s: float  # requested polling interval (not hardware sensor refresh period)
    samples: dict[str, Any]  # physical UUID -> structured rows of power and limit samples
    names: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)  # uuid -> per-device sensor label
    sensor_kinds: dict[str, str] = field(default_factory=dict)  # uuid -> instant/average/mixed
    min_refresh_by_uuid: dict[str, int] = field(default_factory=dict)  # uuid -> min refresh ns
    capture_window_mono_ns: tuple[int, int] | None = None  # [start_mono_ns, stop_mono_ns]
    complete: bool = True  # False when worker thread raised an exception
    truncated_uuids: frozenset[str] = frozenset()  # UUIDs that hit row capacity
    error: str | None = None
    note: str = ""


@dataclass(frozen=True)
class Timeline:
    """Decoded records of the profiled launch on one GPU.

    Times are nanoseconds from the earliest entry anchor on this GPU: each
    warp's cycle counter is mapped to the global timer by its two anchors.
    Arrays are numpy structured arrays, one row per warp or per execution.
    """

    warps_per_cta: int
    # One row per warp that opened: segment, cta, warp, sm (the stable display row),
    # physical_id (the hardware identity the anchor carried, never re-ranked), start, end (ns),
    # closed (it wrote its exit anchor), lost (records that did not fit),
    # records (its probes' records), launches (of the kernel it saw), and the
    # header's flags unwrapped and stale (runtime wrap/stale detection),
    # start_cycles (its entry cycle count), rate (ns per cycle) and rate_from
    # (where the rate came from: RATE_OWN, RATE_SM_FIT, RATE_OTHERS, RATE_NONE below).
    warps: Any
    # Per declaration of probe.json, by its pointer ("/regions/3",
    # "/async/0/wait/1"): one row per execution: segment, start, end (ns),
    # parent (row in `nested` of the region it is directly inside, -1 if none).
    spans: dict[str, Any]
    # The same executions of every region, in one table, for nesting:
    # ref (index into `refs`), segment, start, end, parent.
    nested: Any
    refs: tuple[str, ...]
    # Per async operation ("/async/0"): its issues: segment, time (ns), slot.
    issues: dict[str, Any]
    unpaired: dict[str, int]  # per declaration: begins or ends that did not pair up
    out_of_order: int  # records whose time is before the one before them in the same warp
    unknown_tags: int  # probe records whose id is not in the plan (a damaged or wrong build)
    # Per async operation ("/async/0"): waits with no issue to pair with.
    waits_without_issue: dict[str, int]
    # The tags of the first record that is earlier than the one before it, and of that one.
    first_out_of_order: tuple[int, int] | None
    # Per async operation: issues on a slot of a CTA that follow another issue on that
    # slot with no wait on it ending in between. Meaningful only when `slot` is declared.
    back_to_back_issues: dict[str, int]
    # The recorded launch's grid and block size, as the recorder wrote them (zeros if it
    # did not), and how many segments the build mapped: compared with the constants.
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    n_segments: int
    # Bytes of shared memory the recorded launch added per CTA (dynamic), as the recorder
    # read it on the device; None if no warp opened (the grid is zeros).
    dynamic_shared: int | None
    # Two overlapping launches won different segments of this one buffer, so its records
    # are spliced out of two dispatches. The recorder flags it and the records check refuses
    # it: a mixed timeline must never pass as one launch's.
    mixed_launch: bool = False
    # Whether the entry anchors carried the sparse physical-unit encoding (the recorder set
    # AUX_SPARSE_PHYSICAL). Only such platforms get a persisted physical_id -> display-row
    # map; a natively dense platform keeps its hardware numbering as the display row.
    sparse_physical: bool = False
    # When the cross-domain offsets carry an error bound and activity spans domains:
    # which cross-domain orderings that bound cannot decide (`cross_domain_ordering_
    # uncertainty_ns`, the counts of ambiguous warp-entry and async pairs, and a few
    # named examples). None when there is no cross-domain ordering to be unsure about.
    # A gap inside the window is not a proven ordering, so it is not evidence of causality.
    cross_domain_ordering: dict[str, Any] | None = None


# Where a warp's rate (ns per cycle, `Timeline.warps["rate_from"]`) came from: its own
# two anchors, a fit over the warps on its SM, the median of other warps, or nowhere.
# From RATE_OTHERS on, the warp's times are not measured: readers count those as unsure.
RATE_OWN, RATE_SM_FIT, RATE_OTHERS, RATE_NONE = 0, 1, 2, 3


def cu_display_rows(known: Mapping[int, int], physical_ids: Any) -> dict[int, int]:
    """Display rows for physical compute units, the same in every subset a run observes.

    Ranking the units a run happened to see (`searchsorted(unique(observed), observed)`)
    gives one physical unit a different row every time: CU 9 is row 1 of {4, 9}, row 0 of
    {9}, row 2 of {2, 4, 9}. So a unit keeps the row it was first given -- `known`, the
    persisted physical_id -> row map of this device -- and a unit seen for the first time
    takes the next free row. The physical id is never re-ranked: it is the hardware identity.
    """
    rows = {int(k): int(v) for k, v in known.items()}
    taken = set(rows.values())
    nxt = max(taken, default=-1) + 1
    for pid in sorted({int(p) for p in physical_ids}):
        if pid in rows:
            continue
        while nxt in taken:
            nxt += 1
        rows[pid], nxt = nxt, nxt + 1
        taken.add(rows[pid])
    return rows


@dataclass(frozen=True)
class Op:
    """One instruction of a compiled kernel, with what the code around it says.

    Only the fields needed for register-spill flagging; the full disassembly is
    not kept. `mnemonic` is spelled as `Instance.instructions` counts them:
    without modifiers, and both come from one reading.
    """

    mnemonic: str
    # Whether a branch in this function jumps back over this instruction. A loop in the
    # machine code, not in the source: the source's loops are in the injection plan.
    #
    # [heuristic] The span between a backward branch and its target is taken as a loop,
    # which over-approximates: an instruction that the branch jumps over but that no
    # iteration executes twice is marked too. It errs towards marking more, which is the
    # safe side for something that marks and does not block - a person reading the flag
    # looks at the place and sees. It does not promise that what is marked runs more
    # than once.
    in_loop: bool
    # The tag of the probe whose own instructions this op belongs to; None outside
    # every probe (covering the clock read before the record store through one
    # instruction past that store).
    probe: int | None = None


@dataclass(frozen=True)
class Instance:
    """One compiled kernel function in one built file (Spec 4.4 structure and
    occupancy; UI 2.4 item 9). A template kernel has one per set of arguments."""

    file: Path
    name: str  # the full name the compiled file and the collector's trace use
    arch: str | None  # the architecture this code is for; None if the file does not say
    registers: int | None  # per thread; None when the toolchain reports no allocation
    # Static shared memory per CTA, in bytes; what the launch adds is not in it. None
    # when the toolchain reports no reservation - never a 0 standing in for "unmeasured".
    shared: int | None
    instructions: dict[str, int]  # how many of each instruction, by mnemonic without modifiers
    probes: frozenset[int]  # the tags its probes store (empty in a build without probes)
    # Every instruction, in order, as far as the spill flags need it. Empty when the
    # reader did not look: a flag is never reported from an empty one, which is also
    # what makes `flags: []` the ordinary answer rather than a missing check.
    code: tuple[Op, ...] = ()
    # Per-engine instruction histograms when compiled binaries are split across engines
    # (`kernel_engine_suffixes`), preserved through folding so partial disassembly cannot hide.
    engine_parts: tuple[tuple[str, dict[str, int]], ...] = ()
    # Per-engine (suffix, registers, shared) preserved through folding so asymmetric
    # resource availability like [32, None] vs [None, None] cannot hide behind None.
    engine_resources: tuple[tuple[str, int | None, int | None], ...] = ()


# Bimodal empty-path separation thresholds (shared across decode and export):
# short cluster median < 5% of long cluster median, adjacent log-gap >= 4x,
# bulk p90/p10 < 10%, and short median <= 2 us (or < 1% of a >= 100 us cluster).
_EMPTY_MEDIAN_RATIO = 0.05
_EMPTY_GAP_RATIO = 4.0
_EMPTY_P90_P10_RATIO = 0.10
_EMPTY_ABS_MAX_NS = 2_000.0
_EMPTY_LONG_REF_NS = 100_000.0
_EMPTY_LONG_RATIO = 0.01


def bimodal_empty_stats(values: Any) -> dict[str, float | int] | None:
    """Detect a bimodal empty-path short cluster separated from substantive active work.

    Returns summary statistics for the short cluster when all separation criteria hold,
    or None for unimodal phases, continuous ramps, and multi-mode real work.
    """
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 2:
        return None
    ordered = np.sort(arr)
    if ordered[-1] <= 0.0:
        return None
    gaps = np.diff(np.log(np.maximum(ordered, 1.0)))
    cand = np.nonzero(gaps >= math.log(_EMPTY_GAP_RATIO))[0]
    for split_i in cand[np.argsort(gaps[cand])[::-1]]:
        idx = int(split_i) + 1
        low, high = ordered[:idx], ordered[idx:]
        low_med, high_med = float(np.median(low)), float(np.median(high))
        if high_med <= 0.0 or low_med >= _EMPTY_MEDIAN_RATIO * high_med:
            continue
        if float(np.percentile(low, 90)) >= _EMPTY_P90_P10_RATIO * max(
            float(np.percentile(high, 10)), 1.0
        ):
            continue
        if low_med <= _EMPTY_ABS_MAX_NS or (
            high_med >= _EMPTY_LONG_REF_NS and low_med < _EMPTY_LONG_RATIO * high_med
        ):
            return {
                "threshold_ns": float(ordered[idx - 1]),
                "empty_count": idx,
                "total_count": len(ordered),
                "empty_fraction": idx / len(ordered),
                "short_median_ns": round(low_med, 1),
                "long_median_ns": round(high_med, 1),
            }
    return None


def warp_anchor_sets(warps: Any) -> tuple[set[int], set[int]]:
    """Return `(observed_warps, unreliable_warps)` from a `Timeline.warps` array.

    A warp lane is observed if at least one segment opened an anchor on it, and
    unreliable if none of its opened segments obtained a measured clock rate
    (`rate_from < RATE_OTHERS`).
    """
    if not len(warps):
        return set(), set()
    lanes = warps["warp"].astype(np.int64)
    observed = {int(w) for w in np.unique(lanes).tolist()}
    reliable = {int(w) for w in np.unique(lanes[warps["rate_from"] < RATE_OTHERS]).tolist()}
    return observed, observed - reliable


# Two warps calibrate independently against a 32 ns quantized global timer, so their
# decoded timestamps can sit up to two timer steps apart around a tick boundary.
CROSS_WARP_JITTER_NS = 2.0 * 32.0


def async_pair_causal(
    issue_time: Any,
    wait_start: Any,
    wait_end: Any,
    same_warp: Any,
    *,
    jitter_ns: float = CROSS_WARP_JITTER_NS,
) -> Any:
    """Whether one paired `(issue, wait)` obeys the one causality rule of async pairing.

    Same warp: strict (`issue <= wait_start` and `wait_end > issue`), because one warp's
    timestamps share one calibration. Cross warp: the global timer's quantization slack
    (`wait_end + jitter_ns >= issue`). Scalars or numpy arrays, elementwise.

    Decode's summary statistics and the figure's async strips both call this, so the two
    can never disagree about the same pair of events.
    """
    if isinstance(same_warp, np.ndarray):
        return np.where(
            same_warp,
            (issue_time <= wait_start) & (wait_end > issue_time),
            (wait_end + jitter_ns) >= issue_time,
        )
    if same_warp:
        return issue_time <= wait_start and wait_end > issue_time
    return wait_end + jitter_ns >= issue_time


def local_async_ctas(waits: Any, issue: Any, warps_per_cta: int) -> frozenset[int]:
    """Return CTAs whose async op uses per-warp private queues (2+ issuing warps/CTA).

    A CTA qualifies iff >= 2 warps issue on it, the waiting warp segments equal the issuing
    warp segments with identical per-(segment, slot) counts, and every paired same-warp
    `(issue_time, wait_start, wait_end)` satisfies strict causality (`issue_time <= wait_start`
    and `wait_end > issue_time`, with zero jitter slack).
    """
    if not len(waits) or not len(issue):
        return frozenset()
    wpc = max(1, int(warps_per_cta))
    i_ord = np.lexsort((issue["time"], issue["slot"], issue["segment"]))
    w_ord = np.lexsort((waits["start"], waits["slot"], waits["segment"]))

    i_times: dict[tuple[int, int, int], list[float]] = {}
    i_slots: dict[int, dict[int, dict[int, int]]] = {}
    for seg, sl, t in zip(
        issue["segment"][i_ord].tolist(),
        issue["slot"][i_ord].tolist(),
        issue["time"][i_ord].tolist(),
        strict=True,
    ):
        s_i, sl_i, c_i = int(seg), int(sl), int(seg) // wpc
        i_times.setdefault((c_i, s_i, sl_i), []).append(float(t))
        sm = i_slots.setdefault(c_i, {}).setdefault(s_i, {})
        sm[sl_i] = sm.get(sl_i, 0) + 1

    w_spans: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
    w_slots: dict[int, dict[int, dict[int, int]]] = {}
    for seg, sl, ws, we in zip(
        waits["segment"][w_ord].tolist(),
        waits["slot"][w_ord].tolist(),
        waits["start"][w_ord].tolist(),
        waits["end"][w_ord].tolist(),
        strict=True,
    ):
        s_i, sl_i, c_i = int(seg), int(sl), int(seg) // wpc
        w_spans.setdefault((c_i, s_i, sl_i), []).append((float(ws), float(we)))
        sm = w_slots.setdefault(c_i, {}).setdefault(s_i, {})
        sm[sl_i] = sm.get(sl_i, 0) + 1

    cands = {
        c
        for c, ws_map in w_slots.items()
        if (is_map := i_slots.get(c)) and len(is_map) >= 2 and ws_map == is_map
    }
    bad: set[int] = set()
    for (c_i, s_i, sl_i), wlist in w_spans.items():
        if c_i not in cands:
            continue
        ilist = i_times.get((c_i, s_i, sl_i), ())
        if len(ilist) != len(wlist) or any(
            not async_pair_causal(it, ws, we, True)
            for it, (ws, we) in zip(ilist, wlist, strict=True)
        ):
            bad.add(c_i)
    return frozenset(cands - bad)
