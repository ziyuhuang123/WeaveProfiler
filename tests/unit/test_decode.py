"""Decoding records made by hand in the recorder's layout (formats.records)."""

import ast
import inspect
import textwrap

import numpy as np
import pytest

from weaveprof.engine import decode
from weaveprof.engine.formats import records
from weaveprof.engine.formats.probe import ProbeSpec
from weaveprof.engine.frontends.base import InjectionPlan, Mark, ProbeSite, ScopeSite, SiteKind

END = 0x8000_0000
K = 6  # 64 records a segment
# Probe ids: region A 1/2, region B 3/4, region C 5/6 (inside B), issue 7, wait 8/9.
A, A_, B, B_, C, C_, ISSUE, WAIT, WAIT_ = 1, 2 | END, 3, 4 | END, 5, 6 | END, 7, 8, 9 | END


def site(id_, line, before, *marks):
    return ProbeSite(
        id_, "k.cu", line, before, tuple(Mark(k, r, f"text {line}") for k, r in marks), None, ()
    )


PLAN = InjectionPlan(
    "cuda_cpp",
    (
        site(1, 10, True, (SiteKind.REGION_BEGIN, "/regions/0")),
        site(2, 12, False, (SiteKind.REGION_END, "/regions/0")),
        site(3, 20, True, (SiteKind.REGION_BEGIN, "/regions/1")),
        site(4, 30, False, (SiteKind.REGION_END, "/regions/1")),
        site(5, 22, True, (SiteKind.REGION_BEGIN, "/regions/2")),
        site(6, 24, False, (SiteKind.REGION_END, "/regions/2")),
        site(7, 14, True, (SiteKind.ISSUE, "/async/0/issue")),
        site(8, 26, True, (SiteKind.WAIT_BEGIN, "/async/0/wait/0")),
        site(9, 26, False, (SiteKind.WAIT_END, "/async/0/wait/0")),
    ),
    (ScopeSite("k", "k.cu", 9, True, (), (5, 40), 0),),
    {},
)
PROBE = ProbeSpec.model_validate(
    {
        "kernel": "k",
        "sources": {"k.cu": "sha256:" + "0" * 64},
        "regions": [
            {"name": "load", "file": "k.cu", "lines": [10, 12], "role": "producer"},
            {"name": "math", "file": "k.cu", "lines": [20, 30], "role": "consumer"},
            {"name": "wait_data", "file": "k.cu", "lines": [22, 24], "waiting": True},
        ],
        "async": [
            {
                "name": "tile",
                "issue": {"file": "k.cu", "line": 14},
                "wait": [{"file": "k.cu", "line": 26}],
                "slot": "s",
            }
        ],
    }
)


def make(
    segments: dict,
    n_segments: int = 4,
    size_log2: int = K,
    grid=(0, 0, 0),
    block=(0, 0, 0),
    dynamic_shared: int = 0,
    mixed_launch: bool = False,
    launch_owner: int = 0,
) -> records.Buffer:
    """segments: segment -> dict(t0 (ns), c0 (cycles), rate (ns per cycle), sm,
    records [(cycles, tag, aux)], end (cycles), closed, and for the header: full,
    flags, launches, lost). `grid`, `block` and `dynamic_shared` go after the
    segments, as the recorder writes them for the recorded launch."""
    raw = np.zeros(records.buffer_bytes(size_log2, n_segments), np.uint8)
    body = raw[: n_segments * 16 << size_log2]
    rows = body.view(records.RECORD).reshape(n_segments, 1 << size_log2)
    header = body.view("<u4").reshape(n_segments, -1)
    for segment, d in segments.items():
        rec, t0, c0, rate = rows[segment], d.get("t0", 1000), d.get("c0", 100), d.get("rate", 2.0)
        rec[1] = (t0, records.TAG_OPEN, d.get("sm", 0))
        rec[2] = (c0, records.TAG_CLOCK, 0)
        i = 3
        for cycles, tag, aux in d["records"]:
            rec[i] = (cycles, tag, aux)
            i += 1
        closed = d.get("closed", True)  # with its exit anchor
        if closed:
            # in integers: t0 may be ns since the epoch, beyond what a float holds exactly
            rec[i] = (t0 + int((d["end"] - c0) * rate), records.TAG_CLOSE, d.get("sm", 0))
            rec[i + 1] = (d["end"], records.TAG_CLOCK, 0)
            i += 2
        # A full segment is closed without an exit anchor ("full"); flags go into the state word.
        state = records.STATE_CLOSED if closed or d.get("full") else records.STATE_OPEN
        header[segment, :4] = [state | d.get("flags", 0), i, d.get("launches", 1), d.get("lost", 0)]
    raw[-40:] = np.array(
        [
            *grid, *block, dynamic_shared,
            int(mixed_launch), launch_owner & 0xFFFF_FFFF, launch_owner >> 32,
        ],
        "<u4",
    ).view(np.uint8)
    return records.split(raw.tobytes(), size_log2, n_segments)


def two_warps():
    """Warp 0 (producer) loads twice and issues; warp 1 (consumer) does math
    with a wait inside it, and waits on the issues. One CTA of 2 warps."""
    return make(
        {
            0: {
                "records": [
                    (110, A, 0),
                    (120, ISSUE, 0),
                    (130, A_, 0),
                    (140, A, 0),
                    (145, ISSUE, 1),
                    (160, A_, 0),
                ],
                "end": 200,
            },
            1: {
                "records": [
                    (105, B, 0),
                    (125, C, 0),
                    (126, WAIT, 0),
                    (135, WAIT_, 0),
                    (150, C_, 0),
                    (151, WAIT, 1),
                    (155, WAIT_, 1),
                    (170, B_, 0),
                ],
                "end": 200,
                "c0": 100,
                "t0": 1000,
            },
        }
    )


def test_times_are_nanoseconds_on_each_warps_own_line():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    a = t.spans["/regions/0"]
    assert list(a["start"]) == [20.0, 80.0] and list(a["end"]) == [60.0, 120.0]  # (c - 100) * 2 ns
    assert list(t.warps["start"]) == [0.0, 0.0] and list(t.warps["end"]) == [200.0, 200.0]
    assert t.out_of_order == 0 and set(t.unpaired.values()) == {0}


def test_the_wall_timers_tick_rate_scales_every_time_to_nanoseconds(tmp_path):
    """The anchors count the device's wall timer, not nanoseconds: a timer slower than
    1 GHz makes every decoded time longer than its tick count, by exactly 1e9/timer_hz.
    The default (1 GHz) leaves a one-tick-per-nanosecond device untouched."""
    from weaveprof.engine.frontends.base import RecorderConstants

    buf = make(
        {0: {"t0": 1000, "c0": 100, "rate": 1.0, "end": 200,
             "records": [(110, A, 0), (130, A_, 0)]}},
        1,
    )
    ns = decode.timeline_of(buf, 1, PLAN)
    half = decode.timeline_of(buf, 1, PLAN, timer_hz=500_000_000)
    assert list(ns.warps["end"]) == [100.0]  # 100 ticks of 1 ns
    assert list(half.warps["end"]) == [200.0]  # the same 100 ticks of 2 ns
    a_ns, a_half = ns.spans["/regions/0"], half.spans["/regions/0"]
    assert list(a_half["start"]) == [2 * s for s in a_ns["start"]]
    assert list(a_half["end"]) == [2 * e for e in a_ns["end"]]
    assert list(half.warps["rate"]) == [2 * r for r in ns.warps["rate"]]
    assert list(half.warps["start"]) == list(ns.warps["start"]) == [0.0]

    path = tmp_path / "records.bin"
    payload = buf.records.tobytes()
    path.write_bytes(payload.ljust(records.buffer_bytes(K, 1), b"\0"))
    constants = RecorderConstants(False, 1, 0, K, 1)
    from_file = decode.read_timeline(path, constants, PLAN, timer_hz=500_000_000)
    assert list(from_file.warps["end"]) == [200.0]

    # 866666667 Hz is 15/13 ns a tick to within a part in 1e9.
    slower = decode.timeline_of(buf, 1, PLAN, timer_hz=866_666_667)
    assert slower.warps["end"][0] == pytest.approx(100.0 * 15 / 13, rel=1e-8)


def _serial_domains(epoch: int = 1000):
    """Domain A works [0,100] and domain B [200,300] in real time; domain B's wall timer
    reads a constant +5000 ticks. The scheduling gap of 200 ticks is real kernel time."""
    return make(
        {
            0: {"t0": epoch, "c0": 100, "rate": 1.0, "end": 200, "sm": 0,
                "records": [(110, A, 0), (130, A_, 0)]},
            1: {"t0": epoch + 200 + 5000, "c0": 100, "rate": 1.0, "end": 200, "sm": 20,
                "records": [(110, A, 0), (130, A_, 0)]},
        },
        2,
    )


def test_calibrated_cross_domain_offsets_preserve_the_serial_scheduling():
    """P0-1: with the calibrated offset of domain B (+5000 ticks), the decode recovers
    exactly [0,100] and [200,300] -- total span 300, the 200-tick scheduling delay kept."""
    buf = _serial_domains()
    domains = ((0,), (20,))
    fixed = decode.timeline_of(
        buf, 1, PLAN, timer_domains=domains, timer_domain_offsets_ticks={0: 0, 1: 5000}
    )
    assert list(fixed.warps["start"]) == [0.0, 200.0]
    assert list(fixed.warps["end"]) == [100.0, 300.0]
    assert list(fixed.spans["/regions/0"]["start"]) == [10.0, 210.0]
    assert list(fixed.spans["/regions/0"]["end"]) == [30.0, 230.0]
    # Each warp's own line is untouched: the offset is a constant of its domain's timer.
    assert list(fixed.warps["rate"]) == [1.0, 1.0]
    # The tick rate and the calibrated offsets compose: 300 ticks at 500 MHz are 600 ns.
    both = decode.timeline_of(
        buf, 1, PLAN, timer_hz=500_000_000, timer_domains=domains,
        timer_domain_offsets_ticks={0: 0, 1: 5000},
    )
    assert list(both.warps["start"]) == [0.0, 400.0]
    assert list(both.warps["end"]) == [200.0, 600.0]


def test_the_offset_subtraction_stays_exact_at_epoch_magnitude():
    """Anchors count ticks since an epoch (~1.8e18): the domain offset and the global
    origin are subtracted as integers, or a float64 would round the 200-tick gap away."""
    epoch = 1_800_000_000_000_000_000
    fixed = decode.timeline_of(
        _serial_domains(epoch), 1, PLAN, timer_domains=((0,), (20,)),
        timer_domain_offsets_ticks={0: 0, 1: 5000},
    )
    assert list(fixed.warps["start"]) == [0.0, 200.0]
    assert list(fixed.warps["end"]) == [100.0, 300.0]


def test_uncalibrated_cross_domain_activity_is_refused_not_fabricated():
    """P0-1: without calibrated offsets covering every active domain, the unified
    timeline is refused -- never zeroed per domain into fake concurrency."""
    buf = _serial_domains()
    domains = ((0,), (20,))
    with pytest.raises(decode.Uncalibrated, match="no calibrated cross-domain offsets"):
        decode.timeline_of(buf, 1, PLAN, timer_domains=domains)
    with pytest.raises(decode.Uncalibrated, match=r"domains \[1\] have no calibrated offset"):
        decode.timeline_of(buf, 1, PLAN, timer_domains=domains, timer_domain_offsets_ticks={0: 0})
    # The refusal carries a user-facing problem: calibration is the machine's job.
    try:
        decode.timeline_of(buf, 1, PLAN, timer_domains=domains)
    except decode.Uncalibrated as error:
        problem = error.problem()
        assert problem.who == "user" and problem.measured["domains"] == [0, 1]
        assert error.next


def test_a_single_active_domain_needs_no_offsets():
    """All activity in one declared domain (or no domains at all) decodes with the plain
    global earliest entry; the reference offset must be 0 when domain 0 is active."""
    buf = _serial_domains()
    alone = make(
        {0: {"t0": 1000, "c0": 100, "rate": 1.0, "end": 200, "sm": 0,
             "records": [(110, A, 0), (130, A_, 0)]}},
        1,
    )
    for kwargs in ({}, {"timer_domains": ((0,), (20,))}):
        tl = decode.timeline_of(alone, 1, PLAN, **kwargs)
        assert list(tl.warps["start"]) == [0.0] and list(tl.warps["end"]) == [100.0]
    with pytest.raises(decode.Uncalibrated, match="reference"):
        decode.timeline_of(
            buf, 1, PLAN, timer_domains=((0,), (20,)),
            timer_domain_offsets_ticks={0: 7, 1: 5000},
        )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"timer_hz": 0}, "timer_hz"),
        ({"timer_hz": -1}, "timer_hz"),
        ({"timer_hz": True}, "timer_hz"),
        ({"timer_hz": 1.5}, "timer_hz"),
        ({"timer_domains": ((), (20,))}, "declares no units"),
        ({"timer_domains": ((0, 20), (20,))}, "belongs to timer domains"),
        ({"timer_domains": ((0, 0),)}, "belongs to timer domains"),
        ({"timer_domains": ((0,), (7,))}, "no declared timer domain"),
        ({"timer_domain_uncertainty_ns": -1}, "uncertainty"),
    ],
)
def test_invalid_timer_declarations_are_refused(kwargs, match):
    """P1-3: a non-positive rate, an empty or overlapping domain, an unassigned observed
    unit, or a negative uncertainty bound refuses the decode with a clear sentence."""
    buf = _serial_domains()  # observes sm 0 and sm 20
    with pytest.raises(decode.Uncalibrated, match=match):
        decode.timeline_of(buf, 1, PLAN, **kwargs)


def test_non_integer_offsets_and_negative_offsets_are_handled_exactly():
    """Offsets are integer tick constants (negative ones too); a non-integer is refused."""
    buf = make(
        {
            0: {"t0": 6000, "c0": 100, "rate": 1.0, "end": 200, "sm": 0,
                "records": [(110, A, 0), (130, A_, 0)]},
            1: {"t0": 1200, "c0": 100, "rate": 1.0, "end": 200, "sm": 20,
                "records": [(110, A, 0), (130, A_, 0)]},
        },
        2,
    )
    fixed = decode.timeline_of(
        buf, 1, PLAN, timer_domains=((0,), (20,)), timer_domain_offsets_ticks={0: 0, 1: -5000}
    )
    # Domain B reads 5000 ticks early: adjusted entries 6000 and 6200 -> [0, 200].
    assert list(fixed.warps["start"]) == [0.0, 200.0]
    with pytest.raises(decode.Uncalibrated, match="not an integer"):
        decode.timeline_of(
            buf, 1, PLAN, timer_domains=((0,), (20,)),
            timer_domain_offsets_ticks={0: 0, 1: 5000.0},
        )


def test_a_region_inside_another_knows_its_parent():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    (b,) = t.spans["/regions/1"]
    (c,) = t.spans["/regions/2"]
    assert b["parent"] == -1 and t.nested[c["parent"]]["ref"] == t.refs.index("/regions/1")


def test_summary_of_regions_groups_and_waits():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    s = decode.summarize(t, PLAN, PROBE, None)
    assert s["warp_time"] == {
        "total_ns": 400.0, "compute_exclusive_ns": None, "waiting_union_ns": 58.0
    }
    assert s["kernel_window_us"] == [0.0, 0.2]
    groups = {g["name"]: g for g in s["groups"]}
    assert groups["producer"]["warps"] == "0" and groups["producer"]["covered_pct"] == 40.0
    consumer = next(g for n, g in groups.items() if "consumer" in n)
    assert consumer["covered_pct"] == 65.0  # math 130 of 200 ns
    load, math, wait = s["phases"]
    assert (load["count"], load["total_pct"], load["mean_us"]) == (2, 40.0, 0.04)
    assert math["total_pct"] == 65.0 and math["self_pct"] == 40.0  # minus wait_data's 50 ns
    assert wait["waiting"] and wait["count_by_warp"] == {"1": 1}
    assert load["first_line"] == "10: text 10" and load["call_sites"] == 1
    (op,) = s["async"]
    assert op["issued"] == 2 and op["issued_by"] == "producer"
    (consumer_waits,) = op["consumers"]
    assert consumer_waits["waits"] == 2 and consumer_waits["unpaired"] == 0
    assert consumer_waits["exposed_wait"]["mean_us"] == 0.013  # (18 + 8) ns / 2


def test_warp_time_uses_disjoint_warps_and_exclusive_compute():
    probe = PROBE.model_copy(update={
        "regions": [r.model_copy(update={"category": "compute"}) for r in PROBE.regions]
    })
    t = decode.timeline_of(two_warps(), 2, PLAN)
    totals = decode.summarize(t, PLAN, probe, None)["warp_time"]
    # Two disjoint 200 ns lanes each do 80 ns of exclusive compute. A nested 50 ns
    # wait contains an 18 ns async wait. Only the other 8 ns extends the union.
    assert totals == {"total_ns": 400.0, "compute_exclusive_ns": 160.0, "waiting_union_ns": 58.0}
    idle = decode.timeline_of(idle_beside_busy(), 2, PLAN)
    assert decode.summarize(idle, PLAN, PROBE, None)["warp_time"]["waiting_union_ns"] is None


def test_a_begin_without_its_end_is_counted_not_paired():
    buffer = make(
        {0: {"records": [(110, A, 0), (120, A, 0), (130, A_, 0), (140, A_, 0)], "end": 200}}
    )
    t = decode.timeline_of(buffer, 2, PLAN)
    assert len(t.spans["/regions/0"]) == 1 and t.unpaired["/regions/0"] == 2


def test_records_going_back_in_time_are_counted():
    buffer = make({0: {"records": [(110, A, 0), (105, A_, 0)], "end": 200}})
    assert decode.timeline_of(buffer, 2, PLAN).out_of_order == 1


def test_a_warp_without_its_exit_anchor_uses_the_others_rate():
    buffer = make(
        {
            0: {"records": [(110, A, 0), (120, A_, 0)], "end": 200, "rate": 3.0},
            1: {"records": [(110, A, 0), (130, A_, 0)], "closed": False},
        }
    )
    t = decode.timeline_of(buffer, 2, PLAN)
    late = t.spans["/regions/0"][t.spans["/regions/0"]["segment"] == 1]
    assert late["end"][0] - late["start"][0] == 60.0 and not t.warps["closed"][1]


def test_waits_pair_with_issues_of_their_slot_in_their_cta():
    buffer = make(
        {
            0: {"records": [(110, ISSUE, 0), (111, ISSUE, 1)], "end": 200},
            1: {
                "records": [
                    (120, WAIT, 0),
                    (121, WAIT_, 0),
                    (122, WAIT, 1),
                    (123, WAIT_, 1),
                    (124, WAIT, 1),
                    (125, WAIT_, 1),
                ],
                "end": 200,
            },  # a second wait on slot 1
        }
    )
    s = decode.summarize(decode.timeline_of(buffer, 2, PLAN), PLAN, PROBE, None)
    (consumer,) = s["async"][0]["consumers"]
    assert consumer["waits"] == 3 and consumer["unpaired"] == 1
    assert consumer["in_flight"]["mean"] == 1.0  # 2-0, 2-1, 2-2
    assert consumer["in_flight"]["max"] == 2
    assert consumer["in_flight"]["mean_in_flight_at_wait_begin"] == 1.0
    # Extra unpaired wait on slot 1 -> reconstructed depth is omitted (None) rather than misleading.
    assert consumer["in_flight"]["mean_depth_while_active"] is None
    assert consumer["in_flight"]["mean_depth_over_full_window"] is None
    assert "depth_note" not in consumer["in_flight"]


def test_two_regions_that_share_a_begin_nest_the_longer_outside():
    plan = InjectionPlan(
        "cuda_cpp",
        (
            site(
                1,
                10,
                True,
                (SiteKind.REGION_BEGIN, "/regions/0"),
                (SiteKind.REGION_BEGIN, "/regions/1"),
            ),
            site(2, 12, False, (SiteKind.REGION_END, "/regions/1")),
            site(3, 20, False, (SiteKind.REGION_END, "/regions/0")),
        ),
        (),
        {},
    )
    buffer = make({0: {"records": [(110, 1, 0), (120, 2 | END, 0), (150, 3 | END, 0)], "end": 200}})
    t = decode.timeline_of(buffer, 1, plan)
    (outer,), (inner,) = t.spans["/regions/0"], t.spans["/regions/1"]
    assert outer["parent"] == -1 and t.nested[inner["parent"]]["ref"] == t.refs.index("/regions/0")


def test_sms_report_how_busy_and_how_many_ctas_at_once():
    buffer = make(
        {
            0: {"records": [], "end": 150, "sm": 3},
            2: {
                "records": [],
                "end": 200,
                "c0": 100,
                "t0": 1050,
                "sm": 3,
            },  # CTA 1, same SM, overlapping
            4: {"records": [], "end": 120, "sm": 5},
        },
        n_segments=6,
    )
    s = decode.summarize(decode.timeline_of(buffer, 2, PLAN), PLAN, PROBE, None)
    assert s["sm"]["ctas_per_sm"] == {"min": 1, "max": 2}
    assert s["sm"]["busy_pct"]["max"] == 100.0


def test_warp_lists_are_written_as_ranges():
    assert decode._warp_list([0, 1, 2, 5, 7, 8]) == "0-2,5,7-8"


def test_read_timeline_reads_a_file(tmp_path):
    from weaveprof.engine.frontends.base import RecorderConstants

    raw = np.zeros(records.buffer_bytes(K, 4), np.uint8)
    path = tmp_path / "records.bin"
    path.write_bytes(raw.tobytes())
    constants = RecorderConstants(False, 4, 0, K, 2)
    t = decode.read_timeline(path, constants, PLAN)
    assert len(t.warps) == 0 and decode.summarize(t, PLAN, PROBE, None)["kernel_window_us"] == [
        0.0,
        0.0,
    ]


@pytest.mark.parametrize("ref", ["/regions/0", "/regions/1", "/regions/2", "/async/0/wait/0"])
def test_every_declaration_has_its_spans(ref):
    assert ref in decode.timeline_of(two_warps(), 2, PLAN).spans


def test_a_wait_inside_a_waiting_region_is_not_counted_twice():
    """Warp 1: math 105-170, wait_data 125-150 (waiting) holding a wait 126-135,
    and a second wait 151-155 outside it: waiting = 50 + 8 ns of 200."""
    s = decode.summarize(decode.timeline_of(two_warps(), 2, PLAN), PLAN, PROBE, None)
    consumer = next(g for g in s["groups"] if "consumer" in g["name"])
    assert consumer["waiting_pct"] == 29.0
    assert all(g["covered_pct"] is not None for g in s["groups"])  # both groups ran


# Edge cases observed on real hardware records.


def test_a_full_segment_has_no_exit_anchor_and_keeps_its_last_records():
    """A full segment is marked closed, but its destructor wrote no exit anchor
    (only lost += 2): the last two records are probes, not anchors."""
    raw = np.zeros(records.buffer_bytes(K, 2), np.uint8)
    body = raw[: 2 * 16 << K]
    rows = body.view(records.RECORD).reshape(2, 1 << K)
    header = body.view("<u4").reshape(2, -1)
    rec = rows[0]
    rec[1], rec[2] = (1000, records.TAG_OPEN, 0), (100, records.TAG_CLOCK, 0)
    n = (1 << K) - 1  # the last usable index is 2^K - 2: count stops at 2^K - 1
    tags = [A, A_] * ((n - 3) // 2)
    for i, tag in enumerate(tags):
        rec[3 + i] = (110 + 10 * i, tag, 0)
    header[0, :4] = [records.STATE_CLOSED, 3 + len(tags), 1, 9]
    other = make({1: {"records": [(110, A, 0), (120, A_, 0)], "end": 200, "rate": 2.0}}, 2)
    rows[1] = other.records[1]
    header[1, :4] = [records.STATE_CLOSED, 7, 1, 0]
    t = decode.timeline_of(records.split(raw.tobytes(), K, 2), 2, PLAN)
    assert not t.warps["closed"][0] and t.warps["lost"][0] == 9
    assert (t.spans["/regions/0"]["segment"] == 0).sum() == len(tags) // 2  # every pair kept
    assert t.spans["/regions/0"][0]["end"] - t.spans["/regions/0"][0]["start"] == 20.0  # rate 2


def test_global_timer_in_ns_since_the_epoch_keeps_nanoseconds():
    epoch = 1_764_000_000_123_456_789  # about 1.76e18
    buffer = make(
        {
            0: {"records": [(110, A, 0), (120, A_, 0)], "end": 200, "t0": epoch},
            1: {"records": [(110, A, 0), (120, A_, 0)], "end": 200, "t0": epoch + 37},
        }
    )
    t = decode.timeline_of(buffer, 2, PLAN)
    assert list(t.warps["start"]) == [0.0, 37.0]
    assert list(t.spans["/regions/0"]["start"]) == [20.0, 57.0]


def shared_wait_plan():
    """Two async operations waited for at one point: one probe, marks for both."""
    sites = (
        site(7, 14, True, (SiteKind.ISSUE, "/async/0/issue")),
        site(10, 15, True, (SiteKind.ISSUE, "/async/1/issue")),
        site(
            8,
            26,
            True,
            (SiteKind.WAIT_BEGIN, "/async/0/wait/0"),
            (SiteKind.WAIT_BEGIN, "/async/1/wait/0"),
        ),
        site(
            9,
            26,
            False,
            (SiteKind.WAIT_END, "/async/0/wait/0"),
            (SiteKind.WAIT_END, "/async/1/wait/0"),
        ),
    )
    probe = ProbeSpec.model_validate(
        {
            "kernel": "k",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "async": [
                {
                    "name": "a",
                    "issue": {"file": "k.cu", "line": 14},
                    "wait": [{"file": "k.cu", "line": 26}],
                },
                {
                    "name": "b",
                    "issue": {"file": "k.cu", "line": 15},
                    "wait": [{"file": "k.cu", "line": 26}],
                },
            ],
        }
    )
    return InjectionPlan("cuda_cpp", sites, (), {}), probe


def test_a_wait_shared_by_two_operations_is_counted_once():
    plan, probe = shared_wait_plan()
    buffer = make(
        {
            0: {"records": [(110, ISSUE, 0), (111, 10, 0)], "end": 200},
            1: {"records": [(120, WAIT, 0), (170, WAIT_, 0)], "end": 200},  # 100 of 200 ns
        }
    )
    s = decode.summarize(decode.timeline_of(buffer, 2, plan), plan, probe, None)
    by_name = {g["name"]: g for g in s["groups"]}
    # Warp 0 issued async ops without regions, warp 1 only waited -> disambiguated groups.
    assert by_name["a (warps 0)"]["warps"] == "0"
    assert by_name["a (warps 0)"]["waiting_pct"] is None
    assert by_name["a (warps 1)"]["warps"] == "1"
    assert by_name["a (warps 1)"]["waiting_pct"] == 50.0  # 100 of 200 ns, counted once (not 100%)


def test_a_waiting_region_two_levels_inside_another_is_counted_once():
    """drain (waiting) holds step, which holds poll (waiting): the time of poll
    is already in drain's."""
    plan = InjectionPlan(
        "cuda_cpp",
        tuple(
            site(i + 1, line, before, (kind, f"/regions/{i // 2}"))
            for i, (line, before, kind) in enumerate(
                [
                    (10, True, SiteKind.REGION_BEGIN),
                    (40, False, SiteKind.REGION_END),
                    (20, True, SiteKind.REGION_BEGIN),
                    (30, False, SiteKind.REGION_END),
                    (22, True, SiteKind.REGION_BEGIN),
                    (24, False, SiteKind.REGION_END),
                ]
            )
        ),
        (),
        {},
    )
    probe = ProbeSpec.model_validate(
        {
            "kernel": "k",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "drain", "file": "k.cu", "lines": [10, 40], "waiting": True},
                {"name": "step", "file": "k.cu", "lines": [20, 30]},
                {"name": "poll", "file": "k.cu", "lines": [22, 24], "waiting": True},
            ],
        }
    )
    buffer = make(
        {
            0: {
                "records": [
                    (105, 1, 0),
                    (110, 3, 0),
                    (120, 5, 0),
                    (130, 6 | END, 0),
                    (140, 4 | END, 0),
                    (150, 2 | END, 0),
                ],
                "end": 200,
            }
        }
    )
    s = decode.summarize(decode.timeline_of(buffer, 1, plan), plan, probe, None)
    (group,) = s["groups"]
    assert group["waiting_pct"] == 45.0  # drain only: 45 cycles = 90 of 200 ns


def test_nesting_and_counting_stay_exact_with_many_warps():
    """Segment numbers in the ten thousands: keys made of floats would round."""
    n = 20_002
    buffer = make(
        {
            20_000: {"records": [(110, ISSUE, 0)], "end": 200},
            20_001: {"records": [(109, WAIT, 0), (111, WAIT_, 0)], "end": 200},  # 2 ns before it
        },
        n_segments=n,
    )
    s = decode.summarize(decode.timeline_of(buffer, 2, PLAN), PLAN, PROBE, None)
    (consumer,) = s["async"][0]["consumers"]
    # CTA 10000: a key cta * 1e13 + time is near 1e17, where floats are 16 apart: 18 and 20 ns
    # would become one value and the issue would count as before the wait.
    assert consumer["in_flight"]["mean"] == 0.0
    assert consumer["in_flight"]["max"] == 0
    assert consumer["in_flight"]["mean_in_flight_at_wait_begin"] == 0.0
    assert consumer["in_flight"]["mean_depth_while_active"] == 1.0
    assert consumer["in_flight"]["mean_depth_over_full_window"] == 0.01


def test_records_with_ids_not_in_the_plan_are_counted():
    buffer = make({0: {"records": [(110, A, 0), (115, 99, 0), (120, A_, 0)], "end": 200}})
    assert decode.timeline_of(buffer, 2, PLAN).unknown_tags == 1


def test_a_segment_left_open_is_read_to_its_last_record():
    """A kernel stopped by trap leaves the segment open, its count where it was
    last handed over (3 if nothing was wrapped). The buffer was cleared before
    the call, so the records end at the first all-zero one."""
    buffer = make(
        {0: {"records": [(110, A, 0), (120, A_, 0), (130, A, 0), (140, A_, 0)], "closed": False}}
    )
    raw = np.frombuffer(bytearray(buffer.records.tobytes()), np.uint8)
    rows = raw.view(records.RECORD).reshape(buffer.records.shape)
    words = raw.view("<u4").reshape(len(rows), -1)
    words[0, 1] = 3  # the count as the recorder left it
    full = bytes(raw) + bytes(4 * 10)
    t = decode.timeline_of(records.split(full, K, 4), 2, PLAN)
    assert len(t.spans["/regions/0"]) == 2 and not t.warps["closed"][0]


def test_groups_with_the_same_roles_but_different_regions_stay_apart():
    probe = PROBE.model_copy(
        update={"regions": tuple(r.model_copy(update={"role": "consumer"}) for r in PROBE.regions)}
    )
    buffer = make(
        {
            0: {"records": [(110, A, 0), (120, A_, 0)], "end": 200},
            1: {"records": [(110, B, 0), (120, B_, 0)], "end": 200},
        }
    )
    s = decode.summarize(decode.timeline_of(buffer, 2, PLAN), PLAN, probe, None)
    names = [g["name"] for g in s["groups"]]
    assert len(names) == len(set(names)) == 2


def test_in_flight_is_left_out_when_warps_take_turns():
    """Two consumer warps each wait for half of the issues (pingpong): the
    issue count minus a warp's own waits means nothing then."""
    buffer = make(
        {
            0: {
                "records": [(110, ISSUE, 0), (111, ISSUE, 0), (112, ISSUE, 0), (113, ISSUE, 0)],
                "end": 200,
            },
            1: {
                "records": [(120, WAIT, 0), (121, WAIT_, 0), (130, WAIT, 0), (131, WAIT_, 0)],
                "end": 200,
            },
        },
        n_segments=4,
    )
    s = decode.summarize(decode.timeline_of(buffer, 4, PLAN), PLAN, PROBE, None)
    (consumer,) = s["async"][0]["consumers"]
    assert consumer["in_flight"] is None and consumer["waits"] == 2


# --- the rate of a warp without its exit anchor (capacity-64 run) -----------------


def entries(n, sm=0, rate=0.5, spread_ns=5000, full=True, closed=False, first=0):
    """n one-warp CTAs on one SM, entering spread_ns apart, each running region A for
    200 cycles. The SM's cycle counter runs at `rate` ns per cycle: warps on one SM
    share it, so their entry anchors lie on one line."""
    out = {}
    for i in range(n):
        t0 = 1000 + (first + i) * spread_ns
        c0 = 100 + int((t0 - 1000) / rate)
        d = {
            "t0": t0,
            "c0": c0,
            "rate": rate,
            "sm": sm,
            "end": c0 + 400,
            "closed": closed,
            "records": [(c0 + 100, A, 0), (c0 + 300, A_, 0)],
        }
        if full:
            d |= {"full": True, "lost": 2}
        out[first + i] = d
    return out


def test_with_every_segment_full_the_rate_comes_from_the_entry_anchors_of_the_sm():
    """Capacity 64 on H20: no warp had an exit anchor and times came out 1.95x too long."""
    t = decode.timeline_of(make(entries(4), 4), 1, PLAN)
    assert not t.warps["closed"].any()
    spans = t.spans["/regions/0"]
    assert np.allclose(spans["end"] - spans["start"], 100.0)  # 200 cycles at 0.5 ns
    assert list(t.warps["rate_from"]) == [decode.RATE_SM_FIT] * 4


def test_on_warps_with_both_anchors_the_sm_fit_agrees_with_them():
    t = decode.timeline_of(make(entries(4, full=False, closed=True), 4), 1, PLAN)
    assert list(t.warps["rate_from"]) == [decode.RATE_OWN] * 4
    fit, reliable = decode._sm_rates(t.warps["sm"], t.warps["start"], t.warps["start_cycles"])
    assert reliable.all() and np.allclose(fit, 0.5)


def test_an_sm_with_too_few_warps_to_fit_is_marked_unreliable():
    """Two warps without exit anchors alone on SM 1: their rate is the other warps'
    median, and the summary says how many warps got such a rate."""
    segments = entries(4, sm=0, full=False, closed=True) | entries(2, sm=1, first=4)
    t = decode.timeline_of(make(segments, 6), 1, PLAN)
    assert list(t.warps["rate_from"]) == [decode.RATE_OWN] * 4 + [decode.RATE_OTHERS] * 2
    rates = decode.summarize(t, PLAN, PROBE, None)["rates"]
    assert rates["warps_by_source"] == {"own_anchors": 4, "sm_fit": 0, "other_warps": 2, "none": 0}
    assert rates["unreliable_warps"] == 2 and rates["ns_per_cycle"] == 0.5


def test_with_nothing_to_measure_the_rate_is_said_to_be_missing():
    t = decode.timeline_of(make(entries(1), 1), 1, PLAN)
    assert list(t.warps["rate_from"]) == [decode.RATE_NONE]
    rates = decode.summarize(t, PLAN, PROBE, None)["rates"]
    assert rates["warps_by_source"]["none"] == 1 and rates["ns_per_cycle"] is None


def test_with_full_segments_the_summary_says_its_numbers_cover_only_what_was_recorded():
    """A full warp's records stop where its segment filled, so the window, the
    counts and times of regions and the SMs' busy time are lower bounds. Say so."""
    full = make({0: {**entries(1)[0]}, 1: {"records": [(110, A, 0), (130, A_, 0)], "end": 200}}, 2)
    s = decode.summarize(decode.timeline_of(full, 2, PLAN), PLAN, PROBE, None)
    assert s["partial"]["full_warps"] == 1 and s["partial"]["lost_records"] == 2
    assert "before" in s["partial"]["covers"]
    whole = decode.summarize(decode.timeline_of(two_warps(), 2, PLAN), PLAN, PROBE, None)
    assert whole["partial"] is None


def test_the_launchs_shared_memory_is_carried_only_when_a_warp_opened():
    """The recorder reads the launch's dynamic shared memory on the
    device, so the occupancy check needs no collector for it."""
    opened = make(
        {0: {"records": [], "end": 200}}, grid=(1, 1, 1), block=(64, 1, 1), dynamic_shared=4096
    )
    assert decode.timeline_of(opened, 2, PLAN).dynamic_shared == 4096
    assert decode.timeline_of(make({}, dynamic_shared=0), 2, PLAN).dynamic_shared is None


# --- hardware curves on the records' axis (PR 14) ------------------------------------

HW = np.dtype([("time", "<i8"), ("tensor_active_pct", "<f8"), ("sm_active_pct", "<f8")])


def test_interleaved_curves_have_their_own_cadence():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    samples = np.zeros(20, HW)
    samples["time"] = np.arange(20) * 10
    samples["tensor_active_pct"][1::2] = np.nan
    samples["sm_active_pct"][::2] = np.nan
    _, block = decode.align_hardware(t, (0, 200), samples, "test")
    assert block["merged_row_frequency_hz"] == 100_000_000
    assert block["observed_kernel_frequency_hz"] == 50_000_000
    samples["sm_active_pct"][3::4] = np.nan
    _, block = decode.align_hardware(t, (0, 200), samples, "test")
    assert block["observed_kernel_frequency_hz"] is None
    assert block["curve_sampling"]["sm_active_pct"]["rate_hz"] == 25_000_000
    _, block = decode.align_hardware(
        t, (0, 200), samples, "test", reference_columns={"sm_active_pct"}
    )
    assert block["observed_kernel_frequency_hz"] == 50_000_000


def test_boundary_windows_excluded_from_region_and_kernel_means():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    samples = np.array([(25, 90., -5, 55), (45, 10., 35, 55)], dtype=[
        ("time", "i8"), ("busy", "f8"),
        ("counter_window_begin_ns", "i8"), ("counter_window_end_ns", "i8"),
    ])
    for subset, expected in [(samples, 10.), (samples[:1], None)]:
        aligned, block = decode.align_hardware(t, (0, 200), subset, "test")
        assert np.asarray(aligned)["busy"][0] == 90.
        assert block["curves"]["busy"]["mean"] == expected
        phase = decode.summarize(t, PLAN, PROBE, None, aligned)["phases"][0]
        assert phase["hardware"]["busy"] == expected


def test_hardware_samples_are_moved_onto_the_records_axis_within_the_kernel():
    """The kernel's start on the collector's clock is the first warp's start; samples
    outside the kernel are left out; a curve the collection lacked is None."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    last = int(t.warps["end"].max())
    k0 = 5_000_000
    samples = np.zeros(13, HW)
    samples["time"] = k0 + np.linspace(-last // 10, last + last // 10, 13).astype(int)
    samples["tensor_active_pct"] = 50.0
    samples["sm_active_pct"] = np.nan
    aligned, block = decode.align_hardware(t, (k0, k0 + last), samples, "test source")
    inside = (samples["time"] >= k0) & (samples["time"] <= k0 + last)
    assert block["available"] and block["alignment_error_pct"] == 0.0
    assert block["samples_in_window"] == int(inside.sum()) == len(aligned)
    assert aligned["time"].tolist() == (samples["time"][inside] - k0).tolist()
    period_ns = np.median(np.diff(aligned["time"]))
    assert block["observed_kernel_frequency_hz"] == round(1e9 / period_ns)
    assert block["curves"] == {
        "tensor_active_pct": {"mean": 50.0, "peak": 50.0},
        "sm_active_pct": None,
    }
    rows = decode.summarize(t, PLAN, PROBE, None, aligned)["phases"]
    assert rows and all("hardware" in r for r in rows)
    assert "hardware" not in decode.summarize(t, PLAN, PROBE, None)["phases"][0]


def test_a_kernel_whose_duration_disagrees_with_the_records_gets_no_curves():
    """Beyond 1% of the kernel's duration the two clocks are not trusted to line up."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    last = int(t.warps["end"].max())
    samples = np.zeros(3, HW)
    aligned, block = decode.align_hardware(t, (0, int(last * 1.05)), samples, "s")
    assert aligned is None and not block["available"]
    assert 4.0 < block["alignment_error_pct"] < 5.0 and "not placed" in block["why"]
    assert decode.align_hardware(t, None, samples, "s")[1]["why"].startswith("the profiled")
    assert decode.align_hardware(t, (0, last), None, "s")[1]["why"].startswith("no hardware")


def test_a_gpu_with_no_sample_in_the_kernels_window_has_no_curves_and_says_where_they_are():
    """PR 14c, S3 on H20: GPU 4 of 1, 3, 4, 5 had samples, none inside the kernel; it was
    said to be available with no curves."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    last = int(t.warps["end"].max())
    samples = np.zeros(3, HW)
    samples["time"] = [last + 10, last + 20, last + 30]
    aligned, block = decode.align_hardware(t, (0, last), samples, "s")
    assert aligned is None and not block["available"] and block["samples_in_window"] == 0
    assert "no sample falls in the kernel's window" in block["why"]
    assert f"from {last + 10} to {last + 30}" in block["why"]
    assert block["not_collected"]  # treated the same as a GPU with no metrics (code 2)
    empty = decode.align_hardware(t, (0, last), np.zeros(0, HW), "s")[1]
    assert not empty["available"] and "no sample at all" in empty["why"] and empty["not_collected"]


def test_samples_on_both_sides_of_the_window_are_said_to_be_a_gap():
    """With samples before AND after the kernel, the reason must not read as one
    range that contains the window; the sampling stopped over that stretch."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    last = int(t.warps["end"].max())
    samples = np.zeros(4, HW)
    samples["time"] = [-500, -100, last + 100, last + 500]
    aligned, block = decode.align_hardware(t, (0, last), samples, "s")
    assert aligned is None and block["not_collected"] and block["samples_in_window"] == 0
    assert "both before and after" in block["why"] and "gap" in block["why"]


def test_a_regions_curves_are_weighted_by_how_many_of_its_warps_are_in_it():
    """Two warps run the region: one over [0, 10), one over [5, 15). A sample at t has
    weight 1/2 when one of them is inside, 1 when both are, 0 when none. With the
    value t at t = 0..19: (0.5 x 10 + 35 + 0.5 x 60) / (2.5 + 5 + 2.5) = 7.0."""
    from types import SimpleNamespace

    span = np.zeros(2, decode.SPAN)
    span["segment"], span["start"], span["end"] = (0, 1), (0, 5), (10, 15)
    timeline = SimpleNamespace(refs=("/regions/0",), spans={"/regions/0": span})
    aligned = np.zeros(20, HW)
    aligned["time"] = np.arange(20)
    aligned["tensor_active_pct"] = np.arange(20)
    aligned["sm_active_pct"] = np.nan
    found = decode.region_hardware(timeline, aligned)
    assert found == {"/regions/0": {"tensor_active_pct": 7.0, "sm_active_pct": None}}


# Numbers with a provable bound are asserted, not printed. Each bound gets
# two tests: one on records that make sense (it must stay quiet) and one where the
# value it guards has been broken (it must fire and say the numbers it measured).


def facts_of(timeline, probe=PROBE, plan=PLAN, scale=1.0, hardware=None, groups=None):
    """What `summarize` builds, with the warps' elapsed time optionally shrunk, so that
    a part honestly measured from the records no longer fits the whole it is a part of.
    `groups` narrows it to one group, to reach a bound the earlier groups would hit
    first."""
    return decode._Facts(
        timeline,
        plan,
        probe,
        groups if groups is not None else decode._groups(timeline, probe),
        (timeline.warps["end"] - timeline.warps["start"]) * scale,
        hardware,
    )


def idle_beside_busy():
    """Warp 0 runs region A; warp 1 has both anchors and no region at all."""
    return make(
        {
            0: {"records": [(110, A, 0), (130, A_, 0)], "end": 200},
            1: {"records": [], "end": 200},
        },
        2,
    )


GOOD = {
    "two warps": lambda: (two_warps(), 2),
    "idle warp beside a busy one": lambda: (idle_beside_busy(), 2),
    "nothing recorded at all": lambda: (make({}, 4), 2),
    "segments that filled up": lambda: (
        make({0: {**entries(1)[0]}, 1: {"records": [(110, A, 0), (130, A_, 0)], "end": 200}}, 2),
        2,
    ),
    "one sm, four ctas": lambda: (make(entries(4), 4), 1),
    "segment numbers in the ten thousands": lambda: (
        make(
            {
                20_000: {"records": [(110, ISSUE, 0)], "end": 200},
                20_001: {"records": [(109, WAIT, 0), (111, WAIT_, 0)], "end": 200},
            },
            n_segments=20_002,
        ),
        2,
    ),
}


@pytest.mark.parametrize("name", sorted(GOOD))
def test_the_provable_bounds_stay_quiet_on_records_that_make_sense(name):
    buffer, per_cta = GOOD[name]()
    s = decode.summarize(decode.timeline_of(buffer, per_cta, PLAN), PLAN, PROBE, None)
    assert "groups" in s  # every bound in the module ran while this was built


def test_the_provable_bounds_stay_quiet_on_the_hardware_curves_too():
    """The two bounds on the curves (a mean at or below its peak, a region's weighted
    value between the samples it averaged) only run when there are samples."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    last = int(t.warps["end"].max())
    samples = np.zeros(21, HW)
    samples["time"] = np.linspace(0, last, 21).astype(int)
    samples["tensor_active_pct"] = np.linspace(0, 100, 21)
    samples["sm_active_pct"] = 40.0
    aligned, block = decode.align_hardware(t, (0, last), samples, "s")
    assert (
        block["curves"]["tensor_active_pct"]["mean"]
        <= (block["curves"]["tensor_active_pct"]["peak"])
    )
    rows = decode.summarize(t, PLAN, PROBE, None, aligned)["phases"]
    assert all(r["hardware"]["sm_active_pct"] == 40.0 for r in rows)


def test_an_impossible_number_is_the_engines_own_failure_not_the_inputs():
    """`pipeline.profile` turns `Rejected` into a code for the agent or the user and
    everything else into code 3 (UI 3.2), so this must not be a `Rejected`."""
    from weaveprof.engine.formats.feedback import Rejected

    assert issubclass(decode.Impossible, Exception)
    assert not issubclass(decode.Impossible, Rejected)


def test_a_union_longer_than_what_went_into_it_is_impossible(monkeypatch):
    t = decode.timeline_of(two_warps(), 2, PLAN)
    monkeypatch.setattr(decode._statistics, "_union_length", lambda spans: 1e18)
    with pytest.raises(decode.Impossible, match="union of a group's waiting is longer"):
        decode._group_rows(facts_of(t))


def test_a_group_that_waited_longer_than_it_ran_is_impossible():
    """The union is honest here; the group's elapsed time is a thousandth of it. Only
    warp 1's group, because warp 0's does no waiting and would trip the covered bound
    first."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    one = {1: "consumer"}
    with pytest.raises(decode.Impossible, match="waited longer than its warps ran") as raised:
        decode._group_rows(facts_of(t, scale=1 / 1000, groups=one))
    assert "over by" in str(raised.value) and "x)" in str(raised.value)  # says both numbers


def test_a_broken_bound_says_what_summary_json_would_have_said(monkeypatch):
    """When a bound fires nothing writes summary.json, so the message is all the next
    reader gets. It has to carry what they would otherwise derive from that file: how
    many warps the whole is summed over, how many parts there are, and how long the
    parts are on their own -- that is what tells a numerator that is too big apart from
    a denominator that is too small."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    with pytest.raises(decode.Impossible) as raised:
        decode._group_rows(facts_of(t, scale=1 / 1000, groups={1: "consumer"}))
    said = str(raised.value)
    assert "consumer, 1 warp," in said  # not "1 warps"
    assert "3 waiting intervals adding up to 76 on their own" in said
    assert "58 is more than 0.2" in said and "290x" in said
    # 0.2 ns over one warp is plainly not a kernel's worth of time: the denominator is
    # the broken one here, and the message is enough to say so.


def test_phases_covering_more_than_their_group_ran_is_impossible(monkeypatch):
    t = decode.timeline_of(two_warps(), 2, PLAN)
    monkeypatch.setattr(decode._statistics, "_union_length", lambda spans: 0.0)
    with pytest.raises(decode.Impossible, match="cover more time than its warps ran"):
        decode._group_rows(facts_of(t, scale=1 / 1000))


def test_a_phase_longer_than_the_warps_that_ran_it_is_impossible():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    with pytest.raises(decode.Impossible, match="ran longer than the warps that ran it"):
        decode._phase_rows(facts_of(t, scale=1 / 1000))


def test_phases_nested_inside_one_lasting_longer_than_it_is_impossible():
    """What `_nest` would be saying if it put a long region inside a short one: the
    short one's children then last longer than the short one does."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    table = t.nested
    outer = int(np.nonzero(table["ref"] == t.refs.index("/regions/1"))[0][0])  # 105..170 ns
    inner = int(np.nonzero(table["ref"] == t.refs.index("/regions/2"))[0][0])  # 125..150 ns
    table["parent"][outer], table["parent"][inner] = inner, -1  # upside down
    with pytest.raises(decode.Impossible, match="nested inside a phase last longer"):
        decode._phase_rows(facts_of(t))


def test_a_phase_on_more_ctas_than_ever_started_is_impossible():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    t.spans["/regions/0"]["segment"][0] = 40  # CTA 20, which never started
    with pytest.raises(decode.Impossible, match="more CTAs than ever started"):
        decode._phase_rows(facts_of(t))


def test_waiting_on_one_operation_longer_than_the_group_ran_is_impossible():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    with pytest.raises(decode.Impossible, match="waited on one operation longer than it ran"):
        decode._async_rows(facts_of(t, scale=1 / 1000))


def test_fewer_than_no_issues_in_flight_is_impossible(monkeypatch):
    t = decode.timeline_of(two_warps(), 2, PLAN)
    monkeypatch.setattr(decode._statistics, "_count_before", lambda *a: np.full(2, -5))
    with pytest.raises(decode.Impossible, match="fewer than none"):
        decode._async_rows(facts_of(t))


def test_an_sm_with_a_cta_on_it_longer_than_the_kernel_ran_is_impossible():
    """A warp that started before the window the SMs are measured against."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    t.warps["start"][0] = -1000.0
    with pytest.raises(decode.Impossible, match="longer than the kernel ran"):
        decode._sm_rows(facts_of(t))


def test_warps_missing_from_the_count_by_rate_source_is_impossible():
    """A fifth source of a rate, added without registering it among the four names."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    t.warps["rate_from"][0] = 7
    with pytest.raises(decode.Impossible, match="do not add up"):
        decode._rate_rows(facts_of(t))


def test_a_negative_number_of_lost_records_is_impossible():
    full = make({0: {**entries(1)[0]}, 1: {"records": [(110, A, 0), (130, A_, 0)], "end": 200}}, 2)
    t = decode.timeline_of(full, 2, PLAN)
    t.warps["lost"][1] = -3
    with pytest.raises(decode.Impossible, match="negative number of records"):
        decode._partial(facts_of(t))


def test_the_bound_helpers_say_the_numbers_they_measured():
    """Four of the bounds cannot be broken from outside the function that checks them:
    a phase's counts per warp and the warps per rate source are counted from the same
    array they are then checked against, and a weighted mean lies between the samples
    it averaged by arithmetic. For those, only the helpers can be shown firing."""
    with pytest.raises(decode.Impossible, match=r"over by 5, 1\.5x"):
        decode._at_most(15, 10, "a part outgrew its whole")
    with pytest.raises(decode.Impossible, match="under by 7"):
        decode._at_least(-7, 0, "a count went below none")
    with pytest.raises(decode.Impossible, match=r"3 instead of 4 \(off by -1\)"):
        decode._exactly(3, 4, "the parts do not add up")
    assert decode._at_most(10, 10, "equal is allowed") is None
    assert decode._at_most(10 * (1 + 1e-9), 10, "float noise is allowed") is None
    assert decode._at_least(0, 0, "equal is allowed") is None
    assert decode._exactly(4, 4, "equal is allowed") is None
    assert "where" in str(
        pytest.raises(decode.Impossible, decode._at_most, 2, 1, "what", "where").value
    )


def test_the_bound_helpers_keep_the_numbers_as_numbers_not_only_in_the_sentence():
    """What these bounds are worth is the derivation, and a sentence makes the next
    reader parse it back out of prose. `measured` keeps it: which bound, the two
    numbers, the difference, and the slack the comparison allowed -- which the
    sentence never says, so otherwise a reader cannot tell how far past the threshold
    the number was.

    No unit. The unit is known at the call site and not here: the eighteen call sites
    measure times, counts, hardware curve samples and in-flight depths, and a unit
    this function guessed would be wrong in some share of every failure report it
    writes. The sentence the call site passes names the quantity instead.
    """
    at_most = pytest.raises(decode.Impossible, decode._at_most, 15, 10, "x", "SM 3").value
    assert at_most.measured == {
        "bound": "at_most",
        "part": 15.0,
        "whole": 10.0,
        "over_by": 5.0,
        "times": 1.5,
        "where": "SM 3",
        "slack": decode._SLACK,
    }
    at_least = pytest.raises(decode.Impossible, decode._at_least, -7, 0, "x").value
    # no `where`: this call site gave none, so the key is absent rather than empty
    assert at_least.measured == {
        "bound": "at_least",
        "value": -7.0,
        "floor": 0.0,
        "under_by": 7.0,
        "slack": decode._SLACK,
    }
    exactly = pytest.raises(decode.Impossible, decode._exactly, 3, 4, "x").value
    # no slack: this one compares integers for equality, so there is no threshold
    assert exactly.measured == {"bound": "exactly", "got": 3, "want": 4, "off_by": -1}
    # and a whole of zero has no ratio to report, as the sentence already has it
    none = pytest.raises(decode.Impossible, decode._at_most, 1, 0, "x").value
    assert "times" not in none.measured


def test_a_number_that_is_not_finite_is_kept_as_a_word_because_json_would_drop_it():
    """[measured, pydantic 2.14.4] `model_dump_json` writes a non-finite float as
    `null`, and the file still parses: a reader sees `"part": null` and cannot tell it
    was `nan`. A word survives the round trip, and arithmetic on a word fails where
    someone does it, which is visible; `null` is not.
    """
    broken = pytest.raises(decode.Impossible, decode._at_most, float("nan"), 10, "x").value
    assert broken.measured["part"] == "nan" and broken.measured["whole"] == 10.0
    assert broken.measured["over_by"] == "nan"
    infinite = pytest.raises(decode.Impossible, decode._at_most, float("inf"), 10, "x").value
    assert infinite.measured["part"] == "inf"


def test_a_share_with_no_whole_to_divide_by_says_so_instead_of_zero():
    """A 0.0 read as "nothing of it was covered" when it meant "there is
    nothing to measure it against". `waiting_pct` already said None for "there was no
    waiting"; the rest of the summary now says it the same way."""
    assert decode._pct(0, 200) == 0.0  # really nothing covered
    assert decode._pct(0, 0) is None  # nothing to divide by
    assert decode._pct(50, 200) == 25.0
    # A group that ran and covered none of it: a real 0.0.
    busy = decode.summarize(decode.timeline_of(idle_beside_busy(), 2, PLAN), PLAN, PROBE, None)
    ran, idle = (g for g in sorted(busy["groups"], key=lambda g: g["warps"]))
    assert ran["warps"] == "0" and ran["covered_pct"] == 20.0  # region A: 40 of 200 ns
    assert idle["warps"] == "1" and idle["covered_pct"] == 0.0 and idle["waiting_pct"] is None
    # Nothing recorded at all: no whole to divide by, anywhere.
    nothing = decode.summarize(decode.timeline_of(make({}, 4), 2, PLAN), PLAN, PROBE, None)
    (none_of_it,) = nothing["groups"]
    assert none_of_it["covered_pct"] is None and none_of_it["waiting_pct"] is None
    assert nothing["sm"]["busy_pct"] is None


def test_a_phase_never_executed_has_no_whole_to_divide_by():
    """A region declared and never run: its share is None, not 0.0 -- the records check
    reports it as never executed, and the summary must not look like a measured zero."""
    only_a = make({0: {"records": [(110, A, 0), (130, A_, 0)], "end": 200}}, 2)
    rows = decode.summarize(decode.timeline_of(only_a, 2, PLAN), PLAN, PROBE, None)["phases"]
    never = next(r for r in rows if r["count"] == 0)
    assert never["total_pct"] is None and never["self_pct"] is None
    assert never["mean_us"] is None and never["ctas"] == 0


# The union is taken per warp by lifting each warp's ends above the warp before.
# These check both directions at once (neither too big nor too small).


def spans_of(rows):
    """[(warp, start, end), ...] -> the array `_union_length` takes."""
    span = np.zeros(len(rows), decode.SPAN)
    for i, (warp, start, end) in enumerate(rows):
        span[i] = (warp, start, end, 0, -1)
    return span


def union_by_hand(rows):
    """The same union with a plain loop: sort each warp by start, sweep once."""
    per_warp = {}
    for warp, start, end in rows:
        per_warp.setdefault(warp, []).append((start, end))
    total = 0.0
    for intervals in per_warp.values():
        reach = float("-inf")
        for start, end in sorted(intervals):
            if end > reach:
                total += end - max(start, reach)
                reach = end
    return total


def test_a_warp_whose_waiting_starts_before_zero_is_not_swallowed():
    """The precondition the old line had and nobody had written down. It lifted warps
    apart by max(end) + 1, which is wider than the data only when nothing starts
    before zero; here the second warp landed back on top of the first and its whole
    interval was counted as an overlap. Two intervals are enough to show it."""
    rows = [(0, 0.0, 1.0), (1, -10.0, -9.0)]
    assert union_by_hand(rows) == 2.0
    assert decode._union_length(spans_of(rows)) == 2.0


@pytest.mark.parametrize(
    "rows, want",
    [
        ([], 0.0),
        ([(0, 0.0, 5.0)], 5.0),
        ([(0, 0.0, 5.0), (0, 5.0, 9.0)], 9.0),  # abutting
        ([(0, 0.0, 9.0), (0, 2.0, 3.0)], 9.0),  # one inside another
        ([(0, 0.0, 5.0), (0, 3.0, 8.0)], 8.0),  # overlapping
        ([(0, 2.0, 2.0)], 0.0),  # zero length
        ([(0, 0.0, 1.0), (1, 0.0, 1.0)], 2.0),  # two warps at the same time
        ([(0, -5.0, -1.0)], 4.0),  # entirely before zero
        ([(0, -5.0, 5.0), (1, -9.0, -8.0)], 11.0),  # one spanning zero, one before it
        ([(7, 1e9, 1e9 + 3.0), (7, 1e9 + 1.0, 1e9 + 2.0)], 3.0),  # large, nested
    ],
)
def test_the_union_per_warp_on_cases_worked_out_by_hand(rows, want):
    assert decode._union_length(spans_of(rows)) == pytest.approx(want)


def test_the_union_is_bounded_from_both_sides_on_awkward_inputs():
    """The first round asked only whether it came out too big. The answer it missed was
    too small, so ask both: never longer than the intervals added up, never shorter
    than the longest one in any single warp, and equal to a plain-python sweep."""
    rng = np.random.default_rng(32)
    for trial in range(2_000):
        n = int(rng.integers(0, 40))
        shape = trial % 5
        if shape == 0:
            warps, lo = rng.integers(0, 4, n), rng.uniform(0, 100, n)
        elif shape == 1:
            warps, lo = np.arange(n), rng.uniform(0, 100, n)
        elif shape == 2:
            warps, lo = np.zeros(n, np.int64), rng.uniform(0, 30, n)
        elif shape == 3:
            warps, lo = rng.integers(-3, 3, n), rng.uniform(-50, 50, n)  # before zero
        else:
            warps, lo = rng.integers(0, 4, n), rng.uniform(0, 1e9, n)  # large
        width = rng.uniform(0, 40, n)
        rows = list(zip(warps.tolist(), lo.tolist(), (lo + width).tolist(), strict=True))
        span = spans_of(rows)
        got = decode._union_length(span)
        assert got == pytest.approx(union_by_hand(rows), rel=1e-12, abs=1e-9)
        apart = float(np.maximum(0.0, span["end"] - span["start"]).sum())
        assert got <= apart + 1e-6  # never longer than the parts
        assert got >= decode._longest_each(span) - 1e-6  # nor shorter than any one part


def test_the_floor_never_claims_more_than_the_union_itself():
    """`_longest_each` is only sound if it never exceeds the true union; otherwise the
    bound in `_group_rows` would fire on a right answer."""
    rng = np.random.default_rng(38)
    for _ in range(2_000):
        n = int(rng.integers(1, 40))
        warps = rng.integers(-3, 4, n)
        lo = rng.uniform(-50, 1e6, n)
        rows = list(
            zip(warps.tolist(), lo.tolist(), (lo + rng.uniform(0, 40, n)).tolist(), strict=True)
        )
        span = spans_of(rows)
        assert decode._longest_each(span) <= union_by_hand(rows) + 1e-6


def test_the_union_is_right_on_an_array_past_a_quarter_megabyte():
    """The wrong answers on the machine we do not test on all came from arrays over
    256 KiB of float64 (32,768 intervals); the group that came out right there was
    just under it. Keep one case on each side."""
    for intervals in (32_736, 32_768, 131_040):
        warps = 312
        base, extra = divmod(intervals, warps)
        counts = [base + 1] * extra + [base] * (warps - extra)
        span = np.zeros(intervals, decode.SPAN)
        span["segment"] = np.repeat(np.arange(warps) * 12, counts)
        span["start"] = np.concatenate([np.arange(c) * 2688.0 for c in counts])
        span["end"] = span["start"] + 106.0
        assert decode._union_length(span) == pytest.approx(intervals * 106.0)


def test_a_group_whose_waiting_is_shorter_than_one_of_its_waits_is_impossible(monkeypatch):
    """The floor, wired in: the only bound here that catches an answer that is too
    small. Every other one would let this through."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    monkeypatch.setattr(decode._statistics, "_union_length", lambda spans: 1.0)
    with pytest.raises(decode.Impossible, match="shorter than the longest single wait"):
        decode._group_rows(facts_of(t))


# Long runs of intervals in one warp, warps that end exactly where the next
# begins, one interval covering a whole run, and runs entirely before zero.


RUN = 16_384  # long enough that a single warp dominates the sort


def one_warp(n, step=10.0, length=6.0, at=0.0):
    return [(0, at + i * step, at + i * step + length) for i in range(n)]


@pytest.mark.parametrize(
    "label, rows",
    [
        ("a warp one short of a long run", one_warp(RUN - 1)),
        ("a warp exactly a long run", one_warp(RUN)),
        ("a warp one longer than a long run", one_warp(RUN + 1)),
        ("a warp two long runs", one_warp(2 * RUN)),
        ("a warp three long runs and a bit", one_warp(3 * RUN + 7)),
        (
            "a warp split by a cut, every interval overlapping the next",
            [(0, i * 3.0, i * 3.0 + 100.0) for i in range(2 * RUN)],
        ),
        (
            "one warp ends exactly at the cut and the next begins there",
            one_warp(RUN) + [(1, i * 10.0, i * 10.0 + 6.0) for i in range(RUN)],
        ),
        (
            "a warp overruns the cut by one, then another warp",
            one_warp(RUN + 1) + [(1, i * 10.0, i * 10.0 + 6.0) for i in range(50)],
        ),
        ("a warp split by a cut, entirely before zero", one_warp(RUN + 10, at=-1e7)),
        # this one caught a real bug: the carry has to reach every row of the split
        # warp on this side of the cut, not only the first one
        (
            "one interval covering everything, then a long run of small ones inside it",
            [(0, 0.0, 1e9)] + [(0, i * 100.0, i * 100.0 + 50.0) for i in range(2 * RUN)],
        ),
    ],
)
def test_the_union_is_exact_on_long_runs_and_run_boundaries(label, rows):
    span = spans_of(rows)
    before = span.copy()
    assert decode._union_length(span) == pytest.approx(union_by_hand(rows), rel=1e-12)
    # per warp, its longest interval, added up -- the floor
    per_warp = {}
    for warp, start, end in rows:
        per_warp.setdefault(warp, []).append(max(0.0, end - start))
    assert decode._longest_each(span) == pytest.approx(
        sum(max(v) for v in per_warp.values()), rel=1e-12
    )
    # and neither of them may touch what it was given: both operands of
    # `spans["end"] - spans["start"]` are field views into the caller's own array
    assert np.array_equal(span.view(np.uint8), before.view(np.uint8))


# 19,200 / 262,144 / 524,288 bytes for one float64 field. The middle one is exactly
# the size at which an operation was seen to write its result into an operand, so the
# test below straddles it instead of sitting far under it.
UNTOUCHED_SIZES = (2_400, 32_768, 65_536)


@pytest.mark.parametrize("intervals", UNTOUCHED_SIZES)
def test_neither_function_touches_the_array_it_was_given(intervals):
    """Neither function may modify the array it was handed, at any size.

    What it does NOT cover, because the first version of this docstring claimed it did:
    it opened by quoting `spans['end'] - spans['start']`, two field views of the
    caller's own array, as the thing at risk. That subtraction is not in either
    function. Both of them index first -- `spans['end'][order]` is advanced indexing,
    so it copies -- and the arithmetic afterwards runs on those copies. Field views are
    subtracted in `summarize`, `_group_rows`, `_phase_rows` and `_waits_of`, and the
    case for those is in the operand whitelist, not here. Quoting it here created the
    impression that this test guards that whole class; it guards neither more nor less
    than the sentence above.

    The sizes are 19,200, 262,144 and 524,288 bytes for one float64 field, and the
    assertion below says so in bytes rather than in intervals. The first draft of this
    test ran only at 2,400 intervals -- 19,200 bytes, thirteen times under the
    threshold -- while this docstring already claimed to guard against the write. A
    test written for a fault, run where that fault cannot occur, passes even on the
    machine that has it: it is a statement, not a check.
    """
    assert any(n * 8 >= 262_144 for n in UNTOUCHED_SIZES), "no case reaches the fault's size"
    warps = 312
    base, extra = divmod(intervals, warps)
    counts = [base + 1] * extra + [base] * (warps - extra)
    span = np.zeros(intervals, decode.SPAN)
    span["segment"] = np.repeat(np.arange(warps) * 12, counts)
    span["start"] = np.concatenate([np.arange(c) * 2688.0 for c in counts])
    span["end"] = span["start"] + 106.0
    assert span["end"].nbytes == intervals * 8
    before = span.copy()
    decode._union_length(span)
    assert np.array_equal(span.view(np.uint8), before.view(np.uint8))
    decode._longest_each(span)
    assert np.array_equal(span.view(np.uint8), before.view(np.uint8))


def test_the_union_reads_each_field_of_the_array_it_was_given_only_as_a_whole():
    """No chunking any more, so this pins what is left: the function sorts once and
    sweeps once, and the caller's array comes back byte for byte as it went in."""
    rows = [(0, 0.0, 10.0), (0, 5.0, 20.0), (1, -3.0, 4.0), (1, 100.0, 101.0)]
    span = spans_of(rows)
    before = span.copy()
    # warp 0: [0,20] -> 20. warp 1: [-3,4] and [100,101] -> 7 + 1.
    assert decode._union_length(span) == pytest.approx(20.0 + 7.0 + 1.0)
    # the floor: warp 0's longest is [5,20] = 15, warp 1's is [-3,4] = 7
    assert decode._longest_each(span) == pytest.approx(15.0 + 7.0)
    assert np.array_equal(span.view(np.uint8), before.view(np.uint8))


def test_the_union_keeps_the_array_it_still_needs_out_of_an_operator():
    """`np.add(last, lift)`, never `last + lift`, and only a source check can pin it.

    numpy's temporary-elision hook sits in the operator slots: `a + b` can write its
    result into `a` when `a` looks like a dead temporary, and on Python 3.14 a live
    NAMED array looks exactly like one (numpy issue #28681). `last` is named, it is
    the left operand there, and it is read again on the function's last line -- the
    shape that made this function return the correct union plus the sum of its own
    internal offsets while the run exited 0. A ufunc call does not go through that
    hook: `np.maximum(a, b)` measured clean at every dtype on both sides of the
    threshold while `a + b` did not.

    This has to be a source check, not a behavioural one, and that is the point: on
    a numpy that is not affected the two forms compute the same number, in the same
    time, from the same memory. No test that runs the function can tell them apart,
    so no test that runs the function can stop someone tidying `np.add(last, lift)`
    back into `last + lift`. This one can, and the docstring is why it exists --
    it is not redundant with the comment in the source.
    """
    # Comments and the docstring are stripped first: both of them say `last + lift`
    # in order to explain why it must not appear, and a guard that reads the prose
    # instead of the code fails on the explanation for the rule it enforces. (It
    # did, the first time this was written.)
    body = ast.parse(textwrap.dedent(inspect.getsource(decode._union_length))).body[0]
    code = "\n".join(
        line.split("#", 1)[0]
        for line in textwrap.dedent(inspect.getsource(decode._union_length)).splitlines()
    )
    code = code.replace(ast.get_docstring(body) or "", "")
    assert "np.add(last, lift)" in code
    assert "last + lift" not in code


def test_warps_without_any_region_are_named_no_phase_in_english():
    """Idle warps with no executed region must be grouped under `(no phase)`."""
    summary = decode.summarize(decode.timeline_of(idle_beside_busy(), 2, PLAN), PLAN, PROBE, None)
    names = {g["warps"]: g["name"] for g in summary["groups"]}
    assert names["1"] == "(no phase)"


def test_summarize_backfills_spill_flags_into_matching_phases():
    """Spill flags supplied to `summarize(..., flags=...)` are routed into each
    matching phase's `flags` list while leaving unrelated or unattributed flags out."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    flags = [
        {"level": "probe", "declaration": "probe.json:/regions/0", "probe": "region_begin"},
        {"level": "elsewhere", "declaration": "probe.json:/regions/0", "count": 2},
        {"level": "probe", "declaration": "/regions/1", "probe": "region_end"},
        {"level": "probe", "declaration": "probe.json:/async/0/wait/0", "probe": "wait_begin"},
        {"level": "elsewhere", "declaration": None, "count": 3},
        {"level": "elsewhere", "declaration": None, "phase": "wait_data", "count": 1},
    ]
    summary = decode.summarize(t, PLAN, PROBE, None, flags=flags)
    by_name = {phase["name"]: phase["flags"] for phase in summary["phases"]}
    assert len(by_name["load"]) == 2
    assert len(by_name["math"]) == 1
    assert len(by_name["wait_data"]) == 1
    # Backward compatibility: omitting `flags` leaves every phase's `flags` empty
    plain = decode.summarize(t, PLAN, PROBE, None)
    assert all(phase["flags"] == [] for phase in plain["phases"])


def test_in_flight_clamps_small_cross_warp_timer_quantization_jitter_and_keeps_severe_check():
    """A 32 ns quantized global timer can shift two warps' calibrated timestamps so a
    wait appears slightly before its paired issue (`in_flight == -1` within the
    quantization window). Clamp to 0 with a calibration note instead of crashing, while
    still raising `Impossible` on genuine severe disorder well outside that window."""
    # Producer warp 0 has t0 quantized +32 ns ahead of consumer warp 1.
    # Issue 0 occurs at decoded 1032 + 10*1 = 1042 ns; Issue 1 at 1032 + 40*1 = 1072 ns.
    # Consumer warp 1 runs wait 0 at decoded 1015..1020 ns (rank 0 -> so_far=0 -> 0)
    # and wait 1 at decoded 1030..1080 ns (rank 1 -> so_far=0 -> -1, only 12 ns before issue 0).
    jittered = make(
        {
            0: {
                "t0": 1032,
                "c0": 100,
                "rate": 1.0,
                "records": [(110, ISSUE, 0), (140, ISSUE, 1)],
                "end": 300,
            },
            1: {
                "t0": 1000,
                "c0": 100,
                "rate": 1.0,
                "records": [
                    (115, WAIT, 0),
                    (120, WAIT_, 0),
                    (130, WAIT, 1),
                    (180, WAIT_, 1),
                ],
                "end": 300,
            },
        }
    )
    summary = decode.summarize(decode.timeline_of(jittered, 2, PLAN), PLAN, PROBE, None)
    (consumer,) = summary["async"][0]["consumers"]
    assert consumer["in_flight"]["mean"] == 0.0
    assert consumer["in_flight"]["max"] == 0
    assert consumer["in_flight"]["clamped_waits"] == 1
    assert "quantization" in consumer["in_flight"]["calibration_note"]

    # Genuine severe disorder: issue 0 is 500 ns AFTER wait 1 (far beyond 64 ns jitter).
    severe = make(
        {
            0: {
                "t0": 1000,
                "c0": 100,
                "rate": 1.0,
                "records": [(630, ISSUE, 0), (700, ISSUE, 1)],
                "end": 900,
            },
            1: {
                "t0": 1000,
                "c0": 100,
                "rate": 1.0,
                "records": [
                    (115, WAIT, 0),
                    (120, WAIT_, 0),
                    (130, WAIT, 1),
                    (180, WAIT_, 1),
                ],
                "end": 900,
            },
        }
    )
    with pytest.raises(decode.Impossible, match="fewer than none"):
        decode.summarize(decode.timeline_of(severe, 2, PLAN), PLAN, PROBE, None)


@pytest.mark.parametrize("delta", [10, 100])
def test_in_flight_never_applies_cross_warp_jitter_to_same_warp_issues(delta):
    """Issues and waits on the same warp share one clock basis: even a 10 ns disorder
    inside one warp is never treated as cross-warp global timer jitter and must raise."""
    rows = [
        (110, WAIT, 0),
        (112, WAIT_, 0),
        (115, WAIT, 1),
        (117, WAIT_, 1),
        (115 + delta, ISSUE, 0),
        (125 + delta, ISSUE, 1),
    ]
    t = decode.timeline_of(make({0: {"records": rows, "end": 300, "rate": 1.0}}, 1), 1, PLAN)
    with pytest.raises(decode.Impossible, match="fewer than none"):
        decode.summarize(t, PLAN, PROBE, None)


def test_in_flight_cross_warp_jitter_boundary_at_quantization_window():
    """Exact cross-warp boundary: a 64 ns gap (2 x 32 ns global timer steps) between
    different warps clamps to 0 with a calibration note, while 65 ns raises."""
    for delta, should_clamp in ((64, True), (65, False)):
        buf = make(
            {
                0: {
                    "t0": 1000,
                    "c0": 100,
                    "rate": 1.0,
                    "records": [(130 + delta, ISSUE, 0), (140 + delta, ISSUE, 1)],
                    "end": 400,
                },
                1: {
                    "t0": 1000,
                    "c0": 100,
                    "rate": 1.0,
                    "records": [
                        (115, WAIT, 0),
                        (120, WAIT_, 0),
                        (130, WAIT, 1),
                        (135, WAIT_, 1),
                    ],
                    "end": 400,
                },
            },
            2,
        )
        t = decode.timeline_of(buf, 2, PLAN)
        if should_clamp:
            summary = decode.summarize(t, PLAN, PROBE, None)
            (consumer,) = summary["async"][0]["consumers"]
            assert consumer["in_flight"]["mean"] == 0.0
            assert consumer["in_flight"]["max"] == 0
            assert consumer["in_flight"]["clamped_waits"] == 1
            assert "was clamped to 0" in consumer["in_flight"]["calibration_note"]
        else:
            with pytest.raises(decode.Impossible, match="fewer than none"):
                decode.summarize(t, PLAN, PROBE, None)


def test_in_flight_mixed_cta_does_not_grant_cross_warp_slack_to_same_warp_issue():
    """When a CTA has issues on both another warp and the waiting warp itself, a
    same-warp issue 10 ns after the wait still receives zero jitter slack."""
    buf = make(
        {
            0: {"t0": 1000, "c0": 100, "rate": 1.0, "records": [(300, ISSUE, 0)], "end": 400},
            1: {
                "t0": 1000,
                "c0": 100,
                "rate": 1.0,
                "records": [
                    (110, WAIT, 0),
                    (112, WAIT_, 0),
                    (115, WAIT, 1),
                    (117, WAIT_, 1),
                    (125, ISSUE, 1),
                ],
                "end": 400,
            },
        },
        2,
    )
    with pytest.raises(decode.Impossible, match="fewer than none"):
        decode.summarize(decode.timeline_of(buf, 2, PLAN), PLAN, PROBE, None)


def test_groups_prefer_explicit_probe_warp_roles_over_region_roles():
    """Explicit `probe.warp_roles` takes precedence in `summary.json`'s `groups`
    (keeping group names aligned with Panel C), while unlabeled warps fall back
    to `Region.role` and then `warps X-Y` / `(no phase)`."""
    probe_with_roles = PROBE.model_copy(
        update={"warp_roles": {"0": "dispatch", "1": "compute_wg"}}
    )
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    summary = decode.summarize(tl, PLAN, probe_with_roles, None)
    by_warps = {g["warps"]: g["name"] for g in summary["groups"]}
    assert by_warps == {"0": "dispatch", "1": "compute_wg"}

    # Partial warp_roles: warp 0 explicit, warp 1 falls back to Region.role ("consumer")
    partial = PROBE.model_copy(update={"warp_roles": {"0": "dma_loader"}})
    summary2 = decode.summarize(decode.timeline_of(two_warps(), 2, PLAN), PLAN, partial, None)
    by_warps2 = {g["warps"]: g["name"] for g in summary2["groups"]}
    assert by_warps2 == {"0": "dma_loader", "1": "consumer"}


def test_groups_share_resolve_warp_roles_for_region_order_and_differentiated_fallback():
    """`decode._groups` shares `resolve_warp_roles` rules with `export`:
    - differentiated role-less warps resolve to primary region names (`load`, `math`);
    - multiple `Region.role` values preserve declaration order joined by `/` (`z/b`);
    - uniform role-less warps still fall back cleanly to `warps 0-1`."""
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    roleless = PROBE.model_copy(
        update={"regions": tuple(r.model_copy(update={"role": None}) for r in PROBE.regions)}
    )
    assert decode._groups(tl, roleless) == {0: "load", 1: "math"}

    multi_role = PROBE.model_copy(
        update={
            "regions": tuple(
                r.model_copy(update={"role": role})
                for r, role in zip(PROBE.regions, ("a", "z", "b"), strict=True)
            )
        }
    )
    assert decode._groups(tl, multi_role) == {0: "a", 1: "z/b"}

    uniform_tl = decode.timeline_of(
        make(
            {
                0: {"records": [(110, A, 0), (130, A_, 0)], "end": 200},
                1: {"records": [(110, A, 0), (130, A_, 0)], "end": 200},
            },
            2,
        ),
        2,
        PLAN,
    )
    assert decode._groups(uniform_tl, roleless) == {0: "warps 0-1", 1: "warps 0-1"}


def test_groups_separate_async_issuer_and_wait_only_warps_from_unobserved_and_missing():
    """Warps without regions that emit async issues or async waits keep their own groups
    (matching Panel C and Perfetto tracks), separated from anchored unobserved warps
    `(no phase)` and unanchored `missing` warps, while explicit `probe.warp_roles` wins."""
    segs = {
        0: {"records": [(120, ISSUE, 0)], "end": 200},
        1: {"records": [(130, WAIT, 0), (150, WAIT_, 0)], "end": 200},
        2: {"records": [], "end": 200},
        # segment 3 omitted -> warp 3 has no anchor at all ("missing")
    }
    tl = decode.timeline_of(make(segs, 4), 4, PLAN)
    summary = decode.summarize(tl, PLAN, PROBE, None)
    assert [(g["name"], g["warps"]) for g in summary["groups"]] == [
        ("tile (warps 0)", "0"),
        ("tile (warps 1)", "1"),
        ("(no phase)", "2"),
        ("missing", "3"),
    ]

    # Explicit warp_roles overrides issuer and unobserved warps; wait-only warp 1 stays "tile".
    override = PROBE.model_copy(update={"warp_roles": {"0": "dma_producer", "2": "reserved"}})
    summary2 = decode.summarize(tl, PLAN, override, None)
    assert [(g["name"], g["warps"]) for g in summary2["groups"]] == [
        ("dma_producer", "0"),
        ("tile", "1"),
        ("reserved", "2"),
        ("missing", "3"),
    ]


# --- Phase denominators, async depth disambiguation, short-kernel alignment, diagnostic_quality ---


def test_phase_denominators_and_active_path_fraction_explain_two_cta_and_writeback():
    """Phases expose inclusive_ns, exclusive_ns, denominator_ns, denominator_scope,
    executing_ctas, total_ctas, executing_warps, and active_path_fraction."""
    # 1. Two-CTA cluster: CTA 0 (Leader) runs math on W01; CTA 1 (Follower) skips math completely.
    probe_cat = PROBE.model_copy(
        update={
            "regions": (
                PROBE.regions[0].model_copy(update={"category": "memory"}),
                PROBE.regions[1].model_copy(update={"category": "compute"}),
                PROBE.regions[2].model_copy(update={"category": "wait"}),
            )
        }
    )
    segs = {
        0: {"t0": 1000, "c0": 0, "rate": 1.0, "records": [(100, A, 0), (500, A_, 0)], "end": 1000},
        1: {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "records": [(100, B, 0), (200, C, 0), (400, C_, 0), (900, B_, 0)],
            "end": 1000,
        },
        2: {"t0": 1000, "c0": 0, "rate": 1.0, "records": [(100, A, 0), (500, A_, 0)], "end": 1000},
        3: {"t0": 1000, "c0": 0, "rate": 1.0, "records": [], "end": 1000},
    }
    s = decode.summarize(decode.timeline_of(make(segs, 4), 2, PLAN), PLAN, probe_cat, None)
    by_name = {p["name"]: p for p in s["phases"]}

    load = by_name["load"]
    assert load["category"] == "memory"
    assert load["inclusive_ns"] == 800.0 and load["exclusive_ns"] == 800.0
    assert load["denominator_ns"] == 2000.0
    assert "2 recorded warp segments" in load["denominator_scope"]
    assert (load["executing_ctas"], load["total_ctas"], load["executing_warps"]) == (2, 2, 2)
    assert load["active_path_fraction"] == 1.0

    math_p = by_name["math"]
    assert math_p["category"] == "compute"
    assert math_p["inclusive_ns"] == 800.0 and math_p["exclusive_ns"] == 600.0
    assert math_p["denominator_ns"] == 2000.0  # W01 across BOTH CTAs
    assert math_p["total_pct"] == 40.0 and math_p["self_pct"] == 30.0
    assert (math_p["executing_ctas"], math_p["total_ctas"], math_p["executing_warps"]) == (1, 2, 1)
    assert math_p["active_path_fraction"] == 0.5  # only 1 of 2 W01 segments ran it

    # 2. 16-warp CTA where only W00 does real writeback (12 us) and W01-W15 hit 150 ns empty branch.
    wb_segs = {}
    for w in range(16):
        dur = 12_000 if w == 0 else 150
        wb_segs[w] = {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "records": [(1_000, A, 0), (1_000 + dur, A_, 0)],
            "end": 20_000,
        }
    s_wb = decode.summarize(decode.timeline_of(make(wb_segs, 16), 16, PLAN), PLAN, PROBE, None)
    wb = s_wb["phases"][0]
    assert (wb["executing_ctas"], wb["total_ctas"], wb["executing_warps"]) == (1, 1, 16)
    assert wb["active_path_fraction"] == 0.0625  # 1/16 effective warps


def test_async_depth_disambiguates_wait_begin_vs_active_vs_full_window():
    """Explains why mean_in_flight_at_wait_begin can be 0.0 while mean_depth_while_active is 1.0
    (wait begins before issue arrives and ends after), and verifies overlapping depth > 1.0."""
    # Consumer begins waiting at t=10 before producer issues at t=100; wait ends at t=110.
    buf = make(
        {
            0: {"t0": 1000, "c0": 0, "rate": 1.0, "records": [(100, ISSUE, 0)], "end": 1000},
            1: {
                "t0": 1000,
                "c0": 0,
                "rate": 1.0,
                "records": [(10, WAIT, 0), (110, WAIT_, 0)],
                "end": 1000,
            },
        },
        2,
    )
    s = decode.summarize(decode.timeline_of(buf, 2, PLAN), PLAN, PROBE, None)
    inf = s["async"][0]["consumers"][0]["in_flight"]
    assert inf["mean"] == 0.0
    assert inf["mean_in_flight_at_wait_begin"] == 0.0
    assert inf["mean_depth_while_active"] == 1.0
    assert inf["mean_depth_over_full_window"] == 0.01  # 10 ns / 1000 ns
    assert "hardware completion" in inf["depth_note"]


def test_align_hardware_short_kernel_joint_tolerance_and_diagnostics():
    """Short kernels with 1% < rel_err <= 3% within max(1.5*sample_period, 5000ns) keep curves
    with alignment_confidence='low'; long kernels exceeding abs_tol or any kernel >3% reject."""
    # 1. Short kernel: 120 us collector vs 122 us recorded (+2000 ns, 1.667%), 10 us period.
    tl_short = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 1000,
                    "c0": 0,
                    "rate": 1.0,
                    "records": [(100, A, 0), (500, A_, 0)],
                    "end": 122_000,
                },
            },
            1,
        ),
        1,
        PLAN,
    )
    samples_10us = np.zeros(13, HW)
    samples_10us["time"] = np.arange(13) * 10_000  # 10 us sample period -> abs_tol = 15 us
    samples_10us["tensor_active_pct"] = 70.0
    samples_10us["sm_active_pct"] = 90.0

    aligned_low, blk_low = decode.align_hardware(tl_short, (0, 120_000), samples_10us, "hw")
    assert aligned_low is not None and blk_low["available"] is True
    assert blk_low["alignment_confidence"] == "low"
    assert blk_low["window_duration_mismatch_pct"] == blk_low["alignment_error_pct"] == 1.667
    assert blk_low["duration_delta_ns"] == 2000.0  # signed: recorded - collector
    assert blk_low["sample_period_ns"] == 10_000.0
    assert "short-kernel sampling tolerance" in blk_low["alignment_note"]

    # Signed delta is negative when recorded span is shorter than collector window.
    aligned_neg, blk_neg = decode.align_hardware(tl_short, (0, 124_000), samples_10us, "hw")
    assert aligned_neg is not None and blk_neg["alignment_confidence"] == "low"
    assert blk_neg["duration_delta_ns"] == -2000.0

    # 2. High-confidence alignment (<= 1.0%) gets alignment_confidence='ok' with no alignment_note.
    aligned_ok, blk_ok = decode.align_hardware(tl_short, (0, 122_000), samples_10us, "hw")
    assert aligned_ok is not None and blk_ok["alignment_confidence"] == "ok"
    assert "alignment_note" not in blk_ok and blk_ok["duration_delta_ns"] == 0.0

    # 3. Long kernel (2 ms) with 2.0% mismatch (40 us > 15 us abs_tol) is REJECTED.
    tl_long = decode.timeline_of(
        make({0: {"t0": 1000, "c0": 0, "rate": 1.0, "records": [], "end": 2_040_000}}, 1), 1, PLAN
    )
    samples_long = np.zeros(5, HW)
    samples_long["time"] = np.arange(5) * 10_000
    samples_long["tensor_active_pct"] = 70.0
    aligned_rej, blk_rej = decode.align_hardware(tl_long, (0, 2_000_000), samples_long, "hw")
    assert aligned_rej is None and blk_rej["available"] is False
    assert blk_rej["alignment_confidence"] == "rejected"
    assert blk_rej["window_duration_mismatch_pct"] == 2.0
    assert blk_rej["duration_delta_ns"] == 40_000.0
    assert "not placed" in blk_rej["why"]

    # 4. Relative error > 3.0% is ALWAYS rejected even when absolute error is small (e.g. 2 us).
    tl_tiny = decode.timeline_of(
        make({0: {"t0": 1000, "c0": 0, "rate": 1.0, "records": [], "end": 52_000}}, 1), 1, PLAN
    )
    aligned_over3, blk_over3 = decode.align_hardware(tl_tiny, (0, 50_000), samples_10us, "hw")
    assert aligned_over3 is None and blk_over3["available"] is False
    assert blk_over3["alignment_confidence"] == "rejected"
    assert blk_over3["window_duration_mismatch_pct"] == 4.0 and "not placed" in blk_over3["why"]


def test_diagnostic_quality_grades_shell_and_unobserved_patterns_f_or_c_and_fine_grained_a():
    """Multi-dimensional diagnostic_quality evaluates 6 signals beyond event density:
    - Outer-shell profile with unobserved warps and no wait probes -> F
    - Coarse 1 ev/warp shell with 50% cluster follower empty branch -> F
    - Sparse high-density shell with 14/16 warps unobserved -> F (not fooled by event density!)
    - Redundant parent-child + single-phase monopoly -> C/F with both signals
    - Explicit 'idle' warp is NOT penalized as unobserved
    - Genuine fine-grained multi-stage inner-loop profile with wait/async -> A
    """
    no_wait_probe = ProbeSpec.model_validate(
        {
            "kernel": "k",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "shell_a", "file": "k.cu", "lines": [10, 12], "role": "wg0"},
                {"name": "shell_b", "file": "k.cu", "lines": [20, 30], "role": "wg1"},
                {"name": "inner_b", "file": "k.cu", "lines": [22, 24], "role": "wg1"},
            ],
        }
    )

    # 1. Outer-shell with unobserved warps: W0-W4 run 1 outer shell (0.625 ev/warp), W5-W7 unprobed.
    unobs_shell_segs = {}
    for w in range(8):
        if w < 4:
            recs = [(1_000, A, 0), (99_000, A_, 0)]
        elif w == 4:
            recs = [(1_000, B, 0), (99_000, B_, 0)]
        else:
            recs = []
        unobs_shell_segs[w] = {"t0": 1000, "c0": 0, "rate": 1.0, "end": 100_000, "records": recs}
    dq_unobs_shell = decode.summarize(
        decode.timeline_of(make(unobs_shell_segs, 8), 8, PLAN), PLAN, no_wait_probe, None
    )["diagnostic_quality"]
    assert dq_unobs_shell["grade"] == "F"
    assert dq_unobs_shell["unobserved_warps"] == [5, 6, 7]
    assert {"low_granularity_shell", "unobserved_warps", "missing_wait_probes"} <= set(
        dq_unobs_shell["warnings"]
    )

    # 2. Cluster follower empty branch: 1 ev/warp outer shell + 50% near-zero follower CTAs.
    follower_segs = {}
    for cta in range(4):
        is_leader = cta % 2 == 0
        dur = 95_000 if is_leader else 150
        follower_segs[cta] = {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "end": 100_000,
            "records": [(1_000, A, 0), (1_000 + dur, A_, 0)],
        }
    dq_follower = decode.summarize(
        decode.timeline_of(make(follower_segs, 4), 1, PLAN), PLAN, no_wait_probe, None
    )["diagnostic_quality"]
    assert dq_follower["grade"] == "F"
    assert {"low_granularity_shell", "empty_branch_candidate"} <= set(dq_follower["warnings"])

    # 3. Sparse shell with most warps unobserved: W0-W1 emit 160 events each, 14/16 unprobed -> F.
    sparse_segs = {}
    for w in range(16):
        if w < 2:
            recs = []
            for i in range(160):
                t0 = 1_000 + i * 500
                recs.extend([(t0, A, 0), (t0 + 200, A_, 0)])
        else:
            recs = []
        sparse_segs[w] = {"t0": 1000, "c0": 0, "rate": 1.0, "end": 100_000, "records": recs}
    dq_sparse = decode.summarize(
        decode.timeline_of(make(sparse_segs, 16, size_log2=9), 16, PLAN), PLAN, no_wait_probe, None
    )["diagnostic_quality"]
    assert dq_sparse["events_per_warp"] == 20.0  # high overall density, yet grade MUST be F!
    assert dq_sparse["grade"] == "F"
    assert dq_sparse["unobserved_warps"] == list(range(2, 16))
    assert "unobserved_warps" in dq_sparse["warnings"]

    # 4. Redundant parent-child (parent self/total = 0.5% < 2%, child = 99.5%) + leaf monopoly 98%.
    red_segs = {
        0: {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "end": 100_000,
            "records": [
                (1_000, B, 0),
                (1_250, C, 0),
                (99_250, C_, 0),
                (99_500, B_, 0),
            ],
        }
    }
    dq_red = decode.summarize(
        decode.timeline_of(make(red_segs, 1), 1, PLAN), PLAN, no_wait_probe, None
    )["diagnostic_quality"]
    assert dq_red["grade"] in ("C", "F")
    assert {"parent_child_redundant", "single_phase_monopoly"} <= set(dq_red["warnings"])

    # 5. Fine-grained inner-loop multi-stage profile with wait & async + explicit idle warp -> A!
    fine_probe = PROBE.model_copy(update={"warp_roles": {"2": "idle"}})
    recs_w0, recs_w1 = [], []
    for it in range(10):
        base = 1_000 + it * 10_000
        recs_w0.extend([(base, A, 0), (base + 2_000, ISSUE, it % 2), (base + 4_000, A_, 0)])
        recs_w1.extend(
            [
                (base + 1_000, B, 0),
                (base + 2_500, C, 0),
                (base + 2_600, WAIT, it % 2),
                (base + 4_500, WAIT_, it % 2),
                (base + 5_000, C_, 0),
                (base + 8_000, B_, 0),
            ]
        )
    fine_segs = {
        0: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 110_000, "records": recs_w0},
        1: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 110_000, "records": recs_w1},
        2: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 110_000, "records": []},  # explicit idle
    }
    dq_fine = decode.summarize(
        decode.timeline_of(make(fine_segs, 3, size_log2=8), 3, PLAN), PLAN, fine_probe, None
    )["diagnostic_quality"]
    assert dq_fine["grade"] == "A"
    assert dq_fine["unobserved_warps"] == []
    assert dq_fine["warnings"] == []
    assert dq_fine["per_role"]["producer"]["grade"] == "A"
    assert dq_fine["per_role"]["producer"]["has_wait_probes"] is False
    assert dq_fine["per_role"]["consumer"]["has_wait_probes"] is True
    assert dq_fine["per_role"]["idle"]["unobserved"] is False

    # 6. Single-warp writeback: 15/16 warps (93.75%) execute an empty branch.
    wb_segs = {}
    for w in range(16):
        wb_dur = 12_000 if w == 0 else 150
        wb_segs[w] = {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "end": 40_000,
            "records": [
                (1_000, B, 0),
                (5_000, C, 0),
                (7_000, C_, 0),
                (15_000, B_, 0),
                (20_000, A, 0),
                (20_000 + wb_dur, A_, 0),
            ],
        }
    dq_wb = decode.summarize(
        decode.timeline_of(make(wb_segs, 16), 16, PLAN), PLAN, PROBE, None
    )["diagnostic_quality"]
    assert "empty_branch_candidate" in dq_wb["warnings"]
    empty_sig = next(s for s in dq_wb["signals"] if s["kind"] == "empty_branch_candidate")
    assert empty_sig["severity"] == "critical"
    assert empty_sig["measured"]["phases"][0]["empty_fraction"] == 0.9375


def test_diagnostic_quality_async_issue_only_warp_does_not_claim_wait_probes():
    """Bug 1 & Bug 2 regression: a producer warp with only async issues has
    has_wait_probes=False, a wait-only warp has has_wait_probes=True and its own group,
    and an anchored unprobed warp stays isolated as unobserved."""
    recs_issue = [(1_000 + i * 2_000, ISSUE, i % 2) for i in range(6)]
    recs_wait = []
    for i in range(6):
        t0 = 1_500 + i * 2_000
        recs_wait.extend([(t0, WAIT, i % 2), (t0 + 400, WAIT_, i % 2)])
    segs = {
        0: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 20_000, "records": recs_issue},
        1: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 20_000, "records": recs_wait},
        2: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 20_000, "records": []},
    }
    dq = decode.summarize(decode.timeline_of(make(segs, 3), 3, PLAN), PLAN, PROBE, None)[
        "diagnostic_quality"
    ]
    assert dq["per_role"]["tile (warps 0)"]["has_wait_probes"] is False
    assert dq["per_role"]["tile (warps 1)"]["has_wait_probes"] is True
    assert dq["per_role"]["(no phase)"]["unobserved"] is True
    assert dq["per_role"]["(no phase)"]["grade"] == "F"
    assert dq["unobserved_warps"] == [2]
    assert "missing_wait_probes" not in dq["warnings"]


def test_align_hardware_marks_all_nan_and_empty_skewed_windows_not_collected():
    """Window finite-value check runs before alignment rejection: all-NaN curves inside an
    aligned window and empty windows with duration skew both report not_collected=True."""
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    last = int(tl.warps["end"].max())

    # 1. Zero alignment skew, samples fall in window, but all curve values are NaN -> not_collected
    nan_samples = np.zeros(4, HW)
    nan_samples["time"] = [0, last // 3, 2 * last // 3, last]
    nan_samples["tensor_active_pct"] = np.nan
    nan_samples["sm_active_pct"] = np.nan
    aligned_nan, blk_nan = decode.align_hardware(tl, (0, last), nan_samples, "hw")
    assert aligned_nan is None and blk_nan["available"] is False
    assert blk_nan["not_collected"] is True and blk_nan["samples_in_window"] == 4

    # 2. Empty window (0 samples inside) + 5% skew -> not_collected (not pure alignment rejection)
    outside = np.zeros(3, HW)
    outside["time"] = [last + 500, last + 600, last + 700]
    outside["tensor_active_pct"] = 42.0
    aligned_out, blk_out = decode.align_hardware(tl, (0, int(last * 1.05)), outside, "hw")
    assert aligned_out is None and blk_out["available"] is False
    assert blk_out["not_collected"] is True and blk_out["samples_in_window"] == 0


def test_align_hardware_clips_right_edge_to_software_span_with_short_kernel_fallback():
    """Samples in `(sw_span, span]` are excluded so summary stats match the overview figure
    sample-for-sample, while ultra-short kernels still fall back to `span` if the intersection
    has no sample."""
    from weaveprof.engine.export import figure

    # 1. Collector span=641_300 ns, recorded sw_span=639_500 ns, spillover spike at 640_200 ns.
    sw_span, hw_span = 639_500, 641_300
    tl = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 1_000,
                    "c0": 0,
                    "rate": 1.0,
                    "end": sw_span,
                    "records": [(1_000, A, 0), (10_000, A_, 0)],
                }
            },
            1,
        ),
        1,
        PLAN,
    )
    in_times = np.arange(1, 64, dtype=np.int64) * 10_000  # 63 samples in [10_000, 630_000]
    samples = np.zeros(len(in_times) + 1, HW)
    samples["time"][:-1] = in_times
    samples["time"][-1] = 640_200  # trailing post-kernel spillover sample in (sw_span, hw_span]
    samples["tensor_active_pct"][:-1] = 20.0
    samples["tensor_active_pct"][29] = 40.0
    samples["tensor_active_pct"][-1] = 63.0  # spike from adjacent launch
    samples["sm_active_pct"] = 50.0

    aligned, blk = decode.align_hardware(tl, (0, hw_span), samples, "hw")
    assert aligned is not None and blk["available"] is True
    assert blk["samples_in_window"] == len(aligned) == 63
    assert int(aligned["time"].max()) <= sw_span
    expected_mean = round(float(samples["tensor_active_pct"][:-1].mean()), 1)
    assert blk["curves"]["tensor_active_pct"] == {"mean": expected_mean, "peak": 40.0}

    # Overview figure curve preparation agrees sample-for-sample with summary.json.
    (tensor_curve,) = [
        c
        for c in figure._prepare_hardware_curves(aligned, span=(0.0, sw_span / 1e3))
        if c.name == "tensor_active_pct"
    ]
    assert tensor_curve.sample_count == blk["samples_in_window"] == 63
    assert round(tensor_curve.peak, 1) == blk["curves"]["tensor_active_pct"]["peak"] == 40.0
    assert round(tensor_curve.mean, 1) == blk["curves"]["tensor_active_pct"]["mean"]

    # 2. Ultra-short kernel fallback: intersection [0, 11_800] is empty, sole sample at 11_900.
    tl_short = decode.timeline_of(
        make(
            {
                0: {
                    "t0": 1_000,
                    "c0": 0,
                    "rate": 1.0,
                    "end": 11_800,
                    "records": [(1_000, A, 0), (5_000, A_, 0)],
                }
            },
            1,
        ),
        1,
        PLAN,
    )
    sole = np.zeros(1, HW)
    sole["time"] = [11_900]
    sole["tensor_active_pct"] = [55.0]
    sole["sm_active_pct"] = [60.0]
    aligned_fb, blk_fb = decode.align_hardware(tl_short, (0, 12_000), sole, "hw")
    assert aligned_fb is not None and blk_fb["available"] is True
    assert blk_fb["samples_in_window"] == 1
    assert blk_fb["curves"]["tensor_active_pct"] == {"mean": 55.0, "peak": 55.0}


def test_curve_stats_filters_non_finite_values():
    """`_curve_stats` ignores +/-inf and NaN so mixed curves stay JSON-safe and match figure.py."""
    assert decode._curve_stats(np.array([20.0, 40.0, np.inf])) == {"mean": 30.0, "peak": 40.0}
    assert decode._curve_stats(np.array([20.0, np.nan, 40.0, -np.inf, np.inf])) == {
        "mean": 30.0,
        "peak": 40.0,
    }
    assert decode._curve_stats(np.array([np.inf, -np.inf])) is None
    assert decode._curve_stats(np.array([np.nan, np.inf])) is None
    assert decode._curve_stats(np.array([], dtype=np.float64)) is None


def test_unreliable_unprobed_warp_classified_as_missing_consistently_across_export_and_decode():
    """Unreliable-anchor unprobed warps map to 'missing' in export, summary groups, and
    diagnostic_quality (never mixed as missing vs (no phase) vs unobserved)."""
    from weaveprof.engine import export

    segs = {
        0: {"t0": 1000, "c0": 0, "rate": 2.0, "end": 200, "records": [(110, A, 0), (150, A_, 0)]},
        1: {"t0": 1000, "c0": 0, "closed": False, "records": []},  # unreliable rate -> missing
        2: {"t0": 1000, "c0": 0, "rate": 2.0, "end": 200, "records": []},  # reliable -> unobserved
        # segment 3 omitted -> unanchored missing
    }
    tl = decode.timeline_of(make(segs, 4), 4, PLAN)
    assert export.warp_roles_of(tl, PROBE) == {
        0: "producer",
        1: "missing",
        2: "unobserved",
        3: "missing",
    }
    assert export.warp_roles_by_cta(tl, PROBE) == {
        0: {0: "producer", 1: "missing", 2: "unobserved", 3: "missing"}
    }
    assert decode._groups(tl, PROBE) == {
        0: "producer",
        1: "missing",
        2: "(no phase)",
        3: "missing",
    }
    dq = decode.summarize(tl, PLAN, PROBE, None)["diagnostic_quality"]
    assert dq["missing_warps"] == [1]
    assert dq["unobserved_warps"] == [2]
    assert dq["per_role"]["missing"]["unobserved"] is False
    assert "missing_warps" in dq["per_role"]["missing"]["warnings"]
    assert dq["per_role"]["(no phase)"]["unobserved"] is True
    assert "unobserved_warps" in dq["per_role"]["(no phase)"]["warnings"]


def test_diagnostic_quality_per_role_self_pct_nested_union_and_wrong_slot_depth():
    """Regression tests for three decode edge cases:
    1. Per-role dominant_self_pct slices each role's own lanes (98% vs 2%, not 50%/50%);
    2. Multi-level redundant nesting takes the phase-event union (event_share <= 1.0);
    3. Wrong-slot async waits return None for reconstructed depth instead of misleading values.
    """
    # 1. Shared phase A runs 98% on role_a (warp 0) and 2% on role_b (warp 1).
    shared_probe = PROBE.model_copy(update={"warp_roles": {"0": "role_a", "1": "role_b"}})
    segs_roles = {
        0: {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "end": 100_000,
            "records": [(1_000, A, 0), (99_000, A_, 0)],
        },
        1: {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "end": 100_000,
            "records": [(1_000, A, 0), (3_000, A_, 0)],
        },
    }
    dq_roles = decode.summarize(
        decode.timeline_of(make(segs_roles, 2), 2, PLAN), PLAN, shared_probe, None
    )["diagnostic_quality"]
    assert dq_roles["per_role"]["role_a"]["dominant_self_pct"] == 98.0
    assert "single_phase_monopoly" in dq_roles["per_role"]["role_a"]["warnings"]
    assert dq_roles["per_role"]["role_b"]["dominant_self_pct"] == 2.0
    assert "single_phase_monopoly" not in dq_roles["per_role"]["role_b"]["warnings"]

    # 2. Three-level nesting (A -> B -> C, 1 event each): event_share MUST equal 1.0 (not 1.3333).
    segs_nest = {
        0: {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "end": 100_000,
            "records": [
                (1_000, A, 0),
                (1_100, B, 0),
                (1_200, C, 0),
                (99_200, C_, 0),
                (99_300, B_, 0),
                (99_400, A_, 0),
            ],
        }
    }
    dq_nest = decode.summarize(
        decode.timeline_of(make(segs_nest, 1), 1, PLAN), PLAN, PROBE, None
    )["diagnostic_quality"]
    red_sig = next(s for s in dq_nest["signals"] if s["kind"] == "parent_child_redundant")
    assert len(red_sig["measured"]["pairs"]) == 2
    assert red_sig["measured"]["event_share"] == 1.0

    # 3. Wrong-slot pairing: producer issues slots 0 and 1; consumer waits twice on slot 0 only.
    segs_slot = {
        0: {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "end": 1_000,
            "records": [(100, ISSUE, 0), (110, ISSUE, 1)],
        },
        1: {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "end": 1_000,
            "records": [(200, WAIT, 0), (220, WAIT_, 0), (300, WAIT, 0), (320, WAIT_, 0)],
        },
    }
    s_slot = decode.summarize(decode.timeline_of(make(segs_slot, 2), 2, PLAN), PLAN, PROBE, None)
    inf_slot = s_slot["async"][0]["consumers"][0]["in_flight"]
    assert inf_slot is not None
    assert inf_slot["mean_depth_while_active"] is None
    assert inf_slot["mean_depth_over_full_window"] is None
    assert "depth_note" not in inf_slot


def test_per_warp_multi_issuer_async_in_flight_depth():
    """Per-CTA warp-local async pairing: unequal warp lengths, mixed local+shared CTAs,
    crossed-slot rejection, and same-warp issue-inside-wait causal rejection."""
    # 1. Unequal per-warp private queues (W0: 3 ops, W1: 2 ops) -> both pair 1:1 locally
    segs_uneq = {
        0: {
            "t0": 1000, "c0": 0, "rate": 1.0, "end": 1_000,
            "records": [
                (100, ISSUE, 0), (200, ISSUE, 0), (250, WAIT, 0), (350, WAIT_, 0),
                (400, ISSUE, 0), (450, WAIT, 0), (550, WAIT_, 0),
                (650, WAIT, 0), (750, WAIT_, 0),
            ],
        },
        1: {
            "t0": 1000, "c0": 0, "rate": 1.0, "end": 1_000,
            "records": [
                (110, ISSUE, 0), (210, ISSUE, 0), (260, WAIT, 0), (360, WAIT_, 0),
                (460, WAIT, 0), (560, WAIT_, 0),
            ],
        },
    }
    s_u = decode.summarize(decode.timeline_of(make(segs_uneq, 2), 2, PLAN), PLAN, PROBE, None)
    cons_u = s_u["async"][0]["consumers"][0]
    assert cons_u["waits"] == 5 and cons_u["unpaired"] == 0
    assert cons_u["in_flight"] is not None and cons_u["in_flight"]["max"] == 2
    assert cons_u["in_flight"]["mean_depth_while_active"] > 1.0

    # 2. Mixed CTA A (warp-local: W0 & W1 self-issue+wait) + CTA B (shared: W0 issue -> W1 wait)
    segs_mix = {
        0: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 1_000,
            "records": [(100, ISSUE, 0), (150, WAIT, 0), (250, WAIT_, 0)]},
        1: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 1_000,
            "records": [(110, ISSUE, 0), (160, WAIT, 0), (260, WAIT_, 0)]},
        2: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 1_000,
            "records": [(100, ISSUE, 0)]},
        3: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 1_000,
            "records": [(150, WAIT, 0), (250, WAIT_, 0)]},
    }
    s_m = decode.summarize(decode.timeline_of(make(segs_mix, 4), 2, PLAN), PLAN, PROBE, None)
    assert all(
        c["in_flight"] is not None and c["in_flight"]["max"] == 1 and c["unpaired"] == 0
        for c in s_m["async"][0]["consumers"]
    )

    # 3. Equal totals with crossed slots (W0 issue 0 / wait 1; W1 issue 1 / wait 0) -> rejected
    segs_xslot = {
        0: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 1_000,
            "records": [(100, ISSUE, 0), (200, WAIT, 1), (300, WAIT_, 1)]},
        1: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 1_000,
            "records": [(100, ISSUE, 1), (200, WAIT, 0), (300, WAIT_, 0)]},
    }
    s_x = decode.summarize(decode.timeline_of(make(segs_xslot, 2), 2, PLAN), PLAN, PROBE, None)
    assert all(c["in_flight"] is None for c in s_x["async"][0]["consumers"])

    # 4. Same-warp issue inside [wait_start, wait_end] (100 < 150 < 200) -> causal rejection
    for segs_c in (
        {
            0: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 1_000,
                "records": [(100, WAIT, 0), (150, ISSUE, 0), (200, WAIT_, 0)]},
            1: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 1_000,
                "records": [(100, ISSUE, 0), (150, WAIT, 0), (200, WAIT_, 0)]},
        },
        {
            0: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 1_000,
                "records": [(100, WAIT, 0), (150, ISSUE, 0), (200, WAIT_, 0)]},
        },
        # Compound slot-mismatch + same-warp causal violation: must NOT bypass via early return
        {
            0: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 1_000,
                "records": [
                    (50, ISSUE, 1), (100, WAIT, 0), (150, ISSUE, 0),
                    (200, WAIT_, 0), (250, WAIT, 0), (300, WAIT_, 0),
                ]},
        },
        # Cross-warp causal violation beyond 64 ns jitter: W0 issues 100 & 8000, W1 waits end <=600
        {
            0: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 10_000,
                "records": [(100, ISSUE, 0), (8000, ISSUE, 0)]},
            1: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 10_000,
                "records": [(200, WAIT, 0), (300, WAIT_, 0), (500, WAIT, 0), (600, WAIT_, 0)]},
        },
    ):
        wpc_c = len(segs_c)
        s_c = decode.summarize(
            decode.timeline_of(make(segs_c, wpc_c), wpc_c, PLAN), PLAN, PROBE, None
        )
        assert all(c["in_flight"] is None for c in s_c["async"][0]["consumers"])


def test_align_hardware_reference_columns_do_not_mask_missing_sampled_metrics():
    """Static reference columns (e.g. boost max clock) never count as dynamic sample coverage."""
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    last = int(tl.warps["end"].max())
    dt = np.dtype([
        ("time", "<i8"),
        ("tensor_active_pct", "<f8"),
        ("sm_clock_mhz", "<f8"),
        ("sm_clock_max_mhz", "<f8"),
    ])
    samples = np.zeros(4, dt)
    samples["time"] = [0, last // 3, 2 * last // 3, last]
    samples["tensor_active_pct"] = np.nan
    samples["sm_clock_mhz"] = np.nan
    samples["sm_clock_max_mhz"] = 1800.0

    aligned, blk = decode.align_hardware(
        tl, (0, last), samples, "hw", reference_columns=("sm_clock_max_mhz",)
    )
    assert aligned is None and blk["available"] is False
    assert blk["not_collected"] is True and blk["samples_in_window"] == 4
    assert blk["_reference_curves"] == ("sm_clock_max_mhz",)

    # Once a real sampled column has at least one finite value in window, alignment succeeds.
    samples["sm_clock_mhz"][1] = 1650.0
    aligned_ok, blk_ok = decode.align_hardware(
        tl, (0, last), samples, "hw", reference_columns=("sm_clock_max_mhz",)
    )
    assert aligned_ok is not None and blk_ok["available"] is True
    assert blk_ok["curves"]["sm_clock_mhz"] == {"mean": 1650.0, "peak": 1650.0}
