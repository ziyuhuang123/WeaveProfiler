"""The Perfetto file: what goes in it, what it leaves out, and what it says it covers.

The bytes are read back with a reader of this file's own. The official package would
have to be a dependency of a suite that runs in minimal environments, so it is
not one; the format wire layout was independently validated against Perfetto's own
parser, and this file verifies that the structure is the one the writer meant.
"""

import gzip
import struct

import numpy as np
import pytest

from tests.unit.test_decode import PLAN, PROBE, make, two_warps
from weaveprof.engine import decode
from weaveprof.engine.export import Selection, select, trace

# --- a reader of our own -------------------------------------------------------------

_BEGIN, _END, _INSTANT, _COUNTER = 1, 2, 3, 4


def _varint(raw: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = raw[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, at
        shift += 7


def _fields(raw: bytes):
    """(number, value) of each field of one protobuf message, in order."""
    at = 0
    while at < len(raw):
        key, at = _varint(raw, at)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, at = _varint(raw, at)
        elif wire == 1:
            value, at = struct.unpack_from("<d", raw, at)[0], at + 8
        elif wire == 2:
            length, at = _varint(raw, at)
            value, at = raw[at : at + length], at + length
        else:
            raise AssertionError(f"unexpected wire type {wire} for field {number}")
        yield number, value


def read(path) -> tuple[dict[int, dict], list[dict]]:
    """The tracks and the events of a trace file, as the writer's own fields."""
    tracks: dict[int, dict] = {}
    events: list[dict] = []
    for number, packet in _fields(gzip.decompress(path.read_bytes())):
        assert number == 1, "a trace is packets, and nothing else"
        inside = dict(_fields(packet))
        assert inside.get(10) == trace.SEQUENCE, "every packet names its sequence"
        if 60 in inside:
            fields = dict(_fields(inside[60]))
            tracks[fields[1]] = {
                "name": fields[2].decode(),
                "parent": fields.get(5),
                "counter": 8 in fields,
            }
        if 11 in inside:
            fields = dict(_fields(inside[11]))
            events.append(
                {
                    "time": inside.get(8, 0),
                    "type": fields[9],
                    "track": fields[11],
                    "name": fields[23].decode() if 23 in fields else None,
                    "value": fields.get(44),
                }
            )
    return tracks, events


# --- what one call's trace holds -----------------------------------------------------


def timeline():
    return decode.timeline_of(two_warps(), 2, PLAN)


def samples(values=(10.0, 55.5, np.nan)):
    out = np.zeros(len(values), dtype=[("time", "<f8"), ("sm_active_pct", "<f8")])
    out["time"] = [1000.0 * i for i in range(len(values))]
    out["sm_active_pct"] = values
    return out


def test_every_layer_of_the_file_is_there_and_hangs_off_its_gpu(tmp_path):
    """UI 4.5's layers: a group per GPU, counter tracks for the curves, one track per SM
    with a slice per CTA, and a track per warp for the SMs in detail. Everything hangs
    off the GPU's group, so a person opening the file sees one tree per card."""
    one = timeline()
    path = tmp_path / "t.gz"
    covers = trace.write(
        [one], None, PROBE, select([one], Selection(None, None)), path, "H20", [samples()]
    )
    tracks, events = read(path)
    group = next(uuid for uuid, t in tracks.items() if t["name"] == "GPU 0 (H20)")
    assert tracks[group]["parent"] is None
    assert all(t["parent"] == group for uuid, t in tracks.items() if uuid != group)
    names = {t["name"] for t in tracks.values()}
    assert "sm_active_pct" in names and "SM 0" in names
    assert {"CTA 0 · W00 (producer)", "CTA 0 · W01 (consumer)"} <= names
    counter = next(uuid for uuid, t in tracks.items() if t["counter"])
    curve = [(e["time"], e["value"]) for e in events if e["type"] == _COUNTER]
    assert curve == [(0, 10.0), (1000, 55.5)]  # the NaN sample is not a value
    assert tracks[counter]["name"] == "sm_active_pct"
    assert covers["slices_exported"] == covers["slices_total"] > 0


def test_a_warps_declarations_are_slices_nested_inside_their_outer_ones(tmp_path):
    """One track holds slices that nest or follow each other: that is the format. The
    begins and ends are written in that order, outermost first, so what a person sees in
    the file is the nesting the records say."""
    one = timeline()
    path = tmp_path / "t.gz"
    trace.write([one], None, PROBE, Selection((0,), None), path)
    tracks, events = read(path)
    warp = next(uuid for uuid, t in tracks.items() if t["name"] == "CTA 0 · W01 (consumer)")
    here = [e for e in events if e["track"] == warp and e["type"] in (_BEGIN, _END)]
    depth, seen = 0, []
    for event in here:
        if event["type"] == _BEGIN:
            seen.append((depth, event["name"], event["time"]))
            depth += 1
        else:
            depth -= 1
        assert depth >= 0, "an end with nothing open"
    assert depth == 0, "every slice is closed"
    assert ("math", 0) in [(name, level) for level, name, _ in seen]
    inner = [(level, name) for level, name, _ in seen if level]
    assert ("wait_data", 1) in [(name, level) for level, name in inner]


def test_a_span_that_cannot_nest_is_left_out_and_said_rather_than_moved(tmp_path):
    """A span starting inside another and ending after it is not something to draw with
    its end moved - that would put a time in the file nothing measured - so it is left
    out, said in an instant where it would have been, and counted."""
    warps = make(
        {
            0: {
                "records": [
                    (10, PLAN.sites[0].id, 0),  # /regions/0 begins
                    (20, PLAN.sites[4].id, 0),  # /regions/2 begins, inside it
                    (30, PLAN.sites[1].id | 0x8000_0000, 0),  # /regions/0 ends first
                    (40, PLAN.sites[5].id | 0x8000_0000, 0),  # /regions/2 ends after
                ],
                "end": 100,
            }
        },
        2,
    )
    one = decode.timeline_of(warps, 2, PLAN)
    path = tmp_path / "t.gz"
    covers = trace.write([one], None, PROBE, Selection((0,), None), path)
    _tracks, events = read(path)
    said = [e["name"] for e in events if e["type"] == _INSTANT]
    assert any("overlaps the slice around it without nesting" in name for name in said)
    assert covers["not_nested"] == 1
    assert covers["slices_exported"] == 1  # the outer one was drawn


def test_without_hardware_data_the_file_says_which_kind_of_without(tmp_path):
    """None collected and some collected but none for this GPU are different facts, and
    the figure tells them apart too. A caller that knows better than both -
    an export from the records, which keep no samples - says so instead."""
    one = timeline()
    first, second = tmp_path / "a.gz", tmp_path / "b.gz"
    trace.write([one], None, PROBE, Selection((0,), None), first)
    _tracks, events = read(first)
    assert any(trace.NO_HARDWARE == e["name"] for e in events if e["type"] == _INSTANT)
    trace.write([one], None, PROBE, Selection((0,), None), second, hardware_why="read again")
    _tracks, events = read(second)
    assert any(e["name"] == "read again" for e in events if e["type"] == _INSTANT)


# --- the budget ----------------------------------------------------------------------


def test_under_the_budget_every_sm_is_chosen(tmp_path):
    """What the budget allowed, which is all of them here. It says nothing about what the
    file ends up holding: this fixture gives each SM one CTA, so "chosen" and "in the
    file" come out the same and one assertion cannot tell them apart. The test below is
    the one that separates them.
    """
    one = timeline()
    covers = trace.write([one], None, PROBE, Selection(None, None), tmp_path / "t.gz")
    assert covers["sms_chosen_for_detail"] == sorted(set(one.warps["sm"].tolist()))
    assert covers["slices_exported"] == covers["slices_total"]


def test_past_the_budget_the_figures_sm_is_in_detail_and_the_rest_are_sampled(tmp_path):
    """The one the figure enlarged is always there - the picture and the file must agree
    about which SM a person was shown - and the summary says what was left out, which is
    what makes "who is in this file" answerable without opening it."""
    many = make(
        {
            segment: {
                "records": [(10, PLAN.sites[0].id, 0), (20, PLAN.sites[1].id | 0x8000_0000, 0)],
                "end": 100,
                "sm": segment,
            }
            for segment in range(6)
        },
        6,
    )
    one = decode.timeline_of(many, 1, PLAN)
    path = tmp_path / "t.gz"
    covers = trace.write([one], None, PROBE, Selection((4,), None), path, budget=3)
    assert 4 in covers["sms_chosen_for_detail"]
    assert covers["slices_exported"] <= 3 < covers["slices_total"]
    assert len(covers["sms_chosen_for_detail"]) < 6
    tracks, _events = read(path)
    assert sum(1 for t in tracks.values() if t["name"].startswith("SM ")) == 6  # all of them


def test_asking_for_some_sms_gets_those_and_not_whatever_else_fits(tmp_path):
    """What asking again means: a person who says two SMs wants those two. The call's own
    trace is the other way round - it takes everything the budget allows."""
    many = make(
        {
            segment: {
                "records": [(10, PLAN.sites[0].id, 0), (20, PLAN.sites[1].id | 0x8000_0000, 0)],
                "end": 100,
                "sm": segment,
            }
            for segment in range(6)
        },
        6,
    )
    one = decode.timeline_of(many, 1, PLAN)
    covers = trace.write(
        [one], None, PROBE, Selection((1, 4), None), tmp_path / "t.gz", only_selected=True
    )
    assert covers["sms_chosen_for_detail"] == [1, 4]
    assert covers["slices_total"] == 6  # all six SMs' slices are counted as the whole


def test_the_name_of_a_slice_is_what_the_person_called_the_thing(tmp_path):
    """From probe.json's own names, not the pointers: a reader of the file should see
    `load`, not `/regions/0`. A pointer this does not understand is shown as it is."""
    one = timeline()
    path = tmp_path / "t.gz"
    trace.write([one], None, PROBE, Selection((0,), None), path)
    _tracks, events = read(path)
    named = {e["name"] for e in events if e["name"]}
    assert {"load", "math", "wait_data"} <= named
    assert not any(name.startswith("/regions/") for name in named)
    assert any(name.startswith("tile") for name in named)  # the async op, by its name


def test_a_file_with_no_warps_at_all_is_still_a_file(tmp_path):
    """Nothing recorded is not an error here: the call that failed its records check has
    its own problem to report, and this one must not raise on the way."""
    empty = decode.timeline_of(make({}, 2), 2, PLAN)
    path = tmp_path / "t.gz"
    covers = trace.write([empty], None, PROBE, Selection(None, None), path)
    assert covers == {
        "slices_exported": 0,
        "slices_total": 0,
        "sms_chosen_for_detail": [],
        "warp_detail": {"sms": [], "ctas": []},
    }
    tracks, events = read(path)
    assert [t["name"] for t in tracks.values()] == ["GPU 0", "hardware"]
    assert len(events) == 1 and events[0]["type"] == _INSTANT


def test_the_writer_finishes_one_sm_before_it_starts_the_next(tmp_path, monkeypatch):
    """UI 4.5 asks for the file to be written out one SM at a time rather than built in
    memory. What that means here is measurable: an SM's packets are all produced - and
    written - before the next SM's are asked for, so nothing accumulates across SMs."""
    many = make(
        {
            segment: {
                "records": [(10, PLAN.sites[0].id, 0), (20, PLAN.sites[1].id | 0x8000_0000, 0)],
                "end": 100,
                "sm": segment,
            }
            for segment in range(3)
        },
        3,
    )
    one = decode.timeline_of(many, 1, PLAN)
    order: list[str] = []
    real = trace._warps_of

    def watched(gpu, group, timeline_, probe, sm, shown, *args, **kwargs):
        order.append(f"start {sm}")
        yield from real(gpu, group, timeline_, probe, sm, shown, *args, **kwargs)
        order.append(f"done {sm}")

    monkeypatch.setattr(trace, "_warps_of", watched)
    trace.write([one], None, PROBE, Selection(None, None), tmp_path / "t.gz")
    assert order == ["start 0", "done 0", "start 1", "done 1", "start 2", "done 2"]


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("/regions/0", "load"),
        ("/async/0/issue", "tile"),
        ("/async/0/wait/0", "tile wait 0"),
        ("/regions/99", "/regions/99"),
        ("/nothing/like/this", "/nothing/like/this"),
    ],
)
def test_how_a_declaration_is_named(ref, expected):
    assert trace._name(PROBE, ref) == expected


def test_what_the_file_holds_is_said_apart_from_what_the_budget_allowed(tmp_path):
    """When `only_selected=True` combines SM and CTA selection, `sms_chosen_for_detail`
    reports the SMs inspected while `warp_detail` reports only the SMs and CTAs actually
    written into the file."""
    many = make(
        {
            segment: {
                "records": [(10, PLAN.sites[0].id, 0), (20, PLAN.sites[1].id | 0x8000_0000, 0)],
                "end": 100,
                "sm": segment,
            }
            for segment in range(4)
        },
        4,
    )
    one = decode.timeline_of(many, 1, PLAN)  # one warp a CTA, so CTA n is on SM n
    path = tmp_path / "t.gz"
    covers = trace.write(
        [one], None, PROBE, Selection((0, 1, 2, 3), (2,)), path, only_selected=True
    )
    assert covers["sms_chosen_for_detail"] == [0, 1, 2, 3]
    assert covers["warp_detail"] == {"sms": [2], "ctas": [2]}
    tracks, _events = read(path)
    warp_tracks = [t["name"] for t in tracks.values() if t["name"].startswith("CTA ")]
    assert warp_tracks == ["CTA 2 · W00 (producer)"]
    assert sum(1 for t in tracks.values() if t["name"].startswith("SM ")) == 4


def test_default_export_writes_all_sms_and_ctas_even_when_shown_names_one_cta(tmp_path):
    """On a default `profile` call (`only_selected=False`), `shown` comes from
    `export.select()` and names one SM and one CTA for the static figure. The Perfetto
    trace must NOT filter by `shown.ctas`: all SMs and all CTAs within the slice budget
    are exported, with `shown.sms` only prioritized if the budget is exceeded."""
    # 3 SMs, 2 CTAs per SM, 2 warps per CTA = 6 CTAs, 12 warps
    segments = {}
    for cta in range(6):
        sm = cta // 2
        for w in range(2):
            seg = cta * 2 + w
            segments[seg] = {
                "records": [
                    (10, PLAN.sites[0].id, 0),
                    (15, PLAN.sites[6].id, 0),
                    (20, PLAN.sites[1].id | 0x8000_0000, 0),
                ],
                "end": 100,
                "sm": sm,
            }
    one = decode.timeline_of(make(segments, 12), 2, PLAN)
    path = tmp_path / "all.gz"
    covers = trace.write([one], None, PROBE, Selection((1,), (2,)), path)
    assert covers["sms_chosen_for_detail"] == [0, 1, 2]
    assert covers["warp_detail"] == {"sms": [0, 1, 2], "ctas": [0, 1, 2, 3, 4, 5]}
    assert covers["slices_exported"] == covers["slices_total"] == 12
    tracks, _events = read(path)
    warp_tracks = sorted(t["name"] for t in tracks.values() if t["name"].startswith("CTA "))
    assert len(warp_tracks) == 12
    assert "CTA 0 · W00 (producer)" in warp_tracks and "CTA 5 · W01 (producer)" in warp_tracks


def test_only_selected_filters_precisely_by_cta_even_with_multiple_ctas_per_sm(tmp_path):
    """When `only_selected=True` and CTAs are named, only those CTAs (and not sibling
    CTAs sharing the same SM) appear in the warp-detail layer."""
    segments = {}
    for cta in range(6):
        sm = cta // 2
        for w in range(2):
            seg = cta * 2 + w
            segments[seg] = {
                "records": [(10, PLAN.sites[0].id, 0), (20, PLAN.sites[1].id | 0x8000_0000, 0)],
                "end": 100,
                "sm": sm,
            }
    one = decode.timeline_of(make(segments, 12), 2, PLAN)
    path = tmp_path / "cta2.gz"
    covers = trace.write([one], None, PROBE, Selection(None, (2,)), path, only_selected=True)
    assert covers["sms_chosen_for_detail"] == [1]
    assert covers["warp_detail"] == {"sms": [1], "ctas": [2]}
    assert covers["slices_exported"] == 2 and covers["slices_total"] == 12
    tracks, _events = read(path)
    warp_tracks = sorted(t["name"] for t in tracks.values() if t["name"].startswith("CTA "))
    assert warp_tracks == ["CTA 2 · W00 (producer)", "CTA 2 · W01 (producer)"]


def test_pregrouped_export_scales_to_148_sms_by_16_warps_and_handles_unsorted_rows(tmp_path):
    """Pre-grouping spans and issues by segment exports 148 SMs x 16 warps without
    O(W * S) scans, and also produces identical results if span rows are unsorted."""
    n_sms, warps_per_cta = 148, 16
    n_seg = n_sms * warps_per_cta
    warps = np.zeros(n_seg, decode.WARP)
    warps["segment"] = np.arange(n_seg)
    warps["cta"] = np.arange(n_seg) // warps_per_cta
    warps["warp"] = np.arange(n_seg) % warps_per_cta
    warps["sm"] = warps["cta"]
    warps["start"] = 0.0
    warps["end"] = 100.0
    warps["closed"] = True

    spans_arr = np.zeros(n_seg, decode.SPAN)
    spans_arr["segment"] = np.arange(n_seg - 1, -1, -1)  # intentionally reversed/unsorted
    spans_arr["start"] = 10.0
    spans_arr["end"] = 20.0
    spans_arr["parent"] = -1

    issues_arr = np.zeros(n_sms, decode.ISSUE)
    issues_arr["segment"] = np.arange(n_sms - 1, -1, -1) * warps_per_cta  # unsorted
    issues_arr["time"] = 15.0

    from weaveprof.engine.model import Timeline

    tl = Timeline(
        warps_per_cta=warps_per_cta,
        warps=warps,
        spans={"/regions/0": spans_arr},
        nested=np.zeros(0, decode.NEST),
        refs=("/regions/0",),
        issues={"/async/0": issues_arr},
        unpaired={"/regions/0": 0},
        out_of_order=0,
        unknown_tags=0,
        waits_without_issue={},
        first_out_of_order=None,
        back_to_back_issues={},
        grid=(n_sms, 1, 1),
        block=(warps_per_cta * 32, 1, 1),
        n_segments=n_seg,
        dynamic_shared=0,
    )
    path = tmp_path / "many.gz"
    covers = trace.write([tl], None, PROBE, Selection((5,), (5,)), path)
    assert covers["slices_exported"] == covers["slices_total"] == n_seg
    assert len(covers["warp_detail"]["sms"]) == n_sms
    assert len(covers["warp_detail"]["ctas"]) == n_sms
    tracks, events = read(path)
    assert sum(1 for t in tracks.values() if t["name"].startswith("CTA ")) == n_seg
    assert sum(1 for e in events if e["type"] == _INSTANT and e["name"] == "tile issued") == n_sms


def test_cost_and_explicit_cta_export_price_only_the_selected_ctas(tmp_path):
    """When `shown.ctas` is given, `cost()` and `only_selected=True` budget against only
    the selected CTAs' slices (not sibling CTAs sharing the same SM) while keeping
    `slices_total` equal to the full GPU total."""
    two_ctas_one_sm = make(
        {
            cta: {
                "records": [(10, PLAN.sites[0].id, 0), (20, PLAN.sites[1].id | 0x8000_0000, 0)],
                "end": 100,
                "sm": 0,
            }
            for cta in (0, 1)
        },
        2,
    )
    one = decode.timeline_of(two_ctas_one_sm, 1, PLAN)
    assert trace.cost(one, Selection(None, (1,))) == (1, 2)
    assert trace.cost(one, Selection((0,), None)) == (2, 2)

    path = tmp_path / "cta1.gz"
    covers = trace.write(
        [one], None, PROBE, Selection(None, (1,)), path, only_selected=True, budget=1
    )
    assert covers["slices_exported"] == 1 and covers["slices_total"] == 2
    assert covers["sms_chosen_for_detail"] == [0]
    assert covers["warp_detail"] == {"sms": [0], "ctas": [1]}
    assert "omitted_by_budget" not in covers
    tracks, _events = read(path)
    assert [t["name"] for t in tracks.values() if t["name"].startswith("CTA ")] == [
        "CTA 1 · W00 (producer)"
    ]


def test_default_export_respects_budget_even_when_priority_sm_exceeds_it(tmp_path):
    """A priority SM from `shown.sms` must still obey `budget`: when a single SM's full
    CTA slices exceed the budget, default export never writes past the budget and
    explicitly reports the omitted SM and slices in `omitted_by_budget`."""
    # Single SM 0 with 2 CTAs (2 slices total), budget = 1
    two_ctas_one_sm = make(
        {
            cta: {
                "records": [(10, PLAN.sites[0].id, 0), (20, PLAN.sites[1].id | 0x8000_0000, 0)],
                "end": 100,
                "sm": 0,
            }
            for cta in (0, 1)
        },
        2,
    )
    one = decode.timeline_of(two_ctas_one_sm, 1, PLAN)
    path = tmp_path / "over_single_sm.gz"
    covers = trace.write([one], None, PROBE, Selection((0,), (1,)), path, budget=1)
    assert covers["slices_exported"] == 0 <= 1
    assert covers["slices_total"] == 2
    assert covers["sms_chosen_for_detail"] == []
    assert covers["warp_detail"] == {"sms": [], "ctas": []}
    assert covers["omitted_by_budget"] == {
        "sms": [0],
        "slices": 2,
        "budget": 1,
        "figure_sms_omitted": [0],
    }
    tracks, _events = read(path)
    assert [t["name"] for t in tracks.values() if t["name"].startswith("SM ")] == ["SM 0"]
    assert [t["name"] for t in tracks.values() if t["name"].startswith("CTA ")] == []

    # Priority SM 0 exceeds budget=2 (3 slices), while SM 1 and SM 2 fit (1 slice each)
    mixed = make(
        {
            0: {
                "records": [
                    (10, PLAN.sites[0].id, 0),
                    (20, PLAN.sites[1].id | 0x8000_0000, 0),
                    (30, PLAN.sites[0].id, 0),
                    (40, PLAN.sites[1].id | 0x8000_0000, 0),
                    (50, PLAN.sites[0].id, 0),
                    (60, PLAN.sites[1].id | 0x8000_0000, 0),
                ],
                "end": 100,
                "sm": 0,
            },
            1: {
                "records": [(10, PLAN.sites[0].id, 0), (20, PLAN.sites[1].id | 0x8000_0000, 0)],
                "end": 100,
                "sm": 1,
            },
            2: {
                "records": [(10, PLAN.sites[0].id, 0), (20, PLAN.sites[1].id | 0x8000_0000, 0)],
                "end": 100,
                "sm": 2,
            },
        },
        3,
    )
    many = decode.timeline_of(mixed, 1, PLAN)
    path2 = tmp_path / "over_mixed.gz"
    covers2 = trace.write([many], None, PROBE, Selection((0,), (0,)), path2, budget=2)
    assert covers2["slices_exported"] == 2 and covers2["slices_total"] == 5
    assert covers2["sms_chosen_for_detail"] == [1, 2]
    assert covers2["warp_detail"] == {"sms": [1, 2], "ctas": [1, 2]}
    assert covers2["omitted_by_budget"] == {
        "sms": [0],
        "slices": 3,
        "budget": 2,
        "figure_sms_omitted": [0],
    }


def test_perfetto_track_names_use_resolved_roles_and_keep_legacy_format_when_empty(tmp_path):
    """Warps with a resolved role use `CTA {cta} · W{w:02d} ({role})`; uniform warps
    with no resolved role keep the backward-compatible `CTA {cta} warp {w}` name."""
    # Explicit probe.warp_roles override
    explicit_probe = PROBE.model_copy(update={"warp_roles": {"0": "dispatch", "1": "math"}})
    p1 = tmp_path / "roles.gz"
    trace.write([timeline()], None, explicit_probe, Selection((0,), None), p1)
    tracks1, _ = read(p1)
    warp_names1 = sorted(t["name"] for t in tracks1.values() if t["name"].startswith("CTA "))
    assert warp_names1 == ["CTA 0 · W00 (dispatch)", "CTA 0 · W01 (math)"]

    # Uniform kernel without warp_roles or Region.role -> empty role -> legacy format
    plain_probe = PROBE.model_copy(
        update={
            "regions": tuple(r.model_copy(update={"role": None}) for r in PROBE.regions),
            "warp_roles": {},
        }
    )
    recs = [(10, PLAN.sites[0].id, 0), (20, PLAN.sites[1].id | 0x8000_0000, 0)]
    uniform_buf = make({0: {"records": recs, "end": 100}, 1: {"records": recs, "end": 100}}, 2)
    p2 = tmp_path / "plain.gz"
    uniform_tl = decode.timeline_of(uniform_buf, 2, PLAN)
    trace.write([uniform_tl], None, plain_probe, Selection((0,), None), p2)
    tracks2, _ = read(p2)
    warp_names2 = sorted(t["name"] for t in tracks2.values() if t["name"].startswith("CTA "))
    assert warp_names2 == ["CTA 0 warp 0", "CTA 0 warp 1"]


def test_perfetto_track_names_resolve_per_cta_and_preserve_multi_role_order(tmp_path):
    """Heterogeneous CTAs (CTA 0 producer-only, CTA 1 consumer-only) receive per-CTA
    warp roles instead of merging across the GPU, and a single warp with multiple
    `Region.role` values preserves exact declaration order (`z/b`)."""
    het_buf = make(
        {
            0: {
                "records": [(10, PLAN.sites[0].id, 0), (20, PLAN.sites[1].id | 0x8000_0000, 0)],
                "end": 100,
                "sm": 0,
            },
            1: {
                "records": [(10, PLAN.sites[2].id, 0), (20, PLAN.sites[3].id | 0x8000_0000, 0)],
                "end": 100,
                "sm": 1,
            },
        },
        2,
    )
    het_tl = decode.timeline_of(het_buf, 1, PLAN)
    p_het = tmp_path / "het.gz"
    trace.write([het_tl], None, PROBE, Selection(None, None), p_het)
    tracks_het, _ = read(p_het)
    het_names = sorted(t["name"] for t in tracks_het.values() if t["name"].startswith("CTA "))
    assert het_names == ["CTA 0 · W00 (producer)", "CTA 1 · W00 (consumer)"]

    # Single warp with multiple Region.role values keeps declaration order ("z/b")
    multi_role_probe = PROBE.model_copy(
        update={
            "regions": tuple(
                r.model_copy(update={"role": role})
                for r, role in zip(PROBE.regions, ("a", "z", "b"), strict=True)
            )
        }
    )
    p_order = tmp_path / "order.gz"
    trace.write([timeline()], None, multi_role_probe, Selection((0,), None), p_order)
    tracks_ord, _ = read(p_order)
    ord_names = sorted(t["name"] for t in tracks_ord.values() if t["name"].startswith("CTA "))
    assert ord_names == ["CTA 0 · W00 (a)", "CTA 0 · W01 (z/b)"]


def test_multi_gpu_trace_covers_keeps_chosen_and_omitted_sms_strictly_disjoint(tmp_path):
    """Across multiple GPUs under a slice budget, `sms_chosen_for_detail` and
    `omitted_by_budget["sms"]` are strictly disjoint; SMs exported on one GPU but omitted on
    another are reported in `partially_omitted_sms` without losing omitted slice counts."""

    def _gpu_tl(slices_by_sm: dict[int, int]):
        segs = {}
        for idx, (sm, count) in enumerate(sorted(slices_by_sm.items())):
            recs = []
            for k in range(count):
                t = 10 + k * 20
                recs.extend([(t, PLAN.sites[0].id, 0), (t + 10, PLAN.sites[1].id | 0x8000_0000, 0)])
            segs[idx] = {"records": recs, "end": 1000, "sm": sm}
        return decode.timeline_of(make(segs, len(segs)), 1, PLAN)

    # Budget = 6 -> share = 3 per GPU.
    # GPU 0: SM 0 (1), SM 1 (2), SM 2 (4), SM 3 (4) -> exports SM 0 + SM 1 (3 slices); omits 2, 3.
    # GPU 1: SM 0 (2), SM 1 (3), SM 2 (4), SM 3 (4) -> exports SM 0 only (2 slices); omits 1, 2, 3.
    # Notice SM 1 is exported on GPU 0 and omitted on GPU 1!
    gpu0 = _gpu_tl({0: 1, 1: 2, 2: 4, 3: 4})
    gpu1 = _gpu_tl({0: 2, 1: 3, 2: 4, 3: 4})
    covers = trace.write(
        [gpu0, gpu1], None, PROBE, Selection((0,), None), tmp_path / "multi.gz", budget=6
    )
    assert covers["sms_chosen_for_detail"] == [0, 1]
    omitted = covers["omitted_by_budget"]
    assert omitted["sms"] == [2, 3]
    assert set(covers["sms_chosen_for_detail"]).isdisjoint(omitted["sms"])
    assert omitted["partially_omitted_sms"] == [1]
    assert covers["slices_exported"] == 5
    assert omitted["slices"] == 19  # GPU 0: 4+4=8, GPU 1: 3+4+4=11 -> 19
    assert covers["slices_exported"] + omitted["slices"] == covers["slices_total"] == 24
    assert omitted["budget"] == 6

    # Case where every omitted SM on GPU 1 was chosen on GPU 0 -> omitted_only `sms` is `[]`,
    # `omitted_by_budget` is still present with `partially_omitted_sms` and exact slice count!
    gpu0_all = _gpu_tl({0: 1, 1: 1})
    gpu1_part = _gpu_tl({0: 2, 1: 3})
    covers2 = trace.write(
        [gpu0_all, gpu1_part], None, PROBE, Selection((0,), None), tmp_path / "partial.gz", budget=4
    )
    assert covers2["sms_chosen_for_detail"] == [0, 1]
    omitted2 = covers2["omitted_by_budget"]
    assert omitted2["sms"] == []
    assert omitted2["partially_omitted_sms"] == [1]
    assert omitted2["slices"] == 3
    assert covers2["slices_exported"] + omitted2["slices"] == covers2["slices_total"] == 7
