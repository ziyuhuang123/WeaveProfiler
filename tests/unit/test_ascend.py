"""The Ascend 910B1 support: description, device mapping, sampled counters, power,
recorder, frontend and the ACL run-once core.

Every collection here is built from the wire format the real collector writes, so the
reader is tested against the same shapes it meets on the machine: two engine counter
databases on a slow grid, a bandwidth sensor on a fast one, and a clock table saying
how the device's clock relates to the host's.
"""

import json
import math
import os
import shutil
import sqlite3
import struct
import subprocess
import time
from contextlib import contextmanager
from dataclasses import replace as dc_replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from weaveprof import decode, runonce
from weaveprof.formats.probe import ProbeSpec
from weaveprof.frontends import for_sources, get
from weaveprof.frontends.ascend_c import _buffer_argument
from weaveprof.frontends.base import RecorderConstants
from weaveprof.model import HardwareData
from weaveprof.platforms import VENDORS, ascend, load, vendor_of
from weaveprof.platforms.ascend import (
    Ascend,
    _bandwidth_samples,
    _metric_rows,
    _ordinal_of,
    _qos_column,
    _qos_samples,
    _runtime_devices,
    _scan_tags,
    _smi_devices,
    _smi_processes,
)
from weaveprof.recorders import ascend_c

P = load("ascend_910b1")


# --- the description and its vendor ------------------------------------------


def test_the_description_states_the_whole_heterogeneous_device():
    assert (P.name, P.vendor, P.archs) == ("910B1", "ascend", ("dav-c220",))
    assert P.warp_size == 1 and P.compute_units == 72
    assert [(g.name, g.count, g.start) for g in P.unit_groups] == [("AIC", 24, 0), ("AIV", 48, 24)]
    assert sum(g.count for g in P.unit_groups) == P.compute_units
    assert P.lane_names == ("AIC", "AIV 0", "AIV 1")
    assert P.unit_name == "AI Core" and P.lane_group_name == "Subcore" and P.block_name == "Block"
    assert P.kernel_engine_suffixes == ("_mix_aic", "_mix_aiv")
    assert P.hardware_resolution == "time_series" and P.runonce_backend == "acl"
    assert P.metric_frequency_hz == 100 and P.power_min_refresh_ns == 1_000_000
    assert P.main_instructions and P.sync_instructions and P.stack_instructions
    by_name = {c.name: c for c in P.curves}
    assert by_name["memory_bw_pct"].metrics == ("memory_bw_gbps",)
    assert by_name["sm_clock_max_mhz"].reference is True
    # No panel may call a heterogeneous lane a "Lane": the names are the device's own.
    assert "lane" not in " ".join(P.lane_names).lower()


def test_the_vendor_is_registered_and_owns_the_description():
    assert any(v.name == "ascend" for v in VENDORS)
    assert vendor_of(P).name == "ascend"


def test_the_generic_fallback_tiles_the_same_device():
    fallback, why = Ascend().fallback_platform([SimpleNamespace(name="910B1")])
    assert fallback is not None and "dav-c220" in why
    assert fallback.compute_units == 72 and fallback.lane_names == P.lane_names
    assert Ascend().fallback_platform([]) == (None, "no Ascend NPU found")


# --- device numbering: an unknown device is never device 0 --------------------


def test_runtime_ordinals_map_through_the_containers_device_list():
    env = {"ASCEND_VISIBLE_DEVICES": "6,7", "ASCEND_RT_VISIBLE_DEVICES": "1"}
    assert _runtime_devices(env) == [(0, 7, "ascend-7")]
    assert _runtime_devices({"ASCEND_VISIBLE_DEVICES": "6,7"}) == [
        (0, 6, "ascend-6"), (1, 7, "ascend-7"),
    ]
    # Without a card list the selection names the physical cards themselves, and with
    # neither variable the runtime ordinal is the physical card - the same four-quadrant
    # rule wp_runonce_acl.c::physical_card() applies, so both ends spell one card alike.
    assert _runtime_devices({"ASCEND_RT_VISIBLE_DEVICES": "1"}) == [(0, 1, "ascend-1")]
    assert _runtime_devices({}) == [(0, 0, "ascend-0")]
    assert _runtime_devices({"ASCEND_VISIBLE_DEVICES": "", "ASCEND_RT_VISIBLE_DEVICES": ""}) == [
        (0, 0, "ascend-0"),
    ]


def test_an_ordinal_outside_the_device_list_is_unknown_not_card_zero():
    env = {"ASCEND_VISIBLE_DEVICES": "6", "ASCEND_RT_VISIBLE_DEVICES": "0,1"}
    assert _runtime_devices(env) == [(0, 6, "ascend-6"), (1, -1, "ascend-unknown-1")]


def test_the_collectors_device_number_maps_to_the_runtime_ordinal():
    assert _ordinal_of(1, "1") == 0
    assert _ordinal_of(7, "6,7") == 1
    assert _ordinal_of(0, "") == 0 and _ordinal_of(3, None) == 3
    # A device the run was not given belongs to someone else: never attributed here.
    assert _ordinal_of(9, "1") == -1
    assert _ordinal_of(0, "1") == -1


# --- the device listing reports only what it really read ----------------------


TABLE = (
    "| 6     910B1               | OK            | 102.4       48          0    / 0   |\n"
    "| 0                         | 0000:82:00.0  | 0           0    / 0    3425 / 65536 |\n"
    "| 7     910B1               | OK            | 98.6        47          0    / 0   |\n"
    "| 0                         | 0000:42:00.0  | 0           0    / 0    3428 / 65536 |\n"
)
IDLE = (
    "| NPU     Chip              | Process id    | Process name  | Process memory(MB) |\n"
    "| No running processes found in NPU 6                                   |\n"
    "| No running processes found in NPU 7                                   |\n"
)
BUSY = (
    "| NPU     Chip              | Process id    | Process name  | Process memory(MB) |\n"
    "| 7     0                   | 4242          | python3       | 1024               |\n"
    "| 7     0                   | 4243          | python3       | 2048               |\n"
)
BOARD = {"7": "\tSerial Number : 102416883804\n\tPCIe Bus Info : 0000:42:00.0\n"}


def _listing(monkeypatch, table=TABLE, processes=None, boards=None):
    answers = {"info": table}
    if processes is not None:
        answers["info"] = table + processes
    for card, text in (boards or {}).items():
        answers[f"info -t board -i {card}"] = text

    def ask(command, **kwargs):
        return answers.get(" ".join(str(c) for c in command[1:]))

    monkeypatch.setattr(ascend, "_ask", ask)


def test_the_device_table_is_parsed_into_cards(monkeypatch):
    _listing(monkeypatch)
    rows = _smi_devices()
    assert [(r["id"], r["name"], r["bus"]) for r in rows] == [
        (6, "910B1", "0000:82:00.0"), (7, "910B1", "0000:42:00.0"),
    ]
    assert rows[0]["power"] == pytest.approx(102.4)


def test_an_idle_device_is_a_zero_and_an_unreadable_one_is_unknown(monkeypatch):
    _listing(monkeypatch, processes=IDLE)
    assert _smi_processes() == {6: 0, 7: 0}
    _listing(monkeypatch, processes=BUSY)
    assert _smi_processes() == {7: 2}
    _listing(monkeypatch)
    assert _smi_processes() is None


def test_the_listing_carries_the_board_identity_and_the_process_count(monkeypatch):
    _listing(monkeypatch, processes=IDLE, boards=BOARD)
    found = Ascend().gpus()
    assert [(g.index, g.name, g.pci) for g in found] == [
        (6, "910B1", "0000:82:00.0"), (7, "910B1", "0000:42:00.0"),
    ]
    # This vendor exposes no UUID: the board's own serial number is its identity, and
    # a card whose board could not be read reports an empty one, never a made-up id.
    assert [g.uuid for g in found] == ["", "102416883804"]
    assert [g.processes_seen for g in found] == [0, 0]
    assert all(g.processes_why is None for g in found)


def test_a_card_the_process_section_says_nothing_about_is_not_called_idle(monkeypatch):
    _listing(monkeypatch, processes="| NPU  Chip | Process id | Process name | Memory |\n")
    found = Ascend().gpus()
    assert [g.processes_seen for g in found] == [None, None]
    assert all("no process section" in (g.processes_why or "") for g in found)


def test_no_listing_means_no_device(monkeypatch):
    _listing(monkeypatch, table=None)
    monkeypatch.setattr(ascend.shutil, "which", lambda name: None)
    assert _smi_devices() == [] and Ascend().gpus() == []
    name, why = Ascend().platform_name([], [P])
    assert name is None and "not on PATH" in why


def test_the_description_whose_name_the_cards_hold_is_the_one(monkeypatch):
    _listing(monkeypatch, processes=IDLE)
    name, why = Ascend().platform_name(Ascend().gpus(), [P])
    assert name == "910B1" and "the only description" in why


def test_the_core_count_of_a_tiled_description_is_not_overridden_by_the_cube_count(monkeypatch):
    _listing(monkeypatch, processes=IDLE)
    gpus = Ascend().gpus()
    updated, count = Ascend().override_compute_units(P, gpus)
    assert count == 72 and updated.compute_units == 72
    assert Ascend().override_compute_units(P, []) == (P, None)


# --- a collection in the collector's own wire format --------------------------


def _db(path: Path, tables: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    for name, (schema, rows) in tables.items():
        con.execute(f"create table {name}({schema})")
        if rows:
            con.executemany(f"insert into {name} values ({','.join('?' * len(rows[0]))})", rows)
    con.commit()
    con.close()


PMU = "timestamp int, coreid int, pmucount int"
# The dispatch runs 50 ms from 600 ms on the host's monotonic clock; the collection
# began at 1 s wall / 500 ms monotonic, so the kernel sits at 100..150 ms of the session.
LO, HI = 600_000_000, 650_000_000
TICKS = tuple(LO + i * 10_000_000 for i in range(5))
QOS_STEP = 100_000  # 100 us -> 10 kHz
QOS_TIMES = tuple(LO + 50_000 + i * QOS_STEP for i in range(500))
SHIFT = 100_000_000


def _collection(
    root: Path, *, qos_events="0:OTHERS,1:AIC_DAT_QOS", qos_column="bw2",
    qos_value=40_000.0, with_qos=True, with_pmu=True, device="device_1",
) -> Path:
    dev = root / "PROF_0001" / device
    (dev / "sqlite").mkdir(parents=True)
    (root / "PROF_0001" / "host").mkdir()
    (root / "PROF_0001" / "host" / "info.json").write_text(json.dumps({"pid": "4242"}))
    (dev / "start_info.1").write_text(json.dumps({
        "collectionTimeBegin": "1000000", "clockMonotonicRaw": "500000000",
    }))
    (dev / "info.json.1").write_text(json.dumps({"DeviceInfo": [{"aic_frequency": "1850"}]}))
    (dev / "sample.json").write_text(json.dumps({"qosEvents": qos_events}))
    _db(dev / "sqlite" / "ai_core_op_summary.db", {
        "ge_summary": ("task_id int, op_name text", [(0, "tiled_kernel")]),
        "task_time": (
            "task_id int, start_time real, duration_time real, task_type text",
            [(0, float(LO), float(HI - LO), "MIX_AIC")],
        ),
    })
    _db(dev / "sqlite" / "time.db", {
        "Time": ("dev_mon int, host_mon int", [(400_000_000, 500_000_000)]),
    })
    if with_pmu:
        _db(dev / "sqlite" / "aicore.db", {
            "task_cyc": (PMU, [(t, c, 18_500_000) for t in TICKS for c in (0, 1)]),
            "r416": (PMU, [(t, c, 5_550_000) for t in TICKS for c in (0, 1)]),
            "r417": (PMU, [(t, c, 3_700_000) for t in TICKS for c in (0, 1)]),
            "r9": (PMU, [(t, c, 925_000) for t in TICKS for c in (0, 1)]),
            "rc": (PMU, [(t, c, 1_850_000) for t in TICKS for c in (0, 1)]),
        })
        _db(dev / "sqlite" / "ai_vector_core.db", {
            "task_cyc": (PMU, [(t, c, 18_500_000) for t in TICKS for c in (0, 1)]),
            "r8": (PMU, [(t, c, 9_250_000) for t in TICKS for c in (0, 1)]),
            "r9": (PMU, [(t, c, 925_000) for t in TICKS for c in (0, 1)]),
            "rc": (PMU, [(t, c, 1_850_000) for t in TICKS for c in (0, 1)]),
            "rd": (PMU, [(t, c, 925_000) for t in TICKS for c in (0, 1)]),
        })
    if with_qos:
        columns = ", ".join(f"bw{i} NUMERIC" for i in range(1, 11))
        rows = [
            (float(t), *(qos_value if f"bw{i}" == qos_column else 0 for i in range(1, 11)))
            for t in QOS_TIMES
        ]
        _db(dev / "sqlite" / "qos.db", {
            "QosBwData": (f"timestamp NUMERIC, {columns}", rows),
        })
    _db(dev / "sqlite" / "hbm.db", {
        "HBMbwData": (
            "timestamp real, bandwidth real, event_type text, hbmid int",
            [(float(t - SHIFT), bw, ev, h) for t in TICKS
             for ev, bw in (("read", 100_000.0), ("write", 50_000.0)) for h in range(4)],
        ),
    })
    return dev


# --- which column carries the AI Core data bus is declared, never assumed -----


def test_the_qos_column_follows_the_collections_own_event_list(tmp_path):
    dev = _collection(tmp_path, qos_events="0:OTHERS,1:AIC_DAT_QOS", qos_column="bw2")
    assert _qos_column(dev) == "bw2"
    dev = _collection(tmp_path / "a", qos_events="0:AIC_DAT_QOS", qos_column="bw1")
    assert _qos_column(dev) == "bw1"
    dev = _collection(
        tmp_path / "b", qos_events="0:OTHERS,1:LLC_QOS,2:AIC_DAT_QOS", qos_column="bw3"
    )
    assert _qos_column(dev) == "bw3"


def test_a_collection_without_the_event_or_the_column_has_no_qos_curve(tmp_path):
    dev = _collection(tmp_path, qos_events="0:OTHERS,1:LLC_QOS")
    assert _qos_column(dev) is None
    # The declared index names a column this table does not have: no curve is invented.
    dev = _collection(tmp_path / "a", qos_events="0:OTHERS,12:AIC_DAT_QOS")
    assert _qos_column(dev) is None
    (dev / "sample.json").unlink()
    assert _qos_column(dev) is None
    assert _qos_column(tmp_path / "nowhere") is None


def test_qos_samples_are_gigabytes_per_second_on_their_own_timestamps(tmp_path):
    dev = _collection(tmp_path)
    rows = _qos_samples(dev, LO, HI, "bw2")
    assert len(rows) == 500
    assert rows[0][0] == QOS_TIMES[0] and rows[-1][0] == QOS_TIMES[-1]
    assert all(v["memory_bw_gbps"] == pytest.approx(40.0) for _t, v in rows)
    assert ascend._rate_hz(rows) == 10_000


def test_the_fast_sensor_is_used_when_it_really_measured_something(tmp_path):
    dev = _collection(tmp_path)
    rows, label = _bandwidth_samples(dev, LO, HI)
    assert len(rows) == 500 and "AIC_DAT_QOS 10000 Hz (bw2)" == label


def test_an_empty_qos_sensor_falls_back_to_the_slower_hbm_sensor(tmp_path):
    dev = _collection(tmp_path, qos_value=0.0)
    rows, label = _bandwidth_samples(dev, LO, HI)
    assert len(rows) == len(TICKS)
    assert "HBM read+write" in label and "QoS samples all zero" in label
    # 4 stacks x (100 GB/s read + 50 GB/s write) = 600 GB/s
    assert rows[0][1]["memory_bw_gbps"] == pytest.approx(600.0)
    assert ascend._rate_hz(rows) == 100


def test_a_collection_without_qos_at_all_falls_back_to_hbm(tmp_path):
    dev = _collection(tmp_path, with_qos=False)
    assert _qos_column(dev) is None
    rows, label = _bandwidth_samples(dev, LO, HI)
    assert len(rows) == len(TICKS) and "no QoS event/column" in label


# --- sensors of different rates are merged, never resampled -------------------


def test_each_sensor_keeps_its_own_timestamps_and_leaves_the_rest_nan(tmp_path):
    dev = _collection(tmp_path)
    rows, label, rate = _metric_rows(dev, P, 100, 500_000_000, [("k", LO, HI)], 1_000_000_000)
    assert "AIC_DAT_QOS" in label and rate == 100
    # 500 fast bandwidth points + 5 slow engine ticks, none of them coincident.
    assert len(rows) == 505
    times = rows["time"].astype(np.int64)
    assert np.all(np.diff(times) > 0), "merged rows must be sorted by real timestamp"
    fast = np.isfinite(rows["memory_bw_pct"])
    slow = np.isfinite(rows["aic_mac_ratio"])
    assert int(fast.sum()) == 500 and int(slow.sum()) == 5
    assert not (fast & slow).any(), "the two sensors did not sample the same instant"
    # Where the fast sensor sampled, the slow curves are unknown - not filled forward.
    assert np.isnan(rows["aic_mac_ratio"][fast]).all()
    assert np.isnan(rows["aiv_vec_ratio"][fast]).all()
    assert np.isnan(rows["memory_bw_pct"][slow]).all()
    assert rows["memory_bw_pct"][fast] == pytest.approx(2.5)  # 40 GB/s of 1600
    assert rows["aic_mac_ratio"][slow] == pytest.approx(50.0)
    assert rows["aiv_vec_ratio"][slow] == pytest.approx(50.0)
    assert "aic_mte2_ratio" not in rows.dtype.names and "aiv_mte2_ratio" not in rows.dtype.names
    # The clock is measured from the cores' own counters; the first tick has no interval.
    clock = rows["sm_clock_mhz"][slow]
    assert np.isnan(clock[0]) and clock[1:] == pytest.approx(1850.0)
    assert rows["sm_clock_max_mhz"][slow] == pytest.approx(1850.0)


def test_the_hbm_fallback_keeps_the_slow_grid_and_no_fast_points(tmp_path):
    dev = _collection(tmp_path, qos_value=0.0)
    rows, label, _rate = _metric_rows(dev, P, 100, 500_000_000, [("k", LO, HI)], 1_000_000_000)
    assert "HBM read+write" in label
    assert len(rows) == 5  # the engines and the HBM sensor share these ticks
    assert rows["memory_bw_pct"] == pytest.approx(37.5)  # 600 GB/s of 1600
    assert np.isfinite(rows["aic_mac_ratio"]).all()


def test_one_engine_tick_is_one_clock_point_not_two_microseconds_apart(tmp_path):
    dev = _collection(tmp_path)
    # The vector family reports the same ticks 3 us after the cube family: one instant
    # of one sampler, which must not read as a kHz clock curve.
    con = sqlite3.connect(dev / "sqlite" / "ai_vector_core.db")
    for table in ("task_cyc", "r8", "r9", "rc", "rd"):
        con.execute(f"update {table} set timestamp = timestamp + 3000")
    con.commit()
    con.close()
    rows, _label, _rate = _metric_rows(dev, P, 100, 0, [("k", LO, HI)], LO)
    assert len(rows) == 505
    clock = rows["sm_clock_mhz"]
    ok = np.isfinite(clock)
    assert int(ok.sum()) == 4  # the first tick has no preceding interval
    assert np.median(np.diff(rows["time"][ok])) == pytest.approx(10_000_000, abs=1_000)
    assert clock[ok] == pytest.approx(1850.0)


def test_a_gap_the_counter_never_counted_is_not_a_near_zero_clock(tmp_path):
    dev = _collection(tmp_path)
    # One core misses two ticks: its next interval spans idle stretch the counter did
    # not count, so that ratio is not a clock and must not become a near-zero endpoint.
    con = sqlite3.connect(dev / "sqlite" / "aicore.db")
    con.execute(
        "delete from task_cyc where coreid = 1 and timestamp in (?, ?)", (TICKS[1], TICKS[2])
    )
    con.commit()
    con.close()
    rows, _label, _rate = _metric_rows(dev, P, 100, 0, [("k", LO, HI)], LO)
    clock = rows["sm_clock_mhz"][np.isfinite(rows["sm_clock_mhz"])]
    assert len(clock) == 4 and (clock > 1_000.0).all()


def test_no_dispatch_in_the_range_means_no_rows(tmp_path):
    dev = _collection(tmp_path)
    rows, _label, rate = _metric_rows(dev, P, 100, 0, [], 0)
    assert len(rows) == 0 and rate is None


# --- reading a whole collection ----------------------------------------------


def test_read_places_the_dispatch_and_the_curves_on_one_clock(tmp_path, monkeypatch):
    _collection(tmp_path)
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "6,7")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "1")
    data = Ascend().read(tmp_path, P, "1")
    assert data.mangled == ("tiled_kernel",) and len(data.kernels) == 1
    k = data.kernels[0]
    assert (int(k["pid"]), int(k["device"])) == (4242, 0)
    assert (int(k["start"]), int(k["end"])) == (100_000_000, 150_000_000)
    hw = data.hardware
    assert isinstance(hw, HardwareData)
    assert hw.resolution == "time_series" and hw.frequency_hz == 100
    # Ordinal 0 of the selection "1" is card 7, and the curve is keyed on that card.
    assert hw.uuids == {0: "ascend-7"} and hw.missing == ()
    assert "AIC/AIV PMU 100 Hz" in hw.source and "AIC_DAT_QOS 10000 Hz" in hw.source
    assert len(hw.samples[0]) == 505
    assert data.session_start_unix_ns == 1_000_000_000


def test_read_skips_a_device_the_run_was_not_given(tmp_path):
    _collection(tmp_path, device="device_9")
    data = Ascend().read(tmp_path, P, "1")
    # The dispatch is still reported (its ordinal is unknown), but no curve is attributed.
    assert data.hardware is None


def test_read_without_a_collection_says_so(tmp_path):
    with pytest.raises(ValueError, match="no msprof collection"):
        Ascend().read(tmp_path, P, "1")


def test_the_mark_bounds_the_traced_range(tmp_path):
    _collection(tmp_path)
    run = tmp_path / "run"
    (run / "raw").mkdir(parents=True)
    mark = run / "mark.start.4242"
    mark.touch()
    # A mark after the dispatch excludes it: warm-up work is not the counted range.
    os.utime(mark, ns=(0, 2_000_000_000))
    data = Ascend().read(run / "raw", P, "1", output_dir=tmp_path)
    assert len(data.kernels) == 0


# --- the aligner and the figure read each curve at its own rate ---------------


def _mixed_samples() -> np.ndarray:
    """Two curves on one grid: 5 slow points and 500 fast ones, as the reader emits."""
    times = sorted([*TICKS, *QOS_TIMES])
    arr = np.zeros(len(times), dtype=[
        ("time", "<i8"), ("aic_mac_ratio", "<f8"), ("memory_bw_pct", "<f8"),
    ])
    arr["time"] = [t - LO for t in times]
    slow = np.isin(arr["time"], [t - LO for t in TICKS])
    arr["aic_mac_ratio"] = np.where(slow, 50.0, np.nan)
    arr["memory_bw_pct"] = np.where(slow, np.nan, 2.5)
    return arr


def _timeline(span_ns: int):
    from weaveprof.model import Timeline
    warps = np.zeros(1, dtype=[
        ("segment", "<i8"), ("cta", "<i8"), ("warp", "<i8"), ("sm", "<i8"),
        ("start", "<f8"), ("end", "<f8"), ("closed", "<i8"), ("lost", "<i8"),
        ("records", "<i8"), ("launches", "<i8"), ("flags", "<i8"), ("stale", "<i8"),
        ("start_cycles", "<i8"), ("rate", "<f8"), ("rate_from", "<i8"),
    ])
    warps["end"] = span_ns
    warps["rate_from"] = 0
    return Timeline(
        warps_per_cta=1, warps=warps, spans={}, nested=np.zeros(0, dtype=[
            ("ref", "<i8"), ("segment", "<i8"), ("start", "<f8"), ("end", "<f8"),
            ("parent", "<i8"),
        ]), refs=(), issues={}, unpaired={}, out_of_order=0, unknown_tags=0,
        waits_without_issue={}, first_out_of_order=None, back_to_back_issues={},
        grid=(0, 0, 0), block=(0, 0, 0), n_segments=1, dynamic_shared=None,
    )


def test_alignment_reports_each_curves_own_samples_and_rate():
    arr = _mixed_samples()
    aligned, block = decode.align_hardware(
        _timeline(HI - LO), (0, HI - LO), arr, "msprof",
    )
    assert block["available"] and block["alignment_confidence"] == "ok"
    assert block["samples_in_window"] == 505
    assert block["curves"]["aic_mac_ratio"] == {"mean": 50.0, "peak": 50.0}
    assert block["curves"]["memory_bw_pct"] == {"mean": 2.5, "peak": 2.5}
    sampling = block["curve_sampling"]
    assert sampling["aic_mac_ratio"]["samples"] == 5
    assert sampling["aic_mac_ratio"]["rate_hz"] == 100
    assert sampling["memory_bw_pct"]["samples"] == 500
    assert sampling["memory_bw_pct"]["rate_hz"] == 10_000


def test_a_region_weights_only_the_samples_of_the_curve_it_reads():
    from weaveprof.model import Timeline
    arr = _mixed_samples()
    span = np.zeros(2, dtype=[
        ("segment", "<i8"), ("start", "<f8"), ("end", "<f8"), ("parent", "<i8"),
    ])
    span["start"] = [0.0, 20_000_000.0]
    span["end"] = [10_000_000.0, 30_000_000.0]
    tl = _timeline(HI - LO)
    tl = Timeline(
        **{**tl.__dict__, "spans": {"/regions/0": span}, "refs": ("/regions/0",)}
    )
    aligned, _block = decode.align_hardware(tl, (0, HI - LO), arr, "msprof")
    found = decode.region_hardware(tl, aligned)
    # The slow curve has one point in each region; the fast one has ~100 per region.
    assert found["/regions/0"]["aic_mac_ratio"] == 50.0
    assert found["/regions/0"]["memory_bw_pct"] == 2.5


def test_the_figure_connects_each_curve_through_its_own_measured_points():
    from weaveprof.export import figure
    from weaveprof.export._power import _distinct_rates
    arr = _mixed_samples()
    curves = (
        SimpleNamespace(name="aic_mac_ratio", label="24 AIC Cube %", short="AIC Cube"),
        SimpleNamespace(name="memory_bw_pct", label="HBM Bandwidth %", short="HBM R+W"),
    )
    prepared = {
        c.name: c for c in figure._prepare_hardware_curves(arr, curves, span=(0.0, 50_000.0))
    }
    slow, fast = prepared["aic_mac_ratio"], prepared["memory_bw_pct"]
    assert len(slow.times_us) == 5 and np.isfinite(slow.values).all()
    assert len(fast.times_us) == 500 and np.isfinite(fast.values).all()
    assert slow.sample_rate_hz == pytest.approx(100.0)
    assert fast.sample_rate_hz == pytest.approx(10_000.0)
    assert slow.mean == pytest.approx(50.0) and fast.peak == pytest.approx(2.5)
    # The grid has 505 rows; each curve counts only its own measured points.
    assert slow.sample_count == 5 and fast.sample_count == 500
    assert _distinct_rates([slow, fast]) == [100, 10_000]


def test_a_mixed_rate_panel_names_every_curves_rate(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from weaveprof.export import figure
    from weaveprof.export._power import _format_rate_hz
    arr = _mixed_samples()
    curves = (
        SimpleNamespace(name="aic_mac_ratio", label="24 AIC Cube %", short="AIC Cube"),
        SimpleNamespace(name="memory_bw_pct", label="HBM Bandwidth %", short="HBM R+W"),
    )
    prepared = figure._prepare_hardware_curves(arr, curves, span=(0.0, 50_000.0))
    fig = Figure()
    ax = fig.add_subplot(111)
    figure._draw_curves(ax, prepared, (0.0, 50_000.0), mixed_rates=True)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "24 AIC Cube % · 100 Hz" in labels
    assert "HBM Bandwidth % · 10 kHz" in labels
    # One rate for all of them would claim the slow curve was sampled 100x faster.
    assert _format_rate_hz(100.0) == "100 Hz"
    assert _format_rate_hz(10_000.0) == "10 kHz"


def test_a_single_rate_panel_keeps_its_labels(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from weaveprof.export import figure
    arr = np.zeros(3, dtype=[("time", "<i8"), ("aic_mac_ratio", "<f8")])
    arr["time"] = [0, 10_000_000, 20_000_000]
    arr["aic_mac_ratio"] = [10.0, 20.0, 30.0]
    curves = (SimpleNamespace(name="aic_mac_ratio", label="24 AIC Cube %", short="AIC Cube"),)
    prepared = figure._prepare_hardware_curves(arr, curves, span=(0.0, 20.0))
    fig = Figure()
    ax = fig.add_subplot(111)
    figure._draw_curves(ax, prepared, (0.0, 20.0), mixed_rates=False)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["24 AIC Cube %"]


# --- board power: lifecycle, truncation and the sensor's own semantics --------


class _FakeDcmi:
    """The driver library's one read: an instant board power in tenths of a watt."""

    def dcmi_get_device_power_info(self, card, device, ref):
        ref._obj.value = 1000
        return 0


def test_the_sampler_initialises_its_whole_lifecycle_before_starting(monkeypatch):
    monkeypatch.setattr(ascend, "_dcmi", lambda: None)
    monkeypatch.setattr(ascend, "_ask", lambda command, **kwargs: None)
    sampler = Ascend().power_sampler(
        {"ASCEND_VISIBLE_DEVICES": "6", "ASCEND_RT_VISIBLE_DEVICES": "0"}
    )
    assert sampler._devices == [(0, 6, "ascend-6")]
    assert sampler._began is None and sampler._ended is None and sampler._error is None
    assert sampler._thread is None and sampler._truncated == set()
    assert sampler._rows == {"ascend-6": []} and sampler.why is None
    sampler.close()


def test_start_returns_once_the_first_readings_are_in(monkeypatch):
    monkeypatch.setattr(ascend, "_dcmi", _FakeDcmi)
    sampler = ascend._PowerSampler([(0, 6, "ascend-rt-0")], interval_s=30.0)
    began = time.monotonic()
    sampler.start()
    # Readiness is the first whole pass, not the worker's end: a run never waits out
    # the initialization timeout to learn its sensor is working.
    assert time.monotonic() - began < 10.0
    assert sampler.why is None and len(sampler._rows["ascend-rt-0"]) >= 1
    data = sampler.stop()
    sampler.close()
    assert data is not None and data.complete is True


def test_a_sampler_with_no_device_says_why_and_returns_nothing():
    sampler = ascend._PowerSampler([], interval_s=0.02)
    assert sampler.why and "no device" in sampler.why
    sampler.start()
    assert sampler.stop() is None
    sampler.close()


def test_an_unknown_card_is_never_polled_as_card_zero(monkeypatch):
    asked = []
    monkeypatch.setattr(ascend, "_dcmi", lambda: None)
    monkeypatch.setattr(ascend, "_common", lambda card: asked.append(card) or {})
    sampler = ascend._PowerSampler([(0, -1, "ascend-rt-0")], interval_s=0.01)
    sampler.start()
    data = sampler.stop()
    sampler.close()
    assert data is None and asked == []


def test_truncation_is_reported_as_incomplete_with_a_note(monkeypatch):
    monkeypatch.setattr(ascend, "_dcmi", _FakeDcmi)
    monkeypatch.setattr(ascend, "POWER_MAX_ROWS", 3)
    sampler = ascend._PowerSampler([(0, 6, "ascend-rt-0")], interval_s=0.001)
    sampler.start()
    sampler._stop.wait(0.05)
    data = sampler.stop()
    sampler.close()
    assert data is not None
    assert data.complete is False and data.truncated_uuids == frozenset({"ascend-rt-0"})
    assert "row capacity 3 reached" in data.note
    assert len(data.samples["ascend-rt-0"]) == 3


def test_the_sensor_kind_follows_the_readings_not_a_hardcoded_word(monkeypatch):
    monkeypatch.setattr(ascend, "_dcmi", lambda: None)
    monkeypatch.setattr(ascend, "_common", lambda card: {"NPU Real-time Power(W)": "98.6"})
    sampler = ascend._PowerSampler([(0, 7, "ascend-rt-0")], interval_s=0.001)
    # The CLI round trip cannot resolve a kernel, so its poll floor is half a second.
    assert sampler.interval_s >= ascend.SMI_MIN_INTERVAL_S
    assert "npu-smi" in sampler._source
    sampler.interval_s = 0.001  # the test does not wait out the real poll floor
    sampler.start()
    sampler._stop.wait(0.02)
    data = sampler.stop()
    sampler.close()
    assert data is not None
    assert data.sensor_kinds["ascend-rt-0"] == "instant"
    assert "npu-smi" in data.sources["ascend-rt-0"]
    assert data.names["ascend-rt-0"] == "Ascend NPU 7"
    assert data.capture_window_mono_ns is not None
    # Without a verified refresh period no in-window curve may be claimed.
    assert data.min_refresh_by_uuid == {}


def test_the_driver_library_is_the_instant_sensor(monkeypatch):
    monkeypatch.setattr(ascend, "_dcmi", _FakeDcmi)
    sampler = ascend._PowerSampler(
        [(0, 7, "ascend-rt-0")], interval_s=0.001, min_refresh_ns=1_000_000
    )
    assert sampler.interval_s == 0.001 and "DCMI" in sampler._source
    sampler.start()
    sampler._stop.wait(0.02)
    data = sampler.stop()
    sampler.close()
    assert data is not None and data.complete is True
    assert data.sensor_kinds["ascend-rt-0"] == "instant"
    assert data.min_refresh_by_uuid == {"ascend-rt-0": 1_000_000}
    assert ">=1 ms refresh" in data.sources["ascend-rt-0"]
    rows = data.samples["ascend-rt-0"]
    assert (rows["power_w"] == 100.0).all() and (rows["sensor_code"] == 1).all()
    assert (rows["query_ns"] >= 0).all()


def test_a_thread_error_is_reported_and_not_hidden(monkeypatch):
    monkeypatch.setattr(ascend, "_dcmi", lambda: None)

    def explodes(card):
        raise RuntimeError("sensor went away")

    monkeypatch.setattr(ascend, "_common", explodes)
    sampler = ascend._PowerSampler([(0, 7, "ascend-rt-0")], interval_s=0.001)
    sampler.start()
    data = sampler.stop()
    sampler.close()
    assert data is None
    assert "sensor went away" in (sampler.why or "")


def test_the_power_scope_widens_only_by_dropping_the_restriction():
    vendor = Ascend()
    env = {"ASCEND_RT_VISIBLE_DEVICES": "1", "ASCEND_VISIBLE_DEVICES": "6,7"}
    assert vendor.power_scope(env) == env
    wide = vendor.power_scope(env, wide=True)
    assert "ASCEND_RT_VISIBLE_DEVICES" not in wide and wide["WEAVEPROF_HW_DEVICES"] == "all"


# --- the collector command and the mode contract ------------------------------


def _collector_argv(tmp_path, monkeypatch, *, trace_only):
    """Run the collector command against a stand-in collector and return its argv."""
    script = tmp_path / "msprof"
    script.write_text(
        "#!/usr/bin/env python3\nimport json,os,sys\n"
        "open(os.environ['WP_ARGV_OUT'],'w').write(json.dumps(sys.argv[1:]))\n"
    )
    script.chmod(0o755)
    out = tmp_path / "argv.json"
    monkeypatch.setenv(ascend.MSPROF_ENV, str(script))
    monkeypatch.setenv("WP_ARGV_OUT", str(out))
    dest = tmp_path / "coll"
    cmd = Ascend().collector_command(
        None, trace_only, {}, tmp_path / "raw", P, output_dir=dest
    )
    done = subprocess.run([*cmd, "/bin/true"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(out.read_text()), dest


def test_the_collector_command_samples_and_wraps_the_application(tmp_path, monkeypatch):
    argv, dest = _collector_argv(tmp_path, monkeypatch, trace_only=False)
    assert f"--output={dest}" in argv
    assert "--aic-mode=sample-based" in argv and "--aic-freq=100" in argv
    assert f"--aic-metrics={P.metric_set}" in argv
    assert "--sys-hardware-mem=on" in argv and "--sys-hardware-mem-freq=100" in argv
    app = next(a for a in argv if a.startswith("--application="))
    # The harness argv is quoted into one script, not split on the collector's whitespace.
    assert app == f"--application=bash {dest / 'wp_app.sh'}"
    assert "exec /bin/true" in (dest / "wp_app.sh").read_text()


def test_a_trace_only_run_does_not_ask_for_counters(tmp_path, monkeypatch):
    argv, _dest = _collector_argv(tmp_path, monkeypatch, trace_only=True)
    assert "--aic-mode=task-based" in argv
    assert not any(a.startswith("--aic-metrics") for a in argv)
    assert not any(a.startswith("--sys-hardware-mem") for a in argv)


def test_the_frequency_override_is_clamped_to_what_the_sampler_accepts():
    assert Ascend().effective_frequency_hz(P, [], {}, 500) == 100
    assert Ascend().effective_frequency_hz(P, [], {}, 20) == 20
    assert Ascend().effective_frequency_hz(P, [], {}) == 100


def test_the_mode_contract_refuses_elevation(monkeypatch):
    monkeypatch.setattr(ascend, "_msprof", lambda: "/usr/local/bin/msprof")
    from weaveprof.formats.vocab import HardwareMode
    assert Ascend().available(HardwareMode.DIRECT, P)[0] is True
    ok, why = Ascend().available(HardwareMode.SUDO, P)
    assert ok is False and "sudo" in why
    monkeypatch.setattr(ascend, "_msprof", lambda: None)
    ok, why = Ascend().available(HardwareMode.DIRECT, P)
    assert ok is False and "not on PATH" in why
    assert Ascend().check_metric_set(P)["supported"] is False


# --- device code, recorder, frontend and the run-once backend -----------------


def test_probe_tags_are_recovered_from_move_immediates():
    text = b"".join(struct.pack("<I", 0x07200000 | i) for i in (1, 2, 3))
    tags = _scan_tags(text)
    assert {1, 2, 3, 0x80000001, 0x80000002, 0x80000003} <= tags


def test_the_recorder_emits_the_constants_and_the_mix_lanes():
    text = ascend_c.text(
        counting=False, n_segments=72, launch=0, segment_log2=5, warps_per_cta=3,
        lanes_per_block=3,
    )
    assert "#define WP_NSEGMENTS 72u" in text and "#define WP_WARPS_PER_CTA 3u" in text
    assert "#define WP_MIX 1" in text and "#define WP_MIX_AIV 2u" in text
    assert "#define WP_SEGMENT_MASK 31" in text and "WP_RECORDER_ASCEND_H" in text
    counting = ascend_c.text(
        counting=True, n_segments=72, launch=0, segment_log2=0, warps_per_cta=1,
        lanes_per_block=3,
    )
    assert "#define WP_COUNT_ONLY 1" in counting and "#define WP_WARPS_PER_CTA 3u" in counting


def test_the_recorder_names_physical_cube_and_vector_cores_apart():
    header = ascend_c.header()
    assert "#ifndef WP_BUF" in header and "WP_KERNEL_SCOPE()" in header
    assert "get_subblockid()" in header and "get_block_num()" in header
    assert "dcci" in header and "get_sys_cnt" in header
    # The lost counter is exact: a record that does not fit is counted, never written.
    assert "WP_LOST_WORD_OFF" in header and "WP_HAS_ROOM_" in header


def test_the_frontend_reads_asc_and_instruments_it(tmp_path):
    import hashlib
    fe = get("ascend_c")
    assert fe.name == "ascend_c" and ".asc" in fe.suffixes
    assert for_sources(["k.asc"]).name == "ascend_c"
    kernel = (
        b'extern "C" __global__ __aicore__ void kern(__gm__ uint64_t* wp_rec, __gm__ float* x) {\n'
        b"    for (int t = 0; t < 4; ++t) {\n"
        b"        x[t] = x[t] * 2.0f;\n"
        b"    }\n"
        b"}\n"
    )
    src = tmp_path / "src"
    src.mkdir()
    (src / "k.asc").write_bytes(kernel)
    probe = ProbeSpec.model_validate({
        "kernel": "kern",
        "sources": {"k.asc": "sha256:" + hashlib.sha256(kernel).hexdigest()},
        "regions": [{"name": "compute", "file": "k.asc", "lines": [3, 3]}],
    })
    plan = fe.plan(probe, src)
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "k.asc").write_bytes(kernel)
    fe.write(plan, copy, RecorderConstants(False, 8, 0, 4, 1, lanes_per_block=3))
    text = (copy / "k.asc").read_text()
    assert "#define WP_BUF wp_rec" in text and "WP_KERNEL_SCOPE();" in text
    assert "WP_REC(1);" in text and "WP_REC(0x80000002);" in text
    assert _buffer_argument(kernel, "kern") == "wp_rec"


def test_the_acl_backend_is_registered_and_unknown_ones_are_refused(tmp_path):
    assert "acl" in runonce._BACKEND_BUILDERS
    with pytest.raises(runonce.RunOnceError, match="unknown runonce backend"):
        runonce.build(tmp_path, backend="no-such-backend")
    assert runonce.buffer_ptr() is None


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_the_acl_core_owns_its_mapping_and_keeps_the_first_error(tmp_path):
    """Against a stand-in runtime: a forked child is refused, a failed step unwinds in
    reverse order, and the first error survives a cleanup that fails too."""
    data = Path(__file__).parent.parent / "data" / "runonce"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-o", str(tmp_path / "libascendcl.so"),
         str(data / "fake_ascendcl.c")],
        check=True,
    )
    program = tmp_path / "try_acl"
    subprocess.run(
        ["cc", "-std=gnu99", "-o", str(program), str(data / "try_acl.c"),
         str(Path(runonce.__file__).with_name("wp_runonce_acl.c")), "-ldl"],
        check=True,
    )
    env = {
        k: v for k, v in os.environ.items()
        if k not in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES")
    } | {"LD_LIBRARY_PATH": str(tmp_path)}
    done = subprocess.run([str(program)], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    out = done.stdout
    assert "open=0 ordinal=0 uuid=ascend-0" in out
    # The memset failed with 5 and the free with 9: the caller hears about the 5.
    assert "map_fail=5 msg=aclrtMemset returned 5" in out
    assert "map_retry=0 base_nonzero=1" in out
    assert "child_zero=1" in out and "forked child" in out
    assert "child_read=1" in out and "child_unmap=1" in out and "child_base_zero=1" in out
    assert "parent_zero=0 base_nonzero=1" in out
    assert "read_oob=1 msg=read outside the record buffer" in out
    assert "unmap=0 base_zero=1" in out
    # The failed map freed what it had allocated, and the final unmap freed the rest.
    assert done.stderr.count("[fake runtime] free") == 2


# --- the audit's counterexamples: each one is a fabrication the reader must refuse --


def _elf64(functions: list[tuple[str, bytes]]) -> bytes:
    """A little-endian ELF64 device image whose symbols carry real function bounds."""
    text = b"".join(body for _name, body in functions)
    strtab, offsets = b"\0", []
    for name, _body in functions:
        offsets.append(len(strtab))
        strtab += name.encode() + b"\0"
    shstr, name_offsets = b"\0", []
    for name in (".text", ".symtab", ".strtab", ".shstrtab"):
        name_offsets.append(len(shstr))
        shstr += name.encode() + b"\0"
    symtab = b"\0" * 24  # the null symbol
    value = 0
    for (_name, body), off in zip(functions, offsets, strict=True):
        symtab += struct.pack("<IBBHQQ", off, 0x12, 0, 1, value, len(body))
        value += len(body)
    text_off = 64
    sym_off = text_off + len(text)
    str_off = sym_off + len(symtab)
    shstr_off = str_off + len(strtab)
    sh_off = (shstr_off + len(shstr) + 7) // 8 * 8
    headers = [struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    for name_off, kind, addr, off, size, entsize in (
        (name_offsets[0], 1, 0, text_off, len(text), 0),
        (name_offsets[1], 2, 0, sym_off, len(symtab), 24),
        (name_offsets[2], 3, 0, str_off, len(strtab), 0),
        (name_offsets[3], 3, 0, shstr_off, len(shstr), 0),
    ):
        headers.append(struct.pack(
            "<IIQQQQIIQQ", name_off, kind, 0, addr, off, size, 0, 0, 1, entsize,
        ))
    header = struct.pack(
        "<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01" + b"\0" * 9,
        1, 0, 1, 0, 0, sh_off, 0, 64, 0, 0, 64, len(headers), 4,
    )
    body = text + symtab + strtab + shstr
    return header + body + b"\0" * (sh_off - 64 - len(body)) + b"".join(headers)


def _fake_device(monkeypatch, image: bytes, tmp_path: Path, disasm=None):
    path = tmp_path / "device.elf"
    path.write_bytes(image)

    @contextmanager
    def extract(file, objcopy):
        yield path

    monkeypatch.setattr(ascend, "_ccec_tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(ascend, "_device_elf_path", extract)
    monkeypatch.setattr(ascend, "_disassemble", lambda device, objdump: disasm or {})
    return path


def test_a_function_without_probes_never_receives_anothers_tags(tmp_path, monkeypatch):
    """Two functions in one .text; only A holds probes. B must report none."""
    a = b"".join(struct.pack("<I", 0x07200000 | t) for t in (1, 2, 3))
    b = struct.pack("<I", 0x02000000) * 6  # no move-immediate word at all
    _fake_device(monkeypatch, _elf64([("kern_a", a), ("kern_b", b)]), tmp_path)
    found = {i.name: i for i in Ascend().read_binaries([tmp_path / "libk.so"])}
    assert set(found) == {"kern_a", "kern_b"}
    assert {1, 2, 3, 0x80000001, 0x80000002, 0x80000003} <= found["kern_a"].probes
    assert found["kern_b"].probes == frozenset()
    # The whole-section scan would have handed B every one of A's tags.
    assert _scan_tags(a + b) == found["kern_a"].probes


def test_unmeasured_resources_are_none_and_occupancy_discloses_them(tmp_path, monkeypatch):
    """No register/shared metadata in the image: None, never a fabricated 0 == 0."""
    from weaveprof import checks

    body = struct.pack("<I", 0x07200001)
    _fake_device(monkeypatch, _elf64([("kern", body)]), tmp_path)
    (instance,) = Ascend().read_binaries([tmp_path / "libk.so"])
    assert instance.registers is None and instance.shared is None
    launch = dc_replace(_timeline(1000), block=(1, 1, 1), dynamic_shared=0)
    found = checks.occupancy(checks.Evidence(
        probe=None, plan=None, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}), records={"0": launch},
        platform=P, kernel=(instance, instance),
    ))
    assert found.passed
    assert found.summary["registers"] == {"orig": None, "inst": None}
    assert found.summary["shared"] == {"orig": None, "inst": None}
    assert found.summary["resource_evidence"] == {
        "registers": "not_reported_by_toolchain", "shared": "not_reported_by_toolchain",
    }
    # Residency rests on the architecture's own limits, and the summary says so.
    assert found.summary["limits_applied"]["orig"] == ["ctas", "threads"]
    assert "not by a measured resource" in found.summary["resource_note"]
    # A measured zero is a different claim and is still reported as measured.
    measured = dc_replace(instance, registers=0, shared=0)
    both = checks.occupancy(checks.Evidence(
        probe=None, plan=None, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}), records={"0": launch},
        platform=P, kernel=(measured, measured),
    ))
    assert both.summary["resource_evidence"] == {
        "registers": "measured", "shared": "measured",
    }
    assert "resource_note" not in both.summary


def test_an_unsorted_device_selection_never_swaps_the_cards_power(monkeypatch):
    """ASCEND_VISIBLE_DEVICES=4,7 with ASCEND_RT_VISIBLE_DEVICES=1,0: ordinal 0 is card 7."""
    monkeypatch.setattr(ascend, "_dcmi", lambda: None)
    monkeypatch.setattr(ascend, "_ask", lambda command, **kwargs: None)
    env = {"ASCEND_VISIBLE_DEVICES": "4,7", "ASCEND_RT_VISIBLE_DEVICES": "1,0"}
    assert _runtime_devices(env) == [(0, 7, "ascend-7"), (1, 4, "ascend-4")]
    wide = Ascend().power_sampler(env | {"WEAVEPROF_HW_DEVICES": "all"})
    assert {o: c for o, c, _u in wide._devices} == {0: 7, 1: 4}
    assert {u: c for _o, c, u in wide._devices} == {"ascend-7": 7, "ascend-4": 4}
    wide.close()
    first = Ascend().power_sampler(env)
    assert first._devices == [(0, 7, "ascend-7")]
    first.close()
    # The identity is the card's, not the ordinal's: two runs on different cards never
    # share a key, and the collector's own device number travels with it.
    (identity,) = ascend._device_identities({"ASCEND_VISIBLE_DEVICES": "4,7",
                                             "ASCEND_RT_VISIBLE_DEVICES": "1"})
    assert (identity.runtime_ordinal, identity.physical_device_id) == (0, 7)
    assert identity.collector_device_id == 1 and identity.uuid == "ascend-7"


def test_a_pmu_table_the_collection_never_wrote_is_nan_not_zero_percent(tmp_path):
    dev = _collection(tmp_path)
    con = sqlite3.connect(dev / "sqlite" / "aicore.db")
    con.execute("drop table r416")
    con.commit()
    con.close()
    rows = ascend._aic_samples(dev, LO, HI, 10_000_000)
    assert rows
    # The cube ratio needs r416 + r417; one of them was never collected, so the ratio
    # is unknown - a 0.0 here would plot a measured 0% cube utilisation.
    assert all(math.isnan(v["aic_mac"]) for _t, v in rows)
    assert all(v["aic_scalar"] == pytest.approx(0.05) for _t, v in rows)
    assert all(v["aic_mte2"] == pytest.approx(0.1) for _t, v in rows)


def test_a_dispatch_outside_the_target_window_is_refused_not_placed():
    samples = np.zeros(2, dtype=[("time", "<i8"), ("sm_active_pct", "<f8")])
    samples["time"] = [110, 300]
    samples["sm_active_pct"] = [40.0, 90.0]
    aligned, block = decode.align_hardware(
        None, (100, 200), samples, "collector", resolution="per_dispatch",
    )
    assert block["available"] and block["alignment_confidence"] == "ok"
    assert aligned["time"].tolist() == [10]
    assert block["samples_in_window"] == 1 and block["samples_out_of_window"] == 1
    assert block["curves"]["sm_active_pct"]["peak"] == 40.0
    # Nothing in the window: not collected, never an empty "ok".
    none, block2 = decode.align_hardware(
        None, (100, 200), samples[1:], "collector", resolution="per_dispatch",
    )
    assert none is None and not block2["available"] and block2["not_collected"]
    # Two rows in the window naming different devices: the launch is not identified.
    amb = np.zeros(2, dtype=[("time", "<i8"), ("device", "<i8"), ("sm_active_pct", "<f8")])
    amb["time"], amb["device"], amb["sm_active_pct"] = [110, 150], [0, 1], [40.0, 50.0]
    none3, block3 = decode.align_hardware(
        None, (100, 200), amb, "collector", resolution="per_dispatch",
    )
    assert none3 is None and block3["alignment_confidence"] == "rejected"
    assert "ambiguous per-dispatch identity" in block3["why"]


def test_a_slow_curves_sample_count_never_inherits_the_fast_sensors_grid():
    from weaveprof.export import figure

    n_fast, n_slow = 2500, 25
    arr = np.zeros(n_fast, dtype=[
        ("time", "<i8"), ("memory_bw_pct", "<f8"), ("aic_mac_ratio", "<f8"),
    ])
    arr["time"] = np.arange(n_fast, dtype=np.int64) * 100_000  # 10 kHz
    arr["memory_bw_pct"] = 2.5
    arr["aic_mac_ratio"] = np.nan
    arr["aic_mac_ratio"][np.arange(n_slow) * (n_fast // n_slow)] = 50.0  # 100 Hz
    curves = (
        SimpleNamespace(name="aic_mac_ratio", label="24 AIC Cube %", short="AIC Cube"),
        SimpleNamespace(name="memory_bw_pct", label="HBM Bandwidth %", short="HBM R+W"),
    )
    prepared = {c.name: c for c in figure._prepare_hardware_curves(arr, curves)}
    assert prepared["aic_mac_ratio"].sample_count == n_slow
    assert prepared["memory_bw_pct"].sample_count == n_fast
    assert prepared["aic_mac_ratio"].sample_rate_hz == pytest.approx(100.0)
    assert prepared["memory_bw_pct"].sample_rate_hz == pytest.approx(10_000.0)


def test_the_hbm_fallback_without_a_clock_table_refuses_a_zero_offset(tmp_path):
    dev = _collection(tmp_path, qos_value=0.0)
    (dev / "sqlite" / "time.db").unlink()
    rows, label = _bandwidth_samples(dev, LO, HI)
    # The HBM sensor counts on the device clock; without the mapping its samples would
    # land ~37 s away from the kernel, so they are refused instead of shifted by zero.
    assert rows == [] and "no device/host clock mapping table" in label
    assert "not collected" in label


def test_the_disassembler_gives_each_function_its_own_instructions():
    text = (
        "device.elf:\tfile format elf64-hiipu\n\n"
        "Disassembly of section .text:\n\n"
        "0000000000000000 <kern_a>:\n"
        "       0: 07200001    \tmov\tr0, #1\n"
        "       4: 40000000    \tcube_mmad\tm0, m1\n"
        "       8: 02000000    \tadd\tr1, r2\n"
        "       c: 10000000    \tb\t0x4\n"
        "0000000000000010 <kern_b>:\n"
        "      10: 02000000    \tadd\tr1, r2\n"
    )
    found = ascend._parse_disassembly(text)
    assert found["kern_a"][0] == {"mov": 1, "cube_mmad": 1, "add": 1, "b": 1}
    assert found["kern_b"][0] == {"add": 1}
    code = found["kern_a"][1]
    assert [op.mnemonic for op in code] == ["mov", "cube_mmad", "add", "b"]
    # The backward branch covers 0x4..0xc: those instructions are in a loop.
    assert [op.in_loop for op in code] == [False, True, True, True]
    assert found["kern_b"][1][0].in_loop is False


def test_a_target_the_disassembler_cannot_decode_reports_no_instructions():
    text = (
        "0000000000000000 <kern_a>:\n"
        "       0: <not available>\n"
        "       4: <not available>\n"
    )
    # A missing decoder is not an empty function: no counts, so the structure check
    # reports missing evidence rather than comparing two zeroes nobody measured.
    assert ascend._parse_disassembly(text) == {}


def test_a_not_available_marker_beside_the_machine_code_column_is_not_a_mnemonic():
    """Astra R4 P0-1: with the raw bytes printed first, the marker sits in the second
    tab column; parsing it as a mnemonic fabricated a measured `{"<not": 1}`."""
    text = "0000 <k>:\n  0: 00 00 00 00\t<not available>\n"
    assert ascend._parse_disassembly(text) == {}
    # One decoded word does not rescue a function the decoder gave up on mid-body.
    mixed = (
        "0000 <k>:\n"
        "  0: 07200001\tmov\tr0, #1\n"
        "  4: 00 00 00 00\t<not available>\n"
    )
    assert ascend._parse_disassembly(mixed) == {}
    # Leading whitespace before the marker, and an empty mnemonic column, are the same
    # missing decoder, never instructions.
    assert ascend._parse_disassembly("0000 <k>:\n  0: \t<not available>\n") == {}
    assert ascend._parse_disassembly("0000 <k>:\n  0: 00 00 00 00\t\n") == {}


def test_an_undecodable_function_is_never_reported_as_disassembled():
    """The structure gate's instruction_evidence follows what the parser really decoded:
    a function left out for a missing decoder is `unavailable`, never `disassembled`."""
    from tests.unit.test_decode import PLAN
    from weaveprof import checks
    from weaveprof.model import Instance

    text = "0000 <k>:\n  0: 00 00 00 00\t<not available>\n"
    counts, code = ascend._parse_disassembly(text).get("k", ({}, ()))
    assert counts == {} and "<not" not in counts
    instance = Instance(Path("k.o"), "k", "dav-c220", None, None, counts, frozenset(), code)
    launch = dc_replace(_timeline(1000), block=(1, 1, 1), dynamic_shared=0)
    found = checks.structure(checks.Evidence(
        probe=None, plan=PLAN, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}), records={"0": launch},
        platform=P, kernel=(instance, instance),
    ))
    assert found.summary["instruction_evidence"] == "unavailable"
    assert found.summary["coverage"] == "none"


def test_an_image_without_function_bounds_yields_no_instance_to_gate_on(tmp_path, monkeypatch):
    """No symbol table: there is no way to say which function holds a probe, so the
    reader returns nothing and the structure gate rejects the run instead of guessing
    one function and handing it the whole section's tags."""
    image = bytearray(_elf64([("kern", struct.pack("<I", 0x07200001))]))
    shoff, = struct.unpack_from("<Q", image, 0x28)
    entsize, _num, strndx = struct.unpack_from("<HHH", image, 0x3A)
    sh = struct.unpack_from("<IIQQQQIIQQ", image, shoff + strndx * entsize)
    names = bytes(image[sh[4]:sh[4] + sh[5]]).replace(b".symtab", b".nosym\0")
    image[sh[4]:sh[4] + sh[5]] = names
    _fake_device(monkeypatch, bytes(image), tmp_path)
    assert ascend._elf_functions(bytes(image)) == []
    assert Ascend().read_binaries([tmp_path / "libk.so"]) == ()


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_the_acl_core_keeps_the_device_the_target_already_chose(tmp_path):
    data = Path(__file__).parent.parent / "data" / "runonce"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-o", str(tmp_path / "libascendcl.so"),
         str(data / "fake_ascendcl.c")],
        check=True,
    )
    program = tmp_path / "try_acl"
    subprocess.run(
        ["cc", "-std=gnu99", "-o", str(program), str(data / "try_acl.c"),
         str(Path(runonce.__file__).with_name("wp_runonce_acl.c")), "-ldl"],
        check=True,
    )
    base = {
        k: v for k, v in os.environ.items()
        if k not in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES")
    } | {"LD_LIBRARY_PATH": str(tmp_path)}

    def run(extra):
        done = subprocess.run([str(program)], env=base | extra, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return done.stdout, done.stderr

    # The target chose card 3: the core must not move the run onto card 0.
    out, err = run({"WP_FAKE_DEVICE": "3"})
    assert "open=0 ordinal=3 uuid=ascend-3" in out
    assert "set_device" not in err
    # No device chosen yet: the core sets the first one and reports its physical card.
    out, err = run({"WP_FAKE_DEVICE": "2", "WP_FAKE_GETDEVICE": "1",
                    "WP_FAKE_GETDEVICE_ONCE": "1"})
    assert "open=0 ordinal=2 uuid=ascend-2" in out
    assert "set_device=0" in err
    # The uuid is the physical card the selection names, never the runtime ordinal:
    # ordinal 0 of "1,0" over "4,7" is card 7, and the power sampler keys on card 7.
    out, _err = run({"WP_FAKE_DEVICE": "0", "ASCEND_VISIBLE_DEVICES": "4,7",
                     "ASCEND_RT_VISIBLE_DEVICES": "1,0"})
    assert "open=0 ordinal=0 uuid=ascend-7" in out
    # An ordinal naming no card of the list is unknown, never card 0.
    out, _err = run({"WP_FAKE_DEVICE": "5", "ASCEND_VISIBLE_DEVICES": "4,7",
                     "ASCEND_RT_VISIBLE_DEVICES": "0"})
    assert "open=0 ordinal=5 uuid=ascend-unknown-5" in out


# --- Astra R4 P0-2: one four-quadrant card rule, Python and compiled C alike ----


# (ASCEND_VISIBLE_DEVICES, ASCEND_RT_VISIBLE_DEVICES, runtime ordinal, expected uuid):
# both unset/empty, RT only, VISIBLE only, an unsorted selection, and both kinds of
# out-of-range index (past the card list, and past the selection's logical index).
_CARD_MATRIX = [
    (None, None, 0, "ascend-0"),
    ("", "", 0, "ascend-0"),
    (None, "1", 0, "ascend-1"),
    ("6,7", None, 0, "ascend-6"),
    ("6,7", None, 1, "ascend-7"),
    ("4,7", "1,0", 0, "ascend-7"),
    ("4,7", "1,0", 1, "ascend-4"),
    ("6", "0,1", 1, "ascend-unknown-1"),
    ("4,7", "5", 0, "ascend-unknown-0"),
]


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_python_and_the_compiled_c_core_name_one_card_the_same(tmp_path):
    """The engine's Python identity and wp_runonce_acl.c's physical_card() must agree
    byte for byte on every quadrant: a run's recorded uuid and its power samples key
    on one card, never on two different spellings of the same ordinal."""
    data = Path(__file__).parent.parent / "data" / "runonce"
    program = tmp_path / "card_uuid"
    subprocess.run(
        ["cc", "-std=gnu99", "-o", str(program), str(data / "card_uuid.c"),
         str(Path(runonce.__file__).with_name("wp_runonce_acl.c")), "-ldl"],
        check=True,
    )
    base = {
        k: v for k, v in os.environ.items()
        if k not in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES")
    }
    for visible, selected, ordinal, expected in _CARD_MATRIX:
        env = dict(base)
        for name, value in (("ASCEND_VISIBLE_DEVICES", visible),
                            ("ASCEND_RT_VISIBLE_DEVICES", selected)):
            if value is not None:
                env[name] = value
        identities = ascend._device_identities(env)
        assert ordinal < len(identities), (visible, selected, ordinal)
        py_uuid = identities[ordinal].uuid
        assert py_uuid == expected, (visible, selected, ordinal)
        done = subprocess.run(
            [str(program), str(ordinal)], env=env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        c_uuid = done.stdout.strip()
        assert c_uuid.encode() == py_uuid.encode(), (visible, selected, ordinal)


# --- Astra R4 P1-1: an unmeasured engine is never folded into a measured limit --


def test_a_mix_kernel_with_one_unmeasured_engine_is_not_reported_as_measured():
    """[32, None] folded into 32 would let occupancy call the registers measured while
    one engine of the MIX kernel reported nothing: the fold must stay None."""
    from weaveprof import checks
    from weaveprof.checks._binary import _fold_engines
    from weaveprof.model import Instance

    parts = [
        Instance(Path("k.o"), "k_mix_aic", "dav-c220", 32, 0, {"vadd": 4}, frozenset()),
        Instance(Path("k.o"), "k_mix_aiv", "dav-c220", None, 0, {"vadd": 6}, frozenset()),
    ]
    (folded,) = _fold_engines(parts, P)
    assert folded.registers is None and folded.shared == 0
    launch = dc_replace(_timeline(1000), block=(1, 1, 1), dynamic_shared=0)
    found = checks.occupancy(checks.Evidence(
        probe=None, plan=None, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}), records={"0": launch},
        platform=P, kernel=(folded, folded),
    ))
    assert found.summary["registers"] == {"orig": None, "inst": None}
    assert found.summary["resource_evidence"]["registers"] == "not_reported_by_toolchain"
    assert "not by a measured resource" in found.summary["resource_note"]


# --- Astra R4 P1-2: per-dispatch rows must name the profiled launch itself ------


def test_per_dispatch_rows_naming_another_launch_are_rejected():
    """Window [100, 200], target dispatch 7, a row at 150 naming dispatch 8: unique
    but wrong is still another launch, and its metrics are never placed."""
    samples = np.zeros(1, dtype=[
        ("time", "<i8"), ("device", "<i8"), ("dispatch_id", "<i8"), ("sm_active_pct", "<f8"),
    ])
    samples["time"], samples["device"] = [150], [0]
    samples["dispatch_id"], samples["sm_active_pct"] = [8], [40.0]
    aligned, block = decode.align_hardware(
        None, (100, 200), samples, "collector", resolution="per_dispatch",
        expected_dispatch_id=7,
    )
    assert aligned is None and block["alignment_confidence"] == "rejected"
    assert "dispatch_id 8" in block["why"] and "7" in block["why"]
    # The same rows for the launch they really name are kept.
    ok, block_ok = decode.align_hardware(
        None, (100, 200), samples, "collector", resolution="per_dispatch",
        expected_dispatch_id=8, expected_device=0,
    )
    assert ok is not None and block_ok["alignment_confidence"] == "ok"
    # A wrong device is refused the same way.
    none_dev, block_dev = decode.align_hardware(
        None, (100, 200), samples, "collector", resolution="per_dispatch",
        expected_device=1,
    )
    assert none_dev is None and block_dev["alignment_confidence"] == "rejected"
    assert "device 0" in block_dev["why"]


def test_per_dispatch_metadata_columns_are_not_metric_curves():
    """Every real metric NaN while pid / end_time / correlation_id are finite integers:
    the metadata names the row, it is not a measurement, so the capture is not_collected."""
    samples = np.zeros(1, dtype=[
        ("time", "<i8"), ("pid", "<i8"), ("end_time", "<i8"), ("dispatch_id", "<i8"),
        ("correlation_id", "<i8"), ("device", "<i8"), ("sm_active_pct", "<f8"),
    ])
    samples["time"] = [150]
    samples["pid"], samples["end_time"], samples["correlation_id"] = [4242], [200], [7]
    samples["dispatch_id"], samples["device"] = [7], [0]
    samples["sm_active_pct"] = [np.nan]
    aligned, block = decode.align_hardware(
        None, (100, 200), samples, "collector", resolution="per_dispatch",
        expected_dispatch_id=7, expected_device=0,
    )
    assert aligned is None and not block["available"]
    assert block["not_collected"] and "all NaN" in block["why"]
    assert block["dispatch_id"] == 7 and block["device"] == 0


# --- Astra R5 P1-1 / P1-2: production dispatch identity & unified reference/metadata ---


def test_per_dispatch_identity_columns_without_expected_identity_are_rejected():
    """Astra R5 P1-1 direct counterexample: a row carries dispatch_id=8, and the caller
    passes no independent expected_dispatch_id -> refused rather than trusted blindly."""
    samples = np.zeros(1, dtype=[
        ("time", "<i8"), ("device", "<i8"), ("dispatch_id", "<i8"), ("sm_active_pct", "<f8"),
    ])
    samples["time"], samples["device"] = [150], [0]
    samples["dispatch_id"], samples["sm_active_pct"] = [8], [40.0]
    aligned, block = decode.align_hardware(
        None, (100, 200), samples, "collector", resolution="per_dispatch",
    )
    assert aligned is None and block["alignment_confidence"] == "rejected"
    assert "no independent target launch" in block["why"]


def test_pipeline_hardware_wires_expected_dispatch_and_device_in_production():
    """Astra R5 P1-1 production call chain: _Call._hardware passes expected_device
    and independent launch dispatch_id into decode.align_hardware."""
    from types import SimpleNamespace

    from weaveprof.formats.vocab import HardwareMode
    from weaveprof.model import CaptureData, HardwareData
    from weaveprof.pipeline import _Call

    pipe = _Call.__new__(_Call)
    pipe.hardware = HardwareMode.DIRECT
    timeline = _timeline(100)
    processes = {
        "0": SimpleNamespace(result={"pid": 1234, "device": {"uuid": "ascend-0", "ordinal": 0}})
    }
    probe = SimpleNamespace(launch=0)

    def _run_with(row_device: int, row_did: int, launch_map: dict[tuple[int, int, int], int]):
        samples = np.zeros(1, dtype=[
            ("time", "<i8"), ("device", "<i8"), ("dispatch_id", "<i8"), ("sm_active_pct", "<f8"),
        ])
        samples["time"], samples["device"] = [150], [row_device]
        samples["dispatch_id"], samples["sm_active_pct"] = [row_did], [55.0]
        hw = HardwareData(
            source="collector",
            frequency_hz=0,
            samples={0: samples},
            uuids={0: "ascend-0"},
            missing=(),
            resolution="per_dispatch",
            launch_dispatch_ids=launch_map,
        )
        data = CaptureData(
            source="collector", visible_devices="0", kernels=np.zeros(0),
            names=(), mangled=(), hardware=hw, session_start_mono_ns=0, session_start_unix_ns=0,
        )
        return pipe._hardware(
            (processes, data), "k", {"0": timeline}, probe, None,
            windows={"0": (100, 200)},
        )["0"]

    # Wrong dispatch_id (8 vs target launch 7) is rejected by production _hardware().
    bad_did, blk_did = _run_with(0, 8, {(0, 100, 200): 7})
    assert bad_did is None and blk_did["alignment_confidence"] == "rejected"
    assert "dispatch_id 8" in blk_did["why"]
    # Missing independent launch dispatch_id is also rejected (never trusted blindly).
    no_did, blk_no = _run_with(0, 8, {})
    assert no_did is None and blk_no["alignment_confidence"] == "rejected"
    assert "no independent target launch dispatch_id" in blk_no["why"]
    # Wrong device (1 vs GPU 0) is rejected.
    bad_dev, blk_dev = _run_with(1, 7, {(0, 100, 200): 7})
    assert bad_dev is None and blk_dev["alignment_confidence"] == "rejected"
    assert "device 1" in blk_dev["why"]
    # Matching device and dispatch_id pass cleanly.
    ok, blk_ok = _run_with(0, 7, {(0, 100, 200): 7})
    assert ok is not None and blk_ok["available"] and blk_ok["alignment_confidence"] == "ok"


def test_pipeline_expected_dispatch_id_never_falls_back_across_devices():
    """Astra R6 P1: when `kernels` carries a `device` column, a matching (pid, window)
    launch on another device must never certify the target device's sample row."""
    from types import SimpleNamespace

    from weaveprof.formats.vocab import HardwareMode
    from weaveprof.model import CaptureData, HardwareData
    from weaveprof.pipeline import _Call

    pipe = _Call.__new__(_Call)
    pipe.hardware = HardwareMode.DIRECT
    timeline = _timeline(100)
    processes = {
        "0": SimpleNamespace(result={"pid": 1234, "device": {"uuid": "ascend-0", "ordinal": 0}})
    }
    probe = SimpleNamespace(launch=0)

    kdtype = np.dtype([
        ("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("dispatch_id", "<i8"),
    ])

    def _run_with_kernels(kernels: np.ndarray, row_did: int):
        samples = np.zeros(1, dtype=[
            ("time", "<i8"), ("device", "<i8"), ("dispatch_id", "<i8"), ("sm_active_pct", "<f8"),
        ])
        samples["time"], samples["device"] = [150], [0]
        samples["dispatch_id"], samples["sm_active_pct"] = [row_did], [55.0]
        hw = HardwareData(
            source="collector",
            frequency_hz=0,
            samples={0: samples},
            uuids={0: "ascend-0"},
            missing=(),
            resolution="per_dispatch",
        )
        data = CaptureData(
            source="collector", visible_devices="0", kernels=kernels,
            names=(), mangled=(), hardware=hw, session_start_mono_ns=0, session_start_unix_ns=0,
        )
        return pipe._hardware(
            (processes, data), "k", {"0": timeline}, probe, None,
            windows={"0": (100, 200)},
        )["0"]

    # Only device 1 launched at (100, 200) for pid 1234 -> device 0 must reject, never borrow did 8.
    other_dev = np.array([(1234, 1, 100, 200, 8)], dtype=kdtype)
    bad, blk_bad = _run_with_kernels(other_dev, row_did=8)
    assert bad is None and blk_bad["alignment_confidence"] == "rejected"
    assert "no independent target launch dispatch_id" in blk_bad["why"]

    # Target device 0 has unique launch did 7 alongside device 1's did 8 -> accepts did 7.
    both_devs = np.array([(1234, 1, 100, 200, 8), (1234, 0, 100, 200, 7)], dtype=kdtype)
    good, blk_good = _run_with_kernels(both_devs, row_did=7)
    assert good is not None and blk_good["available"] and blk_good["alignment_confidence"] == "ok"
    # And device 0 still rejects device 1's did 8.
    wrong, blk_wrong = _run_with_kernels(both_devs, row_did=8)
    assert wrong is None and blk_wrong["alignment_confidence"] == "rejected"
    assert "dispatch_id 8" in blk_wrong["why"] and "7" in blk_wrong["why"]


def test_reference_and_metadata_columns_never_satisfy_per_dispatch_or_time_series():
    """Astra R5 P1-2 exact counterexamples: finite reference or identity-metadata columns
    must never mask all-NaN real metrics in either per_dispatch or time_series mode."""
    pd_samples = np.zeros(1, dtype=[
        ("time", "<i8"), ("device", "<i8"), ("dispatch_id", "<i8"),
        ("sm_active_pct", "<f8"), ("ref", "<f8"),
    ])
    pd_samples["time"], pd_samples["device"], pd_samples["dispatch_id"] = [150], [0], [7]
    pd_samples["sm_active_pct"], pd_samples["ref"] = [np.nan], [100.0]
    aligned_pd, blk_pd = decode.align_hardware(
        None, (100, 200), pd_samples, "collector",
        reference_columns=("ref",), resolution="per_dispatch",
        expected_dispatch_id=7, expected_device=0,
    )
    assert aligned_pd is None and not blk_pd["available"] and blk_pd["not_collected"]
    assert blk_pd["_reference_curves"] == ("ref",)

    ts_samples = np.zeros(2, dtype=[
        ("time", "<i8"), ("pid", "<i8"), ("end_time", "<i8"), ("dispatch_id", "<i8"),
        ("correlation_id", "<i8"), ("device", "<i8"), ("sm_active_pct", "<f8"), ("ref", "<f8"),
    ])
    ts_samples["time"] = [120, 180]
    ts_samples["pid"], ts_samples["end_time"] = [4242, 4242], [200, 200]
    ts_samples["dispatch_id"], ts_samples["correlation_id"], ts_samples["device"] = (
        [7, 7], [7, 7], [0, 0]
    )
    ts_samples["sm_active_pct"], ts_samples["ref"] = [np.nan, np.nan], [100.0, 100.0]
    tl = _timeline(100)
    aligned_ts, blk_ts = decode.align_hardware(
        tl, (100, 200), ts_samples, "collector",
        reference_columns=("ref",), resolution="time_series",
        expected_dispatch_id=7, expected_device=0,
    )
    assert aligned_ts is None and not blk_ts["available"] and blk_ts["not_collected"]
    assert blk_ts["_reference_curves"] == ("ref",)

    # With a real finite measurement, metadata columns still stay out of `curves`.
    ts_samples["sm_active_pct"] = [45.0, 55.0]
    ok_ts, blk_ok = decode.align_hardware(
        tl, (100, 200), ts_samples, "collector",
        reference_columns=("ref",), resolution="time_series",
        expected_dispatch_id=7, expected_device=0,
    )
    assert ok_ts is not None and blk_ok["available"]
    assert set(blk_ok["curves"]) == {"sm_active_pct", "ref"}


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_unset_env_multi_card_ordinal_matches_c_physical_card(tmp_path):
    """With neither Ascend env var set, ordinal 5 resolves to ascend-5 in both C and Python."""
    data = Path(__file__).parent.parent / "data" / "runonce"
    program = tmp_path / "card_uuid_ord5"
    subprocess.run(
        ["cc", "-std=gnu99", "-o", str(program), str(data / "card_uuid.c"),
         str(Path(runonce.__file__).with_name("wp_runonce_acl.c")), "-ldl"],
        check=True,
    )
    base = {
        k: v for k, v in os.environ.items()
        if k not in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES")
    }
    py_id = ascend._device_identity(base, 5)
    assert py_id.uuid == "ascend-5"
    enumerated = ascend._device_identities(base, host_cards=range(8))
    assert enumerated[5].uuid == "ascend-5"
    done = subprocess.run([str(program), "5"], env=base, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == py_id.uuid
