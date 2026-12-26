"""Unit tests for Ascend SQLite QoS/HBM/PMU metrics reader and BIU overflow guard."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from weaveprof import backends
from weaveprof.backends.ascend import _metrics
from weaveprof.backends.base import HardwareCurve, Platform, UnitLimits
from weaveprof.engine.formats import artifacts, records


def _platform(metric_set: str = "BiuPerf", hz: int = 3_000_000) -> Platform:
    return Platform(
        name="910B3", vendor="ascend", archs=("dav-c220",), warp_size=1, compute_units=60,
        main_instructions=("cube_mmad",), sync_instructions=("pipe_barrier",),
        stack_instructions=("spill_st",), metric_set=metric_set, metric_frequency_hz=hz,
        curves=(
            HardwareCurve(name="aic_cube_pct", metrics=("aic_mac",), scale=100.0),
            HardwareCurve(name="memory_bw_pct", metrics=("memory_bw_gbps",), scale=0.0625),
            HardwareCurve(name="sm_clock_mhz", metrics=("aicore_mhz",), unit="mhz"),
        ),
        unit=UnitLimits(
            threads=3, ctas=1, registers=65536, register_unit=256,
            shared=262144, shared_unit=128, shared_reserved=0,
        ),
    )


def test_single_device_clock_uses_earliest_closed_segment_of_same_pid(tmp_path: Path) -> None:
    proc = tmp_path / "process-71"
    proc.mkdir()
    path = proc / artifacts.RECORDS
    raw = bytearray(records.buffer_bytes(3, 3))
    data = np.frombuffer(raw, records.RECORD, count=24).reshape(3, 8)
    np.frombuffer(raw, "<u4", count=6, offset=data.nbytes)[:] = (1, 1, 1, 3, 1, 1)
    for seg, tick in zip(data, [10_010, 10_000, 10_020], strict=True):
        seg[0] = (records.STATE_CLOSED | (5 << 32), 1, 0)
        seg[1] = (tick * 20, records.TAG_OPEN, 0)
        seg[2] = (tick, records.TAG_CLOCK, 0)
    path.write_bytes(raw)
    assert _metrics._recorded_origin(tmp_path, 71) == (10_000, True)
    assert _metrics._recorded_origin(tmp_path, 72) is None
    data[1, 2]["clock"] += 1
    path.write_bytes(raw)
    assert _metrics._recorded_origin(tmp_path, 71) is None
    path.write_bytes(raw[:-1])
    assert _metrics._recorded_origin(tmp_path, 71) is None


def test_mix_rejects_an_entire_missing_family(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(_metrics.ascend_biu, "has_biu_data", lambda _: True)
    monkeypatch.setattr(_metrics, "_biu_clock_anchor", lambda _: (100, 10_000))
    monkeypatch.setattr(
        _metrics.ascend_biu, "read_biu_perf",
        lambda *a, **kw: {"coverage": {"AIC": {"sampled": 20}}},
    )
    _, label, _, ok = _metrics.read_metric_rows(
        tmp_path, backends.load("910b3"), 6_000_000, 0, [("k", 10_000, 11_000)], 0,
        recorded_origin=(100, True),
    )
    assert not ok and "0/40 AIV" in label


def test_kernel_tasks_falls_back_to_ascend_task_db(tmp_path: Path) -> None:
    dev = tmp_path / "device_0"
    (dev / "sqlite").mkdir(parents=True)
    con = sqlite3.connect(dev / "sqlite" / "ascend_task.db")
    con.execute(
        "create table AscendTask (host_task_type text, task_id int, "
        "start_time int, duration int, device_task_type text)"
    )
    con.execute("insert into AscendTask values ('KERNEL_AICORE', 7, 1000, 2500, 'AI_CORE')")
    con.commit()
    con.close()
    assert _metrics._kernel_tasks(dev) == [("KERNEL_AICORE", 1000, 3500)]


def test_qos_bandwidth_and_hbm_missing_time_db_refusal(tmp_path: Path) -> None:
    dev = tmp_path / "device_0"
    (dev / "sqlite").mkdir(parents=True)
    (dev / "sample.json").write_text(json.dumps({"qosEvents": "0:OTHERS,1:AIC_DAT_QOS"}))
    con = sqlite3.connect(dev / "sqlite" / "qos.db")
    con.execute("create table QosBwData (timestamp int, bw1 real, bw2 real)")
    con.executemany(
        "insert into QosBwData values (?, ?, ?)",
        [(100_000, 0.0, 240_000.0), (200_000, 0.0, 320_000.0)],
    )
    con.commit()
    con.close()
    rows, lbl = _metrics._bandwidth_samples(dev, 0, 300_000)
    assert len(rows) == 2 and abs(rows[0][1]["memory_bw_gbps"] - 240.0) < 1e-6
    assert "AIC_DAT_QOS 10000 Hz (bw2)" in lbl

    dev2 = tmp_path / "device_1"
    (dev2 / "sqlite").mkdir(parents=True)
    rows2, lbl2 = _metrics._bandwidth_samples(dev2, 0, 300_000)
    assert rows2 == [] and "no device/host clock mapping table" in lbl2


def test_pipe_samples_keeps_missing_registers_nan(tmp_path: Path) -> None:
    db = tmp_path / "aicore.db"
    con = sqlite3.connect(db)
    con.execute("create table task_cyc (timestamp int, coreid int, pmucount real)")
    con.execute("create table r9 (timestamp int, coreid int, pmucount real)")
    con.executemany("insert into task_cyc values (?, ?, ?)", [(10_000_000, 0, 1000.0)])
    con.executemany("insert into r9 values (?, ?, ?)", [(10_000_000, 0, 250.0)])
    con.commit()
    con.close()
    rows = _metrics._pipe_samples(db, _metrics.AIC_REGISTERS, 0, 20_000_000, 10_000_000)
    assert len(rows) == 1
    assert np.isnan(rows[0][1]["aic_mac"])
    assert abs(rows[0][1]["aic_scalar"] - 0.25) < 1e-6


def test_biu_overflow_guard_rejects_stale_earlier_launch_when_final_launch_missing(
    tmp_path: Path, monkeypatch
) -> None:
    dev = tmp_path / "device_0"
    (dev / "data").mkdir(parents=True)
    (dev / "sqlite").mkdir(parents=True)
    (dev / "data" / "instr.group_0_aic.0.slice_0").write_bytes(b"\x00" * 64)
    con = sqlite3.connect(dev / "sqlite" / "time.db")
    con.execute("create table Time (dev_cntvct int, host_mon int)")
    con.execute("insert into Time values (1000, 1000000)")
    con.commit()
    con.close()

    monkeypatch.setattr(
        _metrics.ascend_biu,
        "read_biu_perf",
        lambda *a, **kw: {
            "period_cycles": 300,
            "nominal_hz": 6_000_000,
            "aic_rows": [(1500.0, {"aic_mac": 0.95})],
            "aiv_rows": [],
            "clock_rows": [(1500.0, {"aicore_mhz": 1800.0})],
            "aic_cores_covered": 20,
        },
    )
    arr, lbl, _rate, used_biu = _metrics.read_metric_rows(
        dev, _platform(), 6_000_000, 0, [("k", 1000, 2000), ("k", 5000, 6000)], 0
    )
    assert used_biu is False
    assert "overflowed/truncated recorded launch" in lbl
    assert len(arr) == 0


def test_biu_overflow_guard_end_to_end_unmocked_rejects_missing_second_launch(
    tmp_path: Path,
) -> None:
    """End-to-end (unmocked decoder) 2-launch / 1-burst BIU overflow guard."""
    from tests.unit.test_ascend_biu import _pack_aic_record

    dev = tmp_path / "device_0"
    (dev / "data").mkdir(parents=True)
    (dev / "sqlite").mkdir(parents=True)
    freq = 600
    (dev / "sample.json").write_text(json.dumps({"instr_profiling_freq": freq}))
    anchor_cnt, anchor_host = 1_000_000, 10_000_000_000
    con = sqlite3.connect(dev / "sqlite" / "time.db")
    con.execute("create table Time (dev_cntvct int, host_mon int)")
    con.execute("insert into Time values (?, ?)", (anchor_cnt, anchor_host))
    con.commit()
    con.close()

    w1 = (anchor_host + 1_000_000, anchor_host + 1_100_000)
    w2 = (anchor_host + 1_120_000, anchor_host + 1_220_000)
    blob = bytearray()
    c_cube = 0
    for i in range(301):
        ts = anchor_cnt + 50_000 + int(round(i * (50.0 / 3.0)))
        blob += _pack_aic_record(i, freq, ts, cube=c_cube)
        c_cube = (c_cube + 540) & 0xFFF
    (dev / "data" / "instr.group_0_aic.0.slice_0").write_bytes(bytes(blob))

    arr, lbl, _rate, used_biu = _metrics.read_metric_rows(
        dev, _platform(), 3_000_000, 0, [("k", w1[0], w1[1]), ("k", w2[0], w2[1])], 0
    )
    assert used_biu is False and len(arr) == 0
    assert "no unambiguous recorded-launch samples" in lbl

    w2_far = (anchor_host + 30_000_000, anchor_host + 30_100_000)
    arr2, lbl2, _rate2, used_biu2 = _metrics.read_metric_rows(
        dev, _platform(), 3_000_000, 0, [("k", w1[0], w1[1]), ("k", w2_far[0], w2_far[1])], 0
    )
    assert used_biu2 is False and len(arr2) == 0
    assert "overflowed/truncated recorded launch" in lbl2
