"""Unit tests for Ascend backend registration, ELF disasm, collector commands, and read()."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from weaveprof import backends
from weaveprof.backends.ascend import _devices
from weaveprof.backends.ascend.backend import Ascend
from weaveprof.backends.base import Gpu
from weaveprof.engine import pipeline
from weaveprof.engine.formats import artifacts, records
from weaveprof.engine.formats.vocab import HardwareMode


def test_ascend_profiles_load_and_register_vendor() -> None:
    assert "910b1" in backends.known()
    assert "910b3" in backends.known()
    p3 = backends.load("910b3")
    assert p3.vendor == "ascend" and p3.compute_units == 60
    assert p3.metric_set == "BiuPerf" and p3.metric_frequency_hz == 6_000_000
    assert p3.metric_frequency_secondary_hz == 3_000_000 and p3.single_call_capture
    assert backends.vendor_of(p3).runonce_backend == "acl"
    p1 = backends.load("910b1")
    assert p1.compute_units == 72 and p1.metric_set == "PipeUtilization"


def test_collector_command_selects_biu_perf_for_run6_and_task_based_for_trace(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(_devices, "_msprof", lambda: "/usr/bin/msprof")
    vendor = Ascend()
    p3 = backends.load("910b3")

    cmd_trace = vendor.collector_command(HardwareMode.OFF, True, {}, tmp_path, p3)
    assert cmd_trace[-2] == "-" and cmd_trace[-1] == "/usr/bin/msprof"

    cmd_biu = vendor.collector_command(HardwareMode.DIRECT, False, {}, tmp_path, p3)
    assert cmd_biu[-3] == "300"  # 1800 MHz / 6 MHz = 300 cycles
    retry = vendor.collector_command(
        HardwareMode.DIRECT, False, {}, tmp_path, p3,
        freq_override_hz=p3.metric_frequency_secondary_hz,
    )
    assert retry[-3] == "600"
    assert cmd_biu[-2] == "BiuPerf"
    assert "--instr-profiling=on" in cmd_biu[2] and "--type=db" in cmd_biu[2]

    chk = vendor.check_metric_set(p3)
    assert chk["supported"] is True and "300" in chk["why"] and "6 MHz" in chk["why"]


def test_ascend_read_parses_synthetic_prof_dir_with_qos_and_task_db(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    prof = raw_dir / "PROF_000001_test"
    dev = prof / "device_0"
    (prof / "host").mkdir(parents=True)
    (dev / "sqlite").mkdir(parents=True)
    (prof / "host" / "info.json").write_text(json.dumps({"pid": 4242}))
    (dev / "start_info.0").write_text(
        json.dumps({"collectionTimeBegin": 1_000_000, "clockMonotonicRaw": 500_000_000})
    )
    (dev / "sample.json").write_text(json.dumps({"qosEvents": "0:OTHERS,1:AIC_DAT_QOS"}))

    con = sqlite3.connect(dev / "sqlite" / "ascend_task.db")
    con.execute(
        "create table AscendTask (host_task_type text, task_id int, "
        "start_time int, duration int, device_task_type text)"
    )
    con.execute(
        "insert into AscendTask values ('KERNEL_AICORE', 1, 500_100_000, 2_000_000, 'AI_CORE')"
    )
    con.commit()
    con.close()

    qcon = sqlite3.connect(dev / "sqlite" / "qos.db")
    qcon.execute("create table QosBwData (timestamp int, bw1 real, bw2 real)")
    qcon.executemany(
        "insert into QosBwData values (?, ?, ?)",
        [(500_200_000, 0.0, 240_000.0), (500_300_000, 0.0, 280_000.0)],
    )
    qcon.commit()
    qcon.close()

    vendor = Ascend()
    cap = vendor.read(raw_dir, backends.load("910b3"), "0", devices=[(0, "ascend-0")])
    assert len(cap.kernels) == 1
    assert cap.hardware is not None and 0 in cap.hardware.samples
    assert cap.hardware.uuids[0] == "ascend-0"
    assert "AIC_DAT_QOS" in cap.hardware.source
    # The observed rate is not the requested rate on the retry path.
    assert cap.hardware.frequency_hz == 10_000
    assert "6 MHz" not in cap.hardware.source and "QoS/HBM" in cap.hardware.source
    assert cap.hardware.metadata["attempted_hz"] == 6_000_000
    assert "missing BIU" in cap.hardware.metadata["failed_metrics"][0]


def _multi_launch_capture(
    tmp_path: Path, counts: tuple[int | None, ...], *, recorded: int | None = None,
    names: tuple[str, ...] = ("k", "k"), aiv: bool = True,
):
    """Real packed 6 MHz streams and SQLite dispatches, on visible device 7."""
    from tests.unit.test_ascend_biu import _pack_aic_record, _pack_aiv_record

    raw = tmp_path / "raw"
    prof = raw / "PROF_test"
    dev = prof / "device_7"
    (prof / "host").mkdir(parents=True)
    (prof / "host" / "info.json").write_text(json.dumps({"pid": 4242}))
    (dev / "sqlite").mkdir(parents=True)
    (dev / "data").mkdir()
    epoch = 1_720_000_000_000_000_000
    host, tick = 10_000_000_000, 1_000_000
    offsets = [1_000_000 + i * 3_000_000 for i in range(len(counts))]
    (dev / "start_info.0").write_text(json.dumps({
        "collectionTimeBegin": epoch // 1000, "clockMonotonicRaw": host,
    }))
    (dev / "sample.json").write_text(json.dumps({"instr_profiling_freq": 300}))
    con = sqlite3.connect(dev / "sqlite" / "time.db")
    con.execute("create table Time (dev_cntvct int, host_mon int)")
    con.execute("insert into Time values (?, ?)", (tick, host))
    con.commit()
    con.close()
    con = sqlite3.connect(dev / "sqlite" / "ascend_task.db")
    con.execute(
        "create table AscendTask (host_task_type text, task_id int, "
        "start_time int, duration int, device_task_type text)"
    )
    con.executemany(
        "insert into AscendTask values (?, ?, ?, 100000, 'MIX_AIC')",
        [(name, i, host + offsets[i]) for i, name in enumerate(names)],
    )
    con.commit()
    con.close()
    for kind in ("aic", "aiv0", "aiv1") if aiv else ("aic",):
        blob = bytearray()
        for offset, count in zip(offsets, counts, strict=True):
            if count is None:
                blob += bytes(96 if kind == "aic" else 64)
                continue
            for i in range(count + 1):
                ts = tick + offset // 20 + round(i * 50 / 6)
                if kind == "aic":
                    blob += _pack_aic_record(i, 300, ts, cube=i * 240)
                else:
                    blob += _pack_aiv_record(i, 300, ts, vec=i * 150)
        for group in range(20):
            (dev / "data" / f"instr.group_{group}_{kind}.0.slice_0").write_bytes(blob)
    if recorded is not None:
        mark = tmp_path / "mark.start.4242"
        mark.touch()
        os.utime(mark, ns=(epoch, epoch))
        proc = tmp_path / "process-4242"
        proc.mkdir()
        buf = bytearray(records.buffer_bytes(3, 3))
        data = np.frombuffer(buf, records.RECORD, count=24).reshape(3, 8)
        np.frombuffer(buf, "<u4", count=6, offset=data.nbytes)[:] = (1, 1, 1, 3, 1, 1)
        start = tick + offsets[recorded] // 20
        data[:, 0] = (records.STATE_CLOSED | (5 << 32), 1, 0)
        data[:, 1] = (start * 20, records.TAG_OPEN, 0)
        data[:, 2] = (start, records.TAG_CLOCK, 0)
        (proc / artifacts.RECORDS).write_bytes(buf)
    return Ascend().read(raw, backends.load("910b3"), "7", devices=[(0, "ascend-7")])


def _hardware_for_launch(cap, launch: int, expected: int = 2):
    proc = SimpleNamespace(result={"pid": 4242, "device": {"uuid": "ascend-7"}})
    timeline = SimpleNamespace(warps=np.array(
        [(0, 100_000, expected)], dtype=[("start", "<i8"), ("end", "<i8"), ("launches", "<i8")]
    ))
    return pipeline._Call._hardware(
        SimpleNamespace(hardware=HardwareMode.DIRECT), ({"0": proc}, cap), "k",
        {"0": timeline}, SimpleNamespace(launch=launch), None, platform=backends.load("910b3"),
    )["0"]


@pytest.mark.parametrize("recorded", [None, 0, 1])
@pytest.mark.parametrize("counts", [(600, 600), (120, 600), (600, 120)])
def test_biu_coverage_follows_selected_dispatch(tmp_path: Path, counts, recorded) -> None:
    cap = _multi_launch_capture(tmp_path, counts, recorded=recorded)
    checks = cap.hardware.metadata["window_quality"][0]
    assert [(pid, s, e) for pid, s, e, _ in checks] == [
        (4242, 1_000_000, 1_100_000), (4242, 4_000_000, 4_100_000),
    ]
    for launch in range(2) if recorded is None else [recorded]:
        aligned, block = _hardware_for_launch(cap, launch)
        if counts[launch] == 600:
            assert block["available"] and aligned["time"].max() == 100_000
        else:
            assert aligned is None and not block["available"] and block["not_collected"]
            assert "20.00%" in block["why"] and block["requested_frequency_hz"] == 6_000_000
    _, missing = _hardware_for_launch(cap, 0, expected=3)
    assert missing["_launch_missing"] and not missing["available"]


@pytest.mark.parametrize("recorded", [0, 2])
def test_biu_recorded_clock_and_mix_follow_only_target(tmp_path: Path, recorded: int) -> None:
    cap = _multi_launch_capture(
        tmp_path, (600, 120, 600), recorded=recorded, names=("k", "other", "k")
    )
    aligned, block = _hardware_for_launch(cap, recorded // 2)
    assert block["available"] and aligned["time"].max() == 100_000
    # A different launch with the same name and length cannot borrow the recorder.
    aligned, block = _hardware_for_launch(cap, 1 - recorded // 2)
    assert aligned is None and block["not_collected"]


def test_biu_multi_launch_rejects_missing_mix_family(tmp_path: Path) -> None:
    cap = _multi_launch_capture(tmp_path, (600, 600), recorded=0, aiv=False)
    aligned, block = _hardware_for_launch(cap, 0)
    assert aligned is None and block["not_collected"] and "0/40 AIV" in block["why"]


def test_biu_multi_launch_all_zero_requests_retry(tmp_path: Path) -> None:
    cap = _multi_launch_capture(tmp_path, (None, None), recorded=1)
    aligned, block = _hardware_for_launch(cap, 1)
    assert aligned is None and block["not_collected"] and "all-zero" in block["why"]
    assert block["requested_frequency_hz"] == 6_000_000


def test_override_compute_units_respects_unit_groups() -> None:
    vendor = Ascend()
    p3 = backends.load("910b3")
    gpu = Gpu(index=0, name="910B3", uuid="SN0", pci="0000:c1:00.0", processes_seen=0)
    updated, count = vendor.override_compute_units(p3, [gpu])
    assert count == 60 and updated.compute_units == 60
