"""Unit tests for Ascend backend registration, ELF disasm, collector commands, and read()."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from weaveprof import backends
from weaveprof.backends.ascend import _devices
from weaveprof.backends.ascend.backend import Ascend
from weaveprof.backends.base import Gpu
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


def test_override_compute_units_respects_unit_groups() -> None:
    vendor = Ascend()
    p3 = backends.load("910b3")
    gpu = Gpu(index=0, name="910B3", uuid="SN0", pci="0000:c1:00.0", processes_seen=0)
    updated, count = vendor.override_compute_units(p3, [gpu])
    assert count == 60 and updated.compute_units == 60
