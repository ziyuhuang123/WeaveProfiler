"""Offline unit tests for Ascend 950DT (dav-c310) BIU Instr, 10 kHz QoS, HBM & DVFS metrics."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from weaveprof import backends
from weaveprof.backends.ascend import _devices, _metrics
from weaveprof.backends.ascend.backend import Ascend
from weaveprof.engine.formats.vocab import HardwareMode


def _make_950dt_prof(
    tmp_path: Path,
    *,
    groups: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
    truncate_group: int | None = None,
    truncate_all: bool = False,
    qos_lag_ns: int = 300_000,
    with_qos: bool = True,
    with_host_start: bool = True,
    hwts_freq: str | None = "999.995",
    hbm_bad_domain: bool = False,
    lp_hz: float = 1233.0,
) -> tuple[Path, int, int]:
    """Build a synthetic msprof directory matching real CANN 9.2.1 950DT SQLite schemas."""
    prof = tmp_path / "PROF_000001_test"
    dev = prof / "device_0"
    sq = dev / "sqlite"
    sq.mkdir(parents=True)
    (prof / "host").mkdir(parents=True)
    (prof / "host" / "info.json").write_text(json.dumps({"pid": 42}), encoding="utf-8")

    mono0 = 1_000_000_000_000
    host_mono0 = mono0 + 872_300  # Paired host_start.log anchor (+872.3 us vs start_info).
    wall0_us = 1_798_000_000_000_000
    cnt0 = 500_000_000_000

    (dev / "start_info.0").write_text(
        json.dumps({"clockMonotonicRaw": str(mono0), "collectionTimeBegin": str(wall0_us)}),
        encoding="utf-8",
    )
    (dev / "dev_start.log.0").write_text(
        f"clock_monotonic_raw: {cnt0 - 64_000_000_000}\ncntvct: {cnt0}\n", encoding="utf-8"
    )
    if with_host_start:
        (dev / "host_start.log.0").write_text(
            f"[Device0]\nclock_monotonic_raw: {host_mono0}\ncntvct: 1\ncntvct_diff: 0\n",
            encoding="utf-8",
        )
    dev_info: dict[str, object] = {"aic_frequency": "1650"}
    if hwts_freq is not None:
        dev_info["hwts_frequency"] = hwts_freq
    (dev / "info.json.0").write_text(json.dumps({"DeviceInfo": [dev_info]}), encoding="utf-8")
    (dev / "sample.json").write_text(
        json.dumps({"qosEvents": "0:OTHERS,9:AIV_INS_QOS,13:SDMA_QOS"}), encoding="utf-8"
    )

    t_s = host_mono0 + 10_000_000  # +10 ms
    t_e = t_s + 800_000            # 800 us kernel
    scale_ns = 1e9 / (float(hwts_freq) * 1e6) if hwts_freq else 1.0

    con = sqlite3.connect(sq / "ascend_task.db")
    con.execute(
        "create table AscendTask (host_task_type text, task_id int, start_time int, "
        "duration int, device_task_type text)"
    )
    con.execute(
        "insert into AscendTask values ('kernel_a', 1, ?, ?, 'MIX_AIV')", (t_s, t_e - t_s)
    )
    con.commit()
    con.close()

    con = sqlite3.connect(sq / "biu_perf.db")
    con.execute(
        "create table BiuInstrStatus (group_id int, core_type text, instruction text, "
        "timestamp real, duration real)"
    )
    all_end = 500_000 if truncate_all else 800_000
    for gid in groups:
        cube_end = 500_000 if (truncate_all or gid == truncate_group) else 790_000
        for off in range(0, cube_end, 10_000):
            c_ts = cnt0 + (t_s + off - host_mono0) / scale_ns
            con.execute(
                "insert into BiuInstrStatus values (?, 'aic', 'CUBE', ?, ?)",
                (gid, c_ts, 6000.0 / scale_ns),
            )
        for off in range(0, all_end, 10_000):
            c_ts = cnt0 + (t_s + off - host_mono0) / scale_ns
            con.execute(
                "insert into BiuInstrStatus values (?, 'aiv0', 'MTE3', ?, ?)",
                (gid, c_ts, 9000.0 / scale_ns),
            )
    con.commit()
    con.close()

    if with_qos:
        con = sqlite3.connect(sq / "qos.db")
        con.execute("create table QosBwData (timestamp real, die_id int, bw10 real)")
        step = 100_000  # 100 us
        # Active samples at t_s+lag .. t_e+lag-50us so descending crossing midpoint == t_e+lag!
        for off in range(-200_000, 1_500_000, step):
            ts = t_s + off + 50_000
            active = (t_s + qos_lag_ns) <= ts <= (t_e + qos_lag_ns)
            per_die = 1_200_000.0 if active else 0.0  # 2 dies x 1200 GB/s = 2400 GB/s
            for die in (0, 1):
                con.execute("insert into QosBwData values (?, ?, ?)", (float(ts), die, per_die))
        con.commit()
        con.close()

    con = sqlite3.connect(sq / "hbm.db")
    con.execute("create table HBMbwData (timestamp real, bandwidth real, event_type text)")
    unix_off = wall0_us * 1000 - mono0
    for ev, bw in (("read", 2_000_000.0), ("write", 400_000.0)):
        ts_hbm = 12345.0 if hbm_bad_domain else float(t_s + 400_000 + unix_off)
        con.execute("insert into HBMbwData values (?, ?, ?)", (ts_hbm, bw, ev))
    con.commit()
    con.close()

    con = sqlite3.connect(sq / "lowpower.db")
    con.execute("create table LowPower (timestamp real, die_id int, data7_hard real)")
    con.execute("insert into LowPower values (?, 0, ?)", (float(t_s + 400_000), lp_hz))
    con.commit()
    con.close()

    return dev, t_s, t_e


def test_biu_instr_collector_command_and_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(_devices, "_msprof", lambda: "/usr/bin/msprof")
    p = backends.load("950dt")
    cmd = Ascend().collector_command(HardwareMode.DIRECT, False, {}, tmp_path, p)
    assert "BiuInstr" in cmd and "10000" in cmd
    with pytest.raises(ValueError, match="rejects frequency overrides"):
        Ascend().collector_command(
            HardwareMode.DIRECT, False, {}, tmp_path, p, freq_override_hz=500_000
        )

    dev, _t_s, _t_e = _make_950dt_prof(tmp_path, qos_lag_ns=300_000)
    offset = _metrics._unix_offset_ns(dev)
    session_ns = _metrics._session_start_ns(dev.parent)
    tasks = _metrics._kernel_tasks(dev)
    arr, label, rate, is_biu = _metrics.read_metric_rows(dev, p, 100_000, offset, tasks, session_ns)
    assert is_biu is True
    assert rate == 100_000
    assert "6/6 groups" in label
    assert "AIV_INS_QOS" in label and "lag -300.0us" in label
    cube_vals = arr["aic_cube_pct"][np.isfinite(arr["aic_cube_pct"])]
    assert np.isclose(float(np.median(cube_vals)), 60.0, atol=2.0)
    bw_vals = arr["memory_bw_pct"][np.isfinite(arr["memory_bw_pct"])]
    assert float(np.max(bw_vals)) == 60.0  # 2400 GB/s / 4000 GB/s
    clk_vals = arr["sm_clock_mhz"][np.isfinite(arr["sm_clock_mhz"])]
    assert float(clk_vals[0]) == 1233.0


def test_biu_instr_fail_closed_guards(tmp_path):
    p = backends.load("950dt")
    # 1. Single group truncation cannot be masked by 5 healthy sibling groups.
    d1, *_ = _make_950dt_prof(tmp_path / "g1", truncate_group=2)
    _, lbl1, _, ok1 = _metrics.read_metric_rows(
        d1, p, 100_000, _metrics._unix_offset_ns(d1),
        _metrics._kernel_tasks(d1), _metrics._session_start_ns(d1.parent),
    )
    assert ok1 is False and "group 2 truncated" in lbl1

    # 2. Simultaneous AIV+CUBE truncation fails closed against dispatch end.
    d2, *_ = _make_950dt_prof(tmp_path / "g2", truncate_all=True)
    _, lbl2, _, ok2 = _metrics.read_metric_rows(
        d2, p, 100_000, _metrics._unix_offset_ns(d2),
        _metrics._kernel_tasks(d2), _metrics._session_start_ns(d2.parent),
    )
    assert ok2 is False and "before dispatch end" in lbl2

    # 3. Missing host_start.log anchor fails closed (no activity-derived skew hack).
    d3, *_ = _make_950dt_prof(tmp_path / "g3", with_host_start=False)
    _, lbl3, _, ok3 = _metrics.read_metric_rows(
        d3, p, 100_000, _metrics._unix_offset_ns(d3),
        _metrics._kernel_tasks(d3), _metrics._session_start_ns(d3.parent),
    )
    assert ok3 is False and "unverified BIU clock alignment" in lbl3

    # 4. Missing hwts_frequency fails closed instead of assuming 1 GHz.
    d4, *_ = _make_950dt_prof(tmp_path / "g4", hwts_freq=None)
    _, lbl4, _, ok4 = _metrics.read_metric_rows(
        d4, p, 100_000, _metrics._unix_offset_ns(d4),
        _metrics._kernel_tasks(d4), _metrics._session_start_ns(d4.parent),
    )
    assert ok4 is False and "hwts_frequency" in lbl4


def test_hbm_domain_and_lowpower_unit_guards(tmp_path):
    p = backends.load("950dt")
    # Valid Unix-ns HBM fallback works when time.db is absent.
    d_ok, *_ = _make_950dt_prof(tmp_path / "ok", with_qos=False, lp_hz=1_650_000_000.0)
    arr, lbl, _, is_biu = _metrics.read_metric_rows(
        d_ok, p, 100_000, _metrics._unix_offset_ns(d_ok),
        _metrics._kernel_tasks(d_ok), _metrics._session_start_ns(d_ok.parent),
    )
    assert is_biu is True and "HBM read+write" in lbl
    assert np.isclose(float(arr["memory_bw_pct"][np.isfinite(arr["memory_bw_pct"])][0]), 60.0)
    # Out-of-range Hz value in LowPower is rejected instead of reported as MHz.
    assert not np.isfinite(arr["sm_clock_mhz"]).any()

    # Unverified HBM timestamp domain fails closed.
    d_bad, *_ = _make_950dt_prof(tmp_path / "bad", with_qos=False, hbm_bad_domain=True)
    _, lbl_bad, _, _ = _metrics.read_metric_rows(
        d_bad, p, 100_000, _metrics._unix_offset_ns(d_bad),
        _metrics._kernel_tasks(d_bad), _metrics._session_start_ns(d_bad.parent),
    )
    assert "unverified HBM timestamp domain" in lbl_bad


def test_qos_missing_period_and_overlapping_dispatch_guards(tmp_path):
    p = backends.load("950dt")
    # 1. Missing 10 kHz QoS sample (+150 us) cannot be bridged even when median dt is 200 us.
    d_gap, t_s, t_e = _make_950dt_prof(tmp_path / "gap", with_qos=False)
    con = sqlite3.connect(d_gap / "sqlite" / "qos.db")
    con.execute("create table QosBwData (timestamp real, die_id int, bw10 real)")
    for rel_us, bw in ((-50, 1_000_000.0), (50, 1_000_000.0), (250, 0.0), (450, 0.0)):
        for die in (0, 1):
            con.execute(
                "insert into QosBwData values (?, ?, ?)", (float(t_e + rel_us * 1000), die, bw)
            )
    con.commit()
    con.close()
    assert _metrics._calibrate_qos_lag_ns(d_gap, "bw10", [("k", t_s, t_e)], multi_die=True) == 0

    # 2. Overlapping dispatches fail closed so activity from B cannot certify empty dispatch A.
    d_ov, t_s2, t_e2 = _make_950dt_prof(tmp_path / "ov")
    tasks_ov = [("a", t_s2 - 200_000, t_s2 + 200_000), ("b", t_s2, t_e2)]
    _, lbl_ov, _, ok_ov = _metrics.read_metric_rows(
        d_ov, p, 100_000, _metrics._unix_offset_ns(d_ov),
        tasks_ov, _metrics._session_start_ns(d_ov.parent),
    )
    assert ok_ov is False and "overlapping dispatch windows" in lbl_ov
