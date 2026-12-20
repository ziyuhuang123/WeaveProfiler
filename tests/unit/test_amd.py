# ruff: noqa: E501
"""AMD MI308X platform plugin: rocm-smi JSON, rocprofv3 CSV curves, disassembly, power."""

import json
from pathlib import Path

import numpy as np
import pytest

from weaveprof import platforms
from weaveprof.formats.feedback import Rejected
from weaveprof.platforms import amd

CARD1 = {
    "Unique ID": "0x56a24ecf03af2238",
    "Current Socket Graphics Package Power (W)": "171.0",
    "PCI Bus": "0000:80:00.0",
    "Card Series": "AMD Instinct MI308X",
    "Node ID": "3",
    "GUID": "61531",
    "GFX Version": "gfx942",
}
CARD0 = {
    "Unique ID": "0x9df375f0f4e516de",
    "Current Socket Graphics Package Power (W)": "167.0",
    "PCI Bus": "0000:0A:00.0",
    "Card Series": "AMD Instinct MI308X",
    "Node ID": "2",
    "GUID": "63420",
    "GFX Version": "gfx942",
}
TRACE_HEADER = (
    '"Kind","Agent_Id","Queue_Id","Stream_Id","Thread_Id","Dispatch_Id","Kernel_Id",'
    '"Kernel_Name","Correlation_Id","Start_Timestamp","End_Timestamp","LDS_Block_Size",'
    '"Scratch_Size","VGPR_Count","Accum_VGPR_Count","SGPR_Count","Workgroup_Size_X",'
    '"Workgroup_Size_Y","Workgroup_Size_Z","Grid_Size_X","Grid_Size_Y","Grid_Size_Z"\n'
)
COUNTER_HEADER = (
    '"Correlation_Id","Dispatch_Id","Agent_Id","Queue_Id","Process_Id","Thread_Id",'
    '"Grid_Size","Kernel_Id","Kernel_Name","Workgroup_Size","LDS_Block_Size","Scratch_Size",'
    '"VGPR_Count","Accum_VGPR_Count","SGPR_Count","Counter_Name","Counter_Value",'
    '"Start_Timestamp","End_Timestamp"\n'
)


def _mi308x():
    return platforms.load("mi308x")


def test_mi308x_description_is_vendor_neutral_hip_time_series():
    p = _mi308x()
    assert (p.name, p.vendor, p.archs, p.warp_size, p.compute_units) == (
        "MI308X", "amd", ("gfx942",), 64, 80
    )
    assert (p.unit_name, p.lane_group_name, p.hardware_resolution) == ("CU", "wave", "time_series")
    assert {"v_mfma", "global_load", "buffer_load"} <= set(p.main_instructions)
    assert {"scratch_load", "scratch_store"} <= set(p.stack_instructions)
    assert p.unit.threads == 2048 and p.unit.registers == 131072 and p.unit.ctas == 32
    assert p.power_min_refresh_ns and p.power_min_refresh_ns > 0
    assert [c.name for c in p.curves] == [
        "tensor_active_pct", "effective_mfma_pct", "sm_active_pct", "memory_bw_pct", "sm_clock_mhz",
    ]
    clock = p.curves[-1]
    assert (clock.unit, clock.boost_max_mhz) == ("mhz", 1850)
    assert 10_000 <= p.metric_frequency_hz <= 20_000
    assert amd.Amd().reference_curves == (amd.CLOCK_MAX_CURVE,)
    assert platforms.vendor_of(p).name == "amd"


def test_rocm_smi_json_discovers_gpus_and_scope(monkeypatch):
    payload = json.dumps({"card0": CARD0, "card1": CARD1})
    monkeypatch.setattr(amd.shutil, "which", lambda name: "/opt/rocm/bin/rocm-smi")
    monkeypatch.setattr(amd, "_ask", lambda cmd: payload)
    vendor = amd.Amd()
    gpus = vendor.gpus()
    assert [(g.index, g.name, g.uuid, g.pci) for g in gpus] == [
        (0, "AMD Instinct MI308X", "9df375f0f4e516de", "0000:0A:00.0"),
        (1, "AMD Instinct MI308X", "56a24ecf03af2238", "0000:80:00.0"),
    ]
    name, why = vendor.platform_name(gpus, [_mi308x()])
    assert name == "MI308X" and "the only description" in why
    assert vendor.hardware_devices({"HIP_VISIBLE_DEVICES": "1"}) == [(1, "56a24ecf03af2238")]
    assert vendor.hardware_devices({"HIP_VISIBLE_DEVICES": "0,1"}) == [(0, "9df375f0f4e516de")]
    assert vendor.hardware_devices({"HIP_VISIBLE_DEVICES": "0,1", "WEAVEPROF_HW_DEVICES": "all"}) == [
        (0, "9df375f0f4e516de"), (1, "56a24ecf03af2238")
    ]
    assert vendor.hardware_devices({"HIP_VISIBLE_DEVICES": "0x56a24e"}) == [(1, "56a24ecf03af2238")]
    with pytest.raises(ValueError, match="not one GPU"):
        vendor.hardware_devices({"HIP_VISIBLE_DEVICES": "7"})


def test_tools_available_and_collector_command(monkeypatch):
    monkeypatch.setattr(amd, "_find_rocprof", lambda: None)
    monkeypatch.setattr(amd, "_dcs_library", lambda: None)
    vendor = amd.Amd()
    ok, why = vendor.available(amd.HardwareMode.DIRECT, _mi308x())
    assert not ok and "not on PATH" in why
    assert vendor.check_metric_set(_mi308x())["supported"] is None
    monkeypatch.setattr(amd, "_find_rocprof", lambda: "/opt/rocm/bin/rocprofv3")
    assert vendor.available(amd.HardwareMode.DIRECT, _mi308x())[0]
    # check_metric_set is a real read-only --list-avail probe, never a hardcoded True (P1).
    listed = "".join(f"Counter_Name        :\t{c}\n" for c in amd.PMC_COUNTERS)
    monkeypatch.setattr(amd, "_ask", lambda cmd: listed)
    assert vendor.check_metric_set(_mi308x())["supported"] is True
    partial = "".join(f"Counter_Name        :\t{c}\n" for c in amd.PMC_COUNTERS[:-1])
    monkeypatch.setattr(amd, "_ask", lambda cmd: partial)
    missing = vendor.check_metric_set(_mi308x())
    assert missing["supported"] is False and amd.PMC_COUNTERS[-1] in missing["why"]
    monkeypatch.setattr(amd, "_ask", lambda cmd: None)
    assert vendor.check_metric_set(_mi308x())["supported"] is None
    cmd = vendor.collector_command(
        amd.HardwareMode.DIRECT, False, {}, Path("/tmp/raw"), _mi308x(),
        output_dir=Path("/tmp/out"),
    )
    assert cmd[0].endswith("rocprofv3") and cmd[-1] == "--"
    assert "--kernel-trace" in cmd and "--selected-regions" in cmd and "--marker-trace" in cmd
    assert str(Path("/tmp/out")) in cmd
    pmc = cmd[cmd.index("--pmc") + 1 : cmd.index("--")]
    assert set(pmc) >= {"SQ_VALU_MFMA_BUSY_CYCLES", "GRBM_GUI_ACTIVE", "SQ_BUSY_CU_CYCLES"}
    trace_only = vendor.collector_command(
        amd.HardwareMode.DIRECT, True, {}, Path("/tmp/raw"), _mi308x()
    )
    assert "--pmc" not in trace_only and trace_only[-1] == "--"
    off = vendor.collector_command(amd.HardwareMode.OFF, True, {}, Path("/tmp/raw"), _mi308x())
    assert "--pmc" not in off
    # With the periodic tool built AND every requested device coverable, dispatch counting
    # stands down: one agent cannot serve both services at once.
    monkeypatch.setattr(amd, "_dcs_library", lambda: Path("/tmp/libwp_rocm_dcs-abc.so"))
    monkeypatch.setattr(amd, "_smi_cards", lambda: [
        {"index": 1, "name": "AMD Instinct MI308X", "uuid": "56a24ecf03af2238",
         "pci": "0000:80:00.0", "node": 3},
    ])
    sampled = vendor.collector_command(
        amd.HardwareMode.DIRECT, False, {}, Path("/tmp/raw"), _mi308x(),
        devices=[(1, "56a24ecf03af2238")], output_dir=Path("/tmp/out"),
    )
    assert "--pmc" not in sampled and sampled[-1] == "--"
    assert "--kernel-trace" in sampled and "--selected-regions" in sampled
    # No-metric hole guard (P0-6): the tool exists but no device is coverable, so --pmc
    # must stay rather than dropping both PMC and the DCS environment.
    for chosen in ((), [(1, "unknown-uuid")]):
        hole = vendor.collector_command(
            amd.HardwareMode.DIRECT, False, {}, Path("/tmp/raw"), _mi308x(),
            devices=chosen, output_dir=Path("/tmp/out"),
        )
        assert "--pmc" in hole
        assert vendor.collector_environment(
            amd.HardwareMode.DIRECT, False, {}, Path("/tmp/raw"), _mi308x(),
            chosen, output_dir=Path("/tmp/out"),
        ) == {}


def test_collector_environment_arms_the_periodic_device_counter_tool(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_find_rocprof", lambda: "/opt/rocm/bin/rocprofv3")
    monkeypatch.setattr(amd, "_dcs_library", lambda: Path("/tools/libwp_rocm_dcs-abc.so"))
    monkeypatch.setattr(amd, "_smi_cards", lambda: [
        {"index": 1, "name": "AMD Instinct MI308X", "uuid": "56a24ecf03af2238",
         "pci": "0000:80:00.0", "node": 3},
    ])
    vendor, p = amd.Amd(), _mi308x()
    devices, raw = [(1, "56a24ecf03af2238")], Path("/tmp/raw")
    env = vendor.collector_environment(
        amd.HardwareMode.DIRECT, False, {amd.TOOL_LIB_ENV: "prior.so"}, raw, p, devices,
        output_dir=tmp_path,
    )
    assert env[amd.TOOL_LIB_ENV] == "prior.so:/tools/libwp_rocm_dcs-abc.so"
    # Output is isolated per process/device under a directory, never one shared file (P0-6).
    assert env["WP_DCS_OUT_DIR"] == str(tmp_path)
    assert "WP_DCS_OUT" not in env
    assert env["WP_DCS_PCI"] == "0000:80:00.0"
    assert 10_000 <= 1_000_000 // int(env["WP_DCS_INTERVAL_US"]) <= 20_000
    assert int(env["WP_DCS_RETRY_INTERVAL_US"]) > 0
    assert env["WP_DCS_COUNTERS"] == ",".join(amd.PMC_COUNTERS)
    assert {"TCC_EA0_RDREQ_sum", "TCC_EA0_WRREQ_sum"} <= set(env["WP_DCS_COUNTERS"].split(","))
    assert all(
        any(k.startswith(v) if v.endswith("_") else k == v for v in vendor.collector_variables)
        for k in env
    )
    assert all(k.startswith("WP_DCS_") for k in vendor.environment if k.startswith("WP_"))
    fresh = vendor.collector_environment(
        amd.HardwareMode.DIRECT, False, {}, raw, p, devices, output_dir=tmp_path
    )
    assert fresh[amd.TOOL_LIB_ENV] == "/tools/libwp_rocm_dcs-abc.so"
    # The user's frequency configuration reaches the DCS poll interval (P0-6), not a
    # hardcoded 50 us: 20 kHz -> 50 us, 5 kHz -> 200 us.
    fast = vendor.collector_environment(
        amd.HardwareMode.DIRECT, False, {amd.HW_FREQ_ENV: "20000"}, raw, p, devices,
        output_dir=tmp_path,
    )
    assert int(fast["WP_DCS_INTERVAL_US"]) == 50
    slow = vendor.collector_environment(
        amd.HardwareMode.DIRECT, False, {amd.HW_FREQ_ENV: "5000"}, raw, p, devices,
        output_dir=tmp_path,
    )
    assert int(slow["WP_DCS_INTERVAL_US"]) == 200
    # Every requested device (WEAVEPROF_HW_DEVICES=all) must be covered, each by its PCI.
    monkeypatch.setattr(amd, "_smi_cards", lambda: [
        {"index": 0, "name": "AMD Instinct MI308X", "uuid": "9df375f0f4e516de",
         "pci": "0000:0A:00.0", "node": 2},
        {"index": 1, "name": "AMD Instinct MI308X", "uuid": "56a24ecf03af2238",
         "pci": "0000:80:00.0", "node": 3},
    ])
    both = [(0, "9df375f0f4e516de"), (1, "56a24ecf03af2238")]
    multi = vendor.collector_environment(
        amd.HardwareMode.DIRECT, False, {}, raw, p, both, output_dir=tmp_path
    )
    assert multi["WP_DCS_PCI"] == "0000:0a:00.0,0000:80:00.0"
    # A requested device with no known PCI cannot be covered: fall back to PMC, no hole.
    assert vendor.collector_environment(
        amd.HardwareMode.DIRECT, False, {}, raw, p, [(0, "absent")], output_dir=tmp_path
    ) == {}
    for mode, trace_only, chosen, out in (
        (amd.HardwareMode.OFF, False, devices, tmp_path),
        (amd.HardwareMode.DIRECT, True, devices, tmp_path),
        (amd.HardwareMode.DIRECT, False, (), tmp_path),
        (amd.HardwareMode.DIRECT, False, devices, None),
    ):
        assert vendor.collector_environment(
            mode, trace_only, {}, raw, p, chosen, output_dir=out
        ) == {}
    monkeypatch.setattr(amd, "_dcs_library", lambda: None)
    assert vendor.collector_environment(
        amd.HardwareMode.DIRECT, False, {}, raw, p, devices, output_dir=tmp_path
    ) == {}


def _write_collection(root: Path, counters: dict[str, float], *, marked_dispatch: int = 3):
    out = root / "host" / "123"
    out.mkdir(parents=True)
    start, end = 5_000_000_000_000_000, 5_000_000_000_001_000
    # Thread_Id (999) deliberately differs from the filename PID (123): the kernel trace
    # has no Process_Id, so pid must come from the filename, never from Thread_Id (P0-2).
    rows = [
        f'"KERNEL_DISPATCH","Agent 3",1,0,999,3,1,"_Z2ksPf.kd",4,{start},{end},0,0,4,4,16,64,1,1,256,1,1\n',
    ]
    (out / "123_kernel_trace.csv").write_text(TRACE_HEADER + "".join(rows))
    counter_rows = []
    for dispatch, corr, ts, values in (
        (2, 2, start - 10000, {"FETCH_SIZE": 9.0}),  # warmup: must be filtered out
        (marked_dispatch, 4, start, counters),
    ):
        for name, value in values.items():
            counter_rows.append(
                f'{corr},{dispatch},"Agent 3",1,123,123,256,1,"_Z2ksPf.kd",64,0,0,4,4,16,'
                f'"{name}",{value:.6f},{ts},{ts + 1000}\n'
            )
    (out / "123_counter_collection.csv").write_text(COUNTER_HEADER + "".join(counter_rows))


def test_rocprofv3_csv_parses_kernels_and_mi308x_curves(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", lambda: [
        {"index": 0, "name": "AMD Instinct MI308X", "uuid": "9df375f0f4e516de",
         "pci": "0000:0A:00.0", "node": 2},
        {"index": 1, "name": "AMD Instinct MI308X", "uuid": "56a24ecf03af2238",
         "pci": "0000:80:00.0", "node": 3},
    ])
    _write_collection(tmp_path, {
        "SQ_VALU_MFMA_BUSY_CYCLES": 40000.0,
        "GRBM_GUI_ACTIVE": 4000.0,
        "SQ_BUSY_CU_CYCLES": 72000.0,
        "TCC_EA0_RDREQ_sum": 1000.0,
        "TCC_EA0_WRREQ_sum": 500.0,
        "TCC_BUBBLE_sum": 100.0,
    })
    vendor = amd.Amd()
    data = vendor.read(tmp_path, _mi308x(), "1", [(1, "56a24ecf03af2238")], output_dir=tmp_path)
    assert data.source == "rocprofv3 kernel trace"
    assert data.kernels["pid"].tolist() == [123]
    assert data.kernels["device"].tolist() == [0]
    assert data.kernels["start"].tolist() == [5_000_000_000_000_000]
    assert data.mangled == ("_Z2ksPf.kd",)
    hw = data.hardware
    assert hw is not None and hw.resolution == "per_dispatch"
    assert hw.uuids == {1: "56a24ecf03af2238"}
    table = hw.samples[1]
    assert len(table) == 1 and table["time"][0] == 5_000_000_000_000_000
    # GRBM counts once per XCC (4000/4 = 1000 CU-cycles), busy CU once per CU, and the
    # MFMA counter once per SIMD, so it alone needs the extra four-wide divisor.
    assert table["tensor_active_pct"][0] == pytest.approx(40000.0 / (1000.0 * 80 * 4) * 100.0)
    assert table["sm_active_pct"][0] == pytest.approx(72000.0 / (1000.0 * 80) * 100.0)
    # A per-dispatch aggregate has no synchronous frequency source: its CU clock is
    # unavailable (NaN), and so is Effective MFMA, which scales by that clock. The GRBM
    # activity rate is never substituted for a clock, and no sensor is read afterwards.
    assert np.isnan(table["sm_clock_mhz"]).all()
    assert np.isnan(table["effective_mfma_pct"]).all()
    assert hw.missing == ("effective_mfma_pct", "sm_clock_mhz")
    assert table["sm_clock_max_mhz"][0] == 1850.0
    traffic = 100.0 * 128.0 + 900.0 * 64.0 + 500.0 * 64.0
    assert table["memory_bw_pct"][0] == pytest.approx(traffic / 1000e-9 / amd.HBM_PEAK_BPS * 100.0)
    assert data.session_start_mono_ns == 0 and data.session_start_unix_ns


def test_missing_write_counter_is_honest_nan_and_no_trace_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", lambda: [])
    _write_collection(tmp_path, {
        "SQ_VALU_MFMA_BUSY_CYCLES": 40000.0,
        "GRBM_GUI_ACTIVE": 4000.0,
        "SQ_BUSY_CU_CYCLES": 72000.0,
        "TCC_EA0_RDREQ_sum": 1000.0,
        "TCC_BUBBLE_sum": 100.0,
    })
    data = amd.Amd().read(tmp_path, _mi308x(), None, [(0, "9df375f0f4e516de")])
    assert data.hardware is not None
    assert "memory_bw_pct" in data.hardware.missing
    assert np.isnan(data.hardware.samples[0]["memory_bw_pct"]).all()
    assert np.isfinite(data.hardware.samples[0]["tensor_active_pct"]).all()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(Rejected) as failed:
        amd.Amd().read(empty, _mi308x(), None)
    assert failed.value.problems[0].measured["raw_dir_kept"] is False


def _dcs_path(root, pci="0000:80:00.0", pid=123):
    return root / f"dcs_{pid}_{pci.replace(':', '-')}.csv"


def _write_dcs(path, windows, *, pci="0000:80:00.0", cu=80, xcc=4, names=amd.PMC_COUNTERS,
               sclk=1420.0, read_ns=40_000, agent_id=7):
    """The tool's v3 series: each row carries THIS device's own read bracket and the SCLK
    sampled inside that read. `sclk` is one value for every window, or one per window
    (None/NaN writes `nan`, i.e. no sensor answered inside that window)."""
    clocks = list(sclk) if isinstance(sclk, (list, tuple)) else [sclk] * len(windows)
    lines = [
        "# wp_dcs 3", f"# agent pci={pci} cu={cu} xcc={xcc} id={agent_id}", "# interval_us 50",
        "# counters " + " ".join(names),
    ]
    for seq, ((begin, end, values), clock) in enumerate(zip(windows, clocks, strict=True), start=2):
        text = "nan" if clock is None or not np.isfinite(clock) else f"{clock:.3f}"
        head = ["S", str(seq), str(begin), str(end), str(len(names)),
                str(end - read_ns), str(end), text]
        lines.append(" ".join([*head, *(f"{v:.6f}" for v in values)]))
    lines.append(f"# end rows={len(windows)}")
    path.write_text("\n".join(lines) + "\n")


def _dcs_window(gui, mfma_pct, cu_pct, read=1_000_000.0, write=500_000.0, bubble=100_000.0):
    """Deltas in the tool's counter order: MFMA, busy CU, GRBM, read, write, bubble."""
    return (
        80 * amd.SIMD_PER_CU * gui * mfma_pct / 100.0, 80 * gui * cu_pct / 100.0,
        4 * gui, read, write, bubble,
    )


def test_dcs_file_becomes_a_real_time_series_with_clock_and_effective_curves(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", lambda: [
        {"index": 1, "name": "AMD Instinct MI308X", "uuid": "56a24ecf03af2238",
         "pci": "0000:80:00.0", "node": 3},
    ])
    p, base, gui = _mi308x(), 5_000_000_000_000_000, 142_000.0
    ramp = (10.0, 50.0, 95.0, 20.0)
    windows = [
        (base + i * 100_000, base + (i + 1) * 100_000, _dcs_window(gui, pct, 90.0))
        for i, pct in enumerate(ramp)
    ]
    path = _dcs_path(tmp_path)
    _write_dcs(path, windows)
    names, meta, rows = amd._dcs_series(path)
    assert names == list(amd.PMC_COUNTERS) and len(rows) == 4
    assert meta == {"pci": "0000:80:00.0", "cu": "80", "xcc": "4", "id": "7"}
    # Each row keeps its own read bracket and its own in-window SCLK (P0-2, P0-3).
    assert [(r[4], r[5], r[3]) for r in rows] == [
        (w[1] - 40_000, w[1], 1420.0) for w in windows
    ]
    hw = amd._dcs_hardware(path, p, [(1, "56a24ecf03af2238")], None)
    assert hw is not None and hw.resolution == "time_series"
    assert hw.uuids == {1: "56a24ecf03af2238"} and hw.missing == ()
    assert "device counting service" in hw.source
    table = hw.samples[1]
    assert table["time"].tolist() == [base + i * 100_000 + 50_000 for i in range(4)]
    assert table["tensor_active_pct"].tolist() == pytest.approx(ramp)
    assert table["sm_active_pct"].tolist() == pytest.approx([90.0] * 4)
    assert table["sm_clock_mhz"].tolist() == pytest.approx([1420.0] * 4)
    assert table["sm_clock_max_mhz"].tolist() == [1850.0] * 4
    assert table["effective_mfma_pct"].tolist() == pytest.approx([v * 1420.0 / 1850.0 for v in ramp])
    traffic = 100_000 * 128 + 900_000 * 64 + 500_000 * 64
    expected_bw = traffic / 100e-6 / amd.HBM_PEAK_BPS * 100.0
    assert table["memory_bw_pct"].tolist() == pytest.approx([expected_bw] * 4)
    # frequency_hz is the REQUESTED rate (the description default here); the cadence the
    # series really sampled is kept in its timestamps and measured at alignment.
    assert hw.frequency_hz == p.metric_frequency_hz
    assert np.median(np.diff(table["time"])) == 100_000
    assert amd._dcs_hardware(tmp_path / "absent.txt", p, [(1, "56a24ecf03af2238")], None) is None
    assert amd._dcs_series(tmp_path / "absent.txt") is None
    both = [(0, "9df375f0f4e516de"), (1, "56a24ecf03af2238")]
    _write_dcs(path, windows, pci="0000:ff:00.0")
    assert amd._dcs_hardware(path, p, both, None) is None
    assert amd._dcs_hardware(path, p, [], None) is None


def test_saturated_burn_keeps_both_utilisation_curves_inside_zero_to_hundred():
    # A register-operand MFMA burn filling every SIMD measured busy CU at 99.7% of a
    # CU-cycle and the MFMA sum at 278%, so only the latter may be divided by four.
    gui = 128_000.0
    counters = {
        "GRBM_GUI_ACTIVE": 4 * gui, "SQ_BUSY_CU_CYCLES": 80 * gui * 0.997,
        "SQ_VALU_MFMA_BUSY_CYCLES": 80 * gui * 2.78,
    }
    rates = amd._rates(counters, 90_000, 80, 4, 1850.0, 1500.0)
    assert rates["sm_active_pct"] == pytest.approx(99.7)
    assert rates["tensor_active_pct"] == pytest.approx(69.5)
    # The CU clock is the SCLK sampled inside the window, never the GRBM activity rate
    # (4*gui/4/90us = 1422.2 MHz here), which an idle stretch would deflate.
    assert rates[amd.CLOCK_CURVE] == pytest.approx(1500.0)
    assert rates["effective_mfma_pct"] == pytest.approx(69.5 * 1500.0 / 1850.0)
    assert rates["effective_mfma_pct"] < rates["tensor_active_pct"]
    # Without a synchronous SCLK the clock and Effective MFMA are unavailable (NaN), not
    # the GRBM activity rate substituted for a clock; the utilisation curves still hold.
    blind = amd._rates(counters, 90_000, 80, 4, 1850.0)
    assert np.isnan(blind[amd.CLOCK_CURVE]) and np.isnan(blind["effective_mfma_pct"])
    assert blind["tensor_active_pct"] == pytest.approx(69.5)
    assert blind["sm_active_pct"] == pytest.approx(99.7)


def test_read_prefers_the_sampled_series_over_per_dispatch_aggregates(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", lambda: [
        {"index": 1, "name": "AMD Instinct MI308X", "uuid": "56a24ecf03af2238",
         "pci": "0000:80:00.0", "node": 3},
    ])
    _write_collection(tmp_path, {
        "SQ_VALU_MFMA_BUSY_CYCLES": 40000.0, "GRBM_GUI_ACTIVE": 4000.0,
        "SQ_BUSY_CU_CYCLES": 72000.0, "TCC_EA0_RDREQ_sum": 1000.0,
        "TCC_EA0_WRREQ_sum": 500.0, "TCC_BUBBLE_sum": 100.0,
    })
    base = 5_000_000_000_000_000
    _write_dcs(_dcs_path(tmp_path), [
        (base + i * 90_000, base + (i + 1) * 90_000, _dcs_window(128_000.0, pct, 97.0))
        for i, pct in enumerate((5.0, 60.0, 99.0, 40.0, 2.0))
    ])
    data = amd.Amd().read(
        tmp_path, _mi308x(), "1", [(1, "56a24ecf03af2238")], output_dir=tmp_path
    )
    hw = data.hardware
    assert hw is not None and hw.resolution == "time_series"
    # The sampled series wins over the per-dispatch aggregates; its rate label is the
    # requested rate, while the 90 us window cadence is kept in the timestamps.
    assert len(hw.samples[1]) == 5 and hw.frequency_hz == _mi308x().metric_frequency_hz
    assert np.median(np.diff(hw.samples[1]["time"])) == 90_000
    assert hw.samples[1]["tensor_active_pct"].max() == pytest.approx(99.0)
    assert hw.samples[1]["memory_bw_pct"].min() > 0.0
