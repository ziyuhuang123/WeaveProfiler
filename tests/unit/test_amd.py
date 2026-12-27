# ruff: noqa: E501
"""AMD MI308X platform plugin: rocm-smi JSON, rocprofv3 CSV curves, disassembly, power."""

import inspect
import json
import time
from pathlib import Path

import numpy as np
import pytest

from weaveprof import backends as platforms
from weaveprof.backends.amd import backend as amd
from weaveprof.engine import capture
from weaveprof.engine.formats.feedback import Rejected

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


@pytest.fixture(autouse=True)
def _capable_host(tmp_path, monkeypatch):
    """Offline tests must not depend on the host's real CAP_PERFMON set: a CI container
    may drop bit 38, which would silently disarm every DCS plan below."""
    return _host_status(tmp_path, monkeypatch, "000001ffffffffff")


def _host_status(tmp_path, monkeypatch, cap_eff):
    status = tmp_path / "proc-status"
    status.write_text(f"Name:\tpython\nCapEff:\t{cap_eff}\n")
    monkeypatch.setattr(amd, "PROC_STATUS", status)
    return status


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


def test_has_cap_perfmon_reads_effective_capability_mask(tmp_path, monkeypatch):
    # Unprivileged mask: neither CAP_SYS_ADMIN (bit 21) nor CAP_PERFMON (bit 38) is set.
    _host_status(tmp_path, monkeypatch, "0000000000000000")
    assert amd._has_cap_perfmon() is False
    # Linux perfmon_capable(): CAP_SYS_ADMIN (bit 21) or CAP_PERFMON (bit 38) both suffice.
    _host_status(tmp_path, monkeypatch, "0000001cfdbdffff")
    assert amd._has_cap_perfmon() is True
    _host_status(tmp_path, monkeypatch, "0000004000000000")
    assert amd._has_cap_perfmon() is True
    # Unreadable, keyless, or non-hex status fails open so non-Linux hosts are not refused.
    monkeypatch.setattr(amd, "PROC_STATUS", tmp_path / "absent")
    assert amd._has_cap_perfmon() is True
    (tmp_path / "proc-status").write_text("Name:\tpython\n")
    monkeypatch.setattr(amd, "PROC_STATUS", tmp_path / "proc-status")
    assert amd._has_cap_perfmon() is True
    (tmp_path / "proc-status").write_text("CapEff:\tnot-hex\n")
    assert amd._has_cap_perfmon() is True


def test_missing_cap_perfmon_keeps_pmc_and_never_arms_the_tool(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_find_rocprof", lambda: "/opt/rocm/bin/rocprofv3")
    monkeypatch.setattr(amd, "_dcs_library", lambda: Path("/tools/libwp_rocm_dcs-abc.so"))
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    vendor, p, raw = amd.Amd(), _mi308x(), Path("/tmp/raw")
    devices = [(1, "56a24ecf03af2238")]
    for mode in (amd.HardwareMode.DIRECT, amd.HardwareMode.SUDO):
        _host_status(tmp_path, monkeypatch, "0000000000000000")
        blind = vendor.capture_plan(mode, False, {}, raw, p, devices, output_dir=tmp_path)
        assert blind.environment == {}
        assert (
            list(blind.command[blind.command.index("--pmc") + 1 : blind.command.index("--")])
            == list(amd.PMC_COUNTERS)
        )
        for mask in ("0000001cfdbdffff", "0000004000000000"):
            _host_status(tmp_path, monkeypatch, mask)
            armed = vendor.capture_plan(mode, False, {}, raw, p, devices, output_dir=tmp_path)
            assert "--pmc" not in armed.command
            assert armed.environment["WP_DCS_PCI"] == "0000:80:00.0"
            assert armed.environment[amd.TOOL_LIB_ENV].endswith("libwp_rocm_dcs-abc.so")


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


def test_metadata_disasm_tags_and_register_representation(monkeypatch):
    notes = """\
amdhsa.kernels:
  - .agpr_count:     8
    .group_segment_fixed_size: 20480
    .name:           _Z5probePKDF16_S0_Pfiii
    .sgpr_count:     40
    .symbol:         _Z5probePKDF16_S0_Pfiii.kd
    .vgpr_count:     60
    .wavefront_size: 64
...
"""
    meta = amd._metadata(notes)
    assert meta == [{
        "agpr_count": 8, "group_segment_fixed_size": 20480,
        "name": "_Z5probePKDF16_S0_Pfiii", "symbol": "_Z5probePKDF16_S0_Pfiii.kd",
        "vgpr_count": 60,
    }]
    disasm = """\
0000000000001800 <_Z5probePKDF16_S0_Pfiii>:
\tv_mov_b32_e32 v8, 0x80000002                              // 000000001800: 7E7EFF02
\tv_mov_b32_e32 v7, 3                                       // 000000001808: 7E0E0403
\ts_memtime s[0:1]                                           // 000000001810: C0900000 00000000
\tglobal_load_dwordx4 v[4:7], v[0:1], off                    // 000000001820: DC508000 047F0000
\tglobal_store_dwordx4 v[2:3], v[6:9], off nt                // 000000001830: DC604000 067F0000
\tv_mov_b32_e32 v0, 0x40000000                              // 000000001840: 7E00FF00
\tv_mov_b32_e32 v1, 0x10000000                              // 000000001848: 7E01FF00
\ts_cbranch_scc1 40                                          // 000000001850: BF850028 <_Z5probePKDF16_S0_Pfiii+0x10>
\tv_mfma_f32_16x16x16_f16 v[0:3], v[0:1], v[2:3], 0         // 000000001860: D3CD0000 02020500
\tv_mfma_f32_16x16x16_f16 v[0:3], v[0:1], v[2:3], 0         // 000000001868: D3CD0000 02020500
"""
    funcs = amd._disasm(disasm)
    ins = funcs["_Z5probePKDF16_S0_Pfiii"]
    bodies = [b for _, b, _ in ins]
    assert amd._tags(bodies) == frozenset({0x80000002, 0x40000000})
    addrs = [a for a, _, _ in ins]
    mns = [amd._mnemonic(b) for b in bodies]
    assert "scratch_load" not in mns and mns.count("v_mfma_f32_16x16x16_f16") == 2
    code = amd._code(bodies, addrs, mns, [r for _, _, r in ins], "_Z5probePKDF16_S0_Pfiii")
    tagged = {op.probe for op in code if op.probe is not None}
    assert tagged == {0x80000002}
    assert any(op.in_loop for op in code)
    assert amd._mnemonic("scratch_store_dword off, v4, off") == "scratch_store"

    monkeypatch.setattr(amd, "_hip_functions", lambda file: [(
        dict(meta[0], arch="gfx942"), funcs
    )])
    (inst,) = amd.Amd().read_binaries([Path("/tmp/fake.bin")])
    assert inst.name == "_Z5probePKDF16_S0_Pfiii.kd" and inst.arch == "gfx942"
    assert inst.registers == 60 and inst.shared == 20480
    assert inst.instructions["v_mfma"] == 2 and inst.instructions["global_load"] == 1
    assert inst.instructions.get("buffer_load", 0) == 0
    assert inst.probes == frozenset({0x80000002, 0x40000000})


def test_power_sampler_reads_hwmon_with_instant_codes(tmp_path, monkeypatch):
    power = tmp_path / "power1_input"
    cap = tmp_path / "power1_cap"
    power.write_text("425000000\n")
    cap.write_text("650000000\n")
    monkeypatch.setattr(amd, "_hwmon_path", lambda card: (power, cap))
    sampler = amd._PowerSampler(
        {"56a24ecf03af2238": {"name": "AMD Instinct MI308X"}}, min_refresh_ns=1_000_000
    )
    assert sampler.why is None
    sampler.start()
    time.sleep(0.05)
    data = sampler.stop()
    sampler.close()
    assert data is not None and data.complete
    arr = data.samples["56a24ecf03af2238"]
    assert len(arr) >= 2 and data.sensor_kinds["56a24ecf03af2238"] == "instant"
    assert arr["power_w"][0] == pytest.approx(425.0)
    assert arr["power_limit_w"][0] == pytest.approx(650.0)
    assert arr["sensor_code"][0] == 1 and arr["limit_code"][0] == 1
    assert (arr["query_ns"] >= 0).all()
    assert data.min_refresh_by_uuid["56a24ecf03af2238"] == 1_000_000
    assert data.capture_window_mono_ns is not None
    missing = amd._PowerSampler({"x": {}}, fail_why="sensor gone")
    assert missing.why and "sensor gone" in missing.why


def test_power_scope_keeps_the_callers_env_and_widens_only_under_sudo():
    vendor = amd.Amd()
    env = {"HIP_VISIBLE_DEVICES": "2", "PATH": "/usr/bin"}
    assert vendor.power_scope(env) == env
    wide = vendor.power_scope(env, wide=True)
    assert "HIP_VISIBLE_DEVICES" not in wide
    assert wide[amd.HW_DEVICES_ENV] == "all" and wide["PATH"] == "/usr/bin"
    assert env["HIP_VISIBLE_DEVICES"] == "2"


def _two_cards():
    return [
        {"index": 0, "name": "AMD Instinct MI308X", "uuid": "9df375f0f4e516de",
         "pci": "0000:0A:00.0", "node": 2},
        {"index": 1, "name": "AMD Instinct MI308X", "uuid": "56a24ecf03af2238",
         "pci": "0000:80:00.0", "node": 3},
    ]


def test_power_sampling_covers_visible_cards_unless_explicitly_pinned(monkeypatch, tmp_path):
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    monkeypatch.setattr(amd, "_hwmon_path", lambda card: (tmp_path / "power1_input", None))
    monkeypatch.delenv(amd.HW_DEVICES_ENV, raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    vendor = amd.Amd()
    first, second = [card["uuid"] for card in _two_cards()]

    def targets(env, *, wide=False):
        return set(vendor.power_sampler(vendor.power_scope(env, wide=wide))._targets)

    assert vendor.hardware_devices({}) == [(0, first)]
    assert targets({}) == {first, second}
    assert targets({"HIP_VISIBLE_DEVICES": "1,0"}) == {first, second}
    assert targets({"HIP_VISIBLE_DEVICES": "1,0", amd.HW_DEVICES_ENV: "first"}) == {second}
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    assert targets({amd.HW_DEVICES_ENV: "all"}) == {second}
    assert targets({"HIP_VISIBLE_DEVICES": "0"}) == {first}
    assert targets({"HIP_VISIBLE_DEVICES": ""}) == set()
    assert targets({}, wide=True) == {first, second}


def _write_trace(root: Path, agents: list[str], pid: int = 123):
    out = root / "host" / str(pid)
    out.mkdir(parents=True, exist_ok=True)
    start = 5_000_000_000_000_000
    rows = []
    for i, agent in enumerate(agents):
        ts = start + i * 1000
        # Thread_Id (7000+i) is never the pid; the filename carries the real pid.
        rows.append(
            f'"KERNEL_DISPATCH","{agent}",1,0,{7000 + i},{i + 1},1,"_Z2ksPf.kd",{i + 1},'
            f'{ts},{ts + 500},0,0,4,4,16,64,1,1,256,1,1\n'
        )
    (out / f"{pid}_kernel_trace.csv").write_text(TRACE_HEADER + "".join(rows))


def test_dispatch_identity_tracks_the_sorted_trace_and_runtime_device(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    _write_trace(tmp_path, ["Agent 2", "Agent 3"])
    path = next(tmp_path.rglob("*_kernel_trace.csv"))
    header, first, second = path.read_text().splitlines(keepends=True)
    path.write_text(header + second + first)
    data = amd.Amd().read(tmp_path, _mi308x(), "1,0")
    assert data.dispatch_ids["device"].tolist() == [1, 0]
    for field in ("pid", "device", "start", "end"):
        assert np.array_equal(data.dispatch_ids[field], data.kernels[field])
    assert data.dispatch_ids["dispatch_id"].tolist() == [1, 2]


def test_trace_only_without_a_visibility_list_matches_the_runtime_window(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", lambda: _two_cards()[:1])
    _write_trace(tmp_path, ["Agent 2", "Agent 99"])
    data = amd.Amd().read(tmp_path, _mi308x(), None, devices=())
    assert data.hardware is None
    assert data.kernels["device"].tolist() == [0, -1]
    assert capture.profiled_windows(data, data.mangled[0], 123, device=0) == [
        (5_000_000_000_000_000, 5_000_000_000_000_500)
    ]


@pytest.mark.parametrize(("visible", "expected"), [
    (None, [0, 1]),
    ("1,0", [1, 0]),
    ("GPU-56a24e,0x9df375", [1, 0]),
    ("1,0x9df375", [1, 0]),
    ("", [-1, -1]),
])
def test_trace_ordinals_are_independent_of_the_hardware_subset(
    tmp_path, monkeypatch, visible, expected
):
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    _write_trace(tmp_path, ["Agent 2", "Agent 3"])
    vendor = amd.Amd()
    sampled = vendor.hardware_devices({vendor.devices_variable: visible} if visible is not None else {})
    for devices in ((), sampled):
        data = vendor.read(tmp_path, _mi308x(), visible, devices)
        assert data.kernels["device"].tolist() == expected


def test_trace_does_not_guess_an_unknown_hidden_or_ambiguous_agent(tmp_path, monkeypatch):
    cards = _two_cards()
    cards[0]["node"] = 0
    monkeypatch.setattr(amd, "_smi_cards", lambda: cards)
    _write_trace(tmp_path, ["Agent 0", "", "Agent -0", "Agent 3", "Agent 99"])
    vendor = amd.Amd()
    sampled = [(1, cards[1]["uuid"])]
    assert vendor.read(tmp_path, _mi308x(), "0", sampled).kernels["device"].tolist() == [
        0, -1, -1, -1, -1
    ]
    for visible in ("1,1", "GPU-", "unknown"):
        assert (vendor.read(tmp_path, _mi308x(), visible, sampled).kernels["device"] == -1).all()
    cards[1]["node"] = 0
    assert (vendor.read(tmp_path, _mi308x(), None, sampled).kernels["device"] == -1).all()


def test_kernel_pid_is_the_filename_pid_and_unknown_agents_are_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    # Agent 3 -> card1 (visible), Agent 2 -> card0 (not requested), Agent 99 -> unknown.
    _write_trace(tmp_path, ["Agent 3", "Agent 2", "Agent 99"])
    data = amd.Amd().read(tmp_path, _mi308x(), "1", [(1, "56a24ecf03af2238")])
    assert data.kernels["pid"].tolist() == [123, 123, 123]  # filename pid, never Thread_Id
    # card1 maps to visible ordinal 0; the non-requested card0 and the unknown agent are
    # isolated to -1 rather than blindly folded onto ordinal 0 (P0-2).
    assert data.kernels["device"].tolist() == [0, -1, -1]


def test_kernel_ordinal_follows_the_visible_order_for_multiple_devices(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    _write_trace(tmp_path, ["Agent 2", "Agent 3"])
    data = amd.Amd().read(
        tmp_path, _mi308x(), "0,1",
        [(0, "9df375f0f4e516de"), (1, "56a24ecf03af2238")],
    )
    assert data.kernels["device"].tolist() == [0, 1]


def test_pmc_dispatch_key_is_isolated_by_process_id(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    _write_trace(tmp_path, ["Agent 3"])  # pid 123, dispatch 1, correlation 1
    out = tmp_path / "host" / "123"
    start = 5_000_000_000_000_000
    # Two processes reuse (Agent 3, dispatch 1, correlation 1); only pid 123 was traced.
    counter_rows = []
    for pid, value in ((123, 40000.0), (456, 99999.0)):
        counter_rows.append(
            f'1,1,"Agent 3",1,{pid},123,256,1,"_Z2ksPf.kd",64,0,0,4,4,16,'
            f'"SQ_VALU_MFMA_BUSY_CYCLES",{value:.6f},{start},{start + 1000}\n'
        )
        counter_rows.append(
            f'1,1,"Agent 3",1,{pid},123,256,1,"_Z2ksPf.kd",64,0,0,4,4,16,'
            f'"GRBM_GUI_ACTIVE",4000.000000,{start},{start + 1000}\n'
        )
    (out / "123_counter_collection.csv").write_text(COUNTER_HEADER + "".join(counter_rows))
    data = amd.Amd().read(tmp_path, _mi308x(), "1", [(1, "56a24ecf03af2238")])
    hw = data.hardware
    assert hw is not None and hw.resolution == "per_dispatch"
    table = hw.samples[1]
    assert len(table) == 1
    # Only pid 123's MFMA (40000) is attributed; pid 456's 99999 must not leak in (P0-2).
    assert table["tensor_active_pct"][0] == pytest.approx(40000.0 / (1000.0 * 80 * 4) * 100.0)


def test_dcs_rejects_an_unconfirmable_pci_even_for_a_single_device(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    p = _mi308x()
    base = 5_000_000_000_000_000
    windows = [(base + i * 100_000, base + (i + 1) * 100_000, _dcs_window(142_000.0, 50.0, 90.0))
               for i in range(3)]
    path = tmp_path / "dcs_123_0000-ff-00.0.csv"
    _write_dcs(path, windows, pci="0000:ff:00.0")  # not a known card
    # Single requested device must NOT adopt the unknown PCI's series (P0-2 case 4).
    assert amd._dcs_hardware(path, p, [(1, "56a24ecf03af2238")], None) is None
    assert amd._dcs_merge([path], p, [(1, "56a24ecf03af2238")], None) is None
    # A confirmable PCI binds strictly to the matching requested device.
    good = tmp_path / "dcs_123_0000-80-00.0.csv"
    _write_dcs(good, windows, pci="0000:80:00.0")
    hw = amd._dcs_merge([good], p, [(1, "56a24ecf03af2238")], None)
    assert hw is not None and hw.uuids == {1: "56a24ecf03af2238"}


def test_clock_prefers_the_real_sclk_sensor_over_idle_deflated_grbm(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    p, base = _mi308x(), 5_000_000_000_000_000
    # A nearly-idle window: GRBM activity is tiny (1000 CU-cycles / 100 us = 10 MHz), but
    # the SCLK the tool sampled inside the window is the real working clock, 1500 MHz.
    windows = [(base + i * 100_000, base + (i + 1) * 100_000, _dcs_window(1_000.0, 50.0, 90.0))
               for i in range(3)]
    path = _dcs_path(tmp_path)
    _write_dcs(path, windows, sclk=1500.0)
    hw = amd._dcs_hardware(path, p, [(1, "56a24ecf03af2238")], None)
    table = hw.samples[1]
    # The clock curve is the in-window SCLK, never the idle-deflated GRBM activity rate (P1).
    assert table["sm_clock_mhz"].tolist() == pytest.approx([1500.0] * 3)
    assert table["effective_mfma_pct"].tolist() == pytest.approx(
        [v * 1500.0 / 1850.0 for v in table["tensor_active_pct"]]
    )
    # With no sensor answering inside the window, the clock and Effective MFMA are
    # unavailable (NaN); the GRBM activity rate is never substituted for a clock.
    _write_dcs(path, windows, sclk=None)
    blind = amd._dcs_hardware(path, p, [(1, "56a24ecf03af2238")], None)
    btable = blind.samples[1]
    assert np.isnan(btable["sm_clock_mhz"]).all()
    assert np.isnan(btable["effective_mfma_pct"]).all()
    assert np.isfinite(btable["tensor_active_pct"]).all()
    rates = amd._rates({"GRBM_GUI_ACTIVE": 4 * 1000.0}, 100_000, 80, 4, 1850.0)
    assert np.isnan(rates[amd.CLOCK_CURVE])  # the 10 MHz activity rate is not a clock


def test_power_average_sensor_is_labelled_average_and_lifecycle_is_safe(tmp_path, monkeypatch):
    power = tmp_path / "power1_average"
    power.write_text("300000000\n")
    monkeypatch.setattr(amd, "_hwmon_path", lambda card: (power, None))
    sampler = amd._PowerSampler({"56a24ecf03af2238": {"name": "AMD Instinct MI308X"}})
    sampler.start()
    time.sleep(0.03)
    data = sampler.stop()
    sampler.close()
    assert data is not None
    assert data.sensor_kinds["56a24ecf03af2238"] == "average"  # never "instant" (P1)
    # No hwmon found: every lifecycle field exists, so stop()/close() never raise (P1).
    dead = amd._PowerSampler({"x": {}}, fail_why="no sensor")
    dead.start()
    assert dead.stop() is None
    dead.close()


def test_power_truncation_marks_the_capture_incomplete(tmp_path, monkeypatch):
    power = tmp_path / "power1_input"
    power.write_text("200000000\n")
    monkeypatch.setattr(amd, "_hwmon_path", lambda card: (power, None))
    monkeypatch.setattr(amd, "POWER_MAX_ROWS", 3)
    sampler = amd._PowerSampler({"56a24ecf03af2238": {"name": "AMD Instinct MI308X"}})
    sampler.interval_s = 0.001
    sampler.start()
    time.sleep(0.05)
    data = sampler.stop()
    sampler.close()
    assert data is not None
    assert len(data.samples["56a24ecf03af2238"]) == 3
    assert data.complete is False and "truncated" in data.note  # P1


def test_gpus_processes_seen_is_a_real_probe_or_unknown(monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    monkeypatch.setattr(amd, "_processes_seen", lambda: None)
    assert [g.processes_seen for g in amd.Amd().gpus()] == [None, None]  # unknown, not 0
    monkeypatch.setattr(amd, "_processes_seen", lambda: {"9df375f0f4e516de": 2, "56a24ecf03af2238": 0})
    assert [g.processes_seen for g in amd.Amd().gpus()] == [2, 0]


def test_processes_seen_maps_drm_card_indices_to_physical_cards(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    monkeypatch.setattr(amd.shutil, "which", lambda name: "/usr/bin/rocm-smi")
    monkeypatch.setattr(
        amd, "_ask",
        lambda cmd: "PID 11 is using 2 DRM device(s):\n0 1 \nPID 22 is using 1 DRM device(s):\n1 \n",
    )
    drm = tmp_path / "drm"
    # Physical render nodes 128 and 136 with seven per-XCC partition nodes between them:
    # the DRM index is the physical ordinal (0, 1), not the raw render minor.
    for minor, pci in ((128, "0000:0a:00.0"), (136, "0000:80:00.0")):
        (drm / f"renderD{minor}").mkdir(parents=True)
        (tmp_path / pci).mkdir()
        (drm / f"renderD{minor}" / "device").symlink_to(tmp_path / pci)
    for minor in range(129, 136):
        (drm / f"renderD{minor}").mkdir()
        (tmp_path / f"amdgpu_xcp_{minor - 129}").mkdir()
        (drm / f"renderD{minor}" / "device").symlink_to(tmp_path / f"amdgpu_xcp_{minor - 129}")
    assert amd._processes_seen(drm_root=drm) == {
        "9df375f0f4e516de": 1, "56a24ecf03af2238": 2
    }
    # An index that resolves to no known card leaves the count unknown, never a guess.
    monkeypatch.setattr(amd, "_ask", lambda cmd: "PID 11 is using 1 DRM device(s):\n5 \n")
    assert amd._processes_seen(drm_root=drm) is None


def test_frequency_override_reaches_the_dcs_poll_interval(tmp_path, monkeypatch):
    monkeypatch.setattr(amd, "_find_rocprof", lambda: "/opt/rocm/bin/rocprofv3")
    monkeypatch.setattr(amd, "_dcs_library", lambda: Path("/tools/libwp_rocm_dcs-abc.so"))
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    vendor, p, raw = amd.Amd(), _mi308x(), Path("/tmp/raw")
    devices = [(1, "56a24ecf03af2238")]
    # The run's validated override outranks both the environment and the description, and
    # really becomes the tool's window length instead of a hardcoded period (P0-6).
    env = vendor.collector_environment(
        amd.HardwareMode.DIRECT, False, {amd.HW_FREQ_ENV: "5000"}, raw, p, devices,
        output_dir=tmp_path, freq_override_hz=40000,
    )
    assert int(env["WP_DCS_INTERVAL_US"]) == 25
    assert "freq_override_hz" in inspect.signature(vendor.collector_environment).parameters
    # collector_command and collector_environment decide from the same one-shot plan, so
    # dropping --pmc always coincides with an armed DCS environment (no no-metric hole).
    cmd = vendor.collector_command(
        amd.HardwareMode.DIRECT, False, {}, raw, p, devices,
        freq_override_hz=40000, output_dir=tmp_path,
    )
    assert "--pmc" not in cmd and env[amd.TOOL_LIB_ENV].endswith("libwp_rocm_dcs-abc.so")


@pytest.mark.parametrize(("scope", "configured", "override", "requested"), [
    ("first", "5000", None, 5000),
    ("first", "", None, 11000),
    ("all", "invalid", None, 5500),
    ("all", "7000", None, 7000),
    ("all", "7000", 40000, 40000),
])
def test_dcs_launch_metadata_uses_the_same_requested_frequency_as_the_plan(
    tmp_path, monkeypatch, scope, configured, override, requested
):
    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    monkeypatch.setattr(amd, "_find_rocprof", lambda: "mock-rocprof")
    monkeypatch.setattr(amd, "_dcs_library", lambda: "mock-dcs")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,0")
    monkeypatch.setenv(amd.HW_DEVICES_ENV, scope)
    monkeypatch.setenv(amd.HW_FREQ_ENV, configured)
    monkeypatch.setenv("WEAVEPROF_COLLECTOR_ROOT", str(tmp_path))
    raw = tmp_path / "raw"

    def stop_before_exec(program, args, env):
        assert int(env["WP_DCS_INTERVAL_US"]) == 1_000_000 // requested
        assert len(env["WP_DCS_PCI"].split(",")) == (2 if scope == "all" else 1)
        raise RuntimeError("stop before exec")

    monkeypatch.setattr(capture.os, "execvpe", stop_before_exec)
    with pytest.raises(RuntimeError, match="stop before exec"):
        capture.launch(_mi308x(), amd.HardwareMode.DIRECT, False, raw, ["dummy"], override)
    launch = json.loads((raw / capture.LAUNCH_FILE).read_text())
    assert launch["frequency_hz"] == launch["capture_plan"]["freq_hz"] == requested
    assert launch["capture_plan"]["configured_interval_ns"] == (1_000_000 // requested) * 1000


def test_dcs_budget_respects_the_secondary_floor_and_the_primary_cap():
    vendor, platform = amd.Amd(), _mi308x()
    devices = [(i, str(i)) for i in range(4)]
    env = {amd.HW_DEVICES_ENV: "all"}
    assert vendor.effective_frequency_hz(platform, (), env) is None
    assert vendor.effective_frequency_hz(platform, devices, env) == 5000
    slow = platform.model_copy(update={"metric_frequency_hz": 4000})
    assert vendor.effective_frequency_hz(slow, devices, env) == 4000


def test_per_dispatch_aggregates_carry_their_exact_dispatch_identity():
    p, start = _mi308x(), 5_000_000_000_000_000
    rows, keys = [], []
    # Two adjacent dispatches of one process: [start, start+100] and [start+100, start+200].
    for dispatch, corr, begin, end, mfma in (
        (1, 7, start, start + 100, 9000.0), (2, 8, start + 100, start + 200, 1000.0)
    ):
        for name, value in (("SQ_VALU_MFMA_BUSY_CYCLES", mfma), ("GRBM_GUI_ACTIVE", 4000.0)):
            rows.append({
                "Agent_Id": "Agent 3", "Dispatch_Id": dispatch, "Correlation_Id": corr,
                "Process_Id": 123, "Start_Timestamp": begin, "End_Timestamp": end,
                "Counter_Name": name, "Counter_Value": value,
            })
        keys.append(("Agent 3", dispatch, corr, 123, begin, end))
    by_node = {c["node"]: c for c in _two_cards()}
    hw = amd._hardware(
        rows, keys, {k[:4] for k in keys}, p, [(1, "56a24ecf03af2238")], by_node, None
    )
    table = hw.samples[1]
    assert hw.resolution == "per_dispatch"
    # Each aggregate keeps its own identity so alignment binds one dispatch exactly and
    # never averages the neighbour that starts where this one ends (P0-4).
    assert table["time"].tolist() == [start, start + 100]
    assert table["end_time"].tolist() == [start + 100, start + 200]
    assert table["pid"].tolist() == [123, 123]
    assert table["dispatch_id"].tolist() == [1, 2]
    assert table["correlation_id"].tolist() == [7, 8]
    assert table["tensor_active_pct"][0] > table["tensor_active_pct"][1]

