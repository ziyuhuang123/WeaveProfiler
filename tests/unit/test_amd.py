# ruff: noqa: E501
"""AMD MI308X platform plugin: rocm-smi JSON, rocprofv3 CSV curves, disassembly, power."""

import json
import time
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
    assert vendor.check_metric_set(_mi308x())["supported"] is True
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
    # With the periodic tool built, dispatch counting must stand down: one agent cannot
    # serve both services at once.
    monkeypatch.setattr(amd, "_dcs_library", lambda: Path("/tmp/libwp_rocm_dcs-abc.so"))
    sampled = vendor.collector_command(
        amd.HardwareMode.DIRECT, False, {}, Path("/tmp/raw"), _mi308x(),
        output_dir=Path("/tmp/out"),
    )
    assert "--pmc" not in sampled and sampled[-1] == "--"
    assert "--kernel-trace" in sampled and "--selected-regions" in sampled


def test_collector_environment_arms_the_periodic_device_counter_tool(tmp_path, monkeypatch):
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
    assert env["WP_DCS_OUT"] == str(tmp_path / amd.DCS_FILE)
    assert env["WP_DCS_PCI"] == "0000:80:00.0"
    assert 10_000 <= 1_000_000 // int(env["WP_DCS_INTERVAL_US"]) <= 20_000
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
    rows = [
        f'"KERNEL_DISPATCH","Agent 3",1,0,123,3,1,"_Z2ksPf.kd",4,{start},{end},0,0,4,4,16,64,1,1,256,1,1\n',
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
    assert hw.missing == ()
    table = hw.samples[1]
    assert len(table) == 1 and table["time"][0] == 5_000_000_000_000_000
    # GRBM counts once per XCC (4000/4 = 1000 CU-cycles), busy CU once per CU, and the
    # MFMA counter once per SIMD, so it alone needs the extra four-wide divisor.
    assert table["tensor_active_pct"][0] == pytest.approx(40000.0 / (1000.0 * 80 * 4) * 100.0)
    assert table["sm_active_pct"][0] == pytest.approx(72000.0 / (1000.0 * 80) * 100.0)
    assert table["sm_clock_mhz"][0] == pytest.approx(1000.0)
    assert table["sm_clock_max_mhz"][0] == 1850.0
    assert table["effective_mfma_pct"][0] == pytest.approx(12.5 * 1000.0 / 1850.0)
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


def _write_dcs(path, windows, *, pci="0000:80:00.0", cu=80, xcc=4, names=amd.PMC_COUNTERS):
    lines = [
        "# wp_dcs 1", f"# agent pci={pci} cu={cu} xcc={xcc}", "# interval_us 50",
        "# counters " + " ".join(names),
    ]
    for seq, (begin, end, values) in enumerate(windows, start=2):
        head = ["S", str(seq), str(begin), str(end), str(len(names))]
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
    path = tmp_path / amd.DCS_FILE
    _write_dcs(path, windows)
    names, meta, rows = amd._dcs_series(path)
    assert names == list(amd.PMC_COUNTERS) and len(rows) == 4
    assert meta == {"pci": "0000:80:00.0", "cu": "80", "xcc": "4"}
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
    assert hw.frequency_hz == 10_000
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
    rates = amd._rates(
        {"GRBM_GUI_ACTIVE": 4 * gui, "SQ_BUSY_CU_CYCLES": 80 * gui * 0.997,
         "SQ_VALU_MFMA_BUSY_CYCLES": 80 * gui * 2.78},
        90_000, 80, 4, 1850.0,
    )
    assert rates["sm_active_pct"] == pytest.approx(99.7)
    assert rates["tensor_active_pct"] == pytest.approx(69.5)
    assert rates[amd.CLOCK_CURVE] == pytest.approx(1422.2, abs=0.1)
    assert rates["effective_mfma_pct"] < rates["tensor_active_pct"]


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
    _write_dcs(tmp_path / amd.DCS_FILE, [
        (base + i * 90_000, base + (i + 1) * 90_000, _dcs_window(128_000.0, pct, 97.0))
        for i, pct in enumerate((5.0, 60.0, 99.0, 40.0, 2.0))
    ])
    data = amd.Amd().read(
        tmp_path, _mi308x(), "1", [(1, "56a24ecf03af2238")], output_dir=tmp_path
    )
    hw = data.hardware
    assert hw is not None and hw.resolution == "time_series"
    assert len(hw.samples[1]) == 5 and hw.frequency_hz == 11_111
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
