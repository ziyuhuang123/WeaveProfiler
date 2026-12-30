"""Offline tests for the PPU (ZW-M890P) platform backend.

No device, collector or disassembler is needed: detection is driven by a stubbed
listing, and the readers are driven by recorded tool output.
"""

import csv
from pathlib import Path

import numpy as np
import pytest

from weaveprof.backends import VENDORS, detect, load, tools
from weaveprof.backends.base import Gpu, HardwareCurve
from weaveprof.backends.ppu import backend as ppu
from weaveprof.backends.ppu.backend import (
    Ppu,
    _dispatch_offset,
    _functions,
    _hardware,
    _mnemonic,
    _resources,
    _tags,
)
from weaveprof.engine.formats.vocab import HardwareMode

# Real `asys stats -r ppu_metric_trace --format csv` fragments recorded on device 1
# (ZW-M890P, driver 2.2.0-r4b602, asys 2.1.2), physical device 1, 10 kHz requested.
PPU_CSV = Path(__file__).parents[1] / "data" / "ppu"
# The export-to-report offset measured on that capture, shared by every dispatch.
REAL_OFFSET = 40312746826644

ISA = """Disassembly of section .text.kernel._Z10tiled_gemmPK6__halfS1_Pfiii:

0000000000000000 <_Z10tiled_gemmPK6__halfS1_Pfiii>:
       0: 00 00 00 00 20 40 80 56      \tv.mov.alllane.b32\tvreg1, 0x0
      08: 00 00 00 00 00 00 00 08      \ts.nop
      10: 00 00 00 00 00 80 80 3f      \tsmem.get.time\tsreg[2:3]
      18: 00 00 00 00 00 00 82 3f      \tv.mov.b32\tvreg8, 0x1
      20: 00 00 00 00 00 00 83 3f      \tvmem.st.b32x4.ga.kp4\tvreg[6:9], [vreg11] @sreg[44:45]
      28: 00 00 00 00 00 00 84 3f      \tv.mma.f32.f16.m16n16k16\tvreg[12:19], vreg[20:23]
      30: 00 00 00 00 00 00 85 3f      \tv.mov.b32\tvreg30, 0x40000000
      38: 00 00 00 00 00 00 86 3f      \tvmem.st.b32.ga\tvreg30, [vreg31] @sreg[44:45]
      40: 00 00 00 00 00 00 87 3f      \tvmem.st.b32.ga.p\tvreg32, [vreg33]
      48: 00 00 00 00 00 00 88 3f      \ts.cbr.az\temsk, 0x2 <BB0_1>
"""

RESOURCES = """Func 1: _Z10tiled_gemmPK6__halfS1_Pfiii
Func 1 _Z10tiled_gemmPK6__halfS1_Pfiii RESOURCE INFO:
mma_en:1
reserved_smem:0
vreg_number:128
sreg_number:96
shared_memory_size:16384
STACK SIZE:0
"""


class _Done:
    def __init__(self, stdout: str) -> None:
        self.stdout = stdout
        self.returncode = 0


def _gpu(name: str) -> Gpu:
    return Gpu(index=0, name=name, uuid="GPU-0", pci="00000001:1B:00.0", processes_seen=0)


def test_the_ppu_vendor_is_asked_before_the_generic_one():
    assert isinstance(VENDORS[0], Ppu)
    assert [type(v).__name__ for v in VENDORS] == ["Ppu", "Amd", "Ascend", "Nvidia"]


def test_a_zw_m890p_listing_is_claimed_by_the_ppu_vendor(monkeypatch):
    listed = [_gpu("ZW-M890P")]
    monkeypatch.setattr(Ppu, "gpus", lambda self: listed)
    found = detect()
    assert found.platform is not None
    assert found.platform.name == "ZW-M890P"
    assert found.platform.vendor == "ppu"
    assert found.known == ("ZW-M890P",) or "ZW-M890P" in found.known


def test_another_vendors_listing_falls_through(monkeypatch):
    monkeypatch.setattr(Ppu, "gpus", lambda self: [])
    monkeypatch.setattr("weaveprof.backends.amd.backend.Amd.gpus", lambda self: [])
    monkeypatch.setattr("weaveprof.backends.ascend.backend.Ascend.gpus", lambda self: [])
    monkeypatch.setattr(
        "weaveprof.backends.nvidia.backend.Nvidia.gpus",
        lambda self: [_gpu("NVIDIA H20")],
    )
    found = detect()
    assert found.platform is not None
    assert found.platform.vendor == "nvidia"


def test_the_description_matches_the_listing_name_with_hyphens():
    vendor = Ppu()
    gpus = [_gpu("ZW-M890P")]
    name, _ = vendor.platform_name(gpus, (load("zw_m890p"),))
    assert name == "ZW-M890P"
    assert vendor.fallback_platform(gpus)[0] is None


def test_wide_power_scope_never_restores_the_parent_device_restriction(monkeypatch):
    """P1-4: a parent restriction must not reappear between power_scope and NVML."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    vendor = Ppu()
    scope = vendor.power_scope({"CUDA_VISIBLE_DEVICES": "1"}, wide=True)
    assert scope["WEAVEPROF_HW_DEVICES"] == "all"
    assert "CUDA_VISIBLE_DEVICES" not in scope
    seen = []
    monkeypatch.setattr(
        Ppu,
        "hardware_devices",
        lambda self, env: seen.append(dict(env)) or [(0, "GPU-AAAA-0000"), (3, "GPU-DDDD-3333")],
    )
    sampler = vendor.power_sampler(scope, load("zw_m890p"))
    assert seen == [scope]
    assert "CUDA_VISIBLE_DEVICES" not in seen[0]
    assert sampler._want_uuids == {"aaaa0000", "dddd3333"}
    # Direct runs retain the old PPU behavior: run.json wins, otherwise inherit the caller.
    assert vendor.power_scope({}, wide=False)["CUDA_VISIBLE_DEVICES"] == "2"
    assert vendor.power_scope(
        {"CUDA_VISIBLE_DEVICES": "1"}, wide=False
    )["CUDA_VISIBLE_DEVICES"] == "1"


def test_the_description_declares_the_measured_device_limits():
    platform = load("zw_m890p")
    assert platform.warp_size == 32
    assert platform.compute_units == 39
    assert platform.unit.threads == 2048
    assert platform.unit.ctas == 64
    assert platform.unit.registers == 131072
    assert platform.unit.shared == 262144
    assert platform.metric_set == "none"
    assert {c.name for c in platform.curves} == {
        "sm_active_pct", "fp32_pipe_pct", "dram_read_pct", "dram_write_pct"
    }
    assert all(c.scale == 1.0 for c in platform.curves)
    # Measured on the device: %globaltimer ticks at %clock64 / 1.5, and the two dies read
    # their own static zero (a device-wide rendezvous still shows the step between them).
    assert platform.timer_hz == 866666667
    assert [d.units for d in platform.timer_domains] == [
        tuple(range(20)), tuple(range(20, 40))
    ]


def test_the_collector_tool_is_named_after_the_executable_found(monkeypatch):
    """The collector lookup falls back to the other vendor's executable: the tool reported
    must be the one that was found, not this vendor's name for it."""
    for path, name in (("/usr/bin/asys", "asys"), ("/usr/bin/nsys", "nsys")):
        monkeypatch.setattr("weaveprof.backends.ppu.backend._collector", lambda p=path: p)
        listed = {t.role: t for t in Ppu().tools()}
        assert listed["collector"].name == name
        assert listed["collector"].path == path


@pytest.mark.parametrize(
    ("opcode", "expected"),
    [
        ("v.mma.f32.f16.m16n16k16", "v.mma.f32"),
        ("vmem.st.b32x4.ga.kp4", "vmem.st.b32x4"),
        ("vmem.st.b32.ga", "vmem.st.b32"),
        ("vmem.st.b32.ga.p", "vmem.st.b32.p"),
        ("vmem.ld.b32.ga.p", "vmem.ld.b32.p"),
        ("s.wait", "s.wait"),
    ],
)
def test_mnemonics_keep_the_private_marker_and_drop_qualifiers(opcode, expected):
    assert _mnemonic(opcode) == expected


def test_the_isa_reader_finds_the_function_and_its_instructions():
    found = _functions(ISA)
    assert len(found) == 1
    name, body, addresses = found[0]
    assert name == "_Z10tiled_gemmPK6__halfS1_Pfiii"
    assert len(body) == len(addresses) == 10
    assert addresses[0] == 0 and addresses[-1] == 0x48


def test_probe_tags_come_from_the_literal_stored_in_the_third_word():
    _, body, _ = _functions(ISA)[0]
    tags = _tags(body)
    assert 1 in tags  # the probe's own id
    assert 0x40000000 in tags  # the entry anchor


def test_resources_are_read_per_function():
    found = _resources(_Done(RESOURCES))
    assert found == {"_Z10tiled_gemmPK6__halfS1_Pfiii": (128, 16384)}


def _ops(body, addresses, labels=None):
    from weaveprof.backends.ppu.backend import _code, _mnemonic

    mnemonics = [_mnemonic(text.split("\t", 1)[0]) for text in body]
    return _code(body, addresses, mnemonics, labels)


def test_a_forward_jump_marks_no_loop_and_a_back_edge_marks_its_body():
    """P1-1: the displacement is signed; a backward branch's target..branch span is a
    loop, a forward jump's is not. Before the fix every in_loop was False."""
    body = [
        "v.mov.b32\tvreg1, 0x0",
        "s.nop",
        "v.mma.f32.f16.m16n16k16\tvreg[1:2], vreg[3:4]",
        "s.cbr.az\temsk, -0x3 <BB0_1>",  # at 0x18: 0x18 + 8 - 3*8 = 0x08
        "s.nop",
        "s.cbr.az\temsk, 0x1 <BB0_2>",  # at 0x28: forward to 0x38
        "s.nop",
    ]
    addresses = [0x00, 0x08, 0x10, 0x18, 0x20, 0x28, 0x30]
    assert [op.in_loop for op in _ops(body, addresses)] == [
        False, True, True, True, False, False, False
    ]


def test_an_unsigned_twos_complement_displacement_is_sign_extended():
    """P1-1: -3 printed as the 32-bit word 0xfffffffd is the same back-edge."""
    body = [
        "s.nop",
        "v.mma.f32.f16.m16n16k16\tvreg[1:2], vreg[3:4]",
        "s.cbr.az\temsk, 0xfffffffd <BB0_1>",  # at 0x10: 0x10 + 8 - 3*8 = 0x00
        "s.nop",
    ]
    addresses = [0x00, 0x08, 0x10, 0x18]
    assert [op.in_loop for op in _ops(body, addresses)] == [True, True, True, False]


def test_nested_loops_mark_both_bodies():
    body = [
        "s.nop",  # 0x00 outer head
        "s.nop",  # 0x08 inner head
        "v.mma.f32.f16.m16n16k16\tvreg[1:2], vreg[3:4]",  # 0x10 inner body
        "s.cbr.az\temsk, -0x3 <BB0_2>",  # 0x18 -> 0x08 (inner)
        "s.nop",  # 0x20 outer-only body
        "s.cbr.az\temsk, -0x6 <BB0_1>",  # 0x28 -> 0x00 (outer)
        "s.nop",  # 0x30 after both
    ]
    addresses = [0x00, 0x08, 0x10, 0x18, 0x20, 0x28, 0x30]
    assert [op.in_loop for op in _ops(body, addresses)] == [
        True, True, True, True, True, True, False
    ]


def test_an_absolute_target_annotation_and_a_resolved_label_are_back_edges():
    from weaveprof.backends.ppu.backend import _branch_labels

    body = [
        "s.nop",  # 0x00
        "s.nop",  # 0x08
        "s.cbr.az\temsk, 0x0 <0x8>",  # 0x10: absolute annotation -> 0x08
        "s.nop",  # 0x18
        "s.cbr.az\temsk, 0x2 <BB0_1>",  # 0x20: label resolves to 0x08, not +2 forward
        "s.nop",  # 0x28
    ]
    addresses = [0x00, 0x08, 0x10, 0x18, 0x20, 0x28]
    labels = {"BB0_1": 0x08}
    assert [op.in_loop for op in _ops(body, addresses, labels)] == [
        False, True, True, True, True, False
    ]
    text = (
        "Disassembly of section .text.kernel.k:\n\n"
        "0000000000000000 <k>:\n"
        "       0: 00 00 00 00 00 00 00 00      \ts.nop\n"
        "0000000000000008 <BB0_1>:\n"
        "       8: 00 00 00 00 00 00 00 00      \ts.nop\n"
    )
    assert _branch_labels(text) == [{"k": 0x00, "BB0_1": 0x08}]


def test_the_binary_reader_wires_branch_labels_into_the_loop_flags(tmp_path, monkeypatch):
    isa_text = (
        "Disassembly of section .text.kernel._Z10tiled_gemmPK6__halfS1_Pfiii:\n\n"
        "0000000000000000 <_Z10tiled_gemmPK6__halfS1_Pfiii>:\n"
        "       0: 00 00 00 00 00 00 00 00      \ts.nop\n"
        "0000000000000008 <BB0_1>:\n"
        "       8: 00 00 00 00 00 00 00 00      \tv.mov.b32\tvreg1, 0x0\n"
        "      10: 00 00 00 00 00 00 00 00      \ts.cbr.az\temsk, 0x2 <BB0_1>\n"
        "      18: 00 00 00 00 00 00 00 00      \ts.nop\n"
    )

    def fake_ask(command, timeout=60, env=None):
        return _Done(isa_text if "--dump-isa" in command else RESOURCES)

    monkeypatch.setattr("weaveprof.backends.ppu.backend._ask", fake_ask)
    binary = tmp_path / "k.o"
    binary.write_bytes(b"")
    (instance,) = Ppu().read_binaries([binary])
    assert [op.in_loop for op in instance.code] == [False, True, True, False]


def test_the_collector_asks_for_device_metrics_on_every_collection(tmp_path, monkeypatch):
    monkeypatch.setattr("weaveprof.backends.ppu.backend._collector", lambda: "/usr/bin/asys")
    monkeypatch.setattr(
        Ppu, "hardware_devices", lambda self, env: [(2, "GPU-1194d31d-0622-072c-0000-000000000000")]
    )
    vendor = Ppu()
    platform = load("zw_m890p")
    for trace_only in (True, False):
        command = vendor.collector_command(
            HardwareMode.DIRECT, trace_only, {}, tmp_path, platform, devices=[]
        )
        assert "--ppu-metrics-device=2" in command
        assert f"--ppu-metrics-set={platform.metric_set}" in command
        assert "--ppu-metrics-list=" + ",".join(c.metrics[0] for c in platform.curves) in command
        assert "--capture-range=hggcProfilerApi" in command
        assert "--trace=hggc" in command
    off = vendor.collector_command(HardwareMode.OFF, True, {}, tmp_path, platform, devices=[])
    assert not any(c.startswith("--ppu-metrics") for c in off)


def _kernel_db(path, dispatches):
    """dispatches: (globalPid, deviceId, start, end) rows; one kernel name pair."""
    import sqlite3

    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
        db.execute("INSERT INTO StringIds VALUES (1, '_Z10tiled_gemmPK6__halfS1_Pfiii')")
        db.execute("INSERT INTO StringIds VALUES (2, 'tiled_gemm')")
        db.execute(
            "CREATE TABLE HGPTI_ACTIVITY_KIND_KERNEL (globalPid INTEGER, deviceId INTEGER,"
            " start INTEGER, end INTEGER, mangledName INTEGER, demangledName INTEGER)"
        )
        for gpid, device, start, end in dispatches:
            db.execute(
                "INSERT INTO HGPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, 1, 2)",
                (gpid, device, start, end),
            )


def test_doctor_gpm_reports_physical_devices_without_claiming_ownership(monkeypatch):
    from weaveprof.engine import capture

    calls = []
    sdk = "/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi"

    def ask(cmd, timeout=60):
        calls.append(cmd)
        if cmd[0] == "asys":
            return _Done("PASS")
        assert timeout <= 5
        if cmd[-1] == "-g":
            return _Done(
                "PPU 7 GPM stream state: Enabled.\nPPU 2 GPM stream state: Disabled.\n"
                "warning: PPU 9 GPM stream state: Enabled.\n"
            )
        return _Done(" PPU 2 GPM sample state: Disabled.\nPPU 7 GPM sample state: Enabled.")

    monkeypatch.setattr(ppu.shutil, "which", lambda exe: exe if exe == sdk else None)
    monkeypatch.setattr(ppu, "_collector", lambda: "asys")
    monkeypatch.setattr(ppu, "_ask", ask)
    platform = load("zw_m890p")
    result = capture.check_metric_set(platform)
    assert result["supported"] is True
    assert result["gpm"]["devices"] == [
        {"index": 2, "stream": False, "sample": False},
        {"index": 7, "stream": True, "sample": True},
    ]
    assert "may contend" in result["gpm"]["why"]
    assert "physical PPU 7" in result["gpm"]["why"]
    assert calls[1:] == [[sdk, "gpm", "-g"], [sdk, "gpm", "--get-sample-state"]]
    for mode in (HardwareMode.DIRECT, HardwareMode.SUDO):
        ok, detail = Ppu().available(mode, platform)
        assert ok and "untested" in detail
    assert all("sudo" not in cmd and "-s" not in cmd for cmd in calls)


@pytest.mark.parametrize("failure", ["missing", "nonzero", "timeout", "invalid", "undecodable"])
def test_unknown_gpm_is_not_disabled(monkeypatch, failure):
    def ask(cmd, timeout):
        assert failure != "missing"
        if failure == "timeout":
            return None
        if failure == "undecodable":
            raise UnicodeError
        if failure == "invalid":
            return _Done("PPU 0 GPM stream state: N/A")
        result = _Done("PPU 0 GPM stream state: Disabled.")
        result.returncode = 1
        return result

    monkeypatch.setattr(ppu.shutil, "which", lambda exe: None if failure == "missing" else exe)
    monkeypatch.setattr(ppu, "_ask", ask)
    result = ppu._gpm_status()
    assert result["devices"] == [] and "unknown" in result["why"]


def test_gpm_duplicate_and_missing_fields_remain_unknown(monkeypatch):
    monkeypatch.setattr(ppu.shutil, "which", lambda exe: exe)
    monkeypatch.setattr(
        ppu, "_ask", lambda cmd, timeout: _Done(
            "PPU 1 GPM stream state: Enabled.\nPPU 1 GPM stream state: Disabled.\n"
            "PPU 3 GPM stream state: Disabled.\n"
        ),
    )
    result = ppu._gpm_status()
    assert result["devices"] == [
        {"index": 1, "stream": None, "sample": None},
        {"index": 3, "stream": False, "sample": None},
    ]
    assert "incomplete" in result["why"]


def test_empty_ppu_capture_keeps_trace_and_suggests_a_pre_run_check(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from weaveprof.engine.pipeline import _Call

    _kernel_db(tmp_path / "collect-0.sqlite", [(123 << 24, 3, 1000, 1100)])
    (tmp_path / "collect-0.asysrep").touch()
    monkeypatch.setattr(ppu, "_gpm_status", lambda: pytest.fail("post-run GPM query"))
    monkeypatch.setattr(ppu, "_stats_csv", lambda *args: [])
    platform = load("zw_m890p")
    data = Ppu().read(tmp_path, platform, None, [(3, "GPU-abc")])
    assert data.hardware is None and len(data.kernels) == 1
    run = SimpleNamespace(hardware=HardwareMode.DIRECT)

    def block(why=None):
        return _Call._hardware(
            run, ([], data), "test", {0: None}, None, why, platform=platform
        )[0][1]

    assert "no GPU metrics" in block()["why"]
    failure = block("collector refused access")
    assert "collector refused access" in failure["why"]
    assert "ppu-smi gpm -g" in failure["why"]
    assert failure["not_collected"] and not failure["available"]
    run.hardware = HardwareMode.OFF
    assert "gpm" not in block()["why"]


def test_gpm_disabled_does_not_promise_exclusive_counters(monkeypatch):
    def ask(cmd, timeout):
        kind = "stream" if cmd[-1] == "-g" else "sample"
        return _Done(f"PPU 3 GPM {kind} state: Disabled.")

    monkeypatch.setattr(ppu.shutil, "which", lambda exe: exe)
    monkeypatch.setattr(ppu, "_ask", ask)
    status = ppu._gpm_status()
    assert status["devices"] == [{"index": 3, "stream": False, "sample": False}]
    assert "ownership is unknown" in status["why"]


def _kern_row(device, pid, start, name="tiled_gemm"):
    # The collector's kernel report spells the device column `DevId`.
    return {"DevId": str(device), "PID": str(pid), "Kernel Name": name,
            "Kernel Start (ns)": str(start)}


def _ppu_metric_rows(name):
    with (PPU_CSV / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _real_capture(tmp_path, monkeypatch, metric_file, device=1, pid=347322):
    """A capture whose metric rows are a real CSV fragment and whose two dispatches
    agree on the offset measured on that same capture."""
    database = tmp_path / "collect-x.sqlite"
    rows = _ppu_metric_rows(metric_file)
    times = sorted({int(r["Start (ns)"]) for r in rows})
    _kernel_db(database, [
        (pid << 24, device, times[0] + REAL_OFFSET, times[0] + REAL_OFFSET + 100),
        (pid << 24, device, times[-1] + REAL_OFFSET, times[-1] + REAL_OFFSET + 100),
    ])
    report = tmp_path / "collect-x.asysrep"
    report.write_bytes(b"")
    kernel_rows = [_kern_row(device, pid, times[0]), _kern_row(device, pid, times[-1])]
    monkeypatch.setattr(
        "weaveprof.backends.ppu.backend._stats_csv",
        lambda _report, stem, _rule: rows if stem == "metrics" else kernel_rows,
    )
    return report, database, times


def _device_metrics():
    """Legacy device-state captures expose fractions and a clock, not PM counters."""
    return load("zw_m890p").model_copy(update={
        "metric_set": "device",
        "curves": (
            HardwareCurve(name="sm_active_pct", scale=100.0,
                          metrics=("device__state_compute_utilization",)),
            HardwareCurve(name="memory_allocated_pct", scale=100.0,
                          metrics=("device__state_memory_utilization",)),
            HardwareCurve(name="sm_clock_mhz", unit="mhz",
                          metrics=("device__state_cu_clock_frequency",)),
        ),
    })


@pytest.mark.parametrize(("output", "valid"), [("PASS", True), ("FAIL", False), ("", False)])
def test_check_the_same_counter_list_that_is_collected(monkeypatch, output, valid):
    monkeypatch.setattr(ppu.shutil, "which", lambda exe: None)
    platform = load("zw_m890p")
    calls = []
    monkeypatch.setattr("weaveprof.backends.ppu.backend._collector", lambda: "asys")
    monkeypatch.setattr(
        "weaveprof.backends.ppu.backend._ask", lambda cmd: calls.append(cmd) or _Done(output)
    )
    assert Ppu().check_metric_set(platform)["supported"] is valid
    expected = ",".join(c.metrics[0] for c in platform.curves)
    assert calls == [["asys", "profile", "--check-ppu-metrics-list=" + expected]]


def test_pm_counters_use_native_percent_and_require_the_whole_group(tmp_path, monkeypatch):
    platform = load("zw_m890p")
    database = tmp_path / "collect-x.sqlite"
    _kernel_db(database, [(987 << 24, 2, 1000, 1100)])
    rows = [
        {"Device ID": "2", "Start (ns)": "500", "Name": curve.metrics[0], "Value": str(value)}
        for curve, value in zip(platform.curves, (99.0, 43.5, 1.23, 0.04), strict=True)
    ]
    monkeypatch.setattr(
        "weaveprof.backends.ppu.backend._stats_csv",
        lambda _report, stem, _rule: rows if stem == "metrics" else [_kern_row(2, 987, 500)],
    )
    args = (tmp_path / "collect-x.asysrep", database, platform, [(2, "GPU-a")], 10000)
    hardware = _hardware(*args)
    assert hardware is not None
    assert hardware.samples[2]["fp32_pipe_pct"].tolist() == [43.5]
    assert hardware.samples[2]["dram_read_pct"].tolist() == [1.23]
    assert hardware.samples[2]["dram_write_pct"].tolist() == [0.04]
    # A counter available only outside the kernel must not make partial rows valid.
    rows.extend(dict(row, **{"Start (ns)": "800"}) for row in (rows[0], rows[2], rows[3]))
    with pytest.raises(ValueError, match="fp32_pipe_pct"):
        _hardware(*args)
    del rows[3:]
    with pytest.raises(ValueError, match="dram_write_pct"):
        _hardware(*args)


def test_the_device_utilization_curves_convert_the_collectors_fraction_to_percent(
    tmp_path, monkeypatch
):
    """The vendor's `device__state_*_utilization` rows are fractions of peak in [0, 1]
    even though their Unit column says `%`: a busy GEMM reads 1.0, not 100.0. Reading
    them as percent drew Panel A flat at 0-1% over 39 busy SMs."""
    report, database, times = _real_capture(
        tmp_path, monkeypatch, "ppu_metric_trace_busy.csv"
    )
    hardware = _hardware(
        report, database, _device_metrics(), [(1, "GPU-a")],
        10000,
    )
    assert hardware is not None
    table = hardware.samples[1]
    assert table["time"].tolist() == [t + REAL_OFFSET for t in times]
    # Idle 0.0, first busy 0.1, then the saturated 0.9 / 1.0 / 1.0 of the real capture.
    assert table["sm_active_pct"].tolist() == [0.0, 0.0, 10.0, 10.0, 90.0, 100.0, 100.0]
    # This GEMM allocates ~0.2% of the card's memory: the true reading is 0, not invented.
    assert table["memory_allocated_pct"].tolist() == [0.0] * 7
    assert np.allclose(table["sm_clock_mhz"], 1300.0)
    assert hardware.missing == ()


def test_the_memory_curve_is_the_collectors_allocated_memory_fraction(tmp_path, monkeypatch):
    """`device__state_memory_utilization` is `(%) of allocated device memory used by all
    processes`: a 64 GiB allocation on a 144 GiB card reads 0.4, i.e. 40%."""
    report, database, times = _real_capture(
        tmp_path, monkeypatch, "ppu_metric_trace_memory.csv"
    )
    hardware = _hardware(
        report, database, _device_metrics(), [(1, "GPU-a")],
        10000,
    )
    assert hardware is not None
    table = hardware.samples[1]
    assert table["time"].tolist() == [t + REAL_OFFSET for t in times]
    assert table["memory_allocated_pct"].tolist() == [30.0, 40.0, 40.0, 40.0]
    assert table["sm_active_pct"].tolist() == [80.0, 80.0, 80.0, 80.0]


def test_the_kernel_report_device_column_is_read_under_either_spelling(tmp_path, monkeypatch):
    """asys 2.1.2 writes `DevId` in the kernel report and `Device ID` in the metric
    report; both name the same physical index, so both must align."""
    database = tmp_path / "collect-x.sqlite"
    _kernel_db(database, [(347322 << 24, 2, 1000000, 1000100), (347322 << 24, 2, 1200000, 1200100)])
    report = tmp_path / "collect-x.asysrep"
    report.write_bytes(b"")
    metric_rows = [
        {"Device ID": "2", "Start (ns)": "0", "Name": "device__state_cu_clock_frequency",
         "Value": "1300000000.0", "Unit": "Hz"},
        {"Device ID": "2", "Start (ns)": "0", "Name": "device__state_compute_utilization",
         "Value": "0.42"},
        {"Device ID": "2", "Start (ns)": "100000", "Name": "device__state_cu_clock_frequency",
         "Value": "1300000000.0", "Unit": "Hz"},
        {"Device ID": "2", "Start (ns)": "100000", "Name": "device__state_compute_utilization",
         "Value": "0.55"},
    ]
    for column in ("DevId", "Device ID"):
        kernel_rows = [
            {column: "2", "PID": "347322", "Kernel Name": "tiled_gemm",
             "Kernel Start (ns)": "200500"},
            {column: "2", "PID": "347322", "Kernel Name": "tiled_gemm",
             "Kernel Start (ns)": "500"},
        ]
        monkeypatch.setattr(
            "weaveprof.backends.ppu.backend._stats_csv",
            lambda _report, stem, _rule, rows=kernel_rows: (
                metric_rows if stem == "metrics" else rows
            ),
        )
        hardware = _hardware(
            report, database, _device_metrics(), [(2, "GPU-a")], 10000
        )
        assert hardware is not None
        table = hardware.samples[2]
        assert table["time"].tolist() == [999500, 1099500]
        assert table["sm_active_pct"].tolist() == pytest.approx([42.0, 55.0])


def _clock_hardware(tmp_path, monkeypatch, value_column, unit, raw):
    report = tmp_path / "collect-x.asysrep"
    database = tmp_path / "collect-x.sqlite"
    report.write_bytes(b"")
    database.write_bytes(b"")
    row = {
        "Device ID": "2", "Start (ns)": "0",
        "Name": "device__state_cu_clock_frequency", value_column: raw,
    }
    if unit is not None:
        row["Unit"] = unit
    monkeypatch.setattr(
        "weaveprof.backends.ppu.backend._stats_csv",
        lambda _report, stem, _rule: [row] if stem == "metrics" else [_kern_row(2, 347322, 0)],
    )
    monkeypatch.setattr("weaveprof.backends.ppu.backend._dispatch_offset", lambda *_args: 0)
    return _hardware(report, database, _device_metrics(), [(2, "GPU-a")], 10000)


@pytest.mark.parametrize(
    "value_column, unit, raw",
    [
        ("Value", "Hz", "1300000000"),
        ("Value", "kHz", "1300000"),
        ("Value (MHz)", None, "1300"),
        ("Value", "GHz", "1.3"),
        ("Value [kHz]", None, "1300000"),
    ],
)
def test_the_clock_curve_uses_only_its_declared_frequency_unit(
    tmp_path, monkeypatch, value_column, unit, raw
):
    """P1-5: explicit Hz/kHz/MHz/GHz metadata, not the values' magnitude, sets the scale."""
    hardware = _clock_hardware(tmp_path, monkeypatch, value_column, unit, raw)
    assert hardware is not None
    assert hardware.samples[2]["sm_clock_mhz"].tolist() == [pytest.approx(1300.0)]


@pytest.mark.parametrize(
    "value_column, unit, match",
    [
        ("Value", None, "does not declare"),
        ("Value", "THz", "unsupported frequency unit"),
        ("Value (MHz)", "GHz", "conflicting frequency units"),
    ],
)
def test_the_clock_curve_refuses_missing_unknown_or_conflicting_units(
    tmp_path, monkeypatch, value_column, unit, match
):
    with pytest.raises(ValueError, match=match):
        _clock_hardware(tmp_path, monkeypatch, value_column, unit, "1300000000")


@pytest.mark.parametrize(
    "kernel_rows, match",
    [
        # No common (device, pid, kernel): a different process's report.
        ([_kern_row(2, 999, 500)], "no common"),
        # Same pid/device and counts, but a different kernel name.
        ([_kern_row(2, 347322, 500, name="other_kernel"),
          _kern_row(2, 347322, 200500, name="other_kernel")], "does not match"),
        # The offset disagrees between the two matched dispatches.
        ([_kern_row(2, 347322, 500), _kern_row(2, 347322, 200700)], "disagree"),
        # One dispatch missing from the report: counts differ.
        ([_kern_row(2, 347322, 500)], "not the same capture"),
        # A report row without the dispatch identity cannot be aligned at all.
        ([{"Kernel Start (ns)": "500"}], "lacks Device ID"),
    ],
)
def test_the_dispatch_offset_refuses_unmatched_or_inconsistent_events(
    tmp_path, monkeypatch, kernel_rows, match
):
    """P1-2: never 'DB min start minus CSV first row' -- mismatched or absent common
    dispatches refuse the hardware alignment explicitly."""
    database = tmp_path / "collect-x.sqlite"
    _kernel_db(database, [(347322 << 24, 2, 1000000, 1000100), (347322 << 24, 2, 1200000, 1200100)])
    report = tmp_path / "collect-x.asysrep"
    report.write_bytes(b"")
    monkeypatch.setattr(
        "weaveprof.backends.ppu.backend._stats_csv",
        lambda _report, stem, _rule: [{"Device ID": "2", "Start (ns)": "0",
                                       "Name": "device__state_compute_utilization", "Value": "1"}]
        if stem == "metrics" else kernel_rows,
    )
    with pytest.raises(ValueError, match=match):
        _hardware(report, database, _device_metrics(), [(2, "GPU-a")], 10000)


def test_the_dispatch_offset_matches_each_process_and_device_separately(tmp_path, monkeypatch):
    """P1-2: multi-process, multi-device, interleaved and shuffled rows still pair
    k-th-with-k-th inside each (device, pid, kernel) group."""
    database = tmp_path / "collect-x.sqlite"
    _kernel_db(
        database,
        [
            (100 << 24, 0, 5000, 5100), (200 << 24, 1, 9000, 9100),
            (100 << 24, 0, 7000, 7100), (200 << 24, 1, 11000, 11100),
        ],
    )
    report = tmp_path / "collect-x.asysrep"
    report.write_bytes(b"")
    kernel_rows = [
        _kern_row(1, 200, 5000), _kern_row(0, 100, 1000),
        _kern_row(1, 200, 7000), _kern_row(0, 100, 3000),
    ]
    metric_rows = [
        {"Device ID": str(d), "Start (ns)": "0",
         "Name": "device__state_compute_utilization", "Value": "0.08"}
        for d in (0, 1)
    ]
    monkeypatch.setattr(
        "weaveprof.backends.ppu.backend._stats_csv",
        lambda _report, stem, _rule: metric_rows if stem == "metrics" else kernel_rows,
    )
    hardware = _hardware(report, database, _device_metrics(), [(0, "GPU-a"), (1, "GPU-b")], 10000)
    assert hardware is not None
    # Every pair agrees on offset 4000; each device's samples land on its own axis.
    assert hardware.samples[0]["time"].tolist() == [4000]
    assert hardware.samples[1]["time"].tolist() == [4000]


def test_dispatch_alignment_groups_interleaved_kernels_before_pairing(tmp_path):
    """P1-2: k-th means k-th dispatch of that kernel, not of the whole process."""
    import sqlite3

    database = tmp_path / "collect-x.sqlite"
    pid = 100 << 24
    _kernel_db(database, [(pid, 0, 1000, 1100), (pid, 0, 3000, 3100)])
    with sqlite3.connect(database) as db:
        db.execute("INSERT INTO StringIds VALUES (3, '_Z5otherv')")
        db.execute("INSERT INTO StringIds VALUES (4, 'other')")
        db.execute(
            "INSERT INTO HGPTI_ACTIVITY_KIND_KERNEL VALUES (?, 0, 2000, 2100, 3, 4)", (pid,)
        )
        db.execute(
            "INSERT INTO HGPTI_ACTIVITY_KIND_KERNEL VALUES (?, 0, 4000, 4100, 3, 4)", (pid,)
        )
    reported = [
        _kern_row(0, 100, 3500, "other"),
        _kern_row(0, 100, 500),
        _kern_row(0, 100, 1500, "other"),
        _kern_row(0, 100, 2500),
    ]
    assert _dispatch_offset(database, reported) == 500


def test_a_report_and_an_export_of_different_stems_are_refused(tmp_path, monkeypatch):
    """P1-2: A.asysrep must never be blindly paired with B.sqlite."""
    _kernel_db(tmp_path / "collect-b.sqlite", [(347322 << 24, 2, 100, 200)])
    (tmp_path / "collect-a.asysrep").write_bytes(b"")
    monkeypatch.setattr(Ppu, "hardware_devices", lambda self, env: [(2, "GPU-a")])
    with pytest.raises(ValueError, match="not the same collection"):
        Ppu().read(tmp_path, load("zw_m890p"), None)


def test_an_unseen_physical_device_is_isolated_not_collided_onto_ordinal_zero(
    tmp_path, monkeypatch
):
    """P0-2: only physical GPU 2 is visible (ordinal 0). An interfering event on
    physical GPU 0 must not fall back to ordinal 0 and steal the run's attribution."""
    database = tmp_path / "collect-x.sqlite"
    _kernel_db(
        database,
        [(347322 << 24, 2, 100, 200), (347322 << 24, 0, 150, 250)],
    )
    monkeypatch.setattr(Ppu, "hardware_devices", lambda self, env: [(2, "GPU-2")])
    vendor = Ppu()
    scoped = vendor.read(tmp_path, load("zw_m890p"), "2")
    assert scoped.kernels["device"].tolist() == [0, -1]
    # Launch attribution on the run's ordinal sees only the visible device's launch.
    from weaveprof.engine import capture

    assert capture.process_durations(scoped, "_Z10tiled_gemmPK6__halfS1_Pfiii", 347322, device=0) \
        .tolist() == [100]
    assert capture.process_durations(scoped, "_Z10tiled_gemmPK6__halfS1_Pfiii", 347322, device=1) \
        .tolist() == []


def test_the_tools_merge_prefers_the_ppu_disassembler():
    listed = {t.role: t for t in tools()}
    assert listed["disassembler"].name in {"hgobjdump", "cuobjdump", "nvdisasm", "llvm-objdump"}


def _handshake_rounds(offset: int = 5000, n: int = 16):
    """(t0_a, t1, t0_b) triples: domain 1's timer reads `offset` ticks late, round i's
    round trip is 20000 + 1000*i ticks, so round 0 is the minimum-RTT one."""
    rounds = []
    for i in range(n):
        a = 1_000_000 + i * 100_000
        rtt = 20_000 + 1000 * i
        rounds.append((a, a + rtt // 2 + offset, a + rtt))
    return rounds


def test_the_pingpong_estimator_intersects_every_rounds_feasible_interval():
    from weaveprof.backends.ppu.backend import _CALIBRATION_ROUNDS, _pingpong_offset

    assert _CALIBRATION_ROUNDS == 16
    offset, uncertainty = _pingpong_offset(_handshake_rounds(), 866_666_667)
    assert offset == 5000
    # The tightest round (round 0) bounds the intersection to [-5000, 15000]: its
    # midpoint is 5000 and half its width (10000 ticks) is the error, in ns, rounded up.
    assert uncertainty == (10_000 * 1_000_000_000 + 866_666_666) // 866_666_667
    # A tighter round narrows the intersection, and its own asymmetry sets the midpoint.
    rounds = _handshake_rounds()
    rounds[7] = (500, 500 + 9500 + 5003, 500 + 19000)
    offset, uncertainty = _pingpong_offset(rounds, 1_000_000_000)
    assert offset == 5003 and uncertainty == 9500


@pytest.mark.parametrize(
    "rounds",
    [
        [],
        [(100, 150, 50)],  # b < a: the round's own readings are unordered
        [(100, 150.0, 200)],  # not integer ticks
        [(100, True, 200)],  # a bool is not a tick count
        [(0, 9, 10), (10, 30, 20)],  # feasible [-1,9] vs [10,20]: empty intersection
    ],
)
def test_unordered_or_contradictory_handshakes_are_refused_not_averaged(rounds):
    from weaveprof.backends.ppu.backend import _pingpong_offset

    assert _pingpong_offset(rounds, 1_000_000_000) is None


def test_a_legal_offset_outside_the_raw_readings_is_calibrated_not_refused():
    """P1-1: `a=1000, t=1105, b=1010` is causal for d=100 (1000 <= 1105-100 <= 1010) even
    though t lies outside [a, b]: comparing the two uncalibrated clocks directly would
    demand a zero offset and refuse every real one."""
    from weaveprof.backends.ppu.backend import _pingpong_offset

    assert _pingpong_offset([(1000, 1105, 1010)], 1_000_000_000) == (100, 5)
    # A negative offset is equally legal: domain 1's timer reads behind domain 0's.
    assert _pingpong_offset([(100, 50, 200)], 1_000_000_000) == (-100, 50)


def test_rounds_that_contradict_each_other_are_refused_not_min_rtt_picked():
    """P1-1: round 1 allows d in [-1,9] and round 2 only [-11,1]. The minimum-RTT round
    would pick 4, which round 2 forbids; the intersection [-1,1] is the honest answer."""
    from weaveprof.backends.ppu.backend import _pingpong_offset

    round1, round2 = (0, 9, 10), (0, 1, 12)
    assert (round1[1] - round1[2], round1[1] - round1[0]) == (-1, 9)
    assert (round2[1] - round2[2], round2[1] - round2[0]) == (-11, 1)
    offset, uncertainty = _pingpong_offset([round1, round2], 1_000_000_000)
    assert offset == 0 and uncertainty == 1
    assert -1 <= offset <= 9 and -11 <= offset <= 1
    # Reversing the rounds cannot change the answer: the intersection is order-free.
    assert _pingpong_offset([round2, round1], 1_000_000_000) == (offset, uncertainty)


def _calibration_mocks(monkeypatch, stdout: str, gpus=True, devices=True):
    """Stub the listing, compiler lookup and tool answers of a calibration attempt."""
    from weaveprof.backends.ppu import backend as ppu_module

    asked = []

    def fake_ask(command, timeout=60, env=None):
        asked.append((list(command), env))
        if command[0] == "/usr/bin/nvcc":
            return _Done("")
        return _Done(stdout)

    monkeypatch.setattr(
        Ppu, "gpus", lambda self: [_gpu("ZW-M890P")] if gpus else []
    )
    monkeypatch.setattr(
        Ppu, "hardware_devices", lambda self, env: [(2, "GPU-a")] if devices else []
    )
    monkeypatch.setattr(
        ppu_module.shutil, "which", lambda name: "/usr/bin/nvcc" if name == "nvcc" else None
    )
    monkeypatch.setattr(ppu_module, "_ask", fake_ask)
    return asked


def test_calibration_measures_the_offset_on_the_device_and_pins_the_probe(monkeypatch):
    from weaveprof.backends.ppu.backend import _CALIBRATION_ROUNDS

    # The stubbed device is (2, "GPU-a"); the probe self-reports that card's normalized UUID.
    lines = ["UUID a", "SM 3 23"] + [
        f"ROUND {a} {t} {b}" for a, t, b in _handshake_rounds()
    ]
    asked = _calibration_mocks(monkeypatch, "\n".join(lines) + "\n")
    platform = load("zw_m890p")
    calibration = Ppu().calibrate_timer_domains(platform, {})
    assert calibration is not None
    assert calibration.offsets_ticks == {0: 0, 1: 5000}
    assert calibration.uncertainty_ns > 0
    assert "ping-pong" in calibration.source and "16 rounds" in calibration.source
    # The probe was compiled for the description's architecture and run on the first
    # visible device, with both domains' unit lists as arguments.
    compile_cmd, _ = asked[0]
    assert compile_cmd[0] == "/usr/bin/nvcc" and "-arch=sm_89" in compile_cmd
    run_cmd, run_env = asked[1]
    assert run_env["CUDA_VISIBLE_DEVICES"] == "2"
    assert run_cmd[1] == ",".join(map(str, range(20)))
    assert run_cmd[2] == ",".join(map(str, range(20, 40)))
    assert _CALIBRATION_ROUNDS == 16


def test_calibration_follows_the_callers_visible_card_when_run_json_declares_no_env(
    monkeypatch,
):
    """run.json's `env` is an overlay on the caller's environment, not a replacement.

    Reading it alone made `hardware_devices` fall back to the machine's FIRST card on
    every run whose run.json sets no env: the probe then measured card 0's zeros and
    keyed them under card 0's UUID, so a run on card 1 found no calibration for its own
    card and its cross-domain timeline was refused.
    """
    from weaveprof.backends.nvidia import backend as nvidia_module
    from weaveprof.backends.ppu import backend as ppu_module

    cards = {
        0: "GPU-00000000-0000-0000-0000-000000000000",
        1: "GPU-11111111-1111-1111-1111-111111111111",
    }
    listing = "".join(f"{i}, {u}\n" for i, u in cards.items())
    asked = []

    def fake_smi(command, **_kwargs):
        return _Done(listing)

    def fake_ask(command, timeout=60, env=None):
        asked.append((list(command), env))
        if command[0] == "/usr/bin/nvcc":
            return _Done("")
        return _Done("\n".join(
            ["UUID 11111111111111111111111111111111", "SM 3 23"]
            + [f"ROUND {a} {t} {b}" for a, t, b in _handshake_rounds()]
        ) + "\n")

    monkeypatch.setattr(nvidia_module.subprocess, "run", fake_smi)
    monkeypatch.setattr(Ppu, "gpus", lambda self: [_gpu("ZW-M890P")])
    monkeypatch.setattr(
        ppu_module.shutil, "which", lambda name: "/usr/bin/nvcc" if name == "nvcc" else None
    )
    monkeypatch.setattr(ppu_module, "_ask", fake_ask)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.delenv("WEAVEPROF_HW_DEVICES", raising=False)

    calibration = Ppu().calibrate_timer_domains(load("zw_m890p"), {})
    assert calibration is not None
    run_cmd, run_env = asked[1]
    assert run_env["CUDA_VISIBLE_DEVICES"] == "1"
    assert set(calibration.by_uuid) == {cards[1]}
    assert calibration.offsets_ticks == {0: 0, 1: 5000}


@pytest.mark.parametrize(
    "scenario",
    ["no_device", "no_visible", "no_compiler", "compile_fails", "fault", "short",
     "contradictory", "unordered", "uuid_mismatch", "uuid_missing"],
)
def test_calibration_that_cannot_complete_returns_uncalibrated(monkeypatch, scenario):
    """P0-1: no multi-domain device, no probe, bad readings, or an unproven card identity
    -> None, so the gate refuses a unified timeline instead of the backend guessing an
    offset or attributing a measurement to the wrong card."""
    from weaveprof.backends.ppu import backend as ppu_module

    good = "\n".join(
        ["UUID a", "SM 3 23"] + [f"ROUND {a} {t} {b}" for a, t, b in _handshake_rounds()]
    )
    stdout = good
    if scenario == "fault":
        stdout = "FAULT no representative on both domains\n"
    elif scenario == "short":
        stdout = "\n".join(
            ["UUID a", "SM 3 23"] + [f"ROUND {a} {t} {b}" for a, t, b in _handshake_rounds(n=8)]
        )
    elif scenario == "contradictory":
        # Round 0's feasible interval [20000, 40000] cannot meet the other rounds'
        # [-5500, 15500]: a drifting, non-constant offset, not a measurement.
        stdout = good.replace("ROUND 1000000 1015000 1020000", "ROUND 1000000 1040000 1020000")
    elif scenario == "unordered":
        stdout = good.replace("ROUND 1000000 1015000 1020000", "ROUND 1000000 1015000 999000")
    elif scenario == "uuid_mismatch":
        # The probe self-reports a different physical card than the one it was pinned to.
        stdout = good.replace("UUID a", "UUID deadbeefdeadbeefdeadbeefdeadbeef")
    elif scenario == "uuid_missing":
        stdout = "\n".join(
            line for line in good.splitlines() if not line.startswith("UUID ")
        ) + "\n"
    asked = _calibration_mocks(
        monkeypatch, stdout, gpus=scenario != "no_device", devices=scenario != "no_visible"
    )
    if scenario == "no_compiler":
        monkeypatch.setattr(ppu_module.shutil, "which", lambda name: None)
    if scenario == "compile_fails":

        def failing_ask(command, timeout=60, env=None):
            asked.append((list(command), env))
            done = _Done("")
            done.returncode = 1
            return done

        monkeypatch.setattr(ppu_module, "_ask", failing_ask)
    platform = load("zw_m890p")
    assert Ppu().calibrate_timer_domains(platform, {}) is None
    if scenario in ("no_device", "no_visible", "no_compiler"):
        assert asked == []  # refused before any tool was run
    # A single-domain platform never needs calibration at all.
    assert Ppu().calibrate_timer_domains(load("h20"), {}) is None


def test_traced_device_ids_become_the_ordinals_the_run_reported(tmp_path, monkeypatch):
    """The collector numbers devices physically while the helper reports the ordinal of the
    run's own visible-devices list: launch attribution filters on (pid, device), so the
    trace must carry the number the process itself reported."""
    import sqlite3

    database = tmp_path / "collect-x.sqlite"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
        db.execute(
            "CREATE TABLE HGPTI_ACTIVITY_KIND_KERNEL (globalPid INTEGER, deviceId INTEGER,"
            " start INTEGER, end INTEGER, mangledName INTEGER, demangledName INTEGER)"
        )
        db.execute("INSERT INTO StringIds VALUES (1, '_Z10tiled_gemmPK6__halfS1_Pfiii')")
        db.execute("INSERT INTO StringIds VALUES (2, 'tiled_gemm')")
        db.execute(
            "INSERT INTO HGPTI_ACTIVITY_KIND_KERNEL VALUES (?, 3, 100, 200, 1, 2)",
            (347322 << 24,),
        )
    monkeypatch.setattr(Ppu, "hardware_devices", lambda self, env: [(1, "GPU-a"), (3, "GPU-b")])
    vendor = Ppu()
    platform = load("zw_m890p")
    scoped = vendor.read(tmp_path, platform, "1,3")
    assert scoped.kernels["device"].tolist() == [1]  # physical 3 is this run's ordinal 1
    assert scoped.kernels["pid"].tolist() == [347322]
    assert scoped.mangled == ("_Z10tiled_gemmPK6__halfS1_Pfiii",)
    # Without a visible-devices restriction the process numbers devices as the collector does.
    unscoped = vendor.read(tmp_path, platform, None)
    assert unscoped.kernels["device"].tolist() == [3]
