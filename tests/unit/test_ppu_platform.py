"""Offline tests for the PPU (ZW-M890P) platform backend.

No device, collector or disassembler is needed: detection is driven by a stubbed
listing, and the readers are driven by recorded tool output.
"""

import csv
from pathlib import Path

import numpy as np
import pytest

from weaveprof.formats.vocab import HardwareMode
from weaveprof.platforms import VENDORS, detect, load
from weaveprof.platforms.base import Gpu, HardwareCurve
from weaveprof.platforms.ppu import (
    Ppu,
    _functions,
    _hardware,
    _mnemonic,
    _resources,
    _tags,
)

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
    assert [type(v).__name__ for v in VENDORS] == ["Ppu", "Amd", "Nvidia"]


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
    monkeypatch.setattr(
        "weaveprof.platforms.nvidia.Nvidia.gpus",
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
        monkeypatch.setattr("weaveprof.platforms.ppu._collector", lambda p=path: p)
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
    from weaveprof.platforms.ppu import _code, _mnemonic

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
    from weaveprof.platforms.ppu import _branch_labels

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

    monkeypatch.setattr("weaveprof.platforms.ppu._ask", fake_ask)
    binary = tmp_path / "k.o"
    binary.write_bytes(b"")
    (instance,) = Ppu().read_binaries([binary])
    assert [op.in_loop for op in instance.code] == [False, True, True, False]


def test_the_collector_asks_for_device_metrics_on_every_collection(tmp_path, monkeypatch):
    monkeypatch.setattr("weaveprof.platforms.ppu._collector", lambda: "/usr/bin/asys")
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
        "weaveprof.platforms.ppu._stats_csv",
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
    platform = load("zw_m890p")
    calls = []
    monkeypatch.setattr("weaveprof.platforms.ppu._collector", lambda: "asys")
    monkeypatch.setattr(
        "weaveprof.platforms.ppu._ask", lambda cmd: calls.append(cmd) or _Done(output)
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
        "weaveprof.platforms.ppu._stats_csv",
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
