"""950DT 9582 test cases from a CANN 9.2.1 MIX launch."""

import pytest

from weaveprof import backends
from weaveprof.backends.ascend import _devices
from weaveprof.backends.ascend.backend import Ascend
from weaveprof.backends.base import Gpu
from weaveprof.backends.runtimes import ascend_c
from weaveprof.engine.formats.vocab import HardwareMode

SMI = """\
| NPU ID | Name             | Health        | Power(W)   Temp(C)  Hugepages-Usage(page) |
| 0      | Ascend950DT      | OK            | 392.4      48       0 / 0                 |
|        | NA               | 0             | 0 / 0      4863 / 98304                  |
| NPU ID | Process id       | Process name  | Process memory(MB)                        |
| 0      | 1234             | foo           | 1024                                      |
"""


def test_split_columns_and_9582_topology(monkeypatch):
    monkeypatch.setattr(_devices, "_ask", lambda cmd: SMI)
    monkeypatch.setattr(_devices, "_board_info", lambda i: {"NPU Name": "9582"})
    monkeypatch.setattr(_devices, "_common", lambda i: {"Aicore Count": "32"})
    monkeypatch.setattr(backends, "VENDORS", (Ascend(),))
    monkeypatch.delenv(backends.PLATFORM_FILE_ENV, raising=False)
    assert _devices._smi_devices() == [{"id": 0, "name": "Ascend950DT", "power": 392.4}]
    d = backends.detect()
    assert len(d.gpus) == 1 and d.gpus[0].processes_seen == 1
    assert d.gpus[0].uuid == "ascend-0"
    p = d.platform
    assert p == backends.load("950dt") and p.archs == ("dav-c310",)
    assert [(g.start, g.count) for g in p.unit_groups] == [(0, 32), (32, 64)]
    assert p.compute_units == 96 and p.lane_names == ("AIC", "AIV 0", "AIV 1")
    monkeypatch.setattr(_devices, "_msprof", lambda: "/usr/bin/msprof")
    assert Ascend().check_metric_set(p)["supported"] is True
    assert Ascend().available(HardwareMode.DIRECT, p)[0] is True
    assert [c.name for c in p.curves] == [
        "aic_cube_pct", "memory_bw_pct", "sm_clock_mhz", "sm_clock_max_mhz",
    ]
    assert backends.load("910b3").counting_segment_log2 == 0
    assert p.counting_segment_log2 == 2
    header = ascend_c.text(
        counting=True, n_segments=96, launch=0,
        segment_log2=p.counting_segment_log2, warps_per_cta=3,
    )
    assert "#define WP_COUNT_LOG2 2" in header
    assert "#define WP_HEADER_SHIFT_ (WP_COUNT_LOG2 + 4)" in header


@pytest.mark.parametrize("name,sku,count", [
    ("Ascend950DT", "9582", "16"), ("Ascend950DT", "9581", "32"),
    ("Ascend950PR", "9582", "32"), ("Ascend950DT", "", ""),
])
def test_do_not_guess_950_layout(monkeypatch, name, sku, count):
    monkeypatch.setattr(_devices, "_board_info", lambda i: {"NPU Name": sku})
    monkeypatch.setattr(_devices, "_common", lambda i: {"Aicore Count": count})
    gpu = Gpu(index=0, name=name, uuid="", pci="", processes_seen=None)
    vendor = Ascend()
    assert vendor.platform_name([gpu], [backends.load("950dt")])[0] is None
    assert vendor.fallback_platform([gpu])[0] is None


def test_c310_mix_lanes_and_nanosecond_anchors():
    text = ascend_c.header()
    assert text.count("defined(__DAV_C310_VEC__)") == 4
    assert "defined(__DAV_C310_VEC__)\n    const uint64_t wall = cnt;" in text
    assert "#else\n    const uint64_t wall = cnt * 20ULL;" in text
