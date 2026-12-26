"""Unit tests for Ascend device identity parity, npu-smi parsing, and DCMI board power."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from weaveprof import runonce
from weaveprof.backends.ascend import _devices

DATA = Path(__file__).parents[1] / "data" / "runonce"
ACL_SRC = Path(runonce.__file__).parent / "backends" / "runtimes" / "ascend_c" / "wp_runonce_acl.c"


@pytest.mark.parametrize(
    ("vis", "rt_vis", "ordinals"),
    [
        (None, None, [0, 1, 3]),
        (None, "4,7", [0, 1, 2]),
        ("4,7", None, [0, 1, 2]),
        ("4,7", "1,0", [0, 1, 2]),
        ("2,5,6", "2,0", [0, 1, 2]),
        (" , ", "3", [0, 1]),
    ],
)
def test_python_and_c_card_uuid_match_byte_for_byte(
    tmp_path: Path, vis: str | None, rt_vis: str | None, ordinals: list[int]
) -> None:
    cc = runonce.c_compiler()
    if cc is None:
        pytest.skip("no C compiler available")
    exe = tmp_path / "card_uuid"
    subprocess.run(
        [cc, "-O2", "-std=gnu99", str(DATA / "card_uuid.c"), str(ACL_SRC), "-ldl", "-o", str(exe)],
        check=True,
    )
    env: dict[str, str] = {}
    if vis is not None:
        env["ASCEND_VISIBLE_DEVICES"] = vis
    if rt_vis is not None:
        env["ASCEND_RT_VISIBLE_DEVICES"] = rt_vis
    sub_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES")
    }
    sub_env.update(env)
    for ordinal in ordinals:
        py_uuid = _devices._device_identity(env, ordinal).uuid
        done = subprocess.run(
            [str(exe), str(ordinal)], env=sub_env, capture_output=True, text=True, check=True
        )
        assert py_uuid == done.stdout.strip()


def test_smi_devices_and_processes_parse_table_and_preserve_unknown(monkeypatch) -> None:
    smi_out = """\
| 0     910B3                 | OK              | 92.4        45                 |
| 0                         | 0000:C1:00.0    | 0           0 / 65536          |
| NPU     Chip                | Process id      | Process name                 |
| No running processes found in NPU 0                                          |
"""
    monkeypatch.setattr(_devices, "_ask", lambda cmd, timeout=30.0: smi_out)
    devs = _devices._smi_devices()
    assert len(devs) == 1
    assert devs[0]["id"] == 0 and devs[0]["name"] == "910B3"
    assert devs[0]["bus"] == "0000:C1:00.0"
    assert _devices._smi_processes() == {0: 0}


def test_power_sampler_records_dcmi_instant_readings(monkeypatch) -> None:
    class _FakeDcmi:
        def dcmi_get_device_power_info(self, phys, chip, out_ptr):
            out_ptr._obj.value = 935  # 93.5 W
            return 0

    monkeypatch.setattr(_devices, "_dcmi", lambda: _FakeDcmi())
    sampler = _devices._PowerSampler(
        [(0, 0, "ascend-0")], interval_s=0.002, min_refresh_ns=1_000_000,
        labels={"ascend-0": "Ascend NPU 0"},
    )
    sampler.start()
    try:
        data = sampler.stop()
    finally:
        sampler.close()
    assert data is not None
    assert "ascend-0" in data.samples
    assert abs(float(data.samples["ascend-0"]["power_w"][0]) - 93.5) < 1e-6
    assert data.sensor_kinds["ascend-0"] == "instant"
