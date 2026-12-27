"""Ascend `WEAVEPROF_HW_DEVICES=first|all` device selection and msprof read attribution.

`first` (the default) must resolve to the primary runtime ordinal, `all` must keep every
visible card in runtime order with its physical/logical identity intact. Narrowing the
selection only narrows hardware *attribution*: the msprof read path still decodes kernel
windows from every collected card so MIX multi-card scheduling and the output check keep
seeing all devices, and the sampling frequency is never recomputed from the device count.

Offline only: no msprof exec, no device access.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from weaveprof import backends
from weaveprof.backends.ascend import _devices
from weaveprof.backends.ascend.backend import Ascend

HW_DEVICES_ENV = "WEAVEPROF_HW_DEVICES"


@pytest.mark.parametrize(
    ("env", "want"),
    [
        ({}, [(0, "ascend-4")]),
        ({HW_DEVICES_ENV: "first"}, [(0, "ascend-4")]),
        ({HW_DEVICES_ENV: "  FIRST  "}, [(0, "ascend-4")]),
        ({HW_DEVICES_ENV: ""}, [(0, "ascend-4")]),
        ({HW_DEVICES_ENV: "bogus"}, [(0, "ascend-4")]),
        ({HW_DEVICES_ENV: "all"}, [(0, "ascend-4"), (1, "ascend-7")]),
        ({HW_DEVICES_ENV: "  ALL "}, [(0, "ascend-4"), (1, "ascend-7")]),
    ],
)
def test_hardware_devices_first_default_and_all(env: dict, want: list) -> None:
    env = {**env, "ASCEND_VISIBLE_DEVICES": "4,7"}
    assert Ascend().hardware_devices(env) == want


def test_hardware_devices_preserves_physical_and_logical_mapping_under_reorder() -> None:
    # ASCEND_RT_VISIBLE_DEVICES reorders the runtime ordinals over ASCEND_VISIBLE_DEVICES:
    # ordinal 0 -> logical 1 -> physical 7, ordinal 1 -> logical 0 -> physical 4.
    env = {"ASCEND_VISIBLE_DEVICES": "4,7", "ASCEND_RT_VISIBLE_DEVICES": "1,0"}
    vendor = Ascend()
    assert vendor.hardware_devices(env) == [(0, "ascend-7")]
    assert vendor.hardware_devices({**env, HW_DEVICES_ENV: "all"}) == [
        (0, "ascend-7"), (1, "ascend-4"),
    ]


def test_hardware_devices_single_visible_card_is_unchanged_by_policy() -> None:
    env = {"ASCEND_VISIBLE_DEVICES": "3"}
    vendor = Ascend()
    assert vendor.hardware_devices(env) == [(0, "ascend-3")]
    assert vendor.hardware_devices({**env, HW_DEVICES_ENV: "all"}) == [(0, "ascend-3")]


def test_hardware_devices_host_card_fallback_respects_policy(monkeypatch) -> None:
    monkeypatch.setattr(_devices, "_smi_devices", lambda: [{"id": 2}, {"id": 5}])
    vendor = Ascend()
    assert vendor.hardware_devices({}) == [(2, "ascend-2")]
    assert vendor.hardware_devices({HW_DEVICES_ENV: "all"}) == [(2, "ascend-2"), (5, "ascend-5")]


@pytest.mark.parametrize("choice", [None, "", "first", "  FIRST  ", "bogus"])
def test_power_sampler_non_all_selects_only_first_card(choice, monkeypatch) -> None:
    monkeypatch.setattr(_devices, "_dcmi", lambda: None)
    monkeypatch.setattr(_devices, "_with_board_identity", lambda d: d)
    env = {"ASCEND_VISIBLE_DEVICES": "4,7"}
    if choice is not None:
        env[HW_DEVICES_ENV] = choice
    sampler = Ascend().power_sampler(env)
    assert sampler._devices == [(0, 4, "ascend-4")]
    assert sampler._labels == {"ascend-4": "Ascend NPU 4"}


def test_power_sampler_all_keeps_order_and_identity_mapping(monkeypatch) -> None:
    monkeypatch.setattr(_devices, "_dcmi", lambda: None)
    monkeypatch.setattr(
        _devices,
        "_with_board_identity",
        lambda d: replace(d, pci_bus=f"pci-{d.physical_device_id}", serial="SN"),
    )
    env = {
        "ASCEND_VISIBLE_DEVICES": "4,7",
        "ASCEND_RT_VISIBLE_DEVICES": "1,0",
        HW_DEVICES_ENV: "  ALL ",
    }
    sampler = Ascend().power_sampler(env)
    # Original all path keys cards by physical id while preserving runtime ordinal mapping.
    assert sampler._devices == [(1, 4, "ascend-4"), (0, 7, "ascend-7")]
    assert sampler._labels["ascend-7"].startswith("Ascend NPU 7 (pci-7")
    assert sampler._labels["ascend-4"].startswith("Ascend NPU 4 (pci-4")


def test_power_sampler_all_host_cards_keep_listed_order(monkeypatch) -> None:
    monkeypatch.setattr(_devices, "_dcmi", lambda: None)
    monkeypatch.setattr(_devices, "_smi_devices", lambda: [{"id": 5}, {"id": 2}])
    monkeypatch.setattr(_devices, "_with_board_identity", lambda d: d)
    sampler = Ascend().power_sampler({HW_DEVICES_ENV: "all"})
    assert sampler._devices == [(5, 5, "ascend-5"), (2, 2, "ascend-2")]


def _two_card_raw(tmp_path: Path) -> Path:
    """A synthetic msprof PROF with MIX dispatches + QoS samples on physical cards 0 and 1."""
    raw = tmp_path / "raw"
    prof = raw / "PROF_000001_test"
    (prof / "host").mkdir(parents=True)
    (prof / "host" / "info.json").write_text(json.dumps({"pid": 4242}))
    for phys in (0, 1):
        dev = prof / f"device_{phys}"
        (dev / "sqlite").mkdir(parents=True)
        (dev / "start_info.0").write_text(json.dumps({
            "collectionTimeBegin": 1_000_000, "clockMonotonicRaw": 500_000_000,
        }))
        (dev / "sample.json").write_text(json.dumps({"qosEvents": "0:OTHERS,1:AIC_DAT_QOS"}))
        con = sqlite3.connect(dev / "sqlite" / "ascend_task.db")
        con.execute(
            "create table AscendTask (host_task_type text, task_id int, "
            "start_time int, duration int, device_task_type text)"
        )
        con.execute(
            "insert into AscendTask values ('KERNEL_MIX', 1, 500_100_000, 2_000_000, 'MIX_AIC')"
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
    return raw


def test_read_first_attributes_primary_but_keeps_kernel_windows_on_all_cards(
    tmp_path: Path,
) -> None:
    raw = _two_card_raw(tmp_path)
    cap = Ascend().read(raw, backends.load("910b3"), "0,1", devices=[(0, "ascend-0")])
    # Hardware attribution is narrowed to the selected (first) card ...
    assert set(cap.hardware.samples) == {0}
    assert cap.hardware.uuids == {0: "ascend-0"}
    # ... while kernel dispatch windows still span both cards for MIX scheduling / output.
    assert len(cap.kernels) == 2
    assert set(cap.kernels["device"]) == {0, 1}
    assert cap.hardware.frequency_hz == 10_000
    assert cap.hardware.metadata["attempted_hz"] == 6_000_000


def test_read_all_attributes_every_card_with_its_identity(tmp_path: Path) -> None:
    raw = _two_card_raw(tmp_path)
    cap = Ascend().read(
        raw, backends.load("910b3"), "0,1", devices=[(0, "ascend-0"), (1, "ascend-1")]
    )
    assert set(cap.hardware.samples) == {0, 1}
    assert cap.hardware.uuids == {0: "ascend-0", 1: "ascend-1"}
    assert len(cap.kernels) == 2
    assert set(cap.kernels["device"]) == {0, 1}
    assert cap.hardware.frequency_hz == 10_000


def test_read_empty_selection_attributes_all_cards(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        _devices, "_runtime_devices",
        lambda env: [(0, 0, "ascend-0"), (1, 1, "ascend-1")],
    )
    raw = _two_card_raw(tmp_path)
    cap = Ascend().read(raw, backends.load("910b3"), "0,1", devices=[])
    assert set(cap.hardware.samples) == {0, 1}
    assert cap.hardware.uuids == {0: "ascend-0", 1: "ascend-1"}


def test_frequency_is_independent_of_selected_device_count() -> None:
    vendor = Ascend()
    p3 = backends.load("910b3")
    p1 = backends.load("910b1")
    one = [(0, "ascend-0")]
    many = [(0, "ascend-0"), (1, "ascend-1"), (2, "ascend-2")]
    assert vendor.effective_frequency_hz(p3, one, {}) == 6_000_000
    assert vendor.effective_frequency_hz(p3, many, {}) == 6_000_000
    assert vendor.effective_frequency_hz(p1, one, {}) == 100
    assert vendor.effective_frequency_hz(p1, many, {}) == 100
