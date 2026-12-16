"""Offline coverage for board-power sampling, clock anchoring, alignment and the W strip."""

import json
import sqlite3
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.test_decode import PLAN, PROBE, two_warps
from weaveprof import decode, export, pipeline
from weaveprof.export import Selection, figure
from weaveprof.model import CaptureData, PowerData
from weaveprof.platforms import nvidia

MONO0, UNIX0, START, END_NS = 100_000_000_000, 1_700_000_000_000_000_000, 10_000_000_000, 2_000_000
WINDOW = (START, START + END_NS)


def _timeline(end_ns=END_NS):
    warps = np.zeros(2, dtype=[("start", "<f8"), ("end", "<f8")])
    warps["end"] = [0.0, float(end_ns)]
    return SimpleNamespace(warps=warps)


def _samples(rows):
    out = np.zeros(len(rows), dtype=[("mono_ns", "<i8"), ("unix_ns", "<i8"),
                                     ("power_w", "<f8"), ("power_limit_w", "<f8")])
    for i, row in enumerate(rows):
        out[i] = row
    return out


def _align(rows, *, window=WINDOW, mono=MONO0, unix=UNIX0, timeline=None):
    return decode.align_power(
        timeline or _timeline(), window, _samples(rows) if rows is not None else None,
        source="NVML test", interval_s=0.1, session_start_mono_ns=mono,
        session_start_unix_ns=unix)


def test_align_power_maps_session_anchor_filters_window_and_drops_nonfinite():
    base, ubase = MONO0 + START, UNIX0 + START
    rows = [
        (base - 50_000_000, ubase - 50_000_000 + 62, 250.0, 1100.0),
        (base + 200_000, ubase + 200_000 + 62, 320.0, 1100.0),
        (base + 700_000, ubase + 700_000 + 62, 610.0, 1100.0),
        (base + 800_000, ubase + 800_000 + 62, float("nan"), 1100.0),
        (base + END_NS + 1_000_000, ubase + END_NS + 1_000_000 + 62, 640.0, 1100.0),
    ]
    aligned, block = _align(rows)
    assert block["available"] is True and block["alignment_confidence"] == "ok"
    assert block["samples_in_window"] == 2 and block["clock_mapping_skew_ns"] == 62
    assert block["alignment_error_pct"] == 0.0
    assert aligned["time"].tolist() == [200_000, 700_000]  # actual times, not stretched
    assert aligned["power_w"].tolist() == [320.0, 610.0]
    assert block["first_sample_ns"] == 200_000 and block["last_sample_ns"] == 700_000


def test_align_power_rejects_missing_anchor_skew_bad_window_and_sparse_samples():
    base, ubase = MONO0 + START, UNIX0 + START
    two = [(base + 100_000, ubase + 100_000, 300.0, 1100.0),
           (base + 400_000, ubase + 400_000, 320.0, 1100.0)]
    one = [(base + 100_000, ubase + 100_000, 300.0, 1100.0)]
    late = [(base + END_NS + 1_000, ubase + END_NS + 1_000, 300.0, 1100.0)]
    cases = [
        (None, {}, "no power samples"),
        (two, {"mono": None}, "session start clock anchor"),
        (two, {"unix": None}, "session start clock anchor"),
        (two, {"window": None}, "not in the collector's trace"),
        (two, {"timeline": _timeline(2_200_000)}, "differ by"),
        (late, {}, "no sample in kernel window"),
        (one, {}, "only 1"),
        (two, {"unix": UNIX0 + 50_000_000}, "disagree"),
    ]
    for rows, kwargs, needle in cases:
        aligned, block = _align(rows, **kwargs)
        assert aligned is None and block["available"] is False
        assert needle in block["why"], (needle, block.get("why"))


class _FakeNvml:
    def __init__(self, enforced=True):
        self.enforced = enforced
        self.management_calls = 0
        self.shutdown_calls = 0

    def nvmlInit_v2(self):
        return 0

    def nvmlDeviceGetCount_v2(self, count):
        count._obj.value = 2
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
        handle._obj.value = 100 + index
        return 0

    def nvmlDeviceGetUUID(self, handle, buf, size):
        buf.value = b"GPU-other" if handle.value == 100 else b"GPU-target"
        return 0

    def nvmlDeviceGetName(self, handle, buf, size):
        buf.value = b"Test GPU"
        return 0

    def nvmlDeviceGetPowerUsage(self, handle, out):
        out._obj.value = 650_000
        return 0

    def nvmlDeviceGetEnforcedPowerLimit(self, handle, out):
        if not self.enforced:
            return 1
        out._obj.value = 1_100_000
        return 0

    def nvmlDeviceGetPowerManagementLimit(self, handle, out):
        self.management_calls += 1
        out._obj.value = 900_000
        return 0

    def nvmlShutdown(self):
        self.shutdown_calls += 1
        return 0


def _run_sampler(monkeypatch, lib):
    monkeypatch.setattr(nvidia.ctypes, "CDLL", lambda *a, **k: lib)
    sampler = nvidia._PowerSampler()
    assert sampler.why is None
    sampler.interval_s = 0.005
    sampler.start()
    deadline = time.monotonic() + 2.0
    while not any(sampler._rows.values()) and time.monotonic() < deadline:
        time.sleep(0.002)
    data = sampler.stop()
    assert data is not None
    return data


def test_nvml_sampler_prefers_enforced_limit_and_falls_back_to_management(monkeypatch):
    lib = _FakeNvml(enforced=True)
    data = _run_sampler(monkeypatch, lib)
    assert lib.management_calls == 0
    assert data.limit_kinds == {"GPU-other": "enforced", "GPU-target": "enforced"}
    assert "average" in data.source and "not sensor resolution" in data.note
    assert data.samples["GPU-target"]["power_w"].tolist() == [650.0]
    assert data.samples["GPU-target"]["power_limit_w"].tolist() == [1100.0]
    lib2 = _FakeNvml(enforced=False)
    data2 = _run_sampler(monkeypatch, lib2)
    assert lib2.management_calls > 0
    assert data2.limit_kinds == {"GPU-other": "management", "GPU-target": "management"}
    assert data2.samples["GPU-target"]["power_limit_w"].tolist() == [900.0]


class _AliveThread:
    def join(self, timeout=None):
        return None

    def is_alive(self):
        return True


def test_sampler_stop_timeout_leaves_nvml_open_and_reports_not_available():
    sampler = object.__new__(nvidia._PowerSampler)
    sampler.interval_s = 0.1
    sampler._stop = threading.Event()
    sampler._thread = _AliveThread()
    sampler._closed = False
    sampler._lib = SimpleNamespace(nvmlShutdown=lambda: None)
    sampler.why = None
    assert sampler.stop() is None
    assert "did not stop" in sampler.why and sampler._closed is False


def test_nvml_sampler_unavailable_is_reported_not_raised(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("no nvml here")
    monkeypatch.setattr(nvidia.ctypes, "CDLL", boom)
    sampler = nvidia._PowerSampler()
    assert sampler.why.startswith("not available:") and "no nvml here" in sampler.why
    sampler.start()
    assert sampler.stop() is None


def test_session_start_anchor_parser(tmp_path):
    db = tmp_path / "trace.sqlite"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME "
                    "(utcEpochNs INTEGER, systemClockNs INTEGER)")
        con.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?, ?)", (UNIX0, MONO0))
    assert nvidia._session_start(db) == (MONO0, UNIX0)
    empty = tmp_path / "empty.sqlite"
    sqlite3.connect(empty).close()
    assert nvidia._session_start(empty) == (None, None)
    assert nvidia._session_start(tmp_path / "missing.sqlite") == (None, None)


def test_power_alignment_matches_physical_uuid_and_outputs_only_selected_card():
    k0 = 1_000_000
    kernels = np.zeros(2, dtype=[("pid", "<i8"), ("device", "<i8"), ("start", "<i8"),
                                 ("end", "<i8"), ("name", "<i8")])
    kernels[0] = (101, 0, k0, k0 + END_NS, 0)
    kernels[1] = (102, 0, k0, k0 + END_NS, 0)
    capture = CaptureData("nsys cuda trace", "0", kernels, ("k",), ("_Z1kv",), None,
                          MONO0, UNIX0)
    processes = {
        "0": SimpleNamespace(result={"pid": 101, "device": {"uuid": "GPU-aaaa"}}),
        "1": SimpleNamespace(result={"pid": 102, "device": {"uuid": "GPU-bbbb"}}),
        "2": SimpleNamespace(result={"pid": 103, "device": {"uuid": ""}}),
    }
    batch = _samples([(MONO0 + k0 + 500_000, UNIX0 + k0 + 500_000, 300.0, 1100.0),
                      (MONO0 + k0 + 1_500_000, UNIX0 + k0 + 1_500_000, 610.0, 1100.0)])
    other = _samples([(MONO0 + k0 + 100_000, UNIX0 + k0 + 100_000, 500.0, 1100.0)])
    power = PowerData("NVML test (driver average)", 0.1,
                      {"GPU-aaaa": batch, "GPU-cccc": other},
                      {"GPU-aaaa": "TestGPU", "GPU-cccc": "OTHER"},
                      {"GPU-aaaa": "enforced"}, "note: driver average; not sensor resolution")
    timelines = {"0": _timeline(), "1": _timeline(), "2": _timeline()}
    call = object.__new__(pipeline._Call)
    rows, summary, payload = call._power(
        (processes, capture), {"data": power, "why": None}, timelines, "_Z1kv",
        SimpleNamespace(launch=0), marked_calls=1)
    assert rows["0"][0] is not None and rows["0"][1]["limit_kind"] == "enforced"
    assert rows["1"][0] is None and "UUID" in rows["1"][1]["why"]
    assert rows["2"][0] is None and "UUID was not recorded" in rows["2"][1]["why"]
    assert summary["available"] is True and "average" in summary["sensor_note"]
    assert [d["gpu_uuid"] for d in payload["devices"]] == ["GPU-aaaa"]
    json.dumps(summary)
    json.dumps(payload)


def test_pipeline_power_unavailable_reports_why_without_failing():
    call = object.__new__(pipeline._Call)
    rows, summary, payload = call._power(
        ({}, None), {"data": None, "why": "not available: no permission"},
        {"0": _timeline()}, "k", SimpleNamespace(launch=0), marked_calls=1)
    assert rows["0"][0] is None and summary["available"] is False and payload is None
    assert "no permission" in summary["why"] and "raw_file" in summary


def test_figure_power_strip_w_axis_avg_label_limit_kind_and_unchanged_without_power(
    tmp_path, monkeypatch
):
    pytest.importorskip("matplotlib")
    import matplotlib.figure as mpl_fig

    tl = decode.timeline_of(two_warps(), 2, PLAN)
    panels = figure.layout(tl, PROBE, export.select([tl], Selection(None, None)))
    power = np.zeros(3, dtype=[("time", "<i8"), ("power_w", "<f8"), ("power_limit_w", "<f8")])
    power["time"] = [0, 100, 200]
    power["power_w"] = [300.0, 320.0, 310.0]
    power["power_limit_w"] = 1100.0
    seen = {}
    orig = mpl_fig.Figure.savefig

    def hook(self, *args, **kwargs):
        ax = next((a for a in self.axes if a.get_ylabel() == "Power (W)"), None)
        if ax is not None:
            seen["title"] = ax.get_title(loc="left")
            seen["ylim"] = ax.get_ylim()
            seen["xlim"] = ax.get_xlim()
            seen["labels"] = [t.get_text() for t in ax.get_legend().get_texts()]
            seen["styles"] = [line.get_linestyle() for line in ax.lines]
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(mpl_fig.Figure, "savefig", hook)
    info = figure._draw(
        panels, tl, PROBE, None, tmp_path / "power.png", power=power,
        power_source="NVML test (driver average)", power_interval_s=0.1,
        power_limit_kind="enforced")
    assert info["power_drawn"] is True and info["power_samples"] == 3
    assert "Board Power" in seen["title"] and "driver average" in seen["title"]
    assert "Board power avg (W)" in seen["labels"]
    assert any("enforced" in lbl and "1100 W" in lbl for lbl in seen["labels"])
    assert "--" in seen["styles"] and seen["ylim"][1] >= 1100.0
    assert seen["xlim"] == pytest.approx((0.0, 0.2))
    seen.clear()
    figure._draw(panels, tl, PROBE, None, tmp_path / "mgmt.png", power=power,
                 power_limit_kind="management")
    assert any("management" in lbl for lbl in seen["labels"])
    assert not any("enforced" in lbl for lbl in seen["labels"])
    seen.clear()
    info0 = figure._draw(panels, tl, PROBE, None, tmp_path / "off.png")
    assert info0["power_drawn"] is False and seen == {}
    one = np.zeros(1, dtype=power.dtype)
    one[0] = (0, 300.0, 1100.0)
    info1 = figure._draw(panels, tl, PROBE, None, tmp_path / "one.png", power=one)
    assert info1["power_drawn"] is False and seen == {}
