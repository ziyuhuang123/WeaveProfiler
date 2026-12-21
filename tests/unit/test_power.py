"""Unit tests for NVML instant/average board-power sampling and monotonic clock alignment."""

from __future__ import annotations

import ctypes
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from weaveprof.backends import load as load_platform
from weaveprof.backends.amd import backend as amd
from weaveprof.backends.nvidia import backend as nvidia
from weaveprof.engine import decode

SESSION_MONO = 10_000_000_000
SESSION_UNIX = 1_797_574_000_000_000_000
MIN_REF = 90_000_000


def _mock_smi(monkeypatch, rows: list[tuple[int, str]]) -> None:
    """Mock only the low-level `nvidia-smi` enumeration; real filtering still runs."""
    output = "\n".join(f"{index}, {uuid}" for index, uuid in rows) + "\n"

    def run(cmd, **kwargs):
        assert cmd[0] == nvidia.SMI and "--query-gpu=index,uuid" in cmd
        return SimpleNamespace(stdout=output)

    monkeypatch.setattr(nvidia.subprocess, "run", run)


def _timeline_ns(duration_ns: int) -> SimpleNamespace:
    warps = np.zeros(1, dtype=[("start", "<f8"), ("end", "<f8")])
    warps["end"] = float(duration_ns)
    return SimpleNamespace(warps=warps)


def _rows(
    entries: list[tuple[int, float, float, int, int]],
    skew_ns: int = 4_000,
    extra_skew_by_idx: dict[int, int] | None = None,
    query_ns_by_idx: dict[int, int] | None = None,
) -> np.ndarray:
    arr = np.zeros(len(entries), dtype=nvidia.POWER_DTYPE)
    for i, (rel_ns, watts, limit_w, lcode, scode) in enumerate(entries):
        sk = (extra_skew_by_idx or {}).get(i, skew_ns)
        q_ns = (query_ns_by_idx or {}).get(i, 100_000)
        mono, unix = SESSION_MONO + rel_ns, SESSION_UNIX + rel_ns + sk
        arr[i] = (mono, unix, q_ns, 0, watts, limit_w, lcode, scode)
    return arr


def test_session_start_reads_anchors_and_handles_corrupt_values(tmp_path: Path):
    db = tmp_path / "collect.sqlite"
    with sqlite3.connect(db) as con:
        con.execute(
            "CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs TEXT, systemClockNs TEXT)"
        )
        con.execute(
            "INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?, ?)",
            (str(SESSION_UNIX), str(SESSION_MONO)),
        )
    assert nvidia._session_start(db) == (SESSION_MONO, SESSION_UNIX)
    with sqlite3.connect(db) as con:
        con.execute("UPDATE TARGET_INFO_SESSION_START_TIME SET systemClockNs = 'not_an_int'")
    assert nvidia._session_start(db) == (None, None)


def test_align_power_rejects_single_refresh_constant_cache_and_query_interval_overlap():
    """T1: 145.5 ms single refresh (with 4 ms query spanning refresh) is rejected.
    T2: 260 ms constant cached value is rejected (run_power_w only).
    Valid >=2 refreshes spaced by q_begin(b) - q_end(a) >= min_refresh_ns emits only anchors."""
    # T1: 145.5 ms kernel, 1 refresh at 31 ms (query midpoint 30 ms, duration 4 ms -> [28,32] ms)
    tl_145 = _timeline_ns(145_500_000)
    t1_rows = _rows(
        [(5_000_000, 600.0, 1100.0, 1, 1)]
        + [(t * 1_000_000, 900.0, 1100.0, 1, 1) for t in (30, 53, 76, 99, 122, 145)],
        query_ns_by_idx={1: 4_000_000},
    )
    a1, b1 = decode.align_power(
        tl_145, (0, 145_500_000), t1_rows, source="NVML instant", interval_s=0.02,
        session_start_mono_ns=SESSION_MONO, session_start_unix_ns=SESSION_UNIX,
        min_refresh_ns=MIN_REF,
    )
    assert a1 is None and "verified sensor refreshes" in b1["why"]

    # T2: 260 ms constant cached 900 W never passes curve certification
    tl_260 = _timeline_ns(260_000_000)
    t2_rows = _rows([(t * 1_000_000, 900.0, 1100.0, 1, 1) for t in range(10, 260, 20)])
    a2, b2 = decode.align_power(
        tl_260, (0, 260_000_000), t2_rows, source="NVML instant", interval_s=0.02,
        session_start_mono_ns=SESSION_MONO, session_start_unix_ns=SESSION_UNIX,
        min_refresh_ns=MIN_REF,
    )
    assert a2 is None and b2["run_power_w"]["mean_w"] == pytest.approx(900.0)

    # Query-interval boundary: two transitions whose midpoints are 91 ms apart, but 4 ms query_ns
    # makes q_begin(121ms) - q_end(30ms) = 119 - 32 = 87 ms < 90 ms -> rejected!
    tight = _rows(
        [(5_000_000, 600.0, 1100.0, 1, 1), (30_000_000, 900.0, 1100.0, 1, 1),
         (121_000_000, 1050.0, 1100.0, 1, 1)],
        query_ns_by_idx={1: 4_000_000, 2: 4_000_000},
    )
    a_t, _ = decode.align_power(
        tl_260, (0, 260_000_000), tight, source="NVML instant", interval_s=0.02,
        session_start_mono_ns=SESSION_MONO, session_start_unix_ns=SESSION_UNIX,
        min_refresh_ns=MIN_REF,
    )
    assert a_t is None

    # Valid >=2 refreshes keeps full in-window curve without left/right holes + records anchors
    ok_rows = _rows([
        (5_000_000, 600.0, 1100.0, 1, 1), (30_000_000, 900.0, 1100.0, 1, 1),
        (50_000_000, 900.0, 1100.0, 1, 1), (90_000_000, 900.0, 1100.0, 1, 1),
        (130_000_000, 1100.0, 1100.0, 1, 1),
    ])
    aligned, blk = decode.align_power(
        tl_260, (0, 260_000_000), ok_rows, source="NVML instant", interval_s=0.02,
        session_start_mono_ns=SESSION_MONO, session_start_unix_ns=SESSION_UNIX,
        min_refresh_ns=MIN_REF,
    )
    assert aligned is not None and blk["available"] is True and blk["sensor_kind"] == "instant"
    assert aligned["power_w"].tolist() == pytest.approx([600.0, 900.0, 900.0, 900.0, 1100.0])
    assert blk["verified_refresh_indices"] == [1, 4] and blk["polled_samples_in_window"] == 5

    # P1-02A/B: stripping query_ns or passing min_refresh_ns<=0 cannot bypass certification
    no_q = tight[["mono_ns", "unix_ns", "power_w", "sensor_code"]].copy()
    a_noq, b_noq = decode.align_power(
        tl_260, (0, 260_000_000), no_q, source="NVML instant", interval_s=0.02,
        session_start_mono_ns=SESSION_MONO, session_start_unix_ns=SESSION_UNIX,
        min_refresh_ns=MIN_REF,
    )
    assert a_noq is None and b_noq["run_power_w"]["samples"] == 3
    a_zero, _ = decode.align_power(
        tl_260, (0, 260_000_000), t2_rows, source="NVML instant", interval_s=0.02,
        session_start_mono_ns=SESSION_MONO, session_start_unix_ns=SESSION_UNIX, min_refresh_ns=0,
    )
    assert a_zero is None


def test_align_power_enforces_capture_window_average_only_and_same_ts_mix():
    tl = _timeline_ns(300_000_000)
    # T3: samples started or finished outside capture_window_mono_ns are excluded from run_power_w
    post_stop = _rows([(50_000_000, 880.0, 1100.0, 1, 1), (400_000_000, 990.0, 1100.0, 1, 1)])
    _, b_cap = decode.align_power(
        tl, (0, 300_000_000), post_stop, source="NVML instant", interval_s=0.02,
        session_start_mono_ns=SESSION_MONO, session_start_unix_ns=SESSION_UNIX,
        min_refresh_ns=MIN_REF,
        capture_window_mono_ns=(SESSION_MONO, SESSION_MONO + 320_000_000),
    )
    assert b_cap["run_power_w"]["samples"] == 1 and b_cap["run_power_w"]["peak_w"] == 880.0

    avg_rows = _rows([(50_000_000, 710.0, 1100.0, 1, 2), (250_000_000, 920.0, 1100.0, 1, 2)])
    a_avg, b_avg = decode.align_power(
        tl, (0, 300_000_000), avg_rows, source="NVML average", interval_s=0.02,
        session_start_mono_ns=SESSION_MONO, session_start_unix_ns=SESSION_UNIX,
    )
    assert a_avg is None and b_avg["sensor_kind"] == "average"

    same_ts_mix = _rows([(50_000_000, 1100.0, 1100.0, 1, 1), (50_000_000, 720.0, 1100.0, 1, 2)])
    a_mix, b_mix = decode.align_power(
        tl, (0, 300_000_000), same_ts_mix, source="NVML", interval_s=0.02,
        session_start_mono_ns=SESSION_MONO, session_start_unix_ns=SESSION_UNIX,
    )
    assert a_mix is None and b_mix["sensor_kind"] == "mixed" and "run_power_w" not in b_mix


class _CFunc:
    def __init__(self, fn):
        self._fn, self.argtypes, self.restype = fn, None, None

    def __call__(self, *args):
        return self._fn(*args)


class _FakeNvml:
    def __init__(self, *, instant_by_handle: dict[int, int], block_handle_10=None) -> None:
        self.instant_by_handle = instant_by_handle
        self.block_handle_10 = block_handle_10
        self.shutdowns = 0
        self.avg_calls = 0
        self.queried_handles: list[int] = []
        for name in (
            "nvmlInit_v2", "nvmlShutdown", "nvmlDeviceGetCount_v2",
            "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetUUID", "nvmlDeviceGetName",
            "nvmlDeviceGetFieldValues", "nvmlDeviceGetPowerUsage",
            "nvmlDeviceGetEnforcedPowerLimit", "nvmlDeviceGetPowerManagementLimit",
        ):
            setattr(self, name, _CFunc(getattr(self, f"_{name}")))

    @staticmethod
    def _h(handle) -> int:
        return int(getattr(handle, "value", handle) or 0)

    def _nvmlInit_v2(self) -> int:
        return 0

    def _nvmlShutdown(self) -> int:
        self.shutdowns += 1
        return 0

    def _nvmlDeviceGetCount_v2(self, out_cnt) -> int:
        out_cnt._obj.value = 2
        return 0

    def _nvmlDeviceGetHandleByIndex_v2(self, idx, out_h) -> int:
        out_h._obj.value = int(idx.value) + 10
        return 0

    def _nvmlDeviceGetUUID(self, handle, buf, _n) -> int:
        uid = b"GPU-AAAA-0000" if self._h(handle) == 10 else b"GPU-BBBB-1111"
        ctypes.memmove(buf, uid + b"\0", len(uid) + 1)
        return 0

    def _nvmlDeviceGetName(self, _handle, buf, _n) -> int:
        ctypes.memmove(buf, b"TestGPU\0", 8)
        return 0

    def _nvmlDeviceGetFieldValues(self, handle, _n, arr_ptr) -> int:
        h = self._h(handle)
        self.queried_handles.append(h)
        if h == 10 and self.block_handle_10 is not None:
            entered, release = self.block_handle_10
            entered.set()
            release.wait(timeout=2.0)
        mw = self.instant_by_handle.get(h, 0)
        if mw <= 0:
            return 1
        fv = ctypes.cast(arr_ptr, ctypes.POINTER(nvidia._NvmlFieldValue)).contents
        fv.nvmlReturn, fv.valueType, fv.timestamp, fv.value.uiVal = 0, 1, 123_456, mw
        return 0

    def _nvmlDeviceGetPowerUsage(self, handle, out_mw) -> int:
        self.avg_calls += 1
        self.queried_handles.append(self._h(handle))
        out_mw._obj.value = 720_000
        return 0

    def _nvmlDeviceGetEnforcedPowerLimit(self, handle, out_mw) -> int:
        if self._h(handle) == 10:
            out_mw._obj.value = 1_100_000
            return 0
        return 1

    def _nvmlDeviceGetPowerManagementLimit(self, _handle, out_mw) -> int:
        out_mw._obj.value = 1_000_000
        return 0


def test_power_sampler_stops_before_fallback_or_next_gpu_and_bounds_init_and_scope(monkeypatch):
    """T3 + P1-03/06/07/09: post-stop average fallback & GPU B skipped; init bounded; MIG/first."""
    entered, release = threading.Event(), threading.Event()
    # Handle 10 blocks in instant query and then FAILS (0 mW): post-stop average API must NOT run
    fake = _FakeNvml(
        instant_by_handle={10: 0, 11: 950_000}, block_handle_10=(entered, release)
    )
    monkeypatch.setattr(nvidia.ctypes, "CDLL", lambda _name: fake)
    sampler = nvidia._PowerSampler(want_uuids={"aaaa0000", "bbbb1111"}, min_refresh_ns=MIN_REF)
    sampler.interval_s = 0.005
    sampler.start()
    assert entered.wait(timeout=1.0)
    sampler._ended_mono_ns = time.monotonic_ns()
    sampler._stop.set()
    release.set()
    pdata = sampler.stop()
    sampler.close()
    assert pdata is None and fake.shutdowns == 1 and fake.avg_calls == 0
    assert 11 not in fake.queried_handles and sampler._rows["GPU-BBBB-1111"] == []

    # P1-06 + P1-09: respects first vs all, rejects MIG, and scopes refresh to verified platform
    nv = nvidia.Nvidia()
    _mock_smi(monkeypatch, [(0, "GPU-AAAA-0000"), (1, "GPU-BBBB-1111")])
    b300, h20 = load_platform("b300"), load_platform("h20")
    assert b300.power_min_refresh_ns == MIN_REF and h20.power_min_refresh_ns is None
    s_first = nv.power_sampler({"WEAVEPROF_HW_DEVICES": "first"}, b300)
    assert s_first._want_uuids == {"aaaa0000"} and s_first._min_refresh_ns == MIN_REF
    s_h20 = nv.power_sampler({"WEAVEPROF_HW_DEVICES": "all"}, h20)
    assert s_h20._want_uuids == {"aaaa0000", "bbbb1111"} and s_h20._min_refresh_ns is None
    _mock_smi(monkeypatch, [(0, "MIG-1234-5678")])
    s_mig = nv.power_sampler({}, b300)
    assert s_mig.why is not None and "MIG" in s_mig.why

    # P1-07: hung nvmlInit inside _open times out cleanly on start() without blocking main thread
    hang = threading.Event()
    fake_hang = _FakeNvml(instant_by_handle={10: 900_000})
    fake_hang.nvmlInit_v2 = _CFunc(lambda: (hang.wait(2.0), 0)[1])
    monkeypatch.setattr(nvidia.ctypes, "CDLL", lambda _name: fake_hang)
    s_hang = nvidia._PowerSampler({"aaaa0000"}, driver_timeout_s=0.03)
    try:
        s_hang.start()
        assert s_hang.why is not None and "timed out" in s_hang.why
    finally:
        hang.set()
        s_hang.close()


def test_power_sampler_covers_every_visible_gpu_unless_the_caller_pinned_one(monkeypatch):
    """Power is attributed by physical UUID after the run, and the sampler starts before the
    run picks its device: an unpinned scope samples every visible GPU, while an explicit
    WEAVEPROF_HW_DEVICES or a device variable naming one GPU is respected."""
    nv = nvidia.Nvidia()
    every = [(0, "GPU-AAAA-0000"), (1, "GPU-BBBB-1111"), (2, "GPU-CCCC-2222")]
    _mock_smi(monkeypatch, every)
    h20 = load_platform("h20")
    assert nv.power_sampler({}, h20)._want_uuids == {"aaaa0000", "bbbb1111", "cccc2222"}
    assert nv.power_sampler({"CUDA_VISIBLE_DEVICES": "1,2"}, h20)._want_uuids == {
        "bbbb1111", "cccc2222"
    }
    assert nv.power_sampler({"CUDA_VISIBLE_DEVICES": "2"}, h20)._want_uuids == {"cccc2222"}
    assert nv.power_sampler({"WEAVEPROF_HW_DEVICES": "first"}, h20)._want_uuids == {"aaaa0000"}


def test_sudo_power_scope_samples_the_gpu_that_really_ran(monkeypatch):
    """Under sudo the collector execs the program with a restored environment, so the GPU
    that ran need not be the one run.json names: the scope widens to every physical GPU and
    the UUID the helper reports is among the samples. Other modes keep the caller's scope."""
    from weaveprof.engine import pipeline
    from weaveprof.engine.formats.vocab import HardwareMode

    nv = nvidia.Nvidia()
    _mock_smi(monkeypatch, [(0, "GPU-AAAA-0000"), (3, "GPU-DDDD-3333")])
    scope = pipeline._power_scope(nv, {"CUDA_VISIBLE_DEVICES": "0"}, HardwareMode.SUDO)
    assert scope["WEAVEPROF_HW_DEVICES"] == "all"
    assert "CUDA_VISIBLE_DEVICES" not in scope
    assert nv.hardware_devices(scope) == [(0, "GPU-AAAA-0000"), (3, "GPU-DDDD-3333")]
    assert nv.power_sampler(scope, load_platform("h20"))._want_uuids == {"aaaa0000", "dddd3333"}
    direct = pipeline._power_scope(nv, {"CUDA_VISIBLE_DEVICES": "0"}, HardwareMode.DIRECT)
    assert direct["CUDA_VISIBLE_DEVICES"] == "0"
    assert "WEAVEPROF_HW_DEVICES" not in direct
    assert nv.hardware_devices(direct) == [(0, "GPU-AAAA-0000")]
    assert nv.power_sampler(direct, load_platform("h20"))._want_uuids == {"aaaa0000"}


def test_sub_ms_kernel_preserves_run_power_and_ref_clock_masks_nan_rows(
    tmp_path: Path, monkeypatch
):
    """Sub-ms kernels with 1% < alignment_error_pct <= 3% still retain `run_power_w`;
    `_with_effective_tensor` leaves `sm_clock_max_mhz` NaN where `sm_clock_mhz` is NaN;
    and `_resolve_recorded_windows` maps multi-GPU multi-launch windows consistently."""
    from weaveprof.engine import pipeline
    from weaveprof.engine.formats.probe import ProbeSpec
    from weaveprof.engine.model import CaptureData, HardwareData

    # 1. Sub-ms kernel (400 us collector window vs 410 us timeline -> 2.5% > 1% limit):
    #    in-window curve is rejected, while verified whole-run `run_power_w` is preserved.
    tl_sub_ms = _timeline_ns(410_000)
    pw_rows = _rows([(100_000, 780.0, 1100.0, 1, 1), (20_200_000, 840.0, 1100.0, 1, 1)])
    aligned_pw, blk_pw = decode.align_power(
        tl_sub_ms, (0, 400_000), pw_rows, source="NVML instant", interval_s=0.02,
        session_start_mono_ns=SESSION_MONO, session_start_unix_ns=SESSION_UNIX,
        min_refresh_ns=MIN_REF,
        capture_window_mono_ns=(SESSION_MONO - 1_000_000, SESSION_MONO + 30_000_000),
    )
    assert aligned_pw is None and blk_pw["alignment_confidence"] == "rejected"
    assert blk_pw["alignment_error_pct"] == pytest.approx(2.5)
    assert blk_pw["run_power_w"]["mean_w"] == pytest.approx(810.0)
    assert blk_pw["run_power_w"]["peak_w"] == pytest.approx(840.0)

    # 2. `_with_effective_tensor` does not broadcast boost clock onto NaN dynamic clock rows,
    #    and `pipeline._all_curves_empty` treats reference-only blocks as empty.
    monkeypatch.setattr(nvidia, "_sm_max_clocks_mhz", lambda _uuids: {"aaaa0000": 1980.0})
    b300 = load_platform("b300")
    raw_tbl = np.zeros(
        3, dtype=[("time", "<i8"), ("tensor_active_pct", "<f8"), ("sm_clock_mhz", "<f8")]
    )
    raw_tbl["time"] = [0, 5_000, 10_000]
    raw_tbl["tensor_active_pct"] = [50.0, np.nan, np.nan]
    raw_tbl["sm_clock_mhz"] = [1800.0, np.nan, np.nan]
    aug = nvidia._with_effective_tensor({0: raw_tbl}, b300, [(0, "GPU-AAAA-0000")])[0]
    assert aug["sm_clock_max_mhz"][0] == pytest.approx(1980.0)
    assert np.isnan(aug["sm_clock_max_mhz"][1]) and np.isnan(aug["sm_clock_max_mhz"][2])
    assert pipeline._all_curves_empty({
        "_reference_curves": ("sm_clock_max_mhz",),
        "curves": {"tensor_active_pct": None, "sm_clock_max_mhz": {"mean": 1980.0, "peak": 1980.0}},
    })

    # 3. `_resolve_recorded_windows` selects Call 2 Launch 1 per GPU across PIDs/UUIDs.
    k_dt = [("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")]
    kerns = np.array([
        (101, 0, 1_000, 1_500, 0), (101, 0, 2_000, 2_500, 0),
        (101, 0, 5_000, 5_600, 0), (101, 0, 7_000, 7_800, 0),
        (102, 0, 1_100, 1_600, 0), (102, 0, 2_200, 2_700, 0),
        (102, 0, 5_300, 5_900, 0), (102, 0, 7_500, 8_400, 0),
    ], dtype=k_dt)
    hw = HardwareData("hw", 200_000, {}, {4: "u0", 7: "u1"}, ())
    cap = CaptureData("trace", "4,7", kerns, ("k",), ("_Z1kv",), hw)
    procs = {
        "0": SimpleNamespace(result={"pid": 101, "device": {"ordinal": 0, "uuid": "u0"}}),
        "1": SimpleNamespace(result={"pid": 102, "device": {"ordinal": 0, "uuid": "u1"}}),
    }
    w_arr = np.zeros(1, dtype=[("start", "<f8"), ("end", "<f8"), ("launches", "<i8")])
    w_arr[0] = (0.0, 800.0, 2)
    tls = {"0": SimpleNamespace(warps=w_arr), "1": SimpleNamespace(warps=w_arr)}
    prb = ProbeSpec.model_validate(
        {"kernel": "k", "sources": {"a.cu": "sha256:" + "0" * 64}, "launch": 1}
    )
    wins = pipeline._resolve_recorded_windows(
        (procs, cap), "_Z1kv", tls, prb, marked_calls=2, recorded_offset=1
    )
    assert wins == {"0": (7_000, 7_800), "1": (7_500, 8_400)}


def test_power_row_cap_covers_a_long_run_without_truncating():
    """Run 6 holds the kernel plus its warmup: the buffer must outlast both vendors'
    cadence for a long run instead of truncating the series at 15 s (AMD) / 10 min (NVIDIA)."""
    assert amd.POWER_MAX_ROWS == nvidia.POWER_MAX_ROWS == 180_000
    assert amd.POWER_MAX_ROWS * amd.POWER_INTERVAL_S >= 90.0
    assert nvidia.POWER_MAX_ROWS * nvidia.POWER_INTERVAL_S >= 3600.0
