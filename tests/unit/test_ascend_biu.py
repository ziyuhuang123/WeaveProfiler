"""Unit tests for Ascend BIU Perf 32B-resyncing binary decoder & failure guards."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from weaveprof.backends.ascend import biu


def _pack_12bit_pairs(vals20: list[int], trailing_u16: int) -> bytes:
    """Pack 20 x 12-bit values + 1 x uint16 into 32-byte CyclesBean (`ttttttttttH`)."""
    assert len(vals20) == 20
    out = bytearray(32)
    for i in range(10):
        a = vals20[2 * i] & 0xFFF
        b = vals20[2 * i + 1] & 0xFFF
        out[3 * i + 0] = a & 0xFF
        out[3 * i + 1] = ((a >> 8) & 0x0F) | ((b & 0x0F) << 4)
        out[3 * i + 2] = (b >> 4) & 0xFF
    struct.pack_into("<H", out, 30, trailing_u16 & 0xFFFF)
    return bytes(out)


def _pack_flow(ts: int, flux_rd: int, flux_wr: int) -> bytes:
    """Pack 32-byte FlowBean (`HHTTTTTTQH`)."""
    out = bytearray(32)
    struct.pack_into("<HH", out, 0, 10, 2)
    vals24 = [0, 0, flux_rd & 0xFFFFFF, flux_wr & 0xFFFFFF, 0, 0]
    for i, v in enumerate(vals24):
        off = 4 + 3 * i
        out[off + 0] = v & 0xFF
        out[off + 1] = (v >> 8) & 0xFF
        out[off + 2] = (v >> 16) & 0xFF
    struct.pack_into("<QH", out, 22, ts, 0)
    return bytes(out)


def _pack_aic_record(
    seq: int,
    freq: int,
    ts: int,
    *,
    cube: int = 0,
    mte1: int = 0,
    mte2: int = 0,
    scalar: int = 0,
    flux_rd: int = 0,
    flux_wr: int = 0,
) -> bytes:
    hdr = struct.pack("<8I", seq, 0, freq, 0, 3, 3, 3, 0)
    cyc_vals = [0] * 20
    cyc_vals[1] = scalar & 0xFFF
    cyc_vals[2] = cube & 0xFFF
    cyc_vals[3] = mte1 & 0xFFF
    cyc_vals[4] = mte2 & 0xFFF
    cyc32 = _pack_12bit_pairs(cyc_vals, 0)
    flow32 = _pack_flow(ts, flux_rd, flux_wr)
    body = bytearray(64)
    for k in range(4):
        body[16 * k : 16 * k + 8] = flow32[8 * k : 8 * k + 8]
        body[16 * k + 8 : 16 * k + 16] = cyc32[8 * k : 8 * k + 8]
    return hdr + bytes(body)


def test_shared_device_ticks_preserve_cross_core_phase_and_trim_leading_samples() -> None:
    def times(lead: int) -> list[int]:
        blob = b"".join(
            _pack_aic_record(i, 300, 10_000 - lead + 8 * i, cube=i * 30)
            for i in range(16)
        )
        tr = biu._decode_stream(
            blob, "aic", 0, 300, 10_000, 1_000_000, 1800, [(1_000_000, 1_001_600)],
            shared_clock=True,
        )
        assert tr is not None
        return (tr.host_ns - 1_000_000).tolist()

    assert times(8) == list(range(0, 1601, 160))
    assert times(11) == list(range(100, 1601, 160))


def test_resync_across_256b_dma_padding_and_12bit_wrap(tmp_path: Path) -> None:
    """Two bursts separated by non-96B-aligned 256B DMA padding must BOTH decode cleanly."""
    dev = tmp_path / "device_0"
    (dev / "data").mkdir(parents=True)
    (dev / "sample.json").write_text(json.dumps({"instr_profiling_freq": 1800}))

    freq = 1800
    anchor_cntvct = 1_000_000
    anchor_host_ns = 10_000_000_000

    blob = bytearray()
    c_cube, c_mte2, f_wr = 3500, 0, 0xFFFF00
    for i in range(5):
        ts = anchor_cntvct + 100 + i * 50  # 50 ticks = 1000 ns -> 1800 MHz
        blob += _pack_aic_record(i, freq, ts, cube=c_cube, mte2=c_mte2, flux_wr=f_wr)
        c_cube = (c_cube + 1620) & 0xFFF
        c_mte2 = (c_mte2 + 1800) & 0xFFF
        f_wr = (f_wr + 2048) & 0xFFFFFF

    pad = (-len(blob)) % 256
    assert pad == 32  # 512 % 96 == 32 != 0 -> breaks naive 96B chunking
    blob += b"\x00" * pad

    b1_start_cnt = anchor_cntvct + 10_000
    c_cube, c_mte1, c_mte2, c_sc = 3900, 100, 200, 300
    f_rd, f_wr = 0, 0xFFFF80
    for i in range(65):
        ts = b1_start_cnt + i * 50
        blob += _pack_aic_record(
            i, freq, ts, cube=c_cube, mte1=c_mte1, mte2=c_mte2, scalar=c_sc,
            flux_rd=f_rd, flux_wr=f_wr,
        )
        c_cube = (c_cube + 1620) & 0xFFF  # 90%
        c_mte1 = (c_mte1 + 1260) & 0xFFF  # 70%
        c_mte2 = (c_mte2 + 1710) & 0xFFF  # 95%
        c_sc = (c_sc + 900) & 0xFFF       # 50%
        f_rd = (f_rd + 150_000) & 0xFFFFFF
        f_wr = (f_wr + 40_000) & 0xFFFFFF

    (dev / "data" / "instr.group_7_aic.0.slice_0").write_bytes(bytes(blob))

    lo_ns = anchor_host_ns + (b1_start_cnt - anchor_cntvct) * 20
    hi_ns = lo_ns + 70_000
    res = biu.read_biu_perf(dev, anchor_cntvct, anchor_host_ns, lo_ns, hi_ns, ref_mhz=1800.0)
    assert res is not None
    assert res["aic_cores_covered"] == 1
    assert res["aic_physical_ids"] == [7]
    assert len(res["aic_rows"]) == 64

    assert abs(np.mean([r[1]["aic_mac"] for r in res["aic_rows"]]) - 0.90) < 1e-6
    assert abs(np.mean([r[1]["aic_mte2"] for r in res["aic_rows"]]) - 0.95) < 1e-6
    assert abs(np.mean([r[1]["aic_mte1"] for r in res["aic_rows"]]) - 0.70) < 1e-6
    assert abs(np.mean([r[1]["aic_scalar"] for r in res["aic_rows"]]) - 0.50) < 1e-6
    assert abs(np.mean([r[1]["aic_wr_gbps"] for r in res["aic_rows"]]) - 40.0) < 1e-6
    assert len(res["clock_rows"]) >= 1
    assert abs(res["clock_rows"][0][1]["aicore_mhz"] - 1800.0) < 0.01


def test_dropped_packet_interval_exceeding_freq_is_rejected(tmp_path: Path) -> None:
    """A skipped packet whose delta_cycles > freq must NEVER emit >100%."""
    dev = tmp_path / "device_0"
    (dev / "data").mkdir(parents=True)
    (dev / "sample.json").write_text(json.dumps({"instr_profiling_freq": 1800}))

    anchor_cntvct = 2_000_000
    anchor_host_ns = 20_000_000_000
    blob = bytearray()
    blob += _pack_aic_record(0, 1800, anchor_cntvct + 0, mte2=0)
    blob += _pack_aic_record(1, 1800, anchor_cntvct + 50, mte2=1800)
    blob += _pack_aic_record(2, 1800, anchor_cntvct + 150, mte2=(1800 + 3186) & 0xFFF)
    blob += _pack_aic_record(3, 1800, anchor_cntvct + 200, mte2=(1800 + 3186 + 900) & 0xFFF)
    (dev / "data" / "instr.group_1_aic.0.slice_0").write_bytes(bytes(blob))

    res = biu.read_biu_perf(
        dev, anchor_cntvct, anchor_host_ns, anchor_host_ns, anchor_host_ns + 10_000
    )
    assert res is not None
    vals = [r[1]["aic_mte2"] for r in res["aic_rows"]]
    assert len(vals) == 2
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert res["dropped_intervals"] == 1


def test_multi_launch_crystal_drift_alignment_recovers_full_span(tmp_path: Path) -> None:
    """A burst 90 s after t=0 with +20 ppm crystal drift (+1.8 ms) aligns to 100% of its window."""
    dev = tmp_path / "device_0"
    (dev / "data").mkdir(parents=True)
    freq = 600  # 3 MHz (333.3 ns) at 1800 MHz
    (dev / "sample.json").write_text(json.dumps({"instr_profiling_freq": freq}))

    anchor_cntvct = 10_000_000
    anchor_host_ns = 100_000_000_000
    elapsed_s = 90.0
    # True host task window is 90 s after anchor, lasting 200 us.
    w_lo = anchor_host_ns + int(elapsed_s * 1e9)
    w_hi = w_lo + 200_000
    # Device cntvct drifted -1.8 ms (-20 ppm) relative to host_mon over 90 s!
    drift_ticks = -90_000  # -1.8 ms at 20 ns/tick
    b_start_cnt = anchor_cntvct + int(elapsed_s * 50e6) + drift_ticks

    blob = bytearray()
    c_cube = 0
    for i in range(600):  # 600 * 333.3 ns = 200 us
        # 600 cycles / 1800 MHz = 333.33 ns = 16.67 ticks
        ts = b_start_cnt + int(round(i * (50.0 / 3.0)))
        blob += _pack_aic_record(i, freq, ts, cube=c_cube)
        c_cube = (c_cube + 570) & 0xFFF  # 95%
    (dev / "data" / "instr.group_0_aic.0.slice_0").write_bytes(bytes(blob))

    res = biu.read_biu_perf(
        dev, anchor_cntvct, anchor_host_ns, w_lo, w_hi,
        ref_mhz=1800.0, task_windows=[(w_lo, w_hi)],
    )
    assert res is not None
    assert len(res["aic_rows"]) >= 590  # ~100% span recovered despite 1.8 ms drift!
    assert abs(np.mean([r[1]["aic_mac"] for r in res["aic_rows"]]) - 0.95) < 1e-4


def _pack_aiv_record(
    seq: int, freq: int, ts: int, *, vec: int = 0, mte2: int = 0, mte3: int = 0, scalar: int = 0
) -> bytes:
    hdr = struct.pack("<8I", seq, 0, freq, 0, 3, 3, 3, 0)
    cyc_vals = [0] * 20
    cyc_vals[0] = vec & 0xFFF
    cyc_vals[1] = scalar & 0xFFF
    cyc_vals[4] = mte2 & 0xFFF
    cyc_vals[5] = mte3 & 0xFFF
    cyc_vals[7] = ts & 0xFFF
    cyc_vals[8] = (ts >> 12) & 0xFFF
    cyc_vals[14] = (ts >> 24) & 0xFFF
    cyc_vals[15] = (ts >> 36) & 0xFFF
    cyc32 = _pack_12bit_pairs(cyc_vals, (ts >> 48) & 0xFFFF)
    return hdr + cyc32


def test_one_burst_cannot_be_duplicated_or_stolen_by_missing_second_launch(
    tmp_path: Path,
) -> None:
    """Missing final launch with 1 ambiguous drifted burst must yield ZERO intervals for it."""
    dev = tmp_path / "device_0"
    (dev / "data").mkdir(parents=True)
    freq = 600
    (dev / "sample.json").write_text(json.dumps({"instr_profiling_freq": freq}))

    anchor_cntvct = 1_000_000
    anchor_host_ns = 10_000_000_000
    base = anchor_host_ns + 1_000_000_000  # 1s after anchor
    w1 = (base, base + 100_000)
    w2 = (base + 150_000, base + 250_000)

    # Single burst from launch 1 drifted to +140 us (closer to missing launch 2 than launch 1!).
    blob = bytearray()
    c_cube = 0
    b_start_cnt = anchor_cntvct + 50_000_000 + 7_000  # 1s + 140 us
    for i in range(301):
        ts = b_start_cnt + int(round(i * (50.0 / 3.0)))
        blob += _pack_aic_record(i, freq, ts, cube=c_cube)
        c_cube = (c_cube + 540) & 0xFFF
    (dev / "data" / "instr.group_0_aic.0.slice_0").write_bytes(bytes(blob))

    res = biu.read_biu_perf(
        dev, anchor_cntvct, anchor_host_ns, w1[0], w2[1],
        ref_mhz=1800.0, task_windows=[w1, w2],
    )
    assert res is None or not any(w2[0] <= r[0] <= w2[1] for r in res["aic_rows"])

    # Unrelated early burst at +500 us + ambiguous burst at +1100 us (equal raw count == 2)
    # MUST still refuse attributing launch-1's burst to missing launch 2.
    pad_blob = bytearray()
    for i in range(10):
        pad_blob += _pack_aic_record(i, freq, anchor_cntvct + 25_000 + i * 17, cube=0)
    pad_blob += b"\x00" * ((-len(pad_blob)) % 256)
    pad_blob += blob
    (dev / "data" / "instr.group_0_aic.0.slice_0").write_bytes(bytes(pad_blob))
    res_eq = biu.read_biu_perf(
        dev, anchor_cntvct, anchor_host_ns, w1[0], w2[1],
        ref_mhz=1800.0, task_windows=[w1, w2],
    )
    assert res_eq is None or not any(w2[0] <= r[0] <= w2[1] for r in res_eq["aic_rows"])

    # 1 window at 1000 us with 2 bursts at 950 and 1050 us is ambiguous -> must be rejected.
    b_two = bytearray()
    for off_ticks in (47_500, 52_500):
        for i in range(60):
            b_two += _pack_aic_record(i, freq, anchor_cntvct + off_ticks + i * 17, cube=i * 10)
        b_two += b"\x00" * ((-len(b_two)) % 256)
    (dev / "data" / "instr.group_0_aic.0.slice_0").write_bytes(bytes(b_two))
    w_one = (anchor_host_ns + 1_000_000, anchor_host_ns + 1_020_000)
    assert biu.read_biu_perf(
        dev, anchor_cntvct, anchor_host_ns, w_one[0], w_one[1], task_windows=[w_one]
    ) is None

    # Restore single burst and check well-separated launches (30 ms apart): launch 2 is empty.
    (dev / "data" / "instr.group_0_aic.0.slice_0").write_bytes(bytes(blob))
    w2_far = (base + 30_000_000, base + 30_100_000)
    res_far = biu.read_biu_perf(
        dev, anchor_cntvct, anchor_host_ns, w1[0], w2_far[1],
        ref_mhz=1800.0, task_windows=[w1, w2_far],
    )
    assert res_far is not None
    assert 290 <= len(res_far["aic_rows"]) <= 300
    assert all(w1[0] <= r[0] <= w1[1] for r in res_far["aic_rows"])
    assert not any(w2_far[0] <= r[0] <= w2_far[1] for r in res_far["aic_rows"])
    assert res_far["aic_cores_covered"] == 0  # 0 cores covered the final launch
    assert "AIC 0/1" in res_far["coverage_error"]


def test_idle_zero_aiv_core_is_retained_so_pair_averages_50_pct(tmp_path: Path) -> None:
    """1 busy AIV (100%) + 1 idle AIV (0%) must average 50%, not 100%."""
    dev = tmp_path / "device_0"
    (dev / "data").mkdir(parents=True)
    freq = 1800
    (dev / "sample.json").write_text(json.dumps({"instr_profiling_freq": freq}))

    anchor_cntvct = 2_000_000
    anchor_host_ns = 20_000_000_000
    busy_blob, idle_blob = bytearray(), bytearray()
    v_busy = 0
    for i in range(11):
        ts = anchor_cntvct + i * 50
        busy_blob += _pack_aiv_record(i, freq, ts, vec=v_busy)
        idle_blob += _pack_aiv_record(i, freq, ts, vec=0)
        v_busy = (v_busy + 1800) & 0xFFF
    (dev / "data" / "instr.group_0_aiv0.0.slice_0").write_bytes(bytes(busy_blob))
    (dev / "data" / "instr.group_0_aiv1.0.slice_0").write_bytes(bytes(idle_blob))

    res = biu.read_biu_perf(
        dev, anchor_cntvct, anchor_host_ns, anchor_host_ns, anchor_host_ns + 15_000,
    )
    assert res is not None
    assert res["aiv_cores_covered"] == 2
    assert abs(np.mean([r[1]["aiv_vec"] for r in res["aiv_rows"]]) - 0.50) < 1e-6


def test_all_zero_slices_are_not_idle_samples(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    for role in ("aic", "aiv0", "aiv1"):
        (data / f"instr.group_1_{role}.5.slice_0").write_bytes(bytes(4096))
    res = biu.read_biu_perf(tmp_path, 1, 0, 0, 10_000)
    assert res is not None
    assert "all-zero" in res["coverage_error"]
    assert not res["aic_rows"] and not res["aiv_rows"]
    assert res["nominal_hz"] == 0


@pytest.mark.parametrize("loss", ["all", "tail", "hole", "scattered"])
def test_healthy_peers_do_not_hide_packet_loss(tmp_path: Path, loss: str) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (tmp_path / "sample.json").write_text(json.dumps({"instr_profiling_freq": 1800}))
    packets = [_pack_aiv_record(i, 1800, 100 + i * 50, vec=i * 900) for i in range(1001)]
    (data / "instr.group_0_aiv0.0.slice_0").write_bytes(b"".join(packets))
    if loss == "tail":
        damaged = b"".join(packets[:841])
    elif loss == "hole":
        damaged = b"".join(packets[:500] + packets[540:])
    elif loss == "scattered":
        damaged = b"".join(p for i, p in enumerate(packets) if i % 16 != 8)
    else:
        damaged = bytes(64 * len(packets))
    (data / "instr.group_0_aiv1.0.slice_0").write_bytes(damaged)
    res = biu.read_biu_perf(tmp_path, 100, 0, 0, 1_000_000)
    assert res is not None and len(res["aiv_rows"]) == 1000
    assert "AIV" in res["coverage_error"]
    cov = res["coverage"]["AIV"]
    if loss == "tail":
        assert cov["min_valid_pct"] == 84 and cov["max_gap_ns"] == 160_000
    elif loss == "hole":
        assert cov["min_valid_pct"] > 90 and cov["max_gap_ns"] == 41_000
    elif loss == "scattered":
        assert cov["min_valid_pct"] < 90 and cov["max_gap_ns"] == 2_000
    else:
        assert cov["sampled"] == 1 and cov["seen"] == 2


def test_six_mhz_idle_stream_tolerates_tick_rounding_and_isolated_loss(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    packets = b"".join(
        _pack_aiv_record(i, 300, 100 + round(i * 50 / 6))
        for i in range(6001) if i not in {300, 301, 302}
    )
    (data / "instr.group_1_aiv0.0.slice_0").write_bytes(packets)
    res = biu.read_biu_perf(tmp_path, 100, 0, 0, 1_000_000)
    assert res is not None and res["coverage_error"] is None
    assert res["nominal_hz"] == 6_000_000
    assert res["dropped_intervals"] == 1
    assert 99 < res["coverage"]["AIV"]["min_valid_pct"] < 100
    assert all(row["aiv_vec"] == 0 for _, row in res["aiv_rows"])


def test_long_interlaunch_delay_uses_each_launch_clock_offset(tmp_path: Path) -> None:
    """Two complete recordings, 30 seconds apart, with a steady 20 ppm crystal drift."""
    data = tmp_path / "data"
    data.mkdir()
    windows, blob = [], bytearray()
    for seconds, busy in [(60, 1800), (90, 0)]:
        lo = seconds * 1_000_000_000
        windows.append((lo, lo + 1_000_000))
        anchor = 100 + seconds * (50_000_000 - 1000)
        for i in range(1001):
            blob += _pack_aic_record(i, 1800, anchor + i * 50, cube=i * busy)
    (data / "instr.group_1_aic.0.slice_0").write_bytes(blob)
    res = biu.read_biu_perf(tmp_path, 100, 0, windows[0][0], windows[1][1], task_windows=windows)
    assert res is not None and res["coverage_error"] is None
    assert len(res["aic_rows"]) == 2000
    assert [row["aic_mac"] for _, row in res["aic_rows"]] == [1.0] * 1000 + [0.0] * 1000


def test_overlapping_dispatches_do_not_certify_each_other_or_reject_a_later_one(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    windows = [(s, s + 100_000) for s in (1_000_000, 1_080_000, 4_000_000)]
    blob = b"".join(
        _pack_aic_record(i, 1800, 100 + start // 20 + 50 * i, cube=i * 900)
        for start, _ in windows for i in range(101)
    )
    (data / "instr.group_1_aic.0.slice_0").write_bytes(blob)
    res = biu.read_biu_perf(tmp_path, 100, 0, windows[0][0], windows[-1][1], task_windows=windows)
    assert res is not None
    first, second, later = res["window_coverage"]
    assert "overlapping" in first[3] and "overlapping" in second[3]
    assert later[3] is None and later[2]["AIC"]["min_valid_pct"] == 100.0
