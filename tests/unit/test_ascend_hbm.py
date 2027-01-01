"""Offline tests for Ascend HBM bandwidth sample decoding."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

import pytest

from weaveprof.backends.ascend import _metrics

BYTE_GRANULARITY = 32
CHANNELS = (0, 1, 2, 3)
EVENTS = ("read", "write")
MIBPS_TO_GBPS = 2**20 / 1e9
PERIOD_NS = 20_000_000

HbmRow = tuple[int, float | None, str, int]


def _mibps_from_20ms_counts(counts: int) -> float:
    """Return HBMbwData MiB/s for a 32-byte counter delta over 20 ms."""
    factor = 1_000_000_000 / PERIOD_NS
    return counts * BYTE_GRANULARITY * factor / 2**20


def _gbps(raw_mibps: float) -> float:
    """Convert raw HBMbwData MiB/s to decimal GB/s."""
    return raw_mibps * MIBPS_TO_GBPS


def _full_rows(timestamp: int, *, value: float = 1.0) -> list[HbmRow]:
    """Build a complete sample with four HBM channels and both directions."""
    return [(timestamp, value, event, hbmid) for hbmid in CHANNELS for event in EVENTS]


def _write_databases(
    dev_dir: Path,
    rows: Iterable[tuple[object, ...]],
    *,
    dev_mon: int = 0,
    host_mon: int = 0,
    with_hbmid: bool = True,
) -> None:
    """Create the device clock and HBM sqlite databases for a test."""
    sqlite_dir = dev_dir / "sqlite"
    sqlite_dir.mkdir(parents=True, exist_ok=True)
    row_list = list(rows)
    with closing(sqlite3.connect(sqlite_dir / "time.db")) as conn:
        with conn:
            conn.execute("CREATE TABLE Time (dev_mon INTEGER, host_mon INTEGER)")
            conn.execute("INSERT INTO Time VALUES (?, ?)", (dev_mon, host_mon))
    with closing(sqlite3.connect(sqlite_dir / "hbm.db")) as conn:
        with conn:
            if with_hbmid:
                conn.execute(
                    "CREATE TABLE HBMbwData ("
                    "timestamp INTEGER, bandwidth REAL, event_type TEXT, hbmid INTEGER)"
                )
                conn.executemany(
                    "INSERT INTO HBMbwData VALUES (?, ?, ?, ?)",
                    row_list,
                )
            else:
                conn.execute(
                    "CREATE TABLE HBMbwData (timestamp INTEGER, bandwidth REAL, event_type TEXT)"
                )
                conn.executemany(
                    "INSERT INTO HBMbwData VALUES (?, ?, ?)",
                    row_list,
                )


def test_counts_over_20ms_convert_to_decimal_gbps(tmp_path: Path) -> None:
    """Derive decimal GB/s from exact 32-byte counts over a 20 ms interval."""
    timestamp = 1_000_000
    counts = (1_000_000, 2_000_000, 3_000_000, 4_000_000)
    rows: list[HbmRow] = []
    for event in EVENTS:
        for hbmid, count in zip(CHANNELS, counts, strict=True):
            rows.append((timestamp, _mibps_from_20ms_counts(count), event, hbmid))
    _write_databases(tmp_path, rows)
    total_bytes = len(EVENTS) * sum(counts) * BYTE_GRANULARITY
    expected_gbps = total_bytes / PERIOD_NS
    samples, refused = _metrics._hbm_samples(tmp_path, timestamp, timestamp)
    assert refused is None
    assert len(samples) == 1
    assert samples[0][0] == timestamp
    assert samples[0][1]["memory_bw_gbps"] == pytest.approx(expected_gbps, rel=1e-12)


def test_nonzero_offset_and_inclusive_bounds(tmp_path: Path) -> None:
    """Translate device time through a nonzero offset with inclusive endpoints."""
    dev_first = 4_300
    dev_last = 4_500
    shift = 5_000
    lo = dev_first + shift
    hi = dev_last + shift
    rows: list[HbmRow] = []
    for timestamp in (dev_first - 1, dev_first, dev_last, dev_last + 1):
        rows.extend(_full_rows(timestamp))
    _write_databases(tmp_path, rows, dev_mon=1_000, host_mon=1_000 + shift)
    samples, refused = _metrics._hbm_samples(tmp_path, lo, hi)
    assert refused is None
    assert [timestamp for timestamp, _value in samples] == [lo, hi]
    expected = _gbps(8.0)
    for _timestamp, value in samples:
        assert value["memory_bw_gbps"] == pytest.approx(expected)


def test_sums_four_channels_and_both_directions(tmp_path: Path) -> None:
    """Integrate read and write bandwidth across all four HBM channels."""
    timestamp = 77
    reads = tuple(float(hbmid + 1) for hbmid in CHANNELS)
    writes = tuple(float(10 + hbmid) for hbmid in CHANNELS)
    rows: list[HbmRow] = [
        (timestamp, bandwidth, "read", hbmid)
        for hbmid, bandwidth in zip(CHANNELS, reads, strict=True)
    ]
    rows.extend(
        (timestamp, bandwidth, "write", hbmid)
        for hbmid, bandwidth in zip(CHANNELS, writes, strict=True)
    )
    _write_databases(tmp_path, rows)
    samples, refused = _metrics._hbm_samples(tmp_path, timestamp, timestamp)
    assert refused is None
    assert len(samples) == 1
    assert samples[0][0] == timestamp
    expected = _gbps(sum(reads) + sum(writes))
    assert samples[0][1]["memory_bw_gbps"] == pytest.approx(expected)


def test_identical_duplicate_hbmid_row_is_not_multiplied(tmp_path: Path) -> None:
    """Count an identical repeated timestamp, event, channel, and value once."""
    timestamp = 88
    rows = _full_rows(timestamp, value=1.5)
    rows.append(rows[0])
    _write_databases(tmp_path, rows)
    samples, refused = _metrics._hbm_samples(tmp_path, timestamp, timestamp)
    assert refused is None
    assert len(samples) == 1
    assert samples[0][0] == timestamp
    assert samples[0][1]["memory_bw_gbps"] == pytest.approx(_gbps(8 * 1.5))


def test_all_zero_sample_is_retained(tmp_path: Path) -> None:
    """Retain a complete sample whose four channels and both directions are zero."""
    timestamp = 99
    _write_databases(tmp_path, _full_rows(timestamp, value=0.0))
    samples, refused = _metrics._hbm_samples(tmp_path, timestamp, timestamp)
    assert refused is None
    assert samples == [(float(timestamp), {"memory_bw_gbps": 0.0})]


def _corrupted_rows(timestamp: int, defect: str) -> list[HbmRow]:
    """Return a complete sample modified to contain one data-quality defect."""
    rows = _full_rows(timestamp)
    if defect == "missing_channel":
        return [row for row in rows if row[3] != 2]
    if defect == "unknown_event":
        rows.append((timestamp, 1.0, "other", 0))
        return rows
    row_ts, _bandwidth, event, hbmid = rows[0]
    if defect == "null":
        rows[0] = (row_ts, None, event, hbmid)
    elif defect == "infinite":
        rows[0] = (row_ts, float("inf"), event, hbmid)
    elif defect == "negative":
        rows[0] = (row_ts, -1.0, event, hbmid)
    elif defect == "conflicting":
        rows.append((row_ts, 2.0, event, hbmid))
    else:
        raise AssertionError(f"unknown defect: {defect}")
    return rows


@pytest.mark.parametrize(
    "defect",
    ("missing_channel", "unknown_event", "null", "infinite", "negative", "conflicting"),
)
def test_invalid_sample_is_dropped_and_neighbors_are_kept(tmp_path: Path, defect: str) -> None:
    """Invalidate a defective timestamp without losing valid neighboring samples."""
    first, bad, last = 100, 200, 300
    rows = [
        *_full_rows(first, value=1.0),
        *_corrupted_rows(bad, defect),
        *_full_rows(last, value=2.0),
    ]
    _write_databases(tmp_path, rows)
    samples, _refused = _metrics._hbm_samples(tmp_path, first, last)
    assert [timestamp for timestamp, _value in samples] == [first, last]
    expected = {first: _gbps(8.0), last: _gbps(16.0)}
    for timestamp, value in samples:
        assert value["memory_bw_gbps"] == pytest.approx(expected[timestamp])


def test_legacy_rows_without_hbmid_sum_equal_independent_channels(
    tmp_path: Path,
) -> None:
    """Keep legacy read and write sums even when independent channels have equal values."""
    timestamp = 400
    reads = (2.0, 2.0, 4.0, 4.0)
    writes = (3.0, 3.0, 5.0, 5.0)
    rows = [(timestamp, bandwidth, "read") for bandwidth in reads]
    rows.extend((timestamp, bandwidth, "write") for bandwidth in writes)
    _write_databases(tmp_path, rows, with_hbmid=False)
    samples, refused = _metrics._hbm_samples(tmp_path, timestamp, timestamp)
    assert refused is None
    assert len(samples) == 1
    assert samples[0][0] == timestamp
    expected = _gbps(sum(reads) + sum(writes))
    assert samples[0][1]["memory_bw_gbps"] == pytest.approx(expected)


def test_only_incomplete_measurements_do_not_turn_into_zero(tmp_path: Path) -> None:
    rows = _full_rows(123)
    _write_databases(tmp_path, rows[:-1])
    samples, refused = _metrics._hbm_samples(tmp_path, 123, 123)
    assert samples == []
    assert refused is not None


def test_channel_count_is_inferred_from_the_capture(tmp_path: Path) -> None:
    rows = _full_rows(111) + [(222, 1.0, "read", 0), (222, 2.0, "write", 0)]
    _write_databases(tmp_path, rows)
    # The only point inside the requested window is missing the other three channels.
    assert _metrics._hbm_samples(tmp_path, 222, 222)[0] == []
