"""Global warp-time diagnosis on structured and legacy summaries."""

import pytest

from weaveprof.engine.diagnose import _metrics as dm


def test_legacy_910b3_disjoint_scopes_and_scaled_activity():
    # Per-phase times and curve means from the 910B3 4K recording.
    phases = [
        {"category": "compute", "warps": lanes, "denominator_ns": total, "exclusive_ns": ns}
        for lanes, total, values in (
            ("0", 26_350_400, (7_365_400, 9_853_400, 483_940, 8_072_920)),
            ("1-2", 52_730_840, (20_276_980, 2_916_660, 8_965_040)),
        )
        for ns in values
    ]
    phases.append({
        "warps": "1-2", "category": "sync", "waiting": True,
        "denominator_ns": 52_730_840, "exclusive_ns": 3_157_060,
    })
    gpu = {
        "groups": [{"warps": "0", "waiting_pct": None}, {"warps": "1-2", "waiting_pct": 6.0}],
        "phases": phases,
        "hardware": {"available": True, "curves": {
            "aic_cube_pct": {"mean": 37.4, "peak": 74.5},
            "aiv_vec_pct": {"mean": 62.2, "peak": 91.1},
        }},
    }
    m = dm.extract_gpu(gpu, {})
    assert m["act_unit"] == "aic_cube_pct"
    assert (m["active"], m["act_pk"], m["vec"], m["vec_pk"]) == (37.4, 74.5, 62.2, 91.1)
    assert m["hw_ok"] and m["compute_ok"]
    assert m["cshare"] == pytest.approx(100 * 57_934_340 / 79_081_240)
    assert m["pw"] == pytest.approx(100 * 3_157_060 / 79_081_240)
    assert m["gw_w"] is None and m["gw_m"] == 6.0
    assert dm.observed_summary([m])["per_gpu"][0]["compute_share_pct"] == 73.26


def test_legacy_wait_uses_warp_time_even_when_lane_counts_match():
    gpu = {
        "groups": [{"warps": "0", "waiting_pct": 100}, {"warps": "1", "waiting_pct": 0}],
        "phases": [
            {"warps": "0", "waiting": True, "exclusive_ns": 100, "denominator_ns": 100},
            {"warps": "1", "category": "compute", "exclusive_ns": 9000, "denominator_ns": 10000},
        ],
    }
    m = dm.extract_gpu(gpu, {})
    assert m["gw_w"] == m["pw"] == pytest.approx(100 / 101)
    assert m["gw_m"] == 100
    assert not dm.has_strong_software([m])


@pytest.mark.parametrize("other", [
    {"warps": "0-1", "denominator_ns": 150},  # overlaps lane 0
    {"warps": "0", "denominator_ns": 150},  # conflicting duration
    {"warps": "1"},  # missing duration
    {"warps": "1-bad", "denominator_ns": 50},
])
def test_legacy_incomplete_or_ambiguous_partition_is_unknown(other):
    gpu = {
        "groups": [{"warps": "0", "waiting_pct": 50}, {"warps": "1", "waiting_pct": 50}],
        "phases": [
            {"warps": "0", "category": "compute", "exclusive_ns": 80, "denominator_ns": 100},
            other,
        ],
    }
    m = dm.extract_gpu(gpu, {})
    assert m["cshare"] is None and m["gw_w"] is None


def test_global_union_beats_overlapping_phase_and_group_scopes():
    gpu = {
        "warp_time": {"total_ns": 1000, "compute_exclusive_ns": 250, "waiting_union_ns": 270},
        "groups": [{"warps": "0-1", "waiting_pct": 90}, {"warps": "1-2", "waiting_pct": 70}],
        "phases": [
            {"warps": "0-1", "waiting": True, "exclusive_ns": 120, "self_pct": 50},
            {"warps": "1-2", "waiting": True, "exclusive_ns": 70, "self_pct": 80},
        ],
    }
    m = dm.extract_gpu(gpu, {})
    assert (m["cshare"], m["gw_w"], m["gw_m"], m["pw"]) == (25, 27, 90, 19)
    assert dm.has_strong_software([m])


@pytest.mark.parametrize("invalid", [None, -1, 101, True, float("nan")])
def test_invalid_global_values_never_fall_back_to_legacy_rows(invalid):
    gpu = {
        "warp_time": {
            "total_ns": 100, "compute_exclusive_ns": invalid, "waiting_union_ns": invalid,
        },
        "groups": [{"warps": "0", "waiting_pct": 60}],
        "phases": [
            {"warps": "0", "category": "compute", "exclusive_ns": 40, "denominator_ns": 100},
            {"warps": "0", "waiting": True, "exclusive_ns": 60, "denominator_ns": 100},
        ],
        "hardware": {"available": True, "curves": {"memory_bw_pct": {"mean": 35.0}}},
    }
    m = dm.extract_gpu(gpu, {})
    assert m["hw_ok"] and not m["compute_ok"]
    assert all(m[k] is None for k in ("cshare", "gw_w", "pw", "aw"))
    assert not dm.has_strong_software([m])
    assert {"compute_activity", "waiting_pct", "compute_share_pct"} <= set(dm.missing_signals([m]))


def test_zero_is_a_measurement_and_aliases_keep_mean_peak_pairs():
    gpu = {
        "warp_time": {"total_ns": 100, "compute_exclusive_ns": 0, "waiting_union_ns": 0},
        "hardware": {"available": True, "curves": {
            "aic_cube_pct": {"mean": 0},
            "aic_mac_ratio": {"mean": 15, "peak": 80},
            "aiv_vec_pct": {"mean": None, "peak": 90},
            "aiv_vec_ratio": {"mean": 0.25, "peak": 5},
        }},
    }
    m = dm.extract_gpu(gpu, {})
    assert m["cshare"] == m["gw_w"] == m["active"] == 0.0
    assert m["act_pk"] is None
    assert (m["vec"], m["vec_pk"]) == (0.25, 5)
