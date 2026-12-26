"""Unit tests for vendor-neutral multi-engine schema, binary evidence, and curve-rate hooks."""

from pathlib import Path

import numpy as np

from tests.unit.test_decode import PLAN, PROBE, make
from weaveprof import runonce
from weaveprof.backends.base import HardwareCurve, Platform, UnitGroup, UnitLimits
from weaveprof.engine import decode
from weaveprof.engine.checks import Evidence, occupancy, structure
from weaveprof.engine.checks._binary import _fits, _fold_engines
from weaveprof.engine.decode._alignment import align_hardware
from weaveprof.engine.frontends.base import InjectionPlan
from weaveprof.engine.model import Instance


def _hetero_platform() -> Platform:
    return Platform(
        name="HeteroDev",
        vendor="mock",
        archs=("arch-v1",),
        warp_size=1,
        compute_units=60,
        unit_name="Core",
        lane_group_name="Subcore",
        block_name="Block",
        unit_groups=(
            UnitGroup(name="EngineA", count=20, start=0),
            UnitGroup(name="EngineB", count=40, start=20),
        ),
        lane_names=("EngineA", "EngineB 0", "EngineB 1"),
        kernel_engine_suffixes=("_mix_a", "_mix_b"),
        main_instructions=("mac", "vadd"),
        sync_instructions=("barrier",),
        stack_instructions=("spill",),
        metric_set="Demo",
        metric_frequency_hz=1_000_000,
        curves=(
            HardwareCurve(name="compute_pct", metrics=("m0",), scale=100.0),
            HardwareCurve(name="memory_bw_pct", metrics=("m1",), scale=1.0),
        ),
        unit=UnitLimits(
            threads=3, ctas=1, registers=65536, register_unit=256,
            shared=262144, shared_unit=128, shared_reserved=0,
        ),
    )


def test_fold_engines_combines_suffix_binaries_and_preserves_none_resources():
    plat = _hetero_platform()
    f = Path("kernel.so")
    a = Instance(
        file=f, name="gemm_mix_a", arch="arch-v1", registers=32, shared=None,
        instructions={"mac": 10}, probes=frozenset({1}),
    )
    b = Instance(
        file=f, name="gemm_mix_b", arch="arch-v1", registers=None, shared=1024,
        instructions={"vadd": 5}, probes=frozenset({2}),
    )
    folded = _fold_engines([a, b], plat)
    assert len(folded) == 1
    k = folded[0]
    assert k.name == "gemm"
    assert k.instructions == {"mac": 10, "vadd": 5}
    assert k.probes == frozenset({1, 2})
    # Folding [32, None] or [None, 1024] MUST stay None (never fabricate a measured limit).
    assert k.registers is None
    assert k.shared is None


def test_fits_guards_zero_shared_and_unmeasured_none_resources():
    plat = _hetero_platform()
    lim_zero = _fits(plat, threads=3, registers=0, shared=0)
    assert lim_zero["shared"] == plat.unit.ctas
    assert lim_zero["registers"] == plat.unit.ctas
    lim_none = _fits(plat, threads=3, registers=None, shared=None)
    assert set(lim_none) == {"threads", "ctas"}


def test_structure_blocks_one_build_only_and_occupancy_discloses_unmeasured_resources():
    plat = _hetero_platform()
    f = Path("k.so")
    orig = Instance(
        file=f, name="k", arch="arch-v1", registers=None, shared=None,
        instructions={"mac": 4}, probes=frozenset(),
    )
    inst_empty = Instance(
        file=f, name="k", arch="arch-v1", registers=None, shared=None,
        instructions={}, probes=frozenset(),
    )
    inst_same = Instance(
        file=f, name="k", arch="arch-v1", registers=None, shared=None,
        instructions={"mac": 4}, probes=frozenset(),
    )
    empty_plan = InjectionPlan(frontend="mock", sites=(), scopes=(), originals={})
    raw = make(
        {0: {"t0": 1000, "c0": 0, "rate": 1.0, "end": 500, "sm": 0, "records": []}},
        3,
    )
    tl = decode.timeline_of(raw, 3, PLAN)
    tl = tl.__class__(**{**tl.__dict__, "block": (3, 1, 1), "dynamic_shared": 0})

    ev_one = Evidence(
        probe=PROBE, plan=empty_plan, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}),
        records={"0": tl}, platform=plat, kernel=(orig, inst_empty),
    )
    s_res = structure(ev_one)
    assert not s_res.passed
    assert s_res.summary["instruction_evidence"] == "one_build_only"
    assert any("only one of the two builds" in p.what for p in s_res.problems)

    ev_ok = Evidence(
        probe=PROBE, plan=empty_plan, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}),
        records={"0": tl}, platform=plat, kernel=(orig, inst_same),
    )
    o_res = occupancy(ev_ok)
    assert o_res.passed and o_res.problems == ()
    assert o_res.summary["resource_evidence"] == {
        "registers": "not_reported_by_toolchain",
        "shared": "not_reported_by_toolchain",
    }
    assert o_res.summary["limits_applied"] == {
        "orig": ["ctas", "threads"],
        "inst": ["ctas", "threads"],
    }
    assert "resource_note" in o_res.summary

    # Partial-engine failure and both-undecodable (disassembly_available=True) MUST block.
    orig_fold = _fold_engines(
        [
            Instance(file=f, name="k_mix_a", arch="arch-v1", registers=None, shared=None,
                     instructions={"mac": 7}, probes=frozenset()),
            Instance(file=f, name="k_mix_b", arch="arch-v1", registers=None, shared=None,
                     instructions={"mov": 4}, probes=frozenset()),
        ],
        plat,
    )[0]
    inst_partial = _fold_engines(
        [
            Instance(file=f, name="k_mix_a", arch="arch-v1", registers=None, shared=None,
                     instructions={"mac": 7}, probes=frozenset()),
            Instance(file=f, name="k_mix_b", arch="arch-v1", registers=None, shared=None,
                     instructions={}, probes=frozenset()),
        ],
        plat,
    )[0]
    s_part = structure(Evidence(
        probe=PROBE, plan=empty_plan, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}),
        records={"0": tl}, platform=plat, kernel=(orig_fold, inst_partial),
    ))
    assert not s_part.passed and s_part.summary["instruction_evidence"] == "one_build_only"

    # Symmetric single-engine missing disassembly MUST block even if disassembly_available=False.
    plat_nodis = plat.model_copy(update={"disassembly_available": False})
    s_both_miss = structure(Evidence(
        probe=PROBE, plan=empty_plan, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}),
        records={"0": tl}, platform=plat_nodis, kernel=(inst_partial, inst_partial),
    ))
    assert not s_both_miss.passed
    assert s_both_miss.summary["instruction_evidence"] == "partial_engines"

    # Per-engine resource growth ([16384, None] -> [32768, None]) MUST block occupancy.
    o_fold_16k = _fold_engines(
        [
            Instance(file=f, name="k_mix_a", arch="arch-v1", registers=16384, shared=None,
                     instructions={"mac": 7}, probes=frozenset()),
            Instance(file=f, name="k_mix_b", arch="arch-v1", registers=None, shared=None,
                     instructions={"mov": 4}, probes=frozenset()),
        ],
        plat,
    )[0]
    i_fold_32k = _fold_engines(
        [
            Instance(file=f, name="k_mix_a", arch="arch-v1", registers=32768, shared=None,
                     instructions={"mac": 7}, probes=frozenset()),
            Instance(file=f, name="k_mix_b", arch="arch-v1", registers=None, shared=None,
                     instructions={"mov": 4}, probes=frozenset()),
        ],
        plat,
    )[0]
    o_eng_grow = occupancy(Evidence(
        probe=PROBE, plan=empty_plan, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}),
        records={"0": tl}, platform=plat, kernel=(o_fold_16k, i_fold_32k),
    ))
    assert not o_eng_grow.passed

    # Per-engine asymmetric registers ([32, None] vs [None, None]) MUST block occupancy.
    o_fold_reg = _fold_engines(
        [
            Instance(file=f, name="k_mix_a", arch="arch-v1", registers=32, shared=None,
                     instructions={"mac": 7}, probes=frozenset()),
            Instance(file=f, name="k_mix_b", arch="arch-v1", registers=None, shared=None,
                     instructions={"mov": 4}, probes=frozenset()),
        ],
        plat,
    )[0]
    o_eng_asym = occupancy(Evidence(
        probe=PROBE, plan=empty_plan, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}),
        records={"0": tl}, platform=plat, kernel=(o_fold_reg, orig_fold),
    ))
    assert not o_eng_asym.passed
    assert o_eng_asym.summary["resource_evidence"]["registers"] == "one_build_only"

    s_unavail = structure(Evidence(
        probe=PROBE, plan=empty_plan, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}),
        records={"0": tl}, platform=plat, kernel=(inst_empty, inst_empty),
    ))
    assert not s_unavail.passed and s_unavail.summary["instruction_evidence"] == "unavailable"

    plat_nodis = plat.model_copy(update={"disassembly_available": False})
    s_plat = structure(Evidence(
        probe=PROBE, plan=empty_plan, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}),
        records={"0": tl}, platform=plat_nodis, kernel=(inst_empty, inst_empty),
    ))
    assert s_plat.passed and s_plat.summary["instruction_evidence"] == "unavailable_by_platform"

    # Astra P1 #2: asymmetric None -> 32768 dropping residency 1 -> 0 MUST BLOCK.
    inst_asym = Instance(
        file=f, name="k", arch="arch-v1", registers=32768, shared=None,
        instructions={"mac": 4}, probes=frozenset(),
    )
    o_asym = occupancy(Evidence(
        probe=PROBE, plan=empty_plan, tolerance=None, warmup=0,
        original=({}, {}), instrumented=({}, {}),
        records={"0": tl}, platform=plat, kernel=(orig, inst_asym),
    ))
    assert not o_asym.passed and o_asym.summary["ctas_per_sm"] == {"orig": 1, "inst": 0}
    assert o_asym.summary["resource_evidence"]["registers"] == "one_build_only"


def test_align_hardware_reports_per_curve_sampling_rates():
    dtype = np.dtype([("time", "<i8"), ("compute_pct", "<f8"), ("memory_bw_pct", "<f8")])
    # 1 MHz compute (every 1000 ns) + 10 kHz memory BW (every 100,000 ns) on shared grid.
    times = np.arange(0, 1_000_000, 1_000, dtype=np.int64)
    arr = np.empty(len(times), dtype=dtype)
    arr["time"] = times
    arr["compute_pct"] = 90.0
    arr["memory_bw_pct"] = np.nan
    arr["memory_bw_pct"][::100] = 20.0

    tl = decode.timeline_of(
        make(
            {0: {"t0": 1_000, "c0": 0, "rate": 1.0, "end": 1_000_000, "sm": 0, "records": []}},
            1,
        ),
        1,
        PLAN,
    )
    aligned, block = align_hardware(tl, (0, 1_000_000), arr, "mixed")
    assert aligned is not None
    assert block["available"] is True
    cs = block["curve_sampling"]
    assert cs["compute_pct"]["samples"] == 1000
    assert cs["compute_pct"]["rate_hz"] == 1_000_000
    assert cs["memory_bw_pct"]["samples"] == 10
    assert cs["memory_bw_pct"]["rate_hz"] == 10_000

    # per_dispatch reports 1 aggregate sample and no synthetic rate_hz.
    pd_dt = np.dtype([
        ("time", "<i8"), ("end_time", "<i8"), ("dispatch_id", "<i8"),
        ("correlation_id", "<i8"), ("compute_pct", "<f8"), ("memory_bw_pct", "<f8"),
    ])
    one = np.array([(0, 1_000_000, 1, 1, 80.0, 25.0)], dtype=pd_dt)
    _, pd_block = align_hardware(
        tl, (0, 1_000_000), one, "pd",
        resolution="per_dispatch", dispatch_identity=(1, 1),
    )
    assert pd_block["available"] is True
    assert pd_block["curve_sampling"]["compute_pct"] == {"samples": 1}


def test_runonce_buffer_ptr_reflects_active_core():
    assert runonce.buffer_ptr() is None

    class _FakeCore:
        def base(self) -> int:
            return 0x1000_0000

    runonce._active_core = _FakeCore()
    try:
        assert runonce.buffer_ptr() == 0x1000_0000
    finally:
        runonce._active_core = None
    assert runonce.buffer_ptr() is None
