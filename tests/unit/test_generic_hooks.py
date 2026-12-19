"""The optional hooks a device description may add without breaking the ones that don't.

A vendor that declares no extra collector variables, no heterogeneous units and no
helper backend must behave exactly as it did before the hooks existed.
"""

from pathlib import Path

import numpy as np
import pytest

from weaveprof import capture, decode, platforms, runonce
from weaveprof.checks._binary import _fold_engines
from weaveprof.frontends.base import RecorderConstants
from weaveprof.model import Instance, RunPlan
from weaveprof.platforms.base import UnitGroup, Vendor


def test_a_vendor_without_the_hook_keeps_the_environment_it_has():
    class Plain:
        pass

    assert capture._collector_environment(Plain(), {"PATH": "/bin"}) == {}


def test_the_hooks_default_answer_adds_nothing():
    class Declared:
        def collector_environment(self, env):
            return Vendor.collector_environment(self, env)

    assert capture._collector_environment(Declared(), {}) == {}
    assert Vendor.collector_environment(Declared(), {"PATH": "/bin"}) == {}


def test_the_collector_gets_the_vendors_extra_variables_but_keeps_its_own_scratch():
    class Extra:
        def collector_environment(self, env):
            return {"TOOLKIT_LIB": env.get("TOOLKIT_HOME", "") + "/lib64", "TMPDIR": "/elsewhere"}

    env = {"TOOLKIT_HOME": "/opt/toolkit", "TMPDIR": "/run/home/tmp"}
    extra = capture._collector_environment(Extra(), env)
    assert extra == {"TOOLKIT_LIB": "/opt/toolkit/lib64"}
    merged = {**env, **extra, "TMPDIR": "/scratch"}
    assert merged["TMPDIR"] == "/scratch" and merged["TOOLKIT_LIB"] == "/opt/toolkit/lib64"


def test_an_answer_that_is_not_a_mapping_of_strings_is_ignored():
    class Wrong:
        def collector_environment(self, env):
            return ["TOOLKIT_LIB=/opt"]

    assert capture._collector_environment(Wrong(), {}) == {}

    class Mixed:
        def collector_environment(self, env):
            return {"GOOD": "yes", "BAD": 3, 7: "no"}

    assert capture._collector_environment(Mixed(), {}) == {"GOOD": "yes"}


def test_the_default_helper_backend_is_the_fixed_address_core(tmp_path):
    assert RunPlan(calls=1).backend == "default"
    with pytest.raises(runonce.RunOnceError, match="unknown runonce backend"):
        runonce.build(tmp_path, backend="no-such-backend")


def test_buffer_ptr_is_none_until_a_core_is_mapped():
    assert runonce.buffer_ptr() is None


def test_a_homogeneous_description_keeps_every_default_label():
    p = platforms.load("h20")
    assert (p.unit_name, p.lane_group_name, p.block_name) == ("SM", "warp", "CTA")
    assert (p.unit_groups, p.lane_names, p.kernel_engine_suffixes) == ((), (), ())
    assert p.hardware_resolution == "time_series" and p.runonce_backend == "default"
    assert RecorderConstants(False, 8, 0, 4, 2).lanes_per_block == 0


def test_unit_groups_tile_the_units_they_describe():
    groups = (UnitGroup(name="AIC", count=2, start=0), UnitGroup(name="AIV", count=4, start=2))
    p = platforms.load("h20").model_copy(
        update={"compute_units": 6, "unit_groups": groups, "unit_name": "AI Core"}
    )
    assert sum(g.count for g in p.unit_groups) == p.compute_units
    assert [g.start for g in p.unit_groups] == [0, 2]


def _engine(name: str, probes=frozenset(), instructions=None) -> Instance:
    return Instance(
        Path("k.o"), name, "arch0", 32, 0, instructions or {"MAIN": 4}, probes
    )


def test_one_binary_per_engine_folds_into_the_kernel_they_together_run():
    p = platforms.load("h20").model_copy(update={"kernel_engine_suffixes": ("_aic", "_aiv")})
    parts = [
        _engine("k_aic", frozenset({1}), {"MAIN": 4}),
        _engine("k_aiv", frozenset({2}), {"MAIN": 6, "VEC": 2}),
        _engine("other", frozenset({3})),
    ]
    folded = _fold_engines(parts, p)
    assert {i.name for i in folded} == {"k", "other"}
    k = next(i for i in folded if i.name == "k")
    assert k.probes == frozenset({1, 2})
    assert k.instructions == {"MAIN": 10, "VEC": 2}
    assert k.registers == 32


def test_folding_never_merges_two_kernels_that_are_not_one_computation():
    p = platforms.load("h20").model_copy(update={"kernel_engine_suffixes": ("_aic", "_aiv")})
    # Same base name, different architecture or file: two computations, not two engines.
    apart = [
        _engine("k_aic"),
        Instance(Path("other.o"), "k_aiv", "arch0", 32, 0, {"MAIN": 4}, frozenset()),
    ]
    assert {i.name for i in _fold_engines(apart, p)} == {"k_aic", "k_aiv"}
    # A single engine binary keeps its own name: there is nothing to fold it into.
    assert [i.name for i in _fold_engines([_engine("k_aic")], p)] == ["k_aic"]
    # Without declared suffixes nothing is folded at all.
    plain = platforms.load("h20")
    assert [i.name for i in _fold_engines([_engine("k_aic"), _engine("k_aiv")], plain)] == [
        "k_aic", "k_aiv",
    ]


def test_folding_an_unmeasured_engine_never_claims_a_measured_limit():
    """Astra R4 P1-1: [32, None] is not 32. Only when every engine really reported a
    number is the strictest of them a measured limit; one silent engine leaves the
    folded resource unmeasured rather than dressed up as the other engine's number."""
    from weaveprof.checks._binary import _max_known

    assert _max_known([32, None]) is None
    assert _max_known([None, 32]) is None
    assert _max_known([None, None]) is None
    assert _max_known([]) is None
    assert _max_known([32, 48]) == 48
    assert _max_known([0, 0]) == 0  # a measured zero is still a measurement
    p = platforms.load("h20").model_copy(update={"kernel_engine_suffixes": ("_aic", "_aiv")})
    parts = [
        _engine("k_aic"),
        Instance(Path("k.o"), "k_aiv", "arch0", None, 0, {"MAIN": 6}, frozenset()),
    ]
    (k,) = [i for i in _fold_engines(parts, p) if i.name == "k"]
    assert k.registers is None and k.shared == 0
    assert k.instructions == {"MAIN": 10}


def test_per_dispatch_metrics_are_placed_without_inventing_a_time_series():
    samples = np.zeros(2, dtype=[("time", "<i8"), ("sm_active_pct", "<f8")])
    samples["time"] = [1_000_000, 1_500_000]
    samples["sm_active_pct"] = [40.0, 60.0]
    aligned, block = decode.align_hardware(
        None, (1_000_000, 2_000_000), samples, "collector", resolution="per_dispatch",
    )
    assert block["available"] and block["resolution"] == "per_dispatch"
    assert aligned["time"].tolist() == [0, 500_000]
    assert block["curves"]["sm_active_pct"]["peak"] == 60.0
    assert block["samples_in_window"] == 2
    assert block["samples_out_of_window"] == 0


def test_per_dispatch_without_a_trace_window_says_so_instead_of_guessing():
    samples = np.zeros(1, dtype=[("time", "<i8"), ("sm_active_pct", "<f8")])
    aligned, block = decode.align_hardware(
        None, None, samples, "collector", resolution="per_dispatch",
    )
    assert aligned is None and not block["available"]
    assert "not in the collector's trace" in block["why"]
    empty, block2 = decode.align_hardware(
        None, (0, 1), np.zeros(0, dtype=[("time", "<i8")]), "collector", resolution="per_dispatch",
    )
    assert empty is None and "no per-dispatch hardware metrics" in block2["why"]
