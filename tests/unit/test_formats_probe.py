"""probe.json: the examples load, and everything wrong with a file is reported at once.

tests/data/kernels holds the source the first two examples refer to. The
third refers to DeepGEMM, which is not copied here.
"""

import copy
import hashlib
import json
import os

import pytest

from tests.conftest import DATA
from weaveprof.engine.formats import probe
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.vocab import Action, Check

KERNELS = DATA / "kernels"
V6 = json.loads((DATA / "examples" / "02-gemm-v6" / "probe.json").read_text())
V6_FILE = "matmul-v6.cu"


def rejected(write_input, doc, source_dir=KERNELS):
    with pytest.raises(Rejected) as caught:
        probe.load(write_input("probe.json", doc), source_dir)
    return caught.value


@pytest.mark.parametrize("example", ["01-gemm-v1", "02-gemm-v6"])
def test_gemm_examples_load_and_match_the_kernels_in_the_repository(example):
    original = json.loads((DATA / "examples" / example / "probe.json").read_text())
    spec = probe.load(DATA / "examples" / example, KERNELS)
    assert json.loads(spec.model_dump_json(by_alias=True, exclude_unset=True)) == original


def test_example_contents():
    v1 = probe.load(DATA / "examples" / "01-gemm-v1", KERNELS)
    assert [r.name for r in v1.regions] == ["load_a", "load_b", "sync", "mma", "store"]
    assert v1.async_ops == ()

    v6 = probe.load(DATA / "examples" / "02-gemm-v6", KERNELS)
    assert [(r.name, r.role) for r in v6.regions].count(("mma", "math1")) == 1
    assert [(r.name, r.role) for r in v6.regions].count(("mma", "math2")) == 1
    assert [w.line for w in v6.async_ops[0].wait] == [216, 239]
    assert v6.async_ops[0].slot == "s"

    text = (DATA / "examples" / "03-megamoe" / "probe.json").read_text()
    moe = probe.ProbeSpec.model_validate_json(text, by_name=False)
    assert len(moe.sources) == 2 and len(moe.regions) == 11 and len(moe.async_ops) == 2
    assert moe.launch is None


def _set(path, value):
    def mutate(doc):
        target = doc
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


def _drop(*keys):
    def mutate(doc):
        for key in keys:
            del doc[key]

    return mutate


FIX, ROLE, ADD = Action.FIX_INPUT, Action.SET_ROLE, Action.ADD_SOURCE
GOOD_HASH = V6["sources"][V6_FILE]
VIOLATIONS = [
    ("unknown key", _set(["roles"], {"math1": "4-7"}), "/roles", FIX),
    ("python field name instead of key", _set(["async_ops"], []), "/async_ops", FIX),
    ("no kernel", _drop("kernel"), "/kernel", FIX),
    ("kernel with template", _set(["kernel"], "kernel<int>"), "/kernel", FIX),
    ("negative launch", _set(["launch"], -1), "/launch", FIX),
    ("lines reversed", _set(["regions", 0, "lines"], [9, 3]), "/regions/0/lines", FIX),
    ("empty role", _set(["regions", 0, "role"], ""), "/regions/0/role", FIX),
    ("line zero", _set(["async", 0, "issue", "line"], 0), "/async/0/issue/line", FIX),
    ("no wait point", _set(["async", 0, "wait"], []), "/async/0/wait", FIX),
    ("short hash", _set(["sources", V6_FILE], "sha256:3071ce"), f"/sources/{V6_FILE}", FIX),
    ("path leaves source dir", _set(["sources", "../x.cu"], GOOD_HASH), "/sources", FIX),
    ("nothing to probe", _drop("regions", "async"), "", FIX),
    ("same async name twice", _set(["async"], V6["async"] * 2), "/async/1/name", FIX),
    ("same name and role twice", _set(["regions", 4, "role"], "math1"), "/regions/4", ROLE),
    ("region file not in sources", _set(["regions", 0, "file"], "other.cu"), "/regions/0/file",
     ADD),
    ("wait file not in sources", _set(["async", 0, "wait", 1, "file"], "other.cu"),
     "/async/0/wait/1/file", ADD),
    ("entry file not in sources", _set(["entry"], {"file": "other.cu", "line": 3}), "/entry/file",
     ADD),
    ("entry line zero", _set(["entry"], {"file": V6_FILE, "line": 0}), "/entry/line", FIX),
    ("entry without a line", _set(["entry"], {"file": V6_FILE}), "/entry/line", FIX),
]


@pytest.mark.parametrize(
    ("mutate", "where", "action"),
    [case[1:] for case in VIOLATIONS],
    ids=[case[0] for case in VIOLATIONS],
)
def test_violation_is_reported_at_its_field(write_input, mutate, where, action):
    doc = copy.deepcopy(V6)
    mutate(doc)
    found = rejected(write_input, doc)
    assert [(p.where, p.action) for p in found.problems] == [(f"probe.json:{where}", action)]
    assert found.problems[0].check is Check.INPUT and found.problems[0].who == "agent"
    assert found.next == "Fix probe.json and call again."


def test_add_source_says_which_file(write_input):
    doc = copy.deepcopy(V6)
    doc["regions"][0]["file"] = "other.cu"
    assert rejected(write_input, doc).problems[0].to == {"file": "other.cu"}


@pytest.mark.parametrize("other_region", [0, 1], ids=["same region", "another region"])
def test_wrong_field_and_broken_rule_are_reported_in_one_round(write_input, other_region):
    """The case the user asked for: reversed lines and a file missing from
    sources come back together, each pointing at its own field."""
    doc = copy.deepcopy(V6)
    doc["regions"][0]["lines"] = [9, 3]
    doc["regions"][other_region]["file"] = "other.cu"
    found = rejected(write_input, doc)
    assert [(p.where, p.action) for p in found.problems] == [
        ("probe.json:/regions/0/lines", FIX),
        (f"probe.json:/regions/{other_region}/file", ADD),
    ]


def test_rules_skip_the_parts_that_cannot_be_read(write_input):
    doc = copy.deepcopy(V6)
    doc["regions"] = "all of them"
    doc["async"][0]["issue"] = 7
    doc["async"][0]["wait"][1]["file"] = "other.cu"
    found = rejected(write_input, doc)
    assert [(p.where, p.action) for p in found.problems] == [
        ("probe.json:/regions", FIX),
        ("probe.json:/async/0/issue", FIX),
        ("probe.json:/async/0/wait/1/file", ADD),
    ]


def test_stale_source_is_reported_in_the_same_round_and_keeps_its_warning(write_input, tmp_path):
    doc = copy.deepcopy(V6)
    doc["extra"] = 1
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / V6_FILE).write_text("// not the file the line numbers were read from")
    found = rejected(write_input, doc, tmp_path / "src")
    expected = ["probe.json:/extra", f"probe.json:/sources/{V6_FILE}"]
    assert [p.where for p in found.problems] == expected
    assert found.next.startswith("Fix probe.json and call again. Do not edit the hashes")


def _unreadable(tmp_path, kind):
    path = tmp_path / "probe.json"
    if kind == "directory":
        path.mkdir()
    elif kind == "no permission":
        path.write_text("{}")
        path.chmod(0)
    elif kind == "not utf-8":
        path.write_bytes(b"\xff\xfe{")
    elif kind == "not json":
        path.write_text("{not json")


@pytest.mark.parametrize("kind", ["missing", "directory", "no permission", "not utf-8", "not json"])
def test_a_file_that_cannot_be_read_is_one_problem_not_a_crash(tmp_path, kind):
    _unreadable(tmp_path, kind)
    if kind == "no permission" and os.access(tmp_path / "probe.json", os.R_OK):
        pytest.skip("running as a user that ignores file permissions")
    with pytest.raises(Rejected) as caught:
        probe.load(tmp_path, KERNELS)
    (problem,) = caught.value.problems
    assert (problem.where, problem.action) == ("probe.json:", Action.FIX_INPUT)


def _one_source(write_input, tmp_path, name: str, declared: bytes):
    digest = "sha256:" + hashlib.sha256(declared).hexdigest()
    doc = {"kernel": "k", "sources": {name: digest},
           "regions": [{"name": "r", "file": name, "lines": [1, 1]}]}
    (tmp_path / "src" / "sub").mkdir(parents=True)
    return write_input("probe.json", doc), tmp_path / "src", digest


def test_source_hashes_match(write_input, tmp_path):
    input_dir, source_dir, _ = _one_source(write_input, tmp_path, "sub/k.cu", b"void k() {}\n")
    (source_dir / "sub" / "k.cu").write_bytes(b"void k() {}\n")
    assert probe.load(input_dir, source_dir).kernel == "k"


def test_source_changed_reports_facts_and_suggests_no_repair(write_input, tmp_path):
    input_dir, source_dir, digest = _one_source(write_input, tmp_path, "sub/k.cu", b"void k() {}\n")
    (source_dir / "sub" / "k.cu").write_bytes(b"void k() { }\n")
    with pytest.raises(Rejected) as caught:
        probe.load(input_dir, source_dir)
    (problem,) = caught.value.problems
    assert problem.where == "probe.json:/sources/sub~1k.cu"
    assert problem.action is Action.NONE and problem.to is None and problem.why is None
    assert problem.measured["expected"] == digest != problem.measured["actual"]
    assert caught.value.next.startswith("Do not edit the hashes")


def test_source_missing(write_input, tmp_path):
    input_dir, source_dir, _ = _one_source(write_input, tmp_path, "k.cu", b"")
    with pytest.raises(Rejected) as caught:
        probe.load(input_dir, source_dir)
    assert "not found" in caught.value.problems[0].what


# --- warp_roles validation and three-tier resolve_warp_roles -----------------


def test_warp_roles_accepts_single_ranges_and_comma_lists(write_input):
    doc = copy.deepcopy(V6)
    doc["warp_roles"] = {"0-1": "dispatch", "2": "loader_a", "3,6-7": "loader_b"}
    spec = probe.load(write_input("probe.json", doc), KERNELS)
    assert probe.expand_warp_roles(spec.warp_roles) == {
        0: "dispatch",
        1: "dispatch",
        2: "loader_a",
        3: "loader_b",
        6: "loader_b",
        7: "loader_b",
    }


@pytest.mark.parametrize(
    "bad_roles",
    [
        {"5-2": "reversed"},
        {"0-2": "a", "2-4": "b"},
        {"01": "a", "1": "b"},
        {"1,1": "dup_in_key"},
        {"01,1": "leading_zero_dup"},
        {"0-3,2": "overlap_in_key"},
        {"0-4095": "too_wide"},
        {"0-999999999": "unbounded_range"},
        {"warps 0-1": "bad_prefix"},
        {" 1": "leading_space"},
        {"1 ": "trailing_space"},
        {"0-": "trailing_dash"},
        {"": "empty_key"},
        {"0": ""},
    ],
    ids=[
        "reversed_range",
        "overlap_across_keys",
        "leading_zero_overlap_across_keys",
        "dup_in_key",
        "leading_zero_dup_in_key",
        "overlap_in_key",
        "exceeds_max_warp_index",
        "unbounded_range",
        "bad_prefix",
        "leading_space",
        "trailing_space",
        "trailing_dash",
        "empty_key",
        "empty_value",
    ],
)
def test_warp_roles_rejects_malformed_reversed_and_overlapping_specs(write_input, bad_roles):
    doc = copy.deepcopy(V6)
    doc["warp_roles"] = bad_roles
    found = rejected(write_input, doc)
    assert any(p.where.startswith("probe.json:/warp_roles") for p in found.problems)


def _spec_with(regions, warp_roles=None):
    payload = {
        "kernel": "k",
        "sources": {"k.cu": "sha256:" + "0" * 64},
        "regions": regions,
    }
    if warp_roles is not None:
        payload["warp_roles"] = warp_roles
    return probe.ProbeSpec.model_validate(payload)


def test_resolve_warp_roles_three_tier_priority_and_fallbacks():
    # Tier 1 > Tier 2 > Tier 3 (differentiated, async-only, idle)
    spec = _spec_with(
        [
            {"name": "scatter", "file": "k.cu", "lines": [1, 2], "role": "dispatch"},
            {"name": "pull", "file": "k.cu", "lines": [3, 4], "role": "comm"},
            {"name": "wait_q", "file": "k.cu", "lines": [5, 6], "waiting": True},
            {"name": "gemm_a", "file": "k.cu", "lines": [7, 8]},
            {"name": "gemm_b", "file": "k.cu", "lines": [9, 10]},
            {"name": "wait_only_short", "file": "k.cu", "lines": [11, 12], "waiting": True},
            {"name": "wait_only_long", "file": "k.cu", "lines": [13, 14], "waiting": True},
        ],
        warp_roles={"0": "override_role", "5": "explicit_idle"},
    )
    resolved = probe.resolve_warp_roles(
        spec,
        warps_per_cta=7,
        executed_region_indices={
            0: [0],  # explicit warp_roles wins over Region.role
            1: [0, 1, 0],  # Tier 2 deduplicated order-preserving Region.role -> "dispatch/comm"
            2: [2, 3, 4],  # Tier 3 differentiated: prefers non-waiting max duration (gemm_b)
            3: [5, 6],  # Tier 3 differentiated: all waiting -> max duration waiting
            4: [],  # no region, has active_issue_warps -> async op name
            5: [],  # explicit warp_roles wins over idle
            6: [],  # no region, no issue -> "unobserved" (never auto-"idle")
        },
        region_durations={
            (2, 2): 999.0,  # waiting region has larger duration but must lose to non-waiting
            (2, 3): 40.0,
            (2, 4): 120.0,
            (3, 5): 10.0,
            (3, 6): 80.0,
        },
        active_issue_warps={4: "tile_dma"},
    )
    assert resolved == {
        0: "override_role",
        1: "dispatch/comm",
        2: "gemm_b",
        3: "wait_only_long",
        4: "tile_dma",
        5: "explicit_idle",
        6: "unobserved",
    }


def test_resolve_warp_roles_uniform_kernel_returns_empty_string_and_no_durations_uses_first():
    # Uniform non-specialized kernel: every active warp executes identical region set -> ""
    uniform = _spec_with(
        [
            {"name": "load", "file": "k.cu", "lines": [1, 2]},
            {"name": "mma", "file": "k.cu", "lines": [3, 4]},
        ]
    )
    assert probe.resolve_warp_roles(
        uniform, 4, {0: [0, 1], 1: [1, 0], 2: [0, 1], 3: [0, 1]}
    ) == {0: "", 1: "", 2: "", 3: ""}

    # Differentiated kernel without region_durations picks first non-waiting region
    diff = _spec_with(
        [
            {"name": "wait_s", "file": "k.cu", "lines": [1, 2], "waiting": True},
            {"name": "load", "file": "k.cu", "lines": [3, 4]},
            {"name": "math", "file": "k.cu", "lines": [5, 6]},
        ]
    )
    assert probe.resolve_warp_roles(diff, 2, {0: [0, 1], 1: [2]}) == {0: "load", 1: "math"}


def test_warp_roles_leading_zero_normalization_and_out_of_range_diagnostics():
    # Leading-zero single key normalizes cleanly to integer warp index 1.
    spec_lz = _spec_with(
        [{"name": "load", "file": "k.cu", "lines": [1, 2]}],
        warp_roles={"01": "loader"},
    )
    assert probe.expand_warp_roles(spec_lz.warp_roles, warps_per_cta=2) == {1: "loader"}

    # Warp index within MAX_WARP_INDEX (32) passes schema, then diagnoses out-of-range
    # explicitly as soon as the actual `warps_per_cta` is known.
    spec_oob = _spec_with(
        [{"name": "load", "file": "k.cu", "lines": [1, 2]}],
        warp_roles={"32": "epilogue"},
    )
    with pytest.raises(ValueError, match=r"32.*out of range.*warps_per_cta=2"):
        probe.expand_warp_roles(spec_oob.warp_roles, warps_per_cta=2)
    with pytest.raises(ValueError, match=r"32.*out of range.*warps_per_cta=2"):
        probe.resolve_warp_roles(spec_oob, 2, {})
    # Valid when warps_per_cta > 32
    assert probe.expand_warp_roles(spec_oob.warp_roles, warps_per_cta=64) == {32: "epilogue"}


def test_region_category_optional_valid_and_invalid_values(write_input):
    """Region.category defaults to None, accepts concise lowercase categories, and rejects bad."""
    for cat in (
        "compute",
        "memory",
        "sync",
        "wait",
        "epilogue",
        "schedule",
        "control",
        "comm",
        "load_store",
        "reduce-sum",
    ):
        spec = _spec_with([{"name": "r", "file": "k.cu", "lines": [1, 2], "category": cat}])
        assert spec.regions[0].category == cat

    # Default None is backward-compatible and omitted when exclude_unset=True.
    plain = _spec_with([{"name": "r", "file": "k.cu", "lines": [1, 2]}])
    assert plain.regions[0].category is None
    dumped = json.loads(plain.model_dump_json(by_alias=True, exclude_unset=True))
    assert "category" not in dumped["regions"][0]

    for bad in ("", "Compute", "a b", "load/store", "1compute", "a" * 33):
        doc = copy.deepcopy(V6)
        doc["regions"][0]["category"] = bad
        found = rejected(write_input, doc)
        assert any(p.where == "probe.json:/regions/0/category" for p in found.problems)


def test_resolve_warp_roles_uniform_kernel_never_concatenates_multiple_roles():
    """Uniform kernels never concatenate multiple Region.role values with '/' across every row.

    - Multiple distinct roles on uniform warps -> "" (no "load/fma/store").
    - Single shared non-empty role on uniform warps -> that single role.
    - Differentiated warps may still join multiple roles on a specialized warp.
    """
    multi_role_uniform = _spec_with(
        [
            {"name": "load_step", "file": "k.cu", "lines": [1, 2], "role": "load"},
            {"name": "fma_step", "file": "k.cu", "lines": [3, 4], "role": "fma"},
            {"name": "store_step", "file": "k.cu", "lines": [5, 6], "role": "store"},
        ]
    )
    resolved = probe.resolve_warp_roles(
        multi_role_uniform,
        warps_per_cta=4,
        executed_region_indices={w: [0, 1, 2] for w in range(4)},
    )
    assert resolved == {0: "", 1: "", 2: "", 3: ""}

    shared_single_role = _spec_with(
        [
            {"name": "load_step", "file": "k.cu", "lines": [1, 2], "role": "worker"},
            {"name": "fma_step", "file": "k.cu", "lines": [3, 4], "role": "worker"},
        ]
    )
    assert probe.resolve_warp_roles(
        shared_single_role,
        warps_per_cta=4,
        executed_region_indices={w: [0, 1] for w in range(4)},
    ) == {0: "worker", 1: "worker", 2: "worker", 3: "worker"}


def test_resolve_warp_roles_distinguishes_all_five_states():
    """Five-state classification separates active, explicit idle, unobserved, inactive_path,
    and missing/unreliable warps, and never auto-labels unprobed warps as 'idle'."""
    spec = _spec_with(
        [
            {"name": "load", "file": "k.cu", "lines": [1, 2], "role": "loader"},
            {"name": "mma", "file": "k.cu", "lines": [3, 4], "role": "math"},
        ],
        warp_roles={"2": "idle"},
    )
    resolved = probe.resolve_warp_roles(
        spec,
        warps_per_cta=8,
        executed_region_indices={0: [0], 1: [1]},
        active_wait_warps={3: "tma_load"},
        observed_warps={0, 1, 2, 3, 4, 5, 6},  # warp 7 has no warp anchor at all
        unreliable_warps={6},  # warp 6 has unreliable clock rate and no probes
        inactive_path_warps={4},  # warp 4 took only an inactive conditional path
    )
    assert resolved == {
        0: "loader",
        1: "math",
        2: probe.WarpRoleState.IDLE,  # explicit warp_roles only
        3: "tma_load",  # observed via async wait
        4: probe.WarpRoleState.INACTIVE_PATH,
        5: probe.WarpRoleState.UNOBSERVED,  # anchored but unprobed
        6: probe.WarpRoleState.MISSING,  # unreliable record
        7: probe.WarpRoleState.MISSING,  # missing anchor
    }
