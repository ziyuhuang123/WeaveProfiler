"""Pipeline-level counterexample regressions for the decoupled SASS runtime-injection call.

Each case drives the real orchestration Commit 4 added, with the counterexample the audit
named: a stale manifest among the instrumented runs and a tampered one under the seal (P0-4),
evidence missing before structure/occupancy may judge (P0-5), a duplicated device UUID or a
divergent saved output in the separate hardware pass (P0-6), and a duration mismatch beyond the
joint relative+absolute tolerance on a decoupled alignment (P1-1). A refusal here is the same
`who="user"` problem the pipeline turns into exit code 2.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit import test_pipeline as pipeline_fixtures
from tests.unit.test_decode import A_, HW, PLAN, A, make
from tests.unit.test_sass_nvidia_evidence import (
    PD,
    PID,
    RUN,
    TOOL,
    UUID,
    UUID_B,
    _copy,
    _expect,
    _manifest,
)
from tests.unit.test_seal import KERNEL, SOURCE, probe_json, run_json, sha256
from weaveprof import runonce
from weaveprof.backends.base import RuntimeEvidence, VerifiedManifest, evidence_diff
from weaveprof.backends.nvidia import backend as nv
from weaveprof.engine import decode, pipeline, seal
from weaveprof.engine.formats import artifacts, records
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.vocab import Check, ExitCode, HardwareMode

RUNS = ("run2-count", "run3-inst", "run4-inst", "run6-record")
MANGLED = "_Z4gemmPf"
call = pipeline_fixtures.call
given_board_power = pipeline_fixtures.given_board_power


def _stop(call) -> Rejected:
    with pytest.raises(Rejected) as exc:
        call()
    assert exc.value.problems and all(p.who == "user" for p in exc.value.problems)
    assert pipeline._code(exc.value.problems) == ExitCode.STOP
    return exc.value


def _evidence(plan_dir: Path, run_id: str, **over: object) -> RuntimeEvidence:
    fields = _manifest(run_id=run_id, **over)
    name = f"{nv.RUNTIME_PREFIX}{run_id}.{PID}.{UUID}.json"
    (plan_dir / name).write_text(json.dumps(fields), encoding="utf-8")
    sha = "sha256:" + hashlib.sha256((plan_dir / name).read_bytes()).hexdigest()
    return RuntimeEvidence(plan_dir, (VerifiedManifest(name, sha, PID, UUID, fields),))


def _call(tmp_path: Path) -> pipeline._Call:
    art, work = tmp_path / "out", tmp_path / "work"
    art.mkdir(exist_ok=True)
    work.mkdir(exist_ok=True)
    return pipeline._Call(tmp_path / "src", tmp_path / "inp", HardwareMode.OFF, art, work)


def _bind_all(tmp_path: Path, stale: dict[str, dict] | None = None) -> pipeline._Call:
    call = _call(tmp_path)
    plan_dir = tmp_path / "inst"
    plan_dir.mkdir(exist_ok=True)
    for run in RUNS:
        call.runtime_evidence[run] = _evidence(plan_dir, run, **(stale or {}).get(run, {}))
    call._bind_runtime_evidence()
    return call


# --- P0-4: one identical identity across Run 2/3/4/6, kept and bound into the seal ---------


def test_p0_4_identical_identity_across_runs_is_kept_with_its_verified_hash(tmp_path: Path) -> None:
    call = _bind_all(tmp_path)
    assert {r["run"] for r in call.runtime_manifests} == set(RUNS)
    for ref in call.runtime_manifests:
        kept = call.artifacts / ref["name"]
        assert kept.is_file() and not kept.is_symlink()
        assert sha256(kept.read_bytes()) == ref["sha256"]
        assert (ref["pid"], ref["gpu_uuid"]) == (PID, UUID)


def test_post_binary_observability_is_aggregate_and_honestly_disclosed(tmp_path: Path) -> None:
    call = _bind_all(
        tmp_path, stale={"run6-record": {"inst_binary_observed": False}},
    )
    summary = call._runtime_evidence_summary()
    assert summary["post_binary_observable"] is False
    assert [r["binary_observed"] for r in summary["resources"]] == [True, True, True, False]
    assert call.notices == [
        "runtime injector did not expose post-instrumentation bytecode or stack attributes; "
        "binary-level post-patch structure and spill are unobservable statically and "
        "perturbation is gated by timing overhead and decoupled hardware capture"
    ]


@pytest.mark.parametrize(
    ("run", "over"),
    [
        ("run2-count", {"plan_digest": "e" * 64}),
        ("run3-inst", {"func_digest": "f" * 64}),
        ("run4-inst", {"tool_so_sha256": "sha256:" + "0" * 64}),
        ("run6-record", {"sm": 100}),
    ],
    ids=["stale-plan-run2", "stale-func-run3", "stale-tool-run4", "stale-sm-run6"],
)
def test_p0_4_a_stale_manifest_in_any_instrumented_run_stops_the_call(
    tmp_path: Path, run: str, over: dict
) -> None:
    refused = _stop(lambda: _bind_all(tmp_path, stale={run: over}))
    assert refused.problems[0].check == Check.STRUCTURE
    assert run in refused.problems[0].measured["identities"]


def test_p0_4_kept_evidence_that_changed_while_copying_is_refused(tmp_path: Path) -> None:
    call = _call(tmp_path)
    plan_dir = tmp_path / "inst"
    plan_dir.mkdir()
    ev = _evidence(plan_dir, "run6-record")
    # The bytes on disk no longer hash to what the loader verified.
    (plan_dir / ev.manifests[0].name).write_text("{}", encoding="utf-8")
    call.runtime_evidence["run6-record"] = ev
    refused = _stop(call._bind_runtime_evidence)
    assert refused.problems[0].check == Check.STRUCTURE


def _manifest_bundle() -> tuple[dict[str, str], list[dict]]:
    files: dict[str, str] = {}
    refs: list[dict] = []
    for index, run in enumerate(RUNS, 1):
        run_id = f"{index:016x}"
        text = json.dumps(_manifest(run_id=run_id))
        name = f"{nv.RUNTIME_PREFIX}{run_id}.{PID}.{UUID}.json"
        kept = f"runtime_manifests/{run}.{name}"
        files[kept] = text
        refs.append(
            {"run": run, "name": kept, "sha256": sha256(text.encode()),
             "pid": PID, "gpu_uuid": UUID}
        )
    return files, refs


def _sealed_with_manifests(tmp_path: Path, mutate=None, write_seal: bool = True):
    files, refs = _manifest_bundle()
    if mutate is not None:
        mutate(files, refs)
    out = tmp_path / "out"
    (out / artifacts.INPUT).mkdir(parents=True)
    (out / "runtime_manifests").mkdir(parents=True)
    besides = {
        artifacts.DIFF: "--- a\n+++ b\n",
        artifacts.FIGURE: "not a real png, but it hashes like one\n",
        f"{artifacts.INPUT}/probe.json": probe_json(),
        f"{artifacts.INPUT}/run.json": run_json(),
        **files,
    }
    for name, text in besides.items():
        (out / name).write_text(text, encoding="utf-8")
    summary = {
        "env": {"hardware": {"mode": "off"}},
        "per_gpu": [],
        "files": {n: len(t.encode()) for n, t in besides.items()},
        "runtime_injection": True,
        "runtime_manifests": refs,
        "runtime_evidence": {"identity": dict(zip(
            ("plan_digest", "func_digest", "tool_so_sha256", "sm"),
            (PD, "d" * 64, TOOL, 90), strict=True,
        ))},
    }
    (out / artifacts.SUMMARY).write_text(json.dumps(summary), encoding="utf-8")
    src = tmp_path / "src"
    src.mkdir()
    (src / SOURCE).write_text(KERNEL, encoding="utf-8")
    if write_seal:
        assert seal.seal(out, src) is None
    return out, src, refs


def test_p0_4_valid_manifests_across_runs_are_sealed_and_verify_passes(tmp_path) -> None:
    out, src, refs = _sealed_with_manifests(tmp_path)
    written = json.loads((out / artifacts.SEAL).read_text())
    assert {r["name"] for r in written["runtime_manifests"]} == {r["name"] for r in refs}
    answer = seal.verify(out, src)
    assert (answer.produced, answer.supplied) == (seal.Status.OK, seal.Status.OK)
    assert (answer.signature, answer.required) == (seal.Status.OK, seal.Status.OK)
    assert answer.code == ExitCode.PASS


def test_p0_4_a_tampered_manifest_breaks_verify(tmp_path) -> None:
    out, src, refs = _sealed_with_manifests(tmp_path)
    (out / refs[0]["name"]).write_text("tampered bytes", encoding="utf-8")
    answer = seal.verify(out, src)
    assert refs[0]["name"] in answer.changed
    assert answer.code == ExitCode.STOP


def test_p0_4_a_missing_manifest_breaks_verify(tmp_path) -> None:
    out, src, refs = _sealed_with_manifests(tmp_path)
    (out / refs[1]["name"]).unlink()
    answer = seal.verify(out, src)
    assert refs[1]["name"] in answer.missing
    assert answer.code == ExitCode.STOP


def test_p0_4_a_manifest_dropped_with_its_own_line_is_still_named(tmp_path) -> None:
    out, src, refs = _sealed_with_manifests(tmp_path)
    name = refs[2]["name"]
    (out / name).unlink()
    recorded = json.loads((out / artifacts.SEAL).read_text())
    del recorded["files"][name]
    (out / artifacts.SEAL).write_text(json.dumps(recorded))
    summary = json.loads((out / artifacts.SUMMARY).read_text())
    del summary["files"][name]
    (out / artifacts.SUMMARY).write_text(json.dumps(summary))
    answer = seal.verify(out, src)
    assert answer.required is seal.Status.DIFFERS
    assert answer.code == ExitCode.STOP


@pytest.mark.parametrize("kind", [
    "empty", "missing-run", "pid", "gpu_uuid", "sha256", "duplicate-device",
    "reused-file", "shared-run-id",
])
def test_seal_runtime_evidence_must_be_complete_and_identical(tmp_path: Path, kind: str) -> None:
    def mutate(files: dict, refs: list[dict]) -> None:
        if kind == "empty":
            refs.clear()
        elif kind == "missing-run":
            refs.pop()
        elif kind == "pid":
            refs[0]["pid"] += 1
        elif kind == "gpu_uuid":
            refs[0]["gpu_uuid"] = UUID_B
        elif kind == "duplicate-device":
            refs.append(refs[0])
        elif kind == "reused-file":
            refs[1]["name"] = refs[0]["name"]
        elif kind == "shared-run-id":
            old = refs[1]["name"]
            fields = json.loads(files.pop(old))
            shared = json.loads(files[refs[0]["name"]])["run_id"]
            previous = fields["run_id"]
            fields["run_id"] = shared
            new = old.replace(f".{previous}.", f".{shared}.")
            files[new] = json.dumps(fields)
            refs[1]["name"] = new
            refs[1]["sha256"] = sha256(files[new].encode())
        else:
            refs[0]["sha256"] = "sha256:" + "0" * 64

    out, src, _ = _sealed_with_manifests(tmp_path, mutate=mutate, write_seal=False)
    reason = seal.seal(out, src)
    assert reason and not (out / artifacts.SEAL).exists()


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("short-run-id", "no strict run id"),
        ("upper-run-id", "no strict run id"),
        ("parent-path", "canonical path"),
        ("wrong-run", "canonical filename"),
        ("empty-prefix", "no single filename prefix"),
        ("mixed-prefix", "share one filename prefix"),
    ],
)
def test_p0_r3_4_manifest_names_have_one_strict_canonical_binding(
    tmp_path: Path, kind: str, message: str
) -> None:
    def mutate(files: dict, refs: list[dict]) -> None:
        old = refs[1]["name"]
        fields = json.loads(files.pop(old))
        previous = fields["run_id"]
        run_id = {"short-run-id": "abc", "upper-run-id": "A" * 16}.get(kind, previous)
        fields["run_id"] = run_id
        new = old.replace(f".{previous}.", f".{run_id}.")
        if kind == "parent-path":
            new = new.replace("runtime_manifests/", "runtime_manifests/../")
        elif kind == "wrong-run":
            new = new.replace(f"{refs[1]['run']}.", "other.", 1)
        elif kind == "empty-prefix":
            new = f"runtime_manifests/{Path(new).name.replace(nv.RUNTIME_PREFIX, '')}"
        elif kind == "mixed-prefix":
            new = new.replace(nv.RUNTIME_PREFIX, ".wp_other_runtime.")
        files[new] = json.dumps(fields)
        refs[1]["name"] = new
        refs[1]["sha256"] = sha256(files[new].encode())

    out, src, _ = _sealed_with_manifests(tmp_path, mutate=mutate, write_seal=False)
    reason = seal.seal(out, src)
    assert reason and message in reason and not (out / artifacts.SEAL).exists()


def test_p0_r3_4_all_none_or_wrongly_typed_identity_is_never_equal(tmp_path: Path) -> None:
    out, src, _ = _sealed_with_manifests(tmp_path, write_seal=False)
    path = out / artifacts.SUMMARY
    summary = json.loads(path.read_text())
    summary["runtime_evidence"]["identity"] = dict.fromkeys(
        ("plan_digest", "func_digest", "tool_so_sha256", "sm")
    )
    path.write_text(json.dumps(summary))
    assert seal.seal(out, src)
    summary["runtime_evidence"]["identity"] = {
        "plan_digest": PD, "func_digest": "d" * 64, "tool_so_sha256": TOOL, "sm": True,
    }
    path.write_text(json.dumps(summary))
    assert seal.seal(out, src)


def test_seal_verify_rejects_a_tampered_runtime_ref_even_when_summary_is_unchanged(
    tmp_path: Path,
) -> None:
    out, src, _ = _sealed_with_manifests(tmp_path)
    recorded = json.loads((out / artifacts.SEAL).read_text())
    recorded["runtime_manifests"][0]["gpu_uuid"] = UUID_B
    (out / artifacts.SEAL).write_text(json.dumps(recorded))
    answer = seal.verify(out, src)
    assert answer.required is seal.Status.DIFFERS and answer.code == ExitCode.STOP


# --- P0-5: no structure/occupancy verdict without verified post-instrumentation evidence ----


def test_p0_5_a_run_with_no_verified_evidence_stops_before_the_gates(tmp_path: Path) -> None:
    call = _call(tmp_path)
    call.runtime_env = {nv.RUN_ID_ENV: RUN, nv.PLAN_DIGEST_ENV: PD, nv.TOOL_SHA_ENV: TOOL}
    procs = {"0": SimpleNamespace(result={"pid": PID, "device": {"uuid": UUID}})}
    vendor = SimpleNamespace(runtime_evidence=lambda expect: None)
    refused = _stop(lambda: call._keep_evidence("run3-inst", vendor, tmp_path / "inst", procs))
    assert refused.problems[0].check == Check.ENVIRONMENT
    assert "structure and occupancy" in refused.problems[0].what


@pytest.mark.parametrize("name", ["run2-count", "run6-record"])
def test_p0_n4_records_must_have_the_committed_launch_owner(tmp_path: Path, name: str) -> None:
    call = _call(tmp_path)
    call.runtime_env = {"run": "identity"}
    plan_dir = tmp_path / "inst"
    plan_dir.mkdir()
    expected = pipeline.COUNT_CALLS if name == "run2-count" else pipeline.RECORD_CALL
    evidence = _evidence(
        plan_dir, RUN, clear_seq=expected, committed_clear_seqs=list(range(1, expected + 1))
    )
    token = int(evidence.manifests[0].fields["launch_token"])
    vendor = SimpleNamespace(runtime_evidence=lambda expect: evidence)
    directory = tmp_path / "proc"
    directory.mkdir()
    proc = SimpleNamespace(result={"pid": PID, "device": {"uuid": UUID}}, directory=directory)
    consts = SimpleNamespace(segment_log2=0, n_segments=1, launch=0)

    def write_owner(owner: int) -> None:
        raw = np.zeros(records.buffer_bytes(0, 1), dtype=np.uint8)
        info = raw[-40:].view("<u4")
        info[8], info[9] = owner & 0xFFFFFFFF, owner >> 32
        (directory / pipeline.RECORDS).write_bytes(raw.tobytes())

    write_owner(token)
    call._keep_evidence(name, vendor, plan_dir, {"0": proc}, consts)
    assert call.runtime_evidence[name] is evidence
    for owner in (0, token + 1):
        write_owner(owner)
        refused = _stop(lambda: call._keep_evidence(name, vendor, plan_dir, {"0": proc}, consts))
        assert refused.problems[0].check == Check.STRUCTURE


def test_p0_5_an_injected_copy_without_evidence_cannot_be_read(tmp_path: Path) -> None:
    copy = tmp_path / "inst"
    copy.mkdir()
    (copy / "kernel.sass").write_text(
        "arch = sm_90a\nFunction : _Z4gemmPf\nREG:32 STACK:0 SHARED:0\n"
        "        /*0000*/                   EXIT ;\n",
        encoding="utf-8",
    )
    meta = "#meta\tsm_90a\t_Z4gemmPf\t1\t0\t32\t" + "d" * 64 + "\t" + "e" * 64 + "\t90\n"
    (copy / nv.PLAN_FILE).write_text(meta, encoding="utf-8")
    refused = _stop(lambda: nv.Nvidia().read_binaries([copy / "kernel.sass"]))
    assert refused.problems[0].check == Check.ENVIRONMENT


def test_p0_5_the_instrumented_stl_count_is_the_manifests_not_a_synthetic_one(tmp_path) -> None:
    copy, env = _copy(tmp_path)
    evidence = nv.Nvidia().runtime_evidence(_expect(copy, env))
    (inst,) = nv.Nvidia().read_binaries([copy / "kernel.sass"], evidence=evidence)
    assert inst.instructions["STL"] == 2  # exactly what the injector measured
    assert sum(op.mnemonic == "STL" for op in inst.code) == 2
    assert evidence.resources[0]["stack_instructions"]["stl"] == {"orig": 0, "inst": 2}


def test_p0_5_an_incomplete_manifest_is_refused_not_guessed(tmp_path) -> None:
    copy, env = _copy(tmp_path, write=False)
    fields = _manifest()
    del fields["inst_regs"], fields["inst_binary_observed"]
    name = f"{nv.RUNTIME_PREFIX}{RUN}.{PID}.{UUID}.json"
    (copy / name).write_text(json.dumps(fields), encoding="utf-8")
    refused = _stop(lambda: nv.Nvidia().runtime_evidence(_expect(copy, env)))
    assert "inst_regs" in refused.problems[0].measured["missing"]


def test_p0_r3_3_requested_ordinal_and_every_call_commit_are_mandatory(tmp_path: Path) -> None:
    call = _call(tmp_path)
    call.runtime_env = {"run": "identity"}
    plan_dir = tmp_path / "inst"
    plan_dir.mkdir()
    proc = SimpleNamespace(result={"pid": PID, "device": {"uuid": UUID}})
    consts = SimpleNamespace(launch=0)
    cases = ({}, {"launch_ordinal": 2}, {"clear_seq": 2},
             {"committed_clear_seqs": [1, 2]}, {"committed_clear_seqs": [1, 2, 2]})
    for over in cases:
        fields = {"clear_seq": 3, "committed_clear_seqs": [1, 2, 3]} | over
        evidence = _evidence(plan_dir, RUN, **fields)
        vendor = SimpleNamespace(runtime_evidence=lambda expect, ev=evidence: ev)
        bound = lambda v=vendor: call._keep_evidence(  # noqa: E731
            "run3-inst", v, plan_dir, {"0": proc}, consts, 3
        )
        if over:
            _stop(bound)
        else:
            bound()


# --- P0-6: one-to-one device identity and bitwise output equivalence of the hardware pass ---


def _proc(uuid: str, pid: int = PID) -> SimpleNamespace:
    return SimpleNamespace(result={"pid": pid, "device": {"uuid": uuid}})


def test_p0_6_unique_uuids_map_one_to_one_across_the_two_passes() -> None:
    record = {"0": _proc("u0"), "1": _proc("u1")}
    hw = {"a": _proc("u1"), "b": _proc("u0")}
    assert pipeline._decoupled_pairs(record, hw) == {"0": "b", "1": "a"}


@pytest.mark.parametrize(
    ("record", "hw"),
    [
        ({"0": _proc("u0"), "1": _proc("u0")}, {"a": _proc("u0")}),  # duplicate on record side
        ({"0": _proc("u0")}, {"a": _proc("u0"), "b": _proc("u0")}),  # duplicate on hardware side
        ({"0": _proc("")}, {"a": _proc("")}),  # missing on both sides
        ({"0": _proc("u0")}, {"a": _proc("u9")}),  # disjoint device sets
    ],
    ids=["dup-record", "dup-hw", "missing-uuid", "device-set-mismatch"],
)
def test_p0_6_a_duplicate_missing_or_disjoint_uuid_is_refused(record: dict, hw: dict) -> None:
    refused = _stop(lambda: pipeline._decoupled_pairs(record, hw))
    assert refused.problems[0].check == Check.ENVIRONMENT


def test_p0_6_the_collector_mapping_is_also_strictly_one_to_one() -> None:
    timelines = {"0": object(), "1": object()}
    procs = {"0": _proc("u0"), "1": _proc("u1")}
    hw = SimpleNamespace(uuids={3: "u0", 7: "u1"})
    assert pipeline._decoupled_indices(procs, timelines, hw) == {"0": 3, "1": 7}
    dup = SimpleNamespace(uuids={3: "u0", 7: "u0"})
    _stop(lambda: pipeline._decoupled_indices(procs, timelines, dup))
    missing = SimpleNamespace(uuids={3: "u0"})
    _stop(lambda: pipeline._decoupled_indices(procs, timelines, missing))
    stray = SimpleNamespace(uuids={3: "u0", 7: "u1", 9: "u9"}, samples={9: [1]})
    _stop(lambda: pipeline._decoupled_indices(procs, timelines, stray))
    sampled = SimpleNamespace(uuids={3: "u0", 7: "u1"}, samples={3: [1], 7: [1]})
    assert pipeline._decoupled_indices(procs, timelines, sampled) == {"0": 3, "1": 7}
    partial = SimpleNamespace(uuids={3: "u0", 7: "u1"}, samples={3: [1]})
    _stop(lambda: pipeline._decoupled_indices(procs, timelines, partial))


def _out_proc(base: Path, uuid: str, outputs: dict[int, bytes]) -> SimpleNamespace:
    d = base / uuid
    d.mkdir(parents=True, exist_ok=True)
    meta: dict[str, dict] = {}
    for call, data in outputs.items():
        fn = f"x.{call}.bin"
        (d / fn).write_bytes(data)
        meta[str(call)] = {
            "x": {"file": fn, "dtype": "<f4", "shape": [len(data) // 4], "bytes": len(data)}
        }
    return SimpleNamespace(
        result={"pid": PID, "device": {"uuid": uuid}, "outputs": meta}, directory=d
    )


def _workload(tmp_path: Path, hw4: bytes, hw5: bytes, orig4: bytes, orig5: bytes, rec4: bytes):
    hw = {"a": _out_proc(tmp_path / "hw", "u0", {4: hw4, 5: hw5})}
    orig = {"0": _out_proc(tmp_path / "orig", "u0", {4: orig4, 5: orig5})}
    rec = {"0": _out_proc(tmp_path / "rec", "u0", {4: rec4})}
    return pipeline._workload_problems({"0": "a"}, hw, orig, rec)


def test_p0_6_identical_saved_outputs_are_accepted(tmp_path: Path) -> None:
    assert _workload(tmp_path, b"aaaa", b"bbbb", b"aaaa", b"bbbb", b"aaaa") == []


@pytest.mark.parametrize(
    ("hw4", "hw5", "orig4", "orig5", "rec4"),
    [
        (b"zzzz", b"bbbb", b"aaaa", b"bbbb", b"aaaa"),  # differs from run1-orig
        (b"aaaa", b"bbbb", b"aaaa", b"bbbb", b"zzzz"),  # differs from run6-record
        (b"", b"bbbb", b"aaaa", b"bbbb", b"aaaa"),  # missing hardware output
    ],
    ids=["vs-run1-orig", "vs-run6-record", "missing-hw-output"],
)
def test_p0_6_a_divergent_or_missing_output_is_refused(
    tmp_path: Path, hw4: bytes, hw5: bytes, orig4: bytes, orig5: bytes, rec4: bytes
) -> None:
    problems = _workload(tmp_path, hw4, hw5, orig4, orig5, rec4)
    assert problems and all(p.who == "user" for p in problems)
    assert pipeline._code(problems) == ExitCode.STOP


def _geometry(grid, block, shared: int) -> np.ndarray:
    table = np.zeros(1, nv.GEOMETRY)
    table[0] = (PID, 0, 100, *grid, *block, shared)
    return table


def test_p0_6_launch_geometry_is_read_for_the_exact_launch() -> None:
    data = SimpleNamespace(launch_geometry=_geometry((1, 2, 3), (64, 1, 1), 128))
    assert pipeline._launch_geometry(data, PID, (0, 100)) == ((1, 2, 3), (64, 1, 1), 128)
    assert pipeline._launch_geometry(data, PID, (0, 999)) is None  # no such exact launch
    assert pipeline._launch_geometry(SimpleNamespace(launch_geometry=None), PID, (0, 100)) is None


def _identity(monkeypatch, geo, n_hw=1, n_rec=1):
    # Both passes must expose the selected launch's geometry and ordinal.
    monkeypatch.setattr(
        pipeline.capture, "profiled_windows",
        lambda data, m, pid: [(0, 100)] * (n_hw if data.launch_geometry is not None else n_rec),
    )
    tl = SimpleNamespace(grid=(1, 1, 1), block=(64, 1, 1), dynamic_shared=0)
    hw_run = ({"0": _proc("u0")}, SimpleNamespace(launch_geometry=geo))
    rec_run = ({"0": _proc("u0")}, SimpleNamespace(launch_geometry=geo))
    return pipeline._decoupled_identity(rec_run, hw_run, {"0": tl}, {"0": (0, 100)}, MANGLED)


def test_p0_6_same_symbol_ordinal_and_shape_is_accepted(monkeypatch) -> None:
    assert _identity(monkeypatch, _geometry((1, 1, 1), (64, 1, 1), 0)) == []


def test_p0_6_a_different_launch_shape_or_ordinal_is_refused(monkeypatch) -> None:
    bad_shape = _identity(monkeypatch, _geometry((1, 1, 1), (32, 1, 1), 0))
    assert bad_shape and bad_shape[0].who == "user"
    bad_ordinal = _identity(monkeypatch, _geometry((1, 1, 1), (64, 1, 1), 0), n_hw=2, n_rec=1)
    assert bad_ordinal and bad_ordinal[0].who == "user"
    zero = _identity(monkeypatch, _geometry((1, 1, 1), (64, 1, 1), 0), n_hw=0, n_rec=0)
    assert zero and zero[0].who == "user"


def test_p0_6_equal_launch_counts_do_not_hide_a_different_ordinal(monkeypatch) -> None:
    wins = [(0, 100), (100, 200)]
    monkeypatch.setattr(
        pipeline.capture, "profiled_windows", lambda data, m, pid: data.windows
    )
    rec_geo = np.zeros(2, nv.GEOMETRY)
    hw_geo = np.zeros(2, nv.GEOMETRY)
    for table in (rec_geo, hw_geo):
        table["pid"] = PID
        table["start"], table["end"] = [0, 100], [100, 200]
        table["grid_x"], table["block_x"] = 1, 64
        table["grid_y"], table["grid_z"] = 1, 1
        table["block_y"], table["block_z"] = 1, 1
    rec_geo[1]["grid_x"], hw_geo[0]["grid_x"] = 2, 2
    rec = SimpleNamespace(launch_geometry=rec_geo, windows=wins)
    hw = SimpleNamespace(launch_geometry=hw_geo, windows=wins)
    tl = SimpleNamespace(grid=(1, 1, 1), block=(64, 1, 1), dynamic_shared=0)
    problems = pipeline._decoupled_identity(
        ({"0": _proc("u0")}, rec), ({"0": _proc("u0")}, hw),
        {"0": tl}, {"0": (100, 200)}, MANGLED,
    )
    assert problems and problems[0].measured["same_ordinal"] is False

    rec_geo[1]["grid_x"], hw_geo[0]["grid_x"] = 1, 1
    runs = (({"0": _proc("u0")}, rec), ({"0": _proc("u0")}, hw))
    same = pipeline._decoupled_identity(
        *runs, {"0": tl}, {"0": wins[1]}, MANGLED, rec_windows={"0": wins[1]},
    )
    assert same == []
    different = pipeline._decoupled_identity(
        *runs, {"0": tl}, {"0": wins[1]}, MANGLED, rec_windows={"0": wins[0]},
    )
    assert different and different[0].measured["same_ordinal"] is False


def test_p0_6_a_present_recording_geometry_table_may_not_fall_back_to_none(monkeypatch) -> None:
    monkeypatch.setattr(pipeline.capture, "profiled_windows", lambda *a: [(0, 100)])
    rec = SimpleNamespace(launch_geometry=np.zeros(0, nv.GEOMETRY))
    hw = SimpleNamespace(launch_geometry=_geometry((1, 1, 1), (64, 1, 1), 0))
    tl = SimpleNamespace(grid=(1, 1, 1), block=(64, 1, 1), dynamic_shared=0)
    problems = pipeline._decoupled_identity(
        ({"0": _proc("u0")}, rec), ({"0": _proc("u0")}, hw),
        {"0": tl}, {"0": (0, 100)}, MANGLED, rec_windows={"0": (0, 100)},
    )
    assert problems and problems[0].measured["same_ordinal"] is True


def test_p0_6_an_untraced_recording_requires_its_observed_launch_and_ordinal(monkeypatch) -> None:
    monkeypatch.setattr(
        pipeline.capture, "profiled_windows", lambda data, m, pid: data.windows
    )
    hw = SimpleNamespace(
        launch_geometry=_geometry((1, 1, 1), (64, 1, 1), 0), windows=[(0, 100)]
    )
    tl = SimpleNamespace(grid=(1, 1, 1), block=(64, 1, 1), dynamic_shared=0)
    args = (({"0": _proc("u0")}, None), ({"0": _proc("u0")}, hw),
            {"0": tl}, {"0": (0, 100)}, MANGLED)
    observed = {"0": (1, 1)}
    assert pipeline._decoupled_identity(
        *args, rec_windows={}, recorded_launches=observed
    ) == []
    hw.windows.append((100, 200))
    problems = pipeline._decoupled_identity(*args, rec_windows={}, recorded_launches=observed)
    assert problems and problems[0].measured["launches"] == {"record": 1, "hardware": 2}
    problems = pipeline._decoupled_identity(*args, rec_windows={}, recorded_launches=None)
    assert problems and problems[0].measured["launches"]["record"] == 0
    assert problems[0].measured["same_ordinal"] is False


def test_p0_6_untraced_multiple_launches_use_the_real_one_based_ordinal(monkeypatch) -> None:
    monkeypatch.setattr(pipeline.capture, "profiled_windows", lambda data, m, pid: data.windows)
    geo = np.repeat(_geometry((1, 1, 1), (64, 1, 1), 0), 2)
    geo["start"], geo["end"] = [0, 100], [100, 200]
    hw = SimpleNamespace(launch_geometry=geo, windows=[(0, 100), (100, 200)])
    tl = SimpleNamespace(grid=(1, 1, 1), block=(64, 1, 1), dynamic_shared=0)
    args = (({"0": _proc("u0")}, None), ({"0": _proc("u0")}, hw),
            {"0": tl}, {"0": (100, 200)}, MANGLED)
    assert pipeline._decoupled_identity(
        *args, rec_windows={}, recorded_launches={"0": (2, 2)}
    ) == []
    for observed in ({"0": (2, 1)}, {"0": (1, 1)}, {"0": (2, 3)}):
        problems = pipeline._decoupled_identity(
            *args, rec_windows={}, recorded_launches=observed
        )
        assert problems and problems[0].measured["same_ordinal"] is False


def test_p0_6_decoupled_hardware_reads_launch_observations_from_records_and_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    call = _call(tmp_path)
    rec = _proc("u0")
    rec.directory = tmp_path / "rec"
    rec.directory.mkdir()
    final = SimpleNamespace(segment_log2=3, n_segments=2)
    raw = np.zeros(records.buffer_bytes(3, 2), dtype=np.uint8)
    raw[:2 * 16 << 3].view("<u4").reshape(2, -1)[:, 2] = (2, 1)
    (rec.directory / pipeline.RECORDS).write_bytes(raw.tobytes())
    manifest = VerifiedManifest("m", "sha256:" + "0" * 64, PID, "u0", {"launch_ordinal": 2})
    call.runtime_evidence["run6-record"] = RuntimeEvidence(tmp_path, (manifest,))
    hw_run = ({"a": _proc("u0")}, SimpleNamespace())
    monkeypatch.setattr(call, "_run", lambda *a, **k: hw_run)
    monkeypatch.setattr(pipeline, "vendor_of", lambda _: SimpleNamespace(runonce_backend=None))
    monkeypatch.setattr(pipeline, "_resolve_recorded_windows", lambda *a, **k: {"0": (100, 200)})
    monkeypatch.setattr(pipeline, "_workload_problems", lambda *a: [])
    monkeypatch.setattr(call, "_hardware", lambda *a, **k: {})
    monkeypatch.setattr(call, "_power", lambda *a, **k: ({}, {}, None))
    seen = {}

    def identity(*args, **kwargs):
        seen.update(kwargs["recorded_launches"])
        return []

    monkeypatch.setattr(pipeline, "_decoupled_identity", identity)
    call._decoupled_hardware(
        None, None, None, ({"0": _proc("u0")}, None), ({"0": rec}, None), final,
        {"0": object()}, MANGLED, None, traced=False, marked_calls=1,
        recorded_offset=None, mode=HardwareMode.OFF, recorded_windows={},
    )
    assert seen == {"0": (2, 2)}


# --- P1-1: decoupled alignment keeps the joint tolerance, never "ok", never stretches -------


def _timeline(end: int):
    records = [(100, A, 0), (500, A_, 0)]
    seg = {0: {"t0": 1000, "c0": 0, "rate": 1.0, "records": records, "end": end}}
    return decode.timeline_of(make(seg, 1), 1, PLAN)


def _samples(times) -> np.ndarray:
    s = np.zeros(len(times), HW)
    s["time"] = times
    s["tensor_active_pct"] = 70.0
    s["sm_active_pct"] = 90.0
    return s


def test_p1_1_within_the_joint_tolerance_a_decoupled_pass_is_low_and_not_one_execution() -> None:
    tl = _timeline(122_000)
    samples = _samples(np.arange(13) * 10_000)
    aligned, block = decode.align_hardware(tl, (0, 120_000), samples, "hw", decoupled=True)
    assert aligned is not None and block["available"] is True
    assert block["decoupled"] is True and block["same_execution"] is False
    assert block["alignment_confidence"] == "low"
    assert block["alignment_error_pct"] == 1.667
    # Even a <=1% match is never "ok" for a separate execution.
    _, exact = decode.align_hardware(tl, (0, 122_000), samples, "hw", decoupled=True)
    assert exact["alignment_confidence"] == "low" and exact["same_execution"] is False


def test_p1_1_beyond_the_joint_tolerance_a_decoupled_pass_is_rejected() -> None:
    # Long kernel: 2% mismatch is 40 us, past the 15 us absolute slack.
    tl_long = decode.timeline_of(
        make({0: {"t0": 1000, "c0": 0, "rate": 1.0, "records": [], "end": 2_040_000}}, 1), 1, PLAN
    )
    aligned, block = decode.align_hardware(
        tl_long, (0, 2_000_000), _samples(np.arange(5) * 10_000), "hw", decoupled=True
    )
    assert aligned is None and block["alignment_confidence"] == "rejected"
    # Relative error above the 3% cap is rejected even when the absolute error is tiny.
    tl_tiny = _timeline(52_000)
    aligned3, block3 = decode.align_hardware(
        tl_tiny, (0, 50_000), _samples(np.arange(13) * 10_000), "hw", decoupled=True
    )
    assert aligned3 is None and block3["alignment_confidence"] == "rejected"


def test_p1_1_an_empty_intersection_is_never_widened_to_make_a_curve_appear() -> None:
    # Recorded span 120 us is shorter than the 122 us collector window; the only sample sits
    # in (120 us, 122 us], outside the intersection. The coupled path widens to the software
    # span to find it; a decoupled pass must not widen an empty intersection.
    tl = _timeline(120_000)
    samples = _samples([121_000])
    coupled, _ = decode.align_hardware(tl, (0, 122_000), samples, "hw")
    decoupled, blk_d = decode.align_hardware(tl, (0, 122_000), samples, "hw", decoupled=True)
    assert coupled is not None  # the coupled path falls back to the software span
    assert decoupled is None and blk_d.get("not_collected") is True
    assert blk_d["same_execution"] is False


def test_p1_1_decoupled_power_is_low_and_not_one_execution() -> None:
    from tests.unit.test_power import MIN_REF, SESSION_MONO, SESSION_UNIX, _rows, _timeline_ns

    tl = _timeline_ns(260_000_000)
    rows = _rows([
        (5_000_000, 600.0, 1100.0, 1, 1), (30_000_000, 900.0, 1100.0, 1, 1),
        (50_000_000, 900.0, 1100.0, 1, 1), (90_000_000, 900.0, 1100.0, 1, 1),
        (130_000_000, 1100.0, 1100.0, 1, 1),
    ])
    aligned, block = decode.align_power(
        tl, (0, 260_000_000), rows, source="NVML instant", interval_s=0.02,
        session_start_mono_ns=SESSION_MONO, session_start_unix_ns=SESSION_UNIX,
        min_refresh_ns=MIN_REF, decoupled=True,
    )
    assert aligned is not None and block["available"] is True
    assert block["decoupled"] is True and block["same_execution"] is False
    assert block["alignment_confidence"] == "low"


def test_p1_1_decoupled_power_never_buys_a_curve_on_the_relative_tolerance_alone() -> None:
    """Audit P1-1: `error <= lim_pct or (decoupled and joint)` let a separate pass inside the
    relative tolerance bypass the absolute one. A 10 s kernel 0.9% off is 90 ms: rejected."""
    from tests.unit.test_power import MIN_REF, SESSION_MONO, SESSION_UNIX, _rows, _timeline_ns

    tl = _timeline_ns(10_000_000_000)
    rows = _rows([
        (-10_000_000, 500.0, 1100.0, 1, 1),
        (5_000_000, 600.0, 1100.0, 1, 1), (30_000_000, 900.0, 1100.0, 1, 1),
        (50_000_000, 900.0, 1100.0, 1, 1), (90_000_000, 900.0, 1100.0, 1, 1),
        (130_000_000, 1100.0, 1100.0, 1, 1),
    ])
    kw = dict(source="NVML instant", interval_s=0.02, session_start_mono_ns=SESSION_MONO,
              session_start_unix_ns=SESSION_UNIX, min_refresh_ns=MIN_REF)
    # 0.908% is inside the 1% relative limit, but 90 ms is far past the 48.75 ms absolute one.
    aligned, block = decode.align_power(tl, (0, 9_910_000_000), rows, decoupled=True, **kw)
    assert aligned is None and block["alignment_confidence"] == "rejected"
    assert "joint tolerance" in block["why"]
    assert "trace" not in block["run_power_w"]
    coupled, coupled_block = decode.align_power(tl, (0, 9_910_000_000), rows, **kw)
    assert coupled is not None and coupled_block["alignment_confidence"] == "ok"
    assert "trace" in coupled_block["run_power_w"]


# --- P0-N3: the gates and the seal consume the FINAL run 6 evidence -------------------------


def test_p0_n9_non_sass_low_frequency_retry_succeeds_without_keyerror(
    call, given_board_power, monkeypatch,
) -> None:
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture, "available",
        lambda platform, mode: (mode == HardwareMode.DIRECT, "hardware ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run
    seen_runs: list[str] = []

    def fake_runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        seen_runs.append(out_dir.name)
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name in ("run6-record", "run6-record-lowfreq"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def fake_read(platform, out_dir, sudo_cleanup=False):
        (proc_dir,) = out_dir.glob("process-*")
        pid = json.loads((proc_dir / "result.json").read_text())["pid"]
        low = out_dir.name == "run6-record-lowfreq"
        return pipeline_fixtures._make_hw_capture(
            [(pid, "u0")], 20000 if low else 200000, in_window=low,
        )

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.capture, "read", fake_read)
    result = pipeline.profile(source, inputs, HardwareMode.DIRECT, out)
    assert result.code == ExitCode.PASS, result.error
    assert [n for n in seen_runs if n.startswith("run6-")] == [
        "run6-record", "run6-record-lowfreq",
    ]


def test_p0_n3_the_retry_rebuilds_instances_before_decoding_and_sealing() -> None:
    """Audit P0-N3: the low-frequency retry rebinds the manifest; the instances must be
    rebuilt from it AFTER the bind and BEFORE the decode that feeds structure/occupancy."""
    src = Path(pipeline.__file__).read_text(encoding="utf-8")
    retry = src.split('"run6-record-lowfreq"', 1)[1].split("missing = ")[0]
    bind = retry.index("_bind_runtime_evidence()")
    rebuild = retry.index('self.runtime_evidence["run6-record"]')
    decode_at = retry.index("_decode_recording_run(")
    assert bind < rebuild < decode_at
    assert "found[1] = vendor.read_binaries(files, evidence=" in retry
    assert "kernel = checks.compiled_kernel(found[0], found[1]" in retry
    assert "_observed_mangled(run6[1]) if run6[1] is not None else observed_inst" in retry
    assert "_observed_mangled(run6[1]) or observed_inst" not in retry


def test_p0_n3_two_manifests_of_one_identity_are_different_instrumented_kernels(
    tmp_path: Path,
) -> None:
    """The four-field identity cannot tell two post-instrumentation builds apart: only
    rebuilding the instance from the final manifest makes the gates see the final code."""
    copy, env = _copy(tmp_path)
    first = nv.Nvidia().runtime_evidence(_expect(copy, env))
    (before,) = nv.Nvidia().read_binaries([copy / "kernel.sass"], evidence=first)
    name = f"{nv.RUNTIME_PREFIX}{RUN}.{PID}.{UUID}.json"
    (copy / name).write_text(json.dumps(_manifest(inst_regs=48)), encoding="utf-8")
    final = nv.Nvidia().runtime_evidence(_expect(copy, env))
    (after,) = nv.Nvidia().read_binaries([copy / "kernel.sass"], evidence=final)
    assert first.identity == final.identity
    assert (before.registers, after.registers) == (40, 48)


def test_p0_n3_a_retry_with_different_recorded_code_stops_the_call(tmp_path: Path) -> None:
    refused = _stop(lambda: _bind_all(tmp_path, stale={"run6-record": {"inst_regs": 64}}))
    assert refused.problems[0].check == Check.STRUCTURE
    assert refused.problems[0].measured["disagreeing"] == {"run6-record": ["instrumented_code"]}


# --- P0-4: cross-run device set, installed sites and recorded code --------------------------


def test_p0_4_evidence_diff_covers_devices_sites_and_recorded_code(tmp_path: Path) -> None:
    plan_dir = tmp_path / "inst"
    plan_dir.mkdir()
    recorded = ("run3-inst", "run4-inst", "run6-record")
    runs = {r: _evidence(plan_dir, r) for r in ("run2-count", *recorded)}
    assert evidence_diff(runs, recorded) == {}
    # A counting pass installs different code by design: it is not held to the code check.
    runs["run2-count"] = _evidence(plan_dir, "run2-count", inst_regs=99, inst_instrs=99)
    assert evidence_diff(runs, recorded) == {}
    runs["run4-inst"] = _evidence(plan_dir, "run4-inst", inst_shared=1024)
    assert evidence_diff(runs, recorded) == {"run4-inst": ["instrumented_code"]}
    changed_mnemonics = list(_manifest()["inst_mnemonics"])
    changed_mnemonics[0], changed_mnemonics[1] = changed_mnemonics[1], changed_mnemonics[0]
    for over in ({"inst_func_digest": "f" * 64}, {"inst_mnemonics": changed_mnemonics}):
        runs["run4-inst"] = _evidence(plan_dir, "run4-inst", **over)
        assert evidence_diff(runs, recorded) == {"run4-inst": ["instrumented_code"]}
    runs["run4-inst"] = _evidence(plan_dir, "run4-inst", installed_sites=[])
    assert evidence_diff(runs, recorded) == {"run4-inst": ["installed_sites"]}
    fields = _manifest(run_id="run4-inst", gpu_uuid=UUID_B)
    runs["run4-inst"] = RuntimeEvidence(
        plan_dir, (VerifiedManifest("m", "sha256:" + "0" * 64, PID, UUID_B, fields),))
    assert evidence_diff(runs, recorded) == {"run4-inst": ["devices"]}
    one = _evidence(plan_dir, "run4-inst").manifests[0]
    runs["run4-inst"] = RuntimeEvidence(plan_dir, (one, one))
    assert evidence_diff(runs, recorded) == {"run4-inst": ["duplicate_device"]}


def test_p0_4_a_cross_run_site_disagreement_stops_the_call(tmp_path: Path) -> None:
    refused = _stop(lambda: _bind_all(tmp_path, stale={"run3-inst": {"installed_sites": []}}))
    assert refused.problems[0].measured["disagreeing"] == {"run3-inst": ["installed_sites"]}


# --- P0-6: run 1, run 6-record and run 6-hw share one device UUID set -----------------------


def test_p0_6_run1_must_cover_the_same_device_uuid_set() -> None:
    record = {"0": _proc("u0"), "1": _proc("u1")}
    hw = {"a": _proc("u1"), "b": _proc("u0")}
    assert pipeline._decoupled_pairs(record, hw, {"0": _proc("u0"), "1": _proc("u1")}) == {
        "0": "b", "1": "a"}
    # Run 1 on a different device set: the hardware pass cannot stand for its outputs.
    refused = _stop(lambda: pipeline._decoupled_pairs(record, hw, {"0": _proc("u9")}))
    assert refused.problems[0].check == Check.ENVIRONMENT
    assert "run1-orig" in refused.problems[0].measured


def test_p0_6_outputs_are_matched_by_uuid_not_by_the_reference_runs_label(tmp_path: Path) -> None:
    """Run 1 labelled its devices in another order: the recorded device's UUID, not the
    label, decides which run 1 output the hardware pass must reproduce."""
    hw = {"a": _out_proc(tmp_path / "hw", "u0", {4: b"aaaa", 5: b"bbbb"})}
    orig = {"7": _out_proc(tmp_path / "orig", "u0", {4: b"aaaa", 5: b"bbbb"})}
    rec = {"0": _out_proc(tmp_path / "rec", "u0", {4: b"aaaa"})}
    assert pipeline._workload_problems({"0": "a"}, hw, orig, rec) == []
    wrong = {"7": _out_proc(tmp_path / "wrong", "u0", {4: b"zzzz", 5: b"bbbb"})}
    problems = pipeline._workload_problems({"0": "a"}, hw, wrong, rec)
    assert problems and problems[0].measured["reference"] == "run1-orig"


# --- P0-N1: the recorder's OWN serialization, compiled, fed to the validator ----------------


def _cxx() -> str | None:
    for name in ("g++", "c++", "clang++"):
        if path := shutil.which(name):
            return path
    return None


def test_p0_n1_the_compiled_producer_emits_json_the_validator_accepts(tmp_path: Path) -> None:
    """Audit P0-N1: compile the recorder's own site-serialization expression and feed its
    real output to the Python validator. `std::to_string(0/1)` is refused; true/false passes."""
    cxx = _cxx()
    if cxx is None:
        pytest.skip("no C++ compiler available to build the producer harness")
    source = (Path(runonce.__file__).parent / "backends/runtimes/cuda/wp_nvbit_tool.cu").read_text()
    line = next(ln.strip() for ln in source.splitlines() if "sites.push_back(" in ln)
    harness = (
        "#include <cstdint>\n#include <iostream>\n#include <string>\n#include <vector>\n"
        "struct SiteRule { std::string func; uint32_t pc; int after; uint32_t tag;\n"
        "                   int guarded; };\n"
        "int main() {\n"
        '  std::vector<SiteRule> rules = {{"k", 0x10, 0, 1, 0}, {"k", 0x30, 1, 0x80000002, 0},\n'
        '                                 {"k", 0x40, 0, 3, 1}};\n'
        "  std::vector<std::string> sites;\n"
        f"  for (const auto& r : rules) {{ {line} }}\n"
        '  std::cout << "[";\n'
        '  for (size_t i = 0; i < sites.size(); ++i) {\n'
        '    if (i) std::cout << ","; std::cout << sites[i]; }\n'
        '  std::cout << "]\\n"; return 0;\n}\n'
    )
    cpp, exe = tmp_path / "producer.cpp", tmp_path / "producer"
    cpp.write_text(harness, encoding="utf-8")
    built = subprocess.run([cxx, "-O1", "-o", str(exe), str(cpp)], capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    done = subprocess.run([str(exe)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    sites = json.loads(done.stdout)
    assert sites[2]["guarded"] is True and sites[1]["after"] is True
    assert all(isinstance(s["after"], bool) and isinstance(s["guarded"], bool) for s in sites)
    copy, env = _copy(tmp_path / "inst")
    name = f"{nv.RUNTIME_PREFIX}{RUN}.{PID}.{UUID}.json"
    (copy / name).write_text(json.dumps(_manifest(installed_sites=sites[:2])), encoding="utf-8")
    assert nv.Nvidia().runtime_evidence(_expect(copy, env)) is not None
    raw = (copy / name).read_text()
    (copy / name).write_text(
        raw.replace('"after": false', '"after": 0').replace('"after": true', '"after": 1')
        .replace('"guarded": false', '"guarded": 0'), encoding="utf-8")
    with pytest.raises(Rejected) as exc:
        nv.Nvidia().runtime_evidence(_expect(copy, env))
    assert exc.value.problems[0].check == Check.STRUCTURE


def test_p0_3_the_two_canonicalizers_share_one_normalization() -> None:
    """Audit P0-3: the device-side canon_text() and the frontend's canonical_text() must
    normalize identically, or the digest the host verifies is not the one the device hashes."""
    from weaveprof.engine.frontends.sass_binary import _cfg

    source = (Path(runonce.__file__).parent / "backends/runtimes/cuda/wp_nvbit_tool.cu").read_text()
    cpp = source.split("std::string canon_text(")[1].split("\nstd::string digest_of")[0]
    assert 'std::regex(",\\\\s+"), ","' in cpp
    assert 'std::regex("0[xX]0*([0-9a-fA-F]+)"), "0x$1"' in cpp
    assert "c == '{' || c == '}' || c == ';'" in cpp
    for body, want in (
        ("@P1  BRA 0x0050 ;", "BRA 0x50"),
        ("{ MOV R1,  c[0x0][0x28] ; }", "MOV R1,c[0x0][0x28]"),
        ("IMAD.WIDE R8, R8, R9", "IMAD.WIDE R8,R8,R9"),
        ("EXIT ;", "EXIT"),
    ):
        assert _cfg.canonical_text(body) == want


# --- P0-7: a region open at the function's fall-off end is refused, not dropped -------------


def test_p0_7_a_region_open_at_the_last_instruction_is_refused(tmp_path: Path) -> None:
    """Audit P0-7: the peeled loop's last instruction is an ordinary IMAD with no
    fall-through. A region still open there leaves the function: open_at_exit, not a
    silently dropped path misdiagnosed as an unreachable end."""
    from weaveprof.engine.formats import probe as probe_format
    from weaveprof.engine.frontends.sass_binary import SassBinary

    sass = (
        "arch = sm_90a\nFunction : _Z1kPf\n"
        "        /*0000*/                   IMAD R1, R2, R3, R4 ;\n"
        "        /*0010*/                   BRA 0x0040 ;\n"
        "        /*0020*/                   STG.E [R8], R5 ;\n"
        "        /*0030*/                   EXIT ;\n"
        "        /*0040*/                   FFMA R5, R5, R6, R7 ;\n"
        "        /*0050*/              @P1  BRA 0x0020 ;\n"
        "        /*0060*/                   IMAD R9, R9, R10, R11 ;\n"
    )
    src, inp = tmp_path / "src", tmp_path / "inp"
    src.mkdir()
    inp.mkdir()
    (src / "kernel.sass").write_text(sass, encoding="utf-8")
    digest = hashlib.sha256(sass.encode("utf-8")).hexdigest()
    (inp / "probe.json").write_text(json.dumps({
        "sources": {"kernel.sass": f"sha256:{digest}"}, "kernel": "k",
        "regions": [{"name": "r", "file": "kernel.sass", "lines": [7, 5],
                     "execution_order": True}],
    }), encoding="utf-8")
    with pytest.raises(Rejected) as exc:
        SassBinary().plan(probe_format.load(inp, src), src)
    assert any(p.measured.get("exit_line") == 9 for p in exc.value.problems)
    assert not any("unreachable_end" in p.measured for p in exc.value.problems)
