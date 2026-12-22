"""Verified runtime evidence: per-run per-device manifests, and real post-instrumentation code.

Every case here is a counterexample the audit named: a manifest left by another run, process
or device, a manifest missing the fields that prove what was installed, and a local-memory
byte delta that must never become an instruction count.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from weaveprof import runonce
from weaveprof.backends.base import RuntimeExpectation
from weaveprof.backends.nvidia import backend as nv
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.records import TAG_CLOSE, TAG_END, TAG_OPEN
from weaveprof.engine.formats.vocab import Check
from weaveprof.engine.frontends.sass_binary import _nvbit

FUNC, PID, UUID, RUN = "_Z4gemmPf", 4242, "a" * 32, "run0001"
UUID_B, TOOL = "b" * 32, "sha256:" + "c" * 64
FD = "d" * 64
SASS = """\
Fatbin elf code:
================
arch = sm_90a
code for sm_90
Function _Z4gemmPf:
REG:32 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:368
\t\tFunction : _Z4gemmPf
        /*0000*/                   MOV R1, c[0x0][0x28] ;
        /*0010*/                   FFMA R2, R2, R3, R4 ;
        /*0020*/              @P1  BRA 0x0010 ;
        /*0030*/                   STG.E [R4], R2 ;
        /*0040*/                   EXIT ;
"""
ROWS = f"{FUNC}\t10\t0\t1\t0\n{FUNC}\t30\t1\t{2 | TAG_END:x}\t0\n"
META = f"#meta\tsm_90a\t{FUNC}\t5\t0\t40\t{FD}\t90\n"
PD = hashlib.sha256((META + ROWS).encode()).hexdigest()
INST_MNEMONICS = ["MOV", "STL", "STL", "FFMA", "BRA", "LDL", "STG", "EXIT"]


def _manifest(**over: object) -> dict:
    fields = {
        "run_id": RUN, "pid": PID, "gpu_uuid": UUID, "sm": 90, "function": FUNC,
        "plan_digest": PD, "func_digest": FD, "inst_func_digest": "e" * 64,
        "tool_so_sha256": TOOL, "launch_committed": True, "launch_ordinal": 1,
        "launch_token": 0x12345, "clear_seq": 1, "committed_clear_seqs": [1],
        "inserted_open": 1, "inserted_close": 1,
        "orig_instrs": 5, "inst_instrs": 8, "first_pc": 0, "last_pc": 0x40,
        "orig_regs": 32, "inst_regs": 40, "orig_shared": 0, "inst_shared": 0,
        "orig_local": 0, "inst_local": 8, "local_bytes_delta": 8,
        "orig_stl": 0, "inst_stl": 2, "orig_ldl": 0, "inst_ldl": 1,
        "inst_binary_observed": True,
        "orig_counts": {"MOV": 1, "FFMA": 1, "BRA": 1, "STG": 1, "EXIT": 1},
        "inst_counts": {"MOV": 1, "FFMA": 1, "BRA": 1, "STG": 1, "EXIT": 1, "STL": 2, "LDL": 1},
        "inst_mnemonics": list(INST_MNEMONICS), "inst_loop_spans": [[3, 4]],
        "installed_sites": [
            {"pc": 0x10, "after": False, "tag": 1, "guarded": False},
            {"pc": 0x30, "after": True, "tag": 2 | TAG_END, "guarded": False},
        ],
        "installed_tags": [TAG_OPEN, TAG_CLOSE, 1, 2 | TAG_END],
    }
    fields.update(over)
    return fields


def _copy(tmp_path: Path, *, write: bool = True, **over: object) -> tuple[Path, dict[str, str]]:
    copy = tmp_path / "inst"
    copy.mkdir(parents=True, exist_ok=True)
    (copy / "kernel.sass").write_text(SASS, encoding="utf-8")
    (copy / nv.PLAN_FILE).write_text(META + ROWS, encoding="utf-8")
    if write:
        name = f"{nv.RUNTIME_PREFIX}{RUN}.{PID}.{UUID}.json"
        (copy / name).write_text(json.dumps(_manifest(**over)), encoding="utf-8")
    env = {
        nv.RUN_ID_ENV: RUN, nv.PLAN_DIGEST_ENV: PD, nv.TOOL_SHA_ENV: TOOL,
        nv.FUNC_DIGEST_ENV: FD, nv.EXPECTED_SM_ENV: "90",
    }
    return copy, env


def _expect(copy: Path, env: dict[str, str], *targets: tuple[int, str]) -> RuntimeExpectation:
    return RuntimeExpectation(copy, env, targets or ((PID, UUID),))


def _refused(call, chk: Check = Check.ENVIRONMENT) -> Rejected:
    with pytest.raises(Rejected) as exc:
        call()
    assert exc.value.problems and all(p.who == "user" for p in exc.value.problems)
    assert exc.value.problems[0].check == chk
    return exc.value


def test_the_injector_contract_is_spelled_the_same_in_every_place() -> None:
    assert (nv.RUN_ID_ENV, nv.PLAN_DIGEST_ENV, nv.TOOL_SHA_ENV) == (
        _nvbit.RUN_ID_ENV, _nvbit.PLAN_DIGEST_ENV, _nvbit.TOOL_SHA_ENV
    )
    assert (nv.FUNC_DIGEST_ENV, nv.EXPECTED_SM_ENV) == (
        _nvbit.FUNC_DIGEST_ENV, _nvbit.EXPECTED_SM_ENV
    )
    assert nv.PLAN_FILE == _nvbit.PLAN_FILE
    assert nv.RUNTIME_PREFIX == _nvbit._RUNTIME_PREFIX + "."
    assert (runonce.RUN_ID_ENV, runonce.ALLOC_ENV) == (_nvbit.RUN_ID_ENV, _nvbit.ALLOC_ENV)
    source = (Path(runonce.__file__).parent / "backends/runtimes/cuda/wp_nvbit_tool.cu").read_text()
    for name in (nv.RUN_ID_ENV, nv.PLAN_DIGEST_ENV, nv.TOOL_SHA_ENV):
        assert name in source
    # The real instruction sequence and its loop spans are emitted, not inferred host-side.
    assert "inst_mnemonics" in source and "mnemonics_json(post)" in source
    assert "inst_loop_spans" in source and "loops_json(post)" in source


def test_p0_4_the_loader_reads_only_this_runs_process_and_device(tmp_path: Path) -> None:
    copy, env = _copy(tmp_path)
    evidence = nv.Nvidia().runtime_evidence(_expect(copy, env))
    assert evidence is not None and evidence.plan_dir == copy
    assert evidence.identity == (PD, FD, TOOL, 90)
    (one,) = evidence.manifests
    raw = (copy / one.name).read_bytes()
    assert one.name == f"{nv.RUNTIME_PREFIX}{RUN}.{PID}.{UUID}.json"
    assert one.sha256 == "sha256:" + hashlib.sha256(raw).hexdigest()
    assert (one.pid, one.gpu_uuid) == (PID, UUID)
    assert one.fields["inst_regs"] == 40

    # A stale manifest of another run, and one of another process, are never read instead.
    stale = copy / f"{nv.RUNTIME_PREFIX}otherrun.{PID}.{UUID}.json"
    stale.write_text(json.dumps(_manifest(run_id="otherrun")), encoding="utf-8")
    foreign = copy / f"{nv.RUNTIME_PREFIX}{RUN}.999.{UUID}.json"
    foreign.write_text(json.dumps(_manifest(pid=999)), encoding="utf-8")
    (copy / f"{nv.RUNTIME_PREFIX}{RUN}.{PID}.{UUID}.json").unlink()
    _refused(lambda: nv.Nvidia().runtime_evidence(_expect(copy, env)))
    assert stale.is_file() and foreign.is_file()

    # Every expected process must submit its own evidence: one device's file is not two.
    copy2, env2 = _copy(tmp_path / "two")
    _refused(lambda: nv.Nvidia().runtime_evidence(_expect(copy2, env2, (PID, UUID), (PID, UUID_B))))
    (copy2 / f"{nv.RUNTIME_PREFIX}{RUN}.{PID}.{UUID_B}.json").write_text(
        json.dumps(_manifest(gpu_uuid=UUID_B, inst_regs=64)), encoding="utf-8"
    )
    both = nv.Nvidia().runtime_evidence(_expect(copy2, env2, (PID, UUID), (PID, UUID_B)))
    assert both is not None and len(both.manifests) == 2
    with pytest.raises(Rejected) as mixed:
        nv.Nvidia().read_binaries([copy2 / "kernel.sass"], evidence=both)
    assert mixed.value.problems[0].check == Check.STRUCTURE


@pytest.mark.parametrize(
    ("over", "chk"),
    [
        ({"pid": 999}, Check.ENVIRONMENT),
        ({"gpu_uuid": UUID_B}, Check.ENVIRONMENT),
        ({"run_id": "otherrun"}, Check.ENVIRONMENT),
        ({"sm": 100}, Check.ENVIRONMENT),
        ({"function": "_Z8othergemmPf"}, Check.ENVIRONMENT),
        ({"plan_digest": "e" * 64}, Check.ENVIRONMENT),
        ({"func_digest": "f" * 64}, Check.ENVIRONMENT),
        ({"tool_so_sha256": "sha256:" + "0" * 64}, Check.ENVIRONMENT),
        ({"inst_binary_observed": 0}, Check.STRUCTURE),
        ({"inst_binary_observed": 1}, Check.STRUCTURE),
        ({"inst_binary_observed": None}, Check.STRUCTURE),
        ({"launch_committed": False}, Check.STRUCTURE),
        ({"launch_committed": 1}, Check.STRUCTURE),
        ({"launch_token": 0}, Check.STRUCTURE),
        ({"launch_ordinal": 0}, Check.STRUCTURE),
        ({"clear_seq": 0, "committed_clear_seqs": [0]}, Check.STRUCTURE),
        ({"committed_clear_seqs": []}, Check.STRUCTURE),
        ({"clear_seq": 2, "committed_clear_seqs": [1, 1]}, Check.STRUCTURE),
        ({"clear_seq": 2, "committed_clear_seqs": [2, 1]}, Check.STRUCTURE),
        ({"committed_clear_seqs": [2]}, Check.STRUCTURE),
        ({"inserted_open": 0}, Check.STRUCTURE),
        ({"inserted_close": 0}, Check.STRUCTURE),
        ({"inst_instrs": 9}, Check.STRUCTURE),
        ({"inst_counts": {"MOV": 1}}, Check.STRUCTURE),
        ({"inst_stl": 5}, Check.STRUCTURE),
        ({"local_bytes_delta": 4}, Check.STRUCTURE),
        ({"inst_loop_spans": [[0, 99]]}, Check.STRUCTURE),
        ({"installed_tags": [1]}, Check.STRUCTURE),
        ({"installed_sites": [{"pc": 0x10}]}, Check.STRUCTURE),
        # Sums and stack counts agree, yet the sequence has two STL and one LDL: a swap.
        ({"inst_counts": {"MOV": 1, "FFMA": 1, "BRA": 1, "STG": 1, "EXIT": 1, "STL": 1, "LDL": 2},
          "inst_stl": 1, "inst_ldl": 2}, Check.STRUCTURE),
    ],
)
def test_p0_4_a_manifest_of_another_identity_or_incomplete_is_refused(
    tmp_path: Path, over: dict, chk: Check
) -> None:
    copy, env = _copy(tmp_path, **over)
    _refused(lambda: nv.Nvidia().runtime_evidence(_expect(copy, env)), chk)


def test_an_unobserved_post_binary_is_accepted_honestly(tmp_path: Path) -> None:
    copy, env = _copy(tmp_path, inst_binary_observed=False)
    evidence = nv.Nvidia().runtime_evidence(_expect(copy, env))
    assert evidence is not None
    assert evidence.manifests[0].fields["inst_binary_observed"] is False
    assert evidence.resources[0]["binary_observed"] is False


def test_p0_4_missing_corrupt_or_symlinked_evidence_never_passes(tmp_path: Path) -> None:
    copy, env = _copy(tmp_path, write=False)
    _refused(lambda: nv.Nvidia().runtime_evidence(_expect(copy, env)))
    name = f"{nv.RUNTIME_PREFIX}{RUN}.{PID}.{UUID}.json"
    (copy / name).write_text("{not json", encoding="utf-8")
    _refused(lambda: nv.Nvidia().runtime_evidence(_expect(copy, env)))
    (copy / name).write_text(json.dumps(_manifest()), encoding="utf-8")
    del_fields = _manifest()
    del del_fields["pid"], del_fields["sm"]
    (copy / name).write_text(json.dumps(del_fields), encoding="utf-8")
    assert "pid" in _refused(lambda: nv.Nvidia().runtime_evidence(_expect(copy, env))) \
        .problems[0].measured["missing"]
    (copy / name).unlink()
    (copy / name).symlink_to(tmp_path / "elsewhere.json")
    _refused(lambda: nv.Nvidia().runtime_evidence(_expect(copy, env)))
    # No run identity, no plan, or no process: nothing to scope evidence by.
    good, good_env = _copy(tmp_path / "good")
    _refused(lambda: nv.Nvidia().runtime_evidence(_expect(good, {})))
    _refused(lambda: nv.Nvidia().runtime_evidence(RuntimeExpectation(good, good_env, ())))
    (good / nv.PLAN_FILE).unlink()
    _refused(lambda: nv.Nvidia().runtime_evidence(_expect(good, good_env)))


def test_p0_5_the_instrumented_instance_is_the_real_machine_code(tmp_path: Path) -> None:
    copy, env = _copy(tmp_path)
    evidence = nv.Nvidia().runtime_evidence(_expect(copy, env))
    (inst,) = nv.Nvidia().read_binaries([copy / "kernel.sass"], evidence=evidence)
    assert inst.registers == 40 and inst.instructions["STL"] == 2
    assert inst.probes == frozenset({TAG_OPEN, TAG_CLOSE, 1, 2 | TAG_END})
    assert [op.mnemonic for op in inst.code] == INST_MNEMONICS
    assert [i for i, op in enumerate(inst.code) if op.in_loop] == [3, 4]
    assert sum(op.mnemonic == "STL" for op in inst.code) == 2
    assert all(op.probe is None for op in inst.code)
    # The byte delta is its own resource metric, never an instruction count.
    (row,) = evidence.resources
    assert row["local_bytes"] == {"orig": 0, "inst": 8, "delta": 8}
    assert row["stack_instructions"]["stl"] == {"orig": 0, "inst": 2}
    assert row["binary_observed"] is True and row["registers"] == {"orig": 32, "inst": 40}


def test_p0_5_a_local_memory_delta_with_no_stack_instruction_adds_none(tmp_path: Path) -> None:
    copy, env = _copy(
        tmp_path, inst_stl=0, inst_ldl=0, inst_instrs=5,
        inst_counts={"MOV": 1, "FFMA": 1, "BRA": 1, "STG": 1, "EXIT": 1},
        inst_mnemonics=["MOV", "FFMA", "BRA", "STG", "EXIT"], inst_loop_spans=[[1, 2]],
    )
    evidence = nv.Nvidia().runtime_evidence(_expect(copy, env))
    (inst,) = nv.Nvidia().read_binaries([copy / "kernel.sass"], evidence=evidence)
    assert "STL" not in inst.instructions and "LDL" not in inst.instructions
    assert not any(op.mnemonic in ("STL", "LDL") for op in inst.code)
    assert evidence.resources[0]["local_bytes"]["delta"] == 8


def test_p0_5_reading_an_injected_copy_without_evidence_is_refused(tmp_path: Path) -> None:
    copy, env = _copy(tmp_path)
    _refused(lambda: nv.Nvidia().read_binaries([copy / "kernel.sass"]))
    evidence = nv.Nvidia().runtime_evidence(_expect(copy, env))
    other = tmp_path / "other"
    other.mkdir()
    (other / "kernel.sass").write_text(SASS, encoding="utf-8")
    (other / nv.PLAN_FILE).write_text(META + ROWS, encoding="utf-8")
    _refused(lambda: nv.Nvidia().read_binaries([other / "kernel.sass"], evidence=evidence))
    # The text must be the original binary the injector verified, not a look-alike.
    bad, bad_env = _copy(tmp_path / "bad", orig_regs=33)
    bad_evidence = nv.Nvidia().runtime_evidence(_expect(bad, bad_env))
    _refused(
        lambda: nv.Nvidia().read_binaries([bad / "kernel.sass"], evidence=bad_evidence),
        Check.STRUCTURE,
    )


def test_the_original_text_keeps_its_own_reading_and_other_archs_are_not_rewritten(
    tmp_path: Path,
) -> None:
    copy, env = _copy(tmp_path)
    evidence = nv.Nvidia().runtime_evidence(_expect(copy, env))
    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    (orig_dir / "kernel.sass").write_text(SASS, encoding="utf-8")
    (orig,) = nv.Nvidia().read_binaries([orig_dir / "kernel.sass"])
    assert orig.registers == 32 and orig.probes == frozenset()
    assert orig.instructions == {"MOV": 1, "FFMA": 1, "BRA": 1, "STG": 1, "EXIT": 1}

    two = SASS + (
        "\narch = sm_103a\ncode for sm_103\nFunction _Z4gemmPf:\nREG:44 STACK:0 SHARED:1024\n"
        "\t\tFunction : _Z4gemmPf\n        /*0000*/                   EXIT ;\n"
    )
    (copy / "kernel.sass").write_text(two, encoding="utf-8")
    rows = nv.Nvidia().read_binaries([copy / "kernel.sass"], evidence=evidence)
    by_arch = {i.arch: i for i in rows}
    assert by_arch["sm_90a"].registers == 40 and by_arch["sm_90a"].probes
    assert by_arch["sm_103a"].registers == 44 and by_arch["sm_103a"].probes == frozenset()


def test_p0_n1_the_producers_json_booleans_are_what_the_validator_accepts(tmp_path: Path) -> None:
    """Audit P0-N1: the recorder serialized `after`/`guarded` with std::to_string, emitting
    JSON numbers while the validator demands bool, so every real manifest was refused."""
    source = (Path(runonce.__file__).parent / "backends/runtimes/cuda/wp_nvbit_tool.cu").read_text()
    assert '(r.after ? "true" : "false")' in source and '(r.guarded ? "true" : "false")' in source
    copy, env = _copy(tmp_path)
    name = f"{nv.RUNTIME_PREFIX}{RUN}.{PID}.{UUID}.json"
    raw = (copy / name).read_text()
    assert '"after": false' in raw and '"after": true' in raw  # literals, never 0/1
    assert nv.Nvidia().runtime_evidence(_expect(copy, env)) is not None
    for lit, num in (("false", "0"), ("true", "1")):
        (copy / name).write_text(raw.replace(f'"after": {lit}', f'"after": {num}')
                                 .replace(f'"guarded": {lit}', f'"guarded": {num}'), "utf-8")
        refused = _refused(
            lambda: nv.Nvidia().runtime_evidence(_expect(copy, env)), Check.STRUCTURE)
        assert "installed_sites_are_well_formed" in refused.problems[0].measured["failed"]


def test_p0_5_installed_sites_must_be_exactly_the_planned_sites(tmp_path: Path) -> None:
    """Audit P0-5: a well-formed site list is not enough; it must be the plan's own sites."""
    one = {"pc": 0x10, "after": False, "tag": 1, "guarded": False}
    moved = {"pc": 0x30, "after": False, "tag": 2 | TAG_END, "guarded": False}
    for tag, sites in (("missing", [one]), ("moved", [one, moved])):
        copy, env = _copy(tmp_path / tag, installed_sites=sites)
        refused = _refused(
            lambda c=copy, e=env: nv.Nvidia().runtime_evidence(_expect(c, e)), Check.STRUCTURE)
        assert "not exactly the plan's sites" in refused.problems[0].what


def test_a_disassembly_without_resource_usage_is_refused_not_guessed(tmp_path: Path) -> None:
    bare = tmp_path / "bare.sass"
    bare.write_text("\n".join(ln for ln in SASS.splitlines() if not ln.startswith("REG:")), "utf-8")
    with pytest.raises(Rejected) as exc:
        nv.Nvidia().read_binaries([bare])
    assert exc.value.problems[0].check == Check.INPUT
    assert "res-usage" in exc.value.problems[0].what


def test_p0_n7_meta_tampering_is_rejected_even_when_site_rows_are_unchanged(
    tmp_path: Path,
) -> None:
    copy, env = _copy(tmp_path)
    path = copy / nv.PLAN_FILE
    original = path.read_text("utf-8")
    for old, new in (("sm_90a", "sm_90"), (FD, "f" * 64), ("\t90\n", "\t91\n")):
        changed = original.replace(old, new, 1)
        assert changed.endswith(ROWS)
        path.write_text(changed, "utf-8")
        _refused(lambda: nv.Nvidia().runtime_evidence(_expect(copy, env)))
    path.write_text(original, "utf-8")
    assert nv.Nvidia().runtime_evidence(_expect(copy, env)) is not None
    for changed in (b"\n" + original.encode(), original.replace("\n", "\r\n").encode(),
                    original.encode() + b"\n"):
        path.write_bytes(changed)
        env[nv.PLAN_DIGEST_ENV] = hashlib.sha256(changed).hexdigest()
        _refused(lambda: nv.Nvidia().runtime_evidence(_expect(copy, env)))
        with pytest.raises(Rejected):
            _nvbit._raw_plan_digest(path)


def test_p0_r4_cupti_dynamic_shared_memory_precedes_execution_configuration(
    tmp_path: Path,
) -> None:
    path = tmp_path / "geometry.sqlite"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL ("
            "globalPid INTEGER, start INTEGER, end INTEGER, gridX INTEGER, gridY INTEGER, "
            "gridZ INTEGER, blockX INTEGER, blockY INTEGER, blockZ INTEGER, "
            "dynamicSharedMemory INTEGER, sharedMemoryExecuted INTEGER)"
        )
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (PID << 24, 0, 100, 1, 1, 1, 64, 1, 1, 0, 32768),
        )
    geometry = nv._launch_geometry(path)
    assert geometry is not None
    assert geometry["shared"].tolist() == [0]
    assert geometry["block_x"].tolist() == [64]


def test_sm90_reserved_1024b_static_shared_matches_runtime_attribute(tmp_path: Path) -> None:
    copy, env = _copy(tmp_path, orig_shared=4224, inst_shared=4224)
    (copy / "kernel.sass").write_text(
        SASS.replace("SHARED:0", "SHARED:5248"), encoding="utf-8"
    )
    evidence = nv.Nvidia().runtime_evidence(_expect(copy, env))
    assert evidence is not None
    (inst,) = nv.Nvidia().read_binaries([copy / "kernel.sass"], evidence=evidence)
    assert inst.shared == 4224

    # Other mismatches (e.g. +2048 B) must still be refused.
    (copy / "kernel.sass").write_text(
        SASS.replace("SHARED:0", "SHARED:6272"), encoding="utf-8"
    )
    _refused(
        lambda: nv.Nvidia().read_binaries([copy / "kernel.sass"], evidence=evidence),
        Check.STRUCTURE,
    )
