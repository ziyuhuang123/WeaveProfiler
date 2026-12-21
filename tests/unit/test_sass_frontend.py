"""Unit tests for the hardened SASS binary offline planner, diffing, and profile STOP gate."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from weaveprof import backends as platforms
from weaveprof.backends.base import Detection
from weaveprof.engine import frontends, inject, pipeline, seal
from weaveprof.engine.formats import probe as probe_format
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.vocab import Action, Check, ExitCode, HardwareMode
from weaveprof.engine.frontends.base import RecorderConstants, SiteKind
from weaveprof.engine.frontends.cuda_cpp import CudaCpp
from weaveprof.engine.frontends.sass_binary import (
    PLAN_FILE,
    SassBinary,
    _cfg,
    _matches_symbol,
    _nvbit,
    _parse_sass,
    _plan_identity,
)

SAMPLE_SASS = """\
Fatbin elf code:
================
arch = sm_90a
code for sm_90
\t\tFunction : _Z4gemmPfPKfS1_i
\t.headerflags\t@"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM90"
        { /*0000*/                   MOV R1, c[0x0][0x28] ;
          /*0010*/                   S2R R0, SR_TID.X ; }
        /*0020*/              @PT  LDGSTS.E.BYPASS.128 [R2], [R4] ;
        /*0030*/                   DEPBAR.LE SB0, 0x0 ;
        /*0040*/              @P0  LDGSTS.E.BYPASS.128 [R6], [R8] ;
        /*0050*/                   FFMA R10, R10, R11, R12 ;
        /*0060*/                   IADD3 R9, R9, -0x1, RZ ;
        /*0070*/              @P1  BRA 0x0050 ;
        /*0080*/                   STG.E [R14], R10 ;
        /*0090*/                   EXIT ;
"""


def _write_probe(src: Path, inp: Path, payload: dict[str, object], sass: str = SAMPLE_SASS) -> None:
    src.mkdir(parents=True, exist_ok=True)
    inp.mkdir(parents=True, exist_ok=True)
    (src / "kernel.sass").write_text(sass, encoding="utf-8")
    digest = hashlib.sha256(sass.encode("utf-8")).hexdigest()
    (inp / "probe.json").write_text(
        json.dumps({"sources": {"kernel.sass": f"sha256:{digest}"}, **payload}), encoding="utf-8"
    )


def test_seal_hash_and_for_sources_frontend_flags(tmp_path: Path) -> None:
    assert ".cu" in seal._ENGINE_SUFFIXES
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text("X = 1\n", encoding="utf-8")
    cu = pkg / "recorder_asset.cu"
    cu.write_text("#define WP_VER 1\n", encoding="utf-8")
    h1 = seal._engine_hash(pkg)
    cu.write_text("#define WP_VER 2\n", encoding="utf-8")
    assert h1 != seal._engine_hash(pkg)
    fe = frontends.for_sources({"kernel.sass"})
    assert isinstance(fe, SassBinary) and fe.runtime_injection and not CudaCpp().runtime_injection
    assert CudaCpp().prepare_runtime(None, tmp_path, RecorderConstants(True, 4, 0, 0, 1), {}) == {}


def test_itanium_symbol_matching_rejects_embedded_digits_and_enclosing_namespaces(
    tmp_path: Path,
) -> None:
    assert not _matches_symbol("_Z8foo4gemmPf", "gemm")
    assert not _matches_symbol("_ZN4gemm6helperEPf", "gemm")
    for sym, k in (
        ("_Z8foo4gemmPf", "foo4gemm"), ("_Z8foo4gemmPf", "_Z8foo4gemmPf"),
        ("_Z4gemmPf", "gemm"), ("_ZN2ns4gemmEPf", "gemm"), ("_Z4gemmIfEvPT_", "gemm"),
        ("_Z4gemmILi128EEvPf", "gemm"), ("_Z4gemmIA16_3EndEvPf", "gemm"),
        ("_ZN2ns3FooI3EndE4gemmISt6vectorIfSaIfEEEEvPT_", "gemm"),
    ):
        assert _matches_symbol(sym, k)

    wrong_sass = SAMPLE_SASS.replace("_Z4gemmPfPKfS1_i", "_Z8foo4gemmPf")
    src, inp = tmp_path / "src", tmp_path / "inp"
    _write_probe(src, inp, {"kernel": "gemm", "regions": [
        {"name": "r", "file": "kernel.sass", "lines": [12, 13]}]}, sass=wrong_sass)
    with pytest.raises(Rejected) as exc:
        SassBinary().plan(probe_format.load(inp, src), src)
    assert exc.value.problems[0].where == "/kernel"


def test_parse_sass_dual_issue_predicates_and_multi_arch(tmp_path: Path) -> None:
    fat = (
        SAMPLE_SASS
        + "\narch = sm_103a\ncode for sm_103\n\t\tFunction : _Z4gemmPfPKfS1_i\n"
        + "        /*0000*/                   BRA.U UP0, 0x0020 ;\n"
        + "        /*0010*/                   BRA.U UPT, 0x0020 ;\n"
        + "        /*0020*/              @UPT FFMA R1, R1, R2, R3 ;\n"
        + "        /*0030*/                   EXIT ;\n"
    )
    funcs = _parse_sass("kernel.sass", fat)
    assert [(f.arch, f.name) for f in funcs] == [
        ("sm_90a", "_Z4gemmPfPKfS1_i"), ("sm_103a", "_Z4gemmPfPKfS1_i")
    ]
    f0, f1 = funcs
    assert (9 in f0.insts) and (f0.insts[9].pred is False) and (f0.insts[11].pred is True)
    assert f0.loops == ((12, 14),)
    b_cond, b_uncond, fma = list(f1.insts.values())[:3]
    assert b_cond.pred is True and b_cond.target == 0x20
    assert b_uncond.pred is False and b_uncond.target == 0x20 and fma.pred is False

    src, inp = tmp_path / "src", tmp_path / "inp"
    reg = [{"name": "body", "category": "compute", "file": "kernel.sass", "lines": [23, 23]}]
    _write_probe(src, inp, {"kernel": "gemm", "regions": reg, "async": []}, sass=fat)
    with pytest.raises(Rejected) as amb:
        SassBinary().plan(probe_format.load(inp, src), src)
    assert amb.value.problems[0].where == "/kernel"

    _write_probe(src, inp, {"kernel": "gemm", "entry": {"file": "kernel.sass", "line": 20},
                            "regions": reg, "async": []}, sass=fat)
    assert SassBinary().plan(probe_format.load(inp, src), src).sites[0].line == 23


def test_region_cfg_catches_trailing_comments_unparsed_pc_lines_and_branches(
    tmp_path: Path,
) -> None:
    sass = """\
arch = sm_90a
Function : _Z4kernPf
        /*0000*/              @P0  BRA 0x0030 ;
        /*0010*/                   IMAD R1, R2, R3, R4 ;
        /*0020*/              @P1  BRA 0x0050 ;
        /*0030*/                   FFMA R5, R5, R6, R7 ;
        /*0040*/              @P2  EXIT ;
        /*0050*/                   STG.E [R8], R5 ;
        /*0060*/                   EXIT ;
"""
    src, inp = tmp_path / "src", tmp_path / "inp"
    def _reg(k: str, lns: list[int], txt: str) -> list[object]:
        _write_probe(src, inp, {"kernel": k, "regions": [
            {"name": "r", "file": "kernel.sass", "lines": lns},
        ]}, sass=txt)
        with pytest.raises(Rejected) as ex:
            SassBinary().plan(probe_format.load(inp, src), src)
        return ex.value.problems

    wheres = [(p.where, p.measured) for p in _reg("kern", [4, 6], sass)]
    assert ("/regions/0/lines", {"exit_line": 5}) in wheres
    assert ("/regions/0/lines", {"entry_line": 3}) in wheres
    # Escaping/interior branch with trailing `// code for sm_90` or `// arch = ...` MUST NOT flush!
    p_esc = _reg("gemm", [12, 15], SAMPLE_SASS.replace(
        "/*0070*/              @P1  BRA 0x0050 ;",
        "/*0070*/              @P1  BRA 0x0090 ; // code for sm_90",
    ))[0]
    assert p_esc.check == Check.INPUT and p_esc.measured == {"exit_line": 14}
    p_ent = _reg("gemm", [12, 13], SAMPLE_SASS.replace(
        "/*0070*/              @P1  BRA 0x0050 ;",
        "/*0070*/              @P1  BRA 0x0060 ; // arch = sm_90a",
    ))[0]
    assert p_ent.measured == {"entry_line": 14}
    # Malformed PC lines, bare `/*0050*/`, embedded `/* guard */`, multi-inst line, or bad PC order
    for bad_inst in (
        "/*0050*/ FFMA R10, R10, R11, R12", "/*0050*/", "/*0050 */ @P1 BRA 0x0090 ;", "/*0050*/ ;",
        "/*0050*/ /* guard */ @P1 BRA 0x0090 ;", "/*0040*/ FFMA R10, R10, R11, R12 ;",
        "/*0050*/ MOV R1, R2 ; /*0058*/ @P0 BRA 0x0090 ; /* 0x1234 */",
    ):
        p_u = _reg("gemm", [13, 13], SAMPLE_SASS.replace(
            "/*0050*/                   FFMA R10, R10, R11, R12 ;", bad_inst
        ))[0]
        assert p_u.measured == {"unparsed_line": 12} and p_u.who == "user"
    for mnem in (
        "BRX R0 -0x10", "BRXU UR4 0x0", "JMX R0", "JMXU UR4",
        "CALL.REL.NOINC 0x0030", "UCALL 0x0030", "BRA `(.L_target)",
    ):
        ind_sass = sass.replace("@P0  BRA 0x0030", f"     {mnem}")
        p_i = _reg("kern", [6, 6], ind_sass)[0]
        assert p_i.measured == {"indirect_branch_line": 3}
        assert p_i.action == Action.NONE and p_i.who == "user"
        assert _reg("kern", [3, 3], ind_sass)[0].where == "/regions/0/lines/1"


def test_enclosed_loops_predicated_issue_mixing_and_nearest_line(tmp_path: Path) -> None:
    src, inp = tmp_path / "src", tmp_path / "inp"
    _write_probe(src, inp, {
        "kernel": "gemm", "regions": [{"name": "shell", "file": "kernel.sass", "lines": [9, 15]}],
    })
    plan = SassBinary().plan(probe_format.load(inp, src), src)
    assert plan.enclosed_loops == {"/regions/0": (12, 14)}
    out = pipeline.plan_inputs(src, inp)
    assert "warnings" in out and "wraps loop kernel.sass:12-14" in out["warnings"][0]

    _write_probe(src, inp, {"kernel": "gemm", "regions": [
        {"name": "r", "file": "kernel.sass", "lines": [11, 11]}],
        "async": [{"name": "cp", "issue": {"file": "kernel.sass", "line": 11},
                   "wait": [{"file": "kernel.sass", "line": 15}]}]})
    with pytest.raises(Rejected) as mix:
        SassBinary().plan(probe_format.load(inp, src), src)
    mp = mix.value.problems[0]
    assert mp.where == "/async/0/issue/line" and mp.action == Action.MOVE
    assert mp.measured["nearest_line"] != 11

    # Reachability, dead @!PT/@!UPT issue/wait, and unreachable post-EXIT branches/loops:
    s0 = SAMPLE_SASS
    def _as(i: int, w: int) -> dict[str, object]:
        return {"kernel": "gemm", "async": [{"name": "p", "issue": {"file": "kernel.sass",
                "line": i}, "wait": [{"file": "kernel.sass", "line": w}]}]}
    _write_probe(src, inp, _as(13, 12))
    assert SassBinary().plan(probe_format.load(inp, src), src).sites
    for bad_sass, pay, key, val in (
        (s0, _as(11, 10), "unreachable_wait", 10),
        (s0.replace("@PT  LDGSTS", "@!PT LDGSTS"), _as(9, 10), "dead_line", 9),
        (s0.replace("@PT  LDGSTS", "@!UPT LDGSTS"), _as(9, 10), "dead_line", 9),
        (s0.replace("DEPBAR.LE", "@!PT DEPBAR.LE"), _as(9, 10), "dead_line", 10),
        (s0.replace("DEPBAR.LE", "@!UPT DEPBAR.LE"), _as(9, 10), "dead_line", 10),
        (s0 + "        /*00a0*/ @!PT DEPBAR.LE SB0, 0x0 ;\n", _as(9, 17), "dead_line", 17),
        (s0.replace("@P1  BRA 0x0050", "@!PT BRA 0x0050"), _as(13, 12), "unreachable_wait", 12),
        (s0.replace("@P1  BRA 0x0050", "@!UPT BRA 0x0050"), _as(13, 12), "unreachable_wait", 12),
        (s0.replace("@P1  BRA 0x0050", "@PT  BRA 0x0050"),
         {"kernel": "gemm", "regions": [{"name": "r", "file": "kernel.sass", "lines": [15, 15]}]},
         "unreachable_line", 15),
        (s0.replace("@P1  BRA 0x0050", "@PT  BRA 0x0050"), _as(15, 15), "unreachable_line", 15),
    ):
        _write_probe(src, inp, pay, sass=bad_sass)
        with pytest.raises(Rejected) as unx:
            SassBinary().plan(probe_format.load(inp, src), src)
        ps = unx.value.problems
        assert any(p.measured.get(key) == val and p.action == Action.MOVE for p in ps)
        if key == "dead_line":
            assert len(ps) == 1 and ps[0].measured["nearest_line"] != 16
    # Unreachable branches after unconditional EXIT must not pollute CFG or enclosed loops!
    _write_probe(src, inp, {"kernel": "gemm", "regions": [{"name": "r", "file": "kernel.sass",
                 "lines": [12, 13]}]}, sass=s0 + "        /*00a0*/ BRA 0x0060 ;\n")
    assert SassBinary().plan(probe_format.load(inp, src), src).sites
    _write_probe(src, inp, {"kernel": "gemm", "regions": [{"name": "s", "file": "kernel.sass",
                 "lines": [9, 15]}]}, sass=s0 + "        /*00a0*/ BRA 0x0020 ;\n")
    enc = SassBinary().plan(probe_format.load(inp, src), src).enclosed_loops
    assert enc == {"/regions/0": (12, 14)}
    assert _parse_sass("k.sass", s0.replace("@P1  BRA 0x0050", "@!PT BRA 0x0050"))[0].loops == ()
    _write_probe(src, inp, {"kernel": "gemm", "regions": [
        {"name": "r", "file": "kernel.sass", "lines": [6, 16]}]})
    with pytest.raises(Rejected) as term:
        SassBinary().plan(probe_format.load(inp, src), src)
    assert [p.measured["nearest_line"] for p in term.value.problems] == [7, 15]


def test_offline_plan_diff_has_zero_side_effects_and_blocks_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, inp, copy = tmp_path / "src", tmp_path / "inp", tmp_path / "copy"
    _write_probe(src, inp, {
        "kernel": "gemm",
        "regions": [{"name": "tile", "file": "kernel.sass", "lines": [12, 13]}],
        "async": [{"name": "cp", "issue": {"file": "kernel.sass", "line": 9},
                   "wait": [{"file": "kernel.sass", "line": 10}]}],
    })
    calls: list[object] = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: calls.append(a))
    res = pipeline.plan_inputs(src, inp, include_diff=True)
    assert res["code"] == int(ExitCode.PASS) and res["frontend"] == "sass_binary"
    assert calls == [] and "/* wp_sass_probe" in res["diff"]
    plan = inject.plan(probe_format.load(inp, src), src)
    copy.mkdir()
    consts = RecorderConstants(True, 4, 0, 0, 4)
    inject.write(plan, copy, consts)
    assert calls == [] and "/* wp_sass_probe" in inject.diff(src, copy, plan)
    tsv = (copy / PLAN_FILE).read_text("utf-8").strip().splitlines()
    meta = tsv[0].split("\t")
    assert meta[:6] == ["#meta", "sm_90a", "_Z4gemmPfPKfS1_i", "10", "0", "90"]
    assert len(meta) == 8 and meta[7] == "90"
    assert meta[6] == _cfg.func_digest(_parse_sass("kernel.sass", SAMPLE_SASS)[0].insts)
    identity = _plan_identity(plan)
    assert identity[0] == hashlib.sha256((copy / PLAN_FILE).read_bytes()).hexdigest()
    assert identity[3] == (copy / PLAN_FILE).read_text("utf-8")
    by_pc = {(r.split("\t")[1], r.split("\t")[2]): r.split("\t")[4] for r in tsv[1:]}
    assert by_pc[("20", "0")] == "1" and by_pc[("30", "0")] == "0" and by_pc[("30", "1")] == "0"
    assert any(m.kind == SiteKind.ISSUE for s in plan.sites for m in s.marks)
    bad_copy, outside = tmp_path / "bad_copy", tmp_path / "outside.tsv"
    bad_copy.mkdir()
    outside.write_text("", encoding="utf-8")
    (bad_copy / PLAN_FILE).symlink_to(outside)
    with pytest.raises(Rejected) as sym:
        SassBinary().write(plan, bad_copy, consts)
    assert sym.value.problems[0].who == "user" and sym.value.problems[0].check == Check.INPUT


def test_sass_profile_stops_with_code_2_even_on_illegal_probe_lines_and_forges_no_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without an injector directory the call stops before it builds or runs anything.

    The stop is now the missing injector, not a blanket refusal of runtime injection: the
    recorder's verified per-run manifest is what structure and occupancy read.
    """
    det = Detection(platform=platforms.load("h20"), why="fixture", known=("H20",), gpus=())
    monkeypatch.setattr(pipeline, "detect_platform", lambda: det)
    monkeypatch.setattr(pipeline.capture, "available", lambda *a: (False, "off"))
    monkeypatch.delenv(_nvbit.NVBIT_ENV, raising=False)
    for tag, lines in (("legal", [12, 13]), ("illegal", [6, 16])):
        src, inp, out = tmp_path / f"s_{tag}", tmp_path / f"i_{tag}", tmp_path / f"o_{tag}"
        _write_probe(src, inp, {"kernel": "gemm", "regions": [
            {"name": "tile", "category": "compute", "file": "kernel.sass", "lines": lines}]})
        (inp / "run.json").write_text(json.dumps({"build": [], "run": [
            sys.executable, "-c", "raise SystemExit(0)"]}), encoding="utf-8")
        res = pipeline.profile(src, inp, HardwareMode.OFF, out)
        assert res.code == ExitCode.STOP and int(res.code) == 2 and res.error is None
        assert not any((out / f).exists() for f in ("seal.json", "summary.json", "overview.png"))
        fb = json.loads((out / "feedback.json").read_text("utf-8"))
        prob = fb["problems"][0]
        assert fb["code"] == 2 and prob["check"] == "environment" and prob["who"] == "user"
        assert prob["action"] == "none" and prob["where"] == "/sources"
        assert "WEAVEPROF_NVBIT_DIR" in prob["what"]

    # With an injector declared, illegal probe lines stay the agent's own fix (code 1).
    src, inp, out = tmp_path / "s_fix", tmp_path / "i_fix", tmp_path / "o_fix"
    _write_probe(src, inp, {"kernel": "gemm", "regions": [
        {"name": "tile", "category": "compute", "file": "kernel.sass", "lines": [6, 16]}]})
    (inp / "run.json").write_text(json.dumps({
        "build": [], "run": [sys.executable, "-c", "raise SystemExit(0)"],
        "env": {"WEAVEPROF_NVBIT_DIR": str(tmp_path / "nvbit")},
    }), encoding="utf-8")
    res = pipeline.profile(src, inp, HardwareMode.OFF, out)
    assert res.code == ExitCode.AGENT_CAN_FIX and int(res.code) == 1 and res.error is None
    assert not (out / "seal.json").exists()
    fb = json.loads((out / "feedback.json").read_text("utf-8"))
    assert fb["code"] == 1 and all(p["who"] == "agent" for p in fb["problems"])


def _cfg_insts(body: str) -> dict:
    return _parse_sass("k.sass", "arch = sm_90a\nFunction : _Z1kPf\n" + body)[0].insts


_PEELED = (
    "arch = sm_90a\nFunction : _Z1kPf\n"
    "        /*0000*/                   IMAD R1, R2, R3, R4 ;\n"
    "        /*0010*/                   BRA 0x0040 ;\n"
    "        /*0020*/                   STG.E [R8], R5 ;\n"
    "        /*0030*/                   EXIT ;\n"
    "        /*0040*/                   FFMA R5, R5, R6, R7 ;\n"
    "        /*0050*/                   BRA 0x0020 ;\n"
    "        /*0060*/                   EXIT ;\n"
)
_TWO_ENTRIES = (
    "arch = sm_90a\nFunction : _Z1kPf\n"
    "        /*0000*/              @P0  BRA 0x0030 ;\n"
    "        /*0010*/                   IMAD R1, R2, R3, R4 ;\n"
    "        /*0020*/                   BRA 0x0040 ;\n"
    "        /*0030*/                   FFMA R5, R5, R6, R7 ;\n"
    "        /*0040*/                   STG.E [R8], R5 ;\n"
    "        /*0050*/                   EXIT ;\n"
)


def test_p0_7_the_pairing_proof_walks_line_and_region_open_states() -> None:
    """Audit P0-7: a line-range check cannot see a loop re-entering a begin, a branch that
    skips it, or a region left open at the exit. The proof is over `(line, region_open)`."""
    pred_exit = _cfg_insts(
        "        /*0000*/                   IMAD R1, R2, R3, R4 ;\n"
        "        /*0010*/              @P0  EXIT ;\n"
        "        /*0020*/                   STG.E [R8], R5 ;\n"
        "        /*0030*/                   EXIT ;\n"
    )
    # A predicated EXIT keeps BOTH edges. As a bare terminator it hid the open region and
    # made the end after it look unreachable instead.
    assert _cfg.successors(pred_exit)[4] == ((5,), True)
    assert _cfg.successors(pred_exit)[6] == ((), True)
    bad = _cfg.prove_region(pred_exit, (3,), 5, 3)
    assert ("open_at_exit", 4) in bad and ("unreachable_end", 5) not in bad

    loop = _cfg_insts(
        "        /*0000*/                   IMAD R1, R2, R3, R4 ;\n"
        "        /*0010*/                   FFMA R5, R5, R6, R7 ;\n"
        "        /*0020*/              @P1  BRA 0x0000 ;\n"
        "        /*0030*/                   STG.E [R8], R5 ;\n"
        "        /*0040*/                   EXIT ;\n"
    )
    assert ("double_begin", 3) in _cfg.prove_region(loop, (3,), 6, 3)

    skip = _cfg_insts(
        "        /*0000*/              @P0  BRA 0x0020 ;\n"
        "        /*0010*/                   IMAD R1, R2, R3, R4 ;\n"
        "        /*0020*/                   STG.E [R8], R5 ;\n"
        "        /*0030*/                   EXIT ;\n"
    )
    assert ("unmatched_end", 5) in _cfg.prove_region(skip, (4,), 5, 3)

    unclosed = _cfg_insts(
        "        /*0000*/                   IMAD R1, R2, R3, R4 ;\n"
        "        /*0010*/                   FFMA R5, R5, R6, R7 ;\n"
        "        /*0020*/                   EXIT ;\n"
        "        /*0030*/                   STG.E [R8], R5 ;\n"
    )
    bad = _cfg.prove_region(unclosed, (3,), 6, 3)
    assert ("open_at_exit", 5) in bad and ("unreachable_end", 6) in bad

    dead = _cfg_insts(
        "        /*0000*/                   EXIT ;\n"
        "        /*0010*/                   IMAD R1, R2, R3, R4 ;\n"
        "        /*0020*/                   STG.E [R8], R5 ;\n"
    )
    bad = _cfg.prove_region(dead, (4,), 5, 3)
    assert ("unreachable_begin", 4) in bad and ("unreachable_end", 5) in bad

    indirect = _cfg_insts(
        "        /*0000*/                   BRX R0 -0x10 ;\n"
        "        /*0010*/                   EXIT ;\n"
    )
    assert _cfg.successors(indirect)[3] == (None, False)
    assert ("indirect", 3) in _cfg.prove_region(indirect, (3,), 4, 3)
    # The compiler laid the exit block above the preheader: begin 7, end 5, and no violation.
    assert _cfg.prove_region(_cfg_insts(_PEELED.split("\n", 2)[2]), (7,), 5, 3) == []


def test_p0_7_execution_order_lets_the_end_sit_above_the_begin(tmp_path: Path) -> None:
    src, inp = tmp_path / "src", tmp_path / "inp"
    region = {"name": "r", "file": "kernel.sass", "lines": [7, 5], "execution_order": True}
    _write_probe(src, inp, {"kernel": "k", "regions": [region]}, sass=_PEELED)
    plan = SassBinary().plan(probe_format.load(inp, src), src)
    assert {s.line for s in plan.sites} == {5, 7}
    # Without the declaration the same range is still refused: the default is line order.
    _write_probe(src, inp, {"kernel": "k", "regions": [
        {"name": "r", "file": "kernel.sass", "lines": [7, 5]}]}, sass=_PEELED)
    with pytest.raises(Rejected) as ex:
        probe_format.load(inp, src)
    assert any("1 <= first <= last" in p.what for p in ex.value.problems)


def test_p1_3_every_begin_of_one_region_shares_a_stable_tag(tmp_path: Path) -> None:
    """Audit P1-3: numbering sites by position gave two legal entries of one region two
    different begin tags, so begin and end no longer alternated on the peeled path."""
    src, inp = tmp_path / "src", tmp_path / "inp"
    payload = {"kernel": "k", "regions": [
        {"name": "r", "file": "kernel.sass", "lines": [4, 7], "also_begin": [6]}]}
    _write_probe(src, inp, payload, sass=_TWO_ENTRIES)
    plan = SassBinary().plan(probe_format.load(inp, src), src)
    begins = [s for s in plan.sites if s.before]
    ends = [s for s in plan.sites if not s.before]
    assert {s.line for s in begins} == {4, 6} and len({s.id for s in begins}) == 1
    assert [s.line for s in ends] == [7] and ends[0].id != begins[0].id
    again = SassBinary().plan(probe_format.load(inp, src), src)
    assert [(s.line, s.before, s.id) for s in again.sites] == [
        (s.line, s.before, s.id) for s in plan.sites]
    # An extra event on one begin only makes the region ambiguous: refuse, do not guess.
    payload["async"] = [{"name": "cp", "issue": {"file": "kernel.sass", "line": 6},
                         "wait": [{"file": "kernel.sass", "line": 7}]}]
    _write_probe(src, inp, payload, sass=_TWO_ENTRIES)
    with pytest.raises(Rejected) as ex:
        SassBinary().plan(probe_format.load(inp, src), src)
    assert ex.value.problems[0].action == Action.FIX_INPUT
    assert "different probe events" in ex.value.problems[0].what


def test_p1_5_the_tool_cache_key_covers_every_rebuild_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    core = tmp_path / "core"
    core.mkdir()
    (core / "libnvbit.a").write_bytes(b"nvbit-core-1")
    for header in ("nvbit.h", "nvbit_tool.h", "cuda.h"):
        (core / header).write_text("#pragma once\n", encoding="utf-8")
    seen: list[object] = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "nvcc release 13.3\n", "")

    monkeypatch.setattr(_nvbit.subprocess, "run", fake_run)
    monkeypatch.setattr(
        _nvbit.shutil, "which",
        lambda name: f"/tool/{name}" if name in ("nvcc", "c++") else None,
    )
    key = _nvbit._cache_key("SRC", "90", core, ("-O3",))
    assert seen == [["/tool/nvcc", "--version"], ["/tool/c++", "--version"]]
    assert _nvbit._cache_key("SRC2", "90", core, ("-O3",)) != key  # the recorder
    assert _nvbit._cache_key("SRC", "100", core, ("-O3",)) != key  # the exact SM
    assert _nvbit._cache_key("SRC", "90", core, ("-O2",)) != key  # the flags
    (core / "libnvbit.a").write_bytes(b"nvbit-core-2")
    assert _nvbit._cache_key("SRC", "90", core, ("-O3",)) != key  # the core library
    (core / "libnvbit.a").write_bytes(b"nvbit-core-1")
    (core / "nvbit.h").write_text("#pragma once // v2\n", encoding="utf-8")
    assert _nvbit._cache_key("SRC", "90", core, ("-O3",)) != key  # a header
    (core / "nvbit.h").write_text("#pragma once\n", encoding="utf-8")
    assert _nvbit._cache_key("SRC", "90", core, ("-O3",)) == key
    # A header the declared includes pull in transitively is a rebuild dependency too.
    (core / "transitive_extra.h").write_text("#pragma once // v1\n", encoding="utf-8")
    assert _nvbit._cache_key("SRC", "90", core, ("-O3",)) != key
    (core / "transitive_extra.h").unlink()
    assert _nvbit._cache_key("SRC", "90", core, ("-O3",)) == key
    nested = core / "nested" / "detail" / "inner.h"
    nested.parent.mkdir(parents=True)
    nested.write_text("#pragma once // v1\n", encoding="utf-8")
    assert _nvbit._cache_key("SRC", "90", core, ("-O3",)) != key
    nested.write_text("#pragma once // v2\n", encoding="utf-8")
    assert _nvbit._cache_key("SRC", "90", core, ("-O3",)) != key
    nested.unlink()
    assert _nvbit._cache_key("SRC", "90", core, ("-O3",)) == key
    for name, extra in (("_HOST_FLAGS", "-cloning=yes"), ("_LINK_LIBS", "-lcudart")):
        old = getattr(_nvbit, name)
        monkeypatch.setattr(_nvbit, name, (*old, extra))
        assert _nvbit._cache_key("SRC", "90", core, ("-O3",)) != key  # host and link steps
        monkeypatch.setattr(_nvbit, name, old)
    monkeypatch.setattr(_nvbit.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 0, "nvcc release 14.0\n", ""))
    assert _nvbit._cache_key("SRC", "90", core, ("-O3",)) != key  # the compiler itself


def test_p1_5_the_placed_tool_is_addressed_by_its_own_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nvbit_dir, copy = tmp_path / "nvbit", tmp_path / "copy"
    (nvbit_dir / "core").mkdir(parents=True)
    (nvbit_dir / "core" / "libnvbit.a").write_bytes(b"core")
    copy.mkdir()
    payload = b"\x7fELF fake tool"

    cmds: list[list[str]] = []

    def fake_run(cmd, **kw):
        cmds.append(list(cmd))
        if cmd[1:] == ["--version"]:
            return subprocess.CompletedProcess(cmd, 0, "v13.3", "")
        Path(cmd[cmd.index("-o") + 1]).write_bytes(payload)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(_nvbit.subprocess, "run", fake_run)
    monkeypatch.setattr(_nvbit, "target_sm", lambda arch, env: "90")
    dest, sha = _nvbit.build(nvbit_dir, copy, "sm_90a", {})
    # The three real steps carry exactly the flags the cache key hashes.
    assert any("-DWP_NVBIT_DEVICE" in c and "-astoolspatch" in c for c in cmds)
    assert any("-cloning=no" in c for c in cmds)
    assert any("-shared" in c and "-lnvbit" in c and "-lcuda" in c for c in cmds)
    cxx = _nvbit._host_cxx()
    builds = [c for c in cmds if c[0] == "nvcc" and ("-c" in c or "-shared" in c)]
    assert cxx and len(builds) == 3
    assert all(c[c.index("-ccbin") + 1] == cxx for c in builds)
    key_source = Path(_nvbit.__file__).read_text(encoding="utf-8").split("def _cache_key(")[1]
    assert 'digest.update(b"\\0-DWP_NVBIT_DEVICE\\0")' in key_source
    assert dest == copy / _nvbit.TOOL_SO and dest.read_bytes() == payload
    assert sha == "sha256:" + hashlib.sha256(payload).hexdigest()
    cached = sorted((tmp_path / "lib").glob("wp_nvbit_sm90_*.so"))
    assert len(cached) == 1
    # A new recorder is a different tool, not a cache hit on the old shared object.
    monkeypatch.setattr(_nvbit.recorder, "source", lambda: "a different recorder")
    _nvbit.build(nvbit_dir, copy, "sm_90a", {})
    assert len(sorted((tmp_path / "lib").glob("wp_nvbit_sm90_*.so"))) == 2
    assert not list((tmp_path / "lib").glob("*.tmp")) and not list((tmp_path / "lib").glob("*.o"))


def test_p0_3_a_changed_register_operand_changes_the_function_digest() -> None:
    """Audit P0-3: `MOV R1, c[0x0][0x28]` and `MOV R2, c[0x0][0x28]` share opcode, predicate,
    instruction count and both end PCs. Only the operand differs, and the digest must too."""
    body = (
        "        /*0000*/                   MOV R1, c[0x0][0x28] ;\n"
        "        /*0010*/                   FFMA R2, R2, R3, R4 ;\n"
        "        /*0020*/                   EXIT ;\n"
    )
    a, b = _cfg_insts(body), _cfg_insts(body.replace("MOV R1,", "MOV R2,"))
    assert (a[3].opcode, a[3].pc, a[3].predtxt) == (b[3].opcode, b[3].pc, b[3].predtxt)
    assert len(a) == len(b) and _cfg.func_digest(a) != _cfg.func_digest(b)
    # The operand text is normalized exactly the way the device-side canon_text() does it.
    assert _cfg.canonical_text("@P1  BRA 0x0050 ;") == "BRA 0x50"
    assert _cfg.canonical_text("{ MOV R1,  c[0x0][0x28] ; }") == "MOV R1,c[0x0][0x28]"
    assert _cfg.canonical_text("IMAD.WIDE R8, R8, R9") == "IMAD.WIDE R8,R8,R9"
    assert _cfg.canonical_text("EXIT ;") == "EXIT"
    i = a[3]
    assert _cfg.canonical(i.pc, i.opcode, i.predtxt, i.target, i.text) == (
        "0\tMOV\t\t-\tMOV R1,c[0x0][0x28]\n"
    )


def test_p0_7_an_ordinary_last_instruction_leaves_the_function() -> None:
    """Audit P0-7: the function's last instruction has no fall-through. With `exits=False`
    it produced empty successors, so a region still open there was silently dropped."""
    fall_off = _cfg_insts(
        "        /*0000*/                   IMAD R1, R2, R3, R4 ;\n"
        "        /*0010*/                   FFMA R5, R5, R6, R7 ;\n"
        "        /*0020*/                   STG.E [R8], R5 ;\n"
    )
    assert _cfg.successors(fall_off)[5] == ((), True)
    bad = _cfg.prove_region(fall_off, (3,), 6, 3)
    assert ("open_at_exit", 5) in bad and ("unreachable_end", 6) in bad
    # The same shape with the end on the last instruction stays legal: it closes before exit.
    assert _cfg.prove_region(fall_off, (3,), 5, 3) == []


def test_p0_n8_trailing_dead_and_predicated_direct_branches_report_open_at_exit() -> None:
    dead = _cfg_insts(
        "        /*0000*/                   IMAD R1, R2, R3, R4 ;\n"
        "        /*0010*/              @!PT NOP ;\n"
    )
    assert _cfg.successors(dead)[4] == ((), True)
    assert ("open_at_exit", 4) in _cfg.prove_region(dead, (3,), 6, 3)
    for mnem in ("BRA", "JMP"):
        branch = _cfg_insts(
            "        /*0000*/                   IMAD R1, R2, R3, R4 ;\n"
            f"        /*0010*/              @P0  {mnem} 0x0 ;\n"
        )
        assert _cfg.successors(branch)[4] == ((3,), True)
        assert ("open_at_exit", 4) in _cfg.prove_region(branch, (3,), 6, 3)
