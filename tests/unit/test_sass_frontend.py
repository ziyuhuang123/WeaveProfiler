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
    _matches_symbol,
    _parse_sass,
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
    assert tsv[0] == "#meta\tsm_90a\t_Z4gemmPfPKfS1_i\t10\t0\t90"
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
    det = Detection(platform=platforms.load("h20"), why="fixture", known=("H20",), gpus=())
    monkeypatch.setattr(pipeline, "detect_platform", lambda: det)
    monkeypatch.setattr(pipeline.capture, "available", lambda *a: (False, "off"))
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
        assert fb["code"] == 2 and prob["check"] == "structure" and prob["who"] == "user"
        assert prob["action"] == "none" and prob["where"] == "/sources"
        assert "auditable post-instrumentation binary" in prob["what"]
        assert "weaveprof plan --diff" in prob["what"]
