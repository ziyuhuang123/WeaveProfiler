"""Unit tests for offline SASS skeleton extraction and pre-verified CFG-safe candidates."""

import json

from weaveprof.engine.formats.probe import ProbeSpec
from weaveprof.engine.formats.vocab import ExitCode
from weaveprof.engine.frontends.sass_binary import SassBinary
from weaveprof.integrations import cli

SAMPLE_SASS = r"""
	.text.ws_gemm_demo:
	Function : ws_gemm_demo
	.headerflags @"EF_CUDA_TEXMODE_UNIFIED"
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.AND P0, PT, R0, 0x80, PT ;
        /*0020*/               @P0 BRA 0x00c0 ;
        /*0030*/                   UTMALDG.2D [R4], [R6] ;
        /*0040*/                   BAR.SYNC 0x0 ;
        /*0050*/                   HMMA.16816.F32 R8, R2, R4, R8 ;
        /*0060*/                   HMMA.16816.F32 R12, R2, R4, R12 ;
        /*0070*/                   FFMA R16, R8, R12, R16 ;
        /*0080*/                   ISETP.LT.AND P1, PT, R1, 0x10, PT ;
        /*0090*/               @P1 BRA 0x0030 ;
        /*00a0*/                   STG.E [R20], R16 ;
        /*00b0*/                   EXIT ;
        /*00c0*/                   UTMALDG.2D [R24], [R26] ;
        /*00d0*/                   ISETP.GT.AND P2, PT, R0, 0xf0, PT ;
        /*00e0*/               @P2 EXIT ;
        /*00f0*/                   STG.E [R28], R24 ;
        /*0100*/                   EXIT ;
"""


def test_sass_skeleton_finds_warp_dispatch_loops_and_cfg_safe_candidates(tmp_path, capsys):
    src = tmp_path / "src"
    src.mkdir()
    (src / "kernel.sass").write_text(SAMPLE_SASS, encoding="utf-8")

    rc = cli.main(["inspect", str(src), "--kernel", "ws_gemm_demo"])
    assert rc == ExitCode.PASS
    data = json.loads(capsys.readouterr().out)
    assert data["frontend"] == "sass_binary"
    assert "kernel.sass" in data["sources"]
    assert len(data["functions"]) == 1

    fn = data["functions"][0]
    assert fn["name"] == "ws_gemm_demo"
    assert len(fn["warp_dispatch_hints"]) == 1
    assert len(fn["loops"]) == 1
    assert fn["loops"][0]["role_hint"] == "mma_load_mainloop"
    assert fn["loops"][0]["opcodes"]["mma"] == 2
    assert fn["loops"][0]["opcodes"]["tma_load"] == 1
    assert fn["loops"][0]["opcodes"]["sync"] == 1
    assert fn["candidate_regions"]

    # Every returned candidate region MUST pass SassBinary().plan(...) with zero CFG errors!
    fe = SassBinary()
    for idx, cand in enumerate(fn["candidate_regions"]):
        spec = ProbeSpec.model_validate(
            {
                "schema": 1,
                "kernel": "ws_gemm_demo",
                "sources": data["sources"],
                "regions": [
                    {
                        "name": f"cand_{idx}",
                        "file": "kernel.sass",
                        "lines": cand["lines"],
                        "role": cand["role_hint"],
                    }
                ],
            }
        )
        plan = fe.plan(spec, src)
        assert len(plan.sites) == 2

    # Escaping-exit block (0x00c0..0x00f0 with @P2 EXIT) must NOT be suggested as one span.
    lines_map = {
        "c0": next(i + 1 for i, row in enumerate(SAMPLE_SASS.splitlines()) if "/*00c0*/" in row),
        "f0": next(i + 1 for i, row in enumerate(SAMPLE_SASS.splitlines()) if "/*00f0*/" in row),
    }
    assert all(c["lines"] != [lines_map["c0"], lines_map["f0"]] for c in fn["candidate_regions"])
