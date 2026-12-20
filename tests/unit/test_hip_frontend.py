"""HIP C++ frontend planning/writing/diff and wave64 recorder header constants."""

import re
from dataclasses import asdict
from pathlib import Path

from weaveprof.backends.runtimes import hip as hip_cpp
from weaveprof.engine import frontends, inject, seal
from weaveprof.engine.formats import records
from weaveprof.engine.formats.probe import ProbeSpec
from weaveprof.engine.frontends.base import RecorderConstants

HASH = "sha256:" + "0" * 64
FINAL = RecorderConstants(
    counting=False, n_segments=936, launch=0, segment_log2=15, warps_per_cta=4
)
COUNTING = RecorderConstants(
    counting=True, n_segments=4096, launch=1, segment_log2=0, warps_per_cta=0
)
KERNEL = """\
#include <hip/hip_runtime.h>
__global__ void k_gemm(float* out, int n) {
    for (int k = 0; k < n; ++k) {
        float a = out[k];
        out[k] = a + 1.0f;
    }
}
"""


def defines(text: str) -> dict[str, int]:
    found = re.findall(
        r"^#define (WP_\w+) (0x[0-9a-fA-F]+|\d+)[uUlL]*\b", text, flags=re.MULTILINE
    )
    return {name: int(value, 0) for name, value in found}


def test_hip_sources_select_the_hip_frontend_and_keep_cuda_unchanged():
    assert frontends.for_sources(["kernel.hip"]).name == "hip_cpp"
    assert frontends.for_sources(["kernel.cu"]).name == "cuda_cpp"
    assert frontends.get("hip_cpp").pasted_header() == hip_cpp.header()
    assert ".hpp" in seal._ENGINE_SUFFIXES


def test_recorder_header_declares_the_same_wire_layout_as_records():
    header = defines(hip_cpp.text(**asdict(FINAL)))
    assert header["WP_BASE"] == records.BASE
    assert header["WP_LOST_WORD"] == records.BASE + 12
    assert header["WP_STATE_OPEN"] == records.STATE_OPEN
    assert header["WP_STATE_CLOSED"] == records.STATE_CLOSED
    assert header["WP_FLAG_UNWRAPPED"] == records.FLAG_UNWRAPPED
    assert header["WP_FLAG_STALE"] == records.FLAG_STALE
    assert header["WP_HANDED"] == records.HANDED
    assert header["WP_TAG_OPEN"] == records.TAG_OPEN
    assert header["WP_TAG_CLOSE"] == records.TAG_CLOSE
    assert header["WP_TAG_CLOCK"] == records.TAG_CLOCK
    assert records.RECORD.itemsize == 16


def test_final_and_counting_builds_spell_out_their_constants():
    final = hip_cpp.text(**asdict(FINAL))
    header = defines(final)
    assert header["WP_NSEGMENTS"] == 936 and header["WP_LAUNCH"] == 0
    assert header["WP_SEGMENT_LOG2"] == 15 and header["WP_WARPS_PER_CTA"] == 4
    assert header["WP_SEGMENT_MASK"] == 2**15 - 1
    assert header["WP_SEGMENT_BYTES"] == 16 * 2**15
    assert "WP_COUNT_ONLY" not in header
    counting = hip_cpp.text(**asdict(COUNTING))
    constants = counting[: counting.index("// The WeaveProfiler recorder")]
    assert defines(constants) == {"WP_NSEGMENTS": 4096, "WP_LAUNCH": 1, "WP_COUNT_ONLY": 1}


def test_header_uses_wave64_amdgpu_clocks_physical_cu_and_masked_streaming_store():
    text = hip_cpp.header()
    assert "#ifndef WP_RECORDER_HIP_HPP" in text
    assert "(thread & 63u)" in text and "(thread >> 6)" in text
    assert "__builtin_amdgcn_s_memrealtime() * 10ULL" in text
    assert "__builtin_readcyclecounter()" in text
    assert "(xcc << 6) | (se << 4) | cu" in text
    # The anchor keeps the real sparse (xcc, se, cu) identity, marked with WP_AUX_SPARSE,
    # and the decoder ranks the observed ids one-to-one. A guessed in-kernel compression
    # such as min(cu, 4) would alias two distinct physical CUs onto one axis slot (P1).
    assert "return WP_AUX_SPARSE | ((xcc << 6) | (se << 4) | cu);" in text
    assert "#define WP_AUX_SPARSE 0x80000000u" in text
    assert "min(cu" not in text and "(cu < 4u ? cu : 4u)" not in text
    assert records.AUX_SPARSE_PHYSICAL == 0x8000_0000
    # A full segment accumulates every dropped probe, and the launch ticket is atomic so
    # two overlapping launches cannot both claim the recorded one (P1).
    assert "if (cur != WP_INERT && (next & WP_SEGMENT_MASK) == 0u)" in text
    assert "header(WP_SEGMENT_OF_(cur))[3] += 1u;" in text
    assert "const unsigned launch = __atomic_fetch_add(h + 2, 1u, __ATOMIC_RELAXED);" in text
    assert "v_cmp_ne_u32_e64" in text and "s_and_saveexec_b64" in text
    assert "global_store_dwordx4" in text and "off nt" in text
    assert "s_mov_b64 exec" in text
    assert "WP_REC_SYNC(ID) WP_REC(ID)" in text
    assert 'asm volatile("" : : : "memory")' in text
    assert "WP_TAG_OPEN 0x40000000u" in text


def _spec(src: Path) -> ProbeSpec:
    lines = (src / "k_gemm.hip").read_text().splitlines()
    at = next(i for i, row in enumerate(lines, 1) if "float a = out[k];" in row)
    return ProbeSpec.model_validate(
        {
            "kernel": "k_gemm",
            "sources": {"k_gemm.hip": HASH},
            "regions": [
                {"name": "load", "file": "k_gemm.hip", "lines": [at, at]},
                {"name": "mma", "file": "k_gemm.hip", "lines": [at + 1, at + 1]},
            ],
        }
    )


def test_plan_write_and_diff_for_a_hip_kernel(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "k_gemm.hip").write_text(KERNEL)
    plan = inject.plan(_spec(src), src)
    assert plan.frontend == "hip_cpp"
    assert [s.file for s in plan.sites] == ["k_gemm.hip"] * 4
    assert plan.scopes and plan.scopes[0].is_kernel_entry
    assert plan.enclosed_loops == {}

    inject.write(plan, tmp_path / "copy", FINAL)
    text = (tmp_path / "copy" / "k_gemm.hip").read_text()
    assert text.count("#ifndef WP_RECORDER_HIP_HPP") == 1
    assert "#define WP_NSEGMENTS 936u" in text and "#define WP_SEGMENT_LOG2 15" in text
    body = text.split("#endif  // WP_RECORDER_HIP_HPP\n", 1)[1]
    assert body.count("WP_KERNEL_SCOPE();") == 1
    assert body.count("WP_REC(") == 4
    assert "WP_REC(1);" in body and "WP_REC(0x80000002);" in body
    assert "WP_REC(3);" in body and "WP_REC(0x80000004);" in body

    diff = inject.diff(src, tmp_path / "copy", plan)
    added = [row for row in diff.split("\n") if row.startswith("+") and not row.startswith("+++")]
    assert sum("// [the recorder:" in row for row in added) == 1
    assert "+#define WP_NSEGMENTS 936u" in added
    assert not any("WP_RECORDER_HIP_HPP" in row for row in added)

    inject.write(plan, tmp_path / "count", COUNTING)
    counting = (tmp_path / "count" / "k_gemm.hip").read_text()
    assert "#define WP_COUNT_ONLY 1" in counting
    assert counting.split("#endif  // WP_RECORDER_HIP_HPP\n", 1)[1] == body
