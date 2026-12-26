"""Unit tests for the Ascend C recorder text generator and AST frontend."""

import hashlib
from pathlib import Path

import pytest

from weaveprof.backends.runtimes import ascend_c as recorder
from weaveprof.engine import frontends
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.probe import ProbeSpec, Region
from weaveprof.engine.frontends.ascend_c import AscendC, _buffer_argument
from weaveprof.engine.frontends.base import RecorderConstants

SAMPLE_ASC = """\
__global__ __aicore__ void demo_gemm(__gm__ uint64_t *wp_buf, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    uint32_t acc = 0;
    for (uint32_t i = 0; i < n; ++i) {
        acc += i;
    }
    (void)wp_buf;
    (void)acc;
}
"""

SAMPLE_HOMO_AIV = """\
__global__ __aicore__ void vec_add(__gm__ uint64_t *wp_buf, __gm__ float *x) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    x[0] = 1.0f;
    (void)wp_buf;
}
"""


def test_for_sources_selects_ascend_c_only_for_asc_suffix():
    assert frontends.for_sources(["kernel.asc"]).name == "ascend_c"
    assert frontends.for_sources(["kernel.cu"]).name == "cuda_cpp"
    assert frontends.for_sources(["kernel.hip"]).name == "hip_cpp"


def test_recorder_text_emits_mix_and_counting_macros():
    counting_txt = recorder.text(
        counting=True, n_segments=192, launch=0, segment_log2=0, warps_per_cta=3,
    )
    assert "#define WP_COUNT_ONLY 1" in counting_txt
    assert "#define WP_MIX 1" in counting_txt
    assert "#define WP_MIX_AIV 2u" in counting_txt
    assert "#define WP_WARPS_PER_CTA 3u" in counting_txt

    final_txt = recorder.text(
        counting=False, n_segments=60, launch=1, segment_log2=13, warps_per_cta=3,
    )
    assert "#define WP_COUNT_ONLY" not in final_txt
    assert "#define WP_SEGMENT_LOG2 13" in final_txt
    assert "#define WP_SEGMENT_BYTES 131072" in final_txt
    assert "dcci(wp_buf_ptr, ENTIRE_DATA_CACHE, CACHELINE_OUT);" in final_txt
    scope = final_txt.split("struct KernelScope", 1)[1]
    assert scope.index("get_sys_cnt()") < scope.index("launch = h[2]")
    close = scope.split("~KernelScope()", 1)[1]
    assert close.index("pipe_barrier(PIPE_ALL)") < close.index("WP_TAG_CLOSE")
    assert close.index("WP_TAG_CLOSE") < close.index("dcci(")
    assert "WP_AIV_BASE" in final_txt


def test_buffer_argument_requires_designated_pointer_and_rejects_ordinary_inputs():
    assert _buffer_argument(SAMPLE_ASC.encode(), "demo_gemm") == "wp_buf"
    # Astra P0 #1: ordinary kernel pointer `x` or non-pointer scalar MUST be rejected.
    with pytest.raises(Rejected) as ord_exc:
        _buffer_argument(
            b"__global__ __aicore__ void k(__gm__ uint64_t *x, uint32_t n) { return; }", "k"
        )
    assert ord_exc.value.problems[0].who == "agent"
    assert "not an explicitly designated recorder buffer" in ord_exc.value.problems[0].what

    with pytest.raises(Rejected) as val_exc:
        _buffer_argument(b"__global__ void k(uint64_t wp_buf) { return; }", "k")
    assert "not a pointer" in val_exc.value.problems[0].what

    # Comments MUST NOT fool pointer or identifier validation.
    with pytest.raises(Rejected):
        _buffer_argument(b"__global__ void k(uint64_t /* bytes */ wp_buf) { return; }", "k")
    with pytest.raises(Rejected):
        _buffer_argument(
            b"__global__ void k(__gm__ uint64_t *x /* wp_buf */) { return; }", "k"
        )

    with pytest.raises(Rejected):
        _buffer_argument(b"__global__ void empty_k() { return; }", "empty_k")


def test_ascend_c_frontend_plans_and_writes_wp_buf_aiv_base_and_homogeneous_lanes(
    tmp_path: Path,
):
    src_dir = tmp_path / "src"
    copy_dir = tmp_path / "copy"
    src_dir.mkdir()
    copy_dir.mkdir()
    src_file = src_dir / "demo.asc"
    src_file.write_text(SAMPLE_ASC, encoding="utf-8")
    digest = hashlib.sha256(src_file.read_bytes()).hexdigest()

    probe = ProbeSpec(
        kernel="demo_gemm",
        sources={"demo.asc": f"sha256:{digest}"},
        regions=(
            Region(
                name="loop_body", file="demo.asc", lines=(5, 5), role="gemm", category="compute"
            ),
        ),
    )
    fe = AscendC()
    plan = fe.plan(probe, src_dir)
    fe.write(
        plan, copy_dir,
        RecorderConstants(
            counting=False, n_segments=60, launch=0, segment_log2=12, warps_per_cta=3,
        ),
        unit_group_starts=(0, 20),
    )
    out = (copy_dir / "demo.asc").read_text(encoding="utf-8")
    assert "#define WP_BUF wp_buf" in out
    assert "#define WP_AIV_BASE 20u" in out
    assert "#define WP_MIX 1" in out
    assert "WP_KERNEL_SCOPE();" in out

    # Homogeneous AIV-only kernel MUST drop WP_MIX and keep 1 lane per block.
    homo_file = src_dir / "vec.asc"
    homo_file.write_text(SAMPLE_HOMO_AIV, encoding="utf-8")
    h_digest = hashlib.sha256(homo_file.read_bytes()).hexdigest()
    h_probe = ProbeSpec(
        kernel="vec_add",
        sources={"vec.asc": f"sha256:{h_digest}"},
        regions=(Region(name="add", file="vec.asc", lines=(3, 3), role="vec", category="compute"),),
    )
    h_plan = fe.plan(h_probe, src_dir)
    fe.write(
        h_plan, copy_dir,
        RecorderConstants(
            counting=True, n_segments=60, launch=0, segment_log2=0, warps_per_cta=3,
        ),
        unit_group_starts=(0, 20),
    )
    h_out = (copy_dir / "vec.asc").read_text(encoding="utf-8")
    assert "#define WP_WARPS_PER_CTA 1u" in h_out
    assert "#define WP_MIX 1" not in h_out
    assert "#define WP_AIV_BASE 20u" in h_out
