"""Finding the compiled files (cuda_cpp) and reading their kernels (nvidia), without a GPU:
a fake cuobjdump prints trimmed disassembly from an sm_90a fatbin."""

import os
from collections import Counter
from pathlib import Path

import pytest

from weaveprof.backends.nvidia import backend as nvidia
from weaveprof.backends.nvidia.backend import Nvidia
from weaveprof.engine.formats import records
from weaveprof.engine.frontends.cuda_cpp import CudaCpp

# Two functions in a fat binary for sm_90a: a reference kernel, and the probed one
# with two probes (lines as cuobjdump -sass prints them on H20, addresses kept).
SASS = """
Fatbin elf code:
================
arch = sm_90a
code version = [1,8]
host = linux
compile_size = 64bit

\tcode for sm_90a
\t\tFunction : _Z3refPf
\t.headerflags\t@"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM90"
        /*0000*/  LDC R1, c[0x0][0x28] ;  /* 0x00000a00ff017b82 */
                                    /* 0x000fe20000000800 */
        /*0010*/  FFMA R2, R2, R3, R4 ;  /* 0x0000000302027223 */
                                    /* 0x000fe20000000004 */
        /*0020*/  EXIT ;  /* 0x000000000000794d */
\t\t..........


\t\tFunction : _ZN7cutlass13device_kernelI1KEEvNT_6ParamsE
\t.headerflags\t@"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM90"
      /*15f0*/  @P0 IMAD.WIDE.U32 R8, R0, 0x10, R8 ;  /* 0x0000001000080825 */
      /*1600*/  @P0 CS2R R4, SR_CLOCKLO ;  /* 0x0000000000040805 */
      /*1610*/  @P0 IMAD.MOV.U32 R6, RZ, RZ, 0x3 ;  /* 0x00000003ff060424 */
      /*1620*/  BSSY B1, 0x1710 ;  /* 0x000000e000017945 */
      /*1630*/  IMAD.MOV.U32 R7, RZ, RZ, RZ ;  /* 0x000000ffff077224 */
      /*1640*/  @P0 IMAD.MOV.U32 R0, RZ, RZ, R24 ;  /* 0x000000ffff000224 */
      /*1650*/  @P0 STG.E.EF.128 desc[UR38][R8.64], R4 ;  /* 0x0000000408000986 */
      /*1660*/  HGMMA.64x128x16.F32.BF16 R24, gdesc[UR4], R24 ;  /* 0x0000000418187df3 */
      /*17d0*/  @P1 CS2R R4, SR_CLOCKLO ;  /* 0x0000000000041805 */
      /*17e0*/  @P1 IMAD.MOV.U32 R6, RZ, RZ, -0x7ffffffc ;  /* 0x80000004ff061424 */
      /*17f0*/  LDC.64 R8, c[0x0][0x600] ;  /* 0x00018000ff087b82 */
      /*1800*/  IMAD.MOV.U32 R7, RZ, RZ, RZ ;  /* 0x000000ffff077224 */
      /*1830*/  @P1 STG.E.EF.128 desc[UR38][R24.64], R4 ;  /* 0x0000000418001986 */
      /*1840*/  HGMMA.64x128x16.F32.BF16 R24, gdesc[UR4], R24 ;  /* 0x0000000418187df3 */
      /*1850*/  UTMALDG.2D [UR8], [UR4] ;  /* 0x00000008040075b4 */
      /*1860*/  EXIT ;  /* 0x000000000000794d */
\t\t..........
"""

USAGE = """
Fatbin elf code:
================
arch = sm_90a
code version = [1,8]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:0
 Function _Z3refPf:
  REG:16 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:540 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN7cutlass13device_kernelI1KEEvNT_6ParamsE:
  REG:168 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:1664 TEXTURE:0 SURFACE:0 SAMPLER:0
"""

# Stands in for cuobjdump: prints the text above for a file named prog, says a
# host-only file has no device code, and fails on anything else.
FAKE = """#!/bin/sh
case "$2" in
  */prog) [ "$1" = -sass ] && cat "{sass}" || cat "{usage}" ;;
  */host.o) echo "cuobjdump info    : File '$2' does not contain device code" >&2; exit 255 ;;
  *) echo "cuobjdump fatal   : Could not open input file '$2'" >&2; exit 1 ;;
esac
"""


@pytest.fixture
def fake_cuobjdump(tmp_path, monkeypatch):
    (tmp_path / "sass.txt").write_text(SASS)
    (tmp_path / "usage.txt").write_text(USAGE)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = FAKE.format(sass=tmp_path / "sass.txt", usage=tmp_path / "usage.txt")
    (bin_dir / "cuobjdump").write_text(script)
    (bin_dir / "cuobjdump").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


def test_each_function_with_its_resources_instructions_and_probe_tags(tmp_path, fake_cuobjdump):
    ref, probed = Nvidia().read_binaries([tmp_path / "host.o", tmp_path / "prog"])
    assert (ref.name, ref.arch, ref.registers, ref.shared, ref.probes) == (
        "_Z3refPf",
        "sm_90a",
        16,
        0,
        frozenset(),
    )
    assert ref.instructions == {"LDC": 1, "FFMA": 1, "EXIT": 1}
    assert probed.name == "_ZN7cutlass13device_kernelI1KEEvNT_6ParamsE"
    assert (probed.registers, probed.shared, probed.file) == (168, 1024, tmp_path / "prog")
    # The end bit prints as a negative literal: -0x7ffffffc is 0x80000004.
    assert probed.probes == frozenset({0x3, 0x8000_0004})
    assert probed.instructions["HGMMA"] == 2 and probed.instructions["UTMALDG"] == 1
    assert probed.instructions["STG"] == 2


def test_a_file_cuobjdump_cannot_read_is_an_error(tmp_path, fake_cuobjdump):
    with pytest.raises(RuntimeError, match="Could not open"):
        Nvidia().read_binaries([tmp_path / "other"])


def test_a_tag_register_written_by_something_else_is_not_read_as_a_tag():
    body = [
        "IMAD.MOV.U32 R6, RZ, RZ, 0x9",
        "IADD3 R6, R6, 0x1, RZ",  # computed, not a literal: the tag is unknown
        "STG.E.EF.128 desc[UR38][R8.64], R4",
        "MOV R14, 0x5",
        "STG.E.EF.128 desc[UR38][R8.64], R12",
    ]
    assert nvidia._tags(body) == frozenset({0x5})


def test_the_entry_and_exit_anchors_tags_are_read_from_their_plain_stores():
    """The recorder's anchors are generic 16-byte stores: only the anchors' own tags
    are kept from such stores, not the clock record's that follows, nor a user's store."""
    body = [
        "IMAD.MOV.U32 R18, RZ, RZ, 0x40000000",
        "IMAD.MOV.U32 R20, RZ, RZ, R6",
        "IMAD.MOV.U32 R22, RZ, RZ, 0x10000000",
        "IMAD.MOV.U32 R23, RZ, RZ, RZ",
        "VIADD R0, R0, 0x3",
        "ST.E.128 desc[UR18][R10.64], R16",
        "ST.E.128 desc[UR18][R2.64+0x10], R20",
        "IMAD.MOV.U32 R14, RZ, RZ, 0x8000000",
        "ST.E.128 desc[UR18][R4.64], R12",
        "IMAD.MOV.U32 R18, RZ, RZ, 0x10000000",
        "ST.E.128 desc[UR18][R4.64+0x10], R16",
        "MOV R30, 0x7",
        "ST.E.128 desc[UR4][R8.64], R28",  # the user's: not the recorder's tag
    ]
    assert nvidia._tags(body) == frozenset({records.TAG_OPEN, records.TAG_CLOSE})


def test_a_users_store_of_2_0f_is_not_an_entry_anchor():
    """0x40000000 is 2.0f: alone, without the clock record's store right after it,
    a plain store of it is not an anchor."""
    body = [
        "IMAD.MOV.U32 R18, RZ, RZ, 0x40000000",
        "ST.E.128 desc[UR4][R10.64], R16",
        "FADD R1, R1, R2",
        "MOV R30, 0x7",
        "ST.E.128 desc[UR4][R8.64], R28",
    ]
    assert nvidia._tags(body) == frozenset()


def test_a_tag_copied_from_a_uniform_register_is_read():
    """The compiler sometimes loads the literal into a uniform register first (UMOV URk, lit)."""
    body = [
        "UMOV UR15, 0x40000000",
        "UMOV UR16, 0x10000000",
        "MOV R18, UR15",
        "IMAD.U32 R22, RZ, RZ, UR16",
        "ST.E.128 desc[UR18][R10.64], R16",
        "ST.E.128 desc[UR18][R2.64+0x10], R20",
        "UMOV UR5, 0x3",
        "IMAD.MOV.U32 R6, RZ, RZ, UR5",
        "STG.E.EF.128 desc[UR38][R8.64], R4",
    ]
    assert nvidia._tags(body) == frozenset({records.TAG_OPEN, 0x3})


def test_the_compiled_files_that_name_the_kernel_are_found(tmp_path):
    """ELF files and fat binaries in the copy and its HOME that hold the name; not
    sources, not files without it, not links."""
    copy, home = tmp_path / "copy", tmp_path / "home"
    (copy / "build").mkdir(parents=True)
    (home / ".cache/jit").mkdir(parents=True)
    elf, fat = b"\x7fELF" + b"\0" * 60, b"\x50\xed\x55\xba" + b"\0" * 60
    (copy / "build/prog").write_bytes(elf + b"_Z6matmulPf" + b"\0" * 10)
    (copy / "build/other.o").write_bytes(elf + b"_Z5otherPf")
    (copy / "matmul.cu").write_text("__global__ void matmul(float *x) {}")
    (home / ".cache/jit/kernel.fatbin").write_bytes(fat + b"_Z6matmulPf")
    (copy / "linked").symlink_to(copy / "build/prog")
    found = CudaCpp().find_binaries(copy, home, "matmul")
    assert found == [copy / "build/prog", home / ".cache/jit/kernel.fatbin"]
    assert CudaCpp().find_binaries(copy, tmp_path / "no_home", "matmul") == [copy / "build/prog"]


def test_a_name_across_two_reads_is_found(tmp_path, monkeypatch):
    from weaveprof.engine.frontends import cuda_cpp

    monkeypatch.setattr(cuda_cpp, "_CHUNK", 8)
    (tmp_path / "prog").write_bytes(b"\x7fELF" + b"ab_Z6matmulPf")  # the name spans the edge
    assert cuda_cpp._holds(Path(tmp_path / "prog"), b"matmul")


# A loop with a probe in it, as cuobjdump prints one: the backward branch at the end
# jumps to the top, and the probe is one clock read, the literal that is its tag, and
# the store of the record. Addresses are kept, because the branch's target is one.
LOOP_SASS = """
\tcode for sm_90a
\t\tFunction : _Z4loopPf
        /*0000*/  LDC R1, c[0x0][0x28] ;
        /*0010*/  STL [R1+0x10], R20 ;
        /*0020*/  CS2R R4, SR_CLOCKLO ;
        /*0030*/  IMAD.MOV.U32 R6, RZ, RZ, 0x7 ;
        /*0040*/  STL [R1+0x20], R21 ;
        /*0050*/  STG.E.EF.128 desc[UR38][R8.64], R4 ;
        /*0060*/  FFMA R2, R2, R3, R4 ;
        /*0070*/  LDL R9, [R1+0x10] ;
        /*0080*/  @!P0 BRA 0x20 ;
        /*0090*/  EXIT ;
\t\t..........
"""


def code_of(sass: str) -> tuple:
    """The instructions of the one function in `sass`, as the reader builds them."""
    ((_arch, _name, body, addresses),) = nvidia._functions(sass)
    return nvidia._code(body, addresses, nvidia._mnemonics(body))


def test_an_instruction_says_whether_a_branch_jumps_back_over_it():
    """The branch at 0x80 goes back to 0x20, so everything from there to it is in the
    loop; what is before and after is not. An over-approximation on purpose (`_loop_spans`
    says why and which way it errs)."""
    code = code_of(LOOP_SASS)
    assert [op.mnemonic for op in code] == [
        "LDC", "STL", "CS2R", "IMAD", "STL", "STG", "FFMA", "LDL", "BRA", "EXIT"
    ]
    assert [op.in_loop for op in code] == [
        False, False, True, True, True, True, True, True, True, False
    ]


def test_a_probes_own_instructions_run_from_its_clock_read_to_one_past_its_store():
    """A probe's window runs from its clock read to one past its store. The stack write at
    0x40 is inside it and belongs to that probe; 0x10 is before the clock read."""
    code = code_of(LOOP_SASS)
    assert [op.probe for op in code] == [None, None, 7, 7, 7, 7, 7, None, None, None]


def test_a_record_store_with_no_clock_read_in_sight_is_no_probe_window():
    """Then it is not this engine's probe, or the compiler moved the two apart beyond
    the lookback: either way, nothing may be attributed to a declaration from it."""
    body = ["FFMA R2, R2, R3, R4"] * 40 + [
        "IMAD.MOV.U32 R6, RZ, RZ, 0x7",
        "STG.E.EF.128 desc[UR38][R8.64], R4",
    ]
    addresses = [0x10 * i for i in range(len(body))]
    code = nvidia._code(body, addresses, nvidia._mnemonics(body))
    assert {op.probe for op in code} == {None}


def test_the_probed_kernels_instructions_come_back_in_order_with_its_probes(
    tmp_path, fake_cuobjdump
):
    """Through the reader itself, on the disassembly a real run produced: one Op per
    instruction, the histogram counting the same mnemonics, and each probe's own
    instructions carrying its tag."""
    _ref, probed = Nvidia().read_binaries([tmp_path / "prog"])
    assert len(probed.code) == sum(probed.instructions.values())
    assert Counter(op.mnemonic for op in probed.code) == probed.instructions
    assert {op.probe for op in probed.code} == {None, 0x3, 0x8000_0004}
    # No branch in that disassembly, so nothing is in a loop: the flags would attribute
    # the probes' instructions all the same, and say they are not in a loop.
    assert not any(op.in_loop for op in probed.code)
    windows = [op.probe for op in probed.code if op.probe == 0x3]
    assert len(windows) == 7  # the clock read, the store, and what the compiler put between


def test_nvidia_hardware_isolates_metric_ids_by_type_id_and_uses_nan_mask(tmp_path):
    """Per-(typeId, metricName) isolation prevents cross-table metricId collisions, and
    missing or partial component samples remain NaN instead of fabricating 0.0%."""
    import sqlite3

    import numpy as np

    from weaveprof import backends as platforms
    from weaveprof.engine import decode

    db_path = tmp_path / "metrics.sqlite"
    gpu4, gpu6, other_type = 0x104, 0x106, 0x204
    h20 = platforms.load("h20")
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE TARGET_INFO_GPU_METRICS"
            " (typeId INTEGER, metricId INTEGER, metricName TEXT)"
        )
        db.execute(
            "CREATE TABLE GPU_METRICS"
            " (timestamp INTEGER, typeId INTEGER, metricId INTEGER, value REAL)"
        )
        # Same metric names map to DIFFERENT metricIds across GPU4, GPU6, and unrelated other_type!
        db.executemany(
            "INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?, ?, ?)",
            [
                (gpu4, 1, "SMs Active [Throughput %]"),
                (gpu4, 2, "DRAM Read Bandwidth [Throughput %]"),
                (gpu4, 3, "DRAM Write Bandwidth [Throughput %]"),
                (gpu4, 4, "Tensor Active [Throughput %]"),  # declared, 0 samples recorded
                (gpu6, 41, "SMs Active [Throughput %]"),
                (gpu6, 42, "DRAM Read Bandwidth [Throughput %]"),
                (gpu6, 43, "DRAM Write Bandwidth [Throughput %]"),
                (other_type, 99, "DRAM Read Bandwidth [Throughput %]"),
                (other_type, 98, "One Other Metric"),
            ],
        )
        db.executemany(
            "INSERT INTO GPU_METRICS VALUES (?, ?, ?, ?)",
            [
                # GPU4: t=1000 complete; t=1005 missing DRAM Write; t=1010 complete; Tensor absent.
                (1000, gpu4, 1, 50.0),
                (1000, gpu4, 2, 10.0),
                (1000, gpu4, 3, 15.0),
                (1005, gpu4, 1, 60.0),
                (1005, gpu4, 2, 12.0),  # DRAM Write intentionally missing at t=1005
                (1010, gpu4, 1, 70.0),
                (1010, gpu4, 2, 20.0),
                (1010, gpu4, 3, 25.0),
                # GPU6: distinct metricIds (41/42/43)
                (1000, gpu6, 41, 80.0),
                (1000, gpu6, 42, 30.0),
                (1000, gpu6, 43, 10.0),
                # Unrelated non-source typeId with colliding metricName -> different metricId
                (1000, other_type, 99, 1.0),
            ],
        )
    hw = nvidia._hardware(db_path, h20, [(4, "GPU-aaaa"), (6, "GPU-bbbb")])
    assert hw is not None
    s4 = hw.samples[4]
    assert s4["time"].tolist() == [1000, 1005, 1010]
    assert s4["sm_active_pct"].tolist() == [50.0, 60.0, 70.0]
    # t=1005 lacked DRAM Write -> must stay NaN (not 12.0 or 0.0)!
    assert s4["memory_bw_pct"][0] == 25.0
    assert np.isnan(s4["memory_bw_pct"][1])
    assert s4["memory_bw_pct"][2] == 45.0
    # Declared Tensor Active with 0 rows stays all-NaN and aggregates to None.
    assert np.isnan(s4["tensor_active_pct"]).all()
    assert decode._curve_stats(s4["tensor_active_pct"]) is None
    assert decode._curve_stats(s4["memory_bw_pct"]) == {"mean": 35.0, "peak": 45.0}
    assert "tensor_active_pct" in hw.missing
    # GPU6 used its own isolated metricIds (41/42/43) without colliding with GPU4/other_type.
    s6 = hw.samples[6]
    assert s6["sm_active_pct"].tolist() == [80.0]
    assert s6["memory_bw_pct"].tolist() == [40.0]


def test_cuobjdump_family_arch_sm100f_keeps_header_and_matches_res_usage(tmp_path, monkeypatch):
    """`arch = sm_100f` / `arch = sm_90a` headers are preserved over trailing `code for sm_100` /
    `code for sm_90`, and unique base-arch fallback resolves standalone `code for sm_100`."""
    multi_sass = """
Fatbin elf code:
================
arch = sm_90a
code version = [1,8]
host = linux
compile_size = 64bit

\tcode for sm_90
\t\tFunction : _Z1kPf
        /*0000*/  FFMA R2, R2, R3, R4 ;
        /*0010*/  EXIT ;

Fatbin elf code:
================
arch = sm_100f
code version = [1,8]
host = linux
compile_size = 64bit

\tcode for sm_100
\t\tFunction : _Z1kPf
        /*0000*/  FFMA R2, R2, R3, R4 ;
        /*0010*/  EXIT ;
"""
    multi_usage = """
Fatbin elf code:
================
arch = sm_90a
Resource usage:
 Function _Z1kPf:
  REG:128 STACK:0 SHARED:0 LOCAL:0

Fatbin elf code:
================
arch = sm_100f
Resource usage:
 Function _Z1kPf:
  REG:96 STACK:0 SHARED:512 LOCAL:0
"""
    monkeypatch.setattr(
        nvidia,
        "_cuobjdump",
        lambda opt, _file: multi_sass if opt == "-sass" else multi_usage,
    )
    insts = Nvidia().read_binaries([tmp_path / "prog"])
    assert [(i.arch, i.name, i.registers, i.shared) for i in insts] == [
        ("sm_90a", "_Z1kPf", 128, 0),
        ("sm_100f", "_Z1kPf", 96, 512),
    ]

    # Standalone `code for sm_100` (no `arch =` header) resolves uniquely to `arch = sm_100f`.
    code_only_sass = """
\tcode for sm_100
\t\tFunction : _Z1kPf
        /*0000*/  EXIT ;
"""
    sm100f_only_usage = """
arch = sm_100f
Resource usage:
 Function _Z1kPf:
  REG:64 STACK:0 SHARED:256 LOCAL:0
"""
    monkeypatch.setattr(
        nvidia,
        "_cuobjdump",
        lambda opt, _file: code_only_sass if opt == "-sass" else sm100f_only_usage,
    )
    (fb_inst,) = Nvidia().read_binaries([tmp_path / "prog"])
    assert (fb_inst.arch, fb_inst.registers, fb_inst.shared) == ("sm_100", 64, 256)

    # Ambiguous base-arch candidates (`sm_100a` and `sm_100f`) still raise ValueError.
    ambig_usage = sm100f_only_usage + """
arch = sm_100a
Resource usage:
 Function _Z1kPf:
  REG:80 STACK:0 SHARED:0 LOCAL:0
"""
    monkeypatch.setattr(
        nvidia,
        "_cuobjdump",
        lambda opt, _file: code_only_sass if opt == "-sass" else ambig_usage,
    )
    with pytest.raises(ValueError, match="ambiguous.*_Z1kPf"):
        Nvidia().read_binaries([tmp_path / "prog"])

    # Mixed tables with (None, k): named same-base candidates take precedence over (None, k).
    mixed1 = {(None, "_Z1kPf"): (9, 9), ("sm_100", "_Z1kPf"): (40, 40)}
    assert nvidia._lookup_resources(mixed1, "sm_100f", "_Z1kPf") == (40, 40)

    mixed2 = {
        (None, "_Z1kPf"): (9, 9),
        ("sm_100", "_Z1kPf"): (40, 40),
        ("sm_100a", "_Z1kPf"): (60, 60),
    }
    with pytest.raises(ValueError, match="ambiguous"):
        nvidia._lookup_resources(mixed2, "sm_100f", "_Z1kPf")

    # (None, k) fallback still applies when no named same-base candidate exists.
    other_base = {(None, "_Z1kPf"): (9, 9), ("sm_90a", "_Z1kPf"): (128, 0)}
    assert nvidia._lookup_resources(other_base, "sm_100f", "_Z1kPf") == (9, 9)


def test_reordered_anchor_clock_before_open_or_close_is_recognized():
    """When the compiler schedules TAG_CLOCK's ST.E.128 ahead of TAG_OPEN/TAG_CLOSE within
    `_PAIR_GAP`, `_tags()` still detects both anchor tags while ignoring distant pairs."""
    body = [
        "IMAD.MOV.U32 R22, RZ, RZ, 0x10000000",  # TAG_CLOCK
        "IMAD.MOV.U32 R18, RZ, RZ, 0x40000000",  # TAG_OPEN
        "ST.E.128 desc[UR18][R2.64+0x20], R20",  # TAG_CLOCK stored first
        "ST.E.128 desc[UR18][R10.64+0x10], R16",  # TAG_OPEN stored second
        "FFMA R2, R2, R3, R4",
        "IMAD.MOV.U32 R14, RZ, RZ, 0x10000000",  # TAG_CLOCK
        "ST.E.128 desc[UR18][R4.64+0x20], R12",  # TAG_CLOCK stored first
        "IMAD.MOV.U32 R18, RZ, RZ, 0x8000000",  # TAG_CLOSE
        "ST.E.128 desc[UR18][R4.64+0x10], R16",  # TAG_CLOSE stored second
    ]
    assert nvidia._tags(body) == frozenset({records.TAG_OPEN, records.TAG_CLOSE})

    # Separated beyond _PAIR_GAP (more than 4 instructions between stores) -> not an anchor.
    too_far = [
        "IMAD.MOV.U32 R22, RZ, RZ, 0x10000000",
        "ST.E.128 desc[UR18][R2.64+0x20], R20",
        "FFMA R2, R2, R3, R4",
        "FFMA R2, R2, R3, R4",
        "FFMA R2, R2, R3, R4",
        "FFMA R2, R2, R3, R4",
        "IMAD.MOV.U32 R18, RZ, RZ, 0x40000000",
        "ST.E.128 desc[UR18][R10.64+0x10], R16",
    ]
    assert nvidia._tags(too_far) == frozenset()
