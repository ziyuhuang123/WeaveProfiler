"""Finding the compiled files (cuda_cpp) and reading their kernels (nvidia), without a GPU:
a fake cuobjdump prints trimmed disassembly from an sm_90a fatbin."""

import os
from collections import Counter
from pathlib import Path

import pytest

from weaveprof.formats import records
from weaveprof.frontends.cuda_cpp import CudaCpp
from weaveprof.platforms import nvidia
from weaveprof.platforms.nvidia import Nvidia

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


def test_explicit_binary_resolves_relative_home_and_absolute_and_rejects_missing(tmp_path):
    """When `run.json:/binary` is set, resolve relative (copy -> home) or absolute path first
    and reject missing/blank paths with a clear pointer to `run.json:/binary`."""
    from weaveprof.formats.feedback import Rejected

    copy, home = tmp_path / "copy", tmp_path / "home"
    (copy / "build").mkdir(parents=True)
    (home / ".cache").mkdir(parents=True)
    prog = copy / "build/libcustom.so"
    jit = home / ".cache/jit.fatbin"
    abs_bin = tmp_path / "external.so"
    for target in (prog, jit, abs_bin):
        target.write_bytes(b"\x7fELF" + b"\0" * 32)

    fe = CudaCpp()
    assert fe.find_binaries(copy, home, "matmul", binary="build/libcustom.so") == [prog]
    assert fe.find_binaries(copy, home, "matmul", binary=".cache/jit.fatbin") == [jit]
    assert fe.find_binaries(copy, home, "matmul", binary=str(abs_bin)) == [abs_bin]

    for bad in ("build/does_not_exist.so", "   "):
        with pytest.raises(Rejected) as caught:
            fe.find_binaries(copy, home, "matmul", binary=bad)
        (problem,) = caught.value.problems
        assert problem.where == "run.json:/binary" and problem.who == "agent"


def test_a_name_across_two_reads_is_found(tmp_path, monkeypatch):
    from weaveprof.frontends import cuda_cpp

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
