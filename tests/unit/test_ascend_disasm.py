"""Unit tests for Ascend `.aicore_binary` ELF disassembly and probe-tag scanning."""

from __future__ import annotations

import struct

from weaveprof.backends.ascend import _disasm


def test_parse_disassembly_rejects_not_available_and_marks_back_edge_loops() -> None:
    sample = """\
0000000000000000 <good_fn>:
       0: 01 02 03 04\tcube_mmad.f16 r0, r1
       4: 05 06 07 08\tb 0x0

0000000000000010 <bad_col2>:
      10: 00 00 00 00\t<not available>
"""
    parsed = _disasm._parse_disassembly(sample)
    assert list(parsed) == ["good_fn"]
    counts, ops = parsed["good_fn"]
    assert counts == {"cube_mmad": 1, "b": 1}
    assert len(ops) == 2 and all(op.in_loop for op in ops)


def test_scan_tags_rejects_bare_immediates_preserves_polarity_and_recovers_open() -> None:
    # Astra P0 #2: a standalone MOV_IMM16 word MUST NOT fabricate probe tags.
    assert _disasm._scan_tags(struct.pack("<I", 0x0700002A)) == frozenset()
    assert _disasm._scan_tags(struct.pack("<III", 0x0700002A, 0x0, 0x0)) == frozenset()

    # Exact dav-c220 sequences captured from `bisheng --npu-arch=dav-2201`:
    # 1) WP_TAG_OPEN (0x40000000): movz r10,0; get_sys_cnt; st64 [0x50]; movk r10,0x4000<<16; st32
    open_seq = struct.pack(
        "<IIIII", 0x07140000, 0x04909000, 0x025002A0, 0x07554000, 0x09909509
    )
    assert _disasm._scan_tags(open_seq) == frozenset({0x40000000})

    # 2) WP_REC(1u): start tag ONLY — MUST NOT fabricate end tag 0x80000001.
    start_seq = struct.pack("<IIII", 0x07120001, 0x04907000, 0x025002A0, 0x09907489)
    assert _disasm._scan_tags(start_seq) == frozenset({1})

    # 3) WP_REC(7u | 0x80000000u): end tag ONLY — MUST NOT fabricate start tag 7.
    end_seq = struct.pack(
        "<IIIII", 0x07100007, 0x04867000, 0x024602A0, 0x07518000, 0x09867409
    )
    assert _disasm._scan_tags(end_seq) == frozenset({0x80000007})

    # 4) Upper 32 bits from shift-32 MOVK truncate to the 32-bit value actually stored (0x2A).
    trunc_seq = struct.pack(
        "<IIIII", 0x04000000, 0x020002A0, 0x0700002A, 0x07810001, 0x09400000
    )
    assert _disasm._scan_tags(trunc_seq) == frozenset({0x2A})


def test_elf_functions_extracts_named_text_symbol() -> None:
    """Minimal 64-bit little-endian ELF with .text, .symtab, .strtab, .shstrtab."""
    text_body = struct.pack("<II", (0x07 << 24) | 0x0005, 0x12345678)
    strtab = b"\x00my_kernel\x00"
    shstrtab = b"\x00.text\x00.symtab\x00.strtab\x00.shstrtab\x00"
    sym0 = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
    # STT_FUNC = 2, shndx = 1 (.text), st_value = 0x1000, st_size = len(text_body)
    sym1 = struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0x1000, len(text_body))
    symtab = sym0 + sym1

    off_text = 64
    off_sym = off_text + len(text_body)
    off_str = off_sym + len(symtab)
    off_shstr = off_str + len(strtab)
    shoff = off_shstr + len(shstrtab)

    ehdr = bytearray(64)
    ehdr[:4] = b"\x7fELF"
    struct.pack_into("<Q", ehdr, 0x28, shoff)
    struct.pack_into("<HHH", ehdr, 0x3A, 64, 5, 4)

    def shdr(name_off: int, addr: int, off: int, size: int, entsize: int = 0) -> bytes:
        return struct.pack("<IIQQQQIIQQ", name_off, 0, 0, addr, off, size, 0, 0, 0, entsize)

    shdrs = b"".join(
        [
            shdr(0, 0, 0, 0),
            shdr(1, 0x1000, off_text, len(text_body)),
            shdr(7, 0, off_sym, len(symtab), 24),
            shdr(15, 0, off_str, len(strtab)),
            shdr(23, 0, off_shstr, len(shstrtab)),
        ]
    )
    elf = bytes(ehdr) + text_body + symtab + strtab + shstrtab + shdrs
    funcs = _disasm._elf_functions(elf)
    assert funcs == [("my_kernel", text_body)]
