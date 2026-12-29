"""CANN 9.2 dav-c310 disassembly and on-device probe-store fixtures."""

import struct
from contextlib import nullcontext
from pathlib import Path

from weaveprof.backends.ascend import _disasm

# Clock -> low-word store -> shift -> high-word/tag pair on dav-c310.
START = [0x02908880, 0x03907000, 0x025002A0, 0x07120003, 0x09907489]
END = [0x02908880, 0x07140002, 0x07558000, 0x03909000, 0x025002A0, 0x09909509]


def words(seq):
    return struct.pack(f"<{len(seq)}I", *seq)


def test_c310_probe_requires_clock_and_same_record_base():
    assert _disasm._c310_tags(words(START + END)) == {3, 0x80000002}
    assert not _disasm._c310_tags(words([START[i] for i in [0, 2, 1, 3, 4]]))
    assert not _disasm._c310_tags(words([*START[:3], 0x07100001, *START[3:]]))
    assert not _disasm._c310_tags(words(START[1:]))
    assert not _disasm._c310_tags(words(START[:1] + START[2:]))
    assert not _disasm._c310_tags(words([*START[:-1], 0x09908489]))
    assert not _disasm._c310_tags(words([*START[:-1], 0x40000012, START[-1]]))


def test_c310_elf_matches_local_objdump_symbol(tmp_path: Path, monkeypatch):
    device = tmp_path / "device.elf"
    header = bytearray(64)
    header[:4] = b"\x7fELF"
    struct.pack_into("<I", header, 48, 0x9A0000)
    device.write_bytes(header)
    monkeypatch.setattr(_disasm, "_ccec_tool", lambda tool: tool)
    monkeypatch.setattr(_disasm, "_device_elf_path", lambda *a: nullcontext(device))
    monkeypatch.setattr(_disasm, "_elf_functions", lambda b: [("hop_mix_aic", words(START))])
    dis = "0000000000000000 <hop_mix_aic$local>:\n  0:\tc104208c\tFIX_L0C_TO_UB.f32\t[X2]"
    monkeypatch.setattr(_disasm, "_disassemble", lambda *a: _disasm._parse_disassembly(dis))
    inst, = _disasm.read_binaries([device])
    assert inst.arch == "dav-c310" and inst.probes == {3}
    assert inst.instructions == {"FIX_L0C_TO_UB": 1}
    struct.pack_into("<I", header, 48, 0x990000)
    device.write_bytes(header)
    assert not _disasm.read_binaries([device])
