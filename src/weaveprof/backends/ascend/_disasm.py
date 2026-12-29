"""Ascend `.aicore_binary` ELF function-bounds extraction, disassembly, and probe scanning."""

from __future__ import annotations

import re
import struct
import subprocess
import tempfile
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

from weaveprof.backends.ascend._devices import _ccec_tool
from weaveprof.engine.model import Instance, Op

_TAG_OPEN = 0x40000000
_TAG_CLOSE = 0x08000000
_TAG_CLOCK = 0x10000000
_SYS_TAGS = frozenset({_TAG_OPEN, _TAG_CLOSE, _TAG_CLOCK})
_FUNC_HEAD = re.compile(r"^([0-9a-f]+)\s+<(.+)>:\s*$")
_INSN_LINE = re.compile(r"^\s*([0-9a-f]+):\s+(.*)$")
_BRANCH_TARGET = re.compile(r"\b0x([0-9a-f]+)\b")


@contextmanager
def _device_elf_path(file: Path, objcopy: str | None):
    if objcopy is None:
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="weaveprof-dev-") as tmp:
        dest = Path(tmp) / "device.elf"
        done = subprocess.run(
            [objcopy, "-O", "binary", "--only-section=.aicore_binary", str(file), str(dest)],
            capture_output=True, text=True,
        )
        if done.returncode != 0 or not dest.is_file():
            yield None
            return
        yield dest if dest.read_bytes()[:4] == b"\x7fELF" else None


def _elf_sections(data: bytes) -> tuple[list[tuple], list[str]]:
    if len(data) < 64:
        return [], []
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    entsize, num, strndx = struct.unpack_from("<HHH", data, 0x3A)
    secs = [
        struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * entsize)
        for i in range(num) if shoff + i * entsize + 64 <= len(data)
    ]
    if strndx >= len(secs):
        return [], []
    sh = secs[strndx]
    names = data[sh[4] : sh[4] + sh[5]]
    return secs, [names[s[0] : names.find(b"\0", s[0])].decode(errors="replace") for s in secs]


def _elf_functions(data: bytes) -> list[tuple[str, bytes]]:
    secs, names = _elf_sections(data)
    by = dict(zip(names, secs, strict=True))
    if not {".text", ".symtab", ".strtab"} <= by.keys():
        return []
    t = by[".text"]
    base, start, size = t[3], t[4], t[5]
    text, text_index = data[start : start + size], names.index(".text")
    st, ss = by[".symtab"], by[".strtab"]
    strings, blob, es = data[ss[4] : ss[4] + ss[5]], data[st[4] : st[4] + st[5]], st[9] or 24
    found: list[tuple[str, bytes]] = []
    for off in range(0, len(blob) - es + 1, es):
        st_name, st_info, _other, shndx, value, fsize = struct.unpack_from("<IBBHQQ", blob, off)
        if (st_info & 0xF) != 2 or shndx != text_index:
            continue
        lo = value - base
        if fsize <= 0 or lo < 0 or lo + fsize > len(text):
            continue
        name = strings[st_name : strings.find(b"\0", st_name)].decode(errors="replace")
        if name:
            found.append((name, text[lo : lo + fsize]))
    return found


def _disassemble(
    device: Path, objdump: str | None
) -> dict[str, tuple[dict[str, int], tuple[Op, ...]]]:
    if objdump is None:
        return {}
    done = subprocess.run([objdump, "-d", str(device)], capture_output=True, text=True)
    return _parse_disassembly(done.stdout) if done.returncode == 0 else {}


def _parse_disassembly(text: str) -> dict[str, tuple[dict[str, int], tuple[Op, ...]]]:
    found: dict[str, tuple[dict[str, int], tuple[Op, ...]]] = {}
    name: str | None = None
    rows: list[tuple[int, str, str]] = []
    undecodable = False

    def keep() -> None:
        if name is None or undecodable or not rows:
            return
        counts: dict[str, int] = {}
        spans: list[tuple[int, int]] = []
        for addr, mnemonic, operands in rows:
            counts[mnemonic] = counts.get(mnemonic, 0) + 1
            target = _BRANCH_TARGET.search(operands) if mnemonic[:1] in "bj" else None
            if target is not None and int(target.group(1), 16) <= addr:
                spans.append((int(target.group(1), 16), addr))
        found[name] = (
            counts,
            tuple(
                Op(mnemonic=m, in_loop=any(lo <= a <= hi for lo, hi in spans), probe=None)
                for a, m, _o in rows
            ),
        )

    for line in text.splitlines():
        if head := _FUNC_HEAD.match(line):
            keep()
            name, rows, undecodable = head.group(2), [], False
            continue
        if name is None or not (insn := _INSN_LINE.match(line)):
            continue
        fields = insn.group(2).split("\t")
        if (
            insn.group(2).lstrip().startswith("<")
            or len(fields) < 2
            or not fields[1].strip()
            or fields[1].strip().startswith("<")
            or "<not available>" in insn.group(2)
        ):
            undecodable = True
            continue
        rows.append((int(insn.group(1), 16), fields[1].split()[0].split(".")[0], fields[-1]))
    keep()
    return found


def _scan_tags(text: bytes) -> frozenset[int]:
    """Recover exact 32-bit probe and anchor tags stored by `dav-c220` recorder writes.

    Verified against `bisheng --npu-arch=dav-2201` output: each `WP_REC` / `anchor`
    emits a `get_sys_cnt()` read (`op=0x04`, low 12 bits 0) paired with a 64-bit
    timestamp store (`w & 0xFF00FFFF == 0x020002A0`, base byte `b`), followed by a
    32-bit tag store (`op=0x09`, base byte `b + 0x40`, source reg `(w >> 7) & 31`)
    materialized via local `MOVZ`/`MOVK` (`op=0x07`, shift `(w >> 22) & 3`, reg
    `(w >> 17) & 31`, keep `(w >> 16) & 1`, imm16 `w & 0xFFFF`). Unrelated immediates
    produce zero tags, start/end polarity is preserved, and `WP_TAG_OPEN` is recovered
    independently of probe IDs.
    """
    n_words = len(text) // 4
    if n_words < 3:
        return frozenset()
    words = struct.unpack(f"<{n_words}I", text[: n_words * 4])
    tags: set[int] = set()
    for i in range(1, n_words):
        wi = words[i]
        if (wi & 0xFF00FFFF) != 0x020002A0:
            continue
        if not any(
            (words[k] >> 24) == 0x04 and (words[k] & 0x0FFF) == 0
            for k in range(max(0, i - 2), i)
        ):
            continue
        base = ((wi >> 16) & 0xFF) + 0x40
        regs: dict[int, int] = {}
        for j in range(max(0, i - 6), min(n_words, i + 7)):
            w = words[j]
            op = w >> 24
            if op == 0x07:
                sh = (w >> 22) & 0x3
                reg = (w >> 17) & 0x1F
                keep = (w >> 16) & 0x1
                imm = w & 0xFFFF
                if keep == 0:
                    regs[reg] = imm << (16 * sh)
                elif reg in regs:
                    regs[reg] = (regs[reg] & ~(0xFFFF << (16 * sh))) | (imm << (16 * sh))
            elif op == 0x09 and j > i and ((w >> 16) & 0xFF) == base:
                raw_val = regs.pop((w >> 7) & 0x1F, None)
                if raw_val is not None:
                    val = raw_val & 0xFFFFFFFF
                    if (
                        val in _SYS_TAGS
                        or ((val & 0x7FFF0000) == 0 and 1 <= (val & 0xFFFF) <= 0xFFFF)
                    ):
                        tags.add(val)
                        break
    return frozenset(tags)


def _c310_tags(body: bytes) -> frozenset[int]:
    """Recognize CANN 9.2's SYS_CNT, ST_IO.b32 + STP.b32 recorder idiom.

    The low clock word is stored at +0, then the pair at +4 carries the
    shifted high clock word and the literal probe tag. Never match a bare
    MOVI/MOVK or apply the older c220 timestamp instruction encoding.
    """
    tags: set[int] = set()
    literal: dict[int, int] = {}
    low: dict[int, int] = {}
    clock: int | None = None
    high: int | None = None
    for (word,) in struct.iter_unpack("<I", body[:len(body) // 4 * 4]):
        reg, base = (word >> 17) & 31, (word >> 12) & 31
        if word & 0xFFC1FFFF == 0x02808880:  # MOV Xn, SYS_CNT
            clock, high = reg, None
            literal.clear()
            low.clear()
        elif clock is None:
            continue
        elif word & 0xFFC00FFF == 0x03800000:  # ST_IO.b32 Xn, [Xm], #0, #0
            if high is None:
                low[base] = reg
        elif word & 0xFFC0007F == 0x09800009:  # STP.b32 Xh, Xtag, [Xm], #4
            tag = literal.get((word >> 7) & 31, 0) & 0xFFFFFFFF
            valid = tag in _SYS_TAGS or 0 < (tag & 0x7FFFFFFF) < _TAG_CLOSE
            if valid and low.get(base) == clock and reg == high:
                tags.add(tag)
            clock = None
        elif word & 0xFFC1FFFF == 0x024002A0 and reg == clock:  # SHRI.u64 Xn, #32
            high = reg
        elif word >> 24 == 7:  # MOVI / MOVK
            if reg == clock:
                clock = None
                continue
            shift = (word >> 22 & 3) * 16
            keep = word & 0x10000
            if not keep or reg in literal:
                old = literal.get(reg, 0) if keep else 0
                literal[reg] = (old & ~(0xFFFF << shift)) | ((word & 0xFFFF) << shift)
        elif word >> 24 == 0x40:  # control flow terminates this local pattern
            clock = None
        else:
            literal.pop(reg, None)
            if reg == clock:
                clock = None
    return frozenset(tags)


def read_binaries(files: Sequence[Path]) -> tuple[Instance, ...]:
    objcopy, objdump = _ccec_tool("llvm-objcopy"), _ccec_tool("llvm-objdump")
    instances: list[Instance] = []
    for file in files:
        with _device_elf_path(file, objcopy) as device:
            if device is None:
                continue
            disasm = _disassemble(device, objdump)
            data = device.read_bytes()
            # CANN 9.2 .aicore_binary, validated for AIC, AIV and MIX binaries.
            flags = struct.unpack_from("<I", data, 48)[0] if len(data) >= 64 else None
            arch = {0x940000: "dav-c220", 0x9A0000: "dav-c310"}.get(flags)
            if arch is None:
                continue
            c310 = arch == "dav-c310"
            for name, body in _elf_functions(data):
                local = name + "$local" if c310 else name
                counts, code = disasm.get(name, disasm.get(local, ({}, ())))
                tags = _c310_tags(body) if c310 else _scan_tags(body)
                instances.append(
                    Instance(
                        file=file, name=name, arch=arch, registers=None, shared=None,
                        instructions=counts, probes=tags, code=code,
                    )
                )
    return tuple(instances)
