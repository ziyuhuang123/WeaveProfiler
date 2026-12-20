"""Control-flow identity of one disassembled function: the pairing proof and the digest.

Responsible for: successors of every instruction (predicated terminators keep both their
exit edge and their fall-through), the entry-reachable `(line, region_open)` proof that
every declared begin has exactly one end on every path, and the canonical instruction
text the runtime recorder hashes on the device side.
Not responsible for: deciding where a probe goes (the frontend) or reading a binary.
"""

import hashlib
import re

DIR_BR = frozenset({"BRA", "JMP"})
IND_BR = frozenset({"BRX", "BRXU", "JMX", "JMXU", "CALL", "UCALL", "BRK", "BREAK", "CONT",
                   "LONGJMP", "PLONGJMP", "KILL", "RTT", "BPT", "BMOV", "RPCMOV", "PREEXIT",
                   "PEXIT"})
TERMS = frozenset({"EXIT", "RET"}) | DIR_BR | IND_BR


def successors(insts: dict) -> dict[int, tuple[tuple[int, ...] | None, bool]]:
    """`line -> (next lines or None when unknowable, whether it can leave the function)`.

    A predicated EXIT/RET is modelled with BOTH edges: the taken exit and the fall-through
    the lanes whose predicate is false still execute. Modelling it as a bare terminator
    lets an unclosed region reach the exit unnoticed. An ordinary instruction with no
    fall-through is the function's last one: reaching it leaves the function too, so a
    region still open there is refused instead of being silently dropped.
    """
    order = sorted(insts)
    nxt = {ln: order[k + 1] for k, ln in enumerate(order[:-1])}
    pcs = {i.pc: ln for ln, i in insts.items()}
    out: dict[int, tuple[tuple[int, ...] | None, bool]] = {}
    for ln, ins in insts.items():
        fall = (nxt[ln],) if ln in nxt else ()
        if ins.dead:
            out[ln] = (fall, not fall)
        elif ins.mnem in ("EXIT", "RET"):
            out[ln] = (fall if ins.pred else (), True)
        elif ins.mnem in IND_BR or (ins.mnem in DIR_BR and ins.target not in pcs):
            out[ln] = (None, False)
        elif ins.mnem in DIR_BR:
            taken = (pcs[ins.target],)
            out[ln] = (taken + fall if ins.pred else taken, bool(ins.pred and not fall))
        else:
            out[ln] = (fall, not fall)
    return out


def prove_region(
    insts: dict, begins: tuple[int, ...], end: int, entry: int
) -> list[tuple[str, int]]:
    """Every violation of the pairing on any entry-reachable path, as `(kind, line)`.

    The state is `(line, region_open)`, so a loop that re-enters a begin while the region
    is open is a double begin, and an end reached with the region closed is unmatched.
    A region still open where the function exits is refused, and so is a begin or an end
    no entry-reachable path ever reaches in the state it needs.
    """
    cfg = successors(insts)
    begin_set = set(begins)
    seen: set[tuple[int, bool]] = set()
    opened: set[int] = set()
    closed: set[int] = set()
    bad: list[tuple[str, int]] = []
    stack = [(entry, False)]
    while stack:
        ln, op = stack.pop()
        if (ln, op) in seen:
            continue
        seen.add((ln, op))
        if ln in begin_set:
            if op:
                bad.append(("double_begin", ln))
                continue
            op = True
            opened.add(ln)
        if ln == end:
            if not op:
                bad.append(("unmatched_end", ln))
                continue
            op = False
            closed.add(ln)
        nxt, exits = cfg[ln]
        if exits and op:
            bad.append(("open_at_exit", ln))
        if nxt is None:
            bad.append(("indirect", ln))
            continue
        for n in nxt:
            stack.append((n, op))
    bad.extend(("unreachable_begin", ln) for ln in sorted(begin_set - opened))
    if end not in closed:
        bad.append(("unreachable_end", end))
    return bad


def canonical_text(body: str) -> str:
    """The operand text both digests hash, byte for byte.

    The predicate is a field of its own, braces and the semicolon go, one space separates
    tokens, none follows a comma, and a hex immediate loses its leading zeros. The runtime
    recorder's `canon_text()` applies the same rules to the loaded function, so a changed
    register operand changes the digest even at the same opcode, count and PCs.
    """
    t = body.strip()
    if t.startswith("@"):
        parts = t.split(maxsplit=1)
        t = parts[1] if len(parts) > 1 else ""
    t = "".join(c for c in t if c not in "{};")
    t = re.sub(r",\s+", ",", " ".join(t.split()))
    return re.sub(r"0[xX]0*([0-9a-fA-F]+)", r"0x\1", t)


def canonical(pc: int, opcode: str, predtxt: str, target: int | None, text: str) -> str:
    """One instruction's canonical text: pc, full opcode, predicate, target and operands.

    The runtime recorder builds the same string from the loaded function, so a changed
    opcode, a flipped predicate or a changed operand changes the digest even when the
    instruction count and the first and last PC are identical.
    """
    tgt = "-" if target is None else f"{target:x}"
    return f"{pc:x}\t{opcode}\t{predtxt}\t{tgt}\t{text}\n"


def func_digest(insts: dict) -> str:
    """SHA-256 over every instruction's canonical text, in PC order."""
    rows = [
        canonical(i.pc, i.opcode, i.predtxt, i.target, i.text) for _, i in sorted(insts.items())
    ]
    return hashlib.sha256("".join(rows).encode("utf-8")).hexdigest()
