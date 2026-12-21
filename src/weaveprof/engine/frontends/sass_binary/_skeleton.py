"""Offline SASS structural skeleton and CFG-safe candidate region extractor.

Responsible for: summarizing disassembled functions into warp-role dispatch sites,
nested loops with semantic opcode profiles and overhead risk tags, and pre-verified
CFG-legal `(begin_line, end_line)` candidate probe regions so agents never guess
escaping branches or hot inner loops blindly.
Not responsible for: modifying files or injecting runtime probes.
"""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from weaveprof.engine.frontends.sass_binary import _cfg

_MMA_PFX = ("HMMA", "HGMMA", "QGMMA", "IMMA", "DMMA", "BMMA", "UTCMMA", "UMMA")
_TMA_PFX = ("UTMA", "LDGSTS", "LDG", "LDSM", "TLD", "LD.")
_STORE_PFX = ("STG", "STS", "UTMASTG", "ST.")
_SYNC_SET = frozenset({"SYNCS", "BAR", "DEPBAR", "MEMBAR", "ERRBAR", "UTCBAR", "MBARRIER"})
_TID_TOKENS = ("SR_TID", "SR_CTAID", "SR_LANEID", "SR_WARPID")


def _classify(mnem: str, raw: str) -> str:
    if mnem in _SYNC_SET or mnem.startswith("BAR.") or mnem.startswith("MBARRIER"):
        return "sync"
    if mnem.startswith(_MMA_PFX):
        return "mma"
    if mnem.startswith("UTMASTG") or mnem.startswith(_STORE_PFX):
        return "store"
    if mnem.startswith(_TMA_PFX):
        return "tma_load"
    if mnem in ("FFMA", "FADD", "FMUL", "HFMA2", "IMAD", "IADD3"):
        return "alu"
    return "other"


def _profile_span(insts: dict[int, Any], lo: int, hi: int) -> dict[str, int]:
    counts = {"mma": 0, "tma_load": 0, "store": 0, "sync": 0, "alu": 0, "other": 0}
    for ln, ins in insts.items():
        if lo <= ln <= hi:
            counts[_classify(ins.mnem, ins.raw)] += 1
    return counts


def _role_hint(counts: dict[str, int]) -> str:
    if counts["mma"] > 0 and counts["tma_load"] > 0:
        return "mma_load_mainloop"
    if counts["mma"] > 0:
        return "mma_compute"
    if counts["tma_load"] > 0:
        return "tma_load"
    if counts["store"] > 0:
        return "epilogue_store"
    if counts["sync"] > 0:
        return "barrier_wait"
    return "control_or_alu"


def _is_cfg_safe_region(
    insts: dict[int, Any],
    pcs: dict[int, int],
    live: list[tuple[int, Any]],
    entry: int,
    lo: int,
    hi: int,
) -> bool:
    if lo not in insts or hi not in insts or lo > hi:
        return False
    end_ins = insts[hi]
    if not end_ins.dead and end_ins.mnem in _cfg.TERMS:
        return False
    for ln, i in live:
        if lo <= ln < hi and not i.dead:
            if i.mnem in ("EXIT", "RET"):
                return False
            if i.mnem in _cfg.DIR_BR and not (i.target in pcs and lo < pcs[i.target] <= hi):
                return False
        if not (lo <= ln <= hi) and not i.dead and i.target in pcs:
            if lo < pcs[i.target] <= hi and pcs[i.target] != lo:
                return False
    return _cfg.prove_region(insts, (lo,), hi, entry) == []


def _loop_depth(loops: Sequence[tuple[int, int]], line: int) -> int:
    return sum(1 for a, b in loops if a <= line <= b)


def _trim_safe_end(ordered: list[int], insts: dict[int, Any], lo: int, hi: int) -> int | None:
    for ln in reversed(ordered):
        if ln < lo:
            return None
        if ln <= hi and not (not insts[ln].dead and insts[ln].mnem in _cfg.TERMS):
            return ln
    return None


def _basic_blocks(
    ordered: list[int], insts: dict[int, Any], pcs: dict[int, int]
) -> list[tuple[int, int]]:
    leaders = {ordered[0]}
    for idx, ln in enumerate(ordered):
        ins = insts[ln]
        if not ins.dead and ins.mnem in _cfg.TERMS:
            if ins.target in pcs:
                leaders.add(pcs[ins.target])
            if idx + 1 < len(ordered):
                leaders.add(ordered[idx + 1])
    sorted_leaders = sorted(leaders)
    pos = {ln: idx for idx, ln in enumerate(ordered)}
    blocks: list[tuple[int, int]] = []
    for i, start_ln in enumerate(sorted_leaders):
        nxt_idx = (
            pos[sorted_leaders[i + 1]] - 1
            if i + 1 < len(sorted_leaders)
            else len(ordered) - 1
        )
        blocks.append((start_ln, ordered[nxt_idx]))
    return blocks


def extract_function_skeleton(fn: Any) -> dict[str, Any]:
    """Build a compact CFG, loop-depth, opcode, and safe-region summary for one parsed function."""
    items = sorted(fn.insts.items())
    if not items:
        return {"name": fn.name, "file": fn.file, "arch": fn.arch, "instructions": 0}
    ordered = [ln for ln, _ in items]
    pcs = {ins.pc: ln for ln, ins in items}
    entry = ordered[0]
    unk_br = [
        ln for ln, i in items
        if not i.dead and (i.mnem in _cfg.IND_BR or (i.mnem in _cfg.DIR_BR and i.target not in pcs))
    ]

    # Warp/thread dispatch hints
    dispatch_lines = [
        {"line": ln, "pc": f"0x{ins.pc:04x}", "text": ins.raw.strip()}
        for ln, ins in items
        if ins.mnem == "S2R" and any(tok in ins.raw for tok in _TID_TOKENS)
    ][:12]

    # Natural loops sorted outer -> inner
    loops_sorted = sorted(fn.loops, key=lambda pair: (pair[0], -(pair[1] - pair[0])))
    loop_rows: list[dict[str, Any]] = []
    for idx, (lo, hi) in enumerate(loops_sorted):
        n_ins = sum(1 for ln in ordered if lo <= ln <= hi)
        depth = sum(1 for a, b in loops_sorted if a <= lo and hi <= b)
        prof = _profile_span(fn.insts, lo, hi)
        risk = "inner_hot_caution" if (depth >= 2 or n_ins <= 16) else "outer_safe"
        loop_rows.append({
            "id": idx,
            "lines": [lo, hi],
            "nesting_depth": depth,
            "instructions": n_ins,
            "role_hint": _role_hint(prof),
            "overhead_risk": risk,
            "opcodes": {k: v for k, v in prof.items() if v > 0},
        })

    # Pre-verified CFG-safe candidate regions (only when CFG has no unresolved indirect branches)
    candidates: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()
    if not unk_br:
        blocks = _basic_blocks(ordered, fn.insts, pcs)
        # 1) Try whole loops (trimmed before back-edge terminator)
        for lr in loop_rows:
            lo, hi = lr["lines"]
            end_ln = _trim_safe_end(ordered, fn.insts, lo, hi)
            if end_ln is not None and (lo, end_ln) not in seen_spans:
                if _is_cfg_safe_region(fn.insts, pcs, items, entry, lo, end_ln):
                    seen_spans.add((lo, end_ln))
                    prof = _profile_span(fn.insts, lo, end_ln)
                    candidates.append({
                        "lines": [lo, end_ln],
                        "kind": "loop_body",
                        "nesting_depth": lr["nesting_depth"],
                        "instructions": sum(1 for ln in ordered if lo <= ln <= end_ln),
                        "role_hint": _role_hint(prof),
                        "overhead_risk": lr["overhead_risk"],
                        "opcodes": {k: v for k, v in prof.items() if v > 0},
                    })
        # 2) Try semantically meaningful basic blocks (>= 3 insts or containing mma/tma/store/sync)
        for b_lo, b_hi in blocks:
            end_ln = _trim_safe_end(ordered, fn.insts, b_lo, b_hi)
            if end_ln is None or (b_lo, end_ln) in seen_spans:
                continue
            prof = _profile_span(fn.insts, b_lo, end_ln)
            n_ins = sum(1 for ln in ordered if b_lo <= ln <= end_ln)
            has_key_op = (prof["mma"] + prof["tma_load"] + prof["store"] + prof["sync"]) > 0
            if not has_key_op and n_ins < 6:
                continue
            if _is_cfg_safe_region(fn.insts, pcs, items, entry, b_lo, end_ln):
                seen_spans.add((b_lo, end_ln))
                depth = _loop_depth(loops_sorted, b_lo)
                risk = (
                    "inner_hot_caution"
                    if depth >= 2
                    else ("loop_block" if depth == 1 else "outer_safe")
                )
                candidates.append({
                    "lines": [b_lo, end_ln],
                    "kind": "basic_block",
                    "nesting_depth": depth,
                    "instructions": n_ins,
                    "role_hint": _role_hint(prof),
                    "overhead_risk": risk,
                    "opcodes": {k: v for k, v in prof.items() if v > 0},
                })
    candidates.sort(key=lambda c: (-c["instructions"], c["lines"][0]))
    return {
        "name": fn.name,
        "file": fn.file,
        "arch": fn.arch,
        "line_range": [ordered[0], ordered[-1]],
        "instructions": len(ordered),
        "unresolved_branches": unk_br[:8],
        "warp_dispatch_hints": dispatch_lines,
        "loops": loop_rows,
        "candidate_regions": candidates[:24],
    }


def extract_skeleton(
    source_dir: Path, rel_files: Sequence[str], parse_fn: Any, kernel: str | None = None
) -> dict[str, Any]:
    """Inspect `.sass` files under `source_dir` and return a machine-readable skeleton."""
    sources: dict[str, str] = {}
    functions: list[dict[str, Any]] = []
    for rel in sorted(rel_files):
        raw = (source_dir / rel).read_bytes()
        sources[rel] = f"sha256:{hashlib.sha256(raw).hexdigest()}"
        for fn in parse_fn(rel, raw.decode("utf-8", "replace")):
            if kernel is None or fn.name == kernel or kernel in fn.name:
                functions.append(extract_function_skeleton(fn))
    return {
        "schema": 1,
        "code": 0,
        "frontend": "sass_binary",
        "sources": sources,
        "functions": functions,
    }
