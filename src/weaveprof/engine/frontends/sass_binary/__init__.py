"""The SASS binary frontend: region/async probe planning, diffing and runtime injection."""

import hashlib
import os
import re
from collections import namedtuple
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from weaveprof.backends.runtimes.cuda import sass_nvbit as recorder
from weaveprof.engine.formats.feedback import Problem, Rejected, pointer
from weaveprof.engine.formats.probe import ProbeSpec
from weaveprof.engine.formats.records import TAG_CLOSE, TAG_END, TAG_OPEN
from weaveprof.engine.formats.vocab import Action, Check
from weaveprof.engine.frontends import base as fb
from weaveprof.engine.frontends.sass_binary import _cfg, _nvbit, _skeleton

CONSTANTS_ENV, PLAN_ENV, PLAN_FILE = _nvbit.CONSTANTS_ENV, _nvbit.PLAN_ENV, _nvbit.PLAN_FILE
_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
_PC_HEAD_RE = re.compile(r"^\s*\{?\s*/\*([0-9a-fA-F]{4,})\*/")
_BLK_CMT = r"/\*(?:(?!\*/).)*\*/"
_INST_RE = re.compile(
    rf"^\s*\{{?\s*/\*([0-9a-fA-F]{{4,}})\*/\s*(.*?)\s*;\s*\}}?\s*"
    rf"(?:(?:{_BLK_CMT}\s*\}}?|//.*)\s*)*$"
)
_CONT_CMT_RE = re.compile(
    r"^(?:/\*\s*0x[0-9a-fA-F]{8,}\s*\*/|/\*\s*wp_sass_(?:probe|anchor)\b(?:(?!\*/).)*\*/)\s*\}?\s*$"
)
_PRED_RE = re.compile(r"^@(!?U?P(?:\d+|T))\s+")
_OP_TOK_RE = re.compile(r"^[A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*$")
_BRA_RE = re.compile(r"^(?:BRA|JMP)(?:\.\S+)?\s+(?:(!?U?P(?:\d+|T))\s*,\s*)?(-?0x[0-9a-fA-F]+)$")
_ARCH_HDR_RE = re.compile(r"^\s*arch\s*=\s*(sm_\w+)\s*$")
_CODE_RE = re.compile(r"^\s*(?:[.\s]+)?code\s+for\s+(sm_\w+)\b")
_META_FLUSH_RE = re.compile(r"^\s*(?:Fatbin\b|={4,}|\.{4,}|-{4,}|Function\s+\S+\s*:|REG:\d+\b"
                            r"|(?:code\s+version|host|compile_size|compressed|identifier)\s*=)")
_IND_BR, _DIR_BR, _TERMS = _cfg.IND_BR, _cfg.DIR_BR, _cfg.TERMS
_SYNCS = frozenset({"SYNCS", "BAR", "DEPBAR", "MEMBAR", "ERRBAR", "UTCBAR"})
_STD_SUBS = frozenset({"St", "Sa", "Sb", "Ss", "Si", "So", "Sd"})
_Inst = namedtuple("_Inst", "line pc pred dead mnem raw target opcode predtxt text")
_Func = namedtuple("_Func", "file arch name lo hi insts loops unparsed")
# What each pairing violation means, how to act on it, the measured key, and who can fix it.
_CFG_VIOLATION = {
    "double_begin": ("region begins again while it is already open", Action.MOVE,
                     "double_begin_line", "agent"),
    "unmatched_end": ("region end is reached while the region is not open", Action.MOVE,
                      "unmatched_end_line", "agent"),
    "open_at_exit": ("region is still open where the function exits", Action.MOVE,
                     "exit_line", "agent"),
    "unreachable_begin": ("region begin is unreachable from the function entry", Action.MOVE,
                          "unreachable_line", "agent"),
    "unreachable_end": ("region end is unreachable from the function entry", Action.MOVE,
                        "unreachable_end", "agent"),
}


class SassBinary:
    name, suffixes, runtime_injection = "sass_binary", (".sass",), True

    def plan(self, probe: ProbeSpec, source_dir: Path) -> fb.InjectionPlan:
        raws = {rel: (source_dir / rel).read_bytes() for rel in sorted(probe.sources)}
        funcs = [fn for r, b in raws.items() for fn in _parse_sass(r, b.decode("utf-8", "replace"))]
        target = _select_function(probe, funcs)
        if target.unparsed:
            u_ln = target.unparsed[0]
            msg = f"unrecognized SASS syntax at {target.file}:{u_ln} in {target.name}"
            raise Rejected([_prob(msg, "/sources", Action.NONE, "user", unparsed_line=u_ln)],
                           "Verify `.sass` disassembly around `unparsed_line`.")
        pcs = {i.pc: i.line for i in target.insts.values()}
        items = sorted(target.insts.items())
        unk_br = [ln for ln, i in items if not i.dead
                  and (i.mnem in _IND_BR or (i.mnem in _DIR_BR and i.target not in pcs))]
        entry_reach = (_reachable(items, pcs, items[0][0]) if items and not unk_br
                       else set(target.insts))
        live = [(ln, i) for ln, i in items if ln in entry_reach]
        live_loops = tuple(lp for lp in target.loops if lp[1] in entry_reach)
        probs, staged, sync_at, enclosed = [], {}, {}, {}

        def place(file: str, line: int, bef: bool, kind: fb.SiteKind, ref: str, where: str) -> bool:
            allow_t = bef and kind != fb.SiteKind.WAIT_BEGIN
            if file != target.file or line not in target.insts:
                near = _nearest(target, line, allow_term=allow_t, only=entry_reach)
                msg = f"{file}:{line} is not an instruction of {target.name}"
                probs.append(_prob(msg, where, Action.MOVE, line=line, nearest_line=near))
                return False
            ins = target.insts[line]
            if ins.dead and kind in (fb.SiteKind.ISSUE, fb.SiteKind.WAIT_BEGIN):
                near = _nearest(target, line, allow_term=allow_t, exclude=line, only=entry_reach)
                msg = f"{file}:{line} has constant-false predicate and never executes"
                probs.append(_prob(msg, where, Action.MOVE, dead_line=line, nearest_line=near))
                return False
            if not unk_br and line not in entry_reach:
                near = _nearest(target, line, allow_term=allow_t, only=entry_reach)
                p = _prob(f"{file}:{line} is unreachable", where, Action.MOVE,
                          unreachable_line=line, nearest_line=near)
                probs.append(p)
                return False
            if not bef and not ins.dead and ins.mnem in _TERMS:
                near = _nearest(target, line, allow_term=False, only=entry_reach)
                msg = f"{file}:{line} ({ins.mnem}) is a terminator and cannot hold an end probe"
                probs.append(_prob(msg, where, Action.MOVE, line=line, nearest_line=near))
                return False
            staged.setdefault((file, line, bef), []).append(fb.Mark(kind, ref, ins.raw))
            if ins.mnem in _SYNCS or kind in (fb.SiteKind.WAIT_BEGIN, fb.SiteKind.WAIT_END):
                sync_at[(file, line, bef)] = True
            return True

        for idx, reg in enumerate(probe.regions):
            ref, (lo, hi) = pointer("regions", idx), reg.lines
            extras = tuple(dict.fromkeys(ln for ln in reg.also_begin if ln != lo))
            place(reg.file, lo, True, fb.SiteKind.REGION_BEGIN, ref, f"{ref}/lines/0")
            place(reg.file, hi, False, fb.SiteKind.REGION_END, ref, f"{ref}/lines/1")
            for b_i, extra in enumerate(extras):
                place(reg.file, extra, True, fb.SiteKind.REGION_BEGIN, ref,
                      f"{ref}/also_begin/{b_i}")
            if reg.file == target.file and lo in target.insts and hi in target.insts:
                if unk_br:
                    msg = f"unresolved branch at {reg.file}:{unk_br[0]} breaks region CFG safety"
                    probs.append(_prob(msg, f"{ref}/lines", Action.NONE, "user",
                                       indirect_branch_line=unk_br[0]))
                begins = (lo, *(ln for ln in extras if ln in target.insts))
                begin_set = set(begins)
                if lo <= hi:
                    exits = [ln for ln, i in live if lo <= ln < hi and not i.dead and (
                        i.mnem in ("EXIT", "RET") or (
                            i.mnem in _DIR_BR and not (
                                i.target in pcs and lo < pcs[i.target] <= hi)))]
                    if exits:
                        msg = (f"exit or escaping branch at {reg.file}:{exits[0]} "
                               f"inside {reg.name!r}")
                        probs.append(_prob(msg, f"{ref}/lines", Action.MOVE, exit_line=exits[0]))
                    entries = [ln for ln, i in live if not (lo <= ln <= hi) and ln not in begin_set
                               and not i.dead and i.target in pcs
                               and lo < pcs[i.target] <= hi and pcs[i.target] not in begin_set]
                    if entries:
                        msg = (f"branch at {reg.file}:{entries[0]} jumps into interior "
                               f"of {reg.name!r}")
                        probs.append(_prob(msg, f"{ref}/lines", Action.MOVE, entry_line=entries[0]))
                if not unk_br:
                    for kind, ln in _cfg.prove_region(target.insts, begins, hi, items[0][0]):
                        what, act, key, who = _CFG_VIOLATION[kind]
                        probs.append(_prob(f"{what} at {reg.file}:{ln} in {reg.name!r}",
                                           f"{ref}/lines", act, who, **{key: ln}))
                if not _loops_of(live_loops, lo) and not _loops_of(live_loops, hi):
                    if inner := [lp for lp in live_loops if lo <= lp[0] and hi >= lp[1]]:
                        enclosed[ref] = max(inner, key=lambda s: (s[1] - s[0], -s[0]))

        for idx, op in enumerate(probe.async_ops):
            ref = pointer("async", idx)
            if op.slot is not None:
                probs.append(_prob("slot is unsupported in SASS", f"{ref}/slot", Action.FIX_INPUT))
            place(op.issue.file, op.issue.line, True, fb.SiteKind.ISSUE, f"{ref}/issue",
                  f"{ref}/issue/line")
            iss_ok = op.issue.file == target.file and op.issue.line in target.insts
            reach = _reachable(items, pcs, op.issue.line) if iss_ok else set()
            for w_i, wt in enumerate(op.wait):
                w_ref, w_ptr = f"{ref}/wait/{w_i}", f"{ref}/wait/{w_i}/line"
                w_ok = place(wt.file, wt.line, True, fb.SiteKind.WAIT_BEGIN, w_ref, w_ptr)
                if w_ok:
                    place(wt.file, wt.line, False, fb.SiteKind.WAIT_END, w_ref, w_ptr)
                if iss_ok and wt.file == target.file and wt.line in target.insts:
                    if unk_br:
                        msg = f"unresolved branch at {wt.file}:{unk_br[0]} breaks async CFG"
                        probs.append(_prob(msg, w_ptr, Action.NONE, "user",
                                           indirect_branch_line=unk_br[0]))
                    elif w_ok and wt.line not in reach:
                        msg = f"wait {wt.file}:{wt.line} is unreachable from issue {op.issue.line}"
                        probs.append(_prob(msg, w_ptr, Action.MOVE, unreachable_wait=wt.line))

        for (f, ln, bef), marks in sorted(staged.items()):
            kinds = {m.kind for m in marks}
            if target.insts[ln].pred and fb.SiteKind.ISSUE in kinds and len(kinds) > 1:
                iss = next(m for m in marks if m.kind == fb.SiteKind.ISSUE)
                near = _nearest(target, ln, allow_term=bef, exclude=ln)
                msg = f"{f}:{ln} mixes predicated async issue with region/wait boundary"
                probs.append(_prob(msg, f"{iss.ref}/line", Action.MOVE, line=ln, nearest_line=near))

        if probs:
            raise Rejected(probs, "Move each rejected SASS probe to `nearest_line`.")
        keys = sorted(staged, key=lambda k: (k[0], k[1], 0 if k[2] else 1))
        # One stable tag per event set, so two legal entries of one region share its begin
        # tag and begin/end still alternate. A region whose begins carry different event
        # sets is ambiguous: it is refused rather than given two different begin tags.
        marks_of = {k: frozenset((m.ref, m.kind) for m in staged[k]) for k in keys}
        begins_of: dict[str, set] = {}
        for k in keys:
            for ref, kind in marks_of[k]:
                if kind is fb.SiteKind.REGION_BEGIN:
                    begins_of.setdefault(ref, set()).add(marks_of[k])
        for ref, sets in sorted(begins_of.items()):
            if len(sets) > 1:
                probs.append(_prob(
                    f"region {ref} begins at sites carrying different probe events: give every "
                    "begin of it the same events, or split the regions", ref, Action.FIX_INPUT))
        if probs:
            raise Rejected(probs, "Give every begin of a region the same probe events.")
        tag_of: dict[frozenset, int] = {}
        sites = []
        for f, ln, bef in keys:
            tag = tag_of.setdefault(marks_of[(f, ln, bef)], len(tag_of) + 1)
            sites.append(fb.ProbeSite(tag, f, ln, bef, tuple(staged[(f, ln, bef)]), None,
                                      _loops_of(live_loops, ln),
                                      sync_at.get((f, ln, bef), False)))
        lo_i, hi_i = min(target.insts), max(target.insts)
        sc = fb.ScopeSite(target.name, target.file, lo_i, True, (), (lo_i, hi_i), 0)
        return fb.InjectionPlan(self.name, tuple(sites), (sc,),
                                {target.file: raws[target.file]}, enclosed)

    def write(self, plan: fb.InjectionPlan, copy_dir: Path, consts: fb.RecorderConstants) -> None:
        base, head = copy_dir.resolve(), recorder.banner(**asdict(consts))
        for name, raw in sorted(plan.originals.items()):
            path, text = _safe_dest(base, copy_dir, name), raw.decode("utf-8", errors="replace")
            funcs, bef_m, aft_m, fn = _parse_sass(name, text), {}, {}, None
            for sc in (s for s in plan.scopes if s.file == name and s.is_kernel_entry):
                fn = next(f for f in funcs if f.name == sc.function and f.lo <= sc.line <= f.hi)
                bef_m.setdefault(sc.line, []).append(
                    f"        /* wp_sass_anchor tag=0x{TAG_OPEN:08x} */\n"
                    f"        /* wp_sass_anchor tag=0x{TAG_CLOSE:08x} */\n"
                )
            for site in (s for s in plan.sites if fn is not None and s.file == name):
                tag, ins = site.id | (0 if site.before else TAG_END), fn.insts[site.line]
                note = f"        /* wp_sass_probe tag=0x{tag:08x} pc=0x{ins.pc:04x} */\n"
                (bef_m if site.before else aft_m).setdefault(site.line, []).append(note)
            rows, out = text.split("\n"), [head]
            for idx, row in enumerate(rows, start=1):
                out.extend(bef_m.get(idx, ()))
                out.append(row + ("\n" if idx < len(rows) else ""))
                out.extend(aft_m.get(idx, ()))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes("".join(out).encode("utf-8"))
        _safe_dest(base, copy_dir, PLAN_FILE).write_text(
            _plan_identity(plan)[3], encoding="utf-8"
        )

    def pasted_header(self) -> str:
        return recorder.commented_header()

    def run_env(self, constants: fb.RecorderConstants) -> dict[str, str]:
        c = constants
        packed = f"{int(c.counting)},{c.n_segments},{c.launch},{c.segment_log2},{c.warps_per_cta}"
        return {CONSTANTS_ENV: packed, PLAN_ENV: PLAN_FILE}

    def prepare_runtime(
        self, plan: fb.InjectionPlan | None, copy_dir: Path, constants: fb.RecorderConstants,
        env: Mapping[str, str],
    ) -> dict[str, str]:
        """Bind one run to its plan, or stop the call before any run without an injector.

        `plan=None` is the preflight: it only checks that the injector directory is declared,
        so a call that cannot inject stops before it builds or runs. The recorder reports what
        it really installed and the device backend verifies that manifest per run and device,
        so `structure` and `occupancy` judge the real post-instrumentation machine code.
        """
        if not (env.get(_nvbit.NVBIT_ENV) or os.environ.get(_nvbit.NVBIT_ENV) or "").strip():
            raise Rejected([_prob(f"{_nvbit.NVBIT_ENV} is required to profile .sass inputs",
                                  "/sources", Action.NONE, "user", chk=Check.ENVIRONMENT)],
                           "Declare the NVBit core directory in `run.json` env.")
        if plan is None:
            return {}
        arch = next((fn.arch for name, raw in sorted(plan.originals.items())
                     for fn in _parse_sass(name, raw.decode("utf-8", "replace"))
                     if any(s.function == fn.name for s in plan.scopes)), None)
        return _nvbit.runtime_env(
            plan, copy_dir, constants, env, arch, _plan_identity(plan)
        )

    def find_binaries(self, copy_dir: Path, home_dir: Path, kernel: str) -> list[Path]:
        return [p for p in (sorted(copy_dir.rglob("*.sass")) if copy_dir.is_dir() else ())
                if p.is_file() and not p.is_symlink() and kernel in p.read_text("utf-8", "replace")]

    def inspect(
        self, source_dir: Path, rel_files: list[str], kernel: str | None = None
    ) -> dict:
        """Extract offline CFG, loop-depth, and safe-region skeleton for disassembly files."""
        return _skeleton.extract_skeleton(source_dir, rel_files, _parse_sass, kernel=kernel)


def _plan_identity(plan: fb.InjectionPlan) -> tuple[str, str, int, str]:
    """Canonical metadata and site rows, derived only from the trusted in-memory plan."""
    sc = next(s for s in plan.scopes if s.is_kernel_entry)
    text = plan.originals[sc.file].decode("utf-8", errors="replace")
    fn = next(
        f for f in _parse_sass(sc.file, text)
        if f.name == sc.function and f.lo <= sc.line <= f.hi
    )
    rows = []
    for site in (s for s in plan.sites if s.file == sc.file):
        ins = fn.insts[site.line]
        tag = site.id | (0 if site.before else TAG_END)
        grd = 1 if all(m.kind == fb.SiteKind.ISSUE for m in site.marks) else 0
        rows.append(f"{fn.name}\t{ins.pc:x}\t{0 if site.before else 1}\t{tag:x}\t{grd}")
    pcs = [i.pc for i in fn.insts.values()]
    fd = _cfg.func_digest(fn.insts)
    meta = (f"#meta\t{fn.arch or '-'}\t{fn.name}\t{len(pcs)}\t{min(pcs):x}\t{max(pcs):x}"
            f"\t{fd}\t{_nvbit.sm_of(fn.arch)}")
    tsv = "\n".join([meta, *rows]) + "\n"
    return hashlib.sha256(tsv.encode("utf-8")).hexdigest(), fd, _nvbit.sm_of(fn.arch), tsv


def _parse_sass(file: str, text: str) -> list[_Func]:
    funcs, rows, arch, from_hdr, name, start = [], text.split("\n"), None, False, None, 1
    insts: dict[int, _Inst] = {}
    unparsed: list[int] = []
    prev_pc = -1

    def flush(end_ln: int) -> None:
        if name and (insts or unparsed):
            pcs = {i.pc: i.line for i in insts.values()}
            loops = tuple((pcs[i.target], i.line) for i in insts.values()
                          if i.target is not None and i.target in pcs and pcs[i.target] <= i.line)
            funcs.append(_Func(file, arch, name, start, end_ln, dict(insts), loops,
                               tuple(unparsed)))

    for ln, raw in enumerate(rows, start=1):
        st = raw.strip()
        if not st or st.startswith("//"):
            continue
        if not _PC_HEAD_RE.match(raw) and (m := _ARCH_HDR_RE.match(raw)):
            flush(ln - 1)
            arch, from_hdr, name, insts, unparsed, prev_pc = m.group(1), True, None, {}, [], -1
        elif not _PC_HEAD_RE.match(raw) and (m := _CODE_RE.match(raw)):
            flush(ln - 1)
            ca, base_a = m.group(1), re.sub(r"[a-zA-Z]+$", "", arch or "")
            keep = bool(from_hdr and arch and ca == base_a and len(arch) > len(ca))
            arch = arch if keep else ca
            from_hdr, name, insts, unparsed, prev_pc = False, None, {}, [], -1
        elif m := _FUNC_RE.match(raw):
            flush(ln - 1)
            name, start, insts, unparsed, prev_pc = m.group(1), ln, {}, [], -1
        elif not _PC_HEAD_RE.match(raw) and _META_FLUSH_RE.match(raw):
            flush(ln - 1)
            name, insts, unparsed, prev_pc = None, {}, [], -1
        elif name and (m := _INST_RE.match(raw)):
            pc_val, rb = int(m.group(1), 16), m.group(2).strip()
            pm = _PRED_RE.match(rb)
            if rb.startswith("@") and pm is None:
                unparsed.append(ln)
                continue
            body = rb[pm.end() :].strip() if pm else rb
            op_tok = body.split(maxsplit=1)[0] if body else ""
            bad = not _OP_TOK_RE.match(op_tok) or any(t in body for t in ("/*", "*/", "//", ";"))
            if pc_val <= prev_pc or bad:
                unparsed.append(ln)
                continue
            prev_pc = pc_val
            bm = _BRA_RE.match(body)
            p1, p2 = (pm.group(1) if pm else None), (bm.group(1) if bm else None)
            dead = (p1 in ("!PT", "!UPT")) or (p2 in ("!PT", "!UPT"))
            pred = False if dead else bool((p1 and p1 not in ("PT", "UPT"))
                                           or (p2 and p2 not in ("PT", "UPT")))
            mnem = op_tok.split(".")[0]
            tgt = None if (dead or not bm) else int(bm.group(2), 16)
            # `@PT`/`@UPT` are the absence of a guard, spelled the way the device-side
            # recorder spells it, so both digests are the same computation.
            pt = pm.group(1) if pm else ""
            predtxt = "" if pt in ("", "PT", "UPT") else "@" + pt
            insts[ln] = _Inst(ln, pc_val, pred, dead, mnem, st, tgt, op_tok, predtxt,
                              _cfg.canonical_text(body))
        elif name and not (st.startswith(".") or _CONT_CMT_RE.match(st)):
            unparsed.append(ln)
    flush(len(rows))
    return funcs


def _read_itanium_seg(s: str, pos: int) -> tuple[str, int] | None:
    if pos >= len(s) or not s[pos].isdigit() or s[pos] == "0":
        return None
    end_d = pos
    while end_d < len(s) and s[end_d].isdigit():
        end_d += 1
    ln = int(s[pos:end_d])
    return (s[end_d : end_d + ln], end_d + ln) if end_d + ln <= len(s) else None


def _skip_seq(s: str, pos: int, *, upper: bool = False) -> int:
    while pos < len(s) and (s[pos].isdigit() or (upper and "A" <= s[pos] <= "Z")):
        pos += 1
    return pos + 1 if pos < len(s) and s[pos] == "_" else pos


def _skip_until_e(s: str, pos: int) -> int | None:
    while pos < len(s):
        if s[pos] == "E":
            return pos + 1
        nxt = _skip_one_type(s, pos)
        if nxt is None or nxt <= pos:
            return None
        pos = nxt
    return None


def _skip_one_type(s: str, pos: int) -> int | None:
    n = len(s)
    ch = s[pos] if pos < n else ""
    if not ch:
        return None
    if ch in "NIJFX":
        p = pos + 1
        while ch == "N" and p < n and s[p] in "rVKRO":
            p += 1
        return _skip_until_e(s, p)
    if ch.isdigit() and ch != "0":
        return seg[1] if (seg := _read_itanium_seg(s, pos)) is not None else None
    if ch == "L":
        p = pos + 1
        if s.startswith(("_Z", "__Z"), p):
            p += 3 if s.startswith("__Z", p) else 2
            return _skip_until_e(s, p + (1 if p < n and s[p] == "L" else 0))
        if p < n and s[p] != "E" and (p := _skip_one_type(s, p)) is None:
            return None
        while p < n and s[p] != "E":
            p += 1
        return p + 1 if p < n else None
    if ch == "A":
        p = pos + 1
        return _skip_one_type(s, _skip_seq(s, p)) if p < n and s[p].isdigit() else p
    if ch == "S":
        return pos + 2 if s[pos : pos + 2] in _STD_SUBS else _skip_seq(s, pos + 1, upper=True)
    if ch == "T":
        return _skip_seq(s, pos + 1)
    if s.startswith("Ul", pos):
        return _skip_seq(s, nxt) if (nxt := _skip_until_e(s, pos + 2)) is not None else None
    if ch == "D" and pos + 1 < n:
        return (_skip_until_e(s, pos + 2) if s[pos + 1] in "tT"
                else (_skip_seq(s, pos + 2) if s[pos + 1] == "F" else pos + 2))
    return _skip_one_type(s, pos + 1) if (ch in "PRKVOGr" or ch == "u") else pos + 1


def _itanium_basename(sym: str) -> str | None:
    if not sym.startswith(("_Z", "__Z")):
        return None
    pos = 3 if sym.startswith("__Z") else 2
    if pos < len(sym) and sym[pos] == "L":
        pos += 1
    nested = pos < len(sym) and sym[pos] == "N"
    if nested:
        pos += 1
        while pos < len(sym) and sym[pos] in "rVKRO":
            pos += 1
    last: str | None = None
    while pos < len(sym):
        if sym[pos : pos + 2] == "St":
            pos += 2
        seg = _read_itanium_seg(sym, pos)
        if seg is None:
            return None
        last, pos = seg
        while pos < len(sym) and sym[pos] == "B":
            tag = _read_itanium_seg(sym, pos + 1)
            if tag is None:
                return None
            pos = tag[1]
        if pos < len(sym) and sym[pos] == "I":
            nxt = _skip_one_type(sym, pos)
            if nxt is None:
                return None
            pos = nxt
        if not nested:
            return last if pos < len(sym) else None
        if pos < len(sym) and sym[pos] == "E":
            return last if pos + 1 < len(sym) else None
    return None


def _matches_symbol(sym: str, kernel: str) -> bool:
    return sym == kernel or _itanium_basename(sym) == kernel


def _select_function(probe: ProbeSpec, funcs: list[_Func]) -> _Func:
    if (e := probe.entry) is not None:
        hits = [f for f in funcs if f.file == e.file and f.lo <= e.line <= f.hi
                and _matches_symbol(f.name, probe.kernel)]
        if len(hits) == 1:
            return hits[0]
        raise Rejected([_prob("entry ambiguous", "/entry", Action.FIX_INPUT)], "Fix `/entry`.")
    hits = [f for f in funcs if _matches_symbol(f.name, probe.kernel)]
    if len(hits) == 1:
        return hits[0]
    msg = f"kernel {probe.kernel!r} matched {len(hits)} SASS functions"
    raise Rejected([_prob(msg, "/kernel", Action.FIX_INPUT)], "Select one SASS function.")


def _safe_dest(base: Path, copy_dir: Path, rel: str) -> Path:
    path = cur = copy_dir / rel
    while True:
        if cur.is_symlink():
            raise Rejected([_prob(f"{rel} is a symlink", rel, Action.NONE, "user")], "Fix.")
        if cur == copy_dir or cur.parent == cur:
            break
        cur = cur.parent
    try:
        ok = path.resolve(strict=False).is_relative_to(base)
    except (OSError, RuntimeError):
        ok = False
    if not ok:
        raise Rejected([_prob(f"{rel} escapes copy", rel, Action.NONE, "user")], "Fix.")
    return path


def _reachable(items: list[tuple[int, _Inst]], pcs: dict[int, int], start: int) -> set[int]:
    nxt = {items[k][0]: items[k + 1][0] for k in range(len(items) - 1)}
    by_ln, seen, stack = dict(items), {start}, [start]
    while stack:
        ln = stack.pop(); ins = by_ln[ln]  # noqa: E702
        ok_br = not ins.dead and ins.mnem in _DIR_BR and ins.target in pcs
        succ = [pcs[ins.target]] if ok_br else []
        if (ins.dead or ins.mnem not in _TERMS or ins.pred) and ln in nxt:
            succ.append(nxt[ln])
        for s in succ:
            if s not in seen:
                seen.add(s); stack.append(s)  # noqa: E702
    return seen


def _nearest(fn: _Func, ln: int, *, allow_term: bool, exclude: int | None = None,
             only: set[int] | None = None) -> int | None:
    pool = [k for k, i in fn.insts.items() if k != exclude and (only is None or k in only)
            and not i.dead and (allow_term or i.mnem not in _TERMS)]
    return min(pool, key=lambda k: (abs(k - ln), k)) if pool else None


def _loops_of(loops: tuple[tuple[int, int], ...], ln: int) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(((a, b) for a, b in loops if a <= ln <= b),
                        key=lambda s: (s[1] - s[0], -s[0])))


def _prob(
    what: str, where: str, act: Action, who: str = "agent", chk: Check = Check.INPUT, **m: object
) -> Problem:
    return Problem(check=chk, what=what, where=where, action=act, who=who, measured=m)
