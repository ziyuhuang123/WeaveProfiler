"""Orchestration: one profile call from input directory to artifact directory (Spec 3).

Responsible for: loading and validating inputs, planning instrumentation, building
original and instrumented copies, running the three-build / six-run schedule,
decoding records, running blocking checks and register-spill analysis, writing
summary/figure/Perfetto/seal artifacts, and translating failures into feedback.json.
Not responsible for: how any capability is implemented (delegated to capability modules).

Three builds and six runs, each wrapped in `run.json`'s `wrap`:
    build  original; instrumented counting (probes count without writing payloads)
    run 1  original, timed: 3 warm-up + 16 timed calls, outputs saved after calls 4, 5
    run 2  counting: 3 calls; header counts determine segment capacity and count
    build  instrumented final with exact buffer geometry
    run 3  final, timed, outputs saved after calls 4, 5
    run 4  final, timed
    run 5  original, timed, outputs saved after calls 4, 5
    run 6  final, records and outputs kept after call 4 by default

Collectors with a single-call capture budget record call 1 of run 6. Runs
1, 3 and 5 then also save call 1 for verification, with no change to timing.

When the collector trace is available, runs 1, 3, 4, and 5 are traced over their
timed calls for kernel-basis overhead, and run 6 over the recorded call for per-GPU kernel
windows (and hardware curves when enabled). Working files live in an owner-only
temporary directory removed at the end of every call.
"""

import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import socket
import sqlite3
import stat
import subprocess
import tempfile
import time
import traceback
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.backends import detect as detect_platform
from weaveprof.backends import vendor_of
from weaveprof.backends.base import Platform, RuntimeEvidence, RuntimeExpectation, evidence_diff
from weaveprof.engine import capture, checks, decode, diagnose, inject, runner, seal
from weaveprof.engine.checks._output import output_with_recorded
from weaveprof.engine.checks._stack import spill_summary
from weaveprof.engine.export import Selection, figure, select, trace
from weaveprof.engine.formats import paths, records
from weaveprof.engine.formats import policy as policy_format
from weaveprof.engine.formats import probe as probe_format
from weaveprof.engine.formats import run as run_format
from weaveprof.engine.formats.artifacts import (
    DIFF,
    FEEDBACK,
    FIGURE,
    INPUT,
    LOGS,
    POWER,
    RECORDS,
    SUMMARY,
    TRACE,
    records_name,
)
from weaveprof.engine.formats.feedback import Feedback, Problem, Rejected, read_input, read_json
from weaveprof.engine.formats.policy import GateResult
from weaveprof.engine.formats.probe import ProbeSpec
from weaveprof.engine.formats.result import ProfileResult
from weaveprof.engine.formats.run import RunSpec
from weaveprof.engine.formats.seal import Status
from weaveprof.engine.formats.vocab import Action, Check, ExitCode, HardwareMode
from weaveprof.engine.frontends import for_sources
from weaveprof.engine.frontends import get as frontend_of
from weaveprof.engine.frontends.base import (
    InjectionPlan,
    Mark,
    ProbeSite,
    RecorderConstants,
    SiteKind,
)
from weaveprof.engine.model import CaptureData, Instance, RunPlan, Timeline, cu_display_rows

WARMUP, TIMED = 3, 16
SAVED = (4, 5)
COUNT_CALLS = 3
RECORD_CALL = 4
# Counting build maps 1M 16-byte segments (16 MiB); final build sizes per warp.
COUNT_SEGMENTS = 1 << 20
HEADROOM = 1.25
LOG_LINES = 200
NOT_DONE: tuple[str, ...] = ()
FIGURE_LOG = "figure.log"
TRACE_LOG = "trace.log"
FIGURE_NEXT = (
    "Tell the person the figure could not be drawn on that machine and read "
    f"logs/{FIGURE_LOG} to them: the numbers are all there and every check passed, so "
    "changing the input will not help and calling again will not either."
)
FIGURE_NO_HARDWARE_NEXT = (
    "Tell the person overview.png was not drawn: they asked for hardware counters and the "
    "GPU shown has no aligned hardware curve, so Panel A would be missing and the picture "
    "would misreport the measurement. The software timeline is complete in summary.json; "
    "read per_gpu[].hardware.why there, fix the collector or its alignment, or call again "
    "with --hardware off to draw the software-only figure."
)
FIGURE_NO_POWER_NEXT = (
    "Tell the person overview.png was not drawn: hardware collection was requested on a "
    "platform with board-power sampling, but no valid power curve can be rendered. Read "
    "power.why and per_gpu[].hardware.why in summary.json, fix the power sampler or its "
    "alignment, or call again with --hardware off to draw the software-only figure."
)
# Per-machine lock file name; machine name is included when home is shared across hosts.
LOCK_NAME = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")
ANY_MACHINE = "any-machine"
HELD = (
    "this machine already has one profile call running: wait for it to finish, or stop it"
)
HELD_FOR_CLEAN = (
    "nothing was deleted: this machine has a profile call running, and its artifacts are "
    "in this directory"
)


def profile(
    source_dir: Path,
    input_dir: Path,
    hardware: HardwareMode,
    out_dir: Path | None,
) -> ProfileResult:
    """Profile the kernel named in `<input_dir>/probe.json`.

    `source_dir` is only read and copied. `input_dir` holds `run.json`, `probe.json`,
    and `run_once.py` outside `source_dir`. `out_dir` defaults to a new directory under
    `paths.runs()`. Never raises: unexpected engine errors return `ExitCode.INTERNAL`.
    """
    host = socket.gethostname()
    artifacts = work = call = None
    try:
        # Take the per-machine lock before creating artifacts so `clean` cannot race with it.
        with OneCall() as lock:
            artifacts = _artifact_dir(input_dir, out_dir)
            work = runner.private_dir(Path(tempfile.mkdtemp(prefix="weaveprof-")))
            call = _Call(Path(source_dir), Path(input_dir), hardware, artifacts, work)
            if lock.notice:
                call.notices.append(lock.notice)
            code = call.run()
            _keep_secrets_out(artifacts, code)
            _seal_if_it_passed(artifacts, Path(source_dir), code)
            notices = tuple(
                runner.mask_text(note, os.environ) for note in getattr(call, "notices", ())
            )
            return _result(
                code,
                host,
                artifacts,
                call.failed,
                getattr(call, "flagged", 0),
                notices=notices,
            )
    except Rejected as rejected:
        if artifacts is None:
            return refused(rejected.problems, rejected.next, input_dir, out_dir)
        code = _write_feedback(artifacts, rejected.problems, rejected.next)
        _keep_secrets_out(artifacts, code)
        return _result(code, host, artifacts, ())
    except decode.Impossible as error:
        if artifacts is not None:
            feedback = Feedback(
                code=ExitCode.INTERNAL, problems=(error.problem(),), next=error.next
            )
            (artifacts / FEEDBACK).write_text(
                feedback.model_dump_json(by_alias=True, indent=1, exclude_none=True)
            )
            _keep_secrets_out(artifacts, ExitCode.INTERNAL)
        return _internal_result(error, artifacts, host)
    except decode.Uncalibrated as error:
        if artifacts is None:
            return refused([error.problem()], error.next, input_dir, out_dir)
        code = _write_feedback(artifacts, [error.problem()], error.next)
        _keep_secrets_out(artifacts, code)
        notices = tuple(
            runner.mask_text(note, os.environ) for note in getattr(call, "notices", ())
        )
        return _result(code, host, artifacts, (), notices=notices)
    except Exception as error:
        if artifacts is not None:
            feedback = _unexpected(error, artifacts)
            (artifacts / FEEDBACK).write_text(
                feedback.model_dump_json(by_alias=True, indent=1, exclude_none=True)
            )
            _keep_secrets_out(artifacts, ExitCode.INTERNAL)
        return _internal_result(error, artifacts, host)
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)


def refused(
    problems: Sequence[Problem], next_: str, input_dir: Path, out_dir: Path | None
) -> ProfileResult:
    """Write feedback for a call refused before it created an artifact directory."""
    code = _write_feedback(artifacts := _somewhere_to_explain(input_dir, out_dir), problems, next_)
    if artifacts is not None:
        _keep_secrets_out(artifacts, code)
    return _result(code, socket.gethostname(), artifacts, ())


def plan_inputs(
    source_dir: Path, input_dir: Path, *, include_diff: bool = False
) -> dict[str, Any]:
    """Validate inputs and compute the read-only AST instrumentation plan offline.

    Never touches GPUs, never acquires the profile lock, and never writes to
    `source_dir` or `input_dir`. Raises `Rejected` on any input or site problem.
    """
    source = Path(source_dir)
    inputs = Path(input_dir)
    if not source.is_dir():
        raise Rejected(
            [
                Problem(
                    check=Check.INPUT,
                    what=f"source directory does not exist: {source}",
                    where="source_dir",
                    action=Action.FIX_INPUT,
                    who="agent",
                )
            ],
            "Pass an existing source directory.",
        )
    if not inputs.is_dir():
        raise Rejected(
            [
                Problem(
                    check=Check.INPUT,
                    what=f"input directory does not exist: {inputs}",
                    where="input_dir",
                    action=Action.FIX_INPUT,
                    who="agent",
                )
            ],
            "Pass an existing input directory holding probe.json.",
        )
    try:
        inside = paths.is_inside(inputs, source)
    except (OSError, RuntimeError) as error:
        raise Rejected(
            [
                Problem(
                    check=Check.INPUT,
                    what=f"cannot check input directory path ({inputs}): {error}",
                    where="input_dir",
                    action=Action.FIX_INPUT,
                    who="agent",
                )
            ],
            "Fix the input_dir or source_dir path and try again.",
        ) from error
    if inside:
        raise Rejected(
            [
                Problem(
                    check=Check.INPUT,
                    what=(
                        f"the input directory {inputs} is inside the source directory; "
                        "put it outside"
                    ),
                    where="input_dir",
                    action=Action.FIX_INPUT,
                    who="agent",
                )
            ],
            "Move the input directory outside the source directory and try again.",
        )

    probe = probe_format.load(inputs, source)
    run_file = inputs / run_format.FILE_NAME
    if os.path.lexists(run_file):
        run_format.load(inputs)
    plan = inject.plan(probe, source)
    payload: dict[str, Any] = {
        "schema": 1,
        "code": int(ExitCode.PASS),
        "kernel": probe.kernel,
        "frontend": plan.frontend,
        "sources": dict(probe.sources),
        "sites": [
            {
                "id": site.id,
                "file": site.file,
                "line": site.line,
                "before": site.before,
                "sync": site.sync,
                "slot": site.slot,
                "marks": [
                    {"kind": m.kind.value, "ref": m.ref, "text": m.text} for m in site.marks
                ],
            }
            for site in plan.sites
        ],
        "scopes": [
            {
                "function": sc.function,
                "file": sc.file,
                "line": sc.line,
                "is_kernel_entry": sc.is_kernel_entry,
                "call_sites": [list(pair) for pair in sc.call_sites],
            }
            for sc in plan.scopes
        ],
    }
    if plan.enclosed_loops:
        shell_warnings = []
        for ref, (ls, le) in sorted(plan.enclosed_loops.items()):
            idx = int(ref.rsplit("/", 1)[1])
            reg = probe.regions[idx]
            has_inner = any(
                s.file == reg.file
                and (ls, le) in s.loops
                and any(m.ref != ref for m in s.marks)
                for s in plan.sites
            ) or any(
                sc.file == reg.file and any(ls <= ca <= le for ca, _ in sc.call_sites)
                for sc in plan.scopes
            )
            if not has_inner:
                shell_warnings.append(
                    f"probe.json:{ref} ({reg.name!r}) wraps loop {reg.file}:{ls}-{le} from "
                    "outside with no inner probes; move probes inside the loop for per-tile "
                    "granularity (full-warp outer shells fail Check.RECORDS with code 1)"
                )
        if shell_warnings:
            payload["warnings"] = shell_warnings
    if include_diff:
        safe_parent = _safe_plan_temp_parent(source, inputs)
        with tempfile.TemporaryDirectory(prefix="weaveprof-plan-", dir=safe_parent) as tmp:
            tmp_path = Path(tmp)
            tmp_root = tmp_path.resolve(strict=True)
            if (
                paths.is_inside(tmp_path, source)
                or paths.is_inside(tmp_path, inputs)
                or paths.is_inside(tmp_root, source)
                or paths.is_inside(tmp_root, inputs)
            ):
                raise Rejected(
                    [
                        Problem(
                            check=Check.ENVIRONMENT,
                            what=(
                                "refusing to write offline plan diff inside source_dir or "
                                f"input_dir ({tmp_root})"
                            ),
                            where="TMPDIR",
                            action=Action.NONE,
                            who="user",
                        )
                    ],
                    "Point TMPDIR at a writable directory outside source_dir and input_dir "
                    "and try again.",
                )
            for rel, raw in plan.originals.items():
                dst = (tmp_root / rel).resolve()
                if not dst.is_relative_to(tmp_root):
                    raise Rejected(
                        [
                            Problem(
                                check=Check.INPUT,
                                what=f"source path escapes temporary planning directory: {rel}",
                                where=f"probe.json:/sources/{rel}",
                                action=Action.FIX_INPUT,
                                who="agent",
                            )
                        ],
                        "Use relative paths inside source_dir in probe.json:/sources.",
                    )
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(raw)
            counting = RecorderConstants(
                counting=True,
                n_segments=COUNT_SEGMENTS,
                launch=probe.launch or 0,
                segment_log2=0,
                warps_per_cta=1,
            )
            inject.write(plan, tmp_root, counting)
            payload["diff"] = inject.diff(source, tmp_root, plan)
    return payload


def export_trace(out_dir: Path, gpu: int, shown: Selection, path: Path | None) -> dict[str, Any]:
    """Export a Perfetto trace from kept records in `out_dir` for selected SMs or CTAs.

    Defaults to writing in the current working directory (never inside a sealed `out_dir`).
    """
    if not (out_dir / SUMMARY).is_file():
        raise _no_trace(
            f"{out_dir} holds no {SUMMARY}, so it is not the artifact directory of a call",
            "Point this at the directory a call wrote: its result's `out` says where.",
        )
    summary = read_json(out_dir / SUMMARY)
    kernel = summary.get("kernel") if isinstance(summary, dict) else None
    per_segment = (kernel or {}).get("segment_records")
    warps_per_cta = (kernel or {}).get("warps_per_cta")
    if not isinstance(per_segment, int) or not isinstance(warps_per_cta, int):
        raise _no_trace(
            f"{SUMMARY} in {out_dir} does not say how the records are laid out "
            "(kernel.segment_records, kernel.warps_per_cta)",
            "Use the directory of a call that passed, with its own summary.json.",
        )
    records_file = _records_of(out_dir, gpu)
    constants = _layout(records_file, per_segment, warps_per_cta)
    plan = _vocabulary(summary, out_dir)
    probe = read_input(ProbeSpec, out_dir / INPUT / probe_format.FILE_NAME)
    # The same display rows the call itself used: a post-hoc export must not renumber a
    # physical unit just because it decodes the buffer again. The map is read ONLY from this
    # artifact's own sealed summary (by GPU label), never from the engine's mutable cache,
    # so re-exporting on another machine selects the identical physical units.
    rows = _sealed_cu_rows(summary, gpu)
    env = summary.get("env") if isinstance(summary, dict) else {}
    env = env if isinstance(env, dict) else {}
    # Only a legacy artifact that truly lacks the key defaults to 1 GHz; an explicit
    # non-positive or non-integer rate is refused, never silently recovered.
    if "timer_hz" in env:
        timer_hz = env["timer_hz"]
        if not isinstance(timer_hz, int) or isinstance(timer_hz, bool) or timer_hz <= 0:
            raise _no_trace(
                f"{SUMMARY}'s env.timer_hz is not a positive integer: {timer_hz!r}",
                "Re-export from a call whose device description declares a valid tick rate.",
            )
    else:
        timer_hz = 1_000_000_000
    offsets_raw = env.get("timer_domain_offsets_ticks")
    offsets = None
    if offsets_raw is not None:
        try:
            offsets = _domain_offset_map(offsets_raw)
        except ValueError as error:
            raise _no_trace(
                f"{SUMMARY}'s env.timer_domain_offsets_ticks is not a domain-to-integer map: "
                f"{offsets_raw!r}",
                "Re-export from a call whose cross-domain calibration was recorded.",
            ) from error
    domains = env.get("timer_domains") or ()
    try:
        # The calibration of THIS GPU's own card, looked up by its UUID: a card without
        # one refuses the export instead of borrowing another card's offsets.
        offsets, uncertainty = _export_calibration(summary, env, offsets, gpu, domains)
        timeline = decode.read_timeline(
            records_file, constants, plan, cu_rows=rows or None,
            timer_hz=timer_hz, timer_domains=domains,
            timer_domain_offsets_ticks=offsets,
            timer_domain_uncertainty_ns=uncertainty,
        )
    except decode.Uncalibrated as error:
        raise _no_trace(str(error), error.next) from error
    asked, whole = trace.cost(timeline, shown)
    if asked > trace.BUDGET:
        raise _no_trace(
            f"those warps hold {asked} slices, more than the {trace.BUDGET} this exports "
            f"at once (the whole of this call is {whole})",
            "Ask for fewer SMs, or for single CTAs of them, and export more than once.",
        )
    target = path or Path(_trace_name(gpu, shown))
    covers = export_trace_write(timeline, probe, shown, target, summary)
    return {"path": str(target), "bytes": target.stat().st_size, "covers": covers}


def export_trace_write(
    timeline: Timeline, probe: ProbeSpec, shown: Selection, target: Path, summary: Any
) -> dict[str, Any]:
    """Write a targeted post-hoc Perfetto trace containing only the requested selection."""
    env = summary.get("env") if isinstance(summary, dict) else None
    return trace.write(
        [timeline],
        None,
        probe,
        shown,
        target,
        device=(env or {}).get("device"),
        hardware_why=(
            "hardware curves: not in this file. It was exported again from the kept "
            "records, which hold the timeline only; the curves are in the figure and "
            "the summary of the call itself"
        ),
        only_selected=True,
    )


def _trace_name(gpu: int, shown: Selection) -> str:
    """Default output filename encoding GPU and SM/CTA selection."""
    if shown.sms:
        which = "sm" + "-".join(str(sm) for sm in shown.sms)
    elif shown.ctas:
        which = "cta" + "-".join(str(cta) for cta in shown.ctas)
    else:
        which = "all"
    return f"trace.gpu{gpu}.{which}.{TRACE.removeprefix('trace.')}"


def _records_of(out_dir: Path, gpu: int) -> Path:
    """Locate the kept record buffer for `gpu` in `out_dir`, or raise Rejected."""
    named = out_dir / records_name(str(gpu))
    plain = out_dir / records_name(None)
    for where in (named, plain) if gpu == 0 else (named,):
        if where.is_file():
            return where
    there = sorted(p.name for p in out_dir.glob("records*.bin")) if out_dir.is_dir() else []
    raise _no_trace(
        f"{out_dir} holds no records for GPU {gpu}"
        + (f" (it holds {', '.join(there)})" if there else " and none at all"),
        "Only a call that passed keeps its full records. Run the call again, "
        "or ask for a GPU whose records are there.",
    )


def _layout(records_file: Path, per_segment: int, warps_per_cta: int) -> RecorderConstants:
    """Recover buffer layout constants from summary metadata and record file size."""
    size = records_file.stat().st_size
    segment_log2 = max(0, per_segment.bit_length() - 1)
    each = 16 * per_segment
    n_segments = (size - records.buffer_bytes(segment_log2, 0)) // each if each else 0
    if n_segments <= 0 or records.buffer_bytes(segment_log2, n_segments) != size:
        raise _no_trace(
            f"{records_file.name} is {size} bytes, which is not a whole number of "
            f"{each}-byte segments plus the launch's own words",
            "Use the records the call itself wrote; a copy cut short cannot be decoded.",
        )
    return RecorderConstants(
        counting=False,
        n_segments=n_segments,
        launch=0,
        segment_log2=segment_log2,
        warps_per_cta=warps_per_cta,
    )


def _vocabulary(summary: Any, out_dir: Path) -> InjectionPlan:
    """Rebuild the tag-to-mark mapping from `summary.json`'s `probes` list."""
    rows = summary.get("probes") if isinstance(summary, dict) else None
    marks: dict[int, list[Mark]] = {}
    for row in rows if isinstance(rows, list) else ():
        try:
            mark = Mark(SiteKind(row["kind"]), row["ref"], "")
            marks.setdefault(int(row["tag"]), []).append(mark)
        except (TypeError, KeyError, ValueError) as broken:
            raise _no_trace(
                f"{SUMMARY} in {out_dir} does not say what the probes' tags mean "
                f"({type(broken).__name__}: {broken})",
                "Use the directory of a call that passed, with its own summary.json.",
            ) from broken
    if not marks:
        raise _no_trace(
            f"{SUMMARY} in {out_dir} lists no probes, so the records cannot be read back",
            "Use the directory of a call that passed, with its own summary.json.",
        )
    sites = tuple(
        ProbeSite(
            id=tag & ~records.TAG_END,
            file="",
            line=0,
            before=not tag & records.TAG_END,
            marks=tuple(these),
            slot=None,
            loops=(),
        )
        for tag, these in sorted(marks.items())
    )
    return InjectionPlan(frontend="", sites=sites, scopes=(), originals={})


def _no_trace(what: str, then: str) -> Rejected:
    problem = Problem(check=Check.ENVIRONMENT, what=what, action=Action.NONE, who="user")
    return Rejected([problem], then)


def inspect_sources(
    source_dir: Path,
    *,
    rel_files: Sequence[str] | None = None,
    kernel: str | None = None,
) -> dict[str, Any]:
    """Extract an offline structural skeleton and pre-verified probe candidates."""
    src = Path(source_dir)
    if not src.is_dir():
        raise _stop(Check.INPUT, f"source directory does not exist: {src}")
    if rel_files:
        chosen = list(rel_files)
        for rel in chosen:
            if not (src / rel).is_file():
                raise _stop(Check.INPUT, f"source file not found: {src / rel}")
    else:
        supported = {
            sfx for fe in _all_frontends() if hasattr(fe, "inspect") for sfx in fe.suffixes
        }
        chosen = sorted(
            p.relative_to(src).as_posix()
            for p in src.rglob("*")
            if p.is_file() and not p.is_symlink() and p.suffix in supported
        )
        if not chosen:
            raise _stop(Check.INPUT, f"no inspectable kernel files found under {src}")
    fe = for_sources(chosen)
    if not hasattr(fe, "inspect"):
        raise _stop(
            Check.INPUT,
            f"offline skeleton inspection is not yet implemented for frontend {fe.name!r}",
        )
    return fe.inspect(src, chosen, kernel=kernel)


def _all_frontends() -> tuple[Any, ...]:
    from weaveprof.engine.frontends import FRONTENDS

    return FRONTENDS


def gate(
    out_dir: Path,
    source_dir: Path,
    *,
    baseline_dir: Path | None = None,
    baseline_source_dir: Path | None = None,
    policy_path: Path | None = None,
    markdown_path: Path | None = None,
) -> GateResult:
    """Evaluate Correctness CI and Performance CI gates against sealed artifacts."""
    cand_dir, src_dir = Path(out_dir), Path(source_dir)
    if not cand_dir.is_dir():
        raise _stop(Check.INPUT, f"artifact directory does not exist: {cand_dir}")
    if not src_dir.is_dir():
        raise _stop(Check.INPUT, f"source directory does not exist: {src_dir}")
    base_dir = Path(baseline_dir) if baseline_dir is not None else None
    if base_dir is not None and not base_dir.is_dir():
        raise _stop(Check.INPUT, f"baseline artifact directory does not exist: {base_dir}")
    protected = [cand_dir, *([base_dir] if base_dir is not None else [])]
    if markdown_path is not None and _path_inside_any(Path(markdown_path), protected):
        raise _stop(
            Check.INPUT,
            f"markdown path ({markdown_path}) must not point inside a sealed artifact directory",
        )
    policy = policy_format.load(Path(policy_path) if policy_path is not None else None)
    cand_summary = read_json(cand_dir / SUMMARY)
    try:
        cand_verify = seal.verify(cand_dir, src_dir)
    except Rejected:
        cand_verify = None
    base_summary = read_json(base_dir / SUMMARY) if base_dir is not None else None
    base_src = Path(baseline_source_dir) if baseline_source_dir is not None else None
    base_verify = None
    if base_dir is not None:
        try:
            base_verify = seal.verify(base_dir, base_src)
        except Rejected:
            base_verify = None
    result = checks.evaluate_gate(
        cand_summary, cand_verify, policy,
        baseline=base_summary, baseline_verify=base_verify,
        baseline_checked_sources=(base_src is not None),
    )
    if markdown_path is not None:
        md_target = Path(markdown_path)
        md_target.parent.mkdir(parents=True, exist_ok=True)
        md_target.write_text(checks.render_markdown(result), encoding="utf-8")
        result = result.model_copy(update={"markdown_path": str(md_target)})
    return result


def clean() -> tuple[int, str | None]:
    """Delete contents of the default run directory while holding the per-machine lock."""
    try:
        with OneCall():
            return _empty_runs(), None
    except Rejected:
        return 0, HELD_FOR_CLEAN


def _empty_runs() -> int:
    freed = 0
    runs = paths.runs()
    if runs.is_dir():
        for entry in runs.iterdir():
            files = [entry] if entry.is_file() else entry.rglob("*")
            freed += sum(p.lstat().st_size for p in files if p.is_file() or p.is_symlink())
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
    return freed


class OneCall:
    """Exclusive per-user, per-machine lock serializing concurrent `profile` and `clean` calls.

    Three distinct outcomes: acquired (proceed), already held (`Rejected` -> code 2),
    or lock mechanism failure (`RuntimeError` -> code 3).
    """

    def __init__(self) -> None:
        self.file, self.notice = _lock_file()
        self.handle: int | None = None

    def __enter__(self) -> "OneCall":
        try:
            runner.private_dir(self.file.parent)
            handle = os.open(self.file, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as error:
            raise _lock_broken(self.file, error) from error
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(handle)
            held = HELD if self.notice is None else f"{HELD}. {self.notice}"
            raise _stop(Check.ENVIRONMENT, held) from None
        except OSError as error:
            os.close(handle)
            raise _lock_broken(self.file, error) from error
        self.handle = handle
        return self

    def __exit__(self, *_: object) -> None:
        if self.handle is not None:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            os.close(self.handle)
            self.handle = None


def _lock_file() -> tuple[Path, str | None]:
    """Return `(lock_path, fallback_notice)` under `paths.engine_dir()`."""
    machine = socket.gethostname()
    engine = paths.engine_dir()
    if LOCK_NAME.fullmatch(machine):
        return engine / f"profile.{machine}.lock", None
    return engine / f"profile.{ANY_MACHINE}.lock", (
        f"this machine reports its name as {machine!r}, which cannot be part of a file "
        f"name, so the lock on one call at a time is named {ANY_MACHINE!r}: another "
        "machine that shares this home directory and also has no usable name would be "
        "refused a call of its own while this one runs"
    )


def _lock_broken(file: Path, error: OSError) -> RuntimeError:
    return RuntimeError(
        f"the lock that allows one profile call at a time could not be taken at {file}: "
        f"{type(error).__name__}: {error}. The call was not started: going on without "
        "the lock would let two calls measure each other"
    )


def _power_scope(vendor: Any, env: Mapping[str, str] | None, mode: HardwareMode) -> dict[str, str]:
    """The device scope board power is sampled over for one run.

    Under `sudo` the collector execs the tested program with an environment restored from
    a private file, so the GPUs the run really uses need not be the ones run.json names.
    Power is matched to the run afterwards by physical GPU UUID, so the sampler covers
    every physical GPU rather than guessing one and losing the board curve of the GPU
    that ran. Which variable restricts the target process is the vendor's own knowledge:
    widening the scope means dropping that restriction, not only asking for every device.
    """
    return vendor.power_scope(env, wide=mode == HardwareMode.SUDO)


@contextmanager
def _power_capture(
    vendor: Any, env: Mapping[str, str] | None = None, platform: Platform | None = None
):
    """Sample board power around one run; sensor failures are recorded, never raised."""
    box: dict[str, Any] = {"data": None, "why": None}
    sampler: Any = None
    try:
        factory = getattr(vendor, "power_sampler", None)
        if not callable(factory):
            raise RuntimeError("platform backend provides no board power sampler")
        try:
            sampler = factory(env, platform)
        except TypeError:
            sampler = factory(env)
        if sampler is None:
            raise RuntimeError("platform backend offers no power sensor")
        if getattr(sampler, "why", None):
            raise RuntimeError(str(sampler.why).removeprefix("not available: "))
        sampler.start()
        if getattr(sampler, "why", None):
            raise RuntimeError(str(sampler.why).removeprefix("not available: "))
    except Exception as error:  # noqa: BLE001 - optional sensor never fails a run
        if sampler is not None and callable(getattr(sampler, "close", None)):
            with suppress(Exception):
                sampler.close()
        box["why"] = f"not available: {type(error).__name__}: {error}"
        sampler = None
    try:
        yield box
    finally:
        if sampler is not None:
            try:
                box["data"] = sampler.stop()
                if box["data"] is None:
                    why = getattr(sampler, "why", None)
                    box["why"] = str(why) if why else "not available: no power samples read"
            except Exception as error:  # noqa: BLE001
                box["why"] = f"not available: {type(error).__name__}: {error}"
            finally:
                if callable(getattr(sampler, "close", None)):
                    with suppress(Exception):
                        sampler.close()


def _decoupled_problem(what: str, measured: dict[str, Any]) -> Problem:
    return Problem(check=Check.ENVIRONMENT, what=what, measured=measured, action=Action.NONE,
                   who="user")


def _decoupled_refuse(what: str, measured: dict[str, Any]) -> Rejected:
    return Rejected([_decoupled_problem(what, measured)],
                    "Tell the user the separate hardware pass is not proved to be the recorded "
                    "workload; no hardware, clock or power curve is overlaid.")


def _uuid_labels(procs: Mapping[str, Any], what: str) -> dict[str, str]:
    """One unique device UUID -> GPU label; a missing or shared UUID is refused."""
    out: dict[str, str] = {}
    for gpu, p in procs.items():
        u = _norm_uuid((p.result.get("device") or {}).get("uuid"))
        if not u or u in out:
            raise _decoupled_refuse(f"{what}: device UUIDs are missing or shared",
                                    {"gpu": gpu, "uuid": u})
        out[u] = gpu
    return out


def _decoupled_pairs(
    record: Mapping[str, Any], hw: Mapping[str, Any], orig: Mapping[str, Any] | None = None
) -> dict[str, str]:
    """Recorded label -> hardware-pass label by UUID. Run 1, run 6-record and run 6-hw must
    cover the SAME device set; a duplicate, missing or disjoint UUID is refused."""
    sides = {"run6-record": _uuid_labels(record, "run6-record"),
             "run6-hw": _uuid_labels(hw, "run6-hw")}
    if orig is not None:
        sides["run1-orig"] = _uuid_labels(orig, "run1-orig")
    if len({frozenset(s) for s in sides.values()}) > 1:
        raise _decoupled_refuse("the passes did not run on the same devices",
                                {k: sorted(v) for k, v in sides.items()})
    a, b = sides["run6-record"], sides["run6-hw"]
    return {a[u]: b[u] for u in a}


def _decoupled_indices(
    processes: Mapping[str, Any], timelines: Mapping[str, Any], hw: Any
) -> dict[str, int | None]:
    """Strict one-to-one collector device mapping; a duplicate or missing UUID is refused."""
    seen: dict[str, int] = {}
    for index, raw in (getattr(hw, "uuids", None) or {}).items():
        u = _norm_uuid(raw)
        if not u or u in seen:
            raise _decoupled_refuse("the collector's device UUIDs are missing or duplicated",
                                    {"index": index})
        seen[u] = index
    out: dict[str, int | None] = {}
    for gpu in timelines:
        proc = processes.get(gpu)
        res = proc.result if proc is not None else {}
        u = _norm_uuid((res.get("device") or {}).get("uuid"))
        if not u or u not in seen:
            raise _decoupled_refuse("a recorded device has no unique collector device",
                                    {"gpu": gpu, "uuid": u})
        out[gpu] = seen[u]
    sampled = set((getattr(hw, "samples", None) or {}).keys())
    if sampled and sampled != set(out.values()):
        raise _decoupled_refuse(
            "sampled collector devices and recorded GPUs are not a strict bijection",
            {"indices": sorted(sampled), "recorded": sorted(set(out.values()))},
        )
    return out


def _launch_geometry(data: Any, pid: int, window: tuple[int, int] | None) -> Any:
    """`(grid, block, dynamic shared)` of one exact launch, or None when not reported."""
    table = getattr(data, "launch_geometry", None)
    if table is None or window is None or not len(table):
        return None
    hit = table[(table["pid"] == pid) & (table["start"] == window[0])
                & (table["end"] == window[1])]
    if len(hit) != 1:
        return None
    row = hit[0]
    return (tuple(int(row[f"grid_{a}"]) for a in "xyz"),
            tuple(int(row[f"block_{a}"]) for a in "xyz"), int(row["shared"]))


def _decoupled_identity(
    run6, hw_run, timelines, windows, mangled: str,
    rec_windows: Mapping[str, tuple[int, int]] | None = None,
    recorded_launches: Mapping[str, tuple[int, int]] | None = None,
) -> list[Problem]:
    """Same symbol, same launch ordinal and same launch shape as the recorded run."""
    problems: list[Problem] = []
    rec_procs, rec_data = run6
    hw_procs, hw_data = hw_run
    for gpu, timeline in timelines.items():
        win, proc = windows.get(gpu), hw_procs.get(gpu)
        pid = int(proc.result["pid"]) if proc is not None else None
        rec = rec_procs.get(gpu)
        rec_pid = int(rec.result["pid"]) if rec is not None else None
        if win is None or pid is None:
            problems.append(_decoupled_problem(
                "the separate hardware pass has no profiled launch of the recorded kernel",
                {"gpu": gpu, "symbol": mangled}))
            continue
        hw_wins = capture.profiled_windows(hw_data, mangled, pid)
        rec_wins = (
            capture.profiled_windows(rec_data, mangled, rec_pid) if rec_pid and rec_data else []
        )
        untraced_record = rec_data is None and rec_windows is not None
        n_hw, n_rec = len(hw_wins), len(rec_wins)
        geo = _launch_geometry(hw_data, pid, win)
        want = (timeline.grid, timeline.block, timeline.dynamic_shared)
        if untraced_record:
            rec_win = None
            rec_geo_ok = True
            obs = recorded_launches.get(gpu) if recorded_launches is not None else None
            obs_count, obs_ord = obs if obs is not None else (0, 0)
            n_rec = obs_count
            same_ordinal = (
                obs_count >= 1 and 1 <= obs_ord <= obs_count and n_hw == n_rec
                and win in hw_wins and hw_wins.index(win) == obs_ord - 1
            )
        elif rec_windows is not None:
            rec_win = rec_windows.get(gpu)
            rec_geo = _launch_geometry(rec_data, rec_pid, rec_win)
            rec_geo_ok = (rec_geo is not None and rec_geo == want) if (
                getattr(rec_data, "launch_geometry", None) is not None
            ) else rec_geo is None or rec_geo == want
            same_ordinal = (
                rec_win is not None and rec_win in rec_wins and win in hw_wins
                and hw_wins.index(win) == rec_wins.index(rec_win)
            )
        else:
            matches = [w for w in rec_wins if _launch_geometry(rec_data, rec_pid, w) == want]
            rec_win = matches[0] if len(matches) == 1 else None
            rec_geo_ok = rec_win is not None
            same_ordinal = rec_win is not None and win in hw_wins and (
                hw_wins.index(win) == rec_wins.index(rec_win)
            )
        if (n_rec <= 0 or n_hw != n_rec or geo is None or geo != want
                or not rec_geo_ok or not same_ordinal):
            problems.append(_decoupled_problem(
                "the separate hardware pass did not launch the recorded kernel's identity",
                {"gpu": gpu, "launches": {"record": n_rec, "hardware": n_hw},
                 "geometry": geo, "recorded": list(want), "same_ordinal": same_ordinal}))
    return problems


def _saved_bytes(proc: Any, call: int) -> dict[str, Any] | None:
    """One call's saved outputs as (dtype, shape, bytes), or None when unreadable."""
    entry = (proc.result.get("outputs") or {}).get(str(call)) if proc is not None else None
    if not isinstance(entry, dict) or not entry:
        return None
    out: dict[str, Any] = {}
    for name, meta in entry.items():
        raw = proc.directory / str(meta.get("file") or "")
        path = raw.resolve()
        if raw.is_symlink() or not path.is_file() or proc.directory.resolve() not in path.parents:
            return None
        out[name] = (meta.get("dtype"), tuple(meta.get("shape") or ()), path.read_bytes())
    return out


def _workload_problems(pairs, hw_procs, orig_procs, rec_procs) -> list[Problem]:
    """Bitwise workload identity by device UUID: saved outputs, not durations, prove equal work.
    Each reference is addressed by the recorded device's UUID, never by its own GPU label."""
    problems: list[Problem] = []
    sides = (("run1-orig", orig_procs, SAVED), ("run6-record", rec_procs, (RECORD_CALL,)))
    labels = {name: _uuid_labels(procs, name) for name, procs, _ in sides}
    for gpu, label in pairs.items():
        u = _norm_uuid((rec_procs[gpu].result.get("device") or {}).get("uuid"))
        for name, procs, calls in sides:
            ref = procs.get(labels[name].get(u))
            for call in calls:
                mine, theirs = _saved_bytes(hw_procs.get(label), call), _saved_bytes(ref, call)
                if mine is None or theirs is None or mine != theirs:
                    problems.append(_decoupled_problem(
                        "the separate hardware pass did not compute the same outputs as the "
                        "run it stands for, so it is not the same workload",
                        {"gpu": gpu, "call": call, "reference": name,
                         "identical": mine is not None and mine == theirs}))
    return problems


def _match_hardware_indices(
    processes: Mapping[str, Any], timelines: Mapping[str, Any], hw: Any
) -> dict[str, int | None]:
    """Map each GPU label in `timelines` to its collector hardware device index via UUID."""
    if hw is None:
        return dict.fromkeys(timelines, None)
    uuids = getattr(hw, "uuids", None) or {}
    samples = getattr(hw, "samples", None) or {}
    indices: dict[str, int | None] = {}
    for gpu in timelines:
        proc = processes.get(gpu)
        result = proc.result if proc is not None else {}
        uuid = _norm_uuid((result.get("device") or {}).get("uuid"))
        index = next(
            (i for i, u in uuids.items() if uuid and _norm_uuid(u).endswith(uuid)),
            None,
        )
        if (
            index is None
            and len(timelines) == 1
            and len(samples) == 1
            and (not uuid or not any(_norm_uuid(u) for u in uuids.values()))
        ):
            index = next(iter(samples))
        indices[gpu] = index
    return indices


def _dispatch_identity(
    data: Any, pid: int | None, window: tuple[int, int] | None, *, device: int | None = None,
) -> tuple[int, int] | None:
    """The kernel trace's own `(dispatch_id, correlation_id)` for one exact launch window.

    A per-dispatch counter aggregate is only this launch's measurement when it carries the
    identity the trace gave that launch. Zero or several trace rows for the window mean the
    identity is not unambiguous, and None makes alignment refuse the aggregate.
    """
    table = getattr(data, "dispatch_ids", None)
    if table is None or pid is None or window is None or not len(table):
        return None
    mask = (
        (table["pid"] == pid) & (table["start"] == window[0]) & (table["end"] == window[1])
    )
    if device is not None and "device" in (table.dtype.names or ()):
        mask &= table["device"] == device
    hit = table[mask]
    if len(hit) != 1:
        return None
    return int(hit["dispatch_id"][0]), int(hit["correlation_id"][0])


def _cu_map_file(platform_name: str, device: Mapping[str, Any], gpu: str) -> Path:
    """Where one device's physical-unit -> display-row map is kept, by physical identity."""
    ident = _norm_uuid(device.get("uuid")) or str(device.get("pci_bus") or f"label-{gpu}")
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{platform_name}-{ident}")
    return paths.cu_maps() / f"{name}.json"


def _known_cu_rows(platform_name: str, device: Mapping[str, Any], gpu: str) -> dict[int, int]:
    """The rows this device's physical units were already given, or none yet."""
    path = _cu_map_file(platform_name, device, gpu)
    if not path.is_file():
        return {}
    try:
        raw = read_json(path)
        return {int(k): int(v) for k, v in raw.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}  # a map that cannot be read gives no rows: the units keep their own ids


def _stable_cu_rows(
    timelines: Mapping[str, Timeline], processes: Mapping[str, Any], platform: Platform | None
) -> dict[str, dict[int, int]]:
    """Show every physical unit on the row it keeps across runs, and remember the new ones.

    Ranking the units one run observed renumbers them in every subset ({4, 9} puts CU 9 on
    row 1, {9} on row 0, {2, 4, 9} on row 2), so the row comes from the device's persisted
    map instead. `physical_id` is left exactly as the anchor carried it: it is the identity.

    Only sparse physical-numbering platforms get a persisted map; a natively dense platform
    keeps its hardware numbering as the display row. Returns, per GPU label, the COMPLETE
    physical_id -> display_row map this call used, so the caller can seal it into summary.json
    and a later re-export reads it back from the artifact rather than this machine's cache.
    """
    name = platform.name if platform is not None else "gpu"
    used: dict[str, dict[int, int]] = {}
    for gpu, timeline in timelines.items():
        if not getattr(timeline, "sparse_physical", False):
            continue  # dense: the hardware number is already the stable display row
        ids = timeline.warps["physical_id"]
        if not len(ids):
            continue
        proc = processes.get(gpu)
        device = (proc.result if proc is not None else {}).get("device") or {}
        known = _known_cu_rows(name, device, gpu)
        rows = cu_display_rows(known, ids.tolist())
        timeline.warps["sm"] = [rows[int(p)] for p in ids]
        used[gpu] = rows
        if rows == known:
            continue
        path = _cu_map_file(name, device, gpu)
        with suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({str(k): v for k, v in sorted(rows.items())}, indent=1))
    return used


def _sealed_cu_rows(summary: Any, gpu: int) -> dict[int, int]:
    """The physical_id -> display_row map this artifact sealed for one GPU label.

    Looked up by the GPU's own label in `per_gpu` (which carries its device identity), never
    by a position in `env.gpus_used` and never from the engine's mutable cross-run cache: a
    re-export on another machine must select the same physical units this call sealed.
    """
    rows = summary.get("per_gpu") if isinstance(summary, dict) else None
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, dict) or row.get("gpu") != gpu:
            continue
        sealed = row.get("cu_rows")
        if isinstance(sealed, dict):
            try:
                return {int(k): int(v) for k, v in sealed.items()}
            except (TypeError, ValueError):
                return {}
        return {}
    return {}


def _process_ordinal(process: Any) -> int | None:
    """The device ordinal one process's helper reported, or None when it reported none."""
    result = process.result if process is not None else {}
    raw = (result.get("device") or {}).get("ordinal")
    return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) else None


def _device_candidates(process: Any, hw_index: int | None) -> list[int | None]:
    """Trace device IDs one process's launches may be attributed to, best first.

    The helper's own ordinal comes first; the collector's UUID-matched index is the
    fallback for a visible-device restriction that renumbered it. Recorded windows and
    kernel timings both walk this one list, so the two can never disagree about which
    device a process ran on. An empty list means nothing is known: `[None]` leaves a
    single-device trace attributable and a multi-device one refused.
    """
    ordinal = _process_ordinal(process)
    found = list(dict.fromkeys(d for d in (ordinal, hw_index) if d is not None))
    return found or [None]


def _one_device_each(
    gpus: Sequence[str], live: Mapping[str, list[int | None]]
) -> dict[str, int | None] | None:
    """A distinct live device per GPU, each in its own preference order, or None."""
    chosen: dict[str, int | None] = {}
    used: set[int | None] = set()

    def assign(at: int) -> bool:
        if at == len(gpus):
            return True
        gpu = gpus[at]
        for device in live[gpu]:
            if device in used:
                continue
            used.add(device)
            chosen[gpu] = device
            if assign(at + 1):
                return True
            used.discard(device)
            del chosen[gpu]
        return False

    return chosen if assign(0) else None


def _has_kernel_device_column(data: Any) -> bool:
    """Whether `data.kernels` carries a per-launch `device` column."""
    kernels = getattr(data, "kernels", None)
    dtype = getattr(kernels, "dtype", None)
    return "device" in (getattr(dtype, "names", None) or ())


def _device_attribution(
    pids: Mapping[str, int],
    candidates: Mapping[str, list[int | None]],
    has_evidence: Callable[[str, int | None], bool],
    *,
    has_device_ids: bool = True,
) -> dict[str, list[int | None]]:
    """The candidate devices each GPU may walk, resolved across every GPU of one PID.

    A PID two GPUs share is not a unique key, and neither is `(pid, device)` once both
    GPUs fall back onto the same trace device: each would claim launches only one of
    them ran. The GPUs of one PID are therefore mapped one-to-one onto distinct concrete
    trace device IDs that really hold their launches; `None` (unknown device) is refused
    for a shared PID because `device=None` aliases whichever single device ran, and a
    trace without a `device` column cannot separate shared-PID GPUs at all. When no
    concrete one-to-one mapping exists every GPU of that PID is refused (an empty walk)
    rather than letting one device's evidence be consumed twice. A PID with a single GPU
    keeps its own best-first fallback walk.
    """
    groups: dict[int, list[str]] = {}
    for gpu in sorted(pids):
        groups.setdefault(pids[gpu], []).append(gpu)
    walk = {gpu: list(candidates[gpu]) for gpu in pids}
    for gpus in groups.values():
        if len(gpus) < 2:
            continue
        if not has_device_ids:
            for gpu in gpus:
                walk[gpu] = []
            continue
        live = {
            gpu: [d for d in candidates[gpu] if d is not None and has_evidence(gpu, d)]
            for gpu in gpus
        }
        chosen = _one_device_each(gpus, live)
        for gpu in gpus:
            walk[gpu] = [chosen[gpu]] if chosen is not None else []
    return walk


def _timed_device_attribution(
    processes: Mapping[str, Any],
    hw_indices: Mapping[str, int | None],
    pids: Mapping[str, int],
    data: Any,
    name: str,
) -> dict[str, list[int | None]]:
    """Device attribution for one timed run, from the launches the trace really holds."""
    candidates = {
        gpu: _device_candidates(process, hw_indices.get(gpu))
        for gpu, process in processes.items()
    }

    def holds_launches(gpu: str, device: int | None) -> bool:
        return len(capture.process_durations(data, name, pids[gpu], device=device)) > 0

    return _device_attribution(
        pids, candidates, holds_launches, has_device_ids=_has_kernel_device_column(data)
    )


@dataclass(frozen=True)
class _RecordedLaunch:
    pid: int
    device: int | None
    call: int
    launch: int
    window: tuple[int, int]


class _RecordedWindows(Mapping[str, tuple[int, int]]):
    """One attribution for hardware, power and display, with reasons for rejected GPUs."""

    def __init__(self) -> None:
        self.targets: dict[str, _RecordedLaunch] = {}
        self.rejected: dict[str, str] = {}

    def __getitem__(self, gpu: str) -> tuple[int, int]:
        return self.targets[gpu].window

    def __iter__(self) -> Iterator[str]:
        return iter(self.targets)

    def __len__(self) -> int:
        return len(self.targets)


def _resolve_recorded_windows(
    run6: tuple[Mapping[str, Any], Any],
    mangled: str,
    timelines: Mapping[str, Any],
    probe: ProbeSpec,
    *,
    marked_calls: int = 1,
    recorded_offset: int | None = None,
    only_gpus: Collection[str] | None = None,
) -> _RecordedWindows:
    """Map each GPU label in `timelines` to its exact collector `(start_ns, end_ns)` window."""
    processes, data = run6
    resolved = _RecordedWindows()
    if data is None:
        return resolved
    all_gpus = {**processes, **timelines}
    hw_indices = _match_hardware_indices(processes, all_gpus, getattr(data, "hardware", None))
    pids: dict[str, int] = {}
    for gpu in all_gpus:
        proc = processes.get(gpu)
        res = proc.result if proc is not None else {}
        if "pid" in res:
            pids[gpu] = int(res["pid"])
    candidates = {
        gpu: _device_candidates(processes.get(gpu), hw_indices.get(gpu)) for gpu in pids
    }
    windows: dict[tuple[str, int | None], tuple[int, int] | None] = {}

    def window(gpu: str, device: int | None) -> tuple[int, int] | None:
        if (gpu, device) not in windows:
            windows[(gpu, device)] = _recorded_window(
                data, mangled, pids[gpu], probe, timelines.get(gpu), marked_calls,
                recorded_offset, device=device, rejected=resolved.rejected, gpu=gpu,
            )
        return windows[(gpu, device)]

    attribution = _device_attribution(
        pids,
        candidates,
        lambda gpu, d: window(gpu, d) is not None,
        has_device_ids=_has_kernel_device_column(data),
    )
    call = marked_calls - 1 if recorded_offset is None else recorded_offset
    for gpu in timelines:
        if only_gpus is not None and gpu not in only_gpus:
            continue
        if gpu not in pids:
            continue
        for device in attribution[gpu]:
            win = window(gpu, device)
            if win is not None:
                resolved.targets[gpu] = _RecordedLaunch(
                    pids[gpu], device, call, probe.launch or 0, win
                )
                resolved.rejected.pop(gpu, None)
                break
    return resolved


def _recorded_window(
    data, mangled: str, pid: int, probe: ProbeSpec, timeline,
    marked_calls: int, recorded_offset: int | None, device: int | None = None,
    *, rejected: dict[str, str] | None = None, gpu: str = "",
) -> tuple[int, int] | None:
    """Collector window of the recorded launch (disambiguated by `device` when needed)."""
    try:
        windows = capture.profiled_windows(data, mangled, pid, device=device)
    except TypeError:
        windows = capture.profiled_windows(data, mangled, pid)
    launch = probe.launch or 0
    if marked_calls < 1:
        return None
    offset = (marked_calls - 1) if recorded_offset is None else recorded_offset
    per_call = _expected_launches_per_call(timeline)
    if per_call is None and len(windows) >= marked_calls and len(windows) % marked_calls == 0:
        per_call = len(windows) // marked_calls
    if per_call is None or len(windows) != marked_calls * per_call:
        if rejected is not None and per_call is not None:
            rejected.setdefault(
                gpu, f"recorded launch count mismatch for PID {pid}, device {device}: "
                f"expected {marked_calls * per_call}, observed {len(windows)}",
            )
        return None
    if 0 <= launch < per_call and 0 <= offset < marked_calls:
        chosen = offset * per_call + launch
        start, end = windows[chosen]
        if any(i != chosen and a < end and b > start for i, (a, b) in enumerate(windows)):
            if rejected is not None:
                rejected[gpu] = f"overlapping launches for PID {pid}, device {device}"
            return None
        return start, end
    return None


def _window_quality_error(hw, index, pid, window) -> str | None:
    """Require exactly one assessment for the selected process and dispatch."""
    metadata = getattr(hw, "metadata", {})
    failed = metadata.get("failed_metrics", {}).get(index)
    quality = metadata.get("window_quality", {})
    if failed or window is None or index not in quality:
        return failed
    errors = [
        error for owner, start, end, error in quality[index]
        if owner == pid and (start, end) == window
    ]
    if len(errors) != 1:
        return f"expected one coverage assessment for PID {pid}, window {window}, got {len(errors)}"
    return errors[0]


def _commit_power_artifact(
    artifacts_dir: Path, timelines: Mapping[str, Any],
    power_rows: dict[str, tuple[Any, dict[str, Any]]],
    power_summary: dict[str, Any], power_payload: Mapping[str, Any] | None,
) -> tuple[dict[str, tuple[Any, dict[str, Any]]], dict[str, Any]]:
    """Atomically write `power.json` and validate strict JSON, or retract all power claims."""
    tmp_pw = artifacts_dir / f".{POWER}.tmp"
    try:
        if power_payload is not None:
            raw_text = json.dumps(power_payload, indent=1, allow_nan=False)
            tmp_pw.write_text(raw_text, encoding="utf-8")
            os.replace(tmp_pw, artifacts_dir / POWER)
            power_summary["raw_file"] = POWER
        json.dumps(power_summary, allow_nan=False)
        return power_rows, power_summary
    except Exception as error:  # noqa: BLE001
        with suppress(OSError):
            tmp_pw.unlink(missing_ok=True)
        with suppress(OSError):
            (artifacts_dir / POWER).unlink(missing_ok=True)
        why = f"not available: raw power export failed ({type(error).__name__}: {error})"
        retracted_rows = {g: (None, {"available": False, "why": why}) for g in timelines}
        retracted_summary = {
            "available": False, "source": None, "sample_interval_s": None,
            "stage": "run6", "raw_file": None, "why": why,
            "gpus": {g: {"available": False, "why": why} for g in timelines},
        }
        return retracted_rows, retracted_summary


def _proves_one_card(uuids: Collection[Any]) -> bool:
    """Positive proof that these rows describe ONE physical card: every row names a
    non-empty UUID and they all normalize to the same one. A missing UUID or a
    normalized conflict proves nothing of the kind -- an unnamed row is never assumed
    to be a named one, so it can never shrink the set toward a single-card attribution."""
    keys = {_norm_uuid(u) for u in uuids}
    return len(keys) == 1 and "" not in keys


def _bound_calibration(calibration: Any, uuid: Any, *, single_card: bool) -> Any:
    """The calibration measured on the card whose UUID this is, or None (uncalibrated).

    A per-UUID measurement is looked up strictly by that card's UUID: the vendor's listing
    and the target process spell the same UUID differently, so both are normalized before
    they are compared. A card missing from the measurement is NEVER answered with another
    card's offsets -- one device's cross-domain zeros are not another's, and borrowing them
    turns real serial scheduling into fabricated concurrency at the same total span.

    A legacy single-card measurement (no `by_uuid`) can only be attributed when the call
    POSITIVELY proved one physical card (`single_card`): every GPU row named the same
    non-empty normalized UUID. A row that lost its UUID, or two rows whose UUIDs conflict,
    leave the legacy measurement unattributable -- it is refused, never broadcast.
    """
    if calibration is None:
        return None
    by_uuid = getattr(calibration, "by_uuid", None) or {}
    if by_uuid:
        key = _norm_uuid(uuid)
        if not key:
            return None
        for raw, card in by_uuid.items():
            if _norm_uuid(raw) == key:
                return card
        return None
    return calibration if single_card else None


def _calibration_single_view(
    calibration: Any, targets: Collection[Any],
) -> tuple[dict[int, int] | None, int | None, str | None]:
    """The one measurement that is true of every card of the call, for the legacy
    single-card metadata.

    The successfully calibrated cards must COVER the call's own target cards: when a
    target card is missing from the measurement, or a target row never named its card,
    no offset is true of all of them and nothing is broadcast. Among the covered cards
    the offsets and error bounds must also agree; disagreement answers nothing. A legacy
    measurement names no card, so it is only attributed when the targets positively prove
    one physical card."""
    if calibration is None:
        return None, None, None
    wanted = {_norm_uuid(u) for u in targets}
    if not wanted or "" in wanted:
        return None, None, None
    by_uuid = getattr(calibration, "by_uuid", None) or {}
    if by_uuid:
        covered = {_norm_uuid(u): card for u, card in by_uuid.items()}
        if not wanted <= set(covered):
            return None, None, None
        cards = [covered[u] for u in sorted(wanted)]
    else:
        if not _proves_one_card(targets):
            return None, None, None
        cards = [calibration]
    first = cards[0]
    if all(
        c.offsets_ticks == first.offsets_ticks and c.uncertainty_ns == first.uncertainty_ns
        for c in cards
    ):
        return dict(first.offsets_ticks), first.uncertainty_ns, first.source
    return None, None, None


def _domain_offset_map(raw: Any) -> dict[int, int]:
    """A domain-to-integer-tick map as JSON holds it (keys are ints or their strings).
    ValueError on anything else: a bool, a fractional tick, a negative or repeated domain."""
    if not isinstance(raw, dict):
        raise ValueError(f"not a domain-to-integer map: {raw!r}")
    found: dict[int, int] = {}
    for domain, offset in raw.items():
        if isinstance(domain, bool):
            raise ValueError(f"domain {domain!r} is not a domain number")
        if isinstance(domain, int):
            index = domain
        elif isinstance(domain, str):
            try:
                index = int(domain, 10)
            except ValueError:
                raise ValueError(f"domain {domain!r} is not a domain number") from None
        else:
            raise ValueError(f"domain {domain!r} is not a domain number")
        if (
            index < 0 or index in found
            or not isinstance(offset, int) or isinstance(offset, bool)
        ):
            raise ValueError(f"domain {index!r} offset {offset!r} is not an integer tick")
        found[index] = offset
    return found


def _artifact_cards(summary: Any) -> int:
    """How many physical GPUs the artifact's own per-GPU rows describe.

    Rows naming the same normalized UUID are one card. A row that does not name its card
    is counted as a card of its own: it is not proved to be any named one, so it can never
    shrink the count toward a single-card attribution (the old `len(uuids - {""}) or
    len(rows)` collapsed a named row plus an unnamed row to 1 and let a legacy broadcast
    offset answer for the unnamed GPU)."""
    rows = summary.get("per_gpu") if isinstance(summary, dict) else None
    rows = rows if isinstance(rows, list) else []
    named: set[str] = set()
    unnamed = 0
    for r in rows:
        key = (
            _norm_uuid((r.get("device") or {}).get("uuid"))
            if isinstance(r, dict) and isinstance(r.get("device"), dict) else ""
        )
        if key:
            named.add(key)
        else:
            unnamed += 1
    return len(named) + unnamed


def _artifact_proves_one_card(summary: Any) -> bool:
    """Whether the artifact's per-GPU rows positively prove ONE physical card: every row
    names a non-empty UUID and they all normalize to the same one. A missing or conflicting
    UUID proves nothing, so a legacy single-card offset is never attributed through it."""
    rows = summary.get("per_gpu") if isinstance(summary, dict) else None
    if not isinstance(rows, list) or not rows:
        return False
    uuids = []
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("device"), dict):
            return False
        uuids.append(r["device"].get("uuid"))
    return _proves_one_card(uuids)


def _gpu_uuid(summary: Any, gpu: int) -> str | None:
    """The physical UUID of GPU `gpu` as the artifact's own per-GPU row recorded it.

    None when that row does not name its card: `env.gpus_used` is NEVER substituted for a
    missing row UUID -- the call's other card is not proof this row ran on it, and borrowing
    its identity would bind another card's calibration. An unbindable calibration is refused."""
    rows = summary.get("per_gpu") if isinstance(summary, dict) else None
    for row in rows if isinstance(rows, list) else ():
        if isinstance(row, dict) and row.get("gpu") == gpu:
            device = row.get("device")
            if isinstance(device, dict) and device.get("uuid"):
                return str(device["uuid"])
            return None
    return None


def _calibration_by_uuid(summary: Any) -> dict[str, dict[str, Any]] | None:
    """The artifact's per-card calibration, validated; None when it holds none at all."""
    raw = summary.get("calibration_by_uuid") if isinstance(summary, dict) else None
    if raw is None:
        return None
    if not isinstance(raw, dict) or not raw:
        raise decode.Uncalibrated(
            f"{SUMMARY}'s calibration_by_uuid is not a per-UUID calibration map: {raw!r}",
            {"calibration_by_uuid": str(raw)},
        )
    found: dict[str, dict[str, Any]] = {}
    for uuid, card in raw.items():
        if not isinstance(uuid, str) or not uuid or not isinstance(card, dict):
            raise decode.Uncalibrated(
                f"{SUMMARY}'s calibration_by_uuid holds a broken entry for {uuid!r}",
                {"uuid": str(uuid)},
            )
        try:
            offsets = _domain_offset_map(card.get("offsets_ticks"))
        except ValueError as error:
            raise decode.Uncalibrated(
                f"{SUMMARY}'s calibration of GPU {uuid} is not a domain-to-integer map: "
                f"{card.get('offsets_ticks')!r}",
                {"uuid": uuid},
            ) from error
        uncertainty = card.get("uncertainty_ns")
        source = card.get("source")
        if (
            not isinstance(uncertainty, int) or isinstance(uncertainty, bool) or uncertainty < 0
            or not isinstance(source, str) or not source
        ):
            raise decode.Uncalibrated(
                f"{SUMMARY}'s calibration of GPU {uuid} lacks a non-negative integer "
                f"uncertainty_ns and a source: {card!r}",
                {"uuid": uuid},
            )
        found[uuid] = {
            "offsets_ticks": offsets,
            "uncertainty_ns": uncertainty,
            "source": source,
            "representative_units": card.get("representative_units"),
        }
    return found


def _export_calibration(
    summary: Any, env: Mapping[str, Any], offsets: dict[int, int] | None, gpu: int,
    domains: Sequence[Any],
) -> tuple[dict[int, int] | None, Any]:
    """The offsets and error bound of GPU `gpu`'s OWN card, for the post-hoc trace.

    The per-card record is authoritative; the legacy single-card env view must agree with
    the card it is read for. A card with no calibration of its own refuses the export
    (`Uncalibrated`) instead of borrowing another card's, and an artifact that holds one
    broadcast offset for several GPUs cannot answer for any of them.
    """
    uncertainty = env.get("timer_domain_uncertainty_ns")
    by_uuid = _calibration_by_uuid(summary)
    if by_uuid is None:
        if offsets is not None and len(domains) > 1 and not _artifact_proves_one_card(summary):
            raise decode.Uncalibrated(
                f"{SUMMARY} holds one cross-domain offset for {_artifact_cards(summary)} GPU(s) "
                "and no per-UUID calibration, and its per-GPU rows do not prove one physical "
                "card (a UUID is missing or conflicting): which card it was measured on is "
                "not recorded, so it cannot be used for any of them",
                {"gpus": _artifact_cards(summary)},
            )
        return offsets, uncertainty
    uuid = _gpu_uuid(summary, gpu)
    key = _norm_uuid(uuid)
    card = next(
        (c for u, c in by_uuid.items() if _norm_uuid(u) == key), None
    ) if key else None
    if card is None:
        raise decode.Uncalibrated(
            f"GPU {gpu} ({uuid or 'UUID not recorded'}) has no cross-domain calibration in "
            f"{SUMMARY}: another card's offsets are never borrowed for it",
            {"gpu": gpu, "uuid": uuid, "calibrated_uuids": sorted(by_uuid)},
        )
    if offsets is not None and offsets != card["offsets_ticks"]:
        raise decode.Uncalibrated(
            f"{SUMMARY}'s env.timer_domain_offsets_ticks {offsets} is not GPU {gpu}'s own "
            f"calibration {card['offsets_ticks']}: the artifact's timer metadata disagrees "
            "with itself",
            {"gpu": gpu, "env": offsets, "by_uuid": card["offsets_ticks"]},
        )
    return dict(card["offsets_ticks"]), card["uncertainty_ns"]


def _recording_plan(
    record_call: int, size: int, backend: str | None, traced: bool,
) -> tuple[RunPlan, int, int | None]:
    """Keep the collector marker range and the recorded call index together."""
    record = RunPlan(
        calls=record_call,
        save_outputs=(record_call,),
        record_call=record_call,
        mark_calls=(max(1, record_call - 1), record_call) if traced else None,
        buffer_bytes=size,
        backend=backend,
    )
    if record.mark_calls is None:
        return record, 1, None
    first, last = record.mark_calls
    return record, last - first + 1, record_call - first


class _Call:
    """State for one profile call across its build, run, decode, check, and export steps."""

    def __init__(
        self,
        source: Path,
        inputs: Path,
        hardware: HardwareMode,
        artifacts: Path,
        work: Path,
    ) -> None:
        self.source, self.inputs, self.hardware = source, inputs, hardware
        self.artifacts, self.work = artifacts, work
        self.logs = runner.private_dir(artifacts / LOGS)
        self.notices: list[str] = []
        self.failed: tuple[Check, ...] = ()
        self.flagged = 0
        self.busiest_warp_records = 0
        self._cu_maps_used: dict[str, dict[int, int]] = {}
        self.collector_program: dict[str, str | None] | None = None
        self.hardware_measured: dict[str, Any] = {}
        self.figure_meta: dict[str, Any] = {}
        self.figure_next = FIGURE_NEXT
        self._power_box: dict[str, Any] = {"data": None, "why": "not available: run 6 did not run"}
        self.run_env: Mapping[str, str] = {}
        self.runtime_env: dict[str, str] = {}
        self.runtime_evidence: dict[str, RuntimeEvidence] = {}
        self.runtime_manifests: list[dict[str, Any]] = []
        self._timed_hardware = HardwareMode.OFF
        self._timer_calibration: Any = None
        self._timer_calibration_looked = False

    def run(self) -> ExitCode:
        spec = run_format.load(self.inputs)
        self.run_env = spec.env
        probe = probe_format.load(self.inputs, self.source)
        counting = RecorderConstants(True, COUNT_SEGMENTS, probe.launch or 0, 0, 1)
        preflight = for_sources(probe.sources)
        if getattr(preflight, "runtime_injection", False):
            preflight.prepare_runtime(None, self.work, counting, spec.env)
        shutil.copytree(self.inputs, self.artifacts / INPUT, dirs_exist_ok=True)
        platform = _platform()
        if platform.lane_names:
            counting = RecorderConstants(
                True, COUNT_SEGMENTS, probe.launch or 0, 0, len(platform.lane_names)
            )
        vendor = vendor_of(platform)
        backend = getattr(vendor, "runonce_backend", None)
        traced, hardware_why = self._capture_modes(platform, preflight)
        plan = inject.plan(probe, self.source)
        frontend = frontend_of(plan.frontend)
        orig = runner.make_copy(self.source, self.inputs, self.work, "orig")
        inst = runner.make_copy(self.source, self.inputs, self.work, "inst")
        unit_group_starts = tuple(g.start for g in platform.unit_groups)
        self._build(orig, spec, "orig", original=True)
        inject.write(plan, inst, counting, unit_group_starts=unit_group_starts)
        self._build(inst, spec, "inst-counting", original=False)

        mode = self.hardware if hardware_why is None else HardwareMode.OFF
        # Runtime injection uses a separate original-build pass for counters and
        # retains the usual warm-up and workload-identity checks in both passes.
        record_mode = HardwareMode.OFF if getattr(frontend, "runtime_injection", False) else mode
        single = record_mode != HardwareMode.OFF and platform.single_call_capture
        record_call = 1 if single else RECORD_CALL
        # The output gate compares the same call across runs 1, 3, 5 and 6.
        # Keep both post-warm-up samples even when counters can only fit one call.
        saved_calls = (1, *SAVED) if single else SAVED
        timed = RunPlan(
            calls=WARMUP + TIMED,
            save_outputs=saved_calls,
            mark_calls=(WARMUP + 1, WARMUP + TIMED) if traced else None,
            backend=backend,
        )
        run1 = self._run(orig, spec, timed, "run1-orig", platform, traced, original=True)
        count_plan = RunPlan(
            calls=COUNT_CALLS,
            record_call=COUNT_CALLS,
            buffer_bytes=records.buffer_bytes(0, COUNT_SEGMENTS),
            backend=backend,
        )
        run2 = self._run(
            inst, spec, count_plan, "run2-count", platform, False, original=False,
            **self._inst_env(frontend, plan, inst, spec, counting),
        )
        self._keep_evidence("run2-count", vendor, inst, run2[0], counting, COUNT_CALLS)
        final, self.busiest_warp_records = _final_constants(run2[0], probe, platform)
        inject.write(plan, inst, final, unit_group_starts=unit_group_starts)
        (self.artifacts / DIFF).write_text(inject.diff(self.source, inst, plan))
        self._build(inst, spec, "inst-final", original=False)

        size = records.buffer_bytes(final.segment_log2, final.n_segments)
        inst_timed = RunPlan(
            calls=WARMUP + TIMED,
            save_outputs=saved_calls,
            mark_calls=timed.mark_calls,
            buffer_bytes=size,
            backend=backend,
        )
        run3 = self._run(
            inst, spec, inst_timed, "run3-inst", platform, traced, original=False,
            **self._inst_env(frontend, plan, inst, spec, final),
        )
        self._keep_evidence("run3-inst", vendor, inst, run3[0], final, WARMUP + TIMED)
        inst_timed = RunPlan(
            calls=WARMUP + TIMED, mark_calls=timed.mark_calls, buffer_bytes=size,
            backend=backend,
        )
        run4 = self._run(
            inst, spec, inst_timed, "run4-inst", platform, traced, original=False,
            **self._inst_env(frontend, plan, inst, spec, final),
        )
        self._keep_evidence("run4-inst", vendor, inst, run4[0], final, WARMUP + TIMED)
        run5 = self._run(orig, spec, timed, "run5-orig", platform, traced, original=True)
        record, marked_calls, recorded_offset = _recording_plan(record_call, size, backend, traced)

        def launch(name: str, sampling: HardwareMode, frequency: int | None):
            options = self._inst_env(frontend, plan, inst, spec, final)
            if frequency is not None:
                options["freq_override_hz"] = frequency
            return self._run(
                inst, spec, record, name, platform, traced, original=False, mode=sampling,
                **options,
            )

        run6, hardware_why = self._capture_recording(
            launch, "run6-record", record_mode, why=hardware_why
        )
        self._keep_evidence("run6-record", vendor, inst, run6[0], final, record_call)
        self._bind_runtime_evidence()

        vendor = vendor_of(platform)
        found = []
        for copy in (orig, inst):
            files = frontend.find_binaries(copy, _home(copy), probe.kernel)
            ev = self.runtime_evidence.get("run6-record") if copy is inst else None
            found.append(vendor.read_binaries(files, evidence=ev) if ev is not None
                         else vendor.read_binaries(files))
        if spec.binary is not None:
            found = [
                _declared_binary(rows, spec.binary, copy, build)
                for rows, copy, build in zip(
                    found, (orig, inst), ("original", "instrumented"), strict=True
                )
            ]
        observed_inst = _observed_mangled(run3[1]) or _observed_mangled(run4[1])
        observed_orig = _observed_mangled(run1[1]) or _observed_mangled(run5[1])
        kernel = checks.compiled_kernel(
            found[0],
            found[1],
            plan,
            platform,
            observed_inst=observed_inst,
            observed_orig=observed_orig,
        )
        extra: list[Problem] = []
        runs = [run1, run3, run4, run5]
        if traced:
            names = (kernel[0].name, kernel[1].name, kernel[1].name, kernel[0].name)
            runs, extra = _with_kernel_times(runs, names, probe, run_names=_TIMED_RUN_NAMES)

        first_only = _hw_devices_first(spec)
        timelines, recorded_windows, hardware_rows = self._decode_recording_run(
            run6,
            final,
            plan,
            kernel[1].name,
            probe,
            hardware_why,
            first_only=first_only,
            marked_calls=marked_calls,
            recorded_offset=recorded_offset,
            platform=platform,
        )
        retry_missing = _retryable_hardware_missing(hardware_rows)
        hw_data = run6[1].hardware if run6[1] is not None else None
        prev_hz = (
            getattr(hw_data, "metadata", {}).get("attempted_hz", hw_data.frequency_hz)
            if hw_data is not None else None
        )
        fallback_hz = platform.metric_frequency_secondary_hz
        if (
            mode != HardwareMode.OFF
            and hardware_why is None
            and retry_missing
            and prev_hz is not None
            and fallback_hz > 0
            and prev_hz > fallback_hz
        ):
            self.notices.append(
                f"hardware sampling at {prev_hz} Hz missed the kernel window on one or more GPUs; "
                f"retried once at {fallback_hz} Hz ({retry_missing[0]})"
            )
            run6, hardware_why = self._capture_recording(
                launch, "run6-record-lowfreq", mode, frequency=fallback_hz
            )
            if getattr(frontend, "runtime_injection", False):
                self._keep_evidence("run6-record", vendor, inst, run6[0], final, record_call)
                self._bind_runtime_evidence()
                files = frontend.find_binaries(inst, _home(inst), probe.kernel)
                evidence = self.runtime_evidence["run6-record"]
                found[1] = vendor.read_binaries(files, evidence=evidence)
                if spec.binary is not None:
                    found[1] = _declared_binary(found[1], spec.binary, inst, "instrumented")
                observed_inst = _observed_mangled(run6[1]) if run6[1] is not None else observed_inst
                kernel = checks.compiled_kernel(found[0], found[1], plan, platform,
                    observed_inst=observed_inst, observed_orig=observed_orig)
            timelines, recorded_windows, hardware_rows = self._decode_recording_run(
                run6,
                final,
                plan,
                kernel[1].name,
                probe,
                hardware_why,
                first_only=first_only,
                marked_calls=marked_calls,
                recorded_offset=recorded_offset,
                platform=platform,
            )
        decoupled = mode != HardwareMode.OFF and bool(getattr(frontend, "runtime_injection", False))
        missing = [] if decoupled else _hardware_env_failures(hardware_rows)
        if self.hardware != HardwareMode.OFF and missing:
            extra.append(
                Problem(
                    check=Check.ENVIRONMENT,
                    what=f"hardware data was asked for ({self.hardware.value}) and {missing[0]}",
                    measured={"hardware": self.hardware.value} | self.hardware_measured,
                    action=Action.NONE,
                    who="user",
                )
            )
        if decoupled:
            hardware_rows, power_rows, power_summary, power_payload = self._decoupled_hardware(
                spec, platform, orig, run1, run6, final, timelines, kernel[1].name, probe,
                traced=traced, marked_calls=marked_calls, recorded_offset=recorded_offset,
                mode=mode, recorded_windows=recorded_windows,
            )
        else:
            power_rows, power_summary, power_payload = self._power(
                run6, self._power_box, timelines, kernel[1].name, probe,
                marked_calls=marked_calls, recorded_offset=recorded_offset,
                windows=recorded_windows,
            )
        power_rows, power_summary = _commit_power_artifact(
            self.artifacts, timelines, power_rows, power_summary, power_payload
        )
        requested_problems = self._requested_gates(
            timelines, hardware_rows, power_rows, platform, vendor
        )
        extra.extend(requested_problems)
        if requested_problems:
            self._refuse_requested_figure(requested_problems[0])
        evidence = checks.Evidence(
            probe=probe,
            plan=plan,
            tolerance=spec.tolerance,
            warmup=WARMUP,
            original=(runs[0][0], runs[3][0]),
            instrumented=(runs[1][0], runs[2][0]),
            records=timelines,
            platform=platform,
            kernel=kernel,
        )
        results = [
            output_with_recorded(evidence, run6[0], recorded_call=record_call)
            if check is checks.output
            else check(evidence)
            for check in checks.CHECKS
        ]
        for res in results:
            if res.check == Check.OUTPUT:
                for deg in res.summary.get("degenerate_outputs") or ():
                    self.notices.append(
                        f"output {deg['output']!r} on GPU {deg['gpu']} matched bitwise as "
                        f"{deg['reason']} ({deg['elements']} elements, dtype={deg['dtype']}); "
                        "verify the kernel wrote non-trivial output"
                    )
            elif res.check == Check.OVERHEAD and res.summary.get("near_limit_warning"):
                self.notices.append(str(res.summary["near_limit_warning"]))
        problems = [p for r in results if not r.passed for p in r.problems] + extra
        self.failed = tuple(
            dict.fromkeys([r.check for r in results if not r.passed] + [p.check for p in extra])
        )

        # Register-spill flags mark instrumentation effects without blocking exit status.
        flags = checks.stack_flags(evidence)
        self.flagged = len(flags)
        spill = spill_summary(
            evidence,
            flags,
            orig_build_log=_read_log(self.work / "build-orig.log"),
            inst_build_log=_read_log(self.work / "build-inst-final.log"),
        )
        if spill.get("severity") == "high" and spill.get("recommendation"):
            self.notices.append(str(spill["recommendation"]))
        gpu_order = sorted(timelines, key=int)
        if self.hardware != HardwareMode.OFF:
            for gpu in gpu_order:
                aligned, block = hardware_rows[gpu]
                if (
                    block.get("not_collected")
                    or _is_skipped_first(block)
                    or block.get("_launch_missing")
                ):
                    continue
                mismatch = block.get("alignment_error_pct")
                if aligned is None and mismatch is not None:
                    self.notices.append(_alignment_omission_notice(gpu, mismatch))
                elif aligned is not None and block.get("alignment_confidence") == "low":
                    detail = (
                        f" ({float(mismatch):.3f}% duration mismatch)"
                        if mismatch is not None and math.isfinite(float(mismatch))
                        else ""
                    )
                    self.notices.append(
                        f"hardware alignment confidence is low on GPU {gpu}{detail}: "
                        "software timeline is valid, interpret hardware correlation with caution"
                    )
        valid_spans = {
            g: span
            for g in gpu_order
            if (span := _timeline_span_ns(timelines.get(g))) is not None
        }
        primary_gpu = _choose_display_gpu(
            gpu_order, hardware_rows, timelines, valid_spans=valid_spans
        )
        display_notice = _display_gpu_notice(
            gpu_order, primary_gpu, hardware_rows, timelines, valid_spans=valid_spans
        )
        if display_notice is not None:
            self.notices.append(display_notice)
        gpu_summaries = {
            gpu: decode.summarize(
                timelines[gpu], plan, probe, run6[1], hardware_rows[gpu][0], flags=flags
            )
            for gpu in gpu_order
        }
        primary_diag = gpu_summaries[primary_gpu].get("diagnostic_quality")
        raw_grade = primary_diag.get("grade") if isinstance(primary_diag, Mapping) else None
        diagnostic_grade = raw_grade if isinstance(raw_grade, str) else None
        draw_order = [primary_gpu, *(g for g in gpu_order if g != primary_gpu)]
        draw_timelines = [timelines[g] for g in draw_order]
        trace_timelines = [timelines[g] for g in gpu_order]
        shown = select(draw_timelines, Selection(None, None))
        arch = (kernel[1].arch or None) or (platform.archs[0] if platform.archs else None)
        if requested_problems:
            # Already present in `extra`; no GPU's missing requested curve may leave a figure.
            no_picture = requested_problems[0]
        else:
            no_picture = self._draw(
                draw_timelines,
                probe,
                run6[1],
                shown,
                platform,
                hardware_rows,
                flags,
                arch=arch,
                chosen_gpu=primary_gpu,
                diagnostic_grade=diagnostic_grade,
                power_rows=power_rows,
                gpu_labels=draw_order,
                gpu_windows_ns=recorded_windows,
            )
        if no_picture is not None and not requested_problems:
            problems = [*problems, no_picture]
        code = _code(problems) if problems else ExitCode.PASS
        if not self.failed:
            for gpu, p in run6[0].items():
                name = records_name(None if len(timelines) == 1 else gpu)
                shutil.copy2(p.directory / RECORDS, self.artifacts / name)
        covers = (
            self._trace(trace_timelines, run6[1], probe, shown, platform, hardware_rows)
            if code == ExitCode.PASS
            else None
        )
        summary = self._summary(
            code,
            probe,
            spec,
            plan,
            platform,
            final,
            kernel,
            flags,
            covers,
            results,
            extra,
            timelines,
            run6[1],
            {1: run1, 2: run2, 3: run3, 4: run4, 5: run5, 6: run6},
            shown,
            hardware_rows,
            primary_gpu=primary_gpu,
            figure_meta=self.figure_meta,
            spill=spill,
            gpu_summaries=gpu_summaries,
            power_summary=power_summary,
        )
        summary["runtime_injection"] = bool(getattr(frontend, "runtime_injection", False))
        if self.runtime_manifests:
            summary["runtime_manifests"] = self.runtime_manifests
            summary["runtime_evidence"] = self._runtime_evidence_summary()
        (self.artifacts / SUMMARY).write_text(json.dumps(summary, indent=1))
        if problems:
            nexts = [r.next for r in results if not r.passed and r.next]
            if any(p.check not in _NON_LAUNCH_CHECKS for p in extra):
                nexts.append(_LAUNCHES_NEXT)
            if any(p.check == Check.ENVIRONMENT for p in extra):
                nexts.append(_HARDWARE_NEXT)
            if any(p.check in (Check.HARDWARE, Check.POWER) for p in extra):
                nexts.append(_CURVES_NEXT)
            if no_picture is not None:
                nexts.append(self.figure_next)
            _write_feedback(self.artifacts, problems, " ".join(dict.fromkeys(nexts)))
        return code

    def _draw(
        self,
        timelines: Sequence[Timeline],
        probe: ProbeSpec,
        capture_data: CaptureData | None,
        shown: Selection,
        platform: Platform,
        hardware_rows: dict,
        flags: Sequence[dict[str, Any]] = (),
        arch: str | None = None,
        chosen_gpu: str | None = None,
        diagnostic_grade: str | None = None,
        power_rows: dict | None = None,
        gpu_labels: Sequence[str] | None = None,
        gpu_windows_ns: Mapping[str, tuple[int, int]] | None = None,
        same_execution: bool = True,
    ) -> Problem | None:
        """Render overview.png, or log the full traceback and return a user-facing Problem."""
        keys = sorted(hardware_rows, key=int)
        chosen = (
            chosen_gpu
            if chosen_gpu is not None and chosen_gpu in hardware_rows
            else _choose_display_gpu(keys, hardware_rows)
        )
        hw_aligned, hw_block = hardware_rows[chosen]
        if np.ma.isMaskedArray(hw_aligned):
            hw_aligned = hw_aligned.data  # Show labelled boundary samples in the overview.
        if self.hardware != HardwareMode.OFF and not figure.has_panel_a_curves(
            hw_aligned, platform
        ):
            block = hw_block if hw_aligned is None else {
                **hw_block,
                "why": hw_block.get("why")
                or "no aligned curve survives Panel A's display filters (clock-only or "
                "near-zero link samples)",
            }
            return self._refuse_figure_without_hardware(chosen, block)
        power_aligned, power_block = (power_rows or {}).get(chosen, (None, {}))
        hardware_alignment_note: str | None = None
        if hw_aligned is not None and hw_block.get("alignment_confidence") == "low":
            err = hw_block.get("alignment_error_pct")
            if isinstance(err, (int, float)) and not isinstance(err, bool) and math.isfinite(err):
                hardware_alignment_note = f"low alignment (±{float(err):.1f}%)"
            else:
                hardware_alignment_note = "low alignment"
        hw_obj = capture_data.hardware if capture_data is not None else None
        hw_freq_hz = hw_obj.frequency_hz if hw_obj is not None else None
        resolved_arch = (
            arch if arch is not None else (platform.archs[0] if platform.archs else None)
        )
        self.figure_meta = {}
        target = self.artifacts / FIGURE
        # Same directory and same suffix: the draw infers its format from the extension,
        # and only a sibling file can be replaced onto the target atomically.
        partial = target.with_name(f".{target.stem}.tmp{target.suffix}")
        try:
            meta = figure.write(
                timelines,
                probe,
                capture_data,
                shown,
                partial,
                sm_count=platform.compute_units,
                hardware=hw_aligned,
                hardware_why=hw_block.get("why"),
                flags=flags,
                curves=platform.curves,
                device_name=platform.name,
                arch=resolved_arch,
                hw_freq_hz=hw_freq_hz,
                hw_observed_freq_hz=hw_block.get("observed_kernel_frequency_hz"),
                n_gpus=len(timelines),
                gpu_index=int(chosen) if str(chosen).isdigit() else 0,
                diagnostic_grade=diagnostic_grade,
                hardware_alignment_note=hardware_alignment_note,
                power=power_aligned,
                power_block=power_block,
                gpu_labels=gpu_labels,
                gpu_windows_ns=gpu_windows_ns,
                same_execution=same_execution,
                unit_name=platform.unit_name,
                lane_group_name=platform.lane_group_name,
                block_name=platform.block_name,
                unit_groups=tuple(
                    (g.name, g.count, g.start) for g in platform.unit_groups
                ),
                lane_names=platform.lane_names,
                hardware_resolution=(
                    hw_obj.resolution if hw_obj is not None else platform.hardware_resolution
                ),
            )
            if len(timelines) > 1:
                pg = meta.get("panel_gpus") if isinstance(meta, Mapping) else None
                if (
                    not isinstance(meta, Mapping)
                    or meta.get("multi_gpu_drawn") is not True
                    or not isinstance(pg, Mapping)
                    or int(pg.get("n_gpus") or 0) != len(timelines)
                ):
                    raise ValueError(
                        "Multi-GPU figure failed Panel (A) overview gate "
                        f"(expected {len(timelines)} GPUs, got {pg!r})"
                    )
            os.replace(partial, target)
            if isinstance(meta, Mapping):
                self.figure_meta = dict(meta)
        except Exception as error:
            # A half-drawn picture beside this call's summary reads as this call's result,
            # and so does one an earlier call left here: neither survives a failed draw.
            for stale in (partial, target):
                with suppress(OSError):
                    if stale.is_symlink() or stale.is_file():
                        stale.unlink()
            (self.logs / FIGURE_LOG).write_text(traceback.format_exc(), encoding="utf-8")
            said = f"{type(error).__name__}: {error}"
            self.notices.append(
                f"the figure could not be drawn: {said}; the whole traceback is in "
                f"logs/{FIGURE_LOG}"
            )
            return Problem(
                check=Check.ENVIRONMENT,
                what=f"the figure could not be drawn on this machine: {said}",
                measured={"traceback": f"logs/{FIGURE_LOG}"},
                action=Action.NONE,
                who="user",
            )
        return None

    def _refuse_requested_figure(self, problem: Problem) -> None:
        """Remove stale output and explain why a requested-curve gate forbids a new figure."""
        stale = self.artifacts / FIGURE
        if stale.is_symlink() or stale.is_file():
            stale.unlink()
        gpu = problem.measured["gpu"]
        why = problem.measured["why"]
        if problem.check == Check.POWER:
            self.figure_next = FIGURE_NO_POWER_NEXT
            self.notices.append(
                f"overview.png was not drawn: hardware was requested ({self.hardware.value}) "
                f"and this platform supports board power, but GPU {gpu} has no renderable "
                f"power curve ({why}); --hardware off draws the software-only figure"
            )
            return
        self.figure_next = FIGURE_NO_HARDWARE_NEXT
        self.notices.append(
            f"overview.png was not drawn: hardware was requested ({self.hardware.value}) but "
            f"GPU {gpu} has no renderable hardware curve ({why}); a figure without Panel A "
            "would misreport the measurement. summary.json holds the whole software timeline; "
            "--hardware off draws it without hardware curves"
        )

    def _refuse_figure_without_hardware(self, gpu: str, block: Mapping[str, Any]) -> Problem:
        """No overview.png without the hardware curve the caller asked for.

        A picture whose Panel A is empty reads like a measurement that saw no hardware
        activity, so when hardware was requested and the shown GPU has no aligned curve
        the figure is refused rather than drawn half-empty. Any picture an earlier call
        left here goes too: beside this call's summary it would be read as this call's.
        Only an explicit `--hardware off` asks for the software-only figure.
        """
        stale = self.artifacts / FIGURE
        if stale.is_symlink() or stale.is_file():
            stale.unlink()
        why = str(block.get("why") or "no aligned hardware samples for this GPU")
        self.figure_next = FIGURE_NO_HARDWARE_NEXT
        self.notices.append(
            f"overview.png was not drawn: hardware was requested ({self.hardware.value}) but "
            f"GPU {gpu} has no aligned hardware curve ({why}); a figure without Panel A would "
            "misreport the measurement. summary.json holds the whole software timeline; "
            "--hardware off draws it without hardware curves"
        )
        return Problem(
            check=Check.HARDWARE,
            what=(
                f"overview.png was not drawn: GPU {gpu} has no aligned hardware curve ({why})"
            ),
            measured={"gpu": gpu, "hardware_mode": self.hardware.value, "why": why},
            action=Action.NONE,
            who="user",
        )

    # -- steps ---------------------------------------------------------------

    def _build(self, copy: Path, spec: RunSpec, name: str, original: bool) -> None:
        log = self.work / f"build-{name}.log"
        status = runner.build(copy, spec, log)
        self._keep(log, f"build-{name}.log")
        if status == 0:
            return
        tail = _tail(log, 30)
        if original:
            missing = status == 127
            raise Rejected(
                [
                    Problem(
                        check=Check.BUILD,
                        what=f"the original copy does not build: run.json's build exited {status}",
                        measured={"exit": status, "log_tail": tail},
                        where="run.json:/build",
                        action=Action.NONE if missing else Action.FIX_BUILD,
                        who="user" if missing else "agent",
                    )
                ],
                "Read the end of the build log and fix run.json's build; then call again.",
            )
        raise Rejected(
            [
                Problem(
                    check=Check.BUILD,
                    what=f"the instrumented copy does not build ({name}), the original does",
                    measured={"exit": status, "log_tail": tail},
                    where="injected.diff",
                    action=Action.NONE,
                    who="user",
                )
            ],
            "Tell the user the instrumented copy does not build; injected.diff shows what "
            "the tool inserted.",
        )

    def _run(
        self,
        copy: Path,
        spec: RunSpec,
        plan: RunPlan,
        name: str,
        platform: Platform,
        traced: bool,
        original: bool,
        mode: HardwareMode = HardwareMode.OFF,
        freq_override_hz: int | None = None,
        extra_env: dict[str, str] | None = None,
        power: bool = False,
    ) -> tuple[dict[str, checks.Process], CaptureData | None]:
        """Execute one run and return `(processes_by_gpu_label, capture_data)`."""
        out_dir = self.work / "runs" / name
        if mode != HardwareMode.OFF:
            if freq_override_hz is not None:
                prefix = capture.command_prefix(
                    platform, mode, False, out_dir, freq_override_hz=freq_override_hz
                )
            else:
                prefix = capture.command_prefix(platform, mode, False, out_dir)
        elif traced:
            # A collector may retain the first session's metric configuration.
            # The backend decides whether a trace-only pass needs those flags.
            trace_mode = self._timed_hardware if plan.record_call is None else HardwareMode.OFF
            prefix = capture.command_prefix(platform, trace_mode, True, out_dir)
        else:
            prefix = []
        raw_dir = out_dir / capture.RAW_DIR
        sudo_cleanup = mode == HardwareMode.SUDO
        entered_read = False
        # Run 2 saves counts only. Every recording attempt also saves its outputs,
        # including a one-call capture and any lower-frequency retry.
        recording = plan.record_call is not None and plan.record_call in plan.save_outputs
        sample_power = (recording or power) and (
            traced or mode != HardwareMode.OFF)
        if recording and not sample_power:
            self._power_box = {"data": None, "why": "not collected: trace and hardware off"}
        try:
            if sample_power:
                vendor = vendor_of(platform)
                with _power_capture(
                    vendor, _power_scope(vendor, spec.env, mode), platform
                ) as power:
                    outcome = runner.run(copy, spec, plan, prefix, extra_env or {}, out_dir)
                self._power_box = power
            else:
                outcome = runner.run(copy, spec, plan, prefix, extra_env or {}, out_dir)
            self._keep(out_dir / "run.log", f"{name}.log")

            data = None
            # Hold collection read errors until the run outcome is checked so a process crash
            # or timeout is reported directly rather than its missing-report consequence.
            held: Exception | None = None
            if (traced or mode != HardwareMode.OFF) and (
                raw_dir / capture.LAUNCH_FILE
            ).exists():
                self.collector_program = self.collector_program or capture.collector_used(
                    platform, out_dir
                )
                entered_read = True
                try:
                    data = capture.read(platform, out_dir, sudo_cleanup=sudo_cleanup)
                except Exception as error:  # noqa: BLE001 - handled below if run succeeded
                    held = error
        finally:
            if (
                not entered_read
                and (traced or mode != HardwareMode.OFF)
                and (raw_dir.is_symlink() or raw_dir.exists())
            ):
                try:
                    capture._cleanup_raw(raw_dir, out_dir, sudo_cleanup)
                except Exception:  # noqa: BLE001 - preserve the primary error
                    pass
        errors = [p["error"] for p in outcome.processes if p.get("error")]
        if (
            outcome.timed_out
            or outcome.exit_code != 0
            or not outcome.processes
            or errors
            or getattr(outcome, "crashed", ())
        ):
            raise _run_failed(name, outcome, errors, original)
        if held is not None:
            if mode != HardwareMode.OFF and isinstance(held, _CAPTURE_READ_ERRORS):
                raise _capture_failed(name, held) from held
            raise held
        me = os.getuid()
        other = [p for p in outcome.processes if p.get("uid", me) != me or p.get("euid", me) != me]
        if other:
            p = other[0]
            raise Rejected(
                [
                    Problem(
                        check=Check.ENVIRONMENT,
                        what=f"{name}: the program ran as uid {p.get('uid')}, "
                        f"euid {p.get('euid')}, not as the caller (uid {me}); its results "
                        "are not used",
                        measured={"uid": p.get("uid"), "euid": p.get("euid"), "caller": me},
                        action=Action.NONE,
                        who="user",
                    )
                ],
                "Tell the user the program did not run as the caller; nothing of this run is kept.",
            )
        by_ordinal = sorted(
            outcome.processes, key=lambda p: ((p.get("device") or {}).get("ordinal", 0), p["pid"])
        )
        processes = {
            str(i): checks.Process(out_dir / f"process-{p['pid']}", p)
            for i, p in enumerate(by_ordinal)
        }
        return processes, data

    def _inst_env(self, frontend, plan, copy: Path, spec: RunSpec, consts) -> dict[str, Any]:
        """Stage one instrumented run's fresh identity; return the kwargs that hand it over."""
        if not getattr(frontend, "runtime_injection", False):
            return {}
        env = dict(frontend.run_env(consts))
        env |= frontend.prepare_runtime(plan, copy, consts, spec.env)
        self.runtime_env = env
        return {"extra_env": env}

    def _keep_evidence(
        self, name: str, vendor, copy: Path, processes, consts=None,
        expected_calls: int | None = None,
    ) -> None:
        """Verify post-instrumentation evidence and every requested call's commit."""
        if not self.runtime_env:  # build-time probes hand no runtime identity to verify
            return
        targets = tuple(
            (int(p.result["pid"]), str((p.result.get("device") or {}).get("uuid") or ""))
            for p in processes.values()
        )
        evidence = vendor.runtime_evidence(RuntimeExpectation(copy, self.runtime_env, targets))
        if evidence is None or not evidence.manifests:
            raise Rejected([Problem(
                check=Check.ENVIRONMENT,
                what=f"{name}: no verified post-instrumentation evidence from this vendor, "
                "so structure and occupancy cannot be judged",
                measured={"run": name}, action=Action.NONE, who="user")],
                "Tell the user the runtime injector's evidence is unavailable for this run.")
        expected = expected_calls or {
            "run2-count": COUNT_CALLS, "run3-inst": WARMUP + TIMED,
            "run4-inst": WARMUP + TIMED, "run6-record": RECORD_CALL,
        }.get(name)
        launch = getattr(consts, "launch", None)
        missing = []
        for m in evidence.manifests if expected is not None else ():
            f = m.fields
            if (launch is None or int(f["launch_ordinal"]) != launch + 1
                    or int(f["clear_seq"]) != expected
                    or f["committed_clear_seqs"] != list(range(1, expected + 1))):
                missing.append({"manifest": m.name, "launch_ordinal": f["launch_ordinal"],
                                "clear_seq": f["clear_seq"],
                                "committed_clear_seqs": f["committed_clear_seqs"]})
        if missing:
            raise Rejected([Problem(
                check=Check.STRUCTURE,
                what=f"{name}: not every requested target launch committed in clear order",
                measured={"run": name, "expected_ordinal": (
                    launch + 1 if launch is not None else None), "expected_calls": expected,
                    "evidence": missing}, action=Action.NONE, who="user")],
                "Tell the user a requested target launch was not instrumented and committed.")
        if name in ("run2-count", "run6-record"):
            owners = {(m.pid, _norm_uuid(m.gpu_uuid)): int(m.fields["launch_token"])
                      for m in evidence.manifests}
            bad = []
            for gpu, proc in processes.items():
                pid = int(proc.result["pid"])
                uuid = _norm_uuid((proc.result.get("device") or {}).get("uuid"))
                want = owners.get((pid, uuid), 0)
                try:
                    buf = records.split(
                        (proc.directory / RECORDS).read_bytes(),
                        consts.segment_log2, consts.n_segments,
                    )
                    found = buf.launch_owner
                except (OSError, ValueError, AttributeError):
                    found = None
                if not want or found != want:
                    bad.append({"gpu": gpu, "expected": want, "found": found})
            if bad:
                raise Rejected([Problem(
                    check=Check.STRUCTURE,
                    what=f"{name}: the device buffer was not written by the committed launch",
                    measured={"run": name, "launch_owners": bad},
                    action=Action.NONE, who="user")],
                    "Tell the user the recorded buffer has no matching committed launch owner.")
        self.runtime_evidence[name] = evidence

    def _bind_runtime_evidence(self) -> None:
        """Every instrumented run must have loaded one identical plan, tool and binary."""
        if not self.runtime_evidence:  # build-time probes keep no runtime evidence to bind
            return
        identities = {name: ev.identity for name, ev in self.runtime_evidence.items()}
        diff = evidence_diff(self.runtime_evidence, ("run3-inst", "run4-inst", "run6-record"))
        if len(set(identities.values())) > 1 or diff:
            raise Rejected([Problem(
                check=Check.STRUCTURE,
                what="the instrumented runs did not all load the same plan, tool and binary, "
                "or install the same sites on the same devices with the same recorded code",
                measured={"identities": {k: list(v) for k, v in identities.items()},
                          "disagreeing": diff},
                action=Action.NONE, who="user")],
                "Tell the user the instrumented runs disagree about what was injected.")
        folder = self.artifacts / "runtime_manifests"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True, exist_ok=True)
        refs: list[dict[str, Any]] = []
        for name, ev in sorted(self.runtime_evidence.items()):
            for one in ev.manifests:
                kept = folder / f"{name}.{one.name}"
                shutil.copy2(ev.plan_dir / one.name, kept)
                if _sha256(kept) != one.sha256.removeprefix("sha256:"):
                    raise Rejected([Problem(
                        check=Check.STRUCTURE,
                        what=f"the kept evidence for {name} is not the bytes that were verified",
                        measured={"manifest": one.name}, action=Action.NONE, who="user")],
                        "Tell the user the runtime evidence changed while it was being kept.")
                refs.append({
                    "run": name, "name": kept.relative_to(self.artifacts).as_posix(),
                    "sha256": one.sha256, "pid": one.pid, "gpu_uuid": one.gpu_uuid,
                })
        self.runtime_manifests = refs

    def _runtime_evidence_summary(self) -> dict[str, Any]:
        keys = ("plan_digest", "func_digest", "tool_so_sha256", "sm")
        resources = [r for ev in self.runtime_evidence.values() for r in ev.resources]
        post_binary_observable = all(r["binary_observed"] for r in resources)
        if not post_binary_observable:
            notice = (
                "runtime injector did not expose post-instrumentation bytecode or stack "
                "attributes; binary-level post-patch structure and spill are unobservable "
                "statically and perturbation is gated by timing overhead and decoupled "
                "hardware capture"
            )
            if notice not in self.notices:
                self.notices.append(notice)
        return {
            "identity": dict(zip(
                keys, self.runtime_evidence["run6-record"].identity, strict=True,
            )),
            "runs": sorted(self.runtime_evidence),
            "resources": resources,
            "post_binary_observable": post_binary_observable,
        }

    def _decoupled_hardware(
        self, spec, platform, orig, run1, run6, final, timelines, mangled, probe, *,
        traced, marked_calls, recorded_offset, mode, recorded_windows,
    ):
        """Hardware and power of a separate uninstrumented pass, bound to the recorded run.

        The recording run's counters describe the instrumented execution; this pass runs the
        original build and must prove the same workload before anything is overlaid."""
        vendor = vendor_of(platform)
        hw_plan = RunPlan(
            calls=max(SAVED), save_outputs=SAVED,
            # Without a recording-run trace, mark exactly its one recorded call.
            mark_calls=((max(1, RECORD_CALL - 1), RECORD_CALL) if traced
                        else (RECORD_CALL, RECORD_CALL)),
            backend=getattr(vendor, "runonce_backend", None),
        )
        hw = self._run(
            orig, spec, hw_plan, "run6-hw", platform, traced, original=True, mode=mode, power=True
        )
        pairs = _decoupled_pairs(run6[0], hw[0], run1[0])
        remapped = {gpu: hw[0][label] for gpu, label in pairs.items()}
        hw_run = (remapped, hw[1])
        windows = _resolve_recorded_windows(
            hw_run, mangled, timelines, probe,
            marked_calls=marked_calls, recorded_offset=recorded_offset,
        )
        recorded_launches = None
        if not traced:
            evidence = self.runtime_evidence.get("run6-record")
            manifests = evidence.manifests if evidence is not None else ()
            recorded_launches = {}
            for gpu, rec in run6[0].items():
                try:
                    pid = int(rec.result["pid"])
                    uuid = _norm_uuid((rec.result.get("device") or {}).get("uuid"))
                    manifest = next(
                        m for m in manifests
                        if m.pid == pid and _norm_uuid(m.gpu_uuid) == uuid
                    )
                    buf = records.split(
                        (rec.directory / RECORDS).read_bytes(),
                        final.segment_log2, final.n_segments,
                    )
                    count = int(np.max(buf.launches)) if buf.launches.size else 0
                    recorded_launches[gpu] = (count, int(manifest.fields["launch_ordinal"]))
                except (OSError, ValueError, TypeError, AttributeError, KeyError, StopIteration):
                    recorded_launches[gpu] = (0, 0)
        problems = _decoupled_identity(
            run6, hw_run, timelines, windows, mangled, rec_windows=recorded_windows,
            recorded_launches=recorded_launches,
        )
        problems += _workload_problems(pairs, hw[0], run1[0], run6[0])
        if problems:
            raise Rejected(problems,
                           "Tell the user the separate hardware pass could not be proved to have "
                           "run the same workload; no hardware, clock or power curve is overlaid.")
        rows = self._hardware(
            hw_run, mangled, timelines, probe, None, marked_calls=marked_calls,
            recorded_offset=recorded_offset, windows=windows, platform=platform, decoupled=True,
        )
        power_rows, power_summary, payload = self._power(
            hw_run, self._power_box, timelines, mangled, probe, marked_calls=marked_calls,
            recorded_offset=recorded_offset, windows=windows, decoupled=True,
        )
        return rows, power_rows, power_summary, payload

    def _measure_timer_calibration(self, platform: Platform | None) -> Any:
        """This machine's cross-domain calibration, measured once per call.

        Only a platform declaring more than one timer domain needs it. The vendor's probe
        runs on this machine once per target card, inside this call's isolated working
        directory, and answers per GPU UUID; when it cannot complete, the answer is None
        (uncalibrated) and the decoder refuses a unified cross-domain timeline -- the
        offsets are never guessed from the records, nor taken from another card.
        """
        if platform is None or len(platform.timer_domains) < 2:
            return None
        if not self._timer_calibration_looked:
            self._timer_calibration_looked = True
            calibrate = getattr(vendor_of(platform), "calibrate_timer_domains", None)
            if callable(calibrate):
                try:
                    self._timer_calibration = calibrate(
                        platform, self.run_env, work_dir=self.work
                    )
                except Exception as error:  # noqa: BLE001 - uncalibrated, never guessed
                    self.notices.append(
                        f"cross-domain timer calibration did not complete "
                        f"({type(error).__name__}): a unified cross-domain timeline "
                        "will be refused if the records span domains"
                    )
        return self._timer_calibration

    def _capture_modes(self, platform, preflight) -> tuple[bool, str | None]:
        """Check trace and counter availability before preparing the timed runs."""
        traced, why = capture.available(platform, HardwareMode.OFF)
        if traced and getattr(preflight, "runtime_injection", False):
            traced = False
            why = "runtime injection keeps device driver callbacks exclusive"
        if not traced:
            self.notices.append(f"no collector trace ({why}): overhead on the call basis")
        hardware_why = None
        if self.hardware != HardwareMode.OFF:
            ok, why_not = capture.available(platform, self.hardware)
            hardware_why = None if ok else f"not collected: {why_not}"
            if ok:
                self._timed_hardware = self.hardware
        return traced, hardware_why

    def _capture_recording(
        self, launch: Callable, name: str, mode: HardwareMode, *,
        why: str | None = None, frequency: int | None = None,
    ):
        """Retry a failed counter launch once with software recording only."""
        try:
            return launch(name, mode, frequency), why
        except Rejected as failed:
            if mode == HardwareMode.OFF:
                raise
            why = f"not collected: run 6 with the hardware counters failed: {failed}"
            self.hardware_measured = {k: v for p in failed.problems for k, v in p.measured.items()}
            try:
                return launch("run6-record-again", HardwareMode.OFF, None), why
            except Rejected as retry_failed:
                raise _fallback_failure(name, failed, retry_failed) from retry_failed

    def _requested_gates(
        self, timelines, hardware_rows, power_rows, platform, vendor,
    ) -> list[Problem]:
        # Requested curves are blocking evidence. The renderer owns renderability, but
        # checks owns the gate: pass its predicates in rather than importing export there.
        return [
            *checks.hardware_gate(
                self.hardware,
                hardware_rows,
                renderable=lambda aligned, _block: figure.has_panel_a_curves(aligned, platform),
                expected=tuple(timelines.keys()),
            ),
            *checks.utilization_gate(
                self.hardware, hardware_rows, records=timelines, curves=platform.curves,
            ),
            *checks.power_gate(
                self.hardware,
                power_rows,
                supported=callable(getattr(vendor, "power_sampler", None)),
                renderable=lambda aligned, block: (
                    figure._prepare_power_strip(aligned) is not None
                    or figure._prepare_run_power_strip(block) is not None
                ),
                skipped={
                    gpu for gpu, (_, block) in hardware_rows.items() if _is_skipped_first(block)
                },
                expected=tuple(timelines.keys()),
            ),
        ]

    def _decode_recording_run(
        self,
        run6,
        final,
        plan,
        mangled: str,
        probe: ProbeSpec,
        why: str | None,
        *,
        first_only: bool,
        marked_calls: int,
        recorded_offset: int | None,
        platform: Platform | None,
    ) -> tuple[dict[str, Any], _RecordedWindows, dict[str, tuple[Any, dict[str, Any]]]]:
        """Decode one recording run into its timelines, recorded windows and hardware rows.

        The first capture and the low-frequency retry read exactly these three things in
        this order, so one path serves both and they cannot drift apart.
        """
        timer_hz = platform.timer_hz if platform is not None else 1_000_000_000
        domains = tuple(d.units for d in platform.timer_domains) if platform is not None else ()
        calibration = self._measure_timer_calibration(platform)
        uuids = [
            _norm_uuid((p.result.get("device") or {}).get("uuid")) for p in run6[0].values()
        ]
        single_card = _proves_one_card(uuids)
        timelines = {}
        for gpu, p in run6[0].items():
            # Each GPU is decoded with the offsets measured on ITS OWN card: a card the
            # measurement does not cover gets None, and the decoder refuses its
            # cross-domain timeline rather than borrowing another card's zeros.
            card = _bound_calibration(
                calibration, (p.result.get("device") or {}).get("uuid"), single_card=single_card
            )
            timelines[gpu] = decode.read_timeline(
                p.directory / RECORDS, final, plan, timer_hz=timer_hz, timer_domains=domains,
                timer_domain_offsets_ticks=dict(card.offsets_ticks) if card is not None else None,
                timer_domain_uncertainty_ns=card.uncertainty_ns if card is not None else None,
            )
        self._cu_maps_used = _stable_cu_rows(timelines, run6[0], platform)
        windows = _resolve_recorded_windows(
            run6,
            mangled,
            timelines,
            probe,
            marked_calls=marked_calls,
            recorded_offset=recorded_offset,
        )
        rows = self._hardware(
            run6,
            mangled,
            timelines,
            probe,
            why,
            first_only=first_only,
            marked_calls=marked_calls,
            recorded_offset=recorded_offset,
            windows=windows,
            platform=platform,
        )
        return timelines, windows, rows

    def _hardware(
        self,
        run6,
        mangled: str,
        timelines,
        probe: ProbeSpec,
        why: str | None,
        *,
        first_only: bool = False,
        marked_calls: int = 1,
        recorded_offset: int | None = None,
        windows: Mapping[str, tuple[int, int]] | None = None,
        platform: Platform | None = None,
        decoupled: bool = False,
    ) -> dict[str, tuple[Any, dict[str, Any]]]:
        """Align hardware curves to each GPU's timeline and build summary hardware blocks."""
        processes, data = run6
        hw = data.hardware if data is not None else None
        rows: dict[str, tuple[Any, dict[str, Any]]] = {}
        if self.hardware == HardwareMode.OFF:
            for gpu in timelines:
                rows[gpu] = (None, {"available": False, "why": "not asked for (hardware off)"})
            return rows
        if why or hw is None:
            why_here = why or "not collected: the collection holds no GPU metrics"
            for gpu in timelines:
                rows[gpu] = (None, {"available": False, "why": why_here, "not_collected": True})
            return rows

        indices = (
            _decoupled_indices(processes, timelines, hw)
            if decoupled
            else _match_hardware_indices(processes, timelines, hw)
        )
        sampled_gpus = {g for g, idx in indices.items() if idx in hw.samples}
        resolved_wins = (
            windows
            if windows is not None
            else _resolve_recorded_windows(
                run6,
                mangled,
                timelines,
                probe,
                marked_calls=marked_calls,
                recorded_offset=recorded_offset,
                only_gpus=sampled_gpus,
            )
        )
        ref_cols = (
            frozenset(c.name for c in platform.curves if getattr(c, "reference", False))
            | frozenset(getattr(vendor_of(platform), "reference_curves", ()) or ())
            if platform is not None
            else frozenset()
        )
        matched: dict[str, tuple[Any, dict[str, Any]]] = {}
        for gpu, timeline in timelines.items():
            index = indices[gpu]
            if index not in hw.samples:
                continue
            window = resolved_wins.get(gpu)
            proc = processes.get(gpu)
            raw_pid = (proc.result if proc is not None else {}).get("pid")
            pid = raw_pid if type(raw_pid) is int else None
            target = (
                resolved_wins.targets.get(gpu) if isinstance(resolved_wins, _RecordedWindows)
                else None
            )
            if target is not None:
                pid = target.pid
            failure = _window_quality_error(hw, index, pid, window)
            if failure:
                matched[gpu] = (None, {
                    "available": False, "not_collected": True, "why": str(failure),
                    "source": hw.source, "requested_frequency_hz": hw.metadata.get("attempted_hz"),
                })
                continue
            s_arr = hw.samples[index]
            s_names = set(getattr(getattr(s_arr, "dtype", None), "names", None) or ())
            s_refs = ref_cols & s_names
            kw = {"reference_columns": s_refs} if s_refs else {}
            # Only identity-carrying samples (per-dispatch aggregates) can be bound to a
            # process; a plain sampled series has no pid column to filter on.
            if "pid" in s_names and pid is not None:
                kw["dispatch_pid"] = pid
            if getattr(hw, "resolution", "time_series") == "per_dispatch":
                kw["resolution"] = "per_dispatch"
                kw["dispatch_identity"] = _dispatch_identity(
                    data, pid, window, device=target.device if target else None
                )
            if isinstance(hw.frequency_hz, int) and hw.frequency_hz > 0:
                kw["requested_frequency_hz"] = hw.frequency_hz
            aligned, block = decode.align_hardware(
                timeline, window, s_arr, hw.source, decoupled=decoupled, **kw
            )
            interval = getattr(hw, "metadata", {}).get("configured_interval_ns")
            if interval and kw.get("resolution") != "per_dispatch":
                block["configured_interval_ns"] = interval
                block["configured_frequency_hz"] = round(1e9 / interval)
            if window is None and aligned is None:
                block = block | {"_launch_missing": True}
                if isinstance(resolved_wins, _RecordedWindows) and gpu in resolved_wins.rejected:
                    block["launch_detail"] = resolved_wins.rejected[gpu]
            elif _all_curves_empty(block):
                aligned = None
                block = {
                    **block,
                    "available": False,
                    "why": block.get("why")
                    or "not collected: all hardware metric curves in the kernel window are NaN",
                    "not_collected": True,
                }
            elif aligned is None and block.get("samples_in_window") == 0:
                block = block | {"not_collected": True}
            matched[gpu] = (aligned, block)

        for gpu in timelines:
            if gpu in matched:
                rows[gpu] = matched[gpu]
            elif first_only and len(timelines) > 1 and matched:
                rows[gpu] = (
                    None,
                    {"available": False, "why": _FIRST_ONLY_WHY, "skipped_first": True},
                )
            else:
                found = {
                    "available": False,
                    "why": "not collected: no GPU metrics for this GPU",
                }
                rows[gpu] = (None, found | {"not_collected": True})
        return rows

    def _power(
        self, run6, power_box: Mapping[str, Any], timelines, mangled: str, probe: ProbeSpec, *,
        marked_calls: int = 1, recorded_offset: int | None = None,
        windows: Mapping[str, tuple[int, int]] | None = None, decoupled: bool = False,
    ) -> tuple[dict[str, tuple[Any, dict[str, Any]]], dict[str, Any], dict[str, Any] | None]:
        """Align board-power samples per GPU; optional failures degrade cleanly."""
        summary: dict[str, Any] = {
            "available": False, "source": None, "sample_interval_s": None,
            "stage": "run6", "gpus": {}, "raw_file": None,
        }
        try:
            processes, data = run6
            pdata = power_box.get("data")
            if pdata is None:
                why = str(power_box.get("why") or "not available: no board power samples collected")
                summary["why"] = why
                empty = {g: (None, {"available": False, "why": why}) for g in timelines}
                return empty, summary, None
            mono = getattr(data, "session_start_mono_ns", None)
            unix = getattr(data, "session_start_unix_ns", None)
            raw_cwin = getattr(pdata, "capture_window_mono_ns", None)
            cap_win = (int(raw_cwin[0]), int(raw_cwin[1])) if raw_cwin is not None else None
            complete = bool(getattr(pdata, "complete", True))
            trunc_set = getattr(pdata, "truncated_uuids", frozenset())
            err_msg = getattr(pdata, "error", None)
            iv = pdata.interval_s
            safe_iv = (
                float(iv)
                if isinstance(iv, (int, float)) and math.isfinite(iv) and iv > 0 else None
            )
            summary.update(
                source=pdata.source, sample_interval_s=safe_iv,
                sampling_complete=complete, thread_error=err_msg,
                collector_session_start_mono_ns=mono, collector_session_start_unix_ns=unix,
                capture_window_mono_ns=list(cap_win) if cap_win is not None else None,
                sensor_note=pdata.note,
            )
            resolved_wins = (
                windows
                if windows is not None
                else _resolve_recorded_windows(
                    run6,
                    mangled,
                    timelines,
                    probe,
                    marked_calls=marked_calls,
                    recorded_offset=recorded_offset,
                )
            )
            rows, matched = {}, {}
            for gpu, timeline in timelines.items():
                try:
                    res = processes[gpu].result if gpu in processes else {}
                    dev_info = res.get("device") or {}
                    raw_uuid = dev_info.get("uuid")
                    uuid = _norm_uuid(raw_uuid)
                    key = next((k for k in pdata.samples if uuid and _norm_uuid(k) == uuid), None)
                    if key is None:
                        why = "no power curve: GPU UUID missing or unmatched in power samples"
                        aligned = None
                        block = {"available": False, "gpu_uuid": raw_uuid, "why": why}
                    else:
                        matched[key] = pdata.samples[key]
                        win = resolved_wins.get(gpu)
                        src_u = pdata.sources.get(key) or pdata.source
                        ref_u = pdata.min_refresh_by_uuid.get(key)
                        aligned, block = decode.align_power(
                            timeline, win, pdata.samples[key], source=src_u,
                            interval_s=pdata.interval_s, session_start_mono_ns=mono,
                            session_start_unix_ns=unix, min_refresh_ns=ref_u,
                            capture_window_mono_ns=cap_win,
                            sampling_complete=complete, truncated=(key in trunc_set),
                            sampling_error=err_msg, gpu_uuid=key,
                            sensor_kind=pdata.sensor_kinds.get(key), decoupled=decoupled,
                        )
                        if isinstance(resolved_wins, _RecordedWindows):
                            if gpu in resolved_wins.rejected:
                                block["launch_detail"] = resolved_wins.rejected[gpu]
                except Exception as gpu_err:  # noqa: BLE001
                    aligned = None
                    block = {
                        "available": False,
                        "why": f"power alignment failed: {type(gpu_err).__name__}: {gpu_err}",
                    }
                rows[gpu] = (aligned, block)
                summary["gpus"][gpu] = {
                    k: v for k, v in block.items() if not str(k).startswith("_")
                }
            summary["available"] = any(a is not None for a, _ in rows.values())
            if not matched:
                return rows, summary, None
            devs = []
            for k, arr in matched.items():
                dnames = set(arr.dtype.names or ())
                devs.append({
                    "gpu_uuid": k, "gpu_name": pdata.names.get(k),
                    "source": pdata.sources.get(k) or pdata.source,
                    "sensor_kind": pdata.sensor_kinds.get(k),
                    "min_refresh_ns": pdata.min_refresh_by_uuid.get(k),
                    "truncated": k in trunc_set, "sample_count": len(arr),
                    "fields": list(arr.dtype.names or ()),
                    "samples": [
                        {
                            "mono_ns": int(r["mono_ns"]), "unix_ns": int(r["unix_ns"]),
                            "query_ns": int(r["query_ns"]) if "query_ns" in dnames else None,
                            "sensor_ts_us": (
                                int(r["sensor_ts_us"]) if "sensor_ts_us" in dnames else None
                            ),
                            "power_w": float(r["power_w"]) if math.isfinite(r["power_w"]) else None,
                            "power_limit_w": (
                                float(r["power_limit_w"])
                                if "power_limit_w" in dnames and math.isfinite(r["power_limit_w"])
                                else None
                            ),
                            "limit_code": int(r["limit_code"]) if "limit_code" in dnames else None,
                            "sensor_code": (
                                int(r["sensor_code"]) if "sensor_code" in dnames else None
                            ),
                        }
                        for r in arr
                    ],
                })
            clk = {"session_start_mono_ns": mono, "session_start_unix_ns": unix}
            payload = {
                "schema": 1, "power_protocol_version": 1,
                "source": pdata.source, "sample_interval_s": safe_iv,
                "stage": "run6", "sampling_complete": complete, "thread_error": err_msg,
                "capture_window_mono_ns": list(cap_win) if cap_win is not None else None,
                "max_query_ns": decode.POWER_MAX_QUERY_NS,
                "align_limit_pct": decode.ALIGN_LIMIT_PCT,
                "sensor_note": pdata.note, "host": socket.gethostname(),
                "collector_clock": clk, "devices": devs, "gpus": summary["gpus"],
            }
            return rows, summary, payload
        except Exception as error:  # noqa: BLE001
            why = f"not available: {type(error).__name__}: {error}"
            empty = {g: (None, {"available": False, "why": why}) for g in timelines}
            err_summary: dict[str, Any] = {
                "available": False, "source": None, "sample_interval_s": None,
                "stage": "run6", "raw_file": None, "why": why,
                "gpus": {g: {"available": False, "why": why} for g in timelines},
            }
            return empty, err_summary, None

    def _keep(self, log: Path, name: str) -> None:
        if log.exists():
            (self.logs / name).write_text("\n".join(_tail(log, LOG_LINES)) + "\n")

    def _trace(
        self,
        timelines: Sequence[Timeline],
        capture_data: CaptureData | None,
        probe: ProbeSpec,
        shown: Selection,
        platform: Platform,
        hardware_rows: dict,
    ) -> dict[str, Any] | None:
        """Write the full-SM Perfetto trace within budget, or record a non-blocking notice."""
        try:
            return trace.write(
                list(timelines),
                capture_data,
                probe,
                shown,
                self.artifacts / TRACE,
                device=platform.name,
                hardware=[
                    a.data if np.ma.isMaskedArray(a) else a
                    for a, _ in (hardware_rows[g] for g in sorted(hardware_rows, key=int))
                ],
                only_selected=False,
            )
        except Exception as error:
            (self.logs / TRACE_LOG).write_text(traceback.format_exc(), encoding="utf-8")
            said = f"{type(error).__name__}: {error}"
            self.notices.append(
                f"the Perfetto file could not be written: {said}; the whole traceback is "
                f"in logs/{TRACE_LOG}. The records are kept, so `weaveprof trace "
                f"{self.artifacts} --sm <n>` writes one from them"
            )
            (self.artifacts / TRACE).unlink(missing_ok=True)
            return None

    def _summary(
        self,
        code,
        probe,
        spec,
        plan,
        platform,
        final,
        kernel,
        flags,
        covers,
        results,
        extra,
        timelines,
        trace_data,
        runs,
        shown,
        hardware_rows,
        primary_gpu: str | None = None,
        figure_meta: Mapping[str, Any] | None = None,
        spill: Mapping[str, Any] | None = None,
        gpu_summaries: Mapping[str, Mapping[str, Any]] | None = None,
        power_summary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        run6_processes = runs[6][0]
        first = timelines[min(timelines, key=int)]
        shown_gpu = int(primary_gpu if primary_gpu is not None else min(timelines, key=int))
        overhead = next(r for r in results if r.check == Check.OVERHEAD).summary
        call = overhead.get("call_by_gpu") or overhead.get("by_gpu") or {}
        worst_call = max(call.values(), key=lambda r: abs(r["overhead_pct"]), default=None)
        time_part: dict[str, Any] = {"runs_each": 2 * TIMED}
        if worst_call:
            time_part["call_us"] = {
                "orig_median": worst_call["orig_median_us"],
                "inst_median": worst_call["inst_median_us"],
                "orig_drift_pct": worst_call["orig_drift_pct"],
            }
        if overhead.get("basis") == "kernel":
            row = max(overhead["by_gpu"].values(), key=lambda r: abs(r["overhead_pct"]))
            time_part["kernel_us"] = {
                "orig": row["orig_median_us"],
                "inst": row["inst_median_us"],
                "source": trace_data.source if trace_data else None,
            }
        time_part["overhead_pct"] = {
            "kernel": overhead.get("overhead_pct") if overhead.get("basis") == "kernel" else None,
            "call": overhead.get("call_overhead_pct"),
            "basis": overhead.get("basis"),
        }
        per_gpu = []
        for gpu in sorted(timelines, key=int):
            aligned, block = hardware_rows[gpu]
            decoded = (
                gpu_summaries[gpu]
                if gpu_summaries is not None and gpu in gpu_summaries
                else decode.summarize(timelines[gpu], plan, probe, trace_data, aligned, flags=flags)
            )
            row = {
                "gpu": int(gpu),
                **decoded,
            }
            process = run6_processes.get(gpu)
            row["device"] = process.result.get("device") if process else None
            if gpu in self._cu_maps_used:
                # Seal the complete physical_id -> display_row map this call used, so a
                # re-export on any machine reads it back here instead of a local cache.
                row["cu_rows"] = {
                    str(k): v for k, v in sorted(self._cu_maps_used[gpu].items())
                }
            row["hardware"] = {
                k: v for k, v in block.items() if k != "not_collected" and not k.startswith("_")
            }
            ordering = timelines[gpu].cross_domain_ordering
            if ordering is not None:
                row["cross_domain_ordering"] = ordering
            per_gpu.append(row)
        check_part = {r.check.value: r.summary for r in results}
        for p in (p for p in extra if p.check not in _NON_LAUNCH_CHECKS):
            check_part.setdefault("launches", {"pass": False, "problems": []})
            check_part["launches"]["problems"].append(p.what)
        cards, by_run, timing_moved, other_moved = _gpus_used({n: r[0] for n, r in runs.items()})
        if timing_moved:
            self.notices.append(
                "the timing runs (1, 3, 4, 5) did not all get the same GPUs (the lock in `wrap` "
                "chose them): the overhead and the original's drift compare different physical "
                "GPUs; env.gpus_by_run lists the GPUs of each run, in the order of their GPU labels"
            )
        elif other_moved:
            self.notices.append(
                "count/recording runs used different GPUs than the timing runs; timing runs "
                "stayed on the same GPUs (env.gpus_by_run lists each run's GPUs)"
            )
        shown_in_figure: dict[str, Any] = {
            "gpu": shown_gpu,
            "sm": list(shown.sms or ()),
            "cta": list(shown.ctas or ()),
        }
        if isinstance(figure_meta, Mapping):
            zoom_cta = figure_meta.get("zoom_cta")
            if zoom_cta is not None and not isinstance(zoom_cta, bool):
                try:
                    zoom_cta_int = int(zoom_cta)
                except (TypeError, ValueError):
                    zoom_cta_int = None
                if zoom_cta_int is not None:
                    shown_in_figure["zoom_cta"] = zoom_cta_int
                    zoom_reason = figure_meta.get("zoom_reason")
                    if zoom_reason:
                        shown_in_figure["zoom_reason"] = str(zoom_reason)
            panel_b = figure_meta.get("panel_b")
            if isinstance(panel_b, Mapping):
                shown_in_figure["panel_b"] = dict(panel_b)
            panel_c = figure_meta.get("panel_c")
            if isinstance(panel_c, Mapping):
                shown_in_figure["panel_c"] = dict(panel_c)
            panel_gpus = figure_meta.get("panel_gpus")
            if isinstance(panel_gpus, Mapping):
                shown_in_figure["panel_gpus"] = dict(panel_gpus)
            if "panel_d" in figure_meta:
                panel_d = figure_meta.get("panel_d")
                if isinstance(panel_d, Mapping):
                    panel_d_dict = dict(panel_d)
                    shown_in_figure["panel_d"] = panel_d_dict
                    if "zoom_cta" not in shown_in_figure:
                        pd_cta = panel_d_dict.get("cta")
                        if pd_cta is not None and not isinstance(pd_cta, bool):
                            try:
                                shown_in_figure["zoom_cta"] = int(pd_cta)
                            except (TypeError, ValueError):
                                pass
                    if "zoom_cta" in shown_in_figure and "zoom_reason" not in shown_in_figure:
                        pd_reason = (
                            figure_meta.get("zoom_reason")
                            or panel_d_dict.get("reason")
                            or panel_d_dict.get("selection")
                        )
                        if pd_reason:
                            shown_in_figure["zoom_reason"] = str(pd_reason)
                elif panel_d is None:
                    shown_in_figure["panel_d"] = None
        calibration = self._measure_timer_calibration(platform)
        target_uuids = [c.get("uuid") for c in cards]
        offsets_view, uncertainty_view, source_view = _calibration_single_view(
            calibration, target_uuids
        )
        by_uuid = dict(getattr(calibration, "by_uuid", None) or {})
        if not by_uuid and calibration is not None and _proves_one_card(target_uuids):
            # A backend that measured one card without naming it: the call positively
            # proved one physical card, so the artifact still records it per UUID.
            by_uuid = {str(cards[0]["uuid"]): calibration}
        calibration_payload = {
            str(uuid): {
                "offsets_ticks": {str(d): int(o) for d, o in card.offsets_ticks.items()},
                "uncertainty_ns": int(card.uncertainty_ns),
                "source": card.source,
                "representative_units": [int(u) for u in card.representative_units],
            }
            for uuid, card in by_uuid.items()
        }
        ordering_bound = max(
            (
                r["cross_domain_ordering"]["cross_domain_ordering_uncertainty_ns"]
                for r in per_gpu if "cross_domain_ordering" in r
            ),
            default=None,
        )
        primary_row = next(
            (r for r in per_gpu if r["gpu"] == shown_gpu), per_gpu[0] if per_gpu else None
        )
        diag_quality = (
            primary_row["diagnostic_quality"]
            if primary_row is not None and "diagnostic_quality" in primary_row
            else next((r["diagnostic_quality"] for r in per_gpu if "diagnostic_quality" in r), None)
        )
        return {
            "schema": 1,
            "code": int(code),
            "kernel": {
                "name": probe.kernel,
                "compiled": kernel[1].name,
                "launch": probe.launch or 0,
                "grid": list(first.grid),
                "block": list(first.block),
                "ctas_started": int(len(set(first.warps["cta"].tolist())))
                if len(first.warps)
                else 0,
                "warps_per_cta": final.warps_per_cta,
                "segment_records": 1 << final.segment_log2,
                "busiest_warp_records": self.busiest_warp_records,
            },
            "probes": [
                {
                    "tag": site.id | (0 if site.before else records.TAG_END),
                    "kind": mark.kind.value,
                    "ref": mark.ref,
                }
                for site in plan.sites
                for mark in site.marks
            ],
            "env": {
                "device": platform.name,
                "sm_count": platform.compute_units,
                "timer_hz": platform.timer_hz,
                "timer_domains": [list(d.units) for d in platform.timer_domains],
                "timer_domain_offsets_ticks": (
                    {str(d): int(o) for d, o in offsets_view.items()}
                    if offsets_view is not None else None
                ),
                "timer_domain_uncertainty_ns": uncertainty_view,
                "timer_domain_calibration_source": source_view,
                "cross_domain_ordering_uncertainty_ns": ordering_bound,
                "gpus_used": cards,
                "gpus_by_run": by_run,
                "weaveprof": _engine_version(),
                "hardware": {"mode": self.hardware.value},
                "collector": trace_data.source if trace_data else None,
                "collector_program": self.collector_program,
                "wrap": list(spec.wrap),
            },
            "time": time_part,
            "per_gpu": per_gpu,
            **({"calibration_by_uuid": calibration_payload} if calibration_payload else {}),
            "checks": check_part,
            "flags": list(flags),
            **({"spill": dict(spill)} if spill is not None else {}),
            **({"diagnostic_quality": diag_quality} if diag_quality is not None else {}),
            **({"power": dict(power_summary)} if power_summary is not None else {}),
            "not_done": list(NOT_DONE),
            "notices": self.notices,
            "inputs": {
                "probe_sha256": _sha256(self.inputs / probe_format.FILE_NAME),
                "run_sha256": _sha256(self.inputs / run_format.FILE_NAME),
                "sources": dict(probe.sources),
            },
            "shown_in_figure": shown_in_figure,
            "files": {
                "host": socket.gethostname(),
                "dir": str(self.artifacts),
                **_files(self.artifacts),
                **({"trace_covers": covers} if covers else {}),
            },
        }


_TIMING_RUN_NUMBERS = frozenset({1, 3, 4, 5})


def _gpus_used(
    runs: dict[int, dict[str, checks.Process]],
) -> tuple[list[dict], dict[str, list[str | None]], bool, bool]:
    """Deduplicate physical GPUs across runs; split timing-run (1/3/4/5) vs count/record moves."""
    cards: dict[str, dict[str, Any]] = {}
    by_run: dict[str, list[str | None]] = {}
    timing_seqs: set[tuple[str, ...]] = set()
    other_seqs: set[tuple[str, ...]] = set()
    for number, processes in sorted(runs.items()):
        mine: list[str | None] = []
        seq: list[str] = []
        for label in sorted(processes, key=int):
            device = processes[label].result.get("device") or {}
            key = _norm_uuid(device.get("uuid")) or str(device.get("pci_bus") or f"label {label}")
            cards.setdefault(key, {"uuid": device.get("uuid"), "pci_bus": device.get("pci_bus")})
            mine.append(device.get("pci_bus") or device.get("uuid"))
            seq.append(key)
        by_run[str(number)] = mine
        target = timing_seqs if number in _TIMING_RUN_NUMBERS else other_seqs
        target.add(tuple(seq))
    timing_moved = len(timing_seqs) > 1
    other_moved = (
        any(s not in timing_seqs for s in other_seqs) if timing_seqs else len(other_seqs) > 1
    )
    return (
        sorted(cards.values(), key=lambda c: str(c["pci_bus"])),
        by_run,
        timing_moved,
        other_moved,
    )


NO_VERSION = (
    "unknown: the engine is on PYTHONPATH here, not installed, so there is no packaging "
    "metadata to read a version from. For a call that passed, which code ran is recorded "
    "in seal.json's `engine` hash"
)


def _engine_version() -> str:
    """Return installed `weaveprof` distribution version or `NO_VERSION`."""
    try:
        return metadata.version("weaveprof")
    except metadata.PackageNotFoundError:
        return NO_VERSION


def _seal_if_it_passed(artifacts: Path, source_dir: Path, code: ExitCode) -> None:
    """Seal passing artifacts after secret masking so hashes match final on-disk files."""
    if code != ExitCode.PASS:
        return
    try:
        why = seal.seal(artifacts, source_dir)
    except OSError as broken:
        why = f"{type(broken).__name__}: {broken}"
    if why is None:
        return
    summary_file = artifacts / SUMMARY
    if summary_file.exists():
        summary = json.loads(summary_file.read_text())
        summary.setdefault("notices", []).append(f"not sealed: {why}")
        summary_file.write_text(json.dumps(summary, indent=1))


def _keep_secrets_out(artifacts: Path, code: ExitCode) -> None:
    """Mask values of secret-looking env vars in retained artifacts without changing exit code."""
    changed = runner.mask(sorted(p for p in artifacts.rglob("*") if p.is_file()), os.environ)
    if not changed:
        return
    names = sorted({n for ns in changed.values() for n in ns})
    files = sorted(str(p.relative_to(artifacts)) for p in changed)
    removed = sorted(str(p.relative_to(artifacts)) for p in changed if not p.exists())
    what = (
        f"values of the tool's secret-like variables {names} turned up in what this call keeps "
        f"({', '.join(files)}): replaced by the names"
        + (f"; {', '.join(removed)} not kept (binary)" if removed else "")
        + ". The measurement is not affected"
    )
    problem = Problem(
        check=Check.ENVIRONMENT,
        what=what,
        measured={"names": names, "files": files, "removed": removed},
        action=Action.NONE,
        who="user",
    )
    feedback_file = artifacts / FEEDBACK
    problems: list[Problem] = [problem]
    then = (
        "Tell the user that the program (or wrap) printed the values of these variables; the "
        "copies kept here have them replaced. Nothing else needs to change for the measurement."
    )
    if feedback_file.exists():
        earlier = Feedback.model_validate_json(feedback_file.read_text())
        problems = [*earlier.problems, problem]
        then = f"{earlier.next} {then}"
    feedback = Feedback(code=code, problems=tuple(problems), next=then)
    feedback_file.write_text(feedback.model_dump_json(by_alias=True, indent=1, exclude_none=True))
    summary_file = artifacts / SUMMARY
    if summary_file.exists():
        summary = json.loads(summary_file.read_text())
        summary.setdefault("notices", []).append(what)
        summary_file.write_text(json.dumps(summary, indent=1))


_HW_DEVICES_ENV = "WEAVEPROF_HW_DEVICES"
_FIRST_ONLY_WHY = (
    "not collected: primary GPU only by default "
    "(set WEAVEPROF_HW_DEVICES=all to sample every GPU)"
)
_HARDWARE_NEXT = (
    "Hardware data was asked for and not collected: everything else is in the artifacts. "
    "Tell the user what is missing (see the problem); do not change the input for it."
)
# Extra problems that are not about the trace's launches fitting the traced calls.
_NON_LAUNCH_CHECKS = (Check.ENVIRONMENT, Check.HARDWARE, Check.POWER)
_CURVES_NEXT = (
    "Curves were asked for and are missing or unplaceable: the software timeline is in the "
    "artifacts, but the call did not pass. Tell the user what is missing (see the problems); "
    "fix the collector, its alignment or the power sensor, or call again with --hardware off "
    "for a software-only measurement."
)
# Recoverable collector export/read failures during hardware capture (not engine bugs).
_CAPTURE_READ_ERRORS = (subprocess.SubprocessError, OSError, sqlite3.Error, ValueError)
_LAUNCHES_NEXT = (
    "The profiled kernel's launches in the trace do not fit the traced calls; read the "
    "problems: fix probe.json's launch if asked, otherwise tell the user."
)


def _final_constants(
    counted: dict[str, checks.Process], probe: ProbeSpec, platform: Platform
) -> tuple[RecorderConstants, int]:
    """Compute final buffer constants and busiest warp count from the counting run."""
    most, segments, warps_per_cta, per_call = 0, 0, 0, 0
    for p in counted.values():
        buffer = records.split((p.directory / RECORDS).read_bytes(), 0, COUNT_SEGMENTS)
        if not any(buffer.grid):
            continue
        threads = math.prod(buffer.block)
        warps = math.ceil(threads / platform.warp_size)
        warps_per_cta = max(warps_per_cta, warps)
        segments = max(segments, math.prod(buffer.grid) * warps)
        most = max(most, int(buffer.count.max()))
        per_call = max(per_call, int(buffer.launches.max()))
    if not segments:
        raise Rejected(
            [
                Problem(
                    check=Check.RECORDS,
                    what="in the counting run no warp of the profiled launch opened its records",
                    measured={"processes": len(counted)},
                    where="probe.json:/kernel",
                    action=Action.NONE,
                    who="agent",
                )
            ],
            "Check that `call` launches the kernel probe.json names (and `entry`, if "
            "written, is in it), then call again.",
        )
    _, launch_problems = checks.launches_per_call({0: per_call}, 1, probe.launch)
    inputs = [p for p in launch_problems if p.check == Check.INPUT]
    if inputs:
        raise Rejected(inputs, "Write probe.json's launch, then call again.")
    need = math.ceil(most * HEADROOM) + 1
    log2 = max(3, math.ceil(math.log2(need)))
    return RecorderConstants(False, segments, probe.launch or 0, log2, warps_per_cta), most


def _binary_matches(file: Path, declared: str, copy: Path) -> bool:
    """Whether a scanned binary is the one run.json's `binary` names: a bare file name, a
    path inside the copy (or its run home), or an absolute path.

    Bareness is decided on the declaration as written, before any normalisation: `k.so`
    names that file anywhere in the copy, while `./k.so` names exactly the copy's own
    `k.so` and never `extra/k.so`. A declared path with separators is compared whole as a
    `Path`, so neither a directory whose tail spells the same words nor a `..` that climbs
    out of the copy can match.
    """
    bare = "/" not in declared and "\\" not in declared and os.path.basename(declared) == declared
    if bare:
        return file.name == declared
    want = Path(os.path.normpath(declared))
    if want.is_absolute():
        return file == want or file.resolve() == want.resolve()
    if ".." in want.parts:
        return False
    return any(
        file.is_relative_to(root) and file.relative_to(root) == want
        for root in (copy, _home(copy))
    )


def _declared_binary(
    instances: Sequence[Instance], declared: str, copy: Path, build: str
) -> list[Instance]:
    """Constrain the scanned binaries to run.json's `binary`; never silently ignore it."""
    kept = [i for i in instances if _binary_matches(i.file, declared, copy)]
    if kept:
        return kept
    raise Rejected(
        [
            Problem(
                check=Check.INPUT,
                what=f"run.json's binary {declared!r} matched none of the {len(instances)} "
                f"compiled binaries scanned in the {build} build",
                measured={
                    "binary": declared,
                    "build": build,
                    "scanned": sorted({str(i.file) for i in instances}),
                },
                where="run.json:/binary",
                action=Action.NONE,
                who="agent",
            )
        ],
        "Point run.json's `binary` at a file the build really produces (its file name, or a "
        "path inside the copy), then call again.",
    )


_TIMED_RUN_NAMES = ("run1-orig", "run3-inst", "run4-inst", "run5-orig")


def _with_kernel_times(
    runs,
    names,
    probe: ProbeSpec,
    run_names: Sequence[str] | None = None,
):
    """Attach traced kernel durations per process, or collect launch-count problems."""
    out, problems = [], []
    labels: Sequence[str | None] = (
        run_names
        if run_names is not None
        else (_TIMED_RUN_NAMES if len(runs) == len(_TIMED_RUN_NAMES) else (None,) * len(runs))
    )
    for (processes, data), name, run_name in zip(runs, names, labels, strict=True):
        if data is None:
            out.append((processes, data))
            continue
        hw_indices = _match_hardware_indices(processes, processes, data.hardware)
        pids = {gpu: int(p.result["pid"]) for gpu, p in processes.items()}
        # A PID two GPUs share is not a unique key: those entries are labelled by GPU.
        shared = {pid for pid in pids.values() if list(pids.values()).count(pid) > 1}
        keys = {gpu: (gpu if pid in shared else pid) for gpu, pid in pids.items()}
        attribution = _timed_device_attribution(processes, hw_indices, pids, data, name)
        durations = {}
        for gpu in processes:
            cands = attribution[gpu]
            if not cands:  # refused: this GPU may not read another GPU's launch evidence
                durations[keys[gpu]] = np.zeros(0, dtype=np.int64)
                continue
            ns = capture.process_durations(data, name, pids[gpu], device=cands[0])
            for device in cands[1:]:
                if len(ns):
                    break
                ns = capture.process_durations(data, name, pids[gpu], device=device)
            durations[keys[gpu]] = ns
        raw_diag = capture.launch_diagnostics(data, name, sorted(set(pids.values())))
        diag = {keys[gpu]: raw_diag[pid] for gpu, pid in pids.items() if pid in raw_diag}
        _, found = checks.launches_per_call(
            {key: len(d) for key, d in durations.items()},
            TIMED,
            probe.launch,
            diagnostics=diag,
            run_name=run_name,
        )
        problems += found
        if found:
            out.append((processes, data))
            continue
        launch = probe.launch or 0
        timed = {}
        for gpu, process in processes.items():
            key = keys[gpu]
            timed[gpu] = _replace(process, durations[key][launch :: len(durations[key]) // TIMED])
        out.append((timed, data))
    unique = list({(p.what, json.dumps(p.measured, sort_keys=True)): p for p in problems}.values())
    return out, unique


def _replace(process: checks.Process, kernel_ns) -> checks.Process:
    return checks.Process(process.directory, process.result, kernel_ns)


def _capture_failed(name: str, error: Exception) -> Rejected:
    """Convert a recoverable collector export/read failure into a user-facing Rejected."""
    measured: dict[str, Any] = {"error": type(error).__name__}
    detail = str(error)
    if isinstance(error, subprocess.CalledProcessError):
        measured["exit"] = error.returncode
        output = error.stderr or error.output
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        if isinstance(output, str) and output.strip():
            tail = output.strip().splitlines()[-10:]
            measured["stderr_tail"] = tail
            detail = f"{detail}: {tail[-1]}"
    what = f"{name}: reading the hardware collection failed ({type(error).__name__}: {detail})"
    problem = Problem(
        check=Check.ENVIRONMENT,
        what=what,
        measured=measured,
        action=Action.NONE,
        who="user",
    )
    return Rejected([problem], _HARDWARE_NEXT)


_CAPTURE_SYNC_TIMEOUT = re.compile(
    r"timed out\b.*(?:acquiring profiler (?:start|stop) lock|profiler (?:start|stop) barrier)",
    re.IGNORECASE,
)


def _capture_sync_timeout(errors: Sequence[str], log_tail: Sequence[str]) -> str | None:
    """Return the first profiler start/stop lock or barrier timeout line, if present."""
    for text in errors:
        if _CAPTURE_SYNC_TIMEOUT.search(text):
            return text.strip()
    for line in reversed(log_tail):
        if _CAPTURE_SYNC_TIMEOUT.search(line):
            return line.strip()
    return None


def _fallback_failure(first_run: str, first: Rejected, retry: Rejected) -> Rejected:
    """Preserve both the initial hardware-run failure and the software fallback failure."""
    first_summary = {
        "run": first_run,
        "summary": str(first),
        "problems": [
            {
                "check": p.check.value,
                "what": p.what,
                "measured": dict(p.measured),
                "action": p.action.value,
                "who": p.who,
            }
            for p in first.problems
        ],
    }
    combined: list[Problem] = []
    for idx, p in enumerate(retry.problems):
        what = (
            f"{p.what} (software fallback after {first_run} failed: {first})"
            if idx == 0
            else p.what
        )
        measured = dict(p.measured)
        if idx == 0:
            measured["first_failure"] = first_summary
        combined.append(
            Problem(
                check=p.check,
                what=what,
                measured=measured,
                where=p.where,
                action=p.action,
                who=p.who,
            )
        )
    then = f"{retry.next} Initial hardware run ({first_run}) also failed: {first}"
    return Rejected(combined, then)


def _run_failed(name: str, outcome, errors: Sequence[str], original: bool) -> Rejected:
    log_tail = _tail(outcome.log, 30)
    crashed = tuple(getattr(outcome, "crashed", ()) or ())
    signal_name = getattr(outcome, "signal_name", None)
    measured: dict[str, Any] = {"exit": outcome.exit_code, "log_tail": log_tail}
    if signal_name is not None:
        measured["signal_name"] = signal_name
    if crashed:
        measured["crashed"] = list(crashed)

    sync_timeout = (
        _capture_sync_timeout(errors, _tail(outcome.log, 200)) if outcome.started else None
    )
    if sync_timeout is not None:
        measured |= {
            "origin": "collector",
            "phase": "capture_start_timeout",
            "retryable": True,
        }
        problem = Problem(
            check=Check.ENVIRONMENT,
            what=f"{name}: collector profiler synchronization timed out: {sync_timeout[-300:]}",
            measured=measured,
            action=Action.NONE,
            who="user",
        )
        then = (
            "Tell the user collector profiler synchronization timed out during startup/stop "
            "(not a build failure); retrying or increasing WEAVEPROF_MARK_TIMEOUT_S (up to "
            "600s) may resolve slow multi-GPU collector initialization."
        )
        return Rejected([problem], then)

    if outcome.timed_out:
        what = f"{name} ran longer than run.json's timeout_s and was stopped"
    elif not outcome.started:
        what = f"{name}: the program never started (`wrap` ended first, exit {outcome.exit_code})"
    elif errors:
        what = f"{name}: the program reported an error: {errors[0][-300:]}"
    elif not outcome.processes:
        if crashed:
            stages = ", ".join(dict.fromkeys(str(c.get("stage", "unknown")) for c in crashed))
            sig_part = f" with {signal_name}" if signal_name else ""
            what = (
                f"{name}: process entered wp.run but terminated abnormally{sig_part} "
                f"at stage {stages} (exit {outcome.exit_code})"
            )
        elif signal_name is not None:
            what = (
                f"{name}: process terminated abnormally with {signal_name} before "
                f"completing wp.run (exit {outcome.exit_code})"
            )
        else:
            what = f"{name}: no process called wp.run (exit {outcome.exit_code})"
    elif crashed:
        stages = ", ".join(dict.fromkeys(str(c.get("stage", "unknown")) for c in crashed))
        sig_part = f" ({signal_name})" if signal_name else ""
        what = (
            f"{name} exited {outcome.exit_code}{sig_part}; "
            f"process terminated abnormally at stage {stages}"
        )
    elif signal_name is not None:
        what = f"{name} exited {outcome.exit_code} ({signal_name})"
    else:
        what = f"{name} exited {outcome.exit_code}"
    problem = Problem(
        check=Check.BUILD,
        what=what,
        measured=measured,
        where="run.json:/run" if original else None,
        action=Action.FIX_RUN if original else Action.NONE,
        who="agent" if original else "user",
    )
    then = (
        "Read the end of the run log; fix run.json or run_once.py, then call again."
        if original
        else "Tell the user the instrumented build fails to run while the original runs."
    )
    return Rejected([problem], then)


def _internal_result(error: BaseException, artifacts: Path | None, host: str) -> ProfileResult:
    return ProfileResult(
        code=ExitCode.INTERNAL,
        who=None,
        host=host,
        out=str(artifacts) if artifacts else None,
        failed=(),
        flagged=0,
        read=None,
        files=_files(artifacts) if artifacts else {},
        error=runner.mask_text(f"{type(error).__name__}: {error}", os.environ),
    )


def _unexpected(error: BaseException, artifacts: Path) -> Feedback:
    """Turn an unexpected exception into a code-3 Feedback without guessing blame."""
    problem = Problem(
        check=Check.ENVIRONMENT,
        what=(
            "an error no step expected reached the outermost step of the pipeline: "
            f"{type(error).__name__}: {error}"
        ),
        measured={"error": type(error).__name__, "out": str(artifacts)},
        action=Action.NONE,
        who="user",
    )
    return Feedback(
        code=ExitCode.INTERNAL,
        problems=(problem,),
        next=(
            "Tell the user what the error above says, and that the engine does not know "
            f"whose problem it is; what the call produced before it is in {artifacts}."
        ),
    )


def _stop(check: Check, what: str) -> Rejected:
    problem = Problem(check=check, what=what, action=Action.NONE, who="user")
    return Rejected([problem], "Tell the user; changing the input will not help.")


def _code(problems: Sequence[Problem]) -> ExitCode:
    return ExitCode.AGENT_CAN_FIX if all(p.who == "agent" for p in problems) else ExitCode.STOP


def _write_feedback(artifacts: Path | None, problems, next_: str) -> ExitCode:
    code = _code(problems)
    if artifacts is not None:
        feedback = Feedback(code=code, problems=tuple(problems), next=next_ or "Read the problems.")
        (artifacts / FEEDBACK).write_text(
            feedback.model_dump_json(by_alias=True, indent=1, exclude_none=True)
        )
    return code


def _somewhere_to_explain(input_dir: Path, out_dir: Path | None) -> Path | None:
    try:
        return _artifact_dir(input_dir, out_dir)
    except Exception:
        return None


def _result(
    code: ExitCode,
    host: str,
    artifacts: Path | None,
    failed: Sequence[Check],
    flagged: int = 0,
    notices: Sequence[str] = (),
) -> ProfileResult:
    feedback = artifacts is not None and (artifacts / FEEDBACK).exists()
    who = None
    if code != ExitCode.PASS:
        who = "agent" if code == ExitCode.AGENT_CAN_FIX else "user"
    if artifacts is None:
        read = None
    elif feedback and code != ExitCode.PASS:
        read = FEEDBACK
    else:
        read = SUMMARY
    return ProfileResult(
        code=code,
        who=who,
        host=host,
        out=str(artifacts) if artifacts is not None else None,
        failed=tuple(failed),
        flagged=flagged,
        read=read,
        files=_files(artifacts) if artifacts is not None else {},
        notices=tuple(notices),
    )


def _artifact_dir(input_dir: Path, out_dir: Path | None) -> Path:
    """Use an empty caller-provided `out_dir` as-is, or create a named subdirectory."""
    named = _name_of(input_dir)
    if out_dir is not None:
        out = Path(out_dir)
        if not out.exists():
            return runner.private_dir(out)
        if not any(out.iterdir()):
            return out
        return runner.private_dir(out / named)
    return runner.private_dir(paths.runs() / named)


def _name_of(input_dir: Path) -> str:
    try:
        kernel = str(json.loads((Path(input_dir) / probe_format.FILE_NAME).read_text())["kernel"])
    except (OSError, ValueError, KeyError, TypeError):
        kernel = "profile"
    kernel = "".join(c for c in kernel if c.isalnum() or c == "_")[:40] or "profile"
    stamp = datetime.now().strftime("%m%d-%H%M")
    suffix = hashlib.sha256(f"{time.time_ns()}{os.getpid()}".encode()).hexdigest()[:4]
    return f"{kernel}-{stamp}-{suffix}"


def _platform() -> Platform:
    """Detect the Platform matching this machine's hardware, or stop if none matches."""
    detection = detect_platform()
    if detection.platform is not None:
        return detection.platform
    raise _stop(Check.ENVIRONMENT, detection.why)


def _home(copy: Path) -> Path:
    return copy.parent / f"home-{copy.name}"


def _files(artifacts: Path) -> dict[str, int]:
    return {
        str(p.relative_to(artifacts)): p.stat().st_size
        for p in sorted(artifacts.rglob("*"))
        if p.is_file()
    }


def _read_log(log: Path) -> str | None:
    if not log.is_file():
        return None
    return log.read_text(encoding="utf-8", errors="replace")


def _tail(log: Path, lines: int) -> list[str]:
    if not log.exists():
        return []
    with log.open("rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 256 * 1024))
        text = f.read().decode("utf-8", errors="replace")
    return text.splitlines()[-lines:]


_PLAN_TMP_FALLBACKS: tuple[str, ...] = ("/tmp", "/var/tmp")


def _path_inside_any(candidate: Path, protected: Sequence[Path]) -> bool:
    for root in protected:
        if paths.is_inside(candidate, root):
            return True
    return False


def _safe_plan_temp_parent(source: Path, inputs: Path) -> Path:
    """Return a writable temp parent strictly outside `source` and `inputs` without probing them."""
    protected = (source, inputs)
    raw_candidates: list[str | os.PathLike[str]] = []
    if tempfile.tempdir:
        raw_candidates.append(tempfile.tempdir)
    for var in ("TMPDIR", "TEMP", "TMP"):
        val = os.environ.get(var)
        if val:
            raw_candidates.append(val)
    raw_candidates.extend(_PLAN_TMP_FALLBACKS)

    seen: set[Path] = set()
    for raw in raw_candidates:
        cand = Path(raw)
        try:
            if not cand.is_dir() or not os.access(cand, os.W_OK | os.X_OK):
                continue
            if _path_inside_any(cand, protected):
                continue
            resolved = cand.resolve(strict=True)
            if _path_inside_any(resolved, protected):
                continue
        except (OSError, RuntimeError):
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        return resolved

    raise Rejected(
        [
            Problem(
                check=Check.ENVIRONMENT,
                what=(
                    "no writable temporary directory exists outside source_dir and input_dir "
                    "for offline diff generation"
                ),
                where="TMPDIR",
                action=Action.NONE,
                who="user",
            )
        ],
        "Point TMPDIR at a writable directory outside source_dir and input_dir and try again.",
    )


def _alignment_omission_notice(gpu: str, alignment_error_pct: Any) -> str:
    """Format a non-contradictory hardware-omission notice at 3-decimal summary precision."""
    err = float(alignment_error_pct)
    if not math.isfinite(err):
        err_text = f"{err}%"
    elif err > 1.0:
        err_text = f"{err:.3f}%"
    else:
        err_text = ">1.000%"
    return (
        f"hardware curves omitted on GPU {gpu}: records window and kernel duration differ by "
        f"{err_text} (exceeds alignment tolerance)"
    )


def _is_skipped_first(block: Mapping[str, Any]) -> bool:
    """True when hardware metrics on this GPU were deliberately skipped by primary-only mode."""
    return bool(block.get("skipped_first") or block.get("_skipped_first"))


def _observed_mangled(data: CaptureData | None) -> tuple[str, ...]:
    """Unique non-empty mangled kernel names observed in `data.kernels`, in launch order."""
    if data is None or data.kernels is None or not len(data.kernels) or not data.mangled:
        return ()
    seen: list[str] = []
    seen_set: set[str] = set()
    names = data.kernels["name"]
    indices = names.tolist() if hasattr(names, "tolist") else names
    for raw_idx in indices:
        idx = int(raw_idx)
        if 0 <= idx < len(data.mangled):
            sym = data.mangled[idx]
            if sym and sym not in seen_set:
                seen_set.add(sym)
                seen.append(sym)
    return tuple(seen)


def _all_curves_empty(
    block: Mapping[str, Any], reference_columns: Collection[str] = ()
) -> bool:
    """True when `block['curves']` is present and every non-reference curve is None."""
    curves = block.get("curves")
    if not isinstance(curves, Mapping) or not curves:
        return False
    refs = set(reference_columns) | set(block.get("_reference_curves") or ())
    sampled = [v for k, v in curves.items() if k not in refs]
    return not sampled or all(v is None for v in sampled)


def _retryable_hardware_missing(
    hardware_rows: dict[str, tuple[Any, dict[str, Any]]],
) -> list[str]:
    """Reasons that warrant one lower-frequency retry (zero samples, all-NaN, or uncollected)."""
    return [
        b.get("why") or "hardware curves were not collected"
        for aligned, b in hardware_rows.values()
        if b.get("not_collected")
        or (aligned is None and b.get("samples_in_window") == 0)
        or _all_curves_empty(b)
    ]


def _hardware_env_failures(
    hardware_rows: dict[str, tuple[Any, dict[str, Any]]],
) -> list[str]:
    """Reasons hardware collection failed `Check.ENVIRONMENT` (excludes deliberate skips
    and alignment-only omissions)."""
    if not hardware_rows:
        return []
    reasons = [
        b.get("why") or "hardware curves were not collected"
        for aligned, b in hardware_rows.values()
        if b.get("not_collected")
        or b.get("_launch_missing")
        or (aligned is None and b.get("samples_in_window") == 0)
        or _all_curves_empty(b)
    ]
    if reasons:
        return reasons
    non_skipped = [
        (aligned, b) for aligned, b in hardware_rows.values() if not _is_skipped_first(b)
    ]
    if not non_skipped:
        return ["not collected: no target GPU collected hardware metrics"]
    return [
        b.get("why") or "hardware curves are not available"
        for aligned, b in non_skipped
        if aligned is None and b.get("alignment_error_pct") is None
    ]


def _expected_launches_per_call(timeline: Any) -> int | None:
    """Return positive per-call kernel launch count from `timeline.warps['launches']`, or None."""
    warps = getattr(timeline, "warps", None)
    if warps is None or not len(warps):
        return None
    names = getattr(getattr(warps, "dtype", None), "names", None) or ()
    if "launches" not in names:
        return None
    val = float(warps["launches"].max())
    if not math.isfinite(val):
        return None
    per_call = int(val)
    return per_call if per_call > 0 else None


def _timeline_span_ns(timeline: Timeline | None) -> int | None:
    """Return positive recorded kernel span in ns (`end.max - start.min`), or None if invalid.

    Rejects empty timelines, any non-finite timestamp, or any inverted warp (`end < start`).
    """
    if timeline is None or not len(timeline.warps):
        return None
    starts = timeline.warps["start"]
    ends = timeline.warps["end"]
    start_vals = starts.tolist() if hasattr(starts, "tolist") else starts
    end_vals = ends.tolist() if hasattr(ends, "tolist") else ends
    if len(start_vals) != len(end_vals):
        return None
    lo: float | None = None
    hi: float | None = None
    for raw_s, raw_e in zip(start_vals, end_vals, strict=True):
        s = float(raw_s)
        e = float(raw_e)
        if not (math.isfinite(s) and math.isfinite(e)) or e < s:
            return None
        lo = s if lo is None or s < lo else lo
        hi = e if hi is None or e > hi else hi
    if lo is None or hi is None:
        return None
    span = int(hi) - int(lo)
    return span if span > 0 else None


def _shortest_valid_gpu(
    candidates: Sequence[str],
    valid_spans: Mapping[str, int] | None,
) -> str | None:
    """Return candidate with the shortest valid positive span (ties broken by order), or None."""
    if valid_spans is None:
        return None
    measured = [
        (span, idx, g)
        for idx, g in enumerate(candidates)
        if (span := valid_spans.get(g)) is not None
    ]
    return min(measured)[2] if measured else None


def _choose_display_gpu(
    keys: Sequence[str],
    hardware_rows: dict[str, tuple[Any, dict]],
    timelines: Mapping[str, Timeline] | None = None,
    *,
    valid_spans: Mapping[str, int] | None = None,
) -> str:
    """Pick the GPU for overview.png.

    Priority:
    1. GPUs with aligned hardware curves (shortest valid positive span when `timelines` given).
    2. Otherwise, non-skipped target GPUs (`not _skipped_first`), preferring shortest valid span.
    3. Fallback when no valid positive span exists (or `timelines` is omitted): non-skipped failed
       target (`not_collected` / `_launch_missing`), else non-skipped target, else `keys[0]`.
    """
    spans = (
        valid_spans
        if valid_spans is not None
        else (
            {
                g: span
                for g in keys
                if (span := _timeline_span_ns(timelines.get(g))) is not None
            }
            if timelines is not None
            else None
        )
    )
    aligned = [g for g in keys if hardware_rows[g][0] is not None]
    if aligned:
        return _shortest_valid_gpu(aligned, spans) or aligned[0]

    targets = [g for g in keys if not _is_skipped_first(hardware_rows[g][1])]
    if targets:
        shortest = _shortest_valid_gpu(targets, spans)
        if shortest is not None:
            return shortest
        failed_targets = [
            g
            for g in targets
            if hardware_rows[g][1].get("not_collected")
            or hardware_rows[g][1].get("_launch_missing")
        ]
        return failed_targets[0] if failed_targets else targets[0]

    shortest_any = _shortest_valid_gpu(keys, spans)
    if shortest_any is not None:
        return shortest_any
    failed = [
        g
        for g in keys
        if hardware_rows[g][1].get("not_collected")
        or hardware_rows[g][1].get("_launch_missing")
    ]
    return failed[0] if failed else keys[0]


def _display_gpu_notice(
    gpu_order: Sequence[str],
    primary_gpu: str,
    hardware_rows: Mapping[str, tuple[Any, dict[str, Any]]],
    timelines: Mapping[str, Timeline],
    *,
    valid_spans: Mapping[str, int] | None = None,
) -> str | None:
    """Explain multi-GPU overview.png selection when non-default or skewed across GPUs."""
    if len(gpu_order) <= 1:
        return None
    spans = (
        valid_spans
        if valid_spans is not None
        else {
            g: span
            for g in gpu_order
            if (span := _timeline_span_ns(timelines.get(g))) is not None
        }
    )
    min_span = min(spans.values()) if spans else None
    max_span = max(spans.values()) if spans else None
    has_skew = (
        len(spans) >= 2
        and min_span is not None
        and max_span is not None
        and max_span * 10 > min_span * 11
    )
    non_default = primary_gpu != gpu_order[0]
    if not (non_default or has_skew):
        return None

    if primary_gpu in spans and len(spans) >= 2 and min_span is not None and max_span is not None:
        shown_span = spans[primary_gpu]
        scope = (
            f"{len(gpu_order)} GPUs"
            if len(spans) == len(gpu_order)
            else f"{len(spans)}/{len(gpu_order)} GPUs"
        )
        if shown_span == min_span:
            detail = f"shortest recorded kernel window {min_span / 1000:.1f} us"
        else:
            detail = f"recorded kernel window {shown_span / 1000:.1f} us"
        return (
            f"overview.png shows GPU {primary_gpu} ({detail} among {scope}; "
            f"range {min_span / 1000:.1f}..{max_span / 1000:.1f} us)"
        )

    has_hw = hardware_rows[primary_gpu][0] is not None
    if primary_gpu not in spans and has_skew and min_span is not None and max_span is not None:
        pick_note = (
            "aligned hardware, no valid timeline span" if has_hw else "no valid timeline span"
        )
        range_note = (
            f"valid spans vary >10% across {len(spans)}/{len(gpu_order)} GPUs; "
            f"range {min_span / 1000:.1f}..{max_span / 1000:.1f} us"
        )
        prefix = (
            f"overview.png shows GPU {primary_gpu} instead of GPU {gpu_order[0]}"
            if non_default
            else f"overview.png shows GPU {primary_gpu}"
        )
        return f"{prefix} ({pick_note}; {range_note})"

    has_tl = primary_gpu in spans
    if has_hw and has_tl:
        why_pick = (
            f"GPU {primary_gpu} has aligned hardware and valid timeline "
            f"({spans[primary_gpu] / 1000:.1f} us)"
        )
    elif has_hw:
        why_pick = f"GPU {primary_gpu} has aligned hardware"
    elif has_tl:
        why_pick = (
            f"GPU {primary_gpu} has a valid timeline "
            f"({spans[primary_gpu] / 1000:.1f} us)"
        )
    else:
        why_pick = f"GPU {primary_gpu} is the selected target GPU"
    return f"overview.png shows GPU {primary_gpu} instead of GPU {gpu_order[0]} ({why_pick})"


def _hw_devices_first(spec: RunSpec) -> bool:
    """True unless `WEAVEPROF_HW_DEVICES` explicitly requests `"all"`."""
    raw = spec.env.get(_HW_DEVICES_ENV)
    if raw is None:
        raw = os.environ.get(_HW_DEVICES_ENV)
    return (raw or "").strip().lower() != "all"


def _norm_uuid(value: Any) -> str:
    return str(value or "").strip().lower().removeprefix("gpu-").replace("-", "")


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _read_regular_bytes(path: Path) -> bytes:
    """Read a regular non-symlink file without following a final symlink."""
    if path.is_symlink():
        raise ValueError(f"{path} must be a regular file, not a symlink")
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"{path} is not a regular file")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _rejected_report(err_msg: str, kernel_name: str | None = None) -> dict[str, Any]:
    return {
        "schema": diagnose.SCHEMA,
        "status": "rejected_unsealed",
        "evidence_confidence": "software_only",
        "kernel": kernel_name,
        "observed_metrics": {},
        "candidates": [],
        "missing_signals": ["verified_seal"],
        "notes": [err_msg],
    }


def _verify_seal_for_diagnose(
    out_dir: Path, *, source_dir: Path | None
) -> tuple[str | None, str | None]:
    """Verify `out_dir`'s seal once and return `(authenticated_summary_sha256, error)`."""
    try:
        vr = seal.verify(out_dir, source_dir)
    except Rejected as refused:
        why = "; ".join(p.what for p in refused.problems) or "seal could not be verified"
        return None, f"seal verification failed: {why}"
    for label, st in (
        ("produced", vr.produced), ("required", vr.required), ("HMAC", vr.signature)
    ):
        if st != Status.OK:
            return None, f"seal {label} status={st.value}: {vr.why or 'check did not pass'}"
    if source_dir is not None and vr.supplied != Status.OK:
        return None, (
            f"seal supplied sources status={vr.supplied.value}: {vr.why or 'sources changed'}"
        )
    if vr.summary_sha256 is None:
        return None, "seal verification did not yield an authenticated summary.json digest"
    return vr.summary_sha256, None


def diagnose_dir(
    out_dir: Path, *, source_dir: Path | None = None, require_seal: bool = True
) -> dict[str, Any]:
    """Verify `out_dir`'s seal (by default) and diagnose its exact `summary.json` read-only."""
    out_path = Path(out_dir)
    sp = out_path / SUMMARY
    expected_digest: str | None = None
    seal_note: str | None = None
    if require_seal:
        expected_digest, err_msg = _verify_seal_for_diagnose(out_path, source_dir=source_dir)
        if err_msg is not None:
            return _rejected_report(err_msg)
    else:
        seal_note = "seal verification bypassed by caller (require_seal=False)"

    try:
        raw = _read_regular_bytes(sp)
    except (OSError, ValueError) as err:
        if require_seal:
            return _rejected_report(f"sealed summary.json unreadable: {err}")
        raise

    if require_seal:
        digest_err = diagnose.check_summary_digest(expected_digest, raw)
        if digest_err is not None:
            return _rejected_report(digest_err)

    try:
        summary = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(f"{sp} is not valid JSON: {err}") from err
    if not isinstance(summary, dict):
        raise ValueError(f"{sp} does not hold a JSON object")

    probe = None
    pp = out_path / INPUT / "probe.json"
    if pp.is_file() and not pp.is_symlink():
        try:
            loaded = json.loads(_read_regular_bytes(pp).decode("utf-8"))
            probe = loaded if isinstance(loaded, dict) else None
        except (OSError, ValueError):
            probe = None

    report = diagnose.diagnose(summary, probe)
    if seal_note is not None:
        report["notes"].append(seal_note)
    return report
