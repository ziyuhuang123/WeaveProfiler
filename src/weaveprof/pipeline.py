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
    run 6  final, records kept after call 4 (with hardware counters if requested)

When the collector trace is available, runs 1, 3, 4, and 5 are traced over their
timed calls for kernel-basis overhead, and run 6 over call 4 for per-GPU kernel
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
import subprocess
import tempfile
import time
import traceback
from collections.abc import Mapping, Sequence
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from weaveprof import capture, checks, decode, inject, runner, seal
from weaveprof.export import Selection, figure, select, trace
from weaveprof.formats import paths, records
from weaveprof.formats import probe as probe_format
from weaveprof.formats import run as run_format
from weaveprof.formats.artifacts import (
    DIFF,
    FEEDBACK,
    FIGURE,
    INPUT,
    LOGS,
    RECORDS,
    SUMMARY,
    TRACE,
    records_name,
)
from weaveprof.formats.feedback import Feedback, Problem, Rejected, read_input, read_json
from weaveprof.formats.probe import ProbeSpec
from weaveprof.formats.result import ProfileResult
from weaveprof.formats.run import RunSpec
from weaveprof.formats.vocab import Action, Check, ExitCode, HardwareMode
from weaveprof.frontends import get as frontend_of
from weaveprof.frontends.base import InjectionPlan, Mark, ProbeSite, RecorderConstants, SiteKind
from weaveprof.model import CaptureData, RunPlan, Timeline
from weaveprof.platforms import detect as detect_platform
from weaveprof.platforms import vendor_of
from weaveprof.platforms.base import Platform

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
# Per-machine lock file name; machine name is included when home is shared across hosts.
LOCK_NAME = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")
ANY_MACHINE = "any-machine"
NO_BUILD_CACHE_ENV = "WEAVEPROF_NO_BUILD_CACHE"
ORIG_BUILD_CACHE_MAX = 4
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
    artifacts = work = None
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
    timeline = decode.read_timeline(records_file, constants, plan)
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
        self.collector_program: dict[str, str | None] | None = None
        self.hardware_measured: dict[str, Any] = {}
        self.figure_meta: dict[str, Any] = {}
        self.orig_build_cached = False

    def run(self) -> ExitCode:
        spec = run_format.load(self.inputs)
        probe = probe_format.load(self.inputs, self.source)
        shutil.copytree(self.inputs, self.artifacts / INPUT, dirs_exist_ok=True)
        platform = _platform()
        traced, why = capture.available(platform, HardwareMode.OFF)
        if not traced:
            self.notices.append(f"no collector trace ({why}): overhead on the call basis")
        hardware_why = None
        if self.hardware != HardwareMode.OFF:
            ok, why_not = capture.available(platform, self.hardware)
            hardware_why = None if ok else f"not collected: {why_not}"
        plan = inject.plan(probe, self.source)
        frontend = frontend_of(plan.frontend)
        vendor = vendor_of(platform)
        orig = runner.make_copy(self.source, self.inputs, self.work, "orig")
        inst = runner.make_copy(self.source, self.inputs, self.work, "inst")
        if spec.build and not _build_cache_disabled(spec):
            cache_key = _orig_build_cache_key(orig, self.inputs, spec, platform, vendor)
            if _restore_orig_build_cache(
                cache_key, orig, _home(orig), self.work / "build-orig.log"
            ):
                self.orig_build_cached = True
                self._keep(self.work / "build-orig.log", "build-orig.log")
            else:
                if not orig.exists():
                    orig = runner.make_copy(self.source, self.inputs, self.work, "orig")
                self._build(orig, spec, "orig", original=True)
                _store_orig_build_cache(
                    cache_key,
                    orig,
                    _home(orig),
                    self.work / "build-orig.log",
                    max_entries=ORIG_BUILD_CACHE_MAX,
                )
        else:
            self._build(orig, spec, "orig", original=True)
        counting = RecorderConstants(True, COUNT_SEGMENTS, probe.launch or 0, 0, 1)
        inject.write(plan, inst, counting)
        self._build(inst, spec, "inst-counting", original=False)

        timed = RunPlan(
            calls=WARMUP + TIMED,
            save_outputs=SAVED,
            mark_calls=(WARMUP + 1, WARMUP + TIMED) if traced else None,
        )
        run1 = self._run(orig, spec, timed, "run1-orig", platform, traced, original=True)
        count_plan = RunPlan(
            calls=COUNT_CALLS,
            record_call=COUNT_CALLS,
            buffer_bytes=records.buffer_bytes(0, COUNT_SEGMENTS),
        )
        run2 = self._run(inst, spec, count_plan, "run2-count", platform, False, original=False)
        final, self.busiest_warp_records = _final_constants(run2[0], probe, platform)
        inject.write(plan, inst, final)
        (self.artifacts / DIFF).write_text(inject.diff(self.source, inst, plan))
        self._build(inst, spec, "inst-final", original=False)

        size = records.buffer_bytes(final.segment_log2, final.n_segments)
        inst_timed = RunPlan(
            calls=WARMUP + TIMED,
            save_outputs=SAVED,
            mark_calls=timed.mark_calls,
            buffer_bytes=size,
        )
        run3 = self._run(inst, spec, inst_timed, "run3-inst", platform, traced, original=False)
        inst_timed = RunPlan(calls=WARMUP + TIMED, mark_calls=timed.mark_calls, buffer_bytes=size)
        run4 = self._run(inst, spec, inst_timed, "run4-inst", platform, traced, original=False)
        run5 = self._run(orig, spec, timed, "run5-orig", platform, traced, original=True)
        record = RunPlan(
            calls=RECORD_CALL,
            record_call=RECORD_CALL,
            mark_calls=(max(1, RECORD_CALL - 1), RECORD_CALL) if traced else None,
            buffer_bytes=size,
        )
        if record.mark_calls is not None:
            marked_calls = record.mark_calls[1] - record.mark_calls[0] + 1
            recorded_offset = (
                record.record_call - record.mark_calls[0]
                if record.record_call is not None
                else None
            )
        else:
            marked_calls, recorded_offset = 1, None
        mode = self.hardware if hardware_why is None else HardwareMode.OFF
        try:
            run6 = self._run(
                inst, spec, record, "run6-record", platform, traced, original=False, mode=mode
            )
        except Rejected as failed:
            if mode == HardwareMode.OFF:
                raise
            hardware_why = f"not collected: run 6 with the hardware counters failed: {failed}"
            self.hardware_measured = {k: v for p in failed.problems for k, v in p.measured.items()}
            try:
                run6 = self._run(
                    inst, spec, record, "run6-record-again", platform, traced, original=False
                )
            except Rejected as retry_failed:
                raise _fallback_failure("run6-record", failed, retry_failed) from retry_failed

        found = [
            vendor.read_binaries(frontend.find_binaries(copy, _home(copy), probe.kernel))
            for copy in (orig, inst)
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
        timelines = {
            gpu: decode.read_timeline(p.directory / RECORDS, final, plan)
            for gpu, p in run6[0].items()
        }
        hardware_rows = self._hardware(
            run6,
            kernel[1].name,
            timelines,
            probe,
            hardware_why,
            first_only=first_only,
            marked_calls=marked_calls,
            recorded_offset=recorded_offset,
        )
        retry_missing = _retryable_hardware_missing(hardware_rows)
        hw_data = run6[1].hardware if run6[1] is not None else None
        prev_hz = hw_data.frequency_hz if hw_data is not None else None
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
                f"retried once at {fallback_hz} Hz"
            )
            try:
                run6 = self._run(
                    inst,
                    spec,
                    record,
                    "run6-record-lowfreq",
                    platform,
                    traced,
                    original=False,
                    mode=mode,
                    freq_override_hz=fallback_hz,
                )
            except Rejected as failed:
                hardware_why = f"not collected: run 6 with the hardware counters failed: {failed}"
                self.hardware_measured = {
                    k: v for p in failed.problems for k, v in p.measured.items()
                }
                try:
                    run6 = self._run(
                        inst, spec, record, "run6-record-again", platform, traced, original=False
                    )
                except Rejected as retry_failed:
                    raise _fallback_failure(
                        "run6-record-lowfreq", failed, retry_failed
                    ) from retry_failed
            timelines = {
                gpu: decode.read_timeline(p.directory / RECORDS, final, plan)
                for gpu, p in run6[0].items()
            }
            hardware_rows = self._hardware(
                run6,
                kernel[1].name,
                timelines,
                probe,
                hardware_why,
                first_only=first_only,
                marked_calls=marked_calls,
                recorded_offset=recorded_offset,
            )
        missing = _hardware_env_failures(hardware_rows, first_only=first_only)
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
        results = [check(evidence) for check in checks.CHECKS]
        problems = [p for r in results if not r.passed for p in r.problems] + extra
        self.failed = tuple(
            dict.fromkeys([r.check for r in results if not r.passed] + [p.check for p in extra])
        )

        # Register-spill flags mark instrumentation effects without blocking exit status.
        flags = checks.stack_flags(evidence)
        self.flagged = len(flags)
        gpu_order = sorted(timelines, key=int)
        if self.hardware != HardwareMode.OFF:
            for gpu in gpu_order:
                aligned, block = hardware_rows[gpu]
                if (
                    aligned is None
                    and block.get("alignment_error_pct") is not None
                    and not block.get("not_collected")
                    and not _is_skipped_first(block)
                    and not block.get("_launch_missing")
                ):
                    self.notices.append(
                        _alignment_omission_notice(gpu, block["alignment_error_pct"])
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
        draw_order = [primary_gpu, *(g for g in gpu_order if g != primary_gpu)]
        draw_timelines = [timelines[g] for g in draw_order]
        trace_timelines = [timelines[g] for g in gpu_order]
        shown = select(draw_timelines, Selection(None, None))
        arch = (kernel[1].arch or None) or (platform.archs[0] if platform.archs else None)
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
        )
        if no_picture is not None:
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
        )
        (self.artifacts / SUMMARY).write_text(json.dumps(summary, indent=1))
        if problems:
            nexts = [r.next for r in results if not r.passed and r.next]
            if any(p.check != Check.ENVIRONMENT for p in extra):
                nexts.append(_LAUNCHES_NEXT)
            if any(p.check == Check.ENVIRONMENT for p in extra):
                nexts.append(_HARDWARE_NEXT)
            if no_picture is not None:
                nexts.append(FIGURE_NEXT)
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
    ) -> Problem | None:
        """Render overview.png, or log the full traceback and return a user-facing Problem."""
        keys = sorted(hardware_rows, key=int)
        chosen = (
            chosen_gpu
            if chosen_gpu is not None and chosen_gpu in hardware_rows
            else _choose_display_gpu(keys, hardware_rows)
        )
        hw_obj = capture_data.hardware if capture_data is not None else None
        hw_freq_hz = hw_obj.frequency_hz if hw_obj is not None else None
        resolved_arch = (
            arch if arch is not None else (platform.archs[0] if platform.archs else None)
        )
        self.figure_meta = {}
        try:
            meta = figure.write(
                timelines,
                probe,
                capture_data,
                shown,
                self.artifacts / FIGURE,
                sm_count=platform.compute_units,
                hardware=hardware_rows[chosen][0],
                hardware_why=hardware_rows[chosen][1].get("why"),
                flags=flags,
                curves=platform.curves,
                device_name=platform.name,
                arch=resolved_arch,
                hw_freq_hz=hw_freq_hz,
                n_gpus=len(timelines),
            )
            if isinstance(meta, Mapping):
                self.figure_meta = dict(meta)
        except Exception as error:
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

    # -- steps ---------------------------------------------------------------

    def _build(self, copy: Path, spec: RunSpec, name: str, original: bool) -> None:
        log = self.work / f"build-{name}.log"
        try:
            status = runner.build(copy, spec, log)
        except runner.BuildTimeoutError as error:
            self._keep(log, f"build-{name}.log")
            tail = _tail(log, 30)
            raise Rejected(
                [
                    Problem(
                        check=Check.BUILD,
                        what=(
                            f"the {'original' if original else 'instrumented'} build ({name}) "
                            f"timed out after {error.timeout_s}s and was stopped"
                        ),
                        measured={
                            "timed_out": True,
                            "timeout_s": error.timeout_s,
                            "command": error.command,
                            "log_tail": tail,
                        },
                        where="run.json:/build_timeout_s" if original else "injected.diff",
                        action=Action.FIX_BUILD if original else Action.NONE,
                        who="agent" if original else "user",
                    )
                ],
                (
                    "Read the build log for a hung command or increase run.json's "
                    "build_timeout_s; then call again."
                    if original
                    else "Tell the user the instrumented build timed out while the original built."
                ),
            ) from error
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
            prefix = capture.command_prefix(platform, HardwareMode.OFF, True, out_dir)
        else:
            prefix = []
        raw_dir = out_dir / capture.RAW_DIR
        sudo_cleanup = mode == HardwareMode.SUDO
        entered_read = False
        try:
            outcome = runner.run(copy, spec, plan, prefix, {}, out_dir)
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

        indices: dict[str, int | None] = {}
        for gpu in timelines:
            result = processes[gpu].result
            uuid = _norm_uuid((result.get("device") or {}).get("uuid"))
            index = next(
                (i for i, u in hw.uuids.items() if uuid and _norm_uuid(u).endswith(uuid)),
                None,
            )
            if (
                index is None
                and len(timelines) == 1
                and len(hw.samples) == 1
                and (not uuid or not any(_norm_uuid(u) for u in hw.uuids.values()))
            ):
                index = next(iter(hw.samples))
            indices[gpu] = index
        matched: dict[str, tuple[Any, dict[str, Any]]] = {}
        for gpu, timeline in timelines.items():
            index = indices[gpu]
            if index not in hw.samples:
                continue
            result = processes[gpu].result
            windows = capture.profiled_windows(data, mangled, int(result["pid"]))
            launch = probe.launch or 0
            if marked_calls <= 1:
                window = windows[launch] if 0 <= launch < len(windows) else None
            else:
                offset = (marked_calls - 1) if recorded_offset is None else recorded_offset
                expected_per_call = _expected_launches_per_call(timeline)
                if expected_per_call is not None:
                    if (
                        len(windows) == marked_calls * expected_per_call
                        and 0 <= launch < expected_per_call
                        and 0 <= offset < marked_calls
                    ):
                        window = windows[offset * expected_per_call + launch]
                    else:
                        window = None
                elif len(windows) >= marked_calls and len(windows) % marked_calls == 0:
                    per_call = len(windows) // marked_calls
                    if 0 <= launch < per_call and 0 <= offset < marked_calls:
                        window = windows[offset * per_call + launch]
                    else:
                        window = None
                else:
                    window = None
            aligned, block = decode.align_hardware(timeline, window, hw.samples[index], hw.source)
            if window is None and aligned is None:
                block = block | {"_launch_missing": True}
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
                hardware=[hardware_rows[gpu][0] for gpu in sorted(hardware_rows, key=int)],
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
            row = {
                "gpu": int(gpu),
                **decode.summarize(timelines[gpu], plan, probe, trace_data, aligned, flags=flags),
            }
            process = run6_processes.get(gpu)
            row["device"] = process.result.get("device") if process else None
            row["hardware"] = {
                k: v for k, v in block.items() if k != "not_collected" and not k.startswith("_")
            }
            per_gpu.append(row)
        check_part = {r.check.value: r.summary for r in results}
        for p in (p for p in extra if p.check != Check.ENVIRONMENT):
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
            "checks": check_part,
            "flags": list(flags),
            "not_done": list(NOT_DONE),
            "notices": self.notices,
            "inputs": {
                "probe_sha256": _sha256(self.inputs / probe_format.FILE_NAME),
                "run_sha256": _sha256(self.inputs / run_format.FILE_NAME),
                "sources": dict(probe.sources),
            },
            "shown_in_figure": shown_in_figure,
            "orig_build_cached": self.orig_build_cached,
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
        pids = {int(p.result["pid"]): gpu for gpu, p in processes.items()}
        durations = capture.profiled_launches(data, name, list(pids))
        diag = capture.launch_diagnostics(data, name, list(pids))
        _, found = checks.launches_per_call(
            {pid: len(d) for pid, d in durations.items()},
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
        per_call = {pid: len(d) // TIMED for pid, d in durations.items()}
        timed = {
            gpu: _replace(processes[gpu], durations[pid][launch :: per_call[pid]])
            for pid, gpu in pids.items()
        }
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
        f"{err_text} (exceeds 1% alignment limit)"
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


def _retryable_hardware_missing(
    hardware_rows: dict[str, tuple[Any, dict[str, Any]]],
) -> list[str]:
    """Reasons that warrant one lower-frequency retry (zero samples or uncollected metrics)."""
    return [b["why"] for _, b in hardware_rows.values() if b.get("not_collected")]


def _hardware_env_failures(
    hardware_rows: dict[str, tuple[Any, dict[str, Any]]],
    *,
    first_only: bool,
) -> list[str]:
    """Reasons hardware collection failed `Check.ENVIRONMENT` (excludes deliberate skips)."""
    reasons = [
        b.get("why") or "hardware curves were not collected"
        for _, b in hardware_rows.values()
        if b.get("not_collected") or b.get("_launch_missing")
    ]
    if (
        not reasons
        and first_only
        and not any(aligned is not None for aligned, _ in hardware_rows.values())
    ):
        reasons = [
            b.get("why") or "hardware curves are not available"
            for aligned, b in hardware_rows.values()
            if aligned is None and not _is_skipped_first(b)
        ]
    return reasons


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


def _build_cache_disabled(spec: RunSpec) -> bool:
    """True when `WEAVEPROF_NO_BUILD_CACHE` disables original-build caching."""
    for raw in (spec.env.get(NO_BUILD_CACHE_ENV), os.environ.get(NO_BUILD_CACHE_ENV)):
        if raw is not None and raw.strip().lower() in ("1", "true", "yes", "on"):
            return True
    return False


def _hash_tree(root: Path, *, exclude_top: frozenset[str] = frozenset()) -> str:
    """Deterministic SHA-256 over all files, symlinks, and directories under `root`."""
    digest = hashlib.sha256()
    if not root.is_dir():
        return digest.hexdigest()
    entries = sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix())
    for path in entries:
        rel_parts = path.relative_to(root).parts
        if rel_parts and rel_parts[0] in exclude_top:
            continue
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            digest.update(b"L\0" + rel.encode("utf-8") + b"\0")
            digest.update(os.readlink(path).encode("utf-8", errors="surrogateescape") + b"\0")
        elif path.is_dir():
            digest.update(b"D\0" + rel.encode("utf-8") + b"\0")
        elif path.is_file():
            mode = oct(path.lstat().st_mode & 0o777).encode("ascii")
            digest.update(b"F\0" + rel.encode("utf-8") + b"\0" + mode + b"\0")
            with path.open("rb") as handle:
                while chunk := handle.read(1 << 20):
                    digest.update(chunk)
            digest.update(b"\0")
    return digest.hexdigest()


def _compiler_fingerprint(vendor: Any) -> list[dict[str, str | None]]:
    """Collect compiler path/version entries from `vendor.tools()` generically."""
    tools_fn = getattr(vendor, "tools", None)
    if not callable(tools_fn):
        return []
    try:
        items = tools_fn()
    except Exception:  # noqa: BLE001
        return []
    found = [
        {
            "role": str(t.role),
            "name": str(t.name),
            "path": t.path,
            "version": t.version,
        }
        for t in items
        if getattr(t, "role", None) in ("compiler", "c_compiler")
    ]
    found.sort(key=lambda row: (row["role"] or "", row["name"] or ""))
    return found


def _orig_build_cache_key(
    orig_copy: Path,
    input_dir: Path,
    spec: RunSpec,
    platform: Platform,
    vendor: Any,
) -> str:
    """Compute cache key for an uninstrumented (`orig`) build tree."""
    payload = {
        "schema": 1,
        "copy_tree_sha256": _hash_tree(orig_copy),
        "input_extras_sha256": _hash_tree(
            input_dir,
            exclude_top=frozenset({probe_format.FILE_NAME, run_format.FILE_NAME}),
        ),
        "build": list(spec.build),
        "env": runner.build_env_fingerprint(spec),
        "platform_name": platform.name,
        "platform_archs": list(platform.archs),
        "compilers": _compiler_fingerprint(vendor),
        "engine_version": _engine_version(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _restore_orig_build_cache(key: str, orig: Path, home_orig: Path, log_path: Path) -> bool:
    """Restore cached `orig` (and `home-orig`) into `self.work`, returning True on cache hit."""
    entry = paths.orig_build_cache() / key
    if entry.is_symlink() or not entry.is_dir():
        return False
    cached_orig = entry / "orig"
    if cached_orig.is_symlink() or not cached_orig.is_dir():
        return False
    staging_orig = orig.parent / f".restore-orig-{os.getpid()}-{time.time_ns()}"
    staging_home = orig.parent / f".restore-home-{os.getpid()}-{time.time_ns()}"
    try:
        shutil.copytree(cached_orig, staging_orig, symlinks=True)
        cached_home = entry / "home-orig"
        has_home = cached_home.is_dir() and not cached_home.is_symlink()
        if has_home:
            shutil.copytree(cached_home, staging_home, symlinks=True)
        if orig.exists():
            shutil.rmtree(orig)
        os.replace(staging_orig, orig)
        if has_home:
            if home_orig.exists():
                shutil.rmtree(home_orig)
            os.replace(staging_home, home_orig)
            runner.private_dir(home_orig)
            runner.private_dir(home_orig / "tmp")
        cached_log = entry / "build-orig.log"
        if cached_log.is_file() and not cached_log.is_symlink():
            shutil.copy2(cached_log, log_path)
        os.utime(entry, None)
        return True
    except OSError:
        shutil.rmtree(staging_orig, ignore_errors=True)
        shutil.rmtree(staging_home, ignore_errors=True)
        return False


def _store_orig_build_cache(
    key: str,
    orig: Path,
    home_orig: Path,
    log_path: Path,
    *,
    max_entries: int = ORIG_BUILD_CACHE_MAX,
) -> None:
    """Atomically store a built `orig` tree under `0o700` cache dir and enforce LRU limit."""
    staging: Path | None = None
    try:
        cache_root = paths.orig_build_cache()
        runner.private_dir(cache_root.parent)
        runner.private_dir(cache_root)
        target = cache_root / key
        staging = runner.private_dir(
            cache_root / f".tmp-{key[:12]}-{os.getpid()}-{time.time_ns()}"
        )
        shutil.copytree(orig, staging / "orig", symlinks=True)
        if home_orig.is_dir() and not home_orig.is_symlink():
            shutil.copytree(home_orig, staging / "home-orig", symlinks=True)
        if log_path.is_file() and not log_path.is_symlink():
            shutil.copy2(log_path, staging / "build-orig.log")
        staging.chmod(0o700)
        if target.exists() or target.is_symlink():
            shutil.rmtree(staging, ignore_errors=True)
            staging = None
            if target.is_dir() and not target.is_symlink():
                os.utime(target, None)
        else:
            os.replace(staging, target)
            staging = None
            os.utime(target, None)
        _prune_orig_build_cache(cache_root, max_entries)
    except OSError:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def _prune_orig_build_cache(cache_root: Path, max_entries: int) -> None:
    """Keep only the `max_entries` most-recently-used cache entries under `cache_root`."""
    if max_entries < 0 or not cache_root.is_dir():
        return
    entries = [
        p
        for p in cache_root.iterdir()
        if not p.name.startswith(".") and p.is_dir() and not p.is_symlink()
    ]
    if len(entries) <= max_entries:
        return
    entries.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    for stale in entries[max_entries:]:
        shutil.rmtree(stale, ignore_errors=True)
