"""Access: the `weaveprof` command-line interface.

Responsible for: parsing arguments, delegating each command to its underlying
function, printing the result, and returning the exit status.
Not responsible for: business logic or environment preparation.

Exit statuses 0..3 match `ExitCode` (0 pass, 1 agent-fixable, 2 stop/user,
3 internal error). Argument parse errors exit with 64 (`USAGE_ERROR`).
"""

import argparse
import errno
import json
import os
import sys
import traceback
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import NoReturn

from weaveprof.engine import doctor, pipeline, seal
from weaveprof.engine.export import Selection
from weaveprof.engine.formats import paths
from weaveprof.engine.formats.feedback import Feedback, Rejected
from weaveprof.engine.formats.vocab import ExitCode, HardwareMode
from weaveprof.integrations import hosts, install


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the `weaveprof` command; returns the exit status."""
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except Exception as error:
        traceback.print_exc()
        print(f"weaveprof: internal error: {type(error).__name__}: {error}", file=sys.stderr)
        return ExitCode.INTERNAL


MATCHES = (
    "{out_dir} matches its seal: nothing inside it has changed, and neither have the "
    "source files it names, since that seal was written. That is what can be said - not "
    "that a measurement produced these bytes."
)

# Exit status for CLI parse errors, kept distinct from ExitCode 0..3.
USAGE_ERROR = 64


def _version() -> str:
    """Installed distribution version, or an explicit message when run off PYTHONPATH."""
    try:
        return version("weaveprof")
    except PackageNotFoundError:
        return "unknown: the engine is on PYTHONPATH here, not installed"


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(USAGE_ERROR, f"{self.prog}: error: {message}\n")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="weaveprof", description="In-kernel timelines for GPU kernels.")
    parser.add_argument("--version", action="version", version=_version())
    commands = parser.add_subparsers(metavar="command", required=True)

    cmd = commands.add_parser("profile", help="profile one kernel; the last output line is JSON")
    cmd.add_argument("source_dir", type=Path, help="the kernel's source; read and copied only")
    cmd.add_argument("input_dir", type=Path, help="run.json, probe.json and what they need")
    cmd.add_argument("--hardware", required=True, choices=[m.value for m in HardwareMode])
    cmd.add_argument("--out", type=Path, help="artifact directory")
    cmd.set_defaults(run=_profile)

    cmd = commands.add_parser(
        "plan",
        help="validate probe/run inputs and compute AST probe sites offline",
    )
    cmd.add_argument("source_dir", type=Path, help="the kernel's source; read only")
    cmd.add_argument(
        "input_dir",
        type=Path,
        help="directory holding probe.json (and optional run.json)",
    )
    cmd.add_argument(
        "--diff",
        action="store_true",
        help="include unified diff of instrumented source in the JSON output",
    )
    cmd.set_defaults(run=_plan)

    cmd = commands.add_parser(
        "inspect",
        help="extract an offline loop/branch skeleton and pre-verified probe candidates",
    )
    cmd.add_argument("source_dir", type=Path, help="the kernel's source; read only")
    cmd.add_argument("--file", dest="files", action="append", help="relative file(s) to inspect")
    cmd.add_argument("--kernel", help="optional function name filter")
    cmd.set_defaults(run=_inspect)

    cmd = commands.add_parser("doctor", help="report facts about this machine, as one JSON line")
    cmd.set_defaults(run=_doctor)

    cmd = commands.add_parser("verify", help="check the seal of an artifact directory")
    cmd.add_argument("out_dir", type=Path)
    cmd.add_argument(
        "source_dir",
        type=Path,
        help="where the sources the seal names live; required so that 0 means both halves",
    )
    cmd.set_defaults(run=_verify)

    cmd = commands.add_parser(
        "gate",
        help="evaluate Correctness CI and Performance CI policy against sealed artifacts",
    )
    cmd.add_argument("out_dir", type=Path, help="candidate artifact directory")
    cmd.add_argument("source_dir", type=Path, help="candidate source directory for seal check")
    cmd.add_argument("--baseline", type=Path, help="optional baseline artifact directory")
    cmd.add_argument(
        "--baseline-source",
        type=Path,
        help="optional baseline source directory when checking baseline sources too",
    )
    cmd.add_argument("--policy", type=Path, help="optional ci_policy.json file")
    cmd.add_argument(
        "--markdown",
        type=Path,
        help="optional path outside artifact directories to write a PR Markdown report",
    )
    cmd.set_defaults(run=_gate)

    cmd = commands.add_parser("trace", help="export a Perfetto trace again from kept records")
    cmd.add_argument("out_dir", type=Path)
    which = cmd.add_mutually_exclusive_group(required=True)
    which.add_argument("--sm", type=_int_list, help="SMs to export in detail, e.g. 3,17")
    which.add_argument("--cta", type=_int_list, help="CTAs to export in detail")
    cmd.add_argument("--gpu", type=int, default=0)
    cmd.add_argument(
        "--out",
        type=Path,
        help="trace file to write; the default is in this directory, never in <out_dir>",
    )
    cmd.set_defaults(run=_trace)

    cmd = commands.add_parser(
        "diagnose",
        help="deterministic, read-only bottleneck guidance from a sealed artifact directory",
    )
    cmd.add_argument("out_dir", type=Path, help="artifact directory; read only, never modified")
    cmd.add_argument(
        "--source",
        dest="source_dir",
        type=Path,
        help="optional source directory to also check the supplied half of seal.json",
    )
    cmd.add_argument(
        "--allow-unsealed",
        action="store_true",
        help="bypass seal verification (for offline debugging only; explicitly noted in output)",
    )
    cmd.add_argument(
        "--out",
        type=Path,
        help="optional new JSON report path; must lie outside <out_dir> and not already exist",
    )
    cmd.set_defaults(run=_diagnose)

    cmd = commands.add_parser("clean", help="empty the default run directory")
    cmd.set_defaults(run=_clean)

    cmd = commands.add_parser("mcp", help="serve MCP; started by the agent host")
    cmd.set_defaults(run=_mcp)

    cmd = commands.add_parser("install", help="register skill and MCP server")
    cmd.add_argument("--agent", required=True, choices=list(hosts.known()))
    cmd.add_argument("--system", action="store_true", help="system level; not supported")
    cmd.set_defaults(run=_install)
    return parser


def _int_list(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(","))


def _profile(args: argparse.Namespace) -> int:
    result = pipeline.profile(
        args.source_dir, args.input_dir, HardwareMode(args.hardware), args.out
    )
    print(result.line())
    return result.code


def _plan(args: argparse.Namespace) -> int:
    """Validate inputs and compute the read-only AST instrumentation plan offline."""
    try:
        answer = pipeline.plan_inputs(
            args.source_dir, args.input_dir, include_diff=bool(args.diff)
        )
    except Rejected as refused:
        code = (
            ExitCode.STOP
            if any(problem.who == "user" for problem in refused.problems)
            else ExitCode.AGENT_CAN_FIX
        )
        feedback = Feedback(code=code, problems=refused.problems, next=refused.next)
        print(feedback.model_dump_json(by_alias=True))
        return code
    print(json.dumps(answer, separators=(",", ":")))
    return ExitCode.PASS


def _inspect(args: argparse.Namespace) -> int:
    """Extract an offline structural skeleton and pre-verified probe candidates."""
    try:
        answer = pipeline.inspect_sources(
            args.source_dir, rel_files=args.files, kernel=args.kernel
        )
    except Rejected as refused:
        code = (
            ExitCode.STOP
            if any(problem.who == "user" for problem in refused.problems)
            else ExitCode.AGENT_CAN_FIX
        )
        feedback = Feedback(code=code, problems=refused.problems, next=refused.next)
        print(feedback.model_dump_json(by_alias=True))
        return code
    print(json.dumps(answer, separators=(",", ":")))
    return ExitCode.PASS


def _doctor(args: argparse.Namespace) -> int:
    print(doctor.line(doctor.doctor()))
    return ExitCode.PASS


def _verify(args: argparse.Namespace) -> int:
    """Check whether an artifact directory still matches its seal and exit with its code."""
    try:
        answer = seal.verify(args.out_dir, args.source_dir)
    except Rejected as refused:
        for problem in refused.problems:
            print(problem.what, file=sys.stderr)
        print(refused.next, file=sys.stderr)
        return ExitCode.STOP
    print(answer.why or MATCHES.format(out_dir=args.out_dir))
    print(answer.model_dump_json(by_alias=True))
    return answer.code


def _gate(args: argparse.Namespace) -> int:
    """Evaluate CI correctness and performance gates and emit one JSON verdict line."""
    try:
        report = pipeline.gate(
            args.out_dir,
            args.source_dir,
            baseline_dir=args.baseline,
            baseline_source_dir=args.baseline_source,
            policy_path=args.policy,
            markdown_path=args.markdown,
        )
    except Rejected as refused:
        code = (
            ExitCode.STOP
            if any(problem.who == "user" for problem in refused.problems)
            else ExitCode.AGENT_CAN_FIX
        )
        feedback = Feedback(code=code, problems=refused.problems, next=refused.next)
        print(feedback.model_dump_json(by_alias=True))
        return code
    print(report.summary_line)
    print(report.model_dump_json(by_alias=True))
    return report.code


def _trace(args: argparse.Namespace) -> int:
    """Export a Perfetto trace from kept records in an artifact directory."""
    shown = Selection(sms=args.sm, ctas=args.cta)
    effective = args.out if args.out is not None else Path(pipeline._trace_name(args.gpu, shown))
    try:
        inside = paths.is_inside(effective, args.out_dir)
    except (OSError, RuntimeError) as error:
        print(f"weaveprof trace: invalid output path ({effective}): {error}", file=sys.stderr)
        return ExitCode.STOP
    if inside:
        print(
            f"weaveprof trace: output path ({effective}) must not point inside the sealed "
            f"artifact directory ({args.out_dir}); pass --out outside it.",
            file=sys.stderr,
        )
        return ExitCode.STOP
    try:
        answer = pipeline.export_trace(args.out_dir, args.gpu, shown, args.out)
    except Rejected as refused:
        for problem in refused.problems:
            print(problem.what, file=sys.stderr)
        print(refused.next, file=sys.stderr)
        return ExitCode.STOP
    print(f"{answer['path']}  {answer['bytes']} bytes")
    print(json.dumps(answer, separators=(",", ":")))
    return ExitCode.PASS


def _dir_fd_inside(dfd: int, out_st: os.stat_result) -> bool:
    """Return True if pinned directory fd `dfd` is `out_st` or a descendant of it."""
    cur = os.dup(dfd)
    try:
        seen: set[tuple[int, int]] = set()
        while True:
            st = os.fstat(cur)
            if st.st_dev == out_st.st_dev and st.st_ino == out_st.st_ino:
                return True
            key = (st.st_dev, st.st_ino)
            if key in seen:
                return False
            seen.add(key)
            nxt = os.open("..", os.O_RDONLY | os.O_DIRECTORY, dir_fd=cur)
            os.close(cur)
            cur = nxt
    finally:
        os.close(cur)


def _open_parent_outside(parent: Path, out_dir: Path) -> int:
    """Walk `parent` from root with O_NOFOLLOW and verify containment outside `out_dir`."""
    out_fd = os.open(str(out_dir), os.O_RDONLY | os.O_DIRECTORY)
    try:
        out_st = os.fstat(out_fd)
    finally:
        os.close(out_fd)

    abs_parent = Path(os.path.abspath(parent))
    cur = os.open(abs_parent.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if _dir_fd_inside(cur, out_st):
            raise PermissionError(f"{parent} resolves inside {out_dir}")
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        for part in abs_parent.parts[1:]:
            if part in {"", ".", ".."}:
                raise ValueError(f"invalid path component {part!r}")
            try:
                try:
                    nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | nofollow, dir_fd=cur)
                except FileNotFoundError:
                    try:
                        os.mkdir(part, 0o755, dir_fd=cur)
                    except FileExistsError:
                        pass
                    nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | nofollow, dir_fd=cur)
            except OSError as err:
                if err.errno in {errno.ELOOP, errno.ENOTDIR, getattr(errno, "EMLINK", -1)}:
                    raise PermissionError(
                        f"invalid or symlink parent component in --out path: {parent}"
                    ) from err
                raise
            os.close(cur)
            cur = nxt
            if _dir_fd_inside(cur, out_st):
                raise PermissionError(f"{parent} resolves inside {out_dir}")
        return cur
    except BaseException:
        os.close(cur)
        raise


def _write_report_outside(target: Path, out_dir: Path, text: str) -> None:
    """Create `target` exclusively outside `out_dir`, pinned via dir_fd on POSIX."""
    if target.name in {"", ".", ".."} or target.is_symlink():
        raise ValueError(f"destination path is invalid or a symlink: {target}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    if (
        os.open in os.supports_dir_fd
        and os.mkdir in os.supports_dir_fd
        and hasattr(os, "O_DIRECTORY")
    ):
        dfd = _open_parent_outside(target.parent, out_dir)
        try:
            fd = os.open(target.name, flags, 0o644, dir_fd=dfd)
        finally:
            os.close(dfd)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        if paths.is_inside(target.parent, out_dir) or paths.is_inside(target, out_dir):
            raise PermissionError(f"{target} resolves inside {out_dir}")
        fd = os.open(str(target), flags, 0o644)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            handle.write(text + "\n")
    finally:
        if fd >= 0:
            os.close(fd)


def _diagnose(args: argparse.Namespace) -> int:
    """Read-only deterministic diagnosis of a sealed artifact directory."""
    if args.out is not None:
        try:
            if args.out.name in {"", ".", ".."} or args.out.is_symlink():
                raise ValueError("destination path is invalid or a symlink")
            if (
                args.out.resolve() == args.out_dir.resolve()
                or paths.is_inside(args.out, args.out_dir)
                or paths.is_inside(args.out.parent, args.out_dir)
            ):
                print(
                    f"weaveprof diagnose: --out ({args.out}) must point outside {args.out_dir}.",
                    file=sys.stderr,
                )
                return ExitCode.AGENT_CAN_FIX
            if os.path.lexists(args.out):
                print(
                    f"weaveprof diagnose: --out ({args.out}) exists; pass a new path.",
                    file=sys.stderr,
                )
                return ExitCode.AGENT_CAN_FIX
        except (OSError, RuntimeError, ValueError) as error:
            print(f"weaveprof diagnose: invalid --out ({args.out}): {error}", file=sys.stderr)
            return ExitCode.AGENT_CAN_FIX
    try:
        report = pipeline.diagnose_dir(
            args.out_dir, source_dir=args.source_dir, require_seal=not bool(args.allow_unsealed)
        )
    except FileNotFoundError:
        print(f"weaveprof diagnose: {args.out_dir / 'summary.json'} is missing.", file=sys.stderr)
        return ExitCode.AGENT_CAN_FIX
    except ValueError as error:
        print(f"weaveprof diagnose: {error}", file=sys.stderr)
        return ExitCode.AGENT_CAN_FIX
    rejected = report.get("status") == "rejected_unsealed"
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.out is not None:
        try:
            _write_report_outside(args.out, args.out_dir, text)
        except FileExistsError:
            print(
                f"weaveprof diagnose: --out ({args.out}) exists; pass a new path.",
                file=sys.stderr,
            )
            return ExitCode.STOP if rejected else ExitCode.AGENT_CAN_FIX
        except (PermissionError, ValueError) as error:
            print(f"weaveprof diagnose: --out rejected ({args.out}): {error}", file=sys.stderr)
            return ExitCode.STOP if rejected else ExitCode.AGENT_CAN_FIX
        except OSError as error:
            print(f"weaveprof diagnose: write failed ({args.out}): {error}", file=sys.stderr)
            return ExitCode.STOP
    return ExitCode.STOP if rejected else ExitCode.PASS


def _inspect(args: argparse.Namespace) -> int:
    """Extract an offline structural skeleton and pre-verified probe candidates."""
    try:
        answer = pipeline.inspect_sources(
            args.source_dir, rel_files=args.files, kernel=args.kernel
        )
    except Rejected as refused:
        code = (
            ExitCode.STOP
            if any(problem.who == "user" for problem in refused.problems)
            else ExitCode.AGENT_CAN_FIX
        )
        feedback = Feedback(code=code, problems=refused.problems, next=refused.next)
        print(feedback.model_dump_json(by_alias=True))
        return code
    print(json.dumps(answer, separators=(",", ":")))
    return ExitCode.PASS


def _clean(args: argparse.Namespace) -> int:
    freed, refused = pipeline.clean()
    if refused is not None:
        print(refused, file=sys.stderr)
        return ExitCode.STOP
    print(f"{freed} bytes freed")
    return ExitCode.PASS


def _mcp(args: argparse.Namespace) -> int:
    """Serve MCP over stdio; exit 2 cleanly when the optional MCP SDK is absent."""
    try:
        from weaveprof.integrations import mcp_server
    except ImportError as error:
        if install.engine_s_own(error):
            raise
        print(
            f"weaveprof mcp: the MCP server cannot be served here: {error}. Its own "
            f"packages are an extra, because profiling does not need them. Install them "
            f"and start the server again:\n\n    {install.WITH_MCP}",
            file=sys.stderr,
        )
        return ExitCode.STOP

    mcp_server.serve()
    return ExitCode.PASS


def _install(args: argparse.Namespace) -> int:
    """Register skill and MCP server with an agent host."""
    try:
        for line in install.install(args.agent, args.system):
            print(line)
    except install.Refused as refused:
        for line in refused.done:
            print(line)
        print(f"weaveprof install: {refused}", file=sys.stderr)
        return ExitCode.STOP
    return ExitCode.PASS
