"""Capability: build a working copy and run the program under test (Spec 4.1).

Responsible for: copying the source and input files into an isolated working copy,
running `build` commands, starting one run with an allow-listed environment and the
caller's `wrap` outermost, enforcing timeouts and cleaning up process groups,
collecting per-process results, masking secret values in retained files, and removing
working directories.
Not responsible for: choosing GPUs, queueing, or locking (passed via `wrap` and `env`).
"""

import json
import os
import re
import shutil
import signal
import stat
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import weaveprof
from weaveprof.formats.feedback import Problem, Rejected
from weaveprof.formats.probe import FILE_NAME as PROBE_FILE
from weaveprof.formats.run import FILE_NAME as RUN_FILE
from weaveprof.formats.run import RunSpec
from weaveprof.formats.vocab import Action, Check
from weaveprof.model import RunOutcome, RunPlan
from weaveprof.platforms import VENDORS

# Environment allow-list: base names plus vendor-declared variables (prefix ends in "_").
ALLOWED = (
    "PATH",
    "LD_LIBRARY_PATH",
    "LANG",
    "LC_ALL",
    "TZ",
    "WEAVEPROF_MARK_TIMEOUT_S",
) + tuple(name for vendor in VENDORS for name in vendor.environment)
MARK = "WEAVEPROF_WORK"
PLAN_VARIABLE = "WEAVEPROF_RUNONCE"
# Secret-like names are excluded from allow-list passthrough and masked in retained artifacts.
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|(?<!X)AUTH|COOKIE", re.IGNORECASE)
_COPY_IGNORE = (".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", ".ruff_cache")
# Between `wrap` and the program: record the actual start time and process group.
_STARTER = 'echo "$$" > "$0"; exec "$@"'
_GRACE_S = 10  # grace period after SIGTERM before SIGKILL
DEFAULT_BUILD_TIMEOUT_S = 600


class BuildTimeoutError(TimeoutError):
    """Raised when `runner.build()` exceeds its build timeout and kills its process group."""

    def __init__(self, timeout_s: int, command: str, log: Path) -> None:
        super().__init__(f"build timed out after {timeout_s}s: {command}")
        self.timeout_s = timeout_s
        self.command = command
        self.log = log


def effective_build_timeout_s(spec: RunSpec) -> int:
    """Resolve effective build timeout: `spec.build_timeout_s` or `max(spec.timeout_s, 600)`."""
    if spec.build_timeout_s is not None:
        return spec.build_timeout_s
    return max(spec.timeout_s, DEFAULT_BUILD_TIMEOUT_S)


def build_env_fingerprint(spec: RunSpec) -> dict[str, str]:
    """Normalized build environment (excluding ephemeral HOME/TMPDIR) for cache keying."""
    env = {name: value for name, value in os.environ.items() if _allowed(name)}
    merged = env | dict(spec.env)
    return {k: merged[k] for k in sorted(merged) if k not in ("HOME", "TMPDIR")}


def make_copy(source_dir: Path, input_dir: Path, work_dir: Path, name: str) -> Path:
    """Copy the source tree (ignoring common non-source directories) and input files.

    Raises Rejected if `input_dir` is inside `source_dir`, if an input file clashes
    with a file in `source_dir`, or if any source file declared in `probe.json`
    resolves outside the working copy through a symlink.
    """
    source, inputs = source_dir.resolve(), input_dir.resolve()
    if inputs == source or source in inputs.parents:
        raise _rejected(
            f"the input directory {input_dir} is inside the source directory; put it outside",
            "input_dir",
        )
    if work_dir.is_dir() and any(work_dir.iterdir()) and not (work_dir / MARK).is_file():
        raise ValueError(f"{work_dir} is not empty and not a working directory of the engine")
    private_dir(work_dir)
    (work_dir / MARK).touch()
    copy = work_dir / name
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(source, copy, symlinks=True, ignore=shutil.ignore_patterns(*_COPY_IGNORE))
    extra = [f for f in sorted(inputs.iterdir()) if f.name not in (PROBE_FILE, RUN_FILE)]
    clashes = [f.name for f in extra if (copy / f.name).exists() or (copy / f.name).is_symlink()]
    if clashes:
        raise _rejected(
            "input files with the names of files in the source directory: " + ", ".join(clashes),
            "input_dir",
            names=clashes,
        )
    for f in extra:
        if f.is_dir():
            shutil.copytree(f, copy / f.name, symlinks=True)
        else:
            shutil.copy2(f, copy / f.name)
    _check_probe_sources(copy, inputs)
    return copy


def private_dir(path: Path) -> Path:
    """Ensure `path` exists with owner-only mode `0700`, independent of umask."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def build(copy_dir: Path, spec: RunSpec, log: Path) -> int:
    """Run `spec.build` shell commands in order at the copy root; return first non-zero exit.

    Each command runs in its own process group (`start_new_session=True`) under a shared
    timeout (`effective_build_timeout_s(spec)`). On timeout, the entire process group is
    terminated cleanly and `BuildTimeoutError` is raised.
    """
    env = _environment(spec, copy_dir, {})
    shell = shutil.which("bash") or "/bin/sh"
    timeout_s = effective_build_timeout_s(spec)
    deadline = time.monotonic() + timeout_s
    with log.open("a") as out:
        for command in spec.build:
            out.write(f"$ {command}\n")
            out.flush()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                out.write(f"[build timed out after {timeout_s}s]\n")
                out.flush()
                raise BuildTimeoutError(timeout_s, command, log)
            process = subprocess.Popen(
                [shell, "-c", command],
                cwd=copy_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            groups = {process.pid}
            try:
                returncode = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                _stop(process, groups)
                _signal(groups, signal.SIGKILL)
                process.wait()
                out.write(f"[build timed out after {timeout_s}s]\n")
                out.flush()
                raise BuildTimeoutError(timeout_s, command, log) from None
            finally:
                _signal(groups, signal.SIGKILL)
            if returncode != 0:
                out.write(f"[exit status {returncode}]\n")
                return returncode
    return 0


def run(
    copy_dir: Path,
    spec: RunSpec,
    plan: RunPlan,
    command_prefix: list[str],
    extra_env: dict[str, str],
    out_dir: Path,
) -> RunOutcome:
    """Run the tested program once with `spec.wrap + command_prefix + spec.run`.

    The timeout counts from when the tested process starts (after `wrap` finishes
    queuing/locking). Remaining processes in both the wrapper and program groups
    are terminated when the run finishes or times out.
    """
    work_dir = copy_dir.parent
    if work_dir.resolve() not in out_dir.resolve().parents:
        raise ValueError(f"{out_dir} is not inside the working directory {work_dir}")
    private_dir(out_dir)
    plan_file = out_dir / "plan.json"
    fields = asdict(plan) | {"out_dir": str(out_dir), "lib_dir": str(work_dir / "lib")}
    plan_file.write_text(json.dumps(fields, indent=1))
    env = _environment(spec, copy_dir, extra_env)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(_helper(work_dir)), env.get("PYTHONPATH")])
    )
    env[PLAN_VARIABLE] = str(plan_file)
    started = out_dir / "started"
    started.unlink(missing_ok=True)
    command = [*spec.wrap, *command_prefix, "/bin/sh", "-c", _STARTER, str(started), *spec.run]
    log = out_dir / "run.log"
    began = time.time()
    timed_out = False
    with log.open("wb") as out:
        process = subprocess.Popen(
            command,
            cwd=copy_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        groups = {process.pid}
        program: set[int] = set()
        while process.poll() is None:
            program = program or _group_of(started)
            groups |= program
            if started.exists() and time.time() - started.stat().st_mtime > spec.timeout_s:
                timed_out = True
                _stop(process, groups)
                break
            time.sleep(0.2)
        exit_code = process.wait()
        _signal(groups, signal.SIGKILL)
    ended = time.time()
    start = started.stat().st_mtime if started.exists() else None
    final_exit = None if timed_out else exit_code
    processes, crashed = _collect_process_outcomes(out_dir)
    return RunOutcome(
        exit_code=final_exit,
        started=start is not None,
        timed_out=timed_out,
        queued_s=round((start or ended) - began, 3),
        ran_s=round(ended - start, 3) if start else 0.0,
        processes=processes,
        log=log,
        crashed=crashed,
        signal_name=_extract_signal(final_exit, log),
    )


def clean(work_dir: Path) -> None:
    """Remove a working directory marked by `make_copy`, and refuse anything else."""
    if not (work_dir / MARK).is_file():
        raise ValueError(f"{work_dir} is not a working directory of the engine; not removed")
    shutil.rmtree(work_dir)


def mask(files: list[Path], environ: os._Environ | dict[str, str]) -> dict[Path, tuple[str, ...]]:
    """Replace values of secret-looking environment variables in text files with `[NAME removed]`.

    Binary files (containing a NUL byte) that match a secret value are deleted rather
    than edited. Raw `.bin` output/record files are skipped; compressed files such as
    gzip traces are not decompressed by this byte scan.
    """
    secrets = _secrets(environ)
    changed: dict[Path, tuple[str, ...]] = {}
    for path in files:
        if not secrets or path.suffix == ".bin" or not path.is_file():
            continue
        data = path.read_bytes()
        found = tuple(sorted(n for n, forms in secrets.items() if any(f in data for f in forms)))
        if not found:
            continue
        changed[path] = found
        if b"\0" in data:
            path.unlink()
            continue
        path.write_bytes(_replace(data, {n: secrets[n] for n in found}))
    return changed


def mask_text(text: str, environ: os._Environ | dict[str, str]) -> str:
    """Replace secret-looking environment values in a string with `[NAME removed]`."""
    secrets = _secrets(environ)
    return _replace(text.encode(), secrets).decode("utf-8", errors="replace")


def _replace(data: bytes, secrets: dict[str, tuple[bytes, ...]]) -> bytes:
    for name, forms in secrets.items():
        for form in sorted(forms, key=len, reverse=True):
            data = data.replace(form, f"[{name} removed]".encode())
    return data


def _secrets(environ: os._Environ | dict[str, str]) -> dict[str, tuple[bytes, ...]]:
    """Collect raw and JSON-escaped byte forms for secret-looking env values (len >= 8)."""
    found = {}
    for name, value in environ.items():
        if SECRET_NAME.search(name) and len(value) >= 8:
            forms = {
                value.encode(),
                json.dumps(value)[1:-1].encode(),
                json.dumps(value, ensure_ascii=False)[1:-1].encode(),
            }
            found[name] = tuple(sorted(forms))
    return found


def _environment(spec: RunSpec, copy_dir: Path, extra: dict[str, str]) -> dict[str, str]:
    """Build the isolated run environment: allow-list, private HOME/TMPDIR, spec.env, extra."""
    home = copy_dir.parent / f"home-{copy_dir.name}"
    private_dir(home)
    private_dir(home / "tmp")
    env = {name: value for name, value in os.environ.items() if _allowed(name)}
    env |= {"HOME": str(home), "TMPDIR": str(home / "tmp")}
    return env | dict(spec.env) | extra


def _allowed(name: str) -> bool:
    listed = any(name.startswith(a) if a.endswith("_") else name == a for a in ALLOWED)
    return listed and not SECRET_NAME.search(name)


def _helper(work_dir: Path) -> Path:
    """Create a standalone PYTHONPATH directory exposing only `weaveprof.runonce`."""
    root = work_dir / "helper"
    target = root / "weaveprof"
    if not target.exists():
        package = Path(weaveprof.__file__).parent
        target.mkdir(parents=True)
        shutil.copy2(package / "__init__.py", target / "__init__.py")
        ignore = shutil.ignore_patterns("__pycache__")
        shutil.copytree(package / "runonce", target / "runonce", ignore=ignore)
    return root


_KNOWN_SIGNAL_NAMES = frozenset(
    {s.name for s in signal.Signals}
    | {"SIGSEGV", "SIGABRT", "SIGBUS", "SIGFPE", "SIGILL", "SIGKILL", "SIGTERM"}
)
_LOG_PREFIX_RE = re.compile(
    r"^\s*(?:\[[^\]]*\]\s*)*(?:\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\s*)?"
    r"(?:(?:CRITICAL|ERROR|FATAL|WARNING|WARN|INFO|DEBUG|NOTE|[A-Za-z_]*Warning)\s*[:\-\]]\s*)*",
    re.IGNORECASE,
)
_CMD_REPR_RE = re.compile(r"Command\s+'\[.*?\]'")
_QUOTED_RE = re.compile(r"'[^']*'|\"[^\"]*\"")
_HYPOTHETICAL_CLAUSE_RE = re.compile(
    r"(?:^\s*(?:if|when|unless|whenever|in\s+case)\b"
    r"|\b(?:may|might|could|can|will|would|should|must|cannot|won't|wouldn't|shouldn't)\b"
    r"|\b(?:to|not|never|avoid|prevent)\s+(?:be|get|being)\b)",
    re.IGNORECASE,
)
_SPECIFIC_SUBJECT_RE = re.compile(r"\b(?:process|pid|rank|worker)\s+#?[0-9]+\b", re.IGNORECASE)
_DIED_SIGNALS_RE = re.compile(
    r"\b(?:terminated|killed|died|exited)\s+(?:with|by)\s+<Signals\.(SIG[A-Z0-9]+):\s*[0-9]+>",
    re.IGNORECASE,
)
_SIGNAL_LOG_RE = re.compile(
    r"\b(?:terminated|killed|died)\s+(?:with|by)\s+signal\s+(SIG[A-Z0-9]+|[0-9]+)\b",
    re.IGNORECASE,
)
_PID_SIGNAL_RE = re.compile(
    r"\bsignal\s+(?:[0-9]+\s*\(\s*(SIG[A-Z0-9]+)\s*\)|(SIG[A-Z0-9]+)|([0-9]+))\s+"
    r"(?:was\s+)?(?:received|caught|raised)\s+by\s+(?:pid|process)\b"
    r"|\b(?:pid|process)\s+[0-9]+\s+(?:received|caught)\s+signal\s+"
    r"(?:[0-9]+\s*\(\s*(SIG[A-Z0-9]+)\s*\)|(SIG[A-Z0-9]+)|([0-9]+))\b",
    re.IGNORECASE,
)
_FATAL_CRASH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?:Fatal Python error:\s*Segmentation fault"
            r"|\b\d+\s+Segmentation fault(?:\s*\(core dumped\)|:\s*\d+)?\s*$)"
        ),
        "SIGSEGV",
    ),
    (
        re.compile(
            r"(?:Fatal Python error:\s*Aborted"
            r"|\b\d+\s+(?:Aborted|Abort trap)(?:\s*\(core dumped\)|:\s*\d+)?\s*$)"
        ),
        "SIGABRT",
    ),
    (
        re.compile(
            r"(?:Fatal Python error:\s*Bus error"
            r"|\b\d+\s+Bus error(?:\s*\(core dumped\)|:\s*\d+)?\s*$)"
        ),
        "SIGBUS",
    ),
    (
        re.compile(
            r"(?:Fatal Python error:\s*Floating point exception"
            r"|\b\d+\s+Floating point exception(?:\s*\(core dumped\)|:\s*\d+)?\s*$)"
        ),
        "SIGFPE",
    ),
    (
        re.compile(
            r"(?:Fatal Python error:\s*Illegal instruction"
            r"|\b\d+\s+Illegal instruction(?:\s*\(core dumped\)|:\s*\d+)?\s*$)"
        ),
        "SIGILL",
    ),
)
_GENERIC_CRASH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?:Segmentation fault\s*\(core dumped\)|^\s*Segmentation fault(?::\s*\d+)?\s*$)"
        ),
        "SIGSEGV",
    ),
    (
        re.compile(
            r"(?:Aborted\s*\(core dumped\)|^\s*(?:Aborted|Abort trap)(?::\s*\d+)?\s*$)"
        ),
        "SIGABRT",
    ),
    (re.compile(r"(?:Bus error\s*\(core dumped\)|^\s*Bus error(?::\s*\d+)?\s*$)"), "SIGBUS"),
    (
        re.compile(
            r"(?:Floating point exception\s*\(core dumped\)"
            r"|^\s*Floating point exception(?::\s*\d+)?\s*$)"
        ),
        "SIGFPE",
    ),
    (
        re.compile(
            r"(?:Illegal instruction\s*\(core dumped\)|^\s*Illegal instruction(?::\s*\d+)?\s*$)"
        ),
        "SIGILL",
    ),
)


def _signal_name_of(sig: int) -> str:
    try:
        return signal.Signals(sig).name
    except ValueError:
        return f"SIG{sig}"


def _parse_signal_token(raw: str) -> str | None:
    if raw.isdigit():
        num = int(raw)
        return _signal_name_of(num) if 1 <= num <= 64 else None
    cand = raw.upper()
    return cand if cand in _KNOWN_SIGNAL_NAMES else None


def _try_read_regular(
    dir_fd: int, filename: str, *, max_bytes: int | None = None
) -> tuple[str, str | None]:
    """Read a regular file inside pinned `dir_fd` without following symlinks.

    Returns `("missing", None)`, `("ok", text)`, or `("invalid", None)` (symlink, non-regular,
    unreadable, or invalid UTF-8).
    """
    file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        st = os.stat(filename, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "invalid", None
    if not stat.S_ISREG(st.st_mode):
        return "invalid", None
    fd = -1
    try:
        fd = os.open(filename, file_flags, dir_fd=dir_fd)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return "invalid", None
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1
            text = handle.read() if max_bytes is None else handle.read(max_bytes)
        return "ok", text
    except (OSError, ValueError):
        return "invalid", None
    finally:
        if fd >= 0:
            os.close(fd)


def _parse_status_entry(text: str, proc_name: str) -> dict:
    fallback = {"dir": proc_name, "stage": "unknown"}
    try:
        parsed = json.loads(text)
    except ValueError:
        return fallback
    if isinstance(parsed, dict):
        entry = dict(parsed)
        entry.setdefault("dir", proc_name)
        if not isinstance(entry.get("stage"), str) or not entry["stage"]:
            entry["stage"] = "unknown"
        return entry
    return fallback


def _collect_process_outcomes(out_dir: Path) -> tuple[tuple[dict, ...], tuple[dict, ...]]:
    """Single-pass scan of `process-*` dirs into `(completed_results, crashed_entries)`.

    Only a regular, readable, valid JSON dict `result.json` inside a real non-symlink
    `process-*` directory counts as completed. Any symlinked dir/file or unreadable/corrupt
    result is recorded in `crashed` rather than silently dropped; empty real dirs are ignored.
    """
    completed: list[dict] = []
    crashed: list[dict] = []
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    for proc_dir in sorted(out_dir.glob("process-*")):
        fallback = {"dir": proc_dir.name, "stage": "unknown"}
        if proc_dir.is_symlink():
            crashed.append(fallback)
            continue
        if not proc_dir.is_dir():
            continue
        try:
            dir_fd = os.open(proc_dir, dir_flags)
        except OSError:
            crashed.append(fallback)
            continue
        try:
            res_state, res_text = _try_read_regular(dir_fd, "result.json")
            if res_state == "ok" and res_text is not None:
                try:
                    parsed_res = json.loads(res_text)
                except ValueError:
                    res_state = "invalid"
                else:
                    if isinstance(parsed_res, dict):
                        completed.append(parsed_res)
                        continue
                    res_state = "invalid"
            status_state, status_text = _try_read_regular(
                dir_fd, "status.json", max_bytes=64 * 1024
            )
            if status_state == "ok" and status_text is not None:
                crashed.append(_parse_status_entry(status_text, proc_dir.name))
            elif status_state == "invalid" or res_state == "invalid":
                crashed.append(fallback)
        finally:
            os.close(dir_fd)
    return tuple(completed), tuple(crashed)


def _read_process_results(out_dir: Path) -> tuple[dict, ...]:
    """Read completed result.json dicts from real process-* dirs without following symlinks."""
    return _collect_process_outcomes(out_dir)[0]


def _crashed_processes(out_dir: Path) -> tuple[dict, ...]:
    """Collect abnormal/incomplete process-* entries without following symlinks."""
    return _collect_process_outcomes(out_dir)[1]


def _clause_before(line: str, pos: int) -> str:
    clause = re.split(r"[.;\n]", line[:pos])[-1]
    clause = _LOG_PREFIX_RE.sub("", clause)
    clause = _CMD_REPR_RE.sub("Command", clause)
    return _QUOTED_RE.sub("", clause)


def _is_hypothetical_clause(line: str, pos: int) -> bool:
    return bool(_HYPOTHETICAL_CLAUSE_RE.search(_clause_before(line, pos)))


def _signal_from_log_line(line: str) -> tuple[int, str] | None:
    """Return `(priority, signal_name)` from one log line, skipping hypothetical/conditional text.

    Priority 1: concrete process/PID/command termination or fatal crash.
    Priority 2: generic signal termination or standalone crash phrase.
    """
    match = _DIED_SIGNALS_RE.search(line)
    if match and not _is_hypothetical_clause(line, match.start()):
        sig = _parse_signal_token(match.group(1))
        if sig is not None:
            return 1, sig
    pid_match = _PID_SIGNAL_RE.search(line)
    if pid_match and not _is_hypothetical_clause(line, pid_match.start()):
        token = next((g for g in pid_match.groups() if g is not None), None)
        if token is not None:
            sig = _parse_signal_token(token)
            if sig is not None:
                return 1, sig
    sig_match = _SIGNAL_LOG_RE.search(line)
    if sig_match and not _is_hypothetical_clause(line, sig_match.start()):
        sig = _parse_signal_token(sig_match.group(1))
        if sig is not None:
            tier = 1 if _SPECIFIC_SUBJECT_RE.search(_clause_before(line, sig_match.start())) else 2
            return tier, sig
    for pattern, sig_name in _FATAL_CRASH_PATTERNS:
        if pattern.search(line):
            return 1, sig_name
    for pattern, sig_name in _GENERIC_CRASH_PATTERNS:
        if pattern.search(line):
            return 2, sig_name
    return None


def _extract_signal(exit_code: int | None, log: Path) -> str | None:
    """Infer POSIX signal name from negative/128+sig exit codes or fatal lines at end of run.log."""
    if exit_code is None or exit_code == 0:
        return None
    if exit_code < 0:
        return _signal_name_of(-exit_code)
    if 128 < exit_code <= 192:
        return _signal_name_of(exit_code - 128)
    try:
        with log.open("rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 256 * 1024))
            lines = f.read().decode("utf-8", errors="replace").splitlines()[-200:]
    except OSError:
        return None
    fallback: str | None = None
    for line in reversed(lines):
        found = _signal_from_log_line(line)
        if found is None:
            continue
        tier, sig = found
        if tier == 1:
            return sig
        if fallback is None:
            fallback = sig
    return fallback


def _group_of(started: Path) -> set[int]:
    """Return the tested program's process group while running, excluding the engine's own."""
    try:
        group = os.getpgid(int(started.read_text().split()[0]))
    except (OSError, ValueError, IndexError):
        return set()
    return set() if group == os.getpgrp() else {group}


def _stop(process: subprocess.Popen, groups: set[int]) -> None:
    _signal(groups, signal.SIGTERM)
    deadline = time.time() + _GRACE_S
    while time.time() < deadline and (process.poll() is None or any(map(_alive, groups))):
        time.sleep(0.1)


def _signal(groups: set[int], sig: signal.Signals) -> None:
    for group in groups:
        try:
            os.killpg(group, sig)
        except (ProcessLookupError, PermissionError):
            pass


def _alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _rejected(what: str, where: str, **measured) -> Rejected:
    problem = Problem(
        check=Check.INPUT,
        what=what,
        measured=measured,
        where=where,
        action=Action.FIX_INPUT,
        who="agent",
    )
    return Rejected([problem], next="Fix the input directory and call again.")


def _resolved(path: Path) -> Path | None:
    """Resolve all symlinks in `path`, or return None on a symlink loop."""
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return None


def _check_probe_sources(copy: Path, inputs: Path) -> None:
    """Reject any source file declared in `probe.json` that resolves outside `copy`."""
    probe_path = inputs / PROBE_FILE
    if not probe_path.is_file():
        return
    try:
        data = json.loads(probe_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    listed = data.get("sources") if isinstance(data, dict) else None
    if not isinstance(listed, dict):
        return
    base = copy.resolve()
    problems = []
    for rel in sorted(k for k in listed if isinstance(k, str)):
        target = _resolved(copy / rel)
        if target is None or not target.is_relative_to(base):
            shown = str(target) if target is not None else "a symlink loop; cannot be resolved"
            problems.append(
                Problem(
                    check=Check.INPUT,
                    what=f"{rel} is a symlink whose target resolves outside the copy",
                    measured={"target": shown},
                    where=rel,
                    action=Action.NONE,
                    who="user",
                )
            )
    if problems:
        raise Rejected(problems, next="Point this link somewhere inside the source directory.")
