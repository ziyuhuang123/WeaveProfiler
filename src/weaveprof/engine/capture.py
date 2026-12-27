"""Capability: collect kernel windows and hardware counters for one run (Spec 4.1).

Responsible for: wrapping a run in the vendor's collector via an isolated launcher,
isolating the collector's output and scratch directory on local storage, restoring
the tested program's environment, reading kernel windows and hardware metrics, and
safely removing raw and scratch directories bound to this run.
Not responsible for: vendor-specific collector flags (handled in `backends`), choosing
GPUs, or deciding whether to elevate (the caller passes `HardwareMode` explicitly).
"""

import inspect
import json
import os
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

import weaveprof
from weaveprof.backends import vendor_of
from weaveprof.backends.base import Platform
from weaveprof.engine.formats.vocab import HardwareMode
from weaveprof.engine.model import CaptureData, CapturePlan

LAUNCH_FILE = "launch.json"  # inside raw/: what the launcher saw inside the run
ENV_FILE = "env.json"  # inside raw/, mode 0600: restored by _restore_env under sudo
RAW_DIR = "raw"  # inside the run's out_dir (0700): removed after reading
COLLECTOR_TMP_PREFIX = "weaveprof-collector-"  # local 0700 scratch dir for collector output/TMPDIR
OWNER_FILE = ".weaveprof-owner"  # 0600 marker inside scratch dir binding it to one run
SCRATCH_FILE = ".scratch.json"  # 0600 creation handoff inside raw/, independent of launch.json
_SUDO = "/usr/bin/sudo"
_ENGINE_ROOT = str(Path(weaveprof.__file__).resolve().parent.parent)
_VALUED = (
    "--platform",
    "--mode",
    "--raw",
    "--freq-hz",
    "--collector-tmp",
    "--collector-token",
)
_MAX_REGISTERED = 256


@dataclass(frozen=True)
class _ScratchRecord:
    """Identity and run-ownership binding for one local collector scratch directory."""

    path: Path
    token: str
    out_dir: Path
    uid: int
    dev: int | None = None
    ino: int | None = None
    from_parent: bool = False


# Parent-side registry keyed by canonical out_dir, held independently of launch.json.
_RUN_SCRATCH: dict[Path, _ScratchRecord] = {}


def _register_scratch(record: _ScratchRecord) -> None:
    if len(_RUN_SCRATCH) >= _MAX_REGISTERED and record.out_dir not in _RUN_SCRATCH:
        _RUN_SCRATCH.pop(next(iter(_RUN_SCRATCH)), None)
    _RUN_SCRATCH[record.out_dir] = record


def _under(path: str, top: str) -> bool:
    return path == top or path.startswith(top.rstrip(os.sep) + os.sep)


def _import_roots(
    modules: Mapping[str, Any], engine_root: str, prefixes: Sequence[str]
) -> list[str]:
    """External import directories needed by the isolated `-I` launcher."""
    order = {path: index for index, path in enumerate(sys.path)}
    found: list[str] = []
    for name, module in list(modules.items()):
        if "." in name or name.startswith("_"):
            continue
        file = getattr(module, "__file__", None)
        if not file:
            continue
        path = Path(file).resolve()
        where = str(path.parent.parent if path.name == "__init__.py" else path.parent)
        if where in found or any(_under(where, top) for top in (engine_root, *prefixes)):
            continue
        found.append(where)
    return sorted(found, key=lambda where: order.get(where, len(order)))


def _prologue(then: str) -> str:
    """Build the `-c` snippet for isolated `-I` child steps: engine root first, then deps."""
    roots = _import_roots(sys.modules, _ENGINE_ROOT, (sys.prefix, sys.base_prefix))
    carry = f"sys.path += [p for p in {roots!r} if p not in sys.path]; " if roots else ""
    return f"import sys; sys.path.insert(0, {_ENGINE_ROOT!r}); {carry}{then}"


def _positive_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _nonneg_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _local_tmp_root() -> Path:
    """Use an explicit scratch directory before the local default."""
    # The program's private TMPDIR changes after wrap, so use a separate root
    # shared by the parent and the isolated collector launcher.
    configured = os.environ.get("WEAVEPROF_COLLECTOR_ROOT")
    if configured:
        root = Path(configured)
        if not root.is_absolute() or not root.is_dir() or root.is_symlink():
            raise ValueError("WEAVEPROF_COLLECTOR_ROOT requires an absolute directory")
        return root.resolve()
    local = Path("/tmp")
    if local.is_dir() and os.access(local, os.W_OK | os.X_OK):
        return local
    return Path(tempfile.gettempdir())


def _allowed_tmp_roots() -> set[Path]:
    """Canonical temporary roots allowed to hold collector scratch directories."""
    return {
        root.resolve()
        for root in (_local_tmp_root(), Path(tempfile.gettempdir()))
        if root.is_dir()
    }


def _is_safe_scratch_path(target: Path) -> bool:
    """Check syntactic and parent-root constraints on a collector scratch directory path."""
    if not target.is_absolute() or ".." in target.parts:
        return False
    name = target.name
    if not name.startswith(COLLECTOR_TMP_PREFIX) or len(name) <= len(COLLECTOR_TMP_PREFIX):
        return False
    try:
        parent = target.parent.resolve(strict=True)
    except OSError:
        return False
    return parent in _allowed_tmp_roots()


def command_prefix(
    platform: Platform,
    mode: HardwareMode,
    trace_only: bool,
    out_dir: Path,
    freq_override_hz: int | None = None,
) -> list[str]:
    """Command prefix placed ahead of the tested program to launch the collector.

    Binds a fresh unguessable local scratch path and token to `out_dir` in the parent
    process (without touching disk until `launch` runs) so cleanup stays bound to this
    run even if the child exits before writing `launch.json`.
    """
    starter = _prologue("from weaveprof.engine import capture; capture._main()")
    flags = ["--trace-only"] if trace_only else []
    valid_freq = _positive_int(freq_override_hz)
    if valid_freq is not None:
        flags += ["--freq-hz", str(valid_freq)]
    scratch_path = _local_tmp_root().resolve() / f"{COLLECTOR_TMP_PREFIX}{secrets.token_hex(12)}"
    token = secrets.token_hex(16)
    _register_scratch(
        _ScratchRecord(
            path=scratch_path,
            token=token,
            out_dir=out_dir.resolve(),
            uid=os.getuid(),
            from_parent=True,
        )
    )
    flags += ["--collector-tmp", str(scratch_path), "--collector-token", token]
    return [
        sys.executable,
        "-I",
        "-c",
        starter,
        "--platform",
        platform.model_dump_json(),
        "--mode",
        mode.value,
        *flags,
        "--raw",
        str(out_dir / RAW_DIR),
        "--",
    ]


def _ensure_raw_dir(raw_dir: Path) -> None:
    """Ensure `raw_dir` is a real owner-only directory; refuse any symlink."""
    if raw_dir.is_symlink():
        raise PermissionError(f"refusing to use symlinked raw directory: {raw_dir}")
    if not os.path.lexists(raw_dir):
        raw_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = os.lstat(raw_dir)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"refusing to use non-directory raw path: {raw_dir}")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(raw_dir, flags)
    try:
        os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


def _write_no_follow(path: Path, text: str, mode: int = 0o600, excl: bool = False) -> None:
    """Write `text` to `path` without following symlinks."""
    if path.is_symlink():
        raise PermissionError(f"refusing to write through symlink: {path}")
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    flags |= os.O_EXCL if excl else os.O_TRUNC
    fd = os.open(path, flags, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), mode)
        handle.write(text)


def _create_collector_tmp(target: Path, token: str, out_dir: Path) -> _ScratchRecord:
    """Atomically create a private `0700` collector scratch dir and bind its identity.

    Uses `os.mkdir(target, 0o700)` so pre-existing paths or symlinks fail atomically,
    and protects every post-creation step so errors clean up the directory immediately.
    """
    if not _is_safe_scratch_path(target):
        raise PermissionError(f"refusing unsafe collector scratch path: {target}")
    os.mkdir(target, 0o700)
    try:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(target, flags)
        try:
            os.fchmod(fd, 0o700)
            st = os.fstat(fd)
        finally:
            os.close(fd)
        if not stat.S_ISDIR(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o700:
            raise PermissionError(f"collector scratch dir has unexpected mode: {target}")
        if st.st_uid != os.getuid():
            raise PermissionError(f"collector scratch dir has unexpected owner: {target}")
        canonical = target.resolve(strict=True)
        if canonical != target.parent.resolve(strict=True) / target.name:
            raise PermissionError(f"collector scratch dir resolved unexpectedly: {target}")
        out_canonical = out_dir.resolve()
        marker = {
            "token": token,
            "out_dir": str(out_canonical),
            "dev": st.st_dev,
            "ino": st.st_ino,
        }
        _write_no_follow(canonical / OWNER_FILE, json.dumps(marker), mode=0o600, excl=True)
        return _ScratchRecord(
            path=canonical,
            token=token,
            out_dir=out_canonical,
            uid=st.st_uid,
            dev=st.st_dev,
            ino=st.st_ino,
            from_parent=False,
        )
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise


def _read_owner_marker(owner_file: Path, expected_uid: int) -> dict[str, Any] | None:
    """Read `OWNER_FILE` without following symlinks and verify regular file + owner."""
    try:
        st = os.lstat(owner_file)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_uid != expected_uid:
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(owner_file, flags)
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            parsed = json.loads(handle.read())
    except (OSError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _verify_scratch(
    record: _ScratchRecord,
    *,
    after_rmtree: bool = False,
    expected_dev: int | None = None,
    expected_ino: int | None = None,
) -> tuple[Path, os.stat_result] | None:
    """Verify path safety, directory identity `(dev, ino)`, owner, mode `0700`, and run binding."""
    if not _is_safe_scratch_path(record.path):
        return None
    me = os.getuid()
    if record.uid != me:
        return None
    try:
        st = os.lstat(record.path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            return None
        if st.st_uid != me or stat.S_IMODE(st.st_mode) != 0o700:
            return None
        parent = record.path.parent.resolve(strict=True)
        canonical = record.path.resolve(strict=True)
    except OSError:
        return None
    if canonical != parent / record.path.name:
        return None
    want_dev = expected_dev if expected_dev is not None else record.dev
    want_ino = expected_ino if expected_ino is not None else record.ino
    if want_dev is not None and st.st_dev != want_dev:
        return None
    if want_ino is not None and st.st_ino != want_ino:
        return None
    if not after_rmtree:
        owner_file = canonical / OWNER_FILE
        if not os.path.lexists(owner_file):
            return None
        marker = _read_owner_marker(owner_file, me)
        if marker is None:
            return None
        if (
            marker.get("token") != record.token
            or marker.get("out_dir") != str(record.out_dir)
            or marker.get("dev") != st.st_dev
            or marker.get("ino") != st.st_ino
        ):
            return None
    return canonical, st


def _cleanup_collector_tmp(record: Any, sudo_cleanup: bool) -> None:
    """Remove a run-bound collector scratch directory after verifying identity, owner, and mode.

    Unregistered bare paths are never removed. Before any privileged `sudo -n rm -rf`
    fallback, directory identity `(dev, ino)`, mode `0700`, and owner are re-verified.
    """
    if not isinstance(record, _ScratchRecord):
        return
    verified = _verify_scratch(record)
    if verified is None:
        return
    canonical, st = verified
    shutil.rmtree(canonical, ignore_errors=True)
    if not sudo_cleanup or not os.path.lexists(canonical):
        return
    still_same = _verify_scratch(
        record, after_rmtree=True, expected_dev=st.st_dev, expected_ino=st.st_ino
    )
    if still_same is None:
        return
    sudo = shutil.which(_SUDO) or shutil.which("sudo")
    if not sudo:
        return
    try:
        subprocess.run(
            [sudo, "-n", "rm", "-rf", str(still_same[0])], capture_output=True, timeout=15
        )
    except (OSError, subprocess.SubprocessError):
        pass


def _read_launch_json(raw_dir: Path) -> dict[str, Any]:
    """Read `raw_dir/launch.json`, refusing any symlink on `raw_dir` or `launch.json`."""
    launch_file = raw_dir / LAUNCH_FILE
    if raw_dir.is_symlink() or launch_file.is_symlink():
        raise PermissionError(f"refusing to read symlinked launch record: {launch_file}")
    seen = json.loads(launch_file.read_text(encoding="utf-8"))
    if not isinstance(seen, dict):
        raise ValueError(f"invalid launch record in {launch_file}")
    return seen


def _try_read_launch_json(raw_dir: Path) -> dict[str, Any] | None:
    try:
        return _read_launch_json(raw_dir)
    except (OSError, ValueError, PermissionError):
        return None


def _read_scratch_handoff(raw_dir: Path, expected_uid: int) -> dict[str, Any] | None:
    """Read independent creation handoff `raw_dir/.scratch.json` without following symlinks."""
    handoff = raw_dir / SCRATCH_FILE
    try:
        if raw_dir.is_symlink() or not os.path.lexists(handoff):
            return None
        st = os.lstat(handoff)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_uid != expected_uid:
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(handoff, flags)
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            parsed = json.loads(handle.read())
    except (OSError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _resolve_scratch_for_cleanup(
    raw_dir: Path, out_dir: Path, *, consume: bool = True
) -> _ScratchRecord | None:
    """Resolve run-bound scratch record from parent registry and trusted creation handoff.

    Never lets an untrusted or corrupted `launch.json` overwrite a parent-bound record's
    path, token, or `(dev, ino)` identity.
    """
    out_key = out_dir.resolve()
    me = os.getuid()
    bound = _RUN_SCRATCH.pop(out_key, None) if consume else _RUN_SCRATCH.get(out_key)
    handoff = _read_scratch_handoff(raw_dir, me)
    h_dev = _nonneg_int(handoff.get("dev")) if handoff is not None else None
    h_ino = _nonneg_int(handoff.get("ino")) if handoff is not None else None
    if bound is not None:
        if (
            handoff is not None
            and handoff.get("path") == str(bound.path)
            and handoff.get("token") == bound.token
            and handoff.get("out_dir") == str(bound.out_dir)
            and h_dev is not None
            and h_ino is not None
        ):
            return replace(bound, dev=h_dev, ino=h_ino)
        return bound
    if (
        handoff is not None
        and isinstance(handoff.get("path"), str)
        and handoff["path"]
        and isinstance(handoff.get("token"), str)
        and handoff["token"]
        and handoff.get("out_dir") == str(out_key)
        and h_dev is not None
        and h_ino is not None
    ):
        return _ScratchRecord(
            path=Path(handoff["path"]),
            token=handoff["token"],
            out_dir=out_key,
            uid=me,
            dev=h_dev,
            ino=h_ino,
            from_parent=False,
        )
    seen = _try_read_launch_json(raw_dir)
    if seen is None:
        return None
    path_raw = seen.get("collector_tmp")
    token = seen.get("collector_tmp_token")
    dev = _nonneg_int(seen.get("collector_tmp_dev"))
    ino = _nonneg_int(seen.get("collector_tmp_ino"))
    if (
        isinstance(path_raw, str)
        and path_raw
        and isinstance(token, str)
        and token
        and dev is not None
        and ino is not None
    ):
        return _ScratchRecord(
            path=Path(path_raw),
            token=token,
            out_dir=out_key,
            uid=me,
            dev=dev,
            ino=ino,
            from_parent=False,
        )
    return None


def _capture_plan(
    vendor: Any,
    mode: HardwareMode,
    trace_only: bool,
    env: Mapping[str, str],
    raw_dir: Path,
    platform: Platform,
    devices: Sequence[tuple[int, str]],
    freq_override_hz: int | None,
    output_dir: Path,
) -> CapturePlan:
    """The one immutable collection decision this launch execs.

    A vendor that owns the decision answers `capture_plan` once. A vendor that only spells
    the two halves separately is asked once each, here in one call chain, and the pair is
    frozen into the same plan: nothing downstream asks again, so the command that runs and
    the environment it runs with cannot come from two different decisions.
    """
    planner = getattr(vendor, "capture_plan", None)
    if planner is not None:
        return planner(
            mode, trace_only, env, raw_dir, platform, devices,
            freq_override_hz=freq_override_hz, output_dir=output_dir,
        )
    command = vendor.collector_command(
        mode, trace_only, env, raw_dir, platform, devices,
        freq_override_hz=freq_override_hz, output_dir=output_dir,
    )
    extra_env = getattr(vendor, "collector_environment", None)
    environment: Mapping[str, str] = {}
    if extra_env is not None:
        env_kwargs: dict[str, Any] = {"output_dir": output_dir}
        parameters = inspect.signature(extra_env).parameters
        if "freq_override_hz" in parameters or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        ):
            env_kwargs["freq_override_hz"] = freq_override_hz
        environment = extra_env(mode, trace_only, env, raw_dir, platform, devices, **env_kwargs)
    return CapturePlan(
        command=tuple(command),
        environment=dict(environment),
        devices=tuple(devices),
        mode=mode,
        freq_hz=freq_override_hz,
        output_id=str(output_dir),
    )


def launch(
    platform: Platform,
    mode: HardwareMode,
    trace_only: bool,
    raw_dir: Path,
    command: Sequence[str],
    freq_override_hz: int | None = None,
    collector_tmp: Path | None = None,
    collector_token: str | None = None,
) -> NoReturn:
    """Inside the run (after `wrap`): start the vendor's collector around `command`.

    Directs collector output into a private local `0700` scratch directory via CLI
    flags (so elevated `sudo` runs stay on local storage even under `env_reset` and
    restricted `sudoers`). Non-elevated runs also set `TMPDIR` to that scratch dir
    for the collector while restoring the tested program's original `TMPDIR`. Elevated
    `sudo` runs clear `TMPDIR` for the collector and restore the tested program's full
    original environment from a 0600 file via `_restore_env`.
    """
    _ensure_raw_dir(raw_dir)
    vendor = vendor_of(platform)
    hardware_asked = mode != HardwareMode.OFF and not trace_only
    devices = vendor.hardware_devices(os.environ) if hardware_asked else []
    hardware = hardware_asked and bool(devices)
    elevate = hardware and mode == HardwareMode.SUDO and os.geteuid() != 0
    valid_override = _positive_int(freq_override_hz)
    scratch_target = (
        collector_tmp
        if collector_tmp is not None
        else _local_tmp_root().resolve() / f"{COLLECTOR_TMP_PREFIX}{secrets.token_hex(12)}"
    )
    token = collector_token or secrets.token_hex(16)
    scratch = _create_collector_tmp(scratch_target, token, raw_dir.parent)
    try:
        handoff = {
            "path": str(scratch.path),
            "token": scratch.token,
            "out_dir": str(scratch.out_dir),
            "dev": scratch.dev,
            "ino": scratch.ino,
        }
        _write_no_follow(raw_dir / SCRATCH_FILE, json.dumps(handoff), mode=0o600, excl=True)
        orig_env = dict(os.environ)
        orig_env.pop("SUDO_USER", None)
        # One decision, made once: the command and the collector environment are two halves
        # of the same immutable plan, so a vendor that arms an in-process sampling tool can
        # never drop its own counter flag for a plan that did not arm the tool.
        plan = _capture_plan(
            vendor, mode, trace_only, orig_env, raw_dir, platform, devices, valid_override,
            scratch.path,
        )
        collector = list(plan.command)
        frequency_hz: int | None = None
        if hardware:
            if plan.configured_interval_ns is not None:
                frequency_hz = plan.freq_hz
            elif hasattr(vendor, "effective_frequency_hz"):
                frequency_hz = vendor.effective_frequency_hz(
                    platform, devices, orig_env, valid_override
                )
            else:
                frequency_hz = valid_override or platform.metric_frequency_hz
        restore = _prologue("from weaveprof.engine import capture; capture._restore_env()")
        if elevate:
            env_file = raw_dir / ENV_FILE
            _write_no_follow(env_file, json.dumps(orig_env), mode=0o600, excl=True)
            program = [
                sys.executable,
                "-I",
                "-c",
                restore,
                "--env",
                str(env_file),
                "--keep",
                ",".join(vendor.collector_variables),
                "--",
                *command,
            ]
            collector_env = {k: v for k, v in orig_env.items() if k != "TMPDIR"}
        else:
            tmpdir_flags = (
                ["--tmpdir", orig_env["TMPDIR"]] if "TMPDIR" in orig_env else ["--unset-tmpdir"]
            )
            program = [
                sys.executable,
                "-I",
                "-c",
                restore,
                *tmpdir_flags,
                "--",
                *command,
            ]
            collector_env = {**orig_env, "TMPDIR": str(scratch.path)}
        collector_env.update(plan.environment)
        seen = {
            "visible_devices": orig_env.get(vendor.devices_variable),
            "hardware_devices": devices,
            "mode": mode.value if hardware else HardwareMode.OFF.value,
            "frequency_hz": frequency_hz,
            "collector_tmp": str(scratch.path),
            "collector_tmp_dev": scratch.dev,
            "collector_tmp_ino": scratch.ino,
            "collector_tmp_token": scratch.token,
            "collector": collector,
            "capture_plan": {
                "command": list(plan.command),
                "environment": dict(plan.environment),
                "devices": [list(d) for d in plan.devices],
                "mode": plan.mode.value,
                "freq_hz": plan.freq_hz,
                "configured_interval_ns": plan.configured_interval_ns,
                "output_id": plan.output_id,
            },
        }
        _write_no_follow(raw_dir / LAUNCH_FILE, json.dumps(seen, indent=1), mode=0o600)
        os.execvpe(collector[0], [*collector, *program], collector_env)
    except BaseException:
        _cleanup_collector_tmp(scratch, sudo_cleanup=False)
        raise


def _restore_env(argv: Sequence[str] | None = None) -> NoReturn:
    """Restore the tested program's environment (full under sudo, or TMPDIR only) and exec it."""
    args = list(sys.argv[1:] if argv is None else argv)
    end = args.index("--")
    head, command = args[:end], args[end + 1 :]
    if head == ["--unset-tmpdir"]:
        env = dict(os.environ)
        env.pop("TMPDIR", None)
        os.execvpe(command[0], command, env)
    options = dict(zip(head[::2], head[1::2], strict=True))
    if "--tmpdir" in options:
        env = dict(os.environ)
        env["TMPDIR"] = options["--tmpdir"]
        os.execvpe(command[0], command, env)
    path = Path(options["--env"])
    env = json.loads(path.read_text())
    path.unlink()
    os.execvpe(command[0], command, injected(env, os.environ, options["--keep"].split(",")))


def injected(
    env: dict[str, str], collector_env: Mapping[str, str], keep: Sequence[str]
) -> dict[str, str]:
    """Merge the run's environment with collector-injected variables (prefix ends in `_`)."""
    found = dict(env)
    for name, value in collector_env.items():
        if any(name.startswith(k) if k.endswith("_") else name == k for k in keep if k):
            both = name == "LD_PRELOAD" and env.get(name)
            found[name] = f"{value} {env[name]}" if both else value
    return found


def _run_process_targets(out_dir: Path) -> list[tuple[str, int]]:
    """The run's own processes as `(GPU UUID, pid)` pairs, from the helper result.json
    each wrote. A backend that aligns dispatch-level views uses these to prove the
    capture belongs to THESE processes on THESE cards. A process that named no card is
    still listed (with an empty UUID) so the reader can refuse an unverifiable identity
    rather than silently drop it.

    A `process-*` directory makes this a production capture, so every one of them must
    yield a readable, well-typed identity: a missing, corrupt, or non-int `pid` result
    raises instead of being skipped. Dropping it would shrink the verified target set
    (or empty it), and an empty set degrades the reader to a device-only intersection
    that another process's report on the same card passes."""
    proc_dirs = sorted(out_dir.glob("process-*"))
    targets: list[tuple[str, int]] = []
    for proc_dir in proc_dirs:
        result_file = proc_dir / "result.json"
        if not result_file.is_file():
            raise ValueError(
                f"{proc_dir.name}: the target process wrote no result.json, so its "
                "(device, pid) identity cannot be verified against the capture"
            )
        try:
            result = json.loads(result_file.read_text())
        except (OSError, ValueError) as error:
            raise ValueError(
                f"{proc_dir.name}: the target process result.json is unreadable or corrupt "
                f"({error}), so its (device, pid) identity cannot be verified"
            ) from error
        if not isinstance(result, dict):
            raise ValueError(
                f"{proc_dir.name}: the target process result.json is not a JSON object, "
                "so its (device, pid) identity cannot be verified"
            )
        pid = result.get("pid")
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            raise ValueError(
                f"{proc_dir.name}: the target process pid {pid!r} is not a positive int, "
                "so its (device, pid) identity cannot be verified against the capture"
            )
        device = result.get("device")
        uuid = device.get("uuid") if isinstance(device, dict) else None
        targets.append((str(uuid) if isinstance(uuid, str) else "", pid))
    if proc_dirs and not targets:
        raise ValueError(
            f"{out_dir}: {len(proc_dirs)} target process directories but no verified "
            "(device, pid) identity"
        )
    return targets


def read(platform: Platform, out_dir: Path, sudo_cleanup: bool = False) -> CaptureData:
    """Read kernel windows and hardware metrics, then remove raw and collector scratch dirs.

    The run's own process identities (UUID, pid) are read from its helper results and
    handed to the backend so a dispatch-level alignment can verify the capture is this
    run's, not another process's on the same device.
    """
    raw_dir = out_dir / RAW_DIR
    try:
        seen = _read_launch_json(raw_dir)
        devices = [tuple(d) for d in seen.get("hardware_devices", [])]
        kwargs: dict[str, Any] = {}
        freq = _positive_int(seen.get("frequency_hz"))
        if freq is not None:
            kwargs["frequency_hz"] = freq
        record = _resolve_scratch_for_cleanup(raw_dir, out_dir, consume=False)
        if record is not None:
            verified = _verify_scratch(record)
            if verified is not None:
                kwargs["output_dir"] = verified[0]
        data = vendor_of(platform).read(
            raw_dir, platform, seen.get("visible_devices"), devices,
            targets=_run_process_targets(out_dir), **kwargs
        )
        plan = seen.get("capture_plan")
        interval = (
            _positive_int(plan.get("configured_interval_ns")) if isinstance(plan, Mapping) else None
        )
        if interval is not None and data.hardware is not None:
            hw = data.hardware
            meta = {**hw.metadata, "configured_interval_ns": interval}
            data = replace(data, hardware=replace(hw, metadata=meta))
        return data
    finally:
        _cleanup_raw(raw_dir, out_dir, sudo_cleanup)


def _cleanup_raw(raw_dir: Path, out_dir: Path, sudo_cleanup: bool) -> None:
    record = _resolve_scratch_for_cleanup(raw_dir, out_dir, consume=True)
    try:
        shutil.rmtree(raw_dir, ignore_errors=True)
        if not sudo_cleanup or not os.path.lexists(raw_dir):
            return
        if raw_dir.is_symlink() or raw_dir.resolve() != (out_dir.resolve() / RAW_DIR):
            return
        sudo = shutil.which(_SUDO) or shutil.which("sudo")
        if not sudo:
            return
        try:
            subprocess.run([sudo, "-n", "rm", "-rf", str(raw_dir)], capture_output=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            pass
    finally:
        if record is not None:
            _cleanup_collector_tmp(record, sudo_cleanup)


def collector_used(platform: Platform, out_dir: Path) -> dict[str, str | None] | None:
    """Return the collector path and version recorded by the launcher before cleanup."""
    seen = _try_read_launch_json(out_dir / RAW_DIR)
    if seen is None:
        return None
    collector = seen.get("collector") or []
    if not collector:
        return None
    program = collector[0]
    if Path(program).name == "sudo":
        program = next(
            (arg for arg in collector[1:] if not arg.startswith("-") and "=" not in arg),
            program,
        )
    return {"path": program, "version": vendor_of(platform).program_version(program)}


def match_processes(data: CaptureData, processes: Sequence[dict]) -> dict[int, dict]:
    """Match each traced PID to its device info from helper result.json."""
    by_pid = {int(p["pid"]): p for p in processes if "pid" in p}
    found = {}
    for pid in sorted(set(data.kernels["pid"].tolist())):
        mine = data.kernels[data.kernels["pid"] == pid]
        devices = sorted(set(mine["device"].tolist()))
        found[pid] = {
            "device": by_pid.get(pid, {}).get("device"),
            "trace_devices": devices,
            "one_device": len(devices) == 1,
            "kernels": len(mine),
        }
    return found


_SAMPLE_NAME_LIMIT = 3
_SAMPLE_NAME_CHARS = 120


def launch_diagnostics(
    data: CaptureData, mangled: str, expected_pids: Sequence[int]
) -> dict[int, dict[str, Any]]:
    """Per-PID pre-filter trace diagnostics distinguishing missing capture vs symbol mismatch."""
    kernels = data.kernels
    named = {i for i, sym in enumerate(data.mangled) if sym == mangled}
    trace_pids = {int(p) for p in kernels["pid"].tolist()}
    all_pids = sorted({int(p) for p in expected_pids} | trace_pids)
    out: dict[int, dict[str, Any]] = {}
    for pid in all_pids:
        mine = kernels[kernels["pid"] == pid]
        total = int(len(mine))
        seen = pid in trace_pids
        matched = int(np.isin(mine["name"], list(named)).sum()) if total and named else 0
        devices = (
            sorted({int(d) for d in mine["device"].tolist()})
            if total and "device" in (mine.dtype.names or ())
            else []
        )
        row: dict[str, Any] = {
            "seen_in_trace": seen,
            "total_kernels": total,
            "matched_kernels": matched,
            "trace_devices": devices,
        }
        if total > 0 and matched == 0:
            samples: list[str] = []
            seen_names: set[str] = set()
            for idx in mine["name"].tolist():
                i = int(idx)
                sym = (
                    data.mangled[i]
                    if 0 <= i < len(data.mangled) and data.mangled[i]
                    else (data.names[i] if 0 <= i < len(data.names) and data.names[i] else f"#{i}")
                )
                short = str(sym)[:_SAMPLE_NAME_CHARS]
                if short not in seen_names:
                    seen_names.add(short)
                    samples.append(short)
                    if len(samples) >= _SAMPLE_NAME_LIMIT:
                        break
            row["sample_names"] = samples
        out[pid] = row
    return out


def _named_launches(data: CaptureData, mangled: str, pid: int, device: int | None) -> Any:
    """One process's launches of `mangled`, narrowed to `device` whenever it is known.

    The one `(PID, device)` rule of launch attribution: a known device is always filtered
    on, even when every launch of the symbol sits on one other device, so a process that
    declares device 0 is never handed device 1's work. An unknown device is attributed
    only when the PID's launches all sit on one device; otherwise nothing is attributed
    rather than another device's work.
    """
    named = [i for i, name in enumerate(data.mangled) if name == mangled]
    mine = data.kernels[np.isin(data.kernels["name"], named) & (data.kernels["pid"] == pid)]
    if len(mine) and "device" in (mine.dtype.names or ()):
        if device is not None:
            mine = mine[mine["device"] == int(device)]
        elif len(np.unique(mine["device"])) > 1:
            return mine[:0]
    return mine


def process_durations(
    data: CaptureData, mangled: str, pid: int, device: int | None = None
) -> Any:
    """Durations (ns) of one process's launches of `mangled`, in trace order."""
    mine = _named_launches(data, mangled, pid, device)
    return mine["end"] - mine["start"]


def profiled_launches(data: CaptureData, mangled: str, pids: Sequence[int]) -> dict[int, Any]:
    """Per process: durations (ns) of the profiled kernel launches in the traced range."""
    return {pid: process_durations(data, mangled, pid) for pid in sorted(set(pids))}


def profiled_windows(
    data: CaptureData, mangled: str, pid: int, device: int | None = None
) -> list[tuple[int, int]]:
    """Chronological `(start_ns, end_ns)` windows for one process's launches of `mangled`."""
    mine = np.sort(_named_launches(data, mangled, pid, device), order="start")
    return [(int(s), int(e)) for s, e in zip(mine["start"], mine["end"], strict=True)]


def available(platform: Platform, mode: HardwareMode) -> tuple[bool, str]:
    """Check whether `mode` is ready on this machine right now, without running `sudo`."""
    return vendor_of(platform).available(mode, platform)


def check_metric_set(platform: Platform) -> dict[str, Any]:
    """Check whether the vendor's collector supports `platform.metric_set`, without `sudo`."""
    vendor = vendor_of(platform)
    checker = getattr(vendor, "check_metric_set", None)
    if not callable(checker):
        return {
            "name": platform.metric_set,
            "supported": None,
            "why": "metric set check not supported by vendor",
        }
    return checker(platform)


def _main(argv: Sequence[str] | None = None) -> NoReturn:
    """Entry point invoked by `command_prefix` inside the run."""
    args = list(sys.argv[1:] if argv is None else argv)
    end = args.index("--")
    options, command = args[:end], args[end + 1 :]
    value: dict[str, str] = {}
    trace_only = False
    i = 0
    while i < len(options):
        opt = options[i]
        if opt == "--trace-only":
            trace_only = True
            i += 1
        elif opt in _VALUED and i + 1 < len(options):
            value[opt] = options[i + 1]
            i += 2
        else:
            i += 1
    freq_raw = value.get("--freq-hz")
    freq_override = int(freq_raw) if freq_raw is not None else None
    tmp_raw = value.get("--collector-tmp")
    launch(
        Platform.model_validate_json(value["--platform"]),
        HardwareMode(value["--mode"]),
        trace_only,
        Path(value["--raw"]),
        command,
        freq_override_hz=freq_override,
        collector_tmp=Path(tmp_raw) if tmp_raw is not None else None,
        collector_token=value.get("--collector-token"),
    )
