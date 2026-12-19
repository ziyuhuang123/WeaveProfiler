"""The helper that `run_once.py` calls: `wp.run(call, outputs=...)`.

Responsible for: executing `call` according to the engine's plan inside the tested
process, synchronizing and timing each call, managing the fixed-address record buffer,
placing serialized collector start/stop markers across sibling processes, and saving
outputs and records.
Not responsible for: starting the process, `wrap`, or interpreting saved artifacts.

Reads its JSON plan from the environment variable `WEAVEPROF_RUNONCE`:
    calls          number of times to invoke `call`
    save_outputs   1-based call numbers after which to save outputs
    record_call    1-based call number after which to save `records.bin` (or null)
    mark_calls     [first, last] 1-based call bounds for profiler start/stop markers
    buffer_bytes   record buffer size in bytes (null for uninstrumented builds)
    out_dir        run output directory (each process writes `process-<pid>/result.json`)
    lib_dir        directory for the compiled `wp_runonce.c` shared library

Imports only the Python standard library because it runs inside the user's environment.
"""

import ctypes
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

PLAN = "WEAVEPROF_RUNONCE"
_SOURCE = Path(__file__).with_name("wp_runonce.c")
_OUTPUT_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")
_ran = False  # wp.run runs once per process
_active_core = None  # the _Core of the running wp.run, for buffer_ptr()
# Pluggable target-process backends: name -> builder(lib_dir); "default" is `build`'s own.
_BACKEND_BUILDERS: dict[str, Any] = {}


class RunOnceError(RuntimeError):
    """Error raised when the run-once helper cannot execute a planned step."""


def run(call: Callable[[], None], outputs: Mapping[str, Any]) -> None:
    """Execute `call` according to the engine's plan and persist per-process results.

    `call` must launch the target kernel with no synchronization, timing, or device
    selection of its own. `outputs` maps names to contiguous GPU arrays (PyTorch
    tensors or objects implementing `__cuda_array_interface__`).
    """
    global _ran
    if _ran:
        raise RunOnceError("wp.run was called a second time in this process; call it once")
    plan = _plan()
    bad = [name for name in outputs if not _OUTPUT_NAME.fullmatch(str(name))]
    if bad:
        raise RunOnceError(
            f"output names {bad} cannot be file names: use letters, digits, _ - and ., "
            "not starting with a dot"
        )
    _ran = True
    out = Path(plan["out_dir"]) / f"process-{os.getpid()}"
    out.mkdir(parents=True, exist_ok=True)
    _write_status(out, "entered")
    result: dict[str, Any] = {
        "pid": os.getpid(),
        "uid": os.getuid(),
        "euid": os.geteuid(),
        "call_us": [],
        "outputs": {},
    }
    core = None
    try:
        core = _core(Path(plan["lib_dir"]), plan.get("backend", "default"))
        global _active_core
        _active_core = core
        result["device"] = core.open()
        _write_status(out, "opened")
        core.sync(
            "a CUDA error was already there when wp.run started: was the tested kernel "
            "launched outside `call`? (UI 1.2 rule 3)"
        )
        if plan.get("buffer_bytes"):
            core.map(plan["buffer_bytes"])
            result["buffer_at"] = hex(core.base())
            _write_status(out, "mapped")
        for number in range(1, plan["calls"] + 1):
            _one_call(call, outputs, plan, core, out, number, result)
        _write_status(out, "done")
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            if core is not None:
                core.unmap()
        except RunOnceError as error:
            result.setdefault("error", f"{type(error).__name__}: {error}")
        (out / "result.json").write_text(json.dumps(result, indent=1))


_MARK_TIMEOUT_S = 120.0
_MAX_MARK_TIMEOUT_S = 600.0
MARK_TIMEOUT_ENV = "WEAVEPROF_MARK_TIMEOUT_S"
_MARK_FAST_POLL_S = 0.0002
_MARK_FAST_WINDOW_S = 0.05
_MARK_POLL_S = 0.005
_MARK_SETTLE_S = 0.1


def _write_status(out: Path, stage: str) -> None:
    """Persist lightweight per-process progress so hard crashes retain their last stage."""
    (out / "status.json").write_text(json.dumps({"pid": os.getpid(), "stage": stage}))


def _parse_timeout(raw: Any, *, allow_str: bool) -> float | None:
    """Parse a positive finite timeout (skipping bool, non-positive, NaN, inf, huge ints)."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        if raw <= 0:
            return None
        try:
            value = float(raw)
        except OverflowError:
            return None
        return value if math.isfinite(value) and value > 0 else None
    if allow_str and isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
        return value if math.isfinite(value) and value > 0 else None
    return None


def _mark_timeout(plan: Mapping[str, Any]) -> float:
    """Resolve mark timeout: plan['mark_timeout_s'] > WEAVEPROF_MARK_TIMEOUT_S > 120s (<=600s)."""
    value = _parse_timeout(plan.get("mark_timeout_s"), allow_str=False)
    if value is None:
        value = _parse_timeout(os.environ.get(MARK_TIMEOUT_ENV), allow_str=True)
    if value is None:
        return _MARK_TIMEOUT_S
    return min(value, _MAX_MARK_TIMEOUT_S)


def _wait_barrier(
    out_root: Path,
    pattern: str,
    expected: int,
    phase: str,
    timeout_s: float | None = None,
) -> None:
    """Wait until at least `expected` sibling marker files exist, or raise RunOnceError."""
    limit = _MARK_TIMEOUT_S if timeout_s is None else timeout_s
    began = time.monotonic()
    deadline = began + limit
    while True:
        arrived = len(list(out_root.glob(pattern)))
        if arrived >= expected:
            return
        now = time.monotonic()
        if now >= deadline:
            waited = now - began
            raise RunOnceError(
                f"timed out after {limit:.1f}s waiting for sibling processes "
                f"at profiler {phase} barrier ({arrived}/{expected} arrived) "
                f"[pid={os.getpid()}, phase={phase}, waited_s={waited:.2f}]"
            )
        step = _MARK_FAST_POLL_S if (now - began) < _MARK_FAST_WINDOW_S else _MARK_POLL_S
        time.sleep(min(step, max(0.0, deadline - now)))


def _acquire_lock(fd: int, phase: str, timeout_s: float | None = None) -> None:
    """Acquire an exclusive flock within `timeout_s`, or raise RunOnceError."""
    limit = _MARK_TIMEOUT_S if timeout_s is None else timeout_s
    began = time.monotonic()
    deadline = began + limit
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            now = time.monotonic()
            if now >= deadline:
                waited = now - began
                raise RunOnceError(
                    f"timed out after {limit:.1f}s acquiring profiler {phase} lock "
                    f"[pid={os.getpid()}, phase={phase}, waited_s={waited:.2f}]"
                ) from None
            time.sleep(_MARK_POLL_S)


def _serialized_mark(plan: dict, core: "_Core", start: bool) -> None:
    """Serialize cuProfilerStart/Stop across sibling processes to prevent CUPTI races."""
    out_root = Path(plan["out_dir"])
    lock_path = out_root / "mark.lock"
    expected = max(1, len(list(out_root.glob("process-*"))))
    phase = "start" if start else "stop"
    timeout_s = _mark_timeout(plan)
    if not start:
        (out_root / f"mark.done.{os.getpid()}").touch()
        _wait_barrier(out_root, "mark.done.*", expected, phase, timeout_s)
    with lock_path.open("a+") as lock_file:
        _acquire_lock(lock_file.fileno(), phase, timeout_s)
        try:
            core.mark(start)
            time.sleep(_MARK_SETTLE_S)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    if start:
        (out_root / f"mark.start.{os.getpid()}").touch()
        _wait_barrier(out_root, "mark.start.*", expected, phase, timeout_s)


def _one_call(call, outputs, plan, core, out: Path, number: int, result: dict) -> None:
    if plan.get("buffer_bytes"):
        core.zero()
    first, last = plan.get("mark_calls") or (None, None)
    core.sync(f"before call {number}")
    if number == first:
        _write_status(out, f"call_{number}_mark_start")
        _serialized_mark(plan, core, True)
    _write_status(out, f"call_{number}_exec")
    start = time.perf_counter_ns()
    call()
    core.sync(f"in call {number} (or did `call` switch to another GPU?)")
    took = time.perf_counter_ns() - start
    if number == last:
        _write_status(out, f"call_{number}_mark_stop")
        _serialized_mark(plan, core, False)
    result["call_us"].append(round(took / 1e3, 1))
    if number in plan.get("save_outputs", ()):
        result["outputs"][str(number)] = _save_outputs(outputs, core, out, number)
    if number == plan.get("record_call"):
        data = core.read(plan["buffer_bytes"])
        (out / "records.bin").write_bytes(data)
        result["records"] = {"file": "records.bin", "after_call": number, "bytes": len(data)}


def _plan() -> dict:
    path = os.environ.get(PLAN)
    if not path:
        raise RunOnceError(
            "wp.run only runs inside a run the engine started. Do not run run_once.py "
            "directly: call profile, whose first pass runs it unchanged (UI 1.1)."
        )
    return json.loads(Path(path).read_text())


def _save_outputs(outputs: Mapping[str, Any], core, out: Path, number: int) -> dict:
    saved = {}
    for name, array in outputs.items():
        pointer, nbytes, dtype, shape = _describe(name, array)
        host = ctypes.create_string_buffer(nbytes)
        core.copy(host, pointer, nbytes)
        file = f"{name}.{number}.bin"
        (out / file).write_bytes(host.raw)
        saved[name] = {"file": file, "dtype": dtype, "shape": shape, "bytes": nbytes}
    return saved


def _describe(name: str, array: Any) -> tuple[int, int, str, list[int]]:
    """Return `(device_ptr, nbytes, dtype_str, shape)` for a contiguous GPU output."""
    if hasattr(array, "data_ptr") and hasattr(array, "is_contiguous"):
        on_gpu = getattr(array, "is_cuda", True) is not False
        on_npu = getattr(array, "is_npu", False) is not False
        if not (on_gpu or on_npu):
            raise RunOnceError(f"output {name!r} is not on the GPU")
        if not array.is_contiguous():
            raise RunOnceError(f"output {name!r} is not contiguous; pass a contiguous array")
        nbytes = array.element_size() * array.numel()
        return array.data_ptr(), nbytes, str(array.dtype), list(array.shape)
    interface = getattr(array, "__cuda_array_interface__", None)
    if interface is None:
        raise RunOnceError(
            f"output {name!r} is neither a torch tensor nor an array with __cuda_array_interface__"
        )
    if interface.get("strides") is not None:
        raise RunOnceError(f"output {name!r} is not contiguous; pass a contiguous array")
    itemsize = int(interface["typestr"][2:])
    nbytes = itemsize * math.prod(interface["shape"])
    return interface["data"][0], nbytes, interface["typestr"], list(interface["shape"])


class _Core:
    """Thin ctypes wrapper around the compiled `wp_runonce.c` shared library."""

    def __init__(self, library: ctypes.CDLL) -> None:
        self.lib = library
        library.wp_error.restype = ctypes.c_char_p
        library.wp_base.restype = ctypes.c_ulonglong
        library.wp_map.argtypes = [ctypes.c_ulonglong]
        library.wp_read.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong]
        library.wp_copy.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong]

    def _check(self, code: int, context: str = "") -> None:
        if code != 0:
            what = self.lib.wp_error().decode(errors="replace")
            raise RunOnceError(f"{context}: {what}" if context else what)

    def open(self) -> dict:
        ordinal = ctypes.c_int()
        uuid, bus = ctypes.create_string_buffer(33), ctypes.create_string_buffer(32)
        self._check(self.lib.wp_open(ctypes.byref(ordinal), uuid, bus))
        return {
            "ordinal": ordinal.value,
            "uuid": uuid.value.decode(),
            "pci_bus": bus.value.decode(),
        }

    def sync(self, context: str) -> None:
        self._check(self.lib.wp_sync(), context)

    def base(self) -> int:
        return self.lib.wp_base()

    def map(self, nbytes: int) -> None:
        self._check(self.lib.wp_map(nbytes))

    def zero(self) -> None:
        self._check(self.lib.wp_zero())

    def mark(self, start: bool) -> None:
        self._check(self.lib.wp_mark(int(start)))

    def read(self, nbytes: int) -> bytes:
        host = ctypes.create_string_buffer(nbytes)
        self._check(self.lib.wp_read(host, 0, nbytes))
        return host.raw

    def copy(self, host, pointer: int, nbytes: int) -> None:
        self._check(self.lib.wp_copy(host, pointer, nbytes))

    def unmap(self) -> None:
        self._check(self.lib.wp_unmap())


def _core(lib_dir: Path, backend: str = "default") -> _Core:
    return _Core(ctypes.CDLL(str(build(lib_dir, backend))))


def buffer_ptr() -> int | None:
    """The real device address of the mapped record buffer, or None when unmapped.

    A host launch reads this to pass the buffer into the kernel (the buffer address is
    allocated by the device runtime, never a fixed constant).
    """
    core = _active_core
    if core is None:
        return None
    try:
        return int(core.base()) or None
    except RunOnceError:
        return None


def build(lib_dir: Path, backend: str = "default") -> Path:
    """Compile the backend's C core into `lib_dir` on first use using atomic rename."""
    if backend != "default":
        builder = _BACKEND_BUILDERS.get(backend)
        if builder is None:
            raise RunOnceError(f"unknown runonce backend {backend!r}")
        return builder(lib_dir)
    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    target = lib_dir / f"libwp_runonce-{digest}.so"
    if target.exists():
        return target
    compiler = c_compiler()
    include = _cuda_include()
    if compiler is None or include is None:
        raise RunOnceError(
            "cannot compile the helper's C core: "
            + (
                "no C compiler (CC, cc or gcc) on PATH"
                if compiler is None
                else "cuda.h and cudaProfiler.h not found together"
            )
            + "; it needs a C compiler and the CUDA toolkit's headers (set CUDA_HOME)"
        )
    lib_dir.mkdir(parents=True, exist_ok=True)
    partial = lib_dir / f".{target.name}.{os.getpid()}"
    command = [compiler, "-O2", "-std=gnu99", "-shared", "-fPIC", f"-I{include}", str(_SOURCE)]
    done = subprocess.run(command + ["-o", str(partial), "-ldl"], capture_output=True, text=True)
    if done.returncode != 0:
        raise RunOnceError(f"cannot compile the helper's C core: {done.stderr.strip()[-2000:]}")
    os.replace(partial, target)
    return target


def c_compilers() -> tuple[str, ...]:
    """Candidate C compilers in preference order: `$CC`, then `cc`, then `gcc`."""
    return tuple(dict.fromkeys([os.environ.get("CC") or "cc", "cc", "gcc"]))


def c_compiler() -> str | None:
    """Return the first candidate in `c_compilers()` found on PATH, or None."""
    for name in c_compilers():
        if found := shutil.which(name):
            return found
    return None


_ACL_SOURCE = Path(__file__).with_name("wp_runonce_acl.c")


def _build_acl(lib_dir: Path) -> Path:
    """Compile the ACL core (dlopen-based, no vendor headers) into `lib_dir`."""
    digest = hashlib.sha256(_ACL_SOURCE.read_bytes()).hexdigest()[:16]
    target = lib_dir / f"libwp_runonce-acl-{digest}.so"
    if target.exists():
        return target
    compiler = c_compiler()
    if compiler is None:
        raise RunOnceError(
            "cannot compile the ACL helper core: no C compiler (CC, cc or gcc) on PATH"
        )
    lib_dir.mkdir(parents=True, exist_ok=True)
    partial = lib_dir / f".{target.name}.{os.getpid()}"
    command = [compiler, "-O2", "-std=gnu99", "-shared", "-fPIC", str(_ACL_SOURCE)]
    done = subprocess.run(command + ["-o", str(partial), "-ldl"], capture_output=True, text=True)
    if done.returncode != 0:
        raise RunOnceError(f"cannot compile the ACL helper core: {done.stderr.strip()[-2000:]}")
    os.replace(partial, target)
    return target


_BACKEND_BUILDERS["acl"] = _build_acl


def _cuda_targets() -> tuple[str, ...]:
    """CUDA toolkit target subdirectories ordered for the current CPU architecture."""
    machine = platform.machine().lower()
    if machine in ("aarch64", "arm64"):
        return ("sbsa-linux", "aarch64-linux", "x86_64-linux")
    return ("x86_64-linux", "sbsa-linux", "aarch64-linux")


def _cuda_include() -> Path | None:
    """Locate the CUDA toolkit include directory containing `cuda.h` and `cudaProfiler.h`."""
    nvcc = shutil.which("nvcc")
    roots = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")]
    roots += [str(Path(nvcc).resolve().parent.parent) if nvcc else None, "/usr/local/cuda"]
    targets = _cuda_targets()
    for root in filter(None, roots):
        base = Path(root)
        for include in (base / "include", *(base / "targets" / t / "include" for t in targets)):
            if (include / "cuda.h").is_file() and (include / "cudaProfiler.h").is_file():
                return include
    return None
