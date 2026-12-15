"""The run-once helper without a GPU: its order of work against a stand-in for
the C core, how it describes outputs, serialized profiler marking, header discovery,
and failure handling."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from weaveprof import runonce
from weaveprof.formats import records
from weaveprof.runonce import RunOnceError


class FakeCore:
    """Records what the helper asks of the C core, in order."""

    def __init__(self, fail_sync_at=None):
        self.done = []
        self.fail_sync_at = fail_sync_at

    def open(self):
        self.done.append("open")
        return {"ordinal": 0, "uuid": "ab" * 16, "pci_bus": "0000:18:00.0"}

    def sync(self, context):
        self.done.append("sync")
        if context == self.fail_sync_at:
            raise RunOnceError(f"{context}: the device reported an error")

    def base(self):
        return records.BASE

    def map(self, nbytes):
        self.done.append(f"map {nbytes}")

    def zero(self):
        self.done.append("zero")

    def mark(self, start):
        self.done.append("mark start" if start else "mark stop")

    def read(self, nbytes):
        self.done.append(f"read {nbytes}")
        return bytes(range(nbytes))

    def copy(self, host, pointer, nbytes):
        self.done.append(f"copy {pointer:#x} {nbytes}")
        host[:nbytes] = bytes([pointer & 0xFF]) * nbytes

    def unmap(self):
        self.done.append("unmap")


class Tensor:
    """What the helper reads from a torch tensor."""

    def __init__(self, pointer, shape, size=4, contiguous=True, dtype="torch.float32"):
        self.pointer, self.shape, self.size = pointer, shape, size
        self.contiguous, self.dtype, self.is_cuda = contiguous, dtype, True

    def data_ptr(self):
        return self.pointer

    def is_contiguous(self):
        return self.contiguous

    def element_size(self):
        return self.size

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n


@pytest.fixture(autouse=True)
def one_run_per_test(monkeypatch):
    """wp.run runs once per process; each test is a process of its own here."""
    monkeypatch.setattr(runonce, "_ran", False)


@pytest.fixture
def planned(tmp_path, monkeypatch):
    """Write a plan, point the helper at it, and give it a fake core."""

    def make(core=None, **fields):
        plan = {"calls": 5, "out_dir": str(tmp_path / "out"), "lib_dir": str(tmp_path / "lib")}
        plan.update(fields)
        (tmp_path / "plan.json").write_text(json.dumps(plan))
        monkeypatch.setenv(runonce.PLAN, str(tmp_path / "plan.json"))
        core = core or FakeCore()
        monkeypatch.setattr(runonce, "_core", lambda lib_dir: core)
        return core

    return make


def result_of(tmp_path):
    (directory,) = (tmp_path / "out").glob("process-*")
    return directory, json.loads((directory / "result.json").read_text())


def test_without_a_plan_it_says_to_call_profile(monkeypatch):
    monkeypatch.delenv(runonce.PLAN, raising=False)
    with pytest.raises(RunOnceError, match="call profile"):
        runonce.run(lambda: None, outputs={})


def test_the_original_build_calls_and_saves_without_a_buffer(planned, tmp_path):
    core = planned(save_outputs=[4, 5])
    calls = []
    runonce.run(lambda: calls.append(1), outputs={"C": Tensor(0x1234, [2, 3])})
    assert len(calls) == 5
    assert not any(step.startswith(("map", "zero", "mark", "read")) for step in core.done)
    directory, result = result_of(tmp_path)
    assert len(result["call_us"]) == 5 and sorted(result["outputs"]) == ["4", "5"]
    saved = result["outputs"]["4"]["C"]
    assert saved == {"file": "C.4.bin", "dtype": "torch.float32", "shape": [2, 3], "bytes": 24}
    assert (directory / "C.4.bin").read_bytes() == b"\x34" * 24
    assert result["device"]["uuid"] == "ab" * 16 and "error" not in result


def test_the_instrumented_build_clears_before_every_call_and_keeps_one(planned, tmp_path):
    """The recorder counts launches from the last clear: clear before each call.
    The markers go around the chosen call only, inside the waits."""
    core = planned(calls=5, buffer_bytes=64, record_call=4, mark_calls=[4, 4])
    runonce.run(lambda: core.done.append("call"), outputs={})
    assert core.done[:3] == ["open", "sync", "map 64"]
    fourth = core.done.index("mark start") - 2
    assert core.done[fourth : fourth + 7] == [
        "zero",
        "sync",
        "mark start",
        "call",
        "sync",
        "mark stop",
        "read 64",
    ]
    assert core.done.count("zero") == 5 and core.done.count("call") == 5
    assert core.done[-1] == "unmap"
    directory, result = result_of(tmp_path)
    assert (directory / "records.bin").read_bytes() == bytes(range(64))
    assert result["records"] == {"file": "records.bin", "after_call": 4, "bytes": 64}
    assert result["buffer_at"] == hex(records.BASE)


def test_the_markers_can_go_around_a_range_of_calls(planned):
    """The timed runs trace every timed call (UI 1.5, 1.7): one start before the first,
    one stop after the last, each inside the waits around its call."""
    core = planned(calls=5, mark_calls=[2, 4])
    runonce.run(lambda: core.done.append("call"), outputs={})
    steps = [s for s in core.done if s in ("call", "mark start", "mark stop")]
    assert steps == ["call", "mark start", "call", "call", "call", "mark stop", "call"]
    start, stop = core.done.index("mark start"), core.done.index("mark stop")
    assert core.done[start - 1] == "sync" and core.done[stop - 1] == "sync"


def test_an_error_left_before_wp_run_points_at_rule_3(planned, tmp_path):
    message = (
        "a CUDA error was already there when wp.run started: was the tested kernel "
        "launched outside `call`? (UI 1.2 rule 3)"
    )
    planned(FakeCore(fail_sync_at=message))
    with pytest.raises(RunOnceError, match="outside `call`"):
        runonce.run(lambda: None, outputs={})
    _, result = result_of(tmp_path)
    assert "outside `call`" in result["error"] and result["call_us"] == []


def test_a_failing_call_is_written_down_and_raised(planned, tmp_path):
    core = planned(buffer_bytes=64)

    def call():
        raise ValueError("kernel launch failed")

    with pytest.raises(ValueError):
        runonce.run(call, outputs={})
    _, result = result_of(tmp_path)
    assert result["error"] == "ValueError: kernel launch failed"
    assert core.done[-1] == "unmap"


def test_outputs_are_torch_tensors_or_cuda_arrays():
    class CudaArray:
        __cuda_array_interface__ = {"data": (0x99, False), "shape": (4, 5), "typestr": "<f2"}

    assert runonce._describe("x", CudaArray()) == (0x99, 40, "<f2", [4, 5])
    bf16 = Tensor(0x10, [8], size=2, dtype="torch.bfloat16")
    assert runonce._describe("y", bf16) == (0x10, 16, "torch.bfloat16", [8])


@pytest.mark.parametrize(
    ("array", "message"),
    [
        (Tensor(0x10, [8], contiguous=False), "not contiguous"),
        (
            type(
                "Strided",
                (),
                {
                    "__cuda_array_interface__": {
                        "data": (1, False),
                        "shape": (2, 2),
                        "typestr": "<f4",
                        "strides": (4, 8),
                    }
                },
            )(),
            "not contiguous",
        ),
        (object(), "neither a torch tensor"),
    ],
)
def test_outputs_it_cannot_save_are_refused_by_name(array, message):
    with pytest.raises(RunOnceError, match=message):
        runonce._describe("z", array)


def test_the_c_core_and_the_recorder_agree_on_the_address():
    source = runonce._SOURCE.read_text()
    (base,) = re.findall(r"^#define WP_BASE (0x[0-9a-fA-F]+)ULL", source, flags=re.MULTILINE)
    assert int(base, 16) == records.BASE


def test_compiling_without_a_compiler_says_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(runonce.shutil, "which", lambda name: None)
    with pytest.raises(RunOnceError, match="no C compiler"):
        runonce.build(tmp_path / "lib")
    assert not (tmp_path / "lib").exists()


@pytest.mark.parametrize("name", ["../C", "a/b", ".hidden", "", "C D", "x\\y"])
def test_an_output_name_that_cannot_be_a_file_name_is_refused(planned, tmp_path, name):
    core = planned()
    with pytest.raises(RunOnceError, match="cannot be file names"):
        runonce.run(lambda: None, outputs={name: Tensor(0x10, [1])})
    assert core.done == [] and not (tmp_path / "out").exists()


@pytest.mark.parametrize("name", ["C", "y_out", "attn-0", "v1.2", "_x"])
def test_ordinary_output_names_are_file_names(planned, tmp_path, name):
    planned(calls=4, save_outputs=[4])
    runonce.run(lambda: None, outputs={name: Tensor(0x10, [1])})
    directory, result = result_of(tmp_path)
    assert (directory / f"{name}.4.bin").is_file() and result["outputs"]["4"][name]["file"]


def test_a_second_wp_run_in_one_process_is_refused(planned):
    planned(calls=1)
    runonce.run(lambda: None, outputs={})
    with pytest.raises(RunOnceError, match="second time"):
        runonce.run(lambda: None, outputs={})


def test_the_include_directory_needs_both_headers(tmp_path, monkeypatch):
    conda = tmp_path / "conda" / "targets" / "x86_64-linux" / "include"
    conda.mkdir(parents=True)
    (conda / "cuda.h").write_text("")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "conda"))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(runonce.shutil, "which", lambda name: None)
    monkeypatch.setattr(runonce, "Path", _NoDefault(runonce.Path))
    assert runonce._cuda_include() is None
    (conda / "cudaProfiler.h").write_text("")
    assert runonce._cuda_include() == conda


def test_cuda_include_supports_arm64_and_sbsa_targets(tmp_path, monkeypatch):
    root = tmp_path / "cuda"
    x86 = root / "targets" / "x86_64-linux" / "include"
    sbsa = root / "targets" / "sbsa-linux" / "include"
    arm = root / "targets" / "aarch64-linux" / "include"
    for directory in (x86, arm):
        directory.mkdir(parents=True)
        (directory / "cuda.h").write_text("")
        (directory / "cudaProfiler.h").write_text("")
    monkeypatch.setenv("CUDA_HOME", str(root))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(runonce.shutil, "which", lambda name: None)
    monkeypatch.setattr(runonce, "Path", _NoDefault(runonce.Path))

    monkeypatch.setattr(runonce.platform, "machine", lambda: "aarch64")
    assert runonce._cuda_include() == arm

    sbsa.mkdir(parents=True)
    (sbsa / "cuda.h").write_text("")
    (sbsa / "cudaProfiler.h").write_text("")
    assert runonce._cuda_include() == sbsa

    monkeypatch.setattr(runonce.platform, "machine", lambda: "x86_64")
    assert runonce._cuda_include() == x86


def test_serialized_mark_creates_lock_and_barriers_across_sibling_processes(tmp_path):
    """Sibling processes serialize mark calls under mark.lock and synchronize via barriers."""
    out_root = tmp_path / "out"
    (out_root / "process-1").mkdir(parents=True)
    (out_root / "process-2").mkdir(parents=True)
    events = tmp_path / "events.log"
    plan = {"out_dir": str(out_root)}

    class RecordingCore:
        def mark(self, start: bool) -> None:
            pid = os.getpid()
            tag = "start" if start else "stop"
            with events.open("a") as fh:
                fh.write(f"enter {tag} {pid}\n")
                fh.flush()
                import time

                time.sleep(0.02)
                fh.write(f"exit {tag} {pid}\n")
                fh.flush()

    child = os.fork()
    if child == 0:
        try:
            runonce._serialized_mark(plan, RecordingCore(), True)
            runonce._serialized_mark(plan, RecordingCore(), False)
        finally:
            os._exit(0)
    try:
        runonce._serialized_mark(plan, RecordingCore(), True)
        runonce._serialized_mark(plan, RecordingCore(), False)
    finally:
        _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert (out_root / "mark.lock").is_file()
    assert len(list(out_root.glob("mark.start.*"))) == 2
    assert len(list(out_root.glob("mark.done.*"))) == 2
    lines = events.read_text().splitlines()
    # Each enter must be immediately followed by the matching exit (no overlapping mark calls).
    assert len(lines) == 8
    for i in range(0, 8, 2):
        _, tag_a, pid_a = lines[i].split()
        verb_b, tag_b, pid_b = lines[i + 1].split()
        assert verb_b == "exit" and tag_a == tag_b and pid_a == pid_b


def test_serialized_mark_fails_on_stop_and_start_barrier_timeout(tmp_path, monkeypatch):
    """Missing sibling processes must fail with RunOnceError instead of silently proceeding."""
    out_root = tmp_path / "out"
    (out_root / "process-1").mkdir(parents=True)
    (out_root / "process-2").mkdir(parents=True)
    plan = {"out_dir": str(out_root)}
    monkeypatch.setattr(runonce, "_MARK_TIMEOUT_S", 0.05)
    monkeypatch.setattr(runonce, "_MARK_POLL_S", 0.005)

    # Stop barrier timeout: peer 2 never finishes -> raises before calling core.mark(False).
    stop_core = FakeCore()
    with pytest.raises(RunOnceError, match=r"stop barrier \(1/2 arrived\)"):
        runonce._serialized_mark(plan, stop_core, False)
    assert stop_core.done == []

    # Start barrier timeout: peer 2 never starts -> raises instead of returning silently.
    start_core = FakeCore()
    with pytest.raises(RunOnceError, match=r"start barrier \(1/2 arrived\)"):
        runonce._serialized_mark(plan, start_core, True)
    assert start_core.done == ["mark start"]


def test_serialized_mark_fails_when_lock_acquisition_times_out(tmp_path, monkeypatch):
    """Lock contention past _MARK_TIMEOUT_S raises RunOnceError and never calls core.mark."""
    out_root = tmp_path / "out"
    (out_root / "process-1").mkdir(parents=True)
    plan = {"out_dir": str(out_root)}
    monkeypatch.setattr(runonce, "_MARK_TIMEOUT_S", 0.05)
    monkeypatch.setattr(runonce, "_MARK_POLL_S", 0.005)

    def busy(fd, op):
        raise BlockingIOError("lock held by sibling")

    monkeypatch.setattr(runonce.fcntl, "flock", busy)
    core = FakeCore()
    with pytest.raises(RunOnceError, match="acquiring profiler start lock"):
        runonce._serialized_mark(plan, core, True)
    assert core.done == []


def test_serialized_mark_waits_for_late_sibling_within_timeout(tmp_path, monkeypatch):
    """A sibling that arrives before the timeout unblocks both start and stop barriers."""
    import threading
    import time

    out_root = tmp_path / "out"
    (out_root / "process-1").mkdir(parents=True)
    (out_root / "process-2").mkdir(parents=True)
    plan = {"out_dir": str(out_root)}
    monkeypatch.setattr(runonce, "_MARK_TIMEOUT_S", 1.0)
    monkeypatch.setattr(runonce, "_MARK_POLL_S", 0.005)

    def arrive_late(prefix: str) -> None:
        time.sleep(0.04)
        (out_root / f"{prefix}.999999").touch()

    core = FakeCore()
    t_start = threading.Thread(target=arrive_late, args=("mark.start",))
    t_start.start()
    runonce._serialized_mark(plan, core, True)
    t_start.join()

    t_done = threading.Thread(target=arrive_late, args=("mark.done",))
    t_done.start()
    runonce._serialized_mark(plan, core, False)
    t_done.join()
    assert core.done == ["mark start", "mark stop"]


def test_default_mark_timeout_is_120s_and_plan_override_validates_inputs(monkeypatch):
    """Default mark timeout covers multi-GPU cold starts (120s) with 0.1s pacing;
    plan['mark_timeout_s'] > WEAVEPROF_MARK_TIMEOUT_S > 120s, capped at 600s."""
    monkeypatch.delenv(runonce.MARK_TIMEOUT_ENV, raising=False)
    assert runonce._MARK_TIMEOUT_S == 120.0
    assert runonce._MAX_MARK_TIMEOUT_S == 600.0
    assert runonce._MARK_SETTLE_S == 0.1
    assert runonce.MARK_TIMEOUT_ENV == "WEAVEPROF_MARK_TIMEOUT_S"
    assert runonce._mark_timeout({}) == 120.0
    assert runonce._mark_timeout({"mark_timeout_s": 30}) == 30.0
    assert runonce._mark_timeout({"mark_timeout_s": 0.25}) == 0.25
    assert runonce._mark_timeout({"mark_timeout_s": 600}) == 600.0
    assert runonce._mark_timeout({"mark_timeout_s": 601}) == 600.0
    assert runonce._mark_timeout({"mark_timeout_s": 9999.5}) == 600.0
    for bad in (
        None,
        0,
        -5,
        -0.1,
        -(10**400),
        10**400,
        True,
        False,
        "30",
        {},
        [],
        float("nan"),
        float("inf"),
        float("-inf"),
    ):
        assert runonce._mark_timeout({"mark_timeout_s": bad}) == 120.0

    # WEAVEPROF_MARK_TIMEOUT_S takes effect when plan does not provide a valid override,
    # clamps values > 600s to 600s, and ignores invalid strings.
    monkeypatch.setenv(runonce.MARK_TIMEOUT_ENV, "240")
    assert runonce._mark_timeout({}) == 240.0
    assert runonce._mark_timeout({"mark_timeout_s": 45}) == 45.0
    monkeypatch.setenv(runonce.MARK_TIMEOUT_ENV, " 900.5 ")
    assert runonce._mark_timeout({}) == 600.0
    for bad_env in ("", "   ", "0", "-10", "nan", "inf", "-inf", "1e400", "abc", "true"):
        monkeypatch.setenv(runonce.MARK_TIMEOUT_ENV, bad_env)
        assert runonce._mark_timeout({}) == 120.0


def test_plan_mark_timeout_override_applies_to_barrier_and_lock(tmp_path, monkeypatch):
    """plan['mark_timeout_s'] is forwarded to both _wait_barrier and _acquire_lock even
    when the module default _MARK_TIMEOUT_S remains at 120.0s, and timeout errors include
    pid, phase, waited_s, and arrived/expected diagnostics."""
    monkeypatch.delenv(runonce.MARK_TIMEOUT_ENV, raising=False)
    assert runonce._MARK_TIMEOUT_S == 120.0
    out_root = tmp_path / "out"
    (out_root / "process-1").mkdir(parents=True)
    (out_root / "process-2").mkdir(parents=True)
    plan = {"out_dir": str(out_root), "mark_timeout_s": 0.05}
    monkeypatch.setattr(runonce, "_MARK_POLL_S", 0.005)
    pid = os.getpid()

    # Barrier timeout uses plan override (0.05s -> formatted 0.1s) and includes pid/phase/waited_s.
    with pytest.raises(
        RunOnceError,
        match=(
            rf"timed out after 0\.1s.*stop barrier \(1/2 arrived\) "
            rf"\[pid={pid}, phase=stop, waited_s=[0-9]+\.[0-9]{{2}}\]"
        ),
    ):
        runonce._serialized_mark(plan, FakeCore(), False)

    # Lock timeout also uses plan override and includes pid/phase/waited_s.
    monkeypatch.setattr(
        runonce.fcntl, "flock", lambda fd, op: (_ for _ in ()).throw(BlockingIOError("held"))
    )
    with pytest.raises(
        RunOnceError,
        match=(
            rf"timed out after 0\.1s acquiring profiler start lock "
            rf"\[pid={pid}, phase=start, waited_s=[0-9]+\.[0-9]{{2}}\]"
        ),
    ):
        runonce._serialized_mark(plan, FakeCore(), True)


def test_run_writes_status_json_stages_through_lifecycle(tmp_path, monkeypatch):
    """wp.run persists lightweight process-<pid>/status.json across every lifecycle stage."""
    out_root = tmp_path / "run"
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "calls": 2,
                "save_outputs": [],
                "record_call": None,
                "mark_calls": [1, 2],
                "buffer_bytes": 1024,
                "out_dir": str(out_root),
                "lib_dir": str(tmp_path / "lib"),
            }
        )
    )
    monkeypatch.setenv(runonce.PLAN, str(plan_file))
    monkeypatch.setattr(runonce, "_ran", False)
    monkeypatch.setattr(runonce, "_core", lambda _dir: FakeCore())
    monkeypatch.setattr(runonce, "_MARK_SETTLE_S", 0.0)

    stages: list[str] = []
    real_write_status = runonce._write_status

    def spy_write_status(out: Path, stage: str) -> None:
        stages.append(stage)
        real_write_status(out, stage)

    monkeypatch.setattr(runonce, "_write_status", spy_write_status)

    runonce.run(lambda: None, {})

    assert stages == [
        "entered",
        "opened",
        "mapped",
        "call_1_mark_start",
        "call_1_exec",
        "call_2_exec",
        "call_2_mark_stop",
        "done",
    ]
    status = json.loads((out_root / f"process-{os.getpid()}" / "status.json").read_text())
    assert status == {"pid": os.getpid(), "stage": "done"}

    # If a call fails mid-execution, status.json retains the stage where execution stopped.
    monkeypatch.setattr(runonce, "_ran", False)
    stages.clear()

    def boom():
        raise RuntimeError("boom in call")

    with pytest.raises(RuntimeError, match="boom in call"):
        runonce.run(boom, {})
    status_fail = json.loads((out_root / f"process-{os.getpid()}" / "status.json").read_text())
    assert status_fail == {"pid": os.getpid(), "stage": "call_1_exec"}


def test_wait_barrier_uses_adaptive_fast_polling_and_clamps_deadline_sleep(tmp_path, monkeypatch):
    """_wait_barrier polls at _MARK_FAST_POLL_S for the first _MARK_FAST_WINDOW_S, backs off to
    _MARK_POLL_S afterward, clamps sleep to remaining deadline, and wakes promptly on fast peers."""
    import threading
    import time

    assert runonce._MARK_FAST_POLL_S == 0.0002
    assert runonce._MARK_FAST_WINDOW_S == 0.05
    assert runonce._MARK_POLL_S == 0.005

    # 1. Deterministic adaptive schedule + deadline clamp (no wall-clock flakiness).
    out_root = tmp_path / "barrier"
    out_root.mkdir()
    (out_root / "mark.start.1").touch()
    now = [0.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(round(dt, 6))
        now[0] += dt

    monkeypatch.setattr(runonce.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(runonce.time, "sleep", fake_sleep)
    with pytest.raises(RunOnceError, match=r"start barrier \(1/2 arrived\)"):
        runonce._wait_barrier(out_root, "mark.start.*", expected=2, phase="start", timeout_s=0.062)
    assert sleeps[0] == runonce._MARK_FAST_POLL_S
    assert any(s == runonce._MARK_POLL_S for s in sleeps)
    assert sleeps[-1] <= runonce._MARK_POLL_S
    assert abs(sum(sleeps) - 0.062) < 1e-6

    # 2. Real fast peer arrival unblocks promptly under the fast window.
    monkeypatch.undo()
    live_root = tmp_path / "live"
    live_root.mkdir()
    (live_root / "mark.start.1").touch()

    def arrive_fast() -> None:
        time.sleep(0.002)
        (live_root / "mark.start.2").touch()

    t = threading.Thread(target=arrive_fast)
    t0 = time.monotonic()
    t.start()
    runonce._wait_barrier(live_root, "mark.start.*", expected=2, phase="start", timeout_s=1.0)
    elapsed = time.monotonic() - t0
    t.join()
    assert elapsed < 0.25


class _NoDefault:
    """Path, except that /usr/local/cuda does not exist: the test looks only at CUDA_HOME."""

    def __init__(self, path):
        self.path = path

    def __call__(self, *parts):
        if parts and str(parts[0]).startswith("/usr/local/cuda"):
            return self.path("/nonexistent-cuda")
        return self.path(*parts)


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_a_driver_without_a_function_is_reported_not_a_crash(tmp_path):
    """The C core against stand-in headers and a fake libcuda.so.1 that lacks
    cuCtxGetCurrent: opening it twice reports the missing function both times.
    Before the fix the core called into the library it had just closed."""
    data = Path(__file__).parent.parent / "data" / "runonce"
    library = "-shared" if sys.platform != "darwin" else "-dynamiclib"
    subprocess.run(
        ["cc", library, "-fPIC", "-o", str(tmp_path / "libcuda.so.1"), str(data / "fake_driver.c")],
        check=True,
    )
    program = tmp_path / "try_open"
    subprocess.run(
        [
            "cc",
            "-std=gnu99",
            f"-I{data}",
            "-o",
            str(program),
            str(data / "try_open.c"),
            str(runonce._SOURCE),
        ]
        + (["-ldl"] if sys.platform != "darwin" else []),
        check=True,
    )
    env = os.environ | {"LD_LIBRARY_PATH": str(tmp_path), "DYLD_LIBRARY_PATH": str(tmp_path)}
    done = subprocess.run([str(program)], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("libcuda.so.1 has no cuCtxGetCurrent") == 2
    assert "cuGetErrorName" not in done.stderr


def test_wp_run_sync_callback_runs_before_each_call_outside_timing(planned, tmp_path):
    """Optional `sync` callback runs before every `call` (not counted in call_us) and validates."""
    import time

    core = planned(calls=3, mark_calls=[2, 3])
    events: list[str] = []

    def barrier():
        events.append("sync_cb")
        core.done.append("sync_cb")
        time.sleep(0.01)

    def kernel_call():
        events.append("call")
        core.done.append("call")

    runonce.run(kernel_call, outputs={}, sync=barrier)
    assert events == ["sync_cb", "call", "sync_cb", "call", "sync_cb", "call"]
    # sync_cb runs after mark start on call 2, followed by core.sync before timing starts.
    m_start = core.done.index("mark start")
    assert core.done[m_start : m_start + 4] == ["mark start", "sync_cb", "sync", "call"]
    _, result = result_of(tmp_path)
    # 10 ms sleep in sync must NOT be billed to call_us.
    assert all(us < 5_000.0 for us in result["call_us"]), result["call_us"]


def test_wp_run_rejects_non_callable_sync(planned):
    planned(calls=1)
    with pytest.raises(RunOnceError, match="callable"):
        runonce.run(lambda: None, outputs={}, sync="not-callable")  # type: ignore[arg-type]
    # Failed validation must not consume the single-call guard.
    runonce.run(lambda: None, outputs={})


@pytest.mark.parametrize(
    "env_var",
    ["WORLD_SIZE", "LOCAL_WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS"],
)
def test_serialized_mark_reads_expected_processes_from_launcher_env(
    tmp_path, monkeypatch, env_var
):
    """Launcher env vars determine expected rank count even before sibling process-* dirs exist."""
    for var in runonce._WORLD_SIZE_ENVS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(env_var, "2")
    out_root = tmp_path / "out"
    (out_root / "process-1").mkdir(parents=True)  # sibling process-2 has NOT started yet!
    assert runonce._expected_processes(out_root) == 2

    plan = {"out_dir": str(out_root), "mark_timeout_s": 0.05}
    monkeypatch.setattr(runonce, "_MARK_POLL_S", 0.005)
    monkeypatch.setattr(runonce, "_MARK_SETTLE_S", 0.0)
    with pytest.raises(RunOnceError, match=r"start barrier \(1/2 arrived\)"):
        runonce._serialized_mark(plan, FakeCore(), True)


def test_expected_processes_falls_back_to_process_dirs_and_never_undercounts(tmp_path, monkeypatch):
    """Without valid launcher env vars, fallback to process-* count; never undercount observed."""
    for var in runonce._WORLD_SIZE_ENVS:
        monkeypatch.delenv(var, raising=False)
    out_root = tmp_path / "out"
    (out_root / "process-1").mkdir(parents=True)
    (out_root / "process-2").mkdir(parents=True)
    assert runonce._expected_processes(out_root) == 2

    # Invalid / non-positive env values are ignored.
    monkeypatch.setenv("WORLD_SIZE", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "abc")
    assert runonce._expected_processes(out_root) == 2

    # If a launcher sets SLURM_NTASKS=1 but 2 local process-* dirs exist, never undercount.
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.setenv("SLURM_NTASKS", "1")
    assert runonce._expected_processes(out_root) == 2
