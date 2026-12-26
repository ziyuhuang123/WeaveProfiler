"""The runner without a GPU: small programs stand in for the tested one."""

import gzip
import json
import os
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from weaveprof.engine import runner
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.run import RunSpec
from weaveprof.engine.model import RunPlan

# What a tested process does with the helper's plan, in the smallest form:
# write a result where the plan says, and print what it was given.
PROGRAM = """
import json, os, sys
plan = json.load(open(os.environ["WEAVEPROF_RUNONCE"]))
out = os.path.join(plan["out_dir"], f"process-{os.getpid()}")
os.makedirs(out)
json.dump({"pid": os.getpid(), "calls": plan["calls"]}, open(os.path.join(out, "result.json"), "w"))
for name in sys.argv[1:]:
    print(name, "=", os.environ.get(name))
import weaveprof.runonce, weaveprof
print("helper at", os.path.dirname(weaveprof.runonce.__file__))
try:
    import weaveprof.engine.formats
    print("engine importable")
except ImportError:
    print("engine not importable")
"""


@pytest.fixture
def copy(tmp_path):
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (source / "kernel.cu").write_text("// the kernel\n")
    (inputs / "run_once.py").write_text(PROGRAM)
    (inputs / "probe.json").write_text("{}")
    (inputs / "run.json").write_text("{}")
    return runner.make_copy(source, inputs, tmp_path / "work", "orig")


def spec(**fields):
    fields.setdefault("run", (sys.executable, "run_once.py", "HOME", "SECRET_API_KEY", "CUDA_X"))
    return RunSpec.model_validate(fields)


def test_copy_holds_the_source_and_the_input_files_but_not_the_two_json(copy):
    assert sorted(p.name for p in copy.iterdir()) == ["kernel.cu", "run_once.py"]
    assert (copy.parent / runner.MARK).is_file()


def test_an_input_file_named_like_a_source_file_is_refused(tmp_path):
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (source / "helper.py").write_text("")
    (inputs / "helper.py").write_text("")
    with pytest.raises(Rejected) as caught:
        runner.make_copy(source, inputs, tmp_path / "work", "orig")
    (problem,) = caught.value.problems
    assert problem.measured == {"names": ["helper.py"]} and problem.who == "agent"


def test_an_input_directory_inside_the_source_is_refused(tmp_path):
    (tmp_path / "src" / "in").mkdir(parents=True)
    with pytest.raises(Rejected, match="inside the source"):
        runner.make_copy(tmp_path / "src", tmp_path / "src" / "in", tmp_path / "work", "orig")


def test_a_probe_source_symlink_resolving_outside_the_copy_is_refused(tmp_path):
    """A source file declared in probe.json that symlinks outside the copy is refused."""
    outside = tmp_path / "outside"
    outside.mkdir()
    real = outside / "real.cu"
    original = b"// the user's real file: must never change\n"
    real.write_bytes(original)
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (source / "foo.cu").symlink_to(real)
    (inputs / "probe.json").write_text(json.dumps({"sources": {"foo.cu": "a" * 64}}))
    with pytest.raises(Rejected) as caught:
        runner.make_copy(source, inputs, tmp_path / "work", "orig")
    (problem,) = caught.value.problems
    assert problem.where == "foo.cu" and problem.who == "user"
    assert real.read_bytes() == original


def test_a_probe_source_escaping_through_a_linked_directory_is_refused(tmp_path):
    """A probe source reached through a linked directory pointing outside the copy is refused."""
    outside = tmp_path / "outside"
    outside.mkdir()
    real = outside / "foo.cu"
    original = b"// reached only through a linked directory\n"
    real.write_bytes(original)
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (source / "sub").symlink_to(outside)
    (inputs / "probe.json").write_text(json.dumps({"sources": {"sub/foo.cu": "a" * 64}}))
    with pytest.raises(Rejected) as caught:
        runner.make_copy(source, inputs, tmp_path / "work", "orig")
    (problem,) = caught.value.problems
    assert problem.where == "sub/foo.cu" and problem.who == "user"
    assert real.read_bytes() == original


def test_unrelated_escaping_symlinks_outside_probe_sources_are_allowed(tmp_path):
    """External symlinks not targeted by probe.json (e.g. datasets) do not block copying."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "weights.bin").write_bytes(b"weights")
    source, inputs = tmp_path / "src", tmp_path / "in"
    (source / "data").mkdir(parents=True)
    (source / "kernel.cu").write_text("// kernel\n")
    (source / "data" / "weights.bin").symlink_to(outside / "weights.bin")
    inputs.mkdir()
    (inputs / "probe.json").write_text(json.dumps({"sources": {"kernel.cu": "a" * 64}}))
    copy = runner.make_copy(source, inputs, tmp_path / "work", "orig")
    assert (copy / "kernel.cu").read_text() == "// kernel\n"
    assert (copy / "data" / "weights.bin").is_symlink()


def test_make_copy_ignores_common_non_source_directories(tmp_path):
    """Non-source directories such as .git, .venv, __pycache__, and caches are skipped."""
    outside = tmp_path / "outside_bin"
    outside.mkdir()
    (outside / "python").write_text("")
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (source / "kernel.cu").write_text("// kernel\n")
    for ignored in (".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", ".ruff_cache"):
        (source / ignored).mkdir()
        (source / ignored / "file.txt").write_text("ignored")
    (source / ".venv" / "python").symlink_to(outside / "python")
    copy = runner.make_copy(source, inputs, tmp_path / "work", "orig")
    assert sorted(p.name for p in copy.iterdir()) == ["kernel.cu"]


def test_a_read_only_source_tree_still_gives_a_writable_copy(tmp_path):
    """`chmod a-w src/` must not break the call: the working copy is made owner-writable so
    the build can write in it, the caller's own tree keeps its modes, and a symlink's
    target outside the copy is never chmod'ed."""
    source, inputs = tmp_path / "src", tmp_path / "in"
    (source / "nested").mkdir(parents=True)
    inputs.mkdir()
    (source / "kernel.cu").write_text("// kernel\n")
    (source / "nested" / "header.cuh").write_text("// header\n")
    (inputs / "run_once.py").write_text(PROGRAM)
    (inputs / "probe.json").write_text("{}")
    (inputs / "run.json").write_text("{}")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "target.h").write_text("// outside\n")
    (source / "link.h").symlink_to(outside / "target.h")
    tree = [p for p in (source, *source.rglob("*")) if not p.is_symlink()]
    before = {p: p.stat().st_mode for p in tree}
    for path in tree:
        path.chmod(before[path] & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)
    read_only = {p: p.stat().st_mode for p in tree}
    try:
        copy = runner.make_copy(source, inputs, tmp_path / "work", "orig")
        copied = [p for p in (copy, *copy.rglob("*")) if not p.is_symlink()]
        assert copied and all(p.stat().st_mode & stat.S_IWUSR for p in copied)
        assert runner.build(copy, spec(build=["echo built > made.txt"]), tmp_path / "b.log") == 0
        assert (copy / "made.txt").read_text() == "built\n"
        assert {p: p.stat().st_mode for p in tree} == read_only
        assert (outside / "target.h").stat().st_mode & stat.S_IWUSR
    finally:
        for path in tree:
            path.chmod(before[path])


def test_top_level_input_symlinks_are_not_followed_and_read_only_targets_keep_their_mode(tmp_path):
    """An extra input that is itself a symlink is copied as a link, never dereferenced, and
    the external target it points to (file or directory) is never chmod'ed."""
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (source / "kernel.cu").write_text("// kernel\n")
    (inputs / "run_once.py").write_text(PROGRAM)
    (inputs / "probe.json").write_text("{}")
    (inputs / "run.json").write_text("{}")
    outside = tmp_path / "outside"
    outside.mkdir()
    target_file = outside / "read_only.bin"
    target_file.write_bytes(b"payload")
    target_dir = outside / "read_only_dir"
    target_dir.mkdir()
    nested = target_dir / "nested.bin"
    nested.write_bytes(b"nested")
    target_file.chmod(0o444)
    nested.chmod(0o444)
    target_dir.chmod(0o555)
    modes = {
        p: p.stat().st_mode
        for p in (target_file, target_dir, nested)
    }
    (inputs / "link.bin").symlink_to(target_file)
    (inputs / "link_dir").symlink_to(target_dir)
    try:
        copy = runner.make_copy(source, inputs, tmp_path / "work", "orig")
        assert (copy / "link.bin").is_symlink()
        assert os.readlink(copy / "link.bin") == str(target_file)
        assert (copy / "link_dir").is_symlink()
        assert os.readlink(copy / "link_dir") == str(target_dir)
        assert {p: p.stat().st_mode for p in modes} == modes
    finally:
        target_dir.chmod(0o755)
        nested.chmod(0o644)
        target_file.chmod(0o644)


def test_a_relative_symlink_that_stays_inside_the_copy_is_accepted(tmp_path):
    """A relative symlink staying inside the copy is allowed even when listed in probe.json."""
    source, inputs = tmp_path / "src", tmp_path / "in"
    (source / "x").mkdir(parents=True)
    (source / "x" / "real.h").write_text("// vendored\n")
    (source / "third-party").mkdir()
    (source / "third-party" / "x").symlink_to(Path("../x"))
    inputs.mkdir()
    (inputs / "probe.json").write_text(json.dumps({"sources": {"third-party/x/real.h": "a" * 64}}))
    copy = runner.make_copy(source, inputs, tmp_path / "work", "orig")
    assert (copy / "third-party" / "x" / "real.h").read_text() == "// vendored\n"


def test_build_runs_in_order_stops_at_the_first_failure_and_logs(copy):
    log = copy.parent / "build.log"
    status = runner.build(copy, spec(build=["echo one > a", "exit 3", "echo never > b"]), log)
    assert status == 3 and (copy / "a").exists() and not (copy / "b").exists()
    text = log.read_text()
    assert (
        "$ echo one > a" in text
        and "[exit status 3]" in text
        and "never" not in text.split("$")[-1]
    )


def test_the_program_gets_the_allow_list_not_the_login_environment(copy, monkeypatch):
    monkeypatch.setenv("SECRET_API_KEY", "sk-not-for-the-program-1234")
    monkeypatch.setenv("CUDA_X", "visible")
    outcome = runner.run(
        copy, spec(env={"MINE": "1"}), RunPlan(calls=3), [], {}, copy.parent / "r1"
    )
    text = outcome.log.read_text()
    assert "SECRET_API_KEY = None" in text and "CUDA_X = visible" in text
    assert f"HOME = {copy.parent / 'home-orig'}" in text
    assert "engine not importable" in text
    assert f"helper at {copy.parent / 'helper' / 'weaveprof'}" in text
    assert outcome.exit_code == 0 and outcome.started


def test_the_plan_is_written_and_each_process_result_collected(copy):
    plan = RunPlan(calls=19, save_outputs=(4, 5), record_call=4, buffer_bytes=64)
    outcome = runner.run(copy, spec(), plan, [], {}, copy.parent / "r2")
    written = json.loads((copy.parent / "r2" / "plan.json").read_text())
    assert written["calls"] == 19 and written["save_outputs"] == [4, 5]
    assert written["lib_dir"] == str(copy.parent / "lib")
    assert [p["calls"] for p in outcome.processes] == [19]


def test_time_waiting_in_wrap_does_not_count_against_the_timeout(copy):
    wrap = ["/bin/sh", "-c", 'sleep 2; exec "$@"', "lock"]
    outcome = runner.run(
        copy, spec(wrap=wrap, timeout_s=1), RunPlan(calls=1), [], {}, copy.parent / "r3"
    )
    assert not outcome.timed_out and outcome.exit_code == 0
    assert outcome.queued_s >= 2 and outcome.ran_s < 2


def test_a_program_past_its_timeout_is_stopped_with_its_children(copy):
    (copy / "slow.py").write_text(
        "import subprocess, time\n"
        "child = subprocess.Popen(['sleep', '60'])\n"
        "open('child.pid', 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    started = time.time()
    outcome = runner.run(
        copy,
        spec(run=(sys.executable, "slow.py"), timeout_s=1),
        RunPlan(calls=1),
        [],
        {},
        copy.parent / "r4",
    )
    assert outcome.timed_out and outcome.exit_code is None and time.time() - started < 15
    child = int((copy / "child.pid").read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


def test_a_wrap_that_ends_before_the_program_starts_is_reported(copy):
    outcome = runner.run(
        copy, spec(wrap=["/bin/sh", "-c", "exit 125"]), RunPlan(calls=1), [], {}, copy.parent / "r5"
    )
    assert not outcome.started and outcome.exit_code == 125 and outcome.processes == ()


def test_clean_removes_only_a_working_directory_of_the_engine(copy, tmp_path):
    with pytest.raises(ValueError):
        runner.clean(tmp_path / "src")
    runner.clean(copy.parent)
    assert not copy.parent.exists() and (tmp_path / "src" / "kernel.cu").exists()


def test_the_allow_list_takes_vendor_prefixes_and_exact_names():
    assert runner._allowed("PATH") and runner._allowed("CUDA_VISIBLE_DEVICES")
    assert runner._allowed("WEAVEPROF_NSYS")
    assert not runner._allowed("PATHS") and not runner._allowed("CLOUD_API_KEY")
    assert not runner._allowed("HOME")


def test_the_helper_directory_holds_only_the_helper(copy):
    helper = runner._helper(copy.parent)
    files = sorted(str(p.relative_to(helper)) for p in helper.rglob("*") if p.is_file())
    assert files == [
        "weaveprof/__init__.py",
        "weaveprof/backends/runtimes/ascend_c/wp_runonce_acl.c",
        "weaveprof/backends/runtimes/cuda/wp_runonce.c",
        "weaveprof/backends/runtimes/hip/wp_runonce_hip.c",
        "weaveprof/runonce.py",
    ]
    installed = Path(runner.weaveprof.__file__).parent.parent
    for name in files:
        assert (helper / name).read_bytes() == (installed / name).read_bytes()


# --- environment isolation, process cleanup, and secret masking -----------------


def test_a_vendor_variable_named_like_a_secret_stays_out(copy, monkeypatch):
    """NVIDIA_API_KEY (NGC, NIM) matches the vendor prefix; a secret's name wins."""
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-not-for-the-program")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "all")
    names = ("NVIDIA_API_KEY", "NVIDIA_VISIBLE_DEVICES")
    outcome = runner.run(
        copy,
        spec(run=(sys.executable, "run_once.py", *names)),
        RunPlan(calls=1),
        [],
        {},
        copy.parent / "k1",
    )
    text = outcome.log.read_text()
    assert "NVIDIA_API_KEY = None" in text and "NVIDIA_VISIBLE_DEVICES = all" in text
    log = copy.parent / "k1.log"
    assert runner.build(copy, spec(build=['echo "key=[$NVIDIA_API_KEY]"']), log) == 0
    assert "key=[]" in log.read_text()


@contextmanager
def stdin_holding(data: bytes):
    """The engine's standard input as it is behind MCP: a pipe with a message in it."""
    read, write = os.pipe()
    os.write(write, data)
    os.close(write)
    saved = os.dup(0)
    os.dup2(read, 0)
    os.close(read)
    try:
        yield
    finally:
        os.dup2(saved, 0)
        os.close(saved)


def test_build_and_program_do_not_read_the_engines_standard_input(copy):
    with stdin_holding(b'{"jsonrpc": "2.0"}\n'):
        runner.build(copy, spec(build=["cat > from_build.txt"]), copy.parent / "b.log")
    with stdin_holding(b'{"jsonrpc": "2.0"}\n'):
        runner.run(
            copy,
            spec(run=("/bin/sh", "-c", "cat > from_run.txt")),
            RunPlan(calls=1),
            [],
            {},
            copy.parent / "s1",
        )
    assert (copy / "from_build.txt").read_bytes() == b""
    assert (copy / "from_run.txt").read_bytes() == b""


def gone(group: int, within: float = 3.0) -> bool:
    """Whether a process group has no process left, waiting a little for it.

    Goes through `runner._alive` rather than bare `os.killpg`: if a reaped group id
    is reused by another user's process, `PermissionError` means nothing of ours remains."""
    deadline = time.time() + within
    while time.time() < deadline:
        if not runner._alive(group):
            return True
        time.sleep(0.1)
    return False


def test_a_program_in_its_own_group_that_ignores_sigterm_is_killed_after_its_timeout(
    copy, monkeypatch
):
    """A lock's `timeout` may put the program in a group of its own; `wrap`
    ending on SIGTERM does not mean the program did."""
    monkeypatch.setattr(runner, "_GRACE_S", 1)
    wrap = [
        sys.executable,
        "-c",
        "import subprocess, sys; subprocess.Popen(sys.argv[1:], start_new_session=True).wait()",
    ]
    out = copy.parent / "t1"
    try:
        outcome = runner.run(
            copy,
            spec(wrap=wrap, run=("/bin/sh", "-c", "trap '' TERM; sleep 60"), timeout_s=1),
            RunPlan(calls=1),
            [],
            {},
            out,
        )
        program = int((out / "started").read_text())
        assert outcome.timed_out and gone(program)
    finally:
        if (out / "started").exists():
            try:
                os.killpg(int((out / "started").read_text()), 9)
            except (ProcessLookupError, PermissionError):
                pass


def test_what_the_program_left_running_is_killed_when_the_run_ends(copy):
    """`os.kill(child, 0)` has the same gap `gone` did (see above): under enough
    concurrent process churn, `child`'s pid can be reused by another user's
    process in the few seconds this polls for, and signalling that answers
    PermissionError, not ProcessLookupError. There is no runner helper to call
    here instead (production only tracks whole process groups, by their pgid;
    `child` is a lone pid inside the run's group, not a group of its own), so
    both exceptions are caught directly, the same way `runner._signal` does."""
    try:
        outcome = runner.run(
            copy,
            spec(run=("/bin/sh", "-c", "sleep 60 & echo $! > child.pid")),
            RunPlan(calls=1),
            [],
            {},
            copy.parent / "t2",
        )
        child = int((copy / "child.pid").read_text())
        assert outcome.exit_code == 0
        deadline = time.time() + 3
        while time.time() < deadline:
            try:
                os.kill(child, 0)
            except (ProcessLookupError, PermissionError):
                break
            time.sleep(0.1)
        with pytest.raises((ProcessLookupError, PermissionError)):
            os.kill(child, 0)
    finally:
        if (copy / "child.pid").exists():
            try:
                os.kill(int((copy / "child.pid").read_text()), 9)
            except (ProcessLookupError, PermissionError):
                pass


def test_a_directory_the_engine_did_not_make_is_never_marked(tmp_path, copy):
    """`clean` removes whatever carries the mark: a user's directory must never get it."""
    source, inputs = tmp_path / "src", tmp_path / "in"
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "notes.txt").write_text("the user's")
    with pytest.raises(ValueError, match="not empty"):
        runner.make_copy(source, inputs, mine, "orig")
    assert (mine / "notes.txt").exists() and not (mine / runner.MARK).exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert runner.make_copy(source, inputs, empty, "orig").is_dir()
    assert runner.make_copy(source, inputs, copy.parent, "inst").is_dir()  # already the engine's


SECRET_ENV_NAMES = (
    "ACCESS_KEY",
    "CLOUD_API_KEY",
    "SERVICE_API_KEY",
    "STORAGE_ACCESS_KEY",
    "DB_PASSWORD",
    "PRIVATE_ACCESS_KEY",
    "MODEL_TOKEN",
    "API_SECRET_KEY",
    "USER_CREDENTIAL",
    "SESSION_COOKIE",
)


@pytest.mark.parametrize("name", SECRET_ENV_NAMES)
def test_secret_looking_environment_names_are_kept_out(name):
    """Secret-looking environment variable names are never passed to the tested program."""
    assert runner.SECRET_NAME.search(name)
    assert not runner._allowed(name)


def test_xauthority_is_a_path_not_a_secret(tmp_path):
    log = tmp_path / "run.log"
    log.write_text("display auth in /home/me/.Xauthority\n")
    environ = {"XAUTHORITY": "/home/me/.Xauthority", "GH_AUTH": "/home/me/.Xauthority"}
    assert runner.mask([log], environ) == {log: ("GH_AUTH",)}


def test_the_programs_group_is_taken_once_so_a_reused_process_number_is_never_killed(copy):
    """Once the program has ended, the pid in `started` may be reused; the process
    group is noted once while running so later values written there are ignored."""
    decoy = subprocess.Popen(["sleep", "30"], start_new_session=True)
    out = copy.parent / "g1"
    try:
        script = f"sleep 0.6; echo {decoy.pid} > {out / 'started'}; sleep 0.6"
        outcome = runner.run(
            copy, spec(run=("/bin/sh", "-c", script)), RunPlan(calls=1), [], {}, out
        )
        assert outcome.exit_code == 0 and decoy.poll() is None
    finally:
        decoy.kill()
        decoy.wait()


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_a_private_directory_is_owner_only_whatever_the_umask(tmp_path):
    old = os.umask(0o277)  # would leave mkdir's 0700 as 0500
    try:
        made = runner.private_dir(tmp_path / "a")
    finally:
        os.umask(old)
    there = tmp_path / "there"
    there.mkdir()
    there.chmod(0o755)
    assert _mode(made) == 0o700 and _mode(runner.private_dir(there)) == 0o700


def test_the_working_directory_homes_and_runs_are_owner_only(tmp_path):
    """On a shared machine other users must not read a run's logs, results or the
    collector's report: the working directory, the copy's HOME and TMPDIR, and the
    run's out_dir are 0700, also when they were there already."""
    source, inputs, work = (tmp_path / n for n in ("src", "in", "work"))
    out_dir = work / "r1"
    for d in (source, inputs, work):
        d.mkdir()
        d.chmod(0o755)
    (inputs / "run_once.py").write_text(PROGRAM)
    old = os.umask(0o022)
    try:
        copy = runner.make_copy(source, inputs, work, "orig")
        (work / "home-orig" / "tmp").mkdir(parents=True)  # a HOME from an earlier run
        out_dir.mkdir()
        for d in (work / "home-orig", work / "home-orig" / "tmp", out_dir):
            d.chmod(0o755)
        outcome = runner.run(copy, spec(), RunPlan(calls=1), [], {}, out_dir)
    finally:
        os.umask(old)
    assert outcome.exit_code == 0
    home = work / "home-orig"
    assert {d.name: _mode(d) for d in (work, home, home / "tmp", out_dir)} == {
        "work": 0o700,
        "home-orig": 0o700,
        "tmp": 0o700,
        "r1": 0o700,
    }


def test_a_runs_directory_outside_the_working_directory_is_refused(copy, tmp_path):
    """Run files stay inside the owner-only working directory."""
    with pytest.raises(ValueError, match="not inside the working directory"):
        runner.run(copy, spec(), RunPlan(calls=1), [], {}, tmp_path / "artifacts" / "r1")
    assert not (tmp_path / "artifacts").exists()


def test_mask_replaces_values_by_names_and_deletes_a_binary_that_holds_one(tmp_path):
    """Binary files (containing a NUL byte) holding a secret value are deleted, not edited."""
    log, picture, odd, saved = (
        tmp_path / n for n in ("run.log", "overview.png", "data.txt", "x.4.bin")
    )
    value = "v4lue-of-a-t0ken-123"
    log.write_text(f"token {value} and again {value}\n")
    picture.write_bytes(b"\x89PNG\0" + value.encode())
    odd.write_bytes(b"\0\1" + value.encode())
    saved.write_bytes(value.encode())  # saved outputs are not read
    secrets = {"A_TOKEN": value, "PATH": "/usr/bin:/bin"}
    changed = runner.mask([log, picture, odd, saved], secrets)
    assert changed == {log: ("A_TOKEN",), picture: ("A_TOKEN",), odd: ("A_TOKEN",)}
    assert log.read_text() == "token [A_TOKEN removed] and again [A_TOKEN removed]\n"
    assert not picture.exists() and not odd.exists() and saved.exists()


def test_mask_cannot_see_into_the_two_largest_files_a_call_keeps(tmp_path):
    """Today's boundary, pinned rather than left to be assumed covered.

    A value-scan is a search for bytes, and two of the files a passing call keeps hold
    their bytes in a form it cannot search: `records.bin` is not read at all (by its
    suffix), and the Perfetto trace is gzip, so a value inside it matches nothing - the
    file is read and comes back clean. **Neither is a bug being hidden here**: this is
    what the scan is, and writing it down is what keeps someone from reading
    "the artifacts are scanned by value" (acceptance item 5) as covering them.

    The scan also deletes rather than edits a file with a NUL byte, so a compressed file
    it *did* match would be deleted - which is the other half of why a miss is invisible:
    nothing happens at all.
    """
    secret = "s3cr3t-v4lue-0123456789"
    environ = {"SOME_API_KEY": secret}
    records = tmp_path / "records.bin"
    records.write_bytes(b"\x00\x01" + secret.encode() + b"\x02")
    trace = tmp_path / "trace.perfetto-trace.gz"
    trace.write_bytes(gzip.compress(f"a slice named {secret}".encode()))
    summary = tmp_path / "summary.json"
    summary.write_text(f'{{"notice": "the key is {secret}"}}', encoding="utf-8")

    changed = runner.mask([records, trace, summary], environ)

    # Only the text file was touched, and it was edited rather than deleted.
    assert list(changed) == [summary]
    assert changed[summary] == ("SOME_API_KEY",)
    assert "[SOME_API_KEY removed]" in summary.read_text(encoding="utf-8")

    # The records: not read, so the value is still in them, and the file is still there.
    assert records.is_file() and secret.encode() in records.read_bytes()

    # The trace: read, and the search found nothing - the value is in it, compressed.
    assert trace.is_file()
    assert secret.encode() not in trace.read_bytes()
    assert secret in gzip.decompress(trace.read_bytes()).decode()


def test_mask_finds_a_value_as_json_escapes_it_and_masks_returned_text(tmp_path):
    """JSON-escaped secret values and returned error strings are masked as well."""
    value = 'p\\a"ss-wörd-123'
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"line": f"x {value} y"}))
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"line": value}, ensure_ascii=False))
    assert runner.mask([summary, plain], {"DB_PASSWORD": value}) == {
        summary: ("DB_PASSWORD",),
        plain: ("DB_PASSWORD",),
    }
    assert json.loads(summary.read_text()) == {"line": "x [DB_PASSWORD removed] y"}
    assert runner.mask_text(f"failed: {value}", {"DB_PASSWORD": value}) == (
        "failed: [DB_PASSWORD removed]"
    )


def test_a_group_left_with_another_users_processes_is_not_waited_on(monkeypatch):
    """Signalling a process group owned by another user yields PermissionError (not ours)."""

    def denied(group, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(runner.os, "killpg", denied)
    runner._signal({12345}, runner.signal.SIGTERM)  # no error
    assert runner._alive(12345) is False


def test_allowed_passes_mark_timeout_env_to_tested_process(copy, monkeypatch):
    """WEAVEPROF_MARK_TIMEOUT_S is allow-listed and forwarded into the tested process."""
    assert "WEAVEPROF_MARK_TIMEOUT_S" in runner.ALLOWED
    assert runner._allowed("WEAVEPROF_MARK_TIMEOUT_S") is True
    monkeypatch.setenv("WEAVEPROF_MARK_TIMEOUT_S", "240")
    out_dir = copy.parent / "run-timeout-env"
    outcome = runner.run(
        copy,
        spec(run=(sys.executable, "run_once.py", "WEAVEPROF_MARK_TIMEOUT_S")),
        RunPlan(calls=1),
        [],
        {},
        out_dir,
    )
    assert outcome.exit_code == 0
    assert "WEAVEPROF_MARK_TIMEOUT_S = 240" in outcome.log.read_text()


def test_runner_collects_crashed_status_json_and_handles_corrupt_json(copy):
    """status.json without result.json is collected into outcome.crashed; corrupt JSON degrades."""
    prog = """
import json, os, signal
plan = json.load(open(os.environ["WEAVEPROF_RUNONCE"]))
root = plan["out_dir"]
# 1. Completed sibling (both status.json and result.json) -> NOT in crashed.
ok_dir = os.path.join(root, "process-100")
os.makedirs(ok_dir)
json.dump({"pid": 100, "stage": "done"}, open(os.path.join(ok_dir, "status.json"), "w"))
json.dump({"pid": 100, "calls": 1}, open(os.path.join(ok_dir, "result.json"), "w"))
# 2. Crashed sibling (valid status.json, no result.json).
bad_dir = os.path.join(root, "process-200")
os.makedirs(bad_dir)
json.dump(
    {"pid": 200, "stage": "call_4_mark_start"},
    open(os.path.join(bad_dir, "status.json"), "w"),
)
# 3. Corrupt status.json (truncated JSON, no result.json).
corrupt_dir = os.path.join(root, "process-300")
os.makedirs(corrupt_dir)
open(os.path.join(corrupt_dir, "status.json"), "w").write("{broken")
os.kill(os.getpid(), signal.SIGKILL)
"""
    (copy / "crash_prog.py").write_text(prog)
    out_dir = copy.parent / "run-crash"
    outcome = runner.run(
        copy,
        spec(run=(sys.executable, "crash_prog.py")),
        RunPlan(calls=1),
        [],
        {},
        out_dir,
    )
    assert len(outcome.processes) == 1 and outcome.processes[0]["pid"] == 100
    assert outcome.signal_name == "SIGKILL"
    assert outcome.crashed == (
        {"pid": 200, "stage": "call_4_mark_start", "dir": "process-200"},
        {"dir": "process-300", "stage": "unknown"},
    )


def test_extract_signal_from_exit_codes_and_logs_ignoring_warnings(tmp_path):
    """Signal extraction covers negative codes, 128+sig codes, and fatal crash log lines
    while ignoring clean exits and ordinary warnings such as MLOPart messages."""
    empty_log = tmp_path / "empty.log"
    empty_log.write_text("")
    sigsegv = int(runner.signal.SIGSEGV)
    sigabrt = int(runner.signal.SIGABRT)
    sigkill = int(runner.signal.SIGKILL)

    assert runner._extract_signal(-sigsegv, empty_log) == "SIGSEGV"
    assert runner._extract_signal(-sigabrt, empty_log) == "SIGABRT"
    assert runner._extract_signal(128 + sigsegv, empty_log) == "SIGSEGV"
    assert runner._extract_signal(128 + sigkill, empty_log) == "SIGKILL"
    assert runner._extract_signal(0, empty_log) is None
    assert runner._extract_signal(None, empty_log) is None

    # Wrapped spawn exit code 1 with warning noise + SIGSEGV line -> SIGSEGV.
    spawn_log = tmp_path / "spawn.log"
    spawn_log.write_text(
        "WARNING: MLOPart partition mismatch; continuing with fallback\n"
        "UserWarning: request aborted by upstream timeout\n"
        "torch.multiprocessing.spawn.ProcessExitedException: "
        "process 1 terminated with signal SIGSEGV\n"
    )
    assert runner._extract_signal(1, spawn_log) == "SIGSEGV"
    assert runner._extract_signal(0, spawn_log) is None  # clean exit never reports a signal

    # Fatal Python / OS / subprocess / PID crash phrases.
    for idx, (text, expected) in enumerate(
        (
            ("Fatal Python error: Segmentation fault\nCurrent thread 0x1:\n", "SIGSEGV"),
            ("/bin/sh: line 1: 42 Aborted (core dumped)\n", "SIGABRT"),
            ("Bus error (core dumped)\n", "SIGBUS"),
            ("/bin/sh: line 1: 42 Segmentation fault: 11\n", "SIGSEGV"),
            (str(subprocess.CalledProcessError(-11, ["worker"])) + "\n", "SIGSEGV"),
            ("Signal 11 (SIGSEGV) received by PID 123\n", "SIGSEGV"),
            ("PID 123 received signal 6 (SIGABRT)\n", "SIGABRT"),
            ("worker died by signal 11\n", "SIGSEGV"),
            (
                "RuntimeError: process 1 terminated with signal SIGSEGV; "
                "warning: core dump disabled\n",
                "SIGSEGV",
            ),
            # Real termination logged at WARNING level must still be recognized.
            ("WARNING: process 3 terminated with signal SIGSEGV\n", "SIGSEGV"),
            # Real crash followed by hypothetical warning (even with intervening adverbs like
            # 'also') must keep SIGSEGV, not SIGKILL.
            (
                "process 3 terminated with signal SIGSEGV\n"
                "WARNING: workers may be terminated by signal SIGKILL on timeout\n",
                "SIGSEGV",
            ),
            (
                "process 3 terminated with signal SIGSEGV\n"
                "Workers may also be terminated by signal SIGKILL on timeout\n",
                "SIGSEGV",
            ),
            # Concrete process/PID evidence takes priority over later generic signal lines.
            (
                "process 3 terminated with signal SIGSEGV\nworker killed by signal SIGTERM\n",
                "SIGSEGV",
            ),
        )
    ):
        log_file = tmp_path / f"crash-{idx}.log"
        log_file.write_text(text)
        assert runner._extract_signal(1, log_file) == expected, text
        # Explicit negative and 128+sig exit codes still take priority over log contents.
        assert runner._extract_signal(-sigabrt, log_file) == "SIGABRT"
        assert runner._extract_signal(128 + sigkill, log_file) == "SIGKILL"
        assert runner._extract_signal(0, log_file) is None

    # Ordinary warnings and hypothetical/prospective notices must NOT trigger a false signal.
    for idx, text in enumerate(
        (
            "WARNING: MLOPart metric disabled on this kernel\n"
            "UserWarning: previous job aborted; retrying\n"
            "INFO: bus error counter = 0\n"
            "ValueError: bad input shape\n",
            "WARNING: workers may be terminated by signal SIGKILL on timeout\n"
            "ValueError: bad input shape\n",
            "workers may be terminated by signal SIGKILL on timeout\nValueError: x\n",
            "Workers may also be terminated by signal SIGKILL on timeout\nValueError: x\n",
            "Child will be killed by signal SIGTERM after grace period\n",
            "If a worker is killed by signal SIGKILL, retry\n",
        )
    ):
        warn_log = tmp_path / f"warn-{idx}.log"
        warn_log.write_text(text)
        assert runner._extract_signal(1, warn_log) is None, text


def test_process_collection_rejects_parent_and_leaf_symlinks(tmp_path):
    """The collector refuses both symlinked process-* parent dirs and symlinked status.json
    without reading outside files or querying result.json through a linked parent."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "status.json").write_text(json.dumps({"pid": 999, "stage": "outside_secret"}))
    outside_done = tmp_path / "outside-done"
    outside_done.mkdir()
    (outside_done / "result.json").write_text(json.dumps({"pid": 888}))
    (outside_done / "status.json").write_text(json.dumps({"pid": 888, "stage": "done"}))

    out_dir = tmp_path / "run-out"
    out_dir.mkdir()
    # 1. Completed real process dir -> excluded.
    p1 = out_dir / "process-1"
    p1.mkdir()
    (p1 / "result.json").write_text(json.dumps({"pid": 1}))
    (p1 / "status.json").write_text(json.dumps({"pid": 1, "stage": "done"}))
    # 2. Corrupt JSON -> unknown.
    p2 = out_dir / "process-2"
    p2.mkdir()
    (p2 / "status.json").write_text("{")
    # 3. Non-dict JSON -> unknown.
    p3 = out_dir / "process-3"
    p3.mkdir()
    (p3 / "status.json").write_text("[]")
    # 4. Leaf symlink status.json -> outside/status.json -> unknown, outside content ignored.
    p4 = out_dir / "process-4"
    p4.mkdir()
    (p4 / "status.json").symlink_to(outside / "status.json")
    # 5. Parent directory symlink -> outside (contains regular status.json) -> unknown, not read.
    (out_dir / "process-5").symlink_to(outside)
    # 6. Parent directory symlink -> outside_done (contains regular result.json) -> unknown, not
    #    followed into outside_done/result.json.
    (out_dir / "process-6").symlink_to(outside_done)
    # 7. Real crashed process dir -> stage preserved.
    p7 = out_dir / "process-7"
    p7.mkdir()
    (p7 / "status.json").write_text(json.dumps({"pid": 7, "stage": "call_3_exec"}))
    # 8. Binary non-UTF-8 status.json -> unknown.
    p8 = out_dir / "process-8"
    p8.mkdir()
    (p8 / "status.json").write_bytes(b"\xff\xfe\x00")
    # 9. Empty real process dir (no status.json or result.json) -> ignored.
    (out_dir / "process-9").mkdir()

    _, crashed = runner._collect_process_outcomes(out_dir)
    assert crashed == (
        {"dir": "process-2", "stage": "unknown"},
        {"dir": "process-3", "stage": "unknown"},
        {"dir": "process-4", "stage": "unknown"},
        {"dir": "process-5", "stage": "unknown"},
        {"dir": "process-6", "stage": "unknown"},
        {"pid": 7, "stage": "call_3_exec", "dir": "process-7"},
        {"dir": "process-8", "stage": "unknown"},
    )
    assert all(entry.get("stage") != "outside_secret" for entry in crashed)
    results, _ = runner._collect_process_outcomes(out_dir)
    assert results == ({"pid": 1},)


def test_collect_process_outcomes_never_silently_drops_unreadable_or_symlinked_result(
    tmp_path, monkeypatch
):
    """3 readable results + 1 unreadable regular result.json (I/O error) or 1 symlinked result.json
    without status.json must surface the 4th process in `crashed` while ignoring empty dirs."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "result.json").write_text(json.dumps({"pid": 999}))

    # Scenario 1: 3 completed + 1 regular result.json that fails open() with OSError (with status).
    out_io = tmp_path / "run-io"
    out_io.mkdir()
    for i in (1, 2, 3, 4):
        d = out_io / f"process-{i}"
        d.mkdir()
        (d / "result.json").write_text(json.dumps({"pid": i}))
        (d / "status.json").write_text(json.dumps({"pid": i, "stage": "call_3_exec"}))
    (out_io / "process-empty").mkdir()

    real_open = runner.os.open
    p4_inode = (out_io / "process-4").stat().st_ino

    def fail_p4_result(path, flags, *args, **kwargs):
        dir_fd = kwargs.get("dir_fd")
        if dir_fd is not None and path == "result.json":
            if runner.os.fstat(dir_fd).st_ino == p4_inode:
                raise OSError("unreadable result")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(runner.os, "open", fail_p4_result)
    done_io, crashed_io = runner._collect_process_outcomes(out_io)
    assert [p["pid"] for p in done_io] == [1, 2, 3]
    assert crashed_io == ({"pid": 4, "stage": "call_3_exec", "dir": "process-4"},)
    monkeypatch.setattr(runner.os, "open", real_open)

    # Scenario 2: 3 completed + 1 symlinked result.json with NO status.json (plus empty dir).
    out_link = tmp_path / "run-link"
    out_link.mkdir()
    for i in (1, 2, 3):
        d = out_link / f"process-{i}"
        d.mkdir()
        (d / "result.json").write_text(json.dumps({"pid": i}))
    p4 = out_link / "process-4"
    p4.mkdir()
    (p4 / "result.json").symlink_to(outside / "result.json")
    (out_link / "process-empty").mkdir()

    done_link, crashed_link = runner._collect_process_outcomes(out_link)
    assert [p["pid"] for p in done_link] == [1, 2, 3]
    assert crashed_link == ({"dir": "process-4", "stage": "unknown"},)
