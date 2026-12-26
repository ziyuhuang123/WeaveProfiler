"""The launcher, collector command, minimal sudo elevation, and trace/metric readers."""

import dataclasses
import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from weaveprof.backends import load
from weaveprof.backends.nvidia import backend as nvidia_module
from weaveprof.backends.nvidia.backend import KERNEL, Nvidia
from weaveprof.engine import capture, runner
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.run import RunSpec
from weaveprof.engine.formats.vocab import HardwareMode
from weaveprof.engine.model import CaptureData, HardwareData, RunPlan

H20 = load("h20")

# Fake nsys: logs arguments, fails on export, creates a dummy report, then runs the program.
FAKE_NSYS = """#!/bin/sh
printf '%s\\n' "$@" > "$(dirname "$0")/nsys_args.txt"
[ "$1" = export ] && exit 1
for a in "$@"; do case "$a" in --output=*) out="${a#--output=}";; esac; done
env > "$out.nsys-rep"
shift
while [ $# -gt 0 ] && [ "${1#--}" != "$1" ]; do shift; done
exec "$@"
"""


@pytest.fixture
def fake_nsys(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "nsys").write_text(FAKE_NSYS)
    (bin_dir / "nsys").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("WEAVEPROF_NSYS", raising=False)
    return bin_dir


def test_the_launcher_is_the_engines_python_in_isolated_mode():
    prefix = capture.command_prefix(H20, HardwareMode.OFF, True, Path("/tmp/run1"))
    assert prefix[:3] == [sys.executable, "-I", "-c"] and prefix[-1] == "--"
    assert type(H20).model_validate_json(prefix[prefix.index("--platform") + 1]) == H20
    assert "--trace-only" in prefix and prefix[prefix.index("--raw") + 1] == "/tmp/run1/raw"


def _module(name: str, file: Path):
    module = types.ModuleType(name)
    module.__file__ = str(file)
    return module


def test_the_launcher_carries_the_directories_its_own_imports_came_from(tmp_path, monkeypatch):
    """`-I` drops `PYTHONPATH`, so third-party import roots outside sys.prefix are carried."""
    deps = tmp_path / "deps"
    (deps / "fakelib").mkdir(parents=True)
    (deps / "fakelib" / "__init__.py").touch()
    fake = _module("fakelib", deps / "fakelib" / "__init__.py")
    monkeypatch.setitem(sys.modules, "fakelib", fake)
    roots = capture._import_roots(sys.modules, capture._ENGINE_ROOT, (sys.prefix, sys.base_prefix))
    assert str(deps) in roots
    line = capture._prologue("pass")
    assert line.index(capture._ENGINE_ROOT) < line.index(str(deps))


def test_a_child_started_with_that_line_imports_from_the_directory_it_carries(
    tmp_path, monkeypatch
):
    deps = tmp_path / "deps"
    deps.mkdir()
    (deps / "probe_dep.py").write_text("VALUE = 'carried'\n")
    monkeypatch.setitem(sys.modules, "probe_dep", _module("probe_dep", deps / "probe_dep.py"))
    line = capture._prologue("import probe_dep; print(probe_dep.VALUE)")
    done = subprocess.run([sys.executable, "-I", "-c", line], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "carried"


def test_the_decoy_cannot_win_even_while_a_directory_is_carried_over(tmp_path, monkeypatch):
    deps, planted = tmp_path / "deps", tmp_path / "planted"
    deps.mkdir()
    (deps / "probe_dep.py").write_text("VALUE = 'carried'\n")
    (planted / "weaveprof").mkdir(parents=True)
    (planted / "weaveprof" / "__init__.py").write_text("raise ImportError('decoy')\n")
    monkeypatch.setitem(sys.modules, "probe_dep", _module("probe_dep", deps / "probe_dep.py"))
    line = capture._prologue(
        "import weaveprof, probe_dep; print(weaveprof.__file__, probe_dep.VALUE)"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", line],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(planted)},
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith(capture._ENGINE_ROOT) and "carried" in done.stdout


def test_an_engine_whose_dependencies_sit_beside_it_carries_nothing(monkeypatch):
    root = "/nowhere/target"
    beside = _module("beside", Path(root) / "beside" / "__init__.py")
    assert capture._import_roots({"beside": beside}, root, (sys.prefix, sys.base_prefix)) == []
    monkeypatch.setattr(capture, "_import_roots", lambda *unused: [])
    assert capture._prologue("from weaveprof.engine import capture; capture._main()") == (
        f"import sys; sys.path.insert(0, {capture._ENGINE_ROOT!r}); "
        "from weaveprof.engine import capture; capture._main()"
    )


def test_the_launcher_reads_the_devices_inside_the_run_after_wrap(tmp_path, fake_nsys):
    """A wrapper lock sets CUDA_VISIBLE_DEVICES before the launcher starts the collector."""
    source, inputs = tmp_path / "src", tmp_path / "in"
    (source / "weaveprof").mkdir(parents=True)
    (source / "weaveprof" / "__init__.py").write_text("raise ImportError('decoy')\n")
    inputs.mkdir()
    (inputs / "probe.json").write_text("{}")
    (inputs / "run.json").write_text("{}")
    copy = runner.make_copy(source, inputs, tmp_path / "work", "orig")
    out_dir = copy.parent / "r1"
    raw = out_dir / capture.RAW_DIR
    raw.mkdir(parents=True)
    raw.chmod(0o755)
    spec = RunSpec(
        run=["/bin/sh", "-c", 'echo "$CUDA_VISIBLE_DEVICES" > seen.txt'],
        wrap=["env", "CUDA_VISIBLE_DEVICES=2"],
        env={"PYTHONPATH": str(copy)},
    )
    prefix = capture.command_prefix(H20, HardwareMode.OFF, True, out_dir)
    out = runner.run(copy, spec, RunPlan(calls=1), prefix, {}, out_dir)
    assert out.exit_code == 0, out.log.read_text()
    seen = json.loads((raw / capture.LAUNCH_FILE).read_text())
    assert seen["visible_devices"] == "2" and (copy / "seen.txt").read_text().strip() == "2"
    assert stat.S_IMODE(raw.stat().st_mode) == 0o700
    args = (fake_nsys / "nsys_args.txt").read_text().split("\n")
    assert args[0] == "profile" and "--trace=cuda" in args and "--wait=primary" in args
    assert "--capture-range=cudaProfilerApi" in args and "--force-overwrite=true" not in args
    (output,) = [a for a in args if a.startswith("--output=")]
    scratch = Path(seen["collector_tmp"])
    assert scratch.is_dir() and stat.S_IMODE(scratch.stat().st_mode) == 0o700
    assert re.fullmatch(re.escape(f"--output={scratch / 'collect-'}") + "[0-9a-f]{16}", output)
    capture._cleanup_raw(raw, out_dir, False)
    assert not scratch.exists()


def test_which_program_collected_the_run_is_read_before_the_record_goes(tmp_path, monkeypatch):
    raw = tmp_path / capture.RAW_DIR
    raw.mkdir()
    argv = ["/usr/local/bin/nsys", "profile", "--trace=cuda", "--output=/x/collect-0f1e2d3c"]
    (raw / capture.LAUNCH_FILE).write_text(json.dumps({"collector": argv}))
    monkeypatch.setattr(nvidia_module, "_version", lambda program: f"2026.1.3.425@{program}")
    assert capture.collector_used(H20, tmp_path) == {
        "path": "/usr/local/bin/nsys",
        "version": "2026.1.3.425@/usr/local/bin/nsys",
    }
    # Under sudo, collector_used resolves the underlying collector binary rather than sudo itself.
    sudo_argv = ["/usr/bin/sudo", "-n", "/opt/nsys/bin/nsys", "profile", "--run-as=me"]
    (raw / capture.LAUNCH_FILE).write_text(json.dumps({"collector": sudo_argv}))
    assert capture.collector_used(H20, tmp_path) == {
        "path": "/opt/nsys/bin/nsys",
        "version": "2026.1.3.425@/opt/nsys/bin/nsys",
    }
    (raw / capture.LAUNCH_FILE).write_text(json.dumps({"visible_devices": "0"}))
    assert capture.collector_used(H20, tmp_path) is None
    (raw / capture.LAUNCH_FILE).unlink()
    assert capture.collector_used(H20, tmp_path) is None


def make_export(raw: Path) -> None:
    raw.mkdir(parents=True)
    (raw / capture.LAUNCH_FILE).write_text(json.dumps({"visible_devices": "4,5"}))
    with sqlite3.connect(raw / "collect.sqlite") as db:
        db.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL"
            " (globalPid INTEGER, deviceId INTEGER, start INTEGER, end INTEGER,"
            " mangledName INTEGER, demangledName INTEGER)"
        )
        names = [(7, "gemm"), (8, "_Z4gemmv"), (9, "reduce"), (10, "_Z6reducev")]
        db.executemany("INSERT INTO StringIds VALUES (?, ?)", names)
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?)",
            [((101 << 24) | 5, 0, 300, 900, 10, 9), ((100 << 24) | 5, 1, 100, 700, 8, 7)],
        )


def test_kernel_windows_are_read_and_the_raw_collection_deleted(tmp_path):
    raw = tmp_path / capture.RAW_DIR
    make_export(raw)
    data = capture.read(H20, tmp_path)
    assert data.source == "nsys cuda trace" and data.visible_devices == "4,5"
    assert data.names == ("gemm", "reduce")
    assert data.mangled == ("_Z4gemmv", "_Z6reducev")
    assert data.kernels.tolist() == [(100, 1, 100, 700, 0), (101, 0, 300, 900, 1)]
    assert not raw.exists()


def test_the_raw_collection_is_deleted_also_when_reading_fails(tmp_path, fake_nsys):
    raw = tmp_path / capture.RAW_DIR
    raw.mkdir()
    (raw / capture.LAUNCH_FILE).write_text("{}")
    (raw / "collect.nsys-rep").write_bytes(b"not a report")
    with pytest.raises(subprocess.CalledProcessError):
        capture.read(H20, tmp_path)
    assert not raw.exists()


HEX = "0123456789abcdef"


def test_an_export_that_is_already_there_is_used_and_the_collector_is_not_run(
    tmp_path, fake_nsys
):
    raw = tmp_path / capture.RAW_DIR
    make_export(raw)
    (raw / "collect.sqlite").rename(raw / f"collect-{HEX}.sqlite")
    data = capture.read(H20, tmp_path)
    assert data.names == ("gemm", "reduce")
    assert not (fake_nsys / "nsys_args.txt").exists()


def test_a_report_is_exported_under_the_name_the_collector_actually_wrote(tmp_path, fake_nsys):
    raw = tmp_path / capture.RAW_DIR
    raw.mkdir()
    (raw / capture.LAUNCH_FILE).write_text("{}")
    (raw / f"collect-{HEX}.nsys-rep").write_bytes(b"not a report")
    with pytest.raises(subprocess.CalledProcessError):
        capture.read(H20, tmp_path)
    passed = (fake_nsys / "nsys_args.txt").read_text().splitlines()
    assert f"--output={raw / f'collect-{HEX}.sqlite'}" in passed
    assert str(raw / f"collect-{HEX}.nsys-rep") in passed


def test_no_collection_at_all_is_reported_as_a_problem_and_nsys_is_not_run(tmp_path, fake_nsys):
    raw = tmp_path / capture.RAW_DIR
    raw.mkdir()
    (raw / capture.LAUNCH_FILE).write_text("{}")
    (raw / "tmp").mkdir()
    with pytest.raises(Rejected) as raised:
        capture.read(H20, tmp_path)
    problem = raised.value.problems[0]
    assert str(raw) in problem.what
    assert problem.measured["raw_dir"] == str(raw)
    assert "tmp" in problem.measured["held"]
    assert problem.who == "user"
    assert not (fake_nsys / "nsys_args.txt").exists()


def test_sudo_cleanup_removes_leftover_raw_dir_and_refuses_symlinks(tmp_path, monkeypatch):
    """When sudo_cleanup=True and rmtree leaves raw_dir behind, capture.read falls back to
    `sudo -n rm -rf` strictly inside out_dir/raw (never following symlinks)."""
    out = tmp_path / "run"
    raw = out / capture.RAW_DIR
    make_export(raw)
    locked = raw / "root_owned"
    locked.mkdir()
    (locked / "trace.qdstrm").write_text("x")
    locked.chmod(0o555)

    recorded: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        recorded.append(list(cmd))
        locked.chmod(0o755)
        import shutil

        shutil.rmtree(raw)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    fake_sudo = tmp_path / "fake_sudo"
    fake_sudo.write_text("#!/bin/sh\n")
    fake_sudo.chmod(0o755)
    monkeypatch.setattr(capture, "_SUDO", str(fake_sudo))
    monkeypatch.setattr(capture.subprocess, "run", fake_run)
    try:
        capture.read(H20, out, sudo_cleanup=True)
    finally:
        if locked.exists():
            locked.chmod(0o755)
    assert recorded == [[str(fake_sudo), "-n", "rm", "-rf", str(raw)]]
    assert not raw.exists()

    # Symlinked raw_dir must never be passed to sudo rm -rf.
    recorded.clear()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    out2 = tmp_path / "run2"
    out2.mkdir()
    (out2 / capture.RAW_DIR).symlink_to(elsewhere)
    capture._cleanup_raw(out2 / capture.RAW_DIR, out2, sudo_cleanup=True)
    assert recorded == [] and elsewhere.is_dir()


def test_each_traced_process_is_matched_to_its_card_by_process_id(tmp_path):
    make_export(tmp_path / capture.RAW_DIR)
    data = capture.read(H20, tmp_path)
    processes = [
        {"pid": 100, "device": {"ordinal": 1, "uuid": "aa"}},
        {"pid": 101, "device": {"ordinal": 0}},
    ]
    matched = capture.match_processes(data, processes)
    assert matched[100] == {
        "device": {"ordinal": 1, "uuid": "aa"},
        "trace_devices": [1],
        "one_device": True,
        "kernels": 1,
    }
    assert matched[101]["device"] == {"ordinal": 0} and matched[101]["one_device"]


# --- hardware counters & minimal sudo ------------------------------------------------

FAKE_SMI = """#!/bin/sh
printf '0, GPU-aaaa0000-1111\\n1, GPU-bbbb0000-2222\\n2, GPU-1ccc0000-3333\\n'
"""
# Fake sudo: logs argv and clears environment as env_reset does.
FAKE_SUDO = """#!/bin/sh
printf '%s\\n' "$@" > "$(dirname "$0")/sudo_args.txt"
shift
exec env -i PATH="$PATH" HOME=/root USER=root SUDO_USER=me "$@"
"""
# Fake nsys: skips profile options, sets collector injection variables, execs the program.
FAKE_RAISED_NSYS = """#!/bin/sh
printf '%s\\n' "$@" > "$(dirname "$0")/nsys_args.txt"
shift
while [ $# -gt 0 ] && [ "${1#--}" != "$1" ]; do shift; done
NSYS_FAKE=1 LD_PRELOAD=inject.so exec "$@"
"""


@pytest.fixture
def tools(tmp_path, monkeypatch):
    bin_dir = tmp_path / "tools"
    bin_dir.mkdir()
    for name, text in (("nvidia-smi", FAKE_SMI), ("sudo", FAKE_SUDO), ("nsys", FAKE_RAISED_NSYS)):
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("WEAVEPROF_NSYS", raising=False)
    monkeypatch.setattr(nvidia_module, "SUDO", str(bin_dir / "sudo"))
    return bin_dir


def test_collector_command_minimal_sudo_root_and_wait_primary(tmp_path, monkeypatch):
    """Non-root SUDO runs `sudo -n <nsys> profile --run-as=<user>` with --wait=primary and
    no TMPDIR= override (compatible with restricted sudoers); root skips sudo."""
    monkeypatch.setattr(nvidia_module, "_user", lambda: "me")
    monkeypatch.setattr(nvidia_module, "_nsys", lambda: "/usr/local/bin/nsys")
    monkeypatch.setattr(nvidia_module, "_sudo", lambda: "/usr/bin/sudo")
    devices = [(3, "GPU-a"), (5, "GPU-b")]

    monkeypatch.setattr(nvidia_module.os, "geteuid", lambda: 1000)
    # Default WEAVEPROF_HW_DEVICES=first selects only the primary device at full rate.
    raised_default = Nvidia().collector_command(
        HardwareMode.SUDO, False, {}, tmp_path, H20, devices
    )
    assert raised_default[:5] == [
        "/usr/bin/sudo",
        "-n",
        "/usr/local/bin/nsys",
        "profile",
        "--run-as=me",
    ]
    assert "--wait=primary" in raised_default
    assert "--gpu-metrics-devices=3" in raised_default
    assert "--gpu-metrics-set=gh100" in raised_default
    assert "--gpu-metrics-frequency=200000" in raised_default
    assert not any(
        a.startswith(("TMPDIR=", "--preserve-env", "-e", "--env-var")) for a in raised_default
    )

    # Explicit WEAVEPROF_HW_DEVICES=all samples every visible device with budgeted frequency.
    raised = Nvidia().collector_command(
        HardwareMode.SUDO, False, {"WEAVEPROF_HW_DEVICES": "all"}, tmp_path, H20, devices
    )
    assert raised[:5] == ["/usr/bin/sudo", "-n", "/usr/local/bin/nsys", "profile", "--run-as=me"]
    assert "--wait=primary" in raised
    assert "--gpu-metrics-devices=3,5" in raised and "--gpu-metrics-set=gh100" in raised
    assert "--gpu-metrics-frequency=100000" in raised
    assert not any(a.startswith(("TMPDIR=", "--preserve-env", "-e", "--env-var")) for a in raised)

    # Already root (euid == 0): behaves like DIRECT with no sudo or --run-as.
    monkeypatch.setattr(nvidia_module.os, "geteuid", lambda: 0)
    as_root = Nvidia().collector_command(HardwareMode.SUDO, False, {}, tmp_path, H20, devices)
    assert as_root[:2] == ["/usr/local/bin/nsys", "profile"]
    assert "--wait=primary" in as_root and "sudo" not in as_root[0]
    assert not any(a.startswith("--run-as=") for a in as_root)

    # DIRECT and trace-only modes never elevate and always include --wait=primary.
    monkeypatch.setattr(nvidia_module.os, "geteuid", lambda: 1000)
    direct = Nvidia().collector_command(HardwareMode.DIRECT, False, {}, tmp_path, H20, devices)
    assert direct[:2] == ["/usr/local/bin/nsys", "profile"] and "--wait=primary" in direct
    timed = Nvidia().collector_command(HardwareMode.SUDO, True, {}, tmp_path / "t", H20, devices)
    assert timed[:2] == ["/usr/local/bin/nsys", "profile"] and "--wait=primary" in timed
    assert not any("gpu-metrics" in a for a in timed)


def test_weaveprof_nsys_env_overrides_path_lookup(tmp_path, monkeypatch):
    custom = tmp_path / "custom_nsys"
    custom.write_text("#!/bin/sh\necho 'NVIDIA Nsight Systems version 2026.2.0'\n")
    custom.chmod(0o755)
    monkeypatch.setenv("WEAVEPROF_NSYS", str(custom))
    ok, why = capture.available(H20, HardwareMode.OFF)
    assert ok and str(custom) in why
    cmd = Nvidia().collector_command(HardwareMode.OFF, True, {}, tmp_path, H20)
    assert cmd[0] == str(custom)

    monkeypatch.setenv("WEAVEPROF_NSYS", str(tmp_path / "missing_nsys"))
    ok_missing, why_missing = capture.available(H20, HardwareMode.OFF)
    assert not ok_missing and "WEAVEPROF_NSYS" in why_missing


def test_weaveprof_nsys_reaches_child_launcher_without_nsys_on_path(tmp_path, monkeypatch):
    """End-to-end propagation: WEAVEPROF_NSYS passes through runner._environment to the
    child launcher even when PATH has no nsys (or holds a different nsys binary)."""
    custom_dir = tmp_path / "custom_collector"
    custom_dir.mkdir()
    custom_nsys = custom_dir / "my-nsys"
    custom_nsys.write_text(FAKE_NSYS)
    custom_nsys.chmod(0o755)

    # Plant a failing decoy nsys on PATH to prove WEAVEPROF_NSYS wins over PATH.
    decoy_dir = tmp_path / "decoy_bin"
    decoy_dir.mkdir()
    decoy_nsys = decoy_dir / "nsys"
    decoy_nsys.write_text("#!/bin/sh\necho decoy >&2\nexit 99\n")
    decoy_nsys.chmod(0o755)

    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (inputs / "probe.json").write_text("{}")
    (inputs / "run.json").write_text("{}")
    copy = runner.make_copy(source, inputs, tmp_path / "work", "orig")

    # 1. Only WEAVEPROF_NSYS set, PATH has no nsys at all (only system dirs without nsys).
    monkeypatch.setenv("WEAVEPROF_NSYS", str(custom_nsys))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    assert nvidia_module.shutil.which("nsys") is None
    out1 = copy.parent / "r_no_path"
    prefix1 = capture.command_prefix(H20, HardwareMode.OFF, True, out1)
    spec = RunSpec(run=["/bin/sh", "-c", "echo ran > marker.txt"])
    res1 = runner.run(copy, spec, RunPlan(calls=1), prefix1, {}, out1)
    assert res1.exit_code == 0, res1.log.read_text()
    assert (copy / "marker.txt").read_text().strip() == "ran"
    assert (custom_dir / "nsys_args.txt").read_text().splitlines()[0] == "profile"
    seen1 = json.loads((out1 / capture.RAW_DIR / capture.LAUNCH_FILE).read_text())
    assert seen1["collector"][0] == str(custom_nsys)
    capture._cleanup_raw(out1 / capture.RAW_DIR, out1, False)

    # 2. PATH holds a failing decoy nsys, but WEAVEPROF_NSYS still selects custom_nsys.
    (custom_dir / "nsys_args.txt").unlink()
    monkeypatch.setenv("PATH", f"{decoy_dir}{os.pathsep}/usr/bin:/bin")
    out2 = copy.parent / "r_decoy"
    prefix2 = capture.command_prefix(H20, HardwareMode.OFF, True, out2)
    res2 = runner.run(copy, spec, RunPlan(calls=1), prefix2, {}, out2)
    assert res2.exit_code == 0, res2.log.read_text()
    assert (custom_dir / "nsys_args.txt").is_file()
    capture._cleanup_raw(out2 / capture.RAW_DIR, out2, False)


def test_launch_refuses_symlinked_raw_dir_and_launch_file_leaving_targets_untouched(
    tmp_path, fake_nsys
):
    """Pre-existing symlinks on raw_dir or launch.json must be rejected before any chmod
    or write, keeping external directory permissions and contents unchanged."""
    outside = tmp_path / "outside"
    outside.mkdir()
    outside.chmod(0o755)
    keep = outside / "keep.txt"
    keep.write_text("untouched")

    raw_link = tmp_path / "run1" / capture.RAW_DIR
    raw_link.parent.mkdir()
    raw_link.symlink_to(outside)
    with pytest.raises(PermissionError, match="symlinked raw directory"):
        capture.launch(H20, HardwareMode.OFF, True, raw_link, ["true"])
    assert stat.S_IMODE(outside.stat().st_mode) == 0o755
    assert keep.read_text() == "untouched"
    assert not (outside / capture.LAUNCH_FILE).exists()

    # Real raw_dir, but launch.json inside it is a symlink pointing outside.
    raw_real = tmp_path / "run2" / capture.RAW_DIR
    raw_real.mkdir(parents=True)
    (raw_real / capture.LAUNCH_FILE).symlink_to(keep)
    with pytest.raises(PermissionError, match="symlink"):
        capture.launch(H20, HardwareMode.OFF, True, raw_real, ["true"])
    assert keep.read_text() == "untouched"


def test_the_devices_to_sample_are_the_ones_the_lock_gave(tools):
    every = [(0, "GPU-aaaa0000-1111"), (1, "GPU-bbbb0000-2222"), (2, "GPU-1ccc0000-3333")]
    nv = Nvidia()
    # Default WEAVEPROF_HW_DEVICES=first selects only the primary visible GPU.
    assert nv.hardware_devices({}) == [every[0]]
    assert nv.hardware_devices({"CUDA_VISIBLE_DEVICES": "2,0"}) == [every[2]]
    assert nv.hardware_devices({"CUDA_VISIBLE_DEVICES": "GPU-bbbb0000"}) == [every[1]]
    assert nv.hardware_devices({"CUDA_VISIBLE_DEVICES": "1,2"}) == [every[1]]
    assert nv.hardware_devices({"CUDA_VISIBLE_DEVICES": "GPU-1ccc"}) == [every[2]]
    # Explicit WEAVEPROF_HW_DEVICES=all returns all visible GPUs in CUDA_VISIBLE_DEVICES order.
    all_env = {"WEAVEPROF_HW_DEVICES": "all"}
    assert nv.hardware_devices(all_env) == every
    assert nv.hardware_devices({**all_env, "CUDA_VISIBLE_DEVICES": "2,0"}) == [every[2], every[0]]
    assert nv.hardware_devices({**all_env, "CUDA_VISIBLE_DEVICES": "1,2"}) == [every[1], every[2]]
    with pytest.raises(ValueError, match="not one GPU"):
        nv.hardware_devices({"CUDA_VISIBLE_DEVICES": "7"})


def test_available_sudo_checks_binaries_only_and_never_runs_sudo(tools, monkeypatch):
    """Non-root SUDO checks nsys and sudo binaries without invoking `sudo -n -l`."""
    monkeypatch.setattr(nvidia_module.os, "geteuid", lambda: 1000)
    ok, why = capture.available(H20, HardwareMode.SUDO)
    assert ok and str(tools / "sudo") in why and str(tools / "nsys") in why
    assert not (tools / "sudo_args.txt").exists()

    monkeypatch.setattr(nvidia_module, "_find_sudo", lambda: None)
    ok_no_sudo, why_no_sudo = capture.available(H20, HardwareMode.SUDO)
    assert not ok_no_sudo and "sudo" in why_no_sudo


def test_available_direct_checks_privilege_and_nonzero_exit_code(tmp_path, monkeypatch):
    bin_dir = tmp_path / "b"
    bin_dir.mkdir()
    nsys = bin_dir / "nsys"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("WEAVEPROF_NSYS", raising=False)

    nsys.write_text("#!/bin/sh\necho 'GPU 0 - Insufficient privilege, see ERR'\nexit 0\n")
    nsys.chmod(0o755)
    ok, why = capture.available(H20, HardwareMode.DIRECT)
    assert not ok and "ERR_NVGPUCTRPERM" in why

    # Non-zero exit status without the privilege string must also be reported as unavailable.
    nsys.write_text("#!/bin/sh\necho 'CUDA driver initialization failed' >&2\nexit 2\n")
    ok_err, why_err = capture.available(H20, HardwareMode.DIRECT)
    assert not ok_err and "exit" in why_err and "2" in why_err

    # Exit 0 without privilege errors succeeds for both DIRECT and root SUDO.
    nsys.write_text("#!/bin/sh\necho '0: NVIDIA H20'\nexit 0\n")
    assert capture.available(H20, HardwareMode.DIRECT)[0] is True
    monkeypatch.setattr(nvidia_module.os, "geteuid", lambda: 0)
    assert capture.available(H20, HardwareMode.SUDO)[0] is True


def test_with_sudo_the_program_gets_its_own_environment_back_from_a_private_file(
    tmp_path, tools, monkeypatch
):
    """Non-root SUDO passes the environment through a 0600 file and restores it with
    collector injection variables; the file is deleted before exec."""
    monkeypatch.setattr(nvidia_module, "_user", lambda: "me")
    monkeypatch.setattr(nvidia_module.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(capture.os, "geteuid", lambda: 1000)
    # The assertion below is that the engine adds no sudo identity of its own: a host
    # that already exports SUDO_USER must not leak it into the run's own environment.
    monkeypatch.delenv("SUDO_USER", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RUN_VARIABLE", "from run.json")
    monkeypatch.setenv("LD_PRELOAD", "mine.so")
    raw, seen = tmp_path / "out" / capture.RAW_DIR, tmp_path / "seen.json"
    program = [
        sys.executable,
        "-c",
        f"import json, os; json.dump(dict(os.environ), open({str(seen)!r}, 'w'))",
    ]
    child = os.fork()
    if child == 0:
        try:
            capture.launch(H20, HardwareMode.SUDO, False, raw, program)
        finally:
            os._exit(99)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    env = json.loads(seen.read_text())
    assert env["RUN_VARIABLE"] == "from run.json" and env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["NSYS_FAKE"] == "1" and env["LD_PRELOAD"] == "inject.so mine.so"
    assert "SUDO_USER" not in env and env.get("HOME") != "/root"
    assert not (raw / capture.ENV_FILE).exists()
    args = (tools / "sudo_args.txt").read_text().split("\n")
    assert args[:4] == ["-n", str(tools / "nsys"), "profile", "--run-as=me"]
    assert "--wait=primary" in args and "--gpu-metrics-devices=1" in args
    assert "from run.json" not in "".join(args)
    launched = json.loads((raw / capture.LAUNCH_FILE).read_text())
    assert launched["mode"] == "sudo" and launched["hardware_devices"] == [[1, "GPU-bbbb0000-2222"]]
    assert launched["frequency_hz"] == 200000
    capture._cleanup_raw(raw, tmp_path / "out", False)
    assert not Path(launched["collector_tmp"]).exists()


def test_as_root_sudo_mode_runs_collector_directly_without_sudo(tmp_path, tools, monkeypatch):
    """When euid == 0, SUDO mode executes nsys directly without invoking sudo or _restore_env."""
    monkeypatch.setattr(nvidia_module.os, "geteuid", lambda: 0)
    monkeypatch.setattr(capture.os, "geteuid", lambda: 0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RUN_VARIABLE", "kept-direct")
    raw, seen = tmp_path / "out" / capture.RAW_DIR, tmp_path / "seen.json"
    program = [
        sys.executable,
        "-c",
        f"import json, os; json.dump(dict(os.environ), open({str(seen)!r}, 'w'))",
    ]
    child = os.fork()
    if child == 0:
        try:
            capture.launch(H20, HardwareMode.SUDO, False, raw, program)
        finally:
            os._exit(99)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert not (tools / "sudo_args.txt").exists()
    env = json.loads(seen.read_text())
    assert env["RUN_VARIABLE"] == "kept-direct" and env["NSYS_FAKE"] == "1"
    launched = json.loads((raw / capture.LAUNCH_FILE).read_text())
    capture._cleanup_raw(raw, tmp_path / "out", False)
    assert not Path(launched["collector_tmp"]).exists()


def test_launch_gives_the_collector_the_vendors_own_sampling_environment(tmp_path, monkeypatch):
    """A vendor that samples counters from inside the target needs its tool variables in
    the collector's environment, pointed at the same private scratch dir the trace goes to."""
    seen = tmp_path / "env.json"

    class SamplingVendor:
        name = "nvidia"
        devices_variable = "CUDA_VISIBLE_DEVICES"
        collector_variables = ("WP_DCS_", "ROCP_TOOL_LIBRARIES")

        def hardware_devices(self, env):
            return [(0, "GPU-aaaa0000-1111")]

        def collector_command(self, mode, trace_only, env, raw_dir, platform, devices=(), **kw):
            script = f"import json, os; json.dump(dict(os.environ), open({str(seen)!r}, 'w'))"
            return [sys.executable, "-c", script]

        def collector_environment(
            self, mode, trace_only, env, raw_dir, platform, devices=(), output_dir=None
        ):
            assert mode == HardwareMode.DIRECT and not trace_only
            assert devices == [(0, "GPU-aaaa0000-1111")]
            return {
                "WP_DCS_OUT": str(output_dir / "wp_dcs.txt"),
                "ROCP_TOOL_LIBRARIES": "libtool.so",
            }

    monkeypatch.setattr(capture, "vendor_of", lambda p: SamplingVendor())
    raw = tmp_path / "out" / capture.RAW_DIR
    child = os.fork()
    if child == 0:
        try:
            capture.launch(H20, HardwareMode.DIRECT, False, raw, ["true"])
        finally:
            os._exit(99)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    env = json.loads(seen.read_text())
    launched = json.loads((raw / capture.LAUNCH_FILE).read_text())
    assert env["ROCP_TOOL_LIBRARIES"] == "libtool.so"
    assert env["WP_DCS_OUT"] == str(Path(launched["collector_tmp"]) / "wp_dcs.txt")
    assert env["TMPDIR"] == launched["collector_tmp"]
    capture._cleanup_raw(raw, tmp_path / "out", False)
    assert not Path(launched["collector_tmp"]).exists()


GPU4, GPU6 = 0x1000100000004, 0x1000100000006


def test_gpu_metrics_are_read_as_the_descriptions_curves(tmp_path):
    raw = tmp_path / capture.RAW_DIR
    make_export(raw)
    with sqlite3.connect(raw / "collect.sqlite") as db:
        db.execute(
            "CREATE TABLE TARGET_INFO_GPU_METRICS"
            " (typeId INTEGER, metricId INTEGER, metricName TEXT)"
        )
        db.execute(
            "CREATE TABLE GPU_METRICS"
            " (timestamp INTEGER, typeId INTEGER, metricId INTEGER, value REAL)"
        )
        names = [
            "Tensor Active [Throughput %]",
            "SMs Active [Throughput %]",
            "DRAM Read Bandwidth [Throughput %]",
            "DRAM Write Bandwidth [Throughput %]",
        ]
        db.executemany(
            "INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?, ?, ?)",
            [(t, i, n) for t in (GPU4, GPU6) for i, n in enumerate(names)]
            + [(t + 0x100, 99, "One Other Metric") for t in (GPU4, GPU6)],
        )
        rows = [
            (1000 + 5 * k, t, i, 10.0 + i + k + (100 if t == GPU6 else 0))
            for t in (GPU6, GPU4)
            for k in range(3)
            for i in range(4)
        ] + [(1000, GPU4 + 0x100, 99, 1.0), (1000, GPU6 + 0x100, 99, 1.0)]
        db.executemany("INSERT INTO GPU_METRICS VALUES (?, ?, ?, ?)", rows)
    launched = json.loads((raw / capture.LAUNCH_FILE).read_text())
    launched["hardware_devices"] = [[4, "GPU-aaaa0000-1111"], [6, "GPU-bbbb0000-2222"]]
    (raw / capture.LAUNCH_FILE).write_text(json.dumps(launched))
    with pytest.raises(ValueError, match="not one per device"):
        nvidia_module._hardware(raw / "collect.sqlite", H20, [(4, "a"), (7, "b")])
    data = capture.read(H20, tmp_path)
    hw = data.hardware
    assert hw.frequency_hz == 200000 and set(hw.samples) == {4, 6}
    assert hw.uuids == {4: "aaaa00001111", 6: "bbbb00002222"}
    first = hw.samples[4]
    assert first["time"].tolist() == [1000, 1005, 1010]
    assert first["tensor_active_pct"].tolist() == [40.0, 44.0, 48.0]
    assert first["sm_active_pct"].tolist() == [11.0, 12.0, 13.0]
    assert first["memory_bw_pct"].tolist() == [25.0, 27.0, 29.0]
    assert np.isnan(first["link_tx_pct"]).all() and hw.missing == (
        "link_tx_pct", "link_rx_pct", "sm_clock_mhz",
    )
    assert hw.samples[6]["sm_active_pct"].tolist() == [111.0, 112.0, 113.0]
    assert not raw.exists()


def test_gpu_metrics_preserve_full_int64_timestamp_precision(tmp_path):
    """64-bit nanosecond timestamps above 2**53 must not lose low bits through float64."""
    db_path = tmp_path / "metrics.sqlite"
    ts_a = 1_797_000_000_000_000_001
    ts_b = 1_797_000_000_000_000_002
    assert float(ts_a) == float(ts_b)  # would collide if converted to float64
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE TARGET_INFO_GPU_METRICS"
            " (typeId INTEGER, metricId INTEGER, metricName TEXT)"
        )
        db.execute(
            "CREATE TABLE GPU_METRICS"
            " (timestamp INTEGER, typeId INTEGER, metricId INTEGER, value REAL)"
        )
        db.execute(
            "INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?, ?, ?)",
            (GPU4, 0, "SMs Active [Throughput %]"),
        )
        db.executemany(
            "INSERT INTO GPU_METRICS VALUES (?, ?, ?, ?)",
            [(ts_a, GPU4, 0, 25.0), (ts_b, GPU4, 0, 75.0)],
        )
    hw = nvidia_module._hardware(db_path, H20, [(4, "GPU-aaaa")])
    assert hw is not None
    assert hw.samples[4]["time"].tolist() == [ts_a, ts_b]
    assert hw.samples[4]["sm_active_pct"].tolist() == [25.0, 75.0]


def test_the_trace_is_available_when_nsys_is(fake_nsys):
    ok, why = capture.available(H20, HardwareMode.OFF)
    assert ok and str(fake_nsys) in why


def test_the_collectors_report_stays_in_the_run_and_is_deleted(tmp_path, fake_nsys):
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (inputs / "probe.json").write_text("{}")
    (inputs / "run.json").write_text("{}")
    copy = runner.make_copy(source, inputs, tmp_path / "work", "orig")
    out_dir = copy.parent / "r1"
    spec = RunSpec(
        run=[sys.executable, "-c", "pass"],
        env={"WP_PASS_ALONG": "FAKE-canary-value-not-a-real-secret"},
    )
    prefix = capture.command_prefix(H20, HardwareMode.OFF, True, out_dir)
    out = runner.run(copy, spec, RunPlan(calls=1), prefix, {}, out_dir)
    assert out.exit_code == 0
    seen = json.loads((out_dir / capture.RAW_DIR / capture.LAUNCH_FILE).read_text())
    scratch = Path(seen["collector_tmp"])
    reports = sorted(p for p in scratch.glob("collect-*.nsys-rep") if p.is_file())
    assert len(reports) == 1 and re.fullmatch(r"collect-[0-9a-f]{16}\.nsys-rep", reports[0].name)
    with pytest.raises(subprocess.CalledProcessError):
        capture.read(H20, out_dir)
    assert not (out_dir / capture.RAW_DIR).exists()
    assert not scratch.exists()


def test_capture_data_carries_kernel_facts_only():
    assert [f.name for f in dataclasses.fields(CaptureData)] == [
        "source",
        "visible_devices",
        "kernels",
        "names",
        "mangled",
        "hardware",
        "session_start_mono_ns",
        "session_start_unix_ns",
        "dispatch_ids",
        "launch_geometry",
    ]
    assert [f.name for f in dataclasses.fields(HardwareData)] == [
        "source",
        "frequency_hz",
        "samples",
        "uuids",
        "missing",
        "resolution",
        "metadata",
    ]
    assert KERNEL.names == ("pid", "device", "start", "end", "name")


def test_the_profiled_kernels_launches_are_taken_by_its_mangled_name_per_process(tmp_path):
    raw = tmp_path / capture.RAW_DIR
    make_export(raw)
    data = capture.read(H20, tmp_path)
    found = capture.profiled_launches(data, "_Z4gemmv", [100, 101, 102])
    assert {pid: d.tolist() for pid, d in found.items()} == {100: [600], 101: [], 102: []}


def test_only_the_listed_injection_variables_come_back_from_the_collector():
    collector = {
        "NSYS_A": "1",
        "CUPTI_B": "2",
        "LD_PRELOAD": "inject.so",
        "LD_PRELOADX": "no",
        "HOME": "/root",
        "USER": "root",
        "SUDO_COMMAND": "nsys profile ...",
        "__GL_X": "no",
    }
    env = capture.injected(
        {"HOME": "/work/home", "LD_PRELOAD": "mine.so"}, collector, Nvidia.collector_variables
    )
    assert env == {
        "HOME": "/work/home",
        "LD_PRELOAD": "inject.so mine.so",
        "NSYS_A": "1",
        "CUPTI_B": "2",
    }


def test_frequency_budget_overrides_and_device_selection(tmp_path, tools, monkeypatch):
    """Single-GPU high rate, multi-GPU automatic budget, freq_override_hz,
    WEAVEPROF_HW_FREQ_HZ, and WEAVEPROF_HW_DEVICES=first|all all follow the priority rules."""
    monkeypatch.setattr(nvidia_module, "_user", lambda: "me")
    monkeypatch.setattr(nvidia_module, "_nsys", lambda: "/usr/local/bin/nsys")
    monkeypatch.setattr(nvidia_module, "_sudo", lambda: "/usr/bin/sudo")
    monkeypatch.setattr(nvidia_module.os, "geteuid", lambda: 1000)

    nv = Nvidia()
    b300 = load("b300")
    b200 = load("b200")
    one = [(0, "GPU-0")]
    four = [(i, f"GPU-{i}") for i in range(4)]
    eight = [(i, f"GPU-{i}") for i in range(8)]
    sixteen = [(i, f"GPU-{i}") for i in range(16)]

    # 1. Single-GPU and multi-GPU default (`first`): full primary rate on GPU 0.
    cmd_h20_1 = nv.collector_command(HardwareMode.DIRECT, False, {}, tmp_path, H20, one)
    cmd_b300_1 = nv.collector_command(HardwareMode.DIRECT, False, {}, tmp_path, b300, one)
    cmd_b200_1 = nv.collector_command(HardwareMode.DIRECT, False, {}, tmp_path, b200, one)
    assert "--gpu-metrics-frequency=200000" in cmd_h20_1
    assert "--gpu-metrics-frequency=200000" in cmd_b300_1
    assert "--gpu-metrics-frequency=200000" in cmd_b200_1
    assert "--gpu-metrics-set=gb10x" in cmd_b200_1
    assert "--gpu-metrics-set=gb11x" in cmd_b300_1

    # Unset WEAVEPROF_HW_DEVICES defaults to `first` even on 4/8 GPUs -> full single-GPU rate.
    for env_default in ({}, {"WEAVEPROF_HW_DEVICES": ""}, {"WEAVEPROF_HW_DEVICES": "invalid"}):
        cmd_def_h20 = nv.collector_command(
            HardwareMode.DIRECT, False, env_default, tmp_path, H20, four
        )
        assert "--gpu-metrics-devices=0" in cmd_def_h20
        assert "--gpu-metrics-frequency=200000" in cmd_def_h20
        cmd_def_b200 = nv.collector_command(
            HardwareMode.DIRECT, False, env_default, tmp_path, b200, eight
        )
        assert "--gpu-metrics-devices=0" in cmd_def_b200
        assert "--gpu-metrics-frequency=200000" in cmd_def_b200

    # 2. Explicit WEAVEPROF_HW_DEVICES=all: multi-GPU budget max(secondary, primary // n).
    all_env = {"WEAVEPROF_HW_DEVICES": "all"}
    assert "--gpu-metrics-frequency=50000" in nv.collector_command(
        HardwareMode.DIRECT, False, all_env, tmp_path, H20, four
    )
    assert "--gpu-metrics-frequency=50000" in nv.collector_command(
        HardwareMode.DIRECT, False, all_env, tmp_path, b300, four
    )
    assert "--gpu-metrics-frequency=25000" in nv.collector_command(
        HardwareMode.DIRECT, False, all_env, tmp_path, H20, eight
    )
    assert "--gpu-metrics-frequency=25000" in nv.collector_command(
        HardwareMode.DIRECT, False, all_env, tmp_path, b300, eight
    )
    assert "--gpu-metrics-frequency=20000" in nv.collector_command(
        HardwareMode.DIRECT, False, all_env, tmp_path, b300, sixteen
    )
    assert "--gpu-metrics-frequency=20000" in nv.collector_command(
        HardwareMode.DIRECT, False, all_env, tmp_path, H20, sixteen
    )

    # 3. Caller freq_override_hz wins over both env and defaults.
    cmd_override = nv.collector_command(
        HardwareMode.SUDO,
        False,
        {"WEAVEPROF_HW_FREQ_HZ": "150000"},
        tmp_path,
        H20,
        one,
        freq_override_hz=20000,
    )
    assert "--gpu-metrics-frequency=20000" in cmd_override

    # 4. WEAVEPROF_HW_FREQ_HZ valid positive int wins over budget; invalid values fall back.
    assert "--gpu-metrics-frequency=80000" in nv.collector_command(
        HardwareMode.DIRECT,
        False,
        {**all_env, "WEAVEPROF_HW_FREQ_HZ": "80000"},
        tmp_path,
        H20,
        four,
    )
    for bad in ("0", "-100", "abc", "", "20.5"):
        assert "--gpu-metrics-frequency=50000" in nv.collector_command(
            HardwareMode.DIRECT,
            False,
            {**all_env, "WEAVEPROF_HW_FREQ_HZ": bad},
            tmp_path,
            H20,
            four,
        )
        assert "--gpu-metrics-frequency=200000" in nv.collector_command(
            HardwareMode.DIRECT, False, {"WEAVEPROF_HW_FREQ_HZ": bad}, tmp_path, H20, four
        )

    # 5. Explicit WEAVEPROF_HW_DEVICES=first selects only the first GPU and keeps single-GPU rate.
    cmd_first_h20 = nv.collector_command(
        HardwareMode.DIRECT, False, {"WEAVEPROF_HW_DEVICES": "first"}, tmp_path, H20, four
    )
    assert "--gpu-metrics-devices=0" in cmd_first_h20
    assert "--gpu-metrics-frequency=200000" in cmd_first_h20
    cmd_first_b300 = nv.collector_command(
        HardwareMode.DIRECT, False, {"WEAVEPROF_HW_DEVICES": "first"}, tmp_path, b300, four
    )
    assert "--gpu-metrics-devices=0" in cmd_first_b300
    assert "--gpu-metrics-frequency=200000" in cmd_first_b300

    # hardware_devices() defaults to first and honors explicit all consistently with launch.json.
    assert nv.hardware_devices({"CUDA_VISIBLE_DEVICES": "2,0"}) == [(2, "GPU-1ccc0000-3333")]
    first_only = nv.hardware_devices(
        {"CUDA_VISIBLE_DEVICES": "2,0", "WEAVEPROF_HW_DEVICES": "first"}
    )
    assert first_only == [(2, "GPU-1ccc0000-3333")]
    assert len(nv.hardware_devices({"WEAVEPROF_HW_DEVICES": "all"})) == 3

    # Runner allow-list passes non-secret WEAVEPROF_HW_* while still blocking secret names.
    assert runner._allowed("WEAVEPROF_HW_FREQ_HZ") is True
    assert runner._allowed("WEAVEPROF_HW_DEVICES") is True
    assert runner._allowed("WEAVEPROF_HW_SECRET") is False

    # 6. Empty device list: never emit empty --gpu-metrics-* flags or fake frequency.
    for choice in ("first", "fIrst", "all", "ALL", "invalid", ""):
        env_empty = {nvidia_module.HW_DEVICES_ENV: choice}
        cmd_empty = nv.collector_command(HardwareMode.SUDO, False, env_empty, tmp_path, H20, [])
        assert not any(a.startswith("--gpu-metrics-") for a in cmd_empty)
        assert "sudo" not in cmd_empty[0]
        assert nv.effective_frequency_hz(H20, [], env_empty) is None
    assert nv.hardware_devices({"CUDA_VISIBLE_DEVICES": ""}) == []
    assert nv.hardware_devices({"CUDA_VISIBLE_DEVICES": "", "WEAVEPROF_HW_DEVICES": "first"}) == []

    # 7. Legacy custom low primary frequency: multi-GPU stays capped at primary (never exceeds it).
    low_custom = H20.model_copy(update={"metric_frequency_hz": 10000})
    assert nv.effective_frequency_hz(low_custom, one, {}) == 10000
    assert nv.effective_frequency_hz(low_custom, four, all_env) == 10000


def test_command_prefix_launch_and_read_propagate_actual_frequency(tmp_path, tools, monkeypatch):
    """command_prefix/launch record actual frequency_hz in launch.json and capture.read
    propagates it into HardwareData.frequency_hz and source."""
    # Default command_prefix omits --freq-hz; setting freq_override_hz appends it.
    plain = capture.command_prefix(H20, HardwareMode.DIRECT, False, tmp_path / "r0")
    assert "--freq-hz" not in plain
    overridden = capture.command_prefix(
        H20, HardwareMode.DIRECT, False, tmp_path / "r1", freq_override_hz=20000
    )
    assert overridden[overridden.index("--freq-hz") + 1] == "20000"

    # End-to-end via _main() with 3 visible GPUs, --freq-hz 20000, first, and empty visible list.
    monkeypatch.setattr(nvidia_module.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(capture.os, "geteuid", lambda: 1000)
    for label, extra_env, freq_arg, expected_hz, expected_devs, expected_mode in (
        ("default_first", {}, None, 200000, 1, "direct"),
        ("explicit_all", {"WEAVEPROF_HW_DEVICES": "all"}, None, 66666, 3, "direct"),
        ("explicit_first", {"WEAVEPROF_HW_DEVICES": "first"}, None, 200000, 1, "direct"),
        ("override_all", {"WEAVEPROF_HW_DEVICES": "all"}, 20000, 20000, 3, "direct"),
        ("override_first", {}, 20000, 20000, 1, "direct"),
        ("empty", {"CUDA_VISIBLE_DEVICES": ""}, None, None, 0, "off"),
    ):
        out_dir = tmp_path / label
        raw = out_dir / capture.RAW_DIR
        prefix = capture.command_prefix(
            H20, HardwareMode.DIRECT, False, out_dir, freq_override_hz=freq_arg
        )
        env = {**os.environ, **extra_env}
        if "CUDA_VISIBLE_DEVICES" not in extra_env:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        done = subprocess.run([*prefix, sys.executable, "-c", "pass"], env=env, capture_output=True)
        assert done.returncode == 0, done.stderr.decode()
        seen = json.loads((raw / capture.LAUNCH_FILE).read_text())
        assert seen["frequency_hz"] == expected_hz
        assert seen["mode"] == expected_mode
        assert len(seen["hardware_devices"]) == expected_devs
        args = (tools / "nsys_args.txt").read_text().splitlines()
        if expected_hz is not None:
            assert f"--gpu-metrics-frequency={expected_hz}" in args
        else:
            assert not any(a.startswith("--gpu-metrics-") for a in args)
        scratch = Path(seen["collector_tmp"])
        capture._cleanup_raw(raw, out_dir, False)
        assert not scratch.exists()

    # capture.read() propagates launch.json's frequency_hz into HardwareData.
    read_out = tmp_path / "read_case"
    raw = read_out / capture.RAW_DIR
    make_export(raw)
    with sqlite3.connect(raw / "collect.sqlite") as db:
        db.execute(
            "CREATE TABLE TARGET_INFO_GPU_METRICS"
            " (typeId INTEGER, metricId INTEGER, metricName TEXT)"
        )
        db.execute(
            "CREATE TABLE GPU_METRICS"
            " (timestamp INTEGER, typeId INTEGER, metricId INTEGER, value REAL)"
        )
        db.execute(
            "INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?, ?, ?)",
            (GPU4, 0, "SMs Active [Throughput %]"),
        )
        db.execute("INSERT INTO GPU_METRICS VALUES (?, ?, ?, ?)", (1000, GPU4, 0, 42.0))
    (raw / capture.LAUNCH_FILE).write_text(
        json.dumps(
            {
                "visible_devices": "4",
                "hardware_devices": [[4, "GPU-aaaa0000-1111"]],
                "frequency_hz": 50000,
                "capture_plan": {"configured_interval_ns": 20_000},
            }
        )
    )
    data = capture.read(H20, read_out)
    assert data.hardware is not None
    assert data.hardware.metadata["configured_interval_ns"] == 20_000
    assert data.hardware.frequency_hz == 50000
    assert "50000 Hz" in data.hardware.source


def test_collector_tmp_isolates_tmpdir_without_polluting_program_and_cleans_up(
    tmp_path, fake_nsys, monkeypatch
):
    """Collector writes to and uses a private 0700 local scratch dir as TMPDIR while the
    tested program sees its original TMPDIR (set or unset); read/_cleanup_raw removes it."""
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (inputs / "probe.json").write_text("{}")
    (inputs / "run.json").write_text("{}")
    copy = runner.make_copy(source, inputs, tmp_path / "work", "orig")
    out_dir = copy.parent / "r1"
    program_tmpdir = tmp_path / "program_tmpdir.txt"
    spec = RunSpec(
        run=[
            sys.executable,
            "-c",
            f"import os, pathlib; pathlib.Path({str(program_tmpdir)!r}).write_text("
            "os.environ.get('TMPDIR', '<UNSET>'))",
        ]
    )
    prefix = capture.command_prefix(H20, HardwareMode.OFF, True, out_dir)
    outcome = runner.run(copy, spec, RunPlan(calls=1), prefix, {}, out_dir)
    assert outcome.exit_code == 0, outcome.log.read_text()

    raw = out_dir / capture.RAW_DIR
    seen = json.loads((raw / capture.LAUNCH_FILE).read_text())
    collector_tmp = Path(seen["collector_tmp"])
    assert collector_tmp.is_dir()
    assert stat.S_IMODE(collector_tmp.stat().st_mode) == 0o700
    assert collector_tmp.name.startswith(capture.COLLECTOR_TMP_PREFIX)
    assert collector_tmp.parent.resolve() in capture._allowed_tmp_roots()

    # FAKE_NSYS wrote its own env into collect-*.nsys-rep inside collector_tmp.
    (rep,) = collector_tmp.glob("collect-*.nsys-rep")
    collector_env_lines = rep.read_text().splitlines()
    assert f"TMPDIR={collector_tmp}" in collector_env_lines

    # Tested program saw runner's original home/tmp TMPDIR, NOT collector_tmp.
    expected_prog_tmp = str(copy.parent / "home-orig" / "tmp")
    assert program_tmpdir.read_text() == expected_prog_tmp
    assert program_tmpdir.read_text() != str(collector_tmp)

    # capture.read() removes BOTH raw_dir and collector_tmp in one cleanup call.
    real_cleanup_tmp = capture._cleanup_collector_tmp
    cleanup_calls: list[tuple] = []

    def spy_cleanup_tmp(rec, sudo_flag):
        cleanup_calls.append((rec, sudo_flag))
        return real_cleanup_tmp(rec, sudo_flag)

    monkeypatch.setattr(capture, "_cleanup_collector_tmp", spy_cleanup_tmp)
    with pytest.raises(subprocess.CalledProcessError):
        capture.read(H20, out_dir)
    assert len(cleanup_calls) == 1
    assert not raw.exists()
    assert not collector_tmp.exists()

    # Also verify unset TMPDIR stays unset for the tested program, and _cleanup_raw cleans up.
    out2 = tmp_path / "unset_case"
    raw2 = out2 / capture.RAW_DIR
    seen_unset = tmp_path / "unset_tmpdir.txt"
    prefix2 = capture.command_prefix(H20, HardwareMode.OFF, True, out2)
    env_no_tmp = {k: v for k, v in os.environ.items() if k != "TMPDIR"}
    done = subprocess.run(
        [
            *prefix2,
            sys.executable,
            "-c",
            f"import os, pathlib; pathlib.Path({str(seen_unset)!r}).write_text("
            "'PRESENT' if 'TMPDIR' in os.environ else 'UNSET')",
        ],
        env=env_no_tmp,
        capture_output=True,
    )
    assert done.returncode == 0, done.stderr.decode()
    assert seen_unset.read_text() == "UNSET"
    collector_tmp2 = Path(json.loads((raw2 / capture.LAUNCH_FILE).read_text())["collector_tmp"])
    assert collector_tmp2.is_dir()
    capture._cleanup_raw(raw2, out2, sudo_cleanup=False)
    assert not raw2.exists() and not collector_tmp2.exists()


def test_sudo_non_root_outputs_to_local_scratch_across_env_reset_and_restores_program(
    tmp_path, tools, monkeypatch
):
    """Under non-root SUDO with env_reset, collector writes --output directly into the
    local 0700 scratch dir (immune to env_reset, compatible with restricted sudoers),
    never receives shared TMPDIR, and the tested program restores its original TMPDIR."""
    collector_obs = tmp_path / "collector_obs.json"
    program_obs = tmp_path / "program_obs.json"
    # Replace fake nsys so it records its ACTUAL seen --output dir, permissions, and TMPDIR,
    # then writes a valid sqlite report into that output dir and execs the wrapped program.
    nsys_script = f"""#!{sys.executable}
import json, os, sqlite3, stat, sys
from pathlib import Path
args = sys.argv[1:]
out_arg = next(a.split("=", 1)[1] for a in args if a.startswith("--output="))
out_dir = Path(out_arg).parent
Path({str(collector_obs)!r}).write_text(json.dumps({{
    "output_dir": str(out_dir),
    "output_mode": stat.S_IMODE(os.lstat(out_dir).st_mode),
    "tmpdir": os.environ.get("TMPDIR"),
}}))
with sqlite3.connect(out_arg + ".sqlite") as db:
    db.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
    db.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL"
        " (globalPid INTEGER, deviceId INTEGER, start INTEGER, end INTEGER,"
        " mangledName INTEGER, demangledName INTEGER)"
    )
    db.execute("INSERT INTO StringIds VALUES (1, 'k')")
    db.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, 0, 100, 200, 1, 1)", (42 << 24,)
    )
i = 1
while i < len(args) and args[i].startswith("--"):
    i += 1
env = dict(os.environ)
env["NSYS_FAKE"] = "1"
os.execvpe(args[i], args[i:], env)
"""
    (tools / "nsys").write_text(nsys_script)
    (tools / "nsys").chmod(0o755)
    monkeypatch.setattr(nvidia_module, "_user", lambda: "me")
    monkeypatch.setattr(nvidia_module.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(capture.os, "geteuid", lambda: 1000)

    orig_tmpdir = str(tmp_path / "shared_nfs_tmpdir")
    out_dir = tmp_path / "run6"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("TMPDIR", orig_tmpdir)
    prefix = capture.command_prefix(H20, HardwareMode.SUDO, False, out_dir)
    program = [
        sys.executable,
        "-c",
        f"import json, os, pathlib; pathlib.Path({str(program_obs)!r}).write_text("
        "json.dumps({'tmpdir': os.environ.get('TMPDIR'), 'nsys': os.environ.get('NSYS_FAKE')}))",
    ]
    child = os.fork()
    if child == 0:
        try:
            capture._main([*prefix[4:], *program])
        finally:
            os._exit(99)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0

    # Check sudo args stay strictly within minimal sudoers (no TMPDIR=/-E/--preserve-env).
    sudo_args = (tools / "sudo_args.txt").read_text().splitlines()
    assert sudo_args[:4] == ["-n", str(tools / "nsys"), "profile", "--run-as=me"]
    banned = ("TMPDIR=", "--preserve-env", "-e", "--env-var")
    assert not any(a.startswith(banned) for a in sudo_args)

    # Check what the collector ACTUALLY saw behind sudo env_reset.
    seen_by_collector = json.loads(collector_obs.read_text())
    scratch = Path(seen_by_collector["output_dir"])
    assert scratch.name.startswith(capture.COLLECTOR_TMP_PREFIX)
    assert scratch.parent.resolve() in capture._allowed_tmp_roots()
    assert seen_by_collector["output_mode"] == 0o700
    assert seen_by_collector["tmpdir"] is None  # env_reset cleared TMPDIR; never saw NFS tmpdir

    # Check what the tested program ACTUALLY saw: original TMPDIR restored + injection kept.
    seen_by_program = json.loads(program_obs.read_text())
    assert seen_by_program == {"tmpdir": orig_tmpdir, "nsys": "1"}

    # capture.read() reads the report from scratch (output_dir) and cleans up both dirs.
    data = capture.read(H20, out_dir, sudo_cleanup=True)
    assert data.names == ("k",)
    assert not (out_dir / capture.RAW_DIR).exists()
    assert not scratch.exists()


def test_create_collector_tmp_cleans_up_on_post_mkdir_failure_and_parent_recovers_missing_launch(
    tmp_path, monkeypatch
):
    """Failures after os.mkdir (e.g., fchmod) immediately delete the directory; a
    confirmed-created parent-bound dir is still cleaned when launch.json is missing;
    a pre-existing dir where mkdir failed (no creation proof) is never deleted."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setattr(capture, "_local_tmp_root", lambda: allowed)
    monkeypatch.setattr(capture.tempfile, "tempdir", str(allowed))

    # 1. Failure during fchmod after os.mkdir must not leak the directory.
    target = allowed / f"{capture.COLLECTOR_TMP_PREFIX}chmodfail"
    monkeypatch.setattr(
        capture.os, "fchmod", lambda fd, mode: (_ for _ in ()).throw(OSError("fchmod denied"))
    )
    with pytest.raises(OSError, match="fchmod denied"):
        capture._create_collector_tmp(target, "tok1", tmp_path / "out1")
    assert not target.exists()
    monkeypatch.undo()
    monkeypatch.setattr(capture, "_local_tmp_root", lambda: allowed)
    monkeypatch.setattr(capture.tempfile, "tempdir", str(allowed))

    # 2. Confirmed creation (OWNER_FILE written by _create_collector_tmp) then crash before
    # launch.json: parent _cleanup_raw cleans ONLY its bound dir, not another job.
    other_job = allowed / f"{capture.COLLECTOR_TMP_PREFIX}otherjob"
    other_job.mkdir(mode=0o700)
    os.chmod(other_job, 0o700)

    out2 = tmp_path / "out2"
    raw2 = out2 / capture.RAW_DIR
    raw2.mkdir(parents=True)
    prefix = capture.command_prefix(H20, HardwareMode.OFF, True, out2)
    bound_path = Path(prefix[prefix.index("--collector-tmp") + 1])
    bound_token = prefix[prefix.index("--collector-token") + 1]
    capture._create_collector_tmp(bound_path, bound_token, out2)
    assert not (raw2 / capture.LAUNCH_FILE).exists()

    capture._cleanup_raw(raw2, out2, sudo_cleanup=False)
    assert not bound_path.exists()
    assert other_job.is_dir()  # concurrent sibling job untouched

    # 3. Control: pre-existing same-named 0700 same-UID dir causes mkdir FileExistsError.
    # Without creation proof, neither ordinary nor sudo cleanup may touch it.
    sudo_calls: list[list[str]] = []
    fake_sudo = tmp_path / "fake_sudo"
    fake_sudo.write_text("#!/bin/sh\n")
    fake_sudo.chmod(0o755)
    monkeypatch.setattr(capture, "_SUDO", str(fake_sudo))
    monkeypatch.setattr(
        capture.subprocess,
        "run",
        lambda cmd, **kw: (sudo_calls.append(list(cmd)), subprocess.CompletedProcess(cmd, 0))[1],
    )
    out3 = tmp_path / "out3"
    raw3 = out3 / capture.RAW_DIR
    raw3.mkdir(parents=True)
    prefix3 = capture.command_prefix(H20, HardwareMode.OFF, True, out3)
    preexisting = Path(prefix3[prefix3.index("--collector-tmp") + 1])
    os.mkdir(preexisting, 0o700)
    os.chmod(preexisting, 0o700)
    (preexisting / "keep.txt").write_text("not ours")
    with pytest.raises(FileExistsError):
        capture._main([*prefix3[4:], "true"])
    capture._cleanup_raw(raw3, out3, sudo_cleanup=True)
    assert preexisting.is_dir() and (preexisting / "keep.txt").read_text() == "not ours"
    assert sudo_calls == []


def test_corrupted_launch_json_ino_still_reads_and_cleans_while_replacement_is_refused(
    tmp_path, monkeypatch
):
    """Corrupted collector_tmp_ino in launch.json does not break reading or cleaning
    when the actual directory and independent ownership/handoff records still match;
    an actually replaced directory (new inode) is refused by both read and cleanup."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setattr(capture, "_local_tmp_root", lambda: allowed)
    monkeypatch.setattr(capture.tempfile, "tempdir", str(allowed))

    sudo_calls: list[list[str]] = []
    fake_sudo = tmp_path / "fake_sudo"
    fake_sudo.write_text("#!/bin/sh\n")
    fake_sudo.chmod(0o755)
    monkeypatch.setattr(capture, "_SUDO", str(fake_sudo))
    monkeypatch.setattr(
        capture.subprocess,
        "run",
        lambda cmd, **kw: (sudo_calls.append(list(cmd)), subprocess.CompletedProcess(cmd, 0))[1],
    )

    def write_sqlite(where: Path) -> None:
        with sqlite3.connect(where / "collect.sqlite") as db:
            db.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
            db.execute(
                "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL"
                " (globalPid INTEGER, deviceId INTEGER, start INTEGER, end INTEGER,"
                " mangledName INTEGER, demangledName INTEGER)"
            )
            db.execute("INSERT INTO StringIds VALUES (1, 'k_local')")
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, 0, 10, 20, 1, 1)", (7 << 24,)
            )

    # 1. Corrupted launch.json inode (with independent handoff present AND absent):
    # read() still reads from verified scratch dir and cleans it up exactly once.
    for with_handoff in (True, False):
        out = tmp_path / f"corrupt_{with_handoff}"
        raw = out / capture.RAW_DIR
        raw.mkdir(parents=True)
        prefix = capture.command_prefix(H20, HardwareMode.OFF, True, out)
        scratch_path = Path(prefix[prefix.index("--collector-tmp") + 1])
        token = prefix[prefix.index("--collector-token") + 1]
        rec = capture._create_collector_tmp(scratch_path, token, out)
        write_sqlite(rec.path)
        if with_handoff:
            (raw / capture.SCRATCH_FILE).write_text(
                json.dumps(
                    {
                        "path": str(rec.path),
                        "token": rec.token,
                        "out_dir": str(rec.out_dir),
                        "dev": rec.dev,
                        "ino": rec.ino,
                    }
                )
            )
        (raw / capture.LAUNCH_FILE).write_text(
            json.dumps(
                {
                    "visible_devices": "0",
                    "collector_tmp": str(rec.path),
                    "collector_tmp_token": rec.token,
                    "collector_tmp_dev": rec.dev,
                    "collector_tmp_ino": rec.ino + 9999,  # corrupted field in launch.json
                }
            )
        )
        data = capture.read(H20, out, sudo_cleanup=False)
        assert data.names == ("k_local",)
        assert not rec.path.exists() and not raw.exists()

    # 2. Actually replaced directory on disk (different inode, even with forged OWNER_FILE
    # matching the new inode while independent .scratch.json keeps the original inode):
    # read() does not trust it and cleanup refuses to delete it.
    out_rep = tmp_path / "replaced"
    raw_rep = out_rep / capture.RAW_DIR
    raw_rep.mkdir(parents=True)
    prefix_rep = capture.command_prefix(H20, HardwareMode.OFF, True, out_rep)
    scratch_rep = Path(prefix_rep[prefix_rep.index("--collector-tmp") + 1])
    token_rep = prefix_rep[prefix_rep.index("--collector-token") + 1]
    rec_rep = capture._create_collector_tmp(scratch_rep, token_rep, out_rep)
    (raw_rep / capture.SCRATCH_FILE).write_text(
        json.dumps(
            {
                "path": str(rec_rep.path),
                "token": rec_rep.token,
                "out_dir": str(rec_rep.out_dir),
                "dev": rec_rep.dev,
                "ino": rec_rep.ino,
            }
        )
    )
    # Replace directory on disk -> brand-new inode; plant forged OWNER_FILE + marker file.
    import shutil

    # Keep the old directory alive under a sibling path so ext4 cannot recycle its inode.
    old_holder_rep = tmp_path / "replaced_inode_holder"
    os.rename(rec_rep.path, old_holder_rep)
    os.mkdir(rec_rep.path, 0o700)
    os.chmod(rec_rep.path, 0o700)
    new_st = os.lstat(rec_rep.path)
    assert new_st.st_ino != rec_rep.ino
    (rec_rep.path / "keep.txt").write_text("replaced dir")
    (rec_rep.path / capture.OWNER_FILE).write_text(
        json.dumps(
            {
                "token": rec_rep.token,
                "out_dir": str(rec_rep.out_dir),
                "dev": new_st.st_dev,
                "ino": new_st.st_ino,
            }
        )
    )
    (raw_rep / capture.LAUNCH_FILE).write_text(json.dumps({"visible_devices": "0"}))
    # Put no report in raw_rep so read() rejects (proving replaced scratch_rep was not used).
    with pytest.raises(Rejected):
        capture.read(H20, out_rep, sudo_cleanup=True)
    assert rec_rep.path.is_dir() and (rec_rep.path / "keep.txt").read_text() == "replaced dir"
    assert sudo_calls == []
    shutil.rmtree(rec_rep.path)
    shutil.rmtree(old_holder_rep)


def test_cleanup_collector_tmp_enforces_run_binding_symlinks_and_post_rmtree_identity(
    tmp_path, monkeypatch
):
    """Cleanup refuses unregistered same-UID dirs, symlinked launch.json, symlinks,
    outside roots, traversal, wrong prefixes, foreign UIDs, and dirs mutated after rmtree;
    verified run-bound locked dirs escalate only when sudo_cleanup=True."""
    allowed = tmp_path / "allowed_tmp"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    monkeypatch.setattr(capture, "_local_tmp_root", lambda: allowed)
    monkeypatch.setattr(capture.tempfile, "tempdir", str(allowed))

    sudo_calls: list[list[str]] = []
    fake_sudo = tmp_path / "fake_sudo"
    fake_sudo.write_text("#!/bin/sh\n")
    fake_sudo.chmod(0o755)
    monkeypatch.setattr(capture, "_SUDO", str(fake_sudo))

    def fake_run(cmd, **kwargs):
        sudo_calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(capture.subprocess, "run", fake_run)

    # 1. Same-UID concurrent job dir (unregistered, or with different run's marker) is refused.
    other_job = allowed / f"{capture.COLLECTOR_TMP_PREFIX}other-job"
    other_job.mkdir(mode=0o700)
    os.chmod(other_job, 0o700)
    (other_job / "keep.txt").write_text("concurrent")
    capture._cleanup_collector_tmp(other_job, sudo_cleanup=False)
    capture._cleanup_collector_tmp(other_job, sudo_cleanup=True)
    assert (other_job / "keep.txt").read_text() == "concurrent"

    # Tampered launch.json pointing to another job's directory must also be refused.
    tampered_out = tmp_path / "tampered"
    tampered_raw = tampered_out / capture.RAW_DIR
    tampered_raw.mkdir(parents=True)
    st_other = os.lstat(other_job)
    (tampered_raw / capture.LAUNCH_FILE).write_text(
        json.dumps(
            {
                "collector_tmp": str(other_job),
                "collector_tmp_token": "forged",
                "collector_tmp_dev": st_other.st_dev,
                "collector_tmp_ino": st_other.st_ino,
            }
        )
    )
    capture._cleanup_raw(tampered_raw, tampered_out, sudo_cleanup=True)
    assert (other_job / "keep.txt").read_text() == "concurrent"

    # 2. Symlinked launch.json is refused in BOTH capture.read() and _cleanup_raw().
    real_out = tmp_path / "bound_run"
    real_scratch = capture._create_collector_tmp(
        allowed / f"{capture.COLLECTOR_TMP_PREFIX}target1", "tok-target", real_out
    )
    spoof_json = outside / "spoof_launch.json"
    spoof_json.write_text(
        json.dumps(
            {
                "collector_tmp": str(real_scratch.path),
                "collector_tmp_token": real_scratch.token,
                "collector_tmp_dev": real_scratch.dev,
                "collector_tmp_ino": real_scratch.ino,
            }
        )
    )
    link_raw = real_out / capture.RAW_DIR
    link_raw.mkdir(parents=True)
    (link_raw / capture.LAUNCH_FILE).symlink_to(spoof_json)
    with pytest.raises(PermissionError, match="symlinked launch record"):
        capture.read(H20, real_out, sudo_cleanup=True)
    assert real_scratch.path.is_dir()  # symlinked launch.json never triggered cleanup
    capture._cleanup_collector_tmp(real_scratch, sudo_cleanup=False)
    assert not real_scratch.path.exists()

    # 3. Symlink, outside root, nested dir, traversal, wrong prefix, bare prefix, file, foreign uid.
    victim = outside / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("safe")
    symlink_tmp = allowed / f"{capture.COLLECTOR_TMP_PREFIX}link"
    symlink_tmp.symlink_to(victim)
    outside_prefixed = outside / f"{capture.COLLECTOR_TMP_PREFIX}outside"
    outside_prefixed.mkdir()
    nested = allowed / "sub" / f"{capture.COLLECTOR_TMP_PREFIX}nested"
    nested.mkdir(parents=True)
    wrong_prefix = allowed / "other-dir-123"
    wrong_prefix.mkdir()
    bare_prefix = allowed / capture.COLLECTOR_TMP_PREFIX
    bare_prefix.mkdir()
    regular_file = allowed / f"{capture.COLLECTOR_TMP_PREFIX}file"
    regular_file.write_text("data")
    for bad in (
        symlink_tmp,
        outside_prefixed,
        nested,
        Path(f"{allowed}/{capture.COLLECTOR_TMP_PREFIX}x/../sub"),
        wrong_prefix,
        bare_prefix,
        regular_file,
        Path(f"{capture.COLLECTOR_TMP_PREFIX}rel"),
    ):
        rec = capture._ScratchRecord(bad, "t", tmp_path / "o", os.getuid(), from_parent=True)
        capture._cleanup_collector_tmp(rec, sudo_cleanup=True)
    assert symlink_tmp.is_symlink() and (victim / "keep.txt").read_text() == "safe"
    assert outside_prefixed.is_dir() and nested.is_dir()
    assert wrong_prefix.is_dir() and bare_prefix.is_dir() and regular_file.is_file()

    # Foreign UID rejected even for a constructed record.
    foreign_rec = capture._create_collector_tmp(
        allowed / f"{capture.COLLECTOR_TMP_PREFIX}foreign", "tok-f", tmp_path / "of"
    )
    monkeypatch.setattr(capture.os, "getuid", lambda: foreign_rec.uid + 1)
    capture._cleanup_collector_tmp(foreign_rec, sudo_cleanup=True)
    assert foreign_rec.path.is_dir()
    monkeypatch.undo()
    monkeypatch.setattr(capture, "_local_tmp_root", lambda: allowed)
    monkeypatch.setattr(capture.tempfile, "tempdir", str(allowed))
    monkeypatch.setattr(capture, "_SUDO", str(fake_sudo))
    monkeypatch.setattr(capture.subprocess, "run", fake_run)
    capture._cleanup_collector_tmp(foreign_rec, sudo_cleanup=False)

    assert sudo_calls == []

    # 4. Run-bound dir mutated after ordinary rmtree (replaced with new inode) refuses sudo rm.
    swap_rec = capture._create_collector_tmp(
        allowed / f"{capture.COLLECTOR_TMP_PREFIX}swapped", "tok-swap", tmp_path / "oswap"
    )
    real_rmtree = capture.shutil.rmtree

    swap_holder = tmp_path / "swap_inode_holder"

    def swap_during_rmtree(path, ignore_errors=False):
        os.rename(path, swap_holder)  # keep original inode allocated so ext4 cannot recycle it
        os.mkdir(path, 0o700)  # recreated with a guaranteed DIFFERENT inode
        os.chmod(path, 0o700)

    monkeypatch.setattr(capture.shutil, "rmtree", swap_during_rmtree)
    capture._cleanup_collector_tmp(swap_rec, sudo_cleanup=True)
    assert sudo_calls == [] and swap_rec.path.is_dir()
    monkeypatch.setattr(capture.shutil, "rmtree", real_rmtree)
    real_rmtree(swap_rec.path)
    real_rmtree(swap_holder)

    # 5. Verified run-bound dir with locked subdir: sudo_cleanup=False never calls sudo;
    # sudo_cleanup=True re-verifies (dev, ino, uid, 0o700) and calls `sudo -n rm -rf`.
    valid_rec = capture._create_collector_tmp(
        allowed / f"{capture.COLLECTOR_TMP_PREFIX}ok123", "tok-ok", tmp_path / "ook"
    )
    locked = valid_rec.path / "root_owned"
    locked.mkdir()
    (locked / "buf.qdstrm").write_text("x")
    locked.chmod(0o555)
    try:
        capture._cleanup_collector_tmp(valid_rec, sudo_cleanup=False)
        assert sudo_calls == [] and valid_rec.path.is_dir()
        # Re-create OWNER_FILE if rmtree removed it during the False pass, then test True pass.
        if not (valid_rec.path / capture.OWNER_FILE).exists():
            capture._write_no_follow(
                valid_rec.path / capture.OWNER_FILE,
                json.dumps(
                    {
                        "token": valid_rec.token,
                        "out_dir": str(valid_rec.out_dir),
                        "dev": valid_rec.dev,
                        "ino": valid_rec.ino,
                    }
                ),
                mode=0o600,
                excl=True,
            )
        capture._cleanup_collector_tmp(valid_rec, sudo_cleanup=True)
        assert sudo_calls == [[str(fake_sudo), "-n", "rm", "-rf", str(valid_rec.path)]]
    finally:
        if locked.exists():
            locked.chmod(0o755)
        if valid_rec.path.exists():
            real_rmtree(valid_rec.path)


def test_launch_diagnostics_distinguishes_missing_mismatch_truncation_and_match():
    """launch_diagnostics builds compact JSON-safe per-PID trace facts before symbol filtering."""
    long_sym = "_Z20very_long_template_kernel_" + "x" * 160
    names = ("gemm", "helper_a", "helper_b", "helper_c", "helper_d")
    mangled = ("_Z4gemmv", long_sym, "_Z8helper_bv", "_Z8helper_cv", "_Z8helper_dv")
    rows = np.array(
        [
            # PID 100: matches target _Z4gemmv twice plus one other kernel on device 0.
            (100, 0, 100, 200, 0),
            (100, 0, 300, 400, 0),
            (100, 0, 500, 600, 2),
            # PID 101: ran 5 other kernels (4 unique symbols, 1 repeated, 1 >120 chars) on devs 1,2.
            (101, 2, 100, 150, 1),
            (101, 1, 200, 250, 1),
            (101, 1, 300, 350, 2),
            (101, 2, 400, 450, 3),
            (101, 2, 500, 550, 4),
            # PID 103: unexpected PID seen in trace with 1 unmatched kernel.
            (103, 0, 100, 120, 2),
        ],
        dtype=KERNEL,
    )
    data = CaptureData(
        source="nsys",
        visible_devices="0,1,2",
        kernels=rows,
        names=names,
        mangled=mangled,
        hardware=None,
    )
    diag = capture.launch_diagnostics(data, "_Z4gemmv", expected_pids=[100, 101, 102])
    assert list(diag.keys()) == [100, 101, 102, 103]
    # Matched PID: no sample_names.
    assert diag[100] == {
        "seen_in_trace": True,
        "total_kernels": 3,
        "matched_kernels": 2,
        "trace_devices": [0],
    }
    # Mismatched PID: sample_names has first 3 unique symbols, truncated to <=120 chars.
    assert diag[101] == {
        "seen_in_trace": True,
        "total_kernels": 5,
        "matched_kernels": 0,
        "trace_devices": [1, 2],
        "sample_names": [long_sym[:120], "_Z8helper_bv", "_Z8helper_cv"],
    }
    assert all(len(s) <= 120 for s in diag[101]["sample_names"])
    # Missing expected PID: seen_in_trace=False, zeros, no sample_names.
    assert diag[102] == {
        "seen_in_trace": False,
        "total_kernels": 0,
        "matched_kernels": 0,
        "trace_devices": [],
    }
    # Extra trace PID included too.
    assert diag[103]["seen_in_trace"] is True and diag[103]["sample_names"] == ["_Z8helper_bv"]
    # Strictly JSON-safe native Python types.
    assert json.loads(json.dumps(diag)) == {str(k): v for k, v in diag.items()}


def test_check_metric_set_parses_nsys_help_formats_whole_word_and_handles_errors(
    tmp_path, monkeypatch
):
    """capture.check_metric_set / Nvidia.check_metric_set verify platform.metric_set via
    `nsys profile --gpu-metrics-set=help` with whole-token matching and safe error reporting."""
    b200 = load("b200")
    b300 = load("b300")
    gb10_prefix = b200.model_copy(update={"metric_set": "gb10"})
    real_which = nvidia_module.shutil.which
    real_sub_run = nvidia_module.subprocess.run

    # 1. Missing nsys on PATH and invalid WEAVEPROF_NSYS.
    monkeypatch.delenv("WEAVEPROF_NSYS", raising=False)
    monkeypatch.setattr(nvidia_module.shutil, "which", lambda name: None)
    missing = capture.check_metric_set(b200)
    assert missing == {"name": "gb10x", "supported": None, "why": "nsys is not on PATH"}

    monkeypatch.setenv("WEAVEPROF_NSYS", "/no/such/nsys")
    bad_env = capture.check_metric_set(b200)
    assert bad_env["name"] == "gb10x" and bad_env["supported"] is None
    assert "WEAVEPROF_NSYS" in bad_env["why"]
    monkeypatch.delenv("WEAVEPROF_NSYS", raising=False)

    # 2. Subprocess timeout, OSError, non-zero exit, and unparseable output -> supported=None.
    monkeypatch.setattr(
        nvidia_module.shutil,
        "which",
        lambda name: "/usr/local/bin/nsys" if name == "nsys" else None,
    )

    def raise_timeout(cmd, **kwargs):
        assert cmd == ["/usr/local/bin/nsys", "profile", "--gpu-metrics-set=help"]
        assert kwargs["timeout"] == nvidia_module.ASK_TIMEOUT_S
        assert kwargs["env"]["TMPDIR"].startswith(str(Path(kwargs["env"]["TMPDIR"]).parent))
        raise subprocess.TimeoutExpired(cmd, nvidia_module.ASK_TIMEOUT_S)

    monkeypatch.setattr(nvidia_module.subprocess, "run", raise_timeout)
    timed_out = capture.check_metric_set(b200)
    assert timed_out["supported"] is None and "did not answer" in timed_out["why"]

    def raise_oserror(cmd, **kwargs):
        raise OSError("exec format error")

    monkeypatch.setattr(nvidia_module.subprocess, "run", raise_oserror)
    errored = capture.check_metric_set(b200)
    assert errored["supported"] is None and "failed to run" in errored["why"]

    monkeypatch.setattr(
        nvidia_module.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 2, "", "unknown option"),
    )
    nonzero = capture.check_metric_set(b200)
    assert nonzero["supported"] is None and "exited with status 2" in nonzero["why"]

    monkeypatch.setattr(
        nvidia_module.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "WARNING: no GPU found\n", ""),
    )
    unparsed = capture.check_metric_set(b200)
    assert unparsed["supported"] is None and "could not parse" in unparsed["why"]

    # 3. Tabular `Alias\tDescription` format: exact whole-token match (no prefix/substring match).
    tab_help = (
        "Alias\tDescription\n"
        "-----\t-----------\n"
        "tu10x\tGeneral Metrics for NVIDIA TU10x (any frequency)\n"
        "ga100\tGeneral Metrics for NVIDIA GA100 (any frequency)\n"
        "gh100\tGeneral Metrics for NVIDIA GH100 (any frequency)\n"
        "gb10x\tGeneral Metrics for NVIDIA GB10x (any frequency)\n"
        "gb10x-gfxt\tGraphics Metrics for NVIDIA GB10x\n"
    )
    monkeypatch.setattr(
        nvidia_module.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, tab_help, ""),
    )
    ok_b200 = capture.check_metric_set(b200)
    assert ok_b200["name"] == "gb10x" and ok_b200["supported"] is True
    assert "supported by /usr/local/bin/nsys" in ok_b200["why"]
    no_b300 = capture.check_metric_set(b300)
    assert no_b300["name"] == "gb11x" and no_b300["supported"] is False
    assert "not supported by /usr/local/bin/nsys" in no_b300["why"] and "gb10x" in no_b300["why"]
    # Prefix 'gb10' must NOT match 'gb10x'!
    assert capture.check_metric_set(gb10_prefix)["supported"] is False

    # 4. Indented `name: description` format: prose tokens (`not gb11x`) must NOT match.
    colon_help = (
        "Possible values for --gpu-metrics-set are:\n"
        "    ga100: NVIDIA GA100 (Ampere)\n"
        "    gh100: NVIDIA GH100 (Hopper)\n"
        "    gb10x-gfxt: NVIDIA GB10x graphics (not gb10x or gb11x)\n"
    )
    monkeypatch.setattr(
        nvidia_module.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, colon_help, ""),
    )
    assert capture.check_metric_set(H20)["supported"] is True
    # Neither `gb10x` nor `gb11x` is a standalone listed set (only `gb10x-gfxt` is).
    assert capture.check_metric_set(b200)["supported"] is False
    assert capture.check_metric_set(b300)["supported"] is False

    # 5. Inline `Possible values are '...'` and `[0] name - desc` / multi-space formats.
    inline_help = (
        "--gpu-metrics-set=<value>\n"
        "  Possible values are 'ga100', 'gh100', 'gb10x', 'gb11x'.\n"
    )
    monkeypatch.setattr(
        nvidia_module.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, inline_help, ""),
    )
    assert capture.check_metric_set(b200)["supported"] is True
    assert capture.check_metric_set(b300)["supported"] is True
    assert capture.check_metric_set(gb10_prefix)["supported"] is False

    indexed_help = (
        "Available metric sets:\n"
        "  [0] ga100 - General Metrics for GA100\n"
        "  gb10x       General Metrics for GB10x\n"
    )
    monkeypatch.setattr(
        nvidia_module.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, indexed_help, ""),
    )
    assert capture.check_metric_set(b200)["supported"] is True
    assert capture.check_metric_set(b300)["supported"] is False

    # Multi-line comma-separated list under header.
    multiline_help = "Possible values for --gpu-metrics-set:\n  tu10x, ga100,\n  gh100, gb10x\n"
    monkeypatch.setattr(
        nvidia_module.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, multiline_help, ""),
    )
    assert capture.check_metric_set(b200)["supported"] is True
    assert capture.check_metric_set(b300)["supported"] is False

    # 6. Regression edge cases: warnings, negative lines, parenthetical notes, option prefix,
    #    TemporaryDirectory OSError, and UnicodeDecodeError.
    # 6a. WARNING: Unsupported metric sets must NOT be treated as supported.
    monkeypatch.setattr(
        nvidia_module.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, "", "WARNING: Unsupported metric sets: gb10x\n"
        ),
    )
    warn_only = capture.check_metric_set(b200)
    assert warn_only["supported"] is None and "could not parse" in warn_only["why"]

    # 6b. Unavailable metric sets rejected while Available metric sets accepted.
    monkeypatch.setattr(
        nvidia_module.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, "Unavailable metric sets: gb10x\nAvailable metric sets: gh100\n", ""
        ),
    )
    assert capture.check_metric_set(b200)["supported"] is False
    assert capture.check_metric_set(H20)["supported"] is True

    # 6c. Parenthetical negation prose excluded from inline values.
    monkeypatch.setattr(
        nvidia_module.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, "Possible values are gh100, ga100 (not gb10x or gb11x).\n", ""
        ),
    )
    assert capture.check_metric_set(H20)["supported"] is True
    assert capture.check_metric_set(b200)["supported"] is False
    assert capture.check_metric_set(b300)["supported"] is False

    # 6d. Option-prefixed `--gpu-metrics-set: Possible values are ...` is parsed cleanly.
    monkeypatch.setattr(
        nvidia_module.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, "--gpu-metrics-set: Possible values are gb10x, gb11x\n", ""
        ),
    )
    assert capture.check_metric_set(b200)["supported"] is True
    assert capture.check_metric_set(b300)["supported"] is True
    assert capture.check_metric_set(H20)["supported"] is False

    # 6e. TemporaryDirectory creation OSError degrades safely to supported=None.
    with monkeypatch.context() as mp:
        mp.setattr(
            nvidia_module.tempfile,
            "TemporaryDirectory",
            lambda **kw: (_ for _ in ()).throw(OSError("read-only /tmp")),
        )
        tmp_err = capture.check_metric_set(b200)
        assert tmp_err["supported"] is None and "failed to run" in tmp_err["why"]

    # 6f. UnicodeDecodeError and real non-UTF-8 subprocess output (errors="replace") never raise.
    def raise_unicode(cmd, **kw):
        assert kw.get("encoding") == "utf-8" and kw.get("errors") == "replace"
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(nvidia_module.subprocess, "run", raise_unicode)
    uni_err = capture.check_metric_set(b200)
    assert uni_err["supported"] is None and "failed to run" in uni_err["why"]

    # Real subprocess printing invalid UTF-8 bytes beside valid metric set decodes safely.
    bad_utf8_nsys = tmp_path / "nsys_bad_utf8"
    bad_utf8_nsys.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stdout.buffer.write(b'Possible values are gh100, gb10x\\n\\xff\\xfe\\n')\n"
    )
    bad_utf8_nsys.chmod(0o755)
    with monkeypatch.context() as mp:
        mp.setattr(nvidia_module.shutil, "which", real_which)
        mp.setattr(nvidia_module.subprocess, "run", real_sub_run)
        mp.setenv("WEAVEPROF_NSYS", str(bad_utf8_nsys))
        decoded_ok = capture.check_metric_set(b200)
        assert decoded_ok["supported"] is True

    # 6g. Section-state, inline-exclusion, row-negation, and other-option guards + controls.
    # warn-section: WARNING negative header suppresses indented children until positive header.
    assert nvidia_module._parse_metric_sets("WARNING: Unsupported metric sets:\n    gb10x\n") == ()
    assert nvidia_module._parse_metric_sets(
        "WARNING: Unsupported metric sets:\n    gb10x\nAvailable metric sets:\n    gh100\n"
    ) == ("gh100",)
    # negative-table: Alias\tDescription inside negative section stays suppressed;
    # after a blank line, a top-level Alias\tDescription table resumes parsing (positive control).
    assert (
        nvidia_module._parse_metric_sets(
            "Unsupported metric sets:\nAlias\tDescription\ngb10x\tGeneral\n"
        )
        == ()
    )
    assert nvidia_module._parse_metric_sets(
        "Unsupported metric sets:\nAlias\tDescription\ngb10x\tGeneral\n\n"
        "Alias\tDescription\ngh100\tGeneral Metrics\n"
    ) == ("gh100",)
    # inline-exclusion: semicolon or negative keyword truncates inline enumeration.
    assert nvidia_module._parse_metric_sets(
        "Available metric sets: gh100; unsupported metric sets: gb10x\n"
    ) == ("gh100",)
    # table-negation: row descriptions saying not supported/unsupported/unavailable are skipped;
    # normal row descriptions remain accepted.
    assert nvidia_module._parse_metric_sets(
        "gb10x: not supported on this GPU\n"
        "gb11x\tUnsupported on this driver\n"
        "gh100: NVIDIA GH100 general metrics\n"
    ) == ("gh100",)
    # other-option: non-`--gpu-metrics-set` option lines are ignored; `--gpu-metrics-set:` works.
    assert nvidia_module._parse_metric_sets("--other: Possible values are gb10x\n") == ()
    assert nvidia_module._parse_metric_sets(
        "--other: Possible values are gb10x\n"
        "--gpu-metrics-set: Possible values are gh100, gb11x\n"
    ) == ("gh100", "gb11x")

    # 7. Fallback when vendor double omits check_metric_set.
    class MinimalVendor:
        name = "nvidia"

    monkeypatch.setattr(capture, "vendor_of", lambda p: MinimalVendor())
    unsupported_vendor = capture.check_metric_set(b200)
    assert unsupported_vendor == {
        "name": "gb10x",
        "supported": None,
        "why": "metric set check not supported by vendor",
    }


def test_vendor_neutral_platform_defaults_and_backward_compatible_labels():
    from tests.unit.test_decode import PLAN, PROBE, two_warps
    from weaveprof import backends as platforms
    from weaveprof.engine import decode, export
    from weaveprof.engine.export import Selection, figure
    from weaveprof.engine.model import RunPlan

    h20 = platforms.load("h20")
    assert (h20.unit_name, h20.lane_group_name, h20.hardware_resolution) == (
        "SM",
        "warp",
        "time_series",
    )
    assert HardwareData("src", 1000, {}, {}, ()).resolution == "time_series"
    assert RunPlan(calls=1).backend is None
    timeline = decode.timeline_of(two_warps(), 2, PLAN)
    shown = export.select([timeline], Selection(None, None))
    every_sm, one_sm = figure.layout(timeline, PROBE, shown)
    assert every_sm.rows == ("SM 0",)
    assert "per-SM" in every_sm.title
    assert one_sm.y_label == "SM 0 warp"
    assert "warps" in one_sm.title


def test_custom_unit_lane_labels_reach_layout_and_figure(tmp_path):
    pytest.importorskip("matplotlib")
    from tests.unit.test_decode import PLAN, PROBE, two_warps
    from weaveprof.backends.base import HardwareCurve
    from weaveprof.engine import decode, export
    from weaveprof.engine.export import Selection, figure

    timeline = decode.timeline_of(two_warps(), 2, PLAN)
    shown = export.select([timeline], Selection(None, None))
    panels = figure.layout(
        timeline, PROBE, shown, zoom_window=(0.0, 0.2), unit_name="CU", lane_group_name="wave"
    )
    assert panels[0].rows == ("CU 0",)
    assert "per-CU" in panels[0].title and "CU" in panels[0].y_label
    assert "waves" in panels[1].title
    assert panels[1].y_label == "CU 0 wave"
    assert "on CU 0" in panels[2].title and panels[2].y_label == "CU 0 zoom"

    samples = np.zeros(5, [("time", "<i8"), ("tensor_active_pct", "<f8")])
    samples["time"] = np.linspace(0, float(timeline.warps["end"].max()), 5).astype(int)
    samples["tensor_active_pct"] = [10.0, 20.0, 30.0, 40.0, 50.0]
    curves = (HardwareCurve(name="tensor_active_pct", metrics=(), label="MFMA %", short="MFMA"),)
    meta = figure.write(
        [timeline],
        PROBE,
        None,
        shown,
        tmp_path / "custom.png",
        4,
        samples,
        curves=curves,
        unit_name="CU",
        lane_group_name="wave",
    )
    assert meta["unit_name"] == "CU" and meta["lane_group_name"] == "wave"
    assert "Physical CUs" in meta["main_title"]
    assert "CUs × 2 waves/CTA" in meta["subtitle"]


def _per_dispatch_samples(rows):
    """`(start, end, pid, dispatch, correlation, value)` rows as one PMC aggregate table."""
    dtype = np.dtype(
        [("time", "<i8"), ("tensor_active_pct", "<f8"), ("pid", "<i8"), ("end_time", "<i8"),
         ("dispatch_id", "<i8"), ("correlation_id", "<i8")]
    )
    table = np.zeros(len(rows), dtype)
    for i, row in enumerate(rows):
        table[i] = (row[0], row[5], row[2], row[1], row[3], row[4])
    return table


def test_align_hardware_per_dispatch_binds_one_exact_dispatch_identity():
    from tests.unit.test_decode import PLAN, two_warps
    from weaveprof.engine import decode

    timeline = decode.timeline_of(two_warps(), 2, PLAN)
    # Adjacent dispatches [0,200] at 90% and [200,400] at 10%: a right-closed membership
    # test adopts the neighbour's start and averages both to 50% (P0-4).
    samples = _per_dispatch_samples(
        [(0, 200, 4242, 1, 7, 90.0), (200, 400, 4242, 2, 8, 10.0)]
    )
    aligned, block = decode.align_hardware(
        timeline, (0, 200), samples, "collector", resolution="per_dispatch", dispatch_pid=4242,
        dispatch_identity=(1, 7),
    )
    assert aligned is not None and len(aligned) == 2
    assert list(aligned["time"]) == [0, 200]
    assert aligned["tensor_active_pct"].tolist() == [90.0, 90.0]
    assert block["resolution"] == "per_dispatch"
    assert block["sample_period_ns"] is None
    assert block["available"] is True and block["samples_in_window"] == 1
    assert block["dispatch_pid"] == 4242
    assert set(aligned.dtype.names) == {"time", "tensor_active_pct"}  # identity is not a curve
    second, block2 = decode.align_hardware(
        timeline, (200, 400), samples, "collector", resolution="per_dispatch", dispatch_pid=4242,
        dispatch_identity=(2, 8),
    )
    assert second is not None and second["tensor_active_pct"].tolist() == [10.0, 10.0]
    assert block2["samples_in_window"] == 1
    # A launch whose dispatch identity has no exact aggregate is refused, never averaged.
    rejected, bad = decode.align_hardware(
        timeline, (0, 600), samples, "collector", resolution="per_dispatch", dispatch_pid=4242,
        dispatch_identity=(3, 9),
    )
    assert rejected is None and bad["not_collected"] is True
    assert "no per-dispatch aggregate exactly matches" in bad["why"]
    # Another process's aggregate is never adopted for this dispatch (P0-2).
    other, why = decode.align_hardware(
        timeline, (0, 200), samples, "collector", resolution="per_dispatch", dispatch_pid=99,
        dispatch_identity=(1, 7),
    )
    assert other is None and why["not_collected"] is True


def test_per_dispatch_region_hardware_is_unavailable_not_the_dispatch_mean():
    from tests.unit.test_decode import PLAN, two_warps
    from weaveprof.engine import decode

    timeline = decode.timeline_of(two_warps(), 2, PLAN)
    aligned = np.zeros(2, [("time", "<i8"), ("tensor_active_pct", "<f8")])
    aligned["time"] = [0, 200]
    aligned["tensor_active_pct"] = [42.0, 42.0]
    per_region = decode.region_hardware(timeline, aligned, "per_dispatch")
    assert set(per_region) == set(timeline.refs)
    # A whole-dispatch aggregate has no region-level time resolution: it is reported as
    # unavailable, never copied onto every region as if each had been measured (P0-4).
    assert all(row["tensor_active_pct"] is None for row in per_region.values())


def test_figure_draws_per_dispatch_as_annotated_constant_band_without_khz(tmp_path):
    pytest.importorskip("matplotlib")
    from tests.unit.test_decode import PLAN, PROBE, two_warps
    from weaveprof.backends.base import HardwareCurve
    from weaveprof.engine import decode, export
    from weaveprof.engine.export import Selection, figure

    timeline = decode.timeline_of(two_warps(), 2, PLAN)
    shown = export.select([timeline], Selection(None, None))
    samples = np.zeros(4, [("time", "<i8"), ("tensor_active_pct", "<f8"), ("sm_clock_mhz", "<f8")])
    samples["time"] = [0, 60, 120, 200]
    samples["tensor_active_pct"] = [70.0, 80.0, 80.0, 70.0]
    samples["sm_clock_mhz"] = [2000.0, 2000.0, 2000.0, 2000.0]
    curves = (
        HardwareCurve(name="tensor_active_pct", metrics=(), label="MFMA Active %", short="MFMA"),
        HardwareCurve(
            name="sm_clock_mhz", metrics=(), label="CU Clock (MHz)", short="CU Clock", unit="mhz"
        ),
    )
    meta = figure.write(
        [timeline],
        PROBE,
        None,
        shown,
        tmp_path / "per_dispatch.png",
        4,
        samples,
        curves=curves,
        hw_freq_hz=200_000,
        unit_name="CU",
        lane_group_name="wave",
        hardware_resolution="per_dispatch",
    )
    assert meta["hardware_resolution"] == "per_dispatch"
    assert meta["panel_a_title"] == "(A) Per-Dispatch Hardware Aggregate (constant band)"
    assert "per-dispatch HW aggregate" in meta["subtitle"]
    assert "kHz" not in meta["subtitle"]
    assert any("per-dispatch aggregate" in text for text in meta["hw_card_texts"])
    assert not any("kHz" in text for text in meta["hw_card_texts"])
    assert meta["clock_drawn"] is True
    prepared = figure._prepare_hardware_curves(
        samples, curves, span=(0.0, 0.2), resolution="per_dispatch"
    )
    curve = next(c for c in prepared if c.name == "tensor_active_pct")
    assert "per-dispatch aggregate" in curve.label
    assert list(curve.times_us) == [0.0, 0.2]
    assert curve.values.tolist() == [75.0, 75.0] and curve.sample_count == 1


def test_measured_resolution_outranks_the_platform_default_in_the_figure(tmp_path):
    pytest.importorskip("matplotlib")
    from tests.unit.test_decode import PLAN, PROBE, two_warps
    from weaveprof.backends.base import HardwareCurve
    from weaveprof.engine import decode, export
    from weaveprof.engine.export import Selection, figure
    from weaveprof.engine.model import CaptureData, HardwareData

    timeline = decode.timeline_of(two_warps(), 2, PLAN)
    shown = export.select([timeline], Selection(None, None))
    samples = np.zeros(2, [("time", "<i8"), ("tensor_active_pct", "<f8")])
    samples["time"] = [0, 200]
    samples["tensor_active_pct"] = [70.0, 70.0]
    curves = (
        HardwareCurve(name="tensor_active_pct", metrics=(), label="MFMA Active %", short="MFMA"),
    )
    kernels = np.zeros(
        0, [("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")]
    )

    def draw(resolution, default, name):
        hw = HardwareData(
            "collector", 200_000, {0: samples}, {0: "GPU-0"}, (), resolution=resolution
        )
        capture = CaptureData("collector", "0", kernels, (), (), hw, 0, 0)
        return figure.write(
            [timeline], PROBE, capture, shown, tmp_path / name, 4, samples,
            curves=curves, hw_freq_hz=200_000, unit_name="CU", lane_group_name="wave",
            hardware_resolution=default,
        )

    # What this run actually measured wins over the platform's description (P0-3): a
    # per-dispatch capture is never drawn or labelled as a kHz time series.
    meta = draw("per_dispatch", "time_series", "measured_per_dispatch.png")
    assert meta["hardware_resolution"] == "per_dispatch"
    assert "kHz" not in meta["subtitle"]
    assert not any("kHz" in text for text in meta["hw_card_texts"])
    # The reverse direction too: a sampled series stays a series even if the description
    # defaults to per-dispatch aggregates.
    sampled = draw("time_series", "per_dispatch", "measured_time_series.png")
    assert sampled["hardware_resolution"] == "time_series"


# --- Astra R5 P1-1: a lost target identity is refused, never degraded --------------


def _process_dir(out_dir: Path, name: str) -> Path:
    proc = out_dir / name
    proc.mkdir(exist_ok=True)
    return proc


def test_a_string_pid_is_refused_instead_of_dropping_the_target(tmp_path):
    """The run's real target was pid 123, but result.json holds the string "123".
    Skipping it would leave `targets` empty and let the reader accept pid 987's report
    on the same card through a device-only intersection."""
    proc = _process_dir(tmp_path, "process-0")
    (proc / "result.json").write_text(json.dumps({"pid": "123", "device": {"uuid": "GPU-a"}}))
    with pytest.raises(ValueError, match="process-0"):
        capture._run_process_targets(tmp_path)
    # The same identity as a strict int is read, card and all.
    (proc / "result.json").write_text(json.dumps({"pid": 123, "device": {"uuid": "GPU-a"}}))
    assert capture._run_process_targets(tmp_path) == [("GPU-a", 123)]


@pytest.mark.parametrize(
    "text, match",
    [
        (None, "wrote no result.json"),
        ('{"pid": ', "unreadable or corrupt"),
        ("[123]", "not a JSON object"),
        ('"123"', "not a JSON object"),
        (json.dumps({"pid": "123"}), "not a positive int"),
        (json.dumps({"pid": True}), "not a positive int"),
        (json.dumps({"pid": 0}), "not a positive int"),
        (json.dumps({"pid": -123}), "not a positive int"),
        (json.dumps({"pid": 123.0}), "not a positive int"),
        (json.dumps({"device": {"uuid": "GPU-a"}}), "not a positive int"),
    ],
)
def test_a_missing_corrupt_or_mistyped_target_identity_is_refused(tmp_path, text, match):
    proc = _process_dir(tmp_path, "process-0")
    if text is not None:
        (proc / "result.json").write_text(text)
    with pytest.raises(ValueError, match=match):
        capture._run_process_targets(tmp_path)


@pytest.mark.parametrize("broken", ["missing", "corrupt", "string"])
def test_one_broken_process_dir_refuses_the_whole_target_set(tmp_path, broken):
    """Two processes ran and the second one's identity is unreadable. Returning only the
    first would silently shrink the verified target set to a subset of the capture."""
    good = _process_dir(tmp_path, "process-0")
    (good / "result.json").write_text(json.dumps({"pid": 123, "device": {"uuid": "GPU-a"}}))
    bad = _process_dir(tmp_path, "process-1")
    if broken == "corrupt":
        (bad / "result.json").write_text('{"pid": ')
    elif broken == "string":
        (bad / "result.json").write_text(json.dumps({"pid": "456"}))
    with pytest.raises(ValueError, match="process-1"):
        capture._run_process_targets(tmp_path)


def test_every_honest_identity_is_read_including_a_process_that_named_no_card(tmp_path):
    first = _process_dir(tmp_path, "process-0")
    (first / "result.json").write_text(json.dumps({"pid": 123, "device": {"uuid": "GPU-a"}}))
    second = _process_dir(tmp_path, "process-1")
    (second / "result.json").write_text(json.dumps({"pid": 456}))
    assert capture._run_process_targets(tmp_path) == [("GPU-a", 123), ("", 456)]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert capture._run_process_targets(empty) == []


def test_capture_read_refuses_a_corrupt_target_identity_and_still_cleans_up(tmp_path):
    """The refusal reaches the production reader: `capture.read` cannot hand an empty
    target set to the backend, and the raw collection is still removed."""
    raw = tmp_path / capture.RAW_DIR
    make_export(raw)
    proc = _process_dir(tmp_path, "process-0")
    (proc / "result.json").write_text(json.dumps({"pid": "123"}))
    with pytest.raises(ValueError, match="process-0"):
        capture.read(H20, tmp_path)
    assert not raw.exists()


def test_the_read_hands_every_verified_target_to_the_backend(tmp_path, monkeypatch):
    raw = tmp_path / capture.RAW_DIR
    make_export(raw)
    proc = _process_dir(tmp_path, "process-0")
    (proc / "result.json").write_text(json.dumps({"pid": 123, "device": {"uuid": "GPU-a"}}))
    real = capture.vendor_of(H20)
    seen = {}

    class Recording:
        def read(self, *args, **kwargs):
            seen["targets"] = kwargs.get("targets")
            return real.read(*args, **kwargs)

    monkeypatch.setattr(capture, "vendor_of", lambda platform: Recording())
    data = capture.read(H20, tmp_path)
    assert seen["targets"] == [("GPU-a", 123)]
    assert data.names == ("gemm", "reduce")

def test_explicit_collector_root_is_independent_of_program_tmpdir(tmp_path, monkeypatch):
    root = tmp_path / "collector"
    root.mkdir()
    monkeypatch.setenv("WEAVEPROF_COLLECTOR_ROOT", str(root))
    assert capture._local_tmp_root() == root.resolve()
    assert runner._allowed("WEAVEPROF_COLLECTOR_ROOT")
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)
    for bad in ("relative", str(tmp_path / "missing"), str(link)):
        monkeypatch.setenv("WEAVEPROF_COLLECTOR_ROOT", bad)
        with pytest.raises(ValueError, match="absolute directory"):
            capture._local_tmp_root()
