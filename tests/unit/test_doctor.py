"""Objective machine facts reported by `doctor` (Spec 4.3, UI 3.4).

Every scenario uses a fake vendor and monkeypatches `capture.available(platform, mode)`
with the two-argument contract so no test runs vendor programs or `sudo`.
"""

import json
import os
import sys

import pytest

from weaveprof import backends as platforms
from weaveprof.backends.base import Gpu, Tool
from weaveprof.engine import capture, doctor, seal
from weaveprof.engine.formats import declared
from weaveprof.engine.formats.vocab import HardwareMode
from weaveprof.integrations import hosts
from weaveprof.integrations.hosts.base import SKILL

NO_COUNTERS = (
    False,
    "this user may not read the GPU performance counters (ERR_NVGPUCTRPERM): "
    "the driver keeps them for administrators",
)
NO_SUDO_BIN = (False, "sudo binary not found")


class FakeVendor:
    """A vendor that reports whatever the machine of this test has."""

    name = "nvidia"

    def __init__(self, gpus, tools, matched, why, compute_units=None):
        self._gpus, self._tools, self._matched, self._why = gpus, tools, matched, why
        self._compute_units = compute_units

    def gpus(self):
        return list(self._gpus)

    def platform_name(self, gpus, descriptions):
        return self._matched, self._why

    def override_compute_units(self, platform, gpus):
        if self._compute_units is None:
            return platform, None
        updated = platform.model_copy(update={"compute_units": self._compute_units})
        return updated, self._compute_units

    def fallback_platform(self, gpus):
        return None, "no generic fallback"

    def tools(self):
        return list(self._tools)


def device(index=0, model="Model Zed 7", processes_seen=0) -> Gpu:
    return Gpu(
        index=index,
        uuid=f"GPU-7d4b9f2{index}-1c8e-4a6d-9b3f-0e5a7c1d8b{index}2",
        pci=f"0000:{index + 15:02x}:00.0",
        name=model,
        processes_seen=processes_seen,
    )


def program(role, name="prog", path="/usr/local/bin/prog", version="2026.1.3") -> Tool:
    return Tool(role=role, name=name, path=path, version=version)


TOOLKIT = [
    program("compiler", "front", version="13.3"),
    program("disassembler", "dump", version="13.3"),
    program("collector", "sampler"),
    program("c_compiler", "cc", path="/usr/bin/cc", version="11.2.1"),
]
NOT_THERE = program("collector", "sampler", path=None, version=None)
NO_COLLECTOR = [NOT_THERE if tool.role == "collector" else tool for tool in TOOLKIT]


@pytest.fixture
def machine(monkeypatch):
    """Set up a fake machine with the two-argument `capture.available(platform, mode)` contract."""
    asked: list[HardwareMode] = []

    def set_up(
        gpus=(),
        tools=TOOLKIT,
        matched="H20",
        why="said so",
        modes=None,
        metric_set=None,
        compute_units=None,
    ):
        answers = {
            HardwareMode.OFF: (True, "the collector can trace"),
            HardwareMode.DIRECT: (True, "the collector can sample as this user"),
            HardwareMode.SUDO: (True, "collector and sudo binaries are present"),
        }
        answers.update(modes or {})

        def available(platform, mode):
            asked.append(mode)
            return answers[mode]

        def check_metric_set(platform):
            if metric_set is not None:
                return dict(metric_set)
            return {
                "name": platform.metric_set,
                "supported": True,
                "why": f"collector lists {platform.metric_set!r}",
            }

        monkeypatch.setattr(
            platforms, "VENDORS", (FakeVendor(gpus, tools, matched, why, compute_units),)
        )
        monkeypatch.setattr(capture, "available", available)
        monkeypatch.setattr(capture, "check_metric_set", check_metric_set)
        if hasattr(capture, "full_sudo"):
            monkeypatch.setattr(
                capture,
                "full_sudo",
                lambda *a, **k: pytest.fail("doctor must never call capture.full_sudo"),
            )
        return asked

    return set_up


@pytest.fixture
def home(private_home):
    return private_home


def facts_for(name: str, machine) -> dict:
    machine(gpus=[device()])
    found = [one for one in doctor.doctor()["access"]["hosts"] if one["name"] == name]
    assert len(found) == 1
    return found[0]


# --- hardware modes (zero sudo) ----------------------------------------------------


def test_hardware_reports_all_modes_and_is_root_without_calling_sudo(machine, monkeypatch):
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    asked = machine(gpus=[device()], modes={HardwareMode.DIRECT: NO_COUNTERS})
    hardware = doctor.doctor()["hardware"]
    assert set(hardware) == {
        "collector",
        "is_root",
        "off",
        "trace",
        "direct",
        "sudo",
        "metric_set",
    }
    assert hardware["is_root"] is False
    assert hardware["off"] == {"available": True, "why": doctor.OFF}
    assert hardware["trace"] == {"available": True, "why": "the collector can trace"}
    assert hardware["direct"] == {"available": False, "why": NO_COUNTERS[1]}
    assert hardware["sudo"] == {"available": True, "why": "collector and sudo binaries are present"}
    assert asked == [HardwareMode.OFF, HardwareMode.DIRECT, HardwareMode.SUDO]


def test_is_root_is_true_when_effective_uid_is_zero(machine, monkeypatch):
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    machine(gpus=[device()])
    assert doctor.doctor()["hardware"]["is_root"] is True


def test_hardware_reports_missing_collector_and_sudo_unavailable(machine):
    machine(
        gpus=[device()],
        tools=NO_COLLECTOR,
        modes={
            HardwareMode.OFF: (False, "collector not found"),
            HardwareMode.DIRECT: (False, "collector not found"),
            HardwareMode.SUDO: NO_SUDO_BIN,
        },
    )
    hardware = doctor.doctor()["hardware"]
    assert hardware["collector"] == {"name": "sampler", "path": None, "version": None}
    assert hardware["off"] == {"available": True, "why": doctor.OFF}
    assert hardware["trace"] == {"available": False, "why": "collector not found"}
    assert hardware["sudo"] == {"available": False, "why": NO_SUDO_BIN[1]}


def test_no_matching_description_leaves_the_modes_unknown(machine, monkeypatch):
    asked = machine(gpus=[device(model="Model Unheard Of")], matched=None, why="no name is in it")
    monkeypatch.setattr(
        capture,
        "check_metric_set",
        lambda platform: pytest.fail("check_metric_set must not run without a matched platform"),
    )
    facts = doctor.doctor()
    assert facts["device"]["platform"] is None
    assert facts["device"]["compute_units"] is None
    assert "no name is in it" in facts["device"]["why"]
    assert facts["device"]["known"] == [
        "910B1", "910B3", "Ascend950DT", "B200", "B300", "H20", "MI308X", "ZW-M890P"
    ]
    for mode in ("trace", "direct", "sudo"):
        assert facts["hardware"][mode] == {"available": None, "why": doctor.NO_DESCRIPTION}
    assert facts["hardware"]["metric_set"] is None
    assert asked == []


def test_the_devices_are_reported_as_the_vendor_lists_them(machine):
    machine(gpus=[device(0, processes_seen=0), device(1, processes_seen=3)])
    facts = doctor.doctor()
    assert set(facts["device"]) == {"platform", "compute_units", "why", "known", "gpus"}
    assert [gpu["index"] for gpu in facts["device"]["gpus"]] == [0, 1]
    assert [gpu["processes_seen"] for gpu in facts["device"]["gpus"]] == [0, 3]
    assert set(facts["device"]["gpus"][0]) == {"index", "name", "uuid", "pci", "processes_seen"}
    assert facts["device"]["platform"] == "H20"
    assert facts["device"]["compute_units"] == platforms.load("h20").compute_units


def test_device_reports_driver_overridden_compute_units(machine):
    machine(gpus=[device(model="Model B200")], matched="B200", compute_units=152)
    facts = doctor.doctor()
    assert facts["device"]["platform"] == "B200"
    assert facts["device"]["compute_units"] == 152


@pytest.mark.parametrize(
    "metric_set",
    [
        {"name": "gb10x", "supported": True, "why": "collector lists 'gb10x'"},
        {"name": "gb11x", "supported": False, "why": "collector does not list 'gb11x'"},
        {"name": "gh100", "supported": None, "why": "collector binary not found"},
    ],
    ids=["supported", "unsupported", "unknown"],
)
def test_hardware_reports_metric_set_check_outcomes(machine, metric_set):
    machine(gpus=[device()], matched="B200", metric_set=metric_set)
    facts = doctor.doctor()
    assert facts["hardware"]["metric_set"] == metric_set


# --- report compactness & disk -----------------------------------------------------


def test_eight_devices_make_a_compact_single_line_report(machine, monkeypatch):
    monkeypatch.setenv("HOME", "/home/developer")
    machine(
        gpus=[device(index) for index in range(8)],
        modes={HardwareMode.DIRECT: NO_COUNTERS, HardwareMode.SUDO: NO_SUDO_BIN},
    )
    facts = doctor.doctor()
    assert len(facts["device"]["gpus"]) == 8
    assert len(doctor.line(facts)) < 5300


def test_sixteen_devices_stay_well_below_remote_output_budget(machine, monkeypatch):
    monkeypatch.setenv("HOME", "/home/developer")
    machine(
        gpus=[device(index) for index in range(16)],
        modes={HardwareMode.DIRECT: NO_COUNTERS, HardwareMode.SUDO: NO_SUDO_BIN},
    )
    facts = doctor.doctor()
    assert len(facts["device"]["gpus"]) == 16
    assert len(doctor.line(facts)) < 6500


def test_doctor_creates_nothing(machine, home):
    machine(gpus=[device()])
    facts = doctor.doctor()
    assert facts["disk"]["runs"] == str(doctor.paths.runs())
    assert facts["disk"]["exists"] is False and facts["disk"]["bytes"] == 0
    assert facts["disk"]["free_bytes"] > 0 and facts["disk"]["free_inodes"] is not None
    assert not doctor.paths.runs().exists() and not doctor.paths.engine_dir().exists()
    assert list(home.iterdir()) == []


def test_the_disk_item_counts_what_the_run_directory_holds(machine):
    machine(gpus=[device()])
    (doctor.paths.runs() / "one").mkdir(parents=True)
    (doctor.paths.runs() / "one" / "summary.json").write_bytes(b"x" * 900)
    (doctor.paths.runs() / "overview.png").write_bytes(b"y" * 100)
    facts = doctor.doctor()
    assert facts["disk"]["exists"] is True and facts["disk"]["bytes"] == 1000


def test_the_disk_item_says_how_many_entries_it_could_not_read(machine, monkeypatch):
    machine(gpus=[device()])
    runs = doctor.paths.runs()
    runs.mkdir(parents=True)
    (runs / "kept.bin").write_bytes(b"x" * 700)
    gone = runs / "gone.bin"
    gone.write_bytes(b"y" * 300)
    real = os.lstat

    def lstat(path, *rest, **named):
        if str(path) == str(gone):
            raise OSError(5, "this one cannot be read")
        return real(path, *rest, **named)

    monkeypatch.setattr(os, "lstat", lstat)
    facts = doctor.doctor()
    assert facts["disk"]["bytes"] == 700
    assert facts["disk"]["unreadable_entries"] == 1


def test_a_directory_that_cannot_be_listed_is_counted_as_unreadable_too(machine):
    if os.geteuid() == 0:
        pytest.skip("root can list a directory with no permissions")
    machine(gpus=[device()])
    runs = doctor.paths.runs()
    shut = runs / "shut"
    shut.mkdir(parents=True)
    (shut / "inside.bin").write_bytes(b"z" * 500)
    (runs / "open.bin").write_bytes(b"w" * 100)
    shut.chmod(0o000)
    try:
        facts = doctor.doctor()
    finally:
        shut.chmod(0o700)
    assert facts["disk"]["bytes"] == 100
    assert facts["disk"]["unreadable_entries"] == 1


# --- access & agent hosts (no hooks) -----------------------------------------------


def test_every_agent_host_is_reported_and_access_has_no_hook_fields(machine, home):
    machine(gpus=[device()])
    access = doctor.doctor()["access"]
    assert set(access) == {"hosts", "key", "note"}
    assert [one["name"] for one in access["hosts"]] == sorted(hosts.known())
    for one in access["hosts"]:
        assert one["config"].startswith(str(home))
        assert one["config_exists"] is False and one["mcp"] is None


def test_a_host_that_holds_wp_is_reported_at_user_level(machine, home):
    (home / ".claude.json").write_text(
        json.dumps({"mcpServers": {"weaveprof": {"command": "/opt/bin/weaveprof"}}})
    )
    assert facts_for("claude-code", machine)["mcp"] == "user"


def test_nothing_of_a_host_configuration_is_echoed(machine, home):
    secret = "oauth-9f3c1d-not-to-be-repeated"
    (home / ".claude.json").write_text(
        json.dumps(
            {
                "oauthAccount": {"emailAddress": "someone@example.com", "accessToken": secret},
                "mcpServers": {"weaveprof": {"command": "/opt/bin/weaveprof"}},
            }
        )
    )
    facts = doctor.doctor()
    printed = doctor.line(facts)
    assert secret not in printed and "someone@example.com" not in printed
    assert "oauthAccount" not in printed
    assert facts_for("claude-code", machine)["mcp"] == "user"


def test_a_host_whose_configuration_is_toml_is_read_too(machine, home):
    (home / ".codex").mkdir()
    (home / ".codex" / "config.toml").write_text(
        '[mcp_servers.weaveprof]\ncommand = "/opt/bin/weaveprof"\nargs = ["mcp"]\n'
    )
    facts = facts_for("codex", machine)
    assert (facts["config_exists"], facts["mcp"]) == (True, "user")


def test_a_host_that_moves_its_root_is_followed_there(machine, monkeypatch, tmp_path, home):
    elsewhere = tmp_path / "qwen-elsewhere"
    (elsewhere / "skills" / "weaveprof").mkdir(parents=True)
    (elsewhere / "skills" / "weaveprof" / "SKILL.md").write_text("---\nname: weaveprof\n")
    (elsewhere / "settings.json").write_text(json.dumps({"mcpServers": {"weaveprof": {}}}))
    monkeypatch.setenv("QWEN_HOME", str(elsewhere))
    facts = facts_for("qwen", machine)
    assert facts["config"] == str(elsewhere / "settings.json")
    assert (facts["mcp"], facts["skill"]) == ("user", True)


def test_the_skill_is_looked_for_where_the_host_reads_skills_from(machine, home):
    (home / ".claude" / "skills" / "weaveprof").mkdir(parents=True)
    assert facts_for("claude-code", machine)["skill"] is False
    (home / ".claude" / "skills" / SKILL).write_text("---\nname: weaveprof\n")
    assert facts_for("claude-code", machine)["skill"] is True


def test_a_host_reached_through_the_file_it_always_reads_is_still_answered(machine, home):
    root = home / ".codex"
    root.mkdir(parents=True)
    assert facts_for("codex", machine)["skill"] is False
    (root / SKILL).parent.mkdir(parents=True)
    (root / SKILL).write_text("---\nname: weaveprof\n")
    assert facts_for("codex", machine)["skill"] is True


def test_a_host_with_nowhere_to_look_at_all_says_null(machine, home, monkeypatch):
    bare = hosts.load("codex").model_copy(update={"instructions": None})
    monkeypatch.setattr(doctor.hosts, "known", lambda: ("codex",))
    monkeypatch.setattr(doctor.hosts, "load", lambda name: bare)
    assert facts_for("codex", machine)["skill"] is None


@pytest.mark.parametrize(
    "written",
    ["not json at all", '{"mcpServers": "a string"}', "[]"],
    ids=["broken", "wrong", "list"],
)
def test_a_configuration_that_cannot_be_read_counts_as_not_registered(written, machine, home):
    (home / ".claude.json").write_text(written)
    assert facts_for("claude-code", machine)["mcp"] is None


def test_a_directory_in_place_of_a_configuration_file_is_not_a_registration(machine, home):
    (home / ".claude.json").mkdir()
    facts = facts_for("claude-code", machine)
    assert (facts["config_exists"], facts["mcp"]) == (False, None)


def test_what_a_null_means_is_said_in_the_report(machine, home):
    machine(gpus=[device()])
    note = doctor.doctor()["access"]["note"]
    assert "user-level" in note and "other levels" in note
    assert "hooks:" not in note and "instrumented:" not in note


# --- engine & core dependencies (no hard refusal) ----------------------------------


def test_engine_reports_python_weaveprof_and_core_dependencies(machine, home):
    machine(gpus=[device()])
    engine = doctor.doctor()["engine"]
    assert set(engine) == {"weaveprof", "python", "executable", "dependencies", "warnings"}
    assert engine["weaveprof"]
    assert engine["python"] == declared.python_version()
    # The executable is the objective fact `sys.executable`, whatever the interpreter
    # is named (a venv's may be `python3`): the doctor reports it, not a spelling of it.
    assert engine["executable"] == sys.executable
    assert set(engine["dependencies"]) == set(declared.CORE_PACKAGES)
    assert all(engine["dependencies"][pkg] for pkg in declared.CORE_PACKAGES)
    assert engine["warnings"] == []


def test_missing_weaveprof_metadata_does_not_raise_and_still_reports_dependencies(
    machine, monkeypatch, home
):
    machine(gpus=[device()])
    installed = doctor.metadata.version

    def version(name):
        if name == "weaveprof":
            raise doctor.metadata.PackageNotFoundError(name)
        return installed(name)

    monkeypatch.setattr(doctor.metadata, "version", version)
    engine = doctor.doctor()["engine"]
    assert engine["weaveprof"] is None
    assert all(engine["dependencies"][pkg] for pkg in declared.CORE_PACKAGES)
    assert json.loads(doctor.line(doctor.doctor()))["engine"]["weaveprof"] is None


def test_missing_core_dependency_reports_none_without_refusing(machine, monkeypatch, home):
    machine(gpus=[device()])
    installed = doctor.metadata.version

    def version(name):
        if name == "numpy":
            raise doctor.metadata.PackageNotFoundError(name)
        return installed(name)

    monkeypatch.setattr(doctor.metadata, "version", version)
    engine = doctor.doctor()["engine"]
    assert engine["dependencies"]["numpy"] is None
    assert engine["dependencies"]["pydantic"] is not None


def test_py314_warnings_only_trigger_below_known_floors_on_python_314(machine, monkeypatch, home):
    machine(gpus=[device()])
    installed = doctor.metadata.version

    def old_versions(name):
        if name == "numpy":
            return "2.2.6"
        if name == "matplotlib":
            return "3.9.2"
        return installed(name)

    monkeypatch.setattr(doctor.metadata, "version", old_versions)

    monkeypatch.setattr(declared, "python_version", lambda: "3.12.16")
    assert doctor.doctor()["engine"]["warnings"] == []

    monkeypatch.setattr(declared, "python_version", lambda: "3.14.10")
    warnings = doctor.doctor()["engine"]["warnings"]
    assert len(warnings) == 2
    assert any("numpy" in w and "2.3.5" in w for w in warnings)
    assert any("matplotlib" in w and "3.10.9" in w for w in warnings)

    def safe_versions(name):
        if name == "numpy":
            return "2.3.5"
        if name == "matplotlib":
            return "3.10.9"
        return installed(name)

    monkeypatch.setattr(doctor.metadata, "version", safe_versions)
    assert doctor.doctor()["engine"]["warnings"] == []


# --- top-level schema, build tools, and sealing key --------------------------------


def test_the_whole_report_is_one_line_of_json(machine, home):
    machine(gpus=[device()])
    facts = doctor.doctor()
    printed = doctor.line(facts)
    assert "\n" not in printed
    assert json.loads(printed) == facts
    assert set(facts) == {
        "schema",
        "host",
        "time",
        "engine",
        "device",
        "build",
        "hardware",
        "access",
        "disk",
    }
    assert facts["schema"] == doctor.SCHEMA and facts["host"]
    front = {"name": "front", "path": TOOLKIT[0].path, "version": "13.3"}
    assert facts["build"]["compiler"] == front


def test_a_role_no_vendor_needs_is_reported_as_nothing(machine, home):
    machine(gpus=[device()], tools=[])
    facts = doctor.doctor()
    assert facts["build"] == {"compiler": None, "disassembler": None, "c_compiler": None}
    assert facts["hardware"]["collector"] is None


def test_the_sealing_key_is_reported_by_where_it_is_and_never_by_what_is_in_it(
    machine, home, private_key
):
    machine(gpus=[device()])
    seal.ensure_key(private_key)
    secret = private_key.read_bytes().hex()
    assert len(secret) == 2 * seal.KEY_BYTES

    line = doctor.line(doctor.doctor())
    assert secret in f"planted {secret} here"
    assert secret not in line
    assert private_key.read_bytes().hex() not in line
    key = json.loads(line)["access"]["key"]
    assert key == {"path": str(private_key), "present": True, "mode": "0600"}


def test_the_key_s_permission_bits_are_reported_as_they_are(machine, home, private_key):
    machine(gpus=[device()])
    seal.ensure_key(private_key)
    private_key.chmod(0o644)
    assert doctor.doctor()["access"]["key"]["mode"] == "0644"


def test_a_key_that_is_not_there_is_reported_as_absent_and_nothing_makes_one(
    machine, home, private_key
):
    machine(gpus=[device()])
    key = doctor.doctor()["access"]["key"]
    assert key == {"path": str(private_key), "present": False, "mode": None}
    assert not private_key.exists()
