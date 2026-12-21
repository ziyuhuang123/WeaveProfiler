"""install: skill registration, MCP server registration, sealing key, and refusals."""

import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from weaveprof import backends as platforms
from weaveprof.backends.base import Detection, Gpu
from weaveprof.integrations import cli, hosts, install
from weaveprof.integrations.hosts.base import NAME, SKILL
from weaveprof.integrations.install import _files, _hosts

SDK_HERE = importlib.util.find_spec("mcp") is not None

BUNDLED = sorted(
    str(path.relative_to(install.SKILL_SOURCE))
    for path in install.SKILL_SOURCE.rglob("*")
    if path.is_file()
)


@pytest.fixture
def home(private_home) -> Path:
    return private_home


@pytest.fixture
def device(monkeypatch):
    """Simulate whether this machine has a GPU detected by `platforms.detect()`."""

    def one(present: bool = True) -> None:
        if present and not SDK_HERE:
            pytest.fail(
                "the MCP SDK is not in this environment, so registering a server cannot "
                "be tested. Ensure `weaveprof[mcp]` is in the `dev` dependency group."
            )
        gpus = (
            (Gpu(index=0, name="a device", uuid="GPU-1", pci="0000:00:00.0", processes_seen=0),)
            if present
            else ()
        )
        monkeypatch.setattr(
            platforms, "detect", lambda: Detection(platform=None, why="a test", known=(), gpus=gpus)
        )

    return one


def _root(name: str, home: Path) -> Path:
    return hosts.root(hosts.load(name), home)


def _config(name: str, home: Path) -> Path:
    return _root(name, home) / hosts.load(name).config


# --- refusals ----------------------------------------------------------------------


def test_system_is_refused_and_writes_nothing(home, device):
    device(True)
    with pytest.raises(install.Refused, match="--system is refused"):
        install.install("qwen", system=True)
    assert list(home.iterdir()) == []


def test_a_host_there_is_no_description_for_is_refused_and_names_the_ones_there_are(home):
    with pytest.raises(install.Refused) as stopped:
        install.install("nosuchhost")
    for known in hosts.known():
        assert known in str(stopped.value)


def test_the_engine_s_own_program_is_never_guessed(home, device, monkeypatch):
    device(True)
    monkeypatch.setattr(sys, "argv", [str(home / "not-a-program")])
    with pytest.raises(install.Refused) as stopped:
        install.install("qwen")
    assert "not an executable file" in str(stopped.value)
    assert "PYTHONPATH" in str(stopped.value)
    assert any("skill:" in line for line in stopped.value.done)


def test_what_was_done_before_a_stop_is_not_lost(home, device, monkeypatch):
    device(True)
    monkeypatch.setattr(sys, "argv", [str(home / "not-a-program")])
    with pytest.raises(install.Refused) as stopped:
        install.install("qwen")
    assert stopped.value.done
    assert (_root("qwen", home) / hosts.load("qwen").skill_dir / SKILL).is_file()


# --- the skill ---------------------------------------------------------------------


@pytest.mark.parametrize("name", [n for n in hosts.known() if hosts.load(n).skill_dir])
def test_a_host_with_a_skill_directory_gets_the_whole_bundle_there(name, home, device):
    device(False)
    install.install(name)
    target = _root(name, home) / hosts.load(name).skill_dir / NAME
    assert sorted(str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()) == BUNDLED
    assert (target / Path(SKILL).name).read_text(encoding="utf-8").startswith("---")


def test_a_host_with_no_skill_directory_is_pointed_at_a_directory_of_wp_s_own(home, device):
    device(False)
    host = hosts.load("codex")
    assert host.skill_dir is None and host.instructions
    report = install.install("codex")
    bundle = _root("codex", home) / NAME
    assert (bundle / Path(SKILL).name).is_file()
    instructions = _root("codex", home) / host.instructions
    text = instructions.read_text(encoding="utf-8")
    assert _hosts.BEGIN in text and _hosts.END in text
    assert str(bundle / Path(SKILL).name) in text
    assert any(str(instructions) in line for line in report)


def test_the_whole_skill_is_not_poured_into_the_file_read_at_every_session_start(home, device):
    device(False)
    install.install("codex")
    host = hosts.load("codex")
    pointed = (_root("codex", home) / host.instructions).read_text(encoding="utf-8")
    skill = (install.SKILL_SOURCE / Path(SKILL).name).read_text(encoding="utf-8")
    assert len(pointed.splitlines()) < len(skill.splitlines()) / 10


def test_an_override_the_host_would_read_instead_is_refused(home, device):
    device(False)
    host = hosts.load("codex")
    root = _root("codex", home)
    root.mkdir(parents=True)
    (root / host.instructions_override).write_text("the person's own\n", encoding="utf-8")
    with pytest.raises(install.Refused) as stopped:
        install.install("codex")
    assert host.instructions_override in str(stopped.value)
    assert _hosts.BEGIN in str(stopped.value)
    assert not (root / host.instructions).exists()


def test_a_refusal_after_the_files_are_on_disk_still_says_they_are(home, device):
    device(False)
    host = hosts.load("codex")
    root = _root("codex", home)
    root.mkdir(parents=True)
    (root / host.instructions_override).write_text("the person's own\n", encoding="utf-8")
    with pytest.raises(install.Refused) as stopped:
        install.install("codex")
    assert any("file(s) written under" in line for line in stopped.value.done)
    assert (root / NAME / Path(SKILL).name).is_file()


def test_a_block_of_somebody_else_s_is_not_overwritten(home, device):
    device(False)
    host = hosts.load("codex")
    root = _root("codex", home)
    root.mkdir(parents=True)
    mine = f"{_hosts.BEGIN}\nsomething else entirely\n{_hosts.END}"
    (root / host.instructions).write_text(f"keep me\n\n{mine}\n", encoding="utf-8")
    with pytest.raises(install.Refused) as stopped:
        install.install("codex")
    assert "something else entirely" in str(stopped.value)
    assert (root / host.instructions).read_text(encoding="utf-8") == f"keep me\n\n{mine}\n"


def test_files_in_wp_s_own_skill_directory_that_are_not_wp_s_are_left_alone(home, device):
    device(False)
    install.install("qwen")
    target = _root("qwen", home) / hosts.load("qwen").skill_dir / NAME
    stranger = target / "notes-of-mine.md"
    stranger.write_text("mine\n", encoding="utf-8")
    report = install.install("qwen")
    assert stranger.read_text(encoding="utf-8") == "mine\n"
    assert any("notes-of-mine.md" in line for line in report)


# --- the MCP server ----------------------------------------------------------------


def test_no_device_means_no_mcp_registration_and_no_hooks(home, device):
    device(False)
    report = install.install("qwen")
    assert any("not registered, because this machine has no device" in line for line in report)
    assert not any(line.startswith("hooks:") for line in report)
    assert not _config("qwen", home).exists()


@pytest.mark.parametrize(
    "name",
    [n for n in hosts.known() if hosts.load(n).format == "json" and not hosts.load(n).mcp_cli],
)
def test_a_host_whose_configuration_wp_writes_gets_the_absolute_path(name, home, device):
    device(True)
    report = install.install(name)
    document = json.loads(_config(name, home).read_text(encoding="utf-8"))
    entry = document[hosts.load(name).mcp_key][NAME]
    assert entry["args"] == ["mcp"]
    assert Path(entry["command"]).is_absolute()
    assert Path(entry["command"]) == Path(sys.argv[0]).resolve()
    assert "hooks" not in document
    assert any(line.startswith("sealing key:") for line in report)


def test_keys_wp_does_not_know_are_kept(home, device):
    device(True)
    config = _config("qwen", home)
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps({"theme": "dark", "mcpServers": {"somebody-else": {"command": "x"}}}),
        encoding="utf-8",
    )
    install.install("qwen")
    document = json.loads(config.read_text(encoding="utf-8"))
    assert document["theme"] == "dark"
    assert document["mcpServers"]["somebody-else"] == {"command": "x"}
    assert NAME in document["mcpServers"]
    assert "hooks" not in document


def test_running_it_twice_changes_nothing_the_second_time(home, device):
    device(True)
    install.install("qwen")
    config = _config("qwen", home)
    before = config.read_text(encoding="utf-8")
    report = install.install("qwen")
    assert config.read_text(encoding="utf-8") == before
    assert any("already registered" in line and "nothing changed" in line for line in report)
    assert [p.name for p in config.parent.iterdir() if _files.SUFFIX in p.name] == []


def test_an_entry_that_is_not_ours_is_refused_with_both_values(home, device):
    device(True)
    config = _config("qwen", home)
    config.parent.mkdir(parents=True)
    theirs = {"command": "/somewhere/else/weaveprof", "args": ["mcp", "--their-flag"]}
    config.write_text(json.dumps({"mcpServers": {NAME: theirs}}), encoding="utf-8")
    with pytest.raises(install.Refused) as stopped:
        install.install("qwen")
    assert "--their-flag" in str(stopped.value) and "would write" in str(stopped.value)
    assert json.loads(config.read_text(encoding="utf-8"))["mcpServers"][NAME] == theirs


def test_what_was_replaced_is_kept_and_its_path_is_reported(home, device):
    device(True)
    config = _config("qwen", home)
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"theme": "dark"}), encoding="utf-8")
    report = install.install("qwen")
    kept = [p for p in config.parent.iterdir() if _files.SUFFIX in p.name]
    assert len(kept) == 1
    assert json.loads(kept[0].read_text(encoding="utf-8")) == {"theme": "dark"}
    assert any(str(kept[0]) in line for line in report)


def test_a_configuration_that_does_not_parse_is_refused(home, device):
    device(True)
    config = _config("qwen", home)
    config.parent.mkdir(parents=True)
    config.write_text("{not json", encoding="utf-8")
    with pytest.raises(install.Refused, match="not valid JSON"):
        install.install("qwen")
    assert config.read_text(encoding="utf-8") == "{not json"


def test_a_servers_key_that_is_not_an_object_is_refused(home, device):
    device(True)
    config = _config("qwen", home)
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"mcpServers": ["a", "list"]}), encoding="utf-8")
    with pytest.raises(install.Refused, match="not an object of servers"):
        install.install("qwen")


def test_a_host_wp_must_not_write_is_refused_with_its_command_printed(
    home, device, monkeypatch
):
    device(True)
    host = hosts.load("claude-code")
    assert host.mcp_cli
    monkeypatch.setenv("PATH", str(home / "empty"))
    with pytest.raises(install.Refused) as stopped:
        install.install("claude-code")
    said = str(stopped.value)
    for part in [*host.mcp_cli, NAME]:
        assert part in said
    assert host.mcp_cli_why in said
    assert not _config("claude-code", home).exists()


def test_a_host_s_own_command_is_used_when_it_is_there(home, device, monkeypatch, tmp_path):
    device(True)
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "claude").write_text("#!/bin/sh\necho 'added weaveprof'\n", encoding="utf-8")
    (fake / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", str(fake))
    report = install.install("claude-code")
    assert any("registered by claude-code itself" in line for line in report)
    assert not _config("claude-code", home).exists()


def test_a_host_s_own_command_refusing_is_a_refusal_here_too(home, device, monkeypatch, tmp_path):
    device(True)
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "claude").write_text("#!/bin/sh\necho 'no thanks' >&2\nexit 3\n", encoding="utf-8")
    (fake / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", str(fake))
    with pytest.raises(install.Refused) as stopped:
        install.install("claude-code")
    assert "no thanks" in str(stopped.value)


def test_a_server_that_cannot_start_is_not_registered(home, device, no_server):
    device(True)
    with pytest.raises(install.Refused) as stopped:
        install.install("qwen")
    said = str(stopped.value)
    assert "cannot run here" in said
    assert install.WITH_MCP in said
    assert not _config("qwen", home).exists()
    assert any("skill:" in line for line in stopped.value.done)
    assert (_root("qwen", home) / hosts.load("qwen").skill_dir / SKILL).is_file()


def test_the_question_asked_is_whether_the_server_itself_imports(monkeypatch):
    assert _hosts._why_no_server() is None
    monkeypatch.delitem(sys.modules, "weaveprof.integrations.mcp_server", raising=False)
    monkeypatch.setitem(sys.modules, "mcp", None)
    why = _hosts._why_no_server()
    assert why is not None and why


@pytest.fixture
def no_server(monkeypatch):
    monkeypatch.delitem(sys.modules, "weaveprof.integrations.mcp_server", raising=False)
    monkeypatch.setitem(sys.modules, "mcp", None)


@pytest.mark.parametrize("name", [n for n in hosts.known() if hosts.load(n).format != "toml"])
def test_no_way_that_registers_anything_registers_a_server_that_cannot_start(name, no_server):
    with pytest.raises(install.Refused, match="cannot run here"):
        _hosts.mcp(hosts.load(name), Path("/somewhere/weaveprof"))


def test_the_way_that_registers_nothing_says_so_instead_of_stopping(no_server):
    said = _hosts.mcp(hosts.load("codex"), Path("/somewhere/weaveprof"))
    assert len(said) == 1
    assert "not registered" in said[0]
    assert "/somewhere/weaveprof mcp" in said[0]
    assert "cannot run on this machine" in said[0]
    assert install.WITH_MCP in said[0]


def test_a_machine_with_nothing_to_register_is_told_that_and_not_to_install_things(
    home, device, monkeypatch, no_server
):
    device(True)
    monkeypatch.setattr(sys, "argv", [str(home / "not-a-program")])
    with pytest.raises(install.Refused) as stopped:
        install.install("qwen")
    said = str(stopped.value)
    assert "nothing to register on this machine" in said
    assert install.WITH_MCP not in said


@pytest.mark.parametrize(
    ("name", "ours"),
    [
        ("mcp", False),
        ("mcp.types", False),
        ("pydantic", False),
        ("weaveprof", True),
        ("weaveprof.engine.formats", True),
        ("weaveprof.integrations.mcp_server", True),
        (None, True),
    ],
)
def test_whose_module_failed_decides_whose_problem_it_is(name, ours):
    assert _hosts.engine_s_own(ImportError("measured", name=name)) is ours


def test_the_engine_s_own_breakage_is_not_handed_to_the_person(monkeypatch):
    def broken(name):
        raise ImportError("as if one of ours were broken", name="weaveprof.engine.formats")

    monkeypatch.setattr(_hosts.importlib, "import_module", broken)
    with pytest.raises(ImportError, match="as if one of ours"):
        _hosts._why_no_server()


def test_installing_does_not_pull_the_server_s_packages_into_the_import_chain(tmp_path):
    driver = tmp_path / "what_importing_install_loads.py"
    driver.write_text(
        "import sys\n"
        "import weaveprof.integrations.install  # noqa: F401\n"
        "print('mcp' in sys.modules, 'weaveprof.integrations.mcp_server' in sys.modules)\n",
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, str(driver)], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "False False", done.stdout


def test_a_host_whose_configuration_is_toml_is_not_registered_and_says_so(home, device):
    device(True)
    assert hosts.load("codex").format == "toml"
    report = install.install("codex")
    assert any("does not write TOML" in line for line in report)
    assert not _config("codex", home).exists()


# --- symbolic links, permissions, and CLI ------------------------------------------


def test_a_configuration_that_is_a_symbolic_link_is_refused(home, device, tmp_path):
    device(True)
    elsewhere = tmp_path / "somebody-elses-file"
    elsewhere.write_text("not wp's\n", encoding="utf-8")
    config = _config("qwen", home)
    config.parent.mkdir(parents=True)
    config.symlink_to(elsewhere)
    with pytest.raises(install.Refused, match="symbolic link"):
        install.install("qwen")
    assert elsewhere.read_text(encoding="utf-8") == "not wp's\n"


def test_an_instructions_file_that_is_a_symbolic_link_is_refused(home, device, tmp_path):
    device(False)
    elsewhere = tmp_path / "somebody-elses-notes"
    elsewhere.write_text("not wp's\n", encoding="utf-8")
    root = _root("codex", home)
    root.mkdir(parents=True)
    (root / hosts.load("codex").instructions).symlink_to(elsewhere)
    with pytest.raises(install.Refused, match="symbolic link"):
        install.install("codex")
    assert elsewhere.read_text(encoding="utf-8") == "not wp's\n"


def test_a_skill_file_that_is_a_symbolic_link_is_refused(home, device, tmp_path):
    device(False)
    elsewhere = tmp_path / "somebody-elses-skill"
    elsewhere.write_text("not wp's\n", encoding="utf-8")
    target = _root("qwen", home) / hosts.load("qwen").skill_dir / NAME
    target.mkdir(parents=True)
    (target / Path(SKILL).name).symlink_to(elsewhere)
    with pytest.raises(install.Refused, match="symbolic link"):
        install.install("qwen")
    assert elsewhere.read_text(encoding="utf-8") == "not wp's\n"


def test_a_configuration_wp_creates_is_readable_only_by_its_owner(home, device):
    device(True)
    install.install("qwen")
    assert stat.S_IMODE(_config("qwen", home).stat().st_mode) == 0o600


def test_a_configuration_that_was_there_keeps_its_own_mode(home, device):
    device(True)
    config = _config("qwen", home)
    config.parent.mkdir(parents=True)
    config.write_text("{}", encoding="utf-8")
    config.chmod(0o640)
    install.install("qwen")
    assert stat.S_IMODE(config.stat().st_mode) == 0o640


def test_no_temporary_file_of_wp_s_is_left_behind(home, device):
    device(True)
    install.install("qwen")
    config = _config("qwen", home)
    assert [p.name for p in config.parent.iterdir() if p.name.endswith("-new")] == []


@pytest.mark.parametrize("name", list(hosts.known()))
def test_every_host_is_told_about_a_new_session_and_about_the_check_that_always_holds(
    name, home, device
):
    device(False)
    report = install.install(name)
    said = "\n".join(report)
    assert "new session:" in said
    assert "`profile` in your tool list" in said


def test_the_command_registers_and_exits_zero(home, device, capsys):
    device(False)
    assert cli.main(["install", "--agent", "qwen"]) == 0
    assert "skill:" in capsys.readouterr().out


def test_the_command_exits_two_on_a_refusal_and_prints_what_was_done_first(home, device, capsys):
    device(True)
    assert cli.main(["install", "--agent", "qwen", "--system"]) == 2
    printed = capsys.readouterr()
    assert "--system is refused" in printed.err


def test_the_command_offers_exactly_the_hosts_there_are_descriptions_for(home):
    parser = cli._parser()
    found = [
        action.choices
        for action in parser._subparsers._group_actions[0].choices["install"]._actions
        if action.dest == "agent"
    ]
    assert found == [list(hosts.known())]


def test_a_refusal_never_ends_as_the_engine_s_own_failure(home, device, monkeypatch):
    device(True)
    monkeypatch.setattr(sys, "argv", [str(home / "not-a-program")])
    assert cli.main(["install", "--agent", "qwen"]) == 2


@pytest.mark.parametrize("name", list(hosts.known()))
def test_installing_for_one_host_touches_no_other_host(name, home, device):
    device(False)
    install.install(name)
    mine = hosts.root(hosts.load(name), home)
    others = [
        hosts.root(hosts.load(other), home)
        for other in hosts.known()
        if other != name and hosts.root(hosts.load(other), home) != mine
    ]
    assert mine.exists()
    for other in others:
        assert not other.exists() or mine.is_relative_to(other)


def test_install_creates_nothing_outside_the_host_s_own_root(home, device, tmp_path):
    device(True)
    before = sorted(p.name for p in tmp_path.iterdir())
    install.install("qwen")
    assert sorted(p.name for p in home.iterdir()) == [".qwen", ".weaveprof"]
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_a_path_that_cannot_be_quoted_in_the_pointer_is_refused(home, device, monkeypatch):
    device(False)
    monkeypatch.setenv("CODEX_HOME", str(home / "a`backtick"))
    with pytest.raises(install.Refused, match="cannot be written into the"):
        install.install("codex")


def test_os_access_is_what_decides_a_program_is_runnable(home, device, monkeypatch, tmp_path):
    device(True)
    not_executable = tmp_path / "weaveprof"
    not_executable.write_text("#!/bin/sh\n", encoding="utf-8")
    not_executable.chmod(0o644)
    assert not os.access(not_executable, os.X_OK)
    monkeypatch.setattr(sys, "argv", [str(not_executable)])
    with pytest.raises(install.Refused, match="not an executable file"):
        install.install("qwen")
