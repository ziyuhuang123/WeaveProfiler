"""Verification gates for the bundled agent skill: commands, MCP tools, refs, and bounds."""

import argparse
import re
import shlex
import shutil
import subprocess

import pytest

from weaveprof.integrations import cli, hosts, install
from weaveprof.integrations.hosts.base import NAME, SKILL
from weaveprof.integrations.install._hosts import SKILL_FILE

pytest.importorskip("mcp", reason="the MCP SDK is only needed by `weaveprof mcp`")
from tests.unit.test_mcp_server import asked  # noqa: E402 - needs the skip above

BUNDLE = {
    str(path.relative_to(install.SKILL_SOURCE)): path.read_text(encoding="utf-8")
    for path in sorted(install.SKILL_SOURCE.rglob("*"))
    if path.is_file()
}
MAIN = BUNDLE[SKILL_FILE]

MOST_SKILL_LINES = 150
MOST_REMOTE_LINES = 80
MOST_BUNDLE_LINES = 560

INVOCATION = re.compile(r"\bweaveprof\s+(?P<rest>[a-z][\w-]*(?:\s+\S+)*)")
PLACEHOLDER = re.compile(r"(?P<flag>--[\w-]+[= ])?<[^<>]+>")
TOOL_NAMES = {"profile", "doctor", "verify", "export_trace"}
UV = shutil.which("uv")
UV_INVOCATION = re.compile(r"\buv\s+[a-z].*")
UV_REFUSED = ("unexpected argument", "invalid value")


def _code(text: str) -> list[str]:
    """Extract fenced code blocks and inline code spans from Markdown."""
    fenced = re.findall(r"```[a-z]*\n(.*?)```", text, re.DOTALL)
    inline = re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", text, flags=re.DOTALL))
    return fenced + inline


def _commands() -> list[tuple[str, str]]:
    """Every `weaveprof ...` CLI invocation in the skill bundle."""
    found: list[tuple[str, str]] = []
    for name, text in BUNDLE.items():
        for block in _code(text):
            for line in block.splitlines():
                for match in INVOCATION.finditer(line):
                    command = match.group("rest").strip().rstrip("`.,")
                    if (name, command) not in found:
                        found.append((name, command))
    return found


def _allowed_values() -> dict[str, list[str]]:
    """Allowed option choices read directly from `cli._parser()`."""
    allowed: dict[str, list[str]] = {}
    for action in cli._parser()._actions:
        if not isinstance(action, argparse._SubParsersAction):
            continue
        for sub in action.choices.values():
            for option in sub._actions:
                if option.choices and option.option_strings:
                    for flag in option.option_strings:
                        allowed[flag] = list(option.choices)
    return allowed


def _real(command: str) -> list[str]:
    """Fill placeholders using real parser choices so `cli._parser()` can validate it."""
    allowed = _allowed_values()

    def fill(match: "re.Match[str]") -> str:
        flag = match.group("flag") or ""
        values = allowed.get(flag.strip())
        return f"{flag}{values[0]}" if values else f"{flag}a-placeholder"

    return shlex.split(PLACEHOLDER.sub(fill, command))


def _uv_commands() -> list[tuple[str, str]]:
    """Every `uv ...` command mentioned in the skill bundle."""
    found: list[tuple[str, str]] = []
    for name, text in BUNDLE.items():
        for block in _code(text):
            for line in block.splitlines():
                match = UV_INVOCATION.search(line)
                if match and (name, match.group()) not in found:
                    found.append((name, match.group().strip().rstrip("`.,")))
    return found


COMMANDS = _commands()
UV_COMMANDS = _uv_commands()


def test_the_skill_names_commands_at_all():
    assert len(COMMANDS) >= 3


@pytest.mark.parametrize(("where", "command"), COMMANDS, ids=lambda part: part[:40])
def test_every_command_in_the_skill_parses(where, command):
    """Every `weaveprof` command in the skill parses cleanly with `cli._parser()`."""
    cli._parser().parse_args(_real(command))


def test_every_mcp_tool_the_skill_names_is_one_the_server_offers():
    offered = {tool.name for tool in asked(lambda client: client.list_tools()).tools}
    named = {word for word in re.findall(r"`([a-z_]+)`", MAIN) if word in TOOL_NAMES}
    assert named == TOOL_NAMES
    assert named <= offered


@pytest.mark.skipif(UV is None, reason="uv is not on PATH")
@pytest.mark.parametrize(("where", "command"), UV_COMMANDS, ids=lambda part: str(part)[:40])
def test_every_uv_command_in_the_skill_is_accepted_by_uv(where, command, tmp_path):
    nowhere = str(tmp_path / "nothing-here")
    marked = PLACEHOLDER.sub(lambda m: f"{m.group('flag') or ''}<>", command)
    words = [word.replace("<>", nowhere) for word in shlex.split(marked)]
    assert "<" not in " ".join(words)
    ran = subprocess.run(  # noqa: S603 - uv on PATH with skill command
        [UV, *words[1:], "--offline"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
    )
    said = f"{ran.stdout}\n{ran.stderr}"
    refused = [marker for marker in UV_REFUSED if marker in said]
    assert not refused, f"{where}: `{command}` - uv answered {refused}:\n{ran.stderr[:600]}"


def test_the_skill_documents_perfetto_traces():
    text = BUNDLE["references/trace.md"]
    assert "ui.perfetto.dev" in text
    assert "trace.perfetto-trace.gz" in text and "export_trace" in text
    assert "files.trace_covers" in text
    assert "do not copy the file" in text.lower()
    assert "perfetto" in MAIN.lower()


def test_skill_line_budgets():
    assert len(MAIN.splitlines()) <= MOST_SKILL_LINES
    assert len(BUNDLE["references/remote.md"].splitlines()) <= MOST_REMOTE_LINES
    total = sum(len(text.splitlines()) for text in BUNDLE.values())
    assert total <= MOST_BUNDLE_LINES


def test_the_front_matter_has_what_a_host_reads():
    front = re.match(r"---\n(.*?)\n---\n", MAIN, re.DOTALL)
    assert front, "SKILL.md does not start with YAML front matter"
    fields = dict(
        line.split(":", 1) for line in front.group(1).splitlines() if re.match(r"^\w+:", line)
    )
    assert fields["name"].strip() == NAME
    assert len(fields["description"].strip()) > 40


def test_every_reference_the_skill_points_at_is_in_the_bundle():
    pointed: set[str] = set()
    for text in BUNDLE.values():
        pointed |= set(re.findall(r"`(references/[\w./-]+\.md)`", text))
    assert pointed, "the skill points at no reference at all"
    assert pointed <= set(BUNDLE)


def test_every_numbered_pitfall_pointed_at_is_really_there():
    numbered = set(re.findall(r"^## (\d+)\. ", BUNDLE["references/pitfalls.md"], re.M))
    assert numbered, "pitfalls.md has no numbered items"
    pointed: set[str] = set()
    for text in BUNDLE.values():
        pointed |= set(re.findall(r"`?pitfalls\.md`? item (\d+)", text))
    assert pointed, "nothing points at a numbered pitfall"
    assert pointed <= numbered


def test_the_bundle_is_laid_out_the_way_the_hosts_read_a_skill():
    assert SKILL_FILE in BUNDLE
    assert SKILL.endswith(SKILL_FILE)


def test_the_skill_is_one_text_with_no_branch_per_host():
    """Host names appear only where `--agent` lists supported hosts."""
    for name, text in BUNDLE.items():
        for line in text.splitlines():
            named = [host for host in hosts.known() if host in line]
            if named:
                assert "--agent" in line, f"{name}: {line.strip()[:70]}"


def test_inputs_reference_documents_warp_roles_and_pmu_env_controls():
    """Skill input guide documents warp role naming and PMU frequency/device env vars."""
    inputs = BUNDLE["references/inputs.md"]
    for token in (
        "warp_roles",
        "regions[].role",
        "WEAVEPROF_HW_FREQ_HZ",
        "WEAVEPROF_HW_DEVICES",
        "WEAVEPROF_HOME",
    ):
        assert token in inputs, f"missing {token} in references/inputs.md"
