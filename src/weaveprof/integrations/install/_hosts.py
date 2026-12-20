"""Access: the per-host half of registering wp (Spec 9).

Responsible for: putting wp's skill where one host reads it, and registering
wp's MCP server with that host - each in the way that host's own description
says, and each refusing rather than overwriting what somebody else put there.
Not responsible for: deciding whether to register anything (`install` does), or
knowing anything about a host beyond its description in `hosts`.

Three ways a host takes an MCP registration, read off the description:
- `format` "toml": wp does not write TOML, so nothing is registered and the
  entry is printed for the person.
- `mcp_cli` set: wp invokes the host's own registration command, or stops with
  the command printed when that command is not on PATH.
- otherwise: wp writes the host's JSON configuration itself, preserving unknown
  keys and keeping a backup of what was there.

Two ways a host takes a skill:
- `skill_dir` set: wp's skill goes there as one directory with SKILL.md in it.
- `instructions` set instead: the skill goes under the host's root and the
  always-read instructions file gets a short marked pointer block.
"""

import importlib
import json
import shlex
import shutil
import subprocess
from pathlib import Path

from weaveprof.integrations import hosts
from weaveprof.integrations.hosts.base import NAME, SKILL, Host
from weaveprof.integrations.install import _files
from weaveprof.integrations.install._files import Refused

SERVE = ("mcp",)
SKILL_FILE = Path(SKILL).name
BEGIN = f"<!-- {NAME}:begin -->"
END = f"<!-- {NAME}:end -->"
CLI_TIMEOUT_S = 60
WITH_MCP = 'uv tool install "weaveprof[mcp] @ <the repository>"'
NO_SERVER = (
    "mcp: not registered, because the MCP server cannot run here: {why}. wp does not "
    "register a server it knows would fail to start - the host would offer the tool and "
    "every call to it would fail, which is worse than not offering it. Install the engine "
    "with the packages the server needs and run this again:\n\n    " + WITH_MCP + "\n\n"
    "The skill is registered either way, and profiling itself does not need them."
)


def skill(host: Host, source: Path) -> list[str]:
    """Put wp's skill where `host` reads it. Returns what happened, for a person."""
    root = hosts.root(host)
    if host.skill_dir:
        return _bundle(source, root / host.skill_dir / NAME)
    if host.instructions:
        target = root / NAME
        done = _bundle(source, target)
        try:
            return done + _pointer(host, root, target / SKILL_FILE)
        except Refused as refused:
            refused.done = tuple(done) + refused.done
            raise
    raise Refused(
        f"skill: {host.name} has neither a documented place for user-level skills nor a "
        "file it always reads, so wp has nowhere to put the skill that it knows this host "
        "will read. Nothing was written."
    )


def mcp(host: Host, program: Path) -> list[str]:
    """Register wp's MCP server with `host`, which serves `program mcp`.

    Checks whether the server module can be imported before registering. For TOML
    hosts (where wp writes nothing), the missing-SDK note is included alongside the
    manual entry rather than raising a refusal.
    """
    why = _why_no_server()
    if host.format == "toml":
        return [_by_hand(host, program, why)]
    if why is not None:
        raise Refused(NO_SERVER.format(why=why))
    if host.mcp_cli:
        return _by_host_command(host, program)
    return _by_configuration(host, program)


def _by_hand(host: Host, program: Path, why: str | None) -> str:
    """What to tell the person about a host whose configuration wp does not write."""
    said = (
        f"mcp: not registered. {host.name} keeps its configuration in TOML and this "
        f"version of wp does not write TOML, so nothing was changed. If an agent on "
        f"this machine needs it, add it by hand: the server is "
        f"{shlex.join([str(program), *SERVE])}."
    )
    if why is None:
        return said
    return (
        f"{said} Note that the server cannot run on this machine as it is ({why}), so "
        f"adding the entry is not enough on its own: {WITH_MCP}"
    )


def engine_s_own(error: ImportError) -> bool:
    """Whether what could not be imported is one of the engine's own modules."""
    return error.name is None or error.name == NAME or error.name.startswith(f"{NAME}.")


def _why_no_server() -> str | None:
    """Why the MCP server cannot run here, or None when it can.

    Imported lazily inside this function so that CLI commands (`profile`, `doctor`)
    do not pull in the optional MCP SDK.
    """
    try:
        importlib.import_module("weaveprof.integrations.mcp_server")
    except ImportError as error:
        if engine_s_own(error):
            raise
        return str(error)
    return None


def _by_host_command(host: Host, program: Path) -> list[str]:
    """Ask the host's own command to register the server."""
    assert host.mcp_cli is not None
    command = [*host.mcp_cli, NAME, str(program), *SERVE]
    found = shutil.which(command[0])
    if found is None:
        raise Refused(
            f"mcp: {command[0]!r} is not on PATH, so wp cannot ask {host.name} to register "
            f"the MCP server. {host.mcp_cli_why}\n"
            f"Run this yourself:\n\n    {shlex.join(command)}\n\n"
            "Everything else is done; this one step is left."
        )
    try:
        ran = subprocess.run(  # noqa: S603 - the program is the host's own, from its description
            [found, *command[1:]],
            capture_output=True,
            text=True,
            timeout=CLI_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise Refused(f"mcp: {shlex.join(command)} could not be run: {error}") from error
    if ran.returncode != 0:
        raise Refused(
            f"mcp: {host.name}'s own command refused, and wp does not write this host's "
            f"configuration itself. {host.mcp_cli_why}\n"
            f"what was run:\n\n    {shlex.join(command)}\n\n"
            f"what it said (status {ran.returncode}):\n{_said(ran)}\n"
            "If it says the server is already registered, there is nothing left to do."
        )
    return [
        f"mcp: registered by {host.name} itself, with {shlex.join(command)}"
        + (f"; it said: {ran.stdout.strip()}" if ran.stdout.strip() else "")
    ]


def _said(ran: "subprocess.CompletedProcess[str]") -> str:
    """Both streams of a command that failed, verbatim and never summarized."""
    both = "\n".join(part.strip() for part in (ran.stdout, ran.stderr) if part.strip())
    return both or "(it printed nothing)"


def _by_configuration(host: Host, program: Path) -> list[str]:
    """Write the entry into the host's own JSON configuration."""
    config = hosts.root(host) / host.config
    document = _files.read_json(config)
    servers = document.get(host.mcp_key, {})
    if not isinstance(servers, dict):
        raise Refused(
            f"mcp: {config} has {host.mcp_key!r}, but it holds "
            f"{type(servers).__name__}, not an object of servers. wp will not rewrite it."
        )
    wanted = {"command": str(program), "args": list(SERVE)}
    present = servers.get(NAME)
    if present == wanted:
        return [f"mcp: already registered in {config}, with this very entry; nothing changed"]
    if present is not None:
        raise Refused(
            f"mcp: {config} already has an entry for {NAME} and it is not the one this "
            f"would write. wp does not overwrite what is there.\n"
            f"  there now:  {json.dumps(present, sort_keys=True)}\n"
            f"  would write: {json.dumps(wanted, sort_keys=True)}\n"
            "Decide which is right: edit the file, or take the entry out and run this again."
        )
    document[host.mcp_key] = {**servers, NAME: wanted}
    kept = _files.save(config, json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    return [f"mcp: registered in {config}" + _kept(kept)]


def _bundle(source: Path, target: Path) -> list[str]:
    """Copy wp's skill files to `target`, which is wp's own directory there."""
    written = []
    for relative in _tree(source):
        _files.save(target / relative, (source / relative).read_text(encoding="utf-8"), keep=False)
        written.append(relative)
    report = [f"skill: {len(written)} file(s) written under {target}: {', '.join(written)}"]
    strangers = sorted(set(_tree(target)) - set(written)) if target.is_dir() else []
    if strangers:
        report.append(
            f"skill: {target} also holds {len(strangers)} file(s) that are not wp's "
            f"({', '.join(strangers)}). They were left alone; wp deletes nothing there."
        )
    return report


def _tree(top: Path) -> list[str]:
    """Every file under `top`, as paths relative to it, in a settled order.

    Symbolic links are left out rather than followed: what they point at is not part of
    this bundle.
    """
    if not top.is_dir() or top.is_symlink():
        return []
    found = [
        str(path.relative_to(top))
        for path in top.rglob("*")
        if path.is_file() and not path.is_symlink()
    ]
    return sorted(found)


def _pointer(host: Host, root: Path, skill_file: Path) -> list[str]:
    """Point the host's always-read file at the skill, between markers of wp's own."""
    override = root / host.instructions_override if host.instructions_override else None
    if override is not None and override.exists():
        raise Refused(
            f"skill: {override} exists, and {host.name} reads it instead of "
            f"{root / host.instructions}. Writing into the other file would register "
            f"nothing, so wp stopped rather than appear to have worked.\n"
            f"Either move {override.name} aside and run this again, or add these lines to "
            f"it yourself:\n\n{_block(_quotable(skill_file))}"
        )
    assert host.instructions is not None
    file = root / host.instructions
    text = _files.read_text(file)
    block = _block(_quotable(skill_file))
    present = _between(text)
    if present == block:
        return [f"skill: {file} already points at it, unchanged"]
    if present is not None:
        raise Refused(
            f"skill: {file} already has a {NAME} block and it is not the one this would "
            f"write. wp does not overwrite it.\n"
            f"there now:\n{present}\n\nwould write:\n{block}\n\n"
            "Take the old block out and run this again, or edit it by hand."
        )
    joined = f"{text.rstrip()}\n\n{block}\n" if text.strip() else f"{block}\n"
    kept = _files.save(file, joined)
    return [f"skill: {file} now points at it" + _kept(kept)]


def _quotable(skill_file: Path) -> Path:
    """Verify `skill_file` contains no characters that would break Markdown code quotes."""
    bad = [name for name in ("`", "\n", "\r") if name in str(skill_file)]
    if bad:
        raise Refused(
            f"skill: {skill_file!s} holds a character that cannot be written into the "
            f"pointer this host reads ({', '.join(repr(one) for one in bad)}), because the "
            f"pointer quotes the path. Nothing was written to the pointer. Put the "
            f"configuration root somewhere without it, or add the lines by hand."
        )
    return skill_file


def _block(skill_file: Path) -> str:
    """The lines wp puts in a host's always-read file (by absolute path)."""
    return (
        f"{BEGIN}\n"
        f"## WeaveProfiler (wp)\n"
        f"\n"
        f"WeaveProfiler is installed on this machine. It profiles the inside of one GPU\n"
        f"kernel: where its time goes, which part waits on what. When asked what a GPU\n"
        f"kernel is doing internally, why it is slow, or where its time goes, read\n"
        f"`{skill_file}` first and follow it.\n"
        f"{END}"
    )


def _between(text: str) -> str | None:
    """What stands between wp's markers in `text`, or None when they are not both there."""
    start = text.find(BEGIN)
    end = text.find(END, start + len(BEGIN)) if start != -1 else -1
    if start == -1 or end == -1:
        return None
    return text[start : end + len(END)]


def _kept(kept: Path | None) -> str:
    """Where the replaced file was copied to, said so a person can undo the change."""
    return f"; what was there is kept at {kept}" if kept is not None else ""
