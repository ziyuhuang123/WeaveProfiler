"""Access: register the engine with an agent host (Spec 4.1 item 11, UI 7).

Responsible for: finding the engine's own program by absolute path, telling
whether this machine has a device at all, and then, for the one host named,
registering wp's skill and - only where a device makes it useful - wp's MCP
server, plus ensuring a sealing key exists. It prints what it did, what it did
not do, and whether that host needs a new session.
Not responsible for: installing the engine itself (run by a person or an agent),
elevating privileges, changing PATH, touching a shell start-up file, or deciding
anything a person should decide (Spec 5.3).

Where the facts about one host live: `hosts`, one JSON file each (Spec 9). What
to do with them: `_hosts`. How a file of somebody else's is replaced: `_files`.

Every refusal in this module raises `Refused`, nothing further is written, and
the command exits 2. What was already done before the stop is printed first, so
that the person knows what state the machine is in.
"""

import os
import sys
from pathlib import Path

from weaveprof import backends as platforms
from weaveprof.engine import seal
from weaveprof.integrations import hosts
from weaveprof.integrations.hosts.base import Host
from weaveprof.integrations.install import _hosts
from weaveprof.integrations.install._files import Refused
from weaveprof.integrations.install._hosts import WITH_MCP, engine_s_own

__all__ = ["WITH_MCP", "Refused", "engine_s_own", "install"]

# wp's own skill, as it is shipped inside this package.
SKILL_SOURCE = Path(__file__).parent / "skill"

SYSTEM = (
    "--system is refused: this version only writes user-level agent registrations "
    "and has nothing to install at system level."
)
NO_DEVICE = (
    "mcp: not registered, because this machine has no device wp knows. An MCP server "
    "here would have nothing to profile. This is the right outcome on the machine an "
    "agent runs on when the GPU is elsewhere: the skill is registered, and it explains "
    "how to reach a machine that has one."
)


def install(agent: str, system: bool = False) -> tuple[str, ...]:
    """Register wp with `agent`. Returns what happened, a line at a time.

    Raises `Refused` when a person has to decide something; what had already been
    done by then is on the exception's `done`, so that nothing is lost from the
    report.
    """
    report: list[str] = []
    try:
        _register(agent, system, report)
    except Refused as refused:
        refused.done = tuple(report) + refused.done
        raise
    return tuple(report)


def _register(agent: str, system: bool, report: list[str]) -> None:
    if system:
        raise Refused(SYSTEM)
    host = _host(agent)
    report += _hosts.skill(host, SKILL_SOURCE)
    if platforms.detect().gpus:
        report += _hosts.mcp(host, _program())
    else:
        report.append(NO_DEVICE)
    report.append(_sealing_key())
    report.append(_restart(host))


def _sealing_key() -> str:
    """Make sure this machine has a key to seal with, and say where it is."""
    where = seal.ensure_key()
    if where is None:
        return seal.key_problem() or "the sealing key could not be made"
    return f"sealing key: {where} (readable by its owner only)"


def _host(agent: str) -> Host:
    """The description of the host named, or a refusal naming the ones there are."""
    try:
        return hosts.load(agent)
    except ValueError as error:
        known = ", ".join(hosts.known())
        raise Refused(f"{error}. The hosts wp has a description for: {known}.") from error


def _program() -> Path:
    """The engine's own program, by absolute path.

    Taken from how this process was started, resolved, and checked to be an
    executable file so the registered entry works regardless of the host's PATH.
    """
    raw = sys.argv[0] if sys.argv else ""
    resolved = Path(raw).resolve() if raw else None
    if resolved is None or not resolved.is_file() or not os.access(resolved, os.X_OK):
        became = f", which is {resolved}" if resolved is not None else ""
        raise Refused(
            f"the engine's own program could not be found, so there is no absolute path "
            f"to register. This process was started as {raw!r}{became}, and that is not "
            f"an executable file.\n"
            f"If the engine is installed, run this command again by its absolute path. "
            f"If the engine is only a directory on PYTHONPATH, there is nothing to "
            f"register on this machine and nothing needs to be: that way of running wp "
            f"uses its command line, not a host's MCP server."
        )
    return resolved


def _restart(host: Host) -> str:
    """Whether that host needs a new session, in the host's own words."""
    answers = {
        True: "a new session is needed before this takes effect.",
        False: "no new session is needed.",
        None: "whether a new session is needed is not known.",
    }
    return (
        f"new session: {answers[host.restart_needed]} {host.restart_note}\n"
        f"Either way, the check that always holds: look for wp's `profile` in your tool "
        f"list. If it is not there, start a new session."
    )
