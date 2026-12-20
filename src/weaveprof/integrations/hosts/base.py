"""What an agent host is (Spec 9, UI 3.3).

Responsible for: the shape of an agent host's description (pure data, one JSON
file per host): where that host keeps its user-level files, which key in its
configuration holds the MCP servers, and where it reads skills from.
Not responsible for: writing any of it (install), deciding anything from it,
or reading any host's files (doctor does that).

These facts belong to install's adapters by rights, but doctor has to report
where wp is registered (UI 3.4) and orchestration may not import access
(Spec 9). The part of them that is pure data therefore lives here, next to the
device descriptions and of the same nature; the adapters stay in install, for
the hosts whose format needs code. Adding an agent host is adding one JSON file
here and, where its format needs it, one adapter there.

A field is added by the change that first reads it, together with its value in
every host file.
"""

from typing import Literal

from weaveprof.engine.formats._base import Strict

NAME = "weaveprof"  # what wp registers itself as: the MCP server's name, the skill's directory
# wp's own skill inside a host's skill directory: one directory per skill with SKILL.md in
# it, which is how the skills those hosts already have are laid out.
SKILL = f"{NAME}/SKILL.md"


class Host(Strict):
    """One agent host."""

    name: str
    format: Literal["json", "toml"]  # how its configuration file is written
    # Where this host keeps its user-level files: `root` relative to the home directory
    # (None: the home directory itself), or the absolute path in `root_variable` when that
    # variable is set, which is what the host itself does with it.
    root: str | None
    root_variable: str | None
    config: str  # the file that holds the MCP registrations, relative to the root
    mcp_key: str  # the object (JSON) or table (TOML) in it that holds one entry per server
    # Where this host reads user-level skills from, relative to the root; None: this host
    # has no documented place for them.
    skill_dir: str | None
    # The file this host always reads at the start of a session, relative to the root;
    # None: this host has none, and its skills go in `skill_dir`. A host that has no
    # documented skill directory is reached through this file instead: wp's skill goes in
    # a directory of wp's own under the root and this file is given a few lines pointing
    # at it, because the whole of a skill in a file read at every session start would be
    # a permanent cost to the person.
    instructions: str | None
    # The file this host reads *instead of* `instructions` when it exists, relative to the
    # root; None: this host has no such file. Writing into `instructions` while this one
    # exists registers nothing, so install refuses instead.
    instructions_override: str | None
    # Whether a session already open picks up a registration: True, False, or None for
    # "not known", which is not the same as False and is said as such. install prints it;
    # nothing decides from it (the skill looks at the tool list instead, design note 41).
    restart_needed: bool | None
    restart_note: str  # that answer in words, for a person to read
    # This host's own command that registers a user-level MCP server, when wp must not
    # write its configuration itself; None: wp writes `config`. The name, the program and
    # its arguments are appended to it.
    mcp_cli: tuple[str, ...] | None
    mcp_cli_why: str | None  # why wp does not write this host's configuration
