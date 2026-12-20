"""Agent hosts: the hosts the engine can register itself with (Spec 9, UI 3.3).

Responsible for: loading one host's description by name, saying which there are,
and where one of them keeps its user-level files on this machine.
Not responsible for: registering anything (install), reading any host's files
(doctor), or anything about a particular host beyond its JSON file.
"""

import os
from importlib import resources
from pathlib import Path

from weaveprof.integrations.hosts.base import Host


def load(name: str) -> Host:
    """The description stored in `<name>.json` next to this file."""
    file = resources.files(__package__).joinpath(f"{name}.json")
    if not file.is_file():
        raise ValueError(f"no agent host description named {name!r}")
    return Host.model_validate_json(file.read_text(encoding="utf-8"), by_name=False)


def known() -> tuple[str, ...]:
    """The names of the host descriptions there are."""
    files = resources.files(__package__).iterdir()
    return tuple(sorted(f.name[: -len(".json")] for f in files if f.name.endswith(".json")))


def root(host: Host, home: Path | None = None) -> Path:
    """Where `host` keeps its user-level files on this machine: the absolute path in
    the variable it reads when that is set, else a place under the home directory."""
    if host.root_variable and (given := os.environ.get(host.root_variable)):
        return Path(given)
    base = home or Path.home()
    return base / host.root if host.root else base
