"""Access: replace one file of somebody else's without losing what was in it.

Responsible for: reading a JSON configuration, writing a file in place of an
existing one so that a failure leaves the old one behind, keeping a copy of
what was replaced, and refusing a path that is not a plain file.
Not responsible for: what goes in any of these files (the adapters decide),
or creating anything outside the directory it is given a path in.

Two rules hold for every write here, and both are refusals rather than
best-effort behaviour.

A path that is a symbolic link is refused and never written through. Writing
through one would put wp's content wherever the link points - a file outside
the host's configuration, possibly one wp has no business in - and a write
truncates, so the original would be gone.

A file that is replaced is copied first, next to itself, and the copy's path is
reported so that the person can undo the change by hand. Nothing is ever edited
in place: the new content is written to a temporary file in the same directory
and renamed over the old one, which is atomic on one filesystem, so an
interrupted install leaves the host's own file intact.
"""

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

SUFFIX = "weaveprof-backup"


class Refused(Exception):
    """install stopped and a person has to decide (UI 3.2 code 2).

    Raised, not returned, and never caught to carry on with something else:
    every message says what was found and what the person can do about it.

    `done` is what had already been registered when the stop happened, so that
    the person is told the state the machine is in and not only what failed.
    Empty unless `install` fills it in.
    """

    done: tuple[str, ...] = ()


def read_json(path: Path) -> dict[str, Any]:
    """What is in `path`, or an empty document when it is not there.

    A file that is there and does not parse is refused: it is the host's own
    file, and rewriting something wp could not read would lose it.
    """
    _plain_file(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as error:
        raise Refused(f"{path} could not be read: {error}") from error
    if not text.strip():
        return {}
    try:
        document = json.loads(text)
    except ValueError as error:
        raise Refused(
            f"{path} is not valid JSON ({error}), so wp will not rewrite it. "
            "This is the host's own file: look at it, or move it aside, and run this again."
        ) from error
    if not isinstance(document, dict):
        raise Refused(f"{path} holds {type(document).__name__}, not a JSON object")
    return document


def read_text(path: Path) -> str:
    """What is in `path`, or an empty string when it is not there."""
    _plain_file(path)
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""
    except (OSError, ValueError) as error:
        raise Refused(f"{path} could not be read: {error}") from error


def save(path: Path, text: str, keep: bool = True) -> Path | None:
    """Put `text` in `path`, keeping a copy of what was there.

    Returns where that copy is, or None when there was nothing to copy. The
    directory is created if it is not there; a host whose configuration root
    does not exist yet is the normal case on a machine where it was never used.

    `keep` False is for a file of wp's own, which wp may replace with a newer
    version of itself: there is nothing of anybody else's in it to keep, and a
    copy per install would pile up in the person's directory. It never applies
    to a file a host wrote.
    """
    _plain_file(path)
    # Read before writing: an existing file keeps its own mode, and a file that did not
    # exist is created 0600. wp does not widen the reach of a host's configuration.
    mode = (path.stat().st_mode & 0o7777) if path.exists() else 0o600
    kept = _keep(path) if keep else None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise Refused(f"{path.parent} could not be created: {error}") from error
    # A name of wp's own in the same directory, so that the rename below stays on one
    # filesystem and is therefore atomic.
    temporary = path.with_name(f"{path.name}.{SUFFIX}-new")
    try:
        handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except OSError as error:
        temporary.unlink(missing_ok=True)
        raise Refused(f"{path} could not be written: {error}") from error
    return kept


def _keep(path: Path) -> Path | None:
    """A copy of `path` next to itself, named so that a person can find it."""
    if not path.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    kept = path.with_name(f"{path.name}.{SUFFIX}-{stamp}")
    try:
        shutil.copy2(path, kept)
    except OSError as error:
        raise Refused(f"{path} could not be copied to {kept}: {error}") from error
    return kept


def _plain_file(path: Path) -> None:
    """Refuse anything that is not a plain file, and refuse a symbolic link.

    `is_symlink` is asked of the path itself, not followed, so a link to a file
    that exists is refused too: see this module's own docstring for why.
    """
    if path.is_symlink():
        raise Refused(
            f"{path} is a symbolic link. wp does not write through one: it would put this "
            f"content wherever the link points, and a write truncates, so what is there "
            f"now would be gone. Look at where it points, then move it aside or write the "
            f"entry by hand."
        )
    if path.exists() and not path.is_file():
        raise Refused(f"{path} is not a plain file")
