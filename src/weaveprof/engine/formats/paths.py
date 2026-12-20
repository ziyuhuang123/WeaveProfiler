"""Where the engine keeps things of its own, outside any artifact directory.

Responsible for: being the one place those paths are spelled.
Not responsible for: creating any of them, or deciding what may be read from
them. A description says where a thing is; making it is the job of whoever
needs it (the sealing key: `seal.ensure_key`).

Why here and not in `install`: three layers need these paths — `seal` signs
with the key, `install` creates it when registering the engine, and `doctor`
reports where it is. A capability may not import an access module, and neither
may orchestration, so `install` cannot be where the others read it from.
Descriptions is the one layer they can all read.

Functions, and not the constants these were
-------------------------------------------
A constant is worked out when this module is imported, and the home it is worked
out from is a fact about the process rather than about the module: anything that
moves HOME afterwards leaves the constants pointing at the home they were
computed from. The engine then writes outside the home it is running under, and
nothing can notice, because the path anyone would compare against is the same
stale one.

That was being paid for twice. Each of these paths had a monkeypatch of its own
in the test suite - four of them, each moving one path to a temporary directory
of its own, so the engine's own directory was not one directory there at all.
And `runs` was imported by name into two modules as `DEFAULT_RUNS`, so each held
its own binding and each had to be patched where it was used. Reading the home at
the time of the call removes both: one fact moves, and no copy of it can go stale.
"""

import os
from pathlib import Path

ENGINE_HOME_ENV = "WEAVEPROF_HOME"


def engine_dir() -> Path:
    """The engine's own directory: `$WEAVEPROF_HOME` if set and non-empty, else `~/.weaveprof`."""
    raw = os.environ.get(ENGINE_HOME_ENV)
    if raw and raw.strip():
        return Path(raw.strip()).expanduser()
    return Path.home() / ".weaveprof"


def runs() -> Path:
    """Where a profile call's artifacts go when the caller names no directory (UI 3.6),
    and the only tree `clean` empties.

    Here rather than in the pipeline because `doctor` reports what the pipeline uses
    (UI 3.4) and orchestration modules may not import each other (Spec 9).
    """
    return engine_dir() / "runs"


def seal_key() -> Path:
    """The key a seal is signed with (UI 4.4).

    Kept in its own file so its permissions can be restricted to the owner only (0600).
    """
    return engine_dir() / "seal.key"


def drawing_cache() -> Path:
    """Where the drawing library keeps its font cache, instead of the person's home.

    The engine's, not the library's default, because the library's default is
    `$HOME/.matplotlib` and a new directory in the person's home is the thing acceptance
    5 forbids. Pointed at through `MPLCONFIGDIR` by `export.figure`, which is the one
    place the library is imported; the reasoning about WHEN that has to be set is there,
    because it is a fact about importing it rather than about this path.

    The cost of the engine choosing: whoever deletes the engine's directory pays for the
    font cache to be built again on the next call, which takes a few seconds and says so
    on stderr. That is the price of the person's home staying as they left it.
    """
    return engine_dir() / "drawing-cache"


def cu_maps() -> Path:
    """Where the physical-unit -> display-row map of each device is kept.

    Engine state, not an artifact: the row a physical compute unit was first given has to
    outlive the run that gave it, or the next run's subset of units would renumber it.
    """
    return engine_dir() / "cu_maps"


def left_by_a_call(out_dir: Path | None) -> tuple[Path, ...]:
    """The only places a finished profile call may have left a file.

    Acceptance 5's first half - no new files outside the tool's own directories - had no
    definition in the code to be checked against. This is it, and it is written for what
    a call LEAVES rather than for what it touches while it runs.

    So the temporary working directory is deliberately not a member, even though a call
    writes a great deal in it. It is removed when the call ends, whatever happened, and
    one test says so by name. Listing it here would make a working directory that was
    NOT removed an allowed thing: a leftover `weaveprof-*` would fall inside the
    definition and no check could report it. A list that names something makes that
    thing's presence unreportable, which is why this one names as little as it can.

    Two members, then: the engine's own directory, which holds the lock on one call at a
    time, the default run directory, the sealing key, and the drawing cache; and the
    directory the caller asked for, when they asked for one. With no `out_dir` the
    artifacts go under the first member, so it is the whole answer.

    One exception, written down here rather than left to be discovered: a person who has
    set `MPLCONFIGDIR` themselves keeps their own cache directory (`export.figure` does
    not override it), and that directory is theirs and may be anywhere. For such a
    machine this definition - and the acceptance sentence with it - holds for everything
    except that one directory. An exception nobody wrote down gets read as not existing.
    """
    return (engine_dir(),) if out_dir is None else (engine_dir(), Path(out_dir))


def chosen_drawing_cache() -> str | None:
    """What `MPLCONFIGDIR` says, when the person set it themselves rather than the
    engine. None when the engine's own choice is in force, which is the ordinary case.

    Here and not in `export.figure` because the exception in `left_by_a_call` above is
    about this fact, and a check that wants to allow for it reads it from the same place
    the definition does.
    """
    chosen = os.environ.get("MPLCONFIGDIR")
    return chosen if chosen and chosen != str(drawing_cache()) else None


def is_inside(target: Path, directory: Path) -> bool:
    """Return True if `target` lies inside `directory` (lexically or via symlinks)."""
    dir_resolved = directory.resolve()
    dir_lexical = Path(os.path.normpath(os.path.abspath(directory)))
    target_lexical = Path(os.path.normpath(os.path.abspath(target)))
    for candidate in (target.resolve(), target.parent.resolve(), target_lexical):
        if candidate.is_relative_to(dir_resolved) or candidate.is_relative_to(dir_lexical):
            return True
    return False
