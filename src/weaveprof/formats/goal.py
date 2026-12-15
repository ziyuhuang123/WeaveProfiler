"""goal.json: optional user-owned red-line locks and required coverage checklist.

Responsible for: loading an optional `<input_dir>/goal.json` file and checking its
static invariants (red-line locks on `run.json`, kernel, launch, and sources; required
declared categories and single-region guard on `probe.json`).
Not responsible for: runtime execution verification (`checks._records` checks that
declared categories actually executed and meet `min_warp_coverage_pct`).

When `goal.json` is absent, profiling behaves identically to baseline (100% backwards
compatible). Red-line lock violations report `who="user"` (`code=2`); missing required
coverage items report `who="agent"` (`code=1`) so the agent updates `probe.json`.
"""

import hashlib
import os
from pathlib import Path, PurePosixPath
from typing import Annotated

from pydantic import Field, StringConstraints, field_validator

from weaveprof.formats import run as run_format
from weaveprof.formats._base import Strict
from weaveprof.formats.feedback import Problem, Rejected, pointer, read_json, validate
from weaveprof.formats.probe import FILE_NAME as PROBE_FILE
from weaveprof.formats.probe import Name, ProbeSpec
from weaveprof.formats.vocab import Action, Check

FILE_NAME = "goal.json"

_GOAL_SHA256 = r"^(?:sha256:)?[0-9a-fA-F]{64}$"
GoalSha256 = Annotated[str, StringConstraints(pattern=_GOAL_SHA256)]


class GoalSpec(Strict):
    """Optional acceptance contract and red-line locks in `goal.json`."""

    # Red-line locks (user-owned; any mismatch stops with code 2 / who="user").
    locked_run_sha256: GoalSha256 | None = None
    locked_kernel: Annotated[str, StringConstraints(pattern=r"^[A-Za-z_]\w*$")] | None = None
    locked_launch: int | None = Field(default=None, ge=0)
    locked_sources: dict[str, GoalSha256] | None = None

    # Required probe coverage (agent-fixable; missing items return code 1 / who="agent").
    must_cover: tuple[Name, ...] = ()
    forbid_single_region_only: bool = False
    min_warp_coverage_pct: float | None = Field(default=None, ge=0.0, le=100.0)

    @field_validator("locked_sources")
    @classmethod
    def _locked_source_paths_stay_inside(
        cls, sources: dict[str, str] | None
    ) -> dict[str, str] | None:
        if sources is None:
            return None
        for name in sources:
            if not _is_plain_path(name):
                raise ValueError(f"{name!r} must be a plain path relative to the source directory")
        return sources


def load_optional(input_dir: Path) -> GoalSpec | None:
    """Load `<input_dir>/goal.json` if present; return None when absent.

    Malformed `goal.json` raises `Rejected` with `who="user"` (`code=2`) because
    `goal.json` is the user/controller lock specification, not an agent-edited file.
    """
    path = Path(input_dir) / FILE_NAME
    if not os.path.lexists(path):
        return None
    try:
        document = read_json(path)
    except Rejected as error:
        user_problems = [
            Problem(
                check=p.check,
                what=p.what,
                measured=p.measured,
                where=p.where,
                why=p.why,
                action=Action.NONE,
                who="user",
            )
            for p in error.problems
        ]
        raise Rejected(
            user_problems,
            f"Stop and ask the user to fix {FILE_NAME}; do not modify {FILE_NAME} yourself.",
        ) from error
    loaded, problems = validate(GoalSpec, document, FILE_NAME)
    if loaded is None:
        user_problems = [
            Problem(
                check=p.check,
                what=p.what,
                measured=p.measured,
                where=p.where,
                why=p.why,
                action=Action.NONE,
                who="user",
            )
            for p in problems
        ]
        raise Rejected(
            user_problems,
            f"Stop and ask the user to fix {FILE_NAME}; do not modify {FILE_NAME} yourself.",
        )
    return loaded


def check_static(goal: GoalSpec, probe: ProbeSpec, input_dir: Path, source_dir: Path) -> None:
    """Enforce `goal.json` red-line locks and static probe coverage rules.

    Raises `Rejected` listing every violation found. Lock violations carry `who="user"`
    (exit code 2); static coverage omissions carry `who="agent"` (exit code 1).
    """
    inputs = Path(input_dir)
    source = Path(source_dir)
    lock_problems: list[Problem] = []
    probe_problems: list[Problem] = []

    if goal.locked_run_sha256 is not None:
        expected = _norm_sha256(goal.locked_run_sha256)
        run_path = inputs / run_format.FILE_NAME
        if not run_path.is_file():
            lock_problems.append(
                Problem(
                    check=Check.INPUT,
                    what=(
                        f"goal.json locks {run_format.FILE_NAME} (sha256:{expected}), "
                        f"but {run_format.FILE_NAME} is missing"
                    ),
                    measured={"expected": f"sha256:{expected}", "actual": None},
                    where=f"{run_format.FILE_NAME}:",
                    action=Action.NONE,
                    who="user",
                )
            )
        else:
            actual = hashlib.sha256(run_path.read_bytes()).hexdigest()
            if actual != expected:
                lock_problems.append(
                    Problem(
                        check=Check.INPUT,
                        what=(
                            f"{run_format.FILE_NAME} does not match goal.json's "
                            "locked_run_sha256"
                        ),
                        measured={"expected": f"sha256:{expected}", "actual": f"sha256:{actual}"},
                        where=f"{run_format.FILE_NAME}:",
                        action=Action.NONE,
                        who="user",
                    )
                )

    if goal.locked_kernel is not None and probe.kernel != goal.locked_kernel:
        lock_problems.append(
            Problem(
                check=Check.INPUT,
                what=(
                    f"probe.json targets kernel {probe.kernel!r}, but goal.json locks "
                    f"locked_kernel to {goal.locked_kernel!r}"
                ),
                measured={"expected": goal.locked_kernel, "actual": probe.kernel},
                where=f"{PROBE_FILE}:/kernel",
                action=Action.NONE,
                who="user",
            )
        )

    if goal.locked_launch is not None:
        effective_launch = 0 if probe.launch is None else probe.launch
        if effective_launch != goal.locked_launch:
            lock_problems.append(
                Problem(
                    check=Check.INPUT,
                    what=(
                        f"probe.json targets launch {effective_launch}, but goal.json locks "
                        f"locked_launch to {goal.locked_launch}"
                    ),
                    measured={"expected": goal.locked_launch, "actual": probe.launch},
                    where=f"{PROBE_FILE}:/launch",
                    action=Action.NONE,
                    who="user",
                )
            )

    if goal.locked_sources is not None:
        for rel, raw_expected in sorted(goal.locked_sources.items()):
            expected = _norm_sha256(raw_expected)
            disk_path = source / rel
            if not disk_path.is_file():
                lock_problems.append(
                    Problem(
                        check=Check.INPUT,
                        what=f"locked source file {rel} is missing from source_dir",
                        measured={"file": rel, "expected": f"sha256:{expected}", "actual": None},
                        where=f"{FILE_NAME}:{pointer('locked_sources', rel)}",
                        action=Action.NONE,
                        who="user",
                    )
                )
                continue
            actual = hashlib.sha256(disk_path.read_bytes()).hexdigest()
            if actual != expected:
                lock_problems.append(
                    Problem(
                        check=Check.INPUT,
                        what=f"source file {rel} violates goal.json's locked_sources hash",
                        measured={
                            "file": rel,
                            "expected": f"sha256:{expected}",
                            "actual": f"sha256:{actual}",
                        },
                        where=f"{FILE_NAME}:{pointer('locked_sources', rel)}",
                        action=Action.NONE,
                        who="user",
                    )
                )
            elif rel in probe.sources and _norm_sha256(probe.sources[rel]) != expected:
                lock_problems.append(
                    Problem(
                        check=Check.INPUT,
                        what=(
                            f"probe.json:/sources/{rel} differs from goal.json's "
                            "locked_sources hash"
                        ),
                        measured={
                            "file": rel,
                            "expected": f"sha256:{expected}",
                            "actual": probe.sources[rel],
                        },
                        where=f"{PROBE_FILE}:{pointer('sources', rel)}",
                        action=Action.NONE,
                        who="user",
                    )
                )

    if goal.must_cover:
        declared = {r.category for r in probe.regions if r.category} | {
            op.category for op in probe.async_ops if op.category
        }
        missing = [cat for cat in dict.fromkeys(goal.must_cover) if cat not in declared]
        if missing:
            probe_problems.append(
                Problem(
                    check=Check.INPUT,
                    what=(
                        f"probe.json does not cover required goal.json categories: "
                        f"{', '.join(missing)}"
                    ),
                    measured={
                        "missing_categories": missing,
                        "declared_categories": sorted(declared),
                        "must_cover": list(goal.must_cover),
                    },
                    where=f"{PROBE_FILE}:",
                    action=Action.FIX_INPUT,
                    who="agent",
                )
            )

    if goal.forbid_single_region_only and len(probe.regions) <= 1 and len(probe.async_ops) == 0:
        probe_problems.append(
            Problem(
                check=Check.INPUT,
                what=(
                    "goal.json forbids probing only a single region with no other regions "
                    "or async operations"
                ),
                measured={"regions": len(probe.regions), "async": len(probe.async_ops)},
                where=f"{PROBE_FILE}:/regions",
                action=Action.FIX_INPUT,
                who="agent",
            )
        )

    all_problems = lock_problems + probe_problems
    if not all_problems:
        return
    if lock_problems:
        then = (
            f"Stop and show the user: a red-line lock in {FILE_NAME} was violated; "
            "do not alter locked inputs or goal.json."
        )
    else:
        then = (
            f"Update {PROBE_FILE} to declare every required category and coverage constraint "
            f"in {FILE_NAME}, then call again."
        )
    raise Rejected(all_problems, then)


def _norm_sha256(value: str) -> str:
    return value.removeprefix("sha256:").lower()


def _is_plain_path(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts and name == str(path)
