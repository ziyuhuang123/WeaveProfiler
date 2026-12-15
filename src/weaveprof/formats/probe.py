"""probe.json: which kernel to profile and where to put probes (UI 2).

Responsible for: the shape of probe.json; the rules that can be checked from
the file alone; comparing the declared source hashes with the files on disk
(Spec 5.2). Everything wrong with the file is reported in one round.
Not responsible for: whether a line range is a whole statement, or anything
else that needs the source text (inject and the frontend do that); repairing
anything.

There are no warp numbers in this file. Which warps execute a region is a
fact the engine measures (UI 2.2).
"""

import hashlib
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

from pydantic import Field, StringConstraints, field_validator

from weaveprof.formats._base import Strict
from weaveprof.formats.feedback import Problem, Rejected, pointer, read_json, validate
from weaveprof.formats.vocab import Action, Check

FILE_NAME = "probe.json"

_SHA256 = r"^sha256:[0-9a-f]{64}$"
_WARP_SPEC = re.compile(r"^\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*$")
MAX_WARP_INDEX = 255
Sha256 = Annotated[str, StringConstraints(pattern=_SHA256)]
Name = Annotated[str, StringConstraints(min_length=1)]


class FileLine(Strict):
    """A point in the source: the statement that starts on `line` of `file`."""

    file: Name
    line: int = Field(ge=1)


# Extension hook (Spec 9): today a location is always file + line. When a
# frontend needs another kind, for example an instruction in compiled output,
# this becomes a tagged union with FileLine as its first member.
Location = FileLine


class Region(Strict):
    """A pair of points on one warp: where a stretch of work begins and ends.

    Like brackets, the pairs match and may nest. What is measured is how long
    each execution takes; it is drawn on the warp's own track.

    The file gives the pair as a first and a last line, not as two free
    points. That is a restriction: the two points must be the head and the
    tail of a run of whole statements in one braced block. It is what lets
    the engine tell from the source, before anything runs, that every begin
    has an end and that the end belongs to this very execution.

    The price: a stretch that begins in one branch, or one function, and
    ends in another cannot be written as a region. This is not supported.
    """

    name: Name
    file: Name
    lines: tuple[int, int]  # first and last line, both included
    role: Name | None = None  # a label for the group of warps that run it
    waiting: bool = False  # true when the region does nothing but wait
    category: Name | None = None  # optional semantic tag (e.g. comm/load/compute/epilogue/wait)

    @field_validator("lines")
    @classmethod
    def _first_not_after_last(cls, lines: tuple[int, int]) -> tuple[int, int]:
        if not 1 <= lines[0] <= lines[1]:
            raise ValueError("lines must be [first, last] with 1 <= first <= last")
        return lines


class AsyncOp(Strict):
    """An operation issued at one point and waited for at others.

    These are not brackets. The wait may happen on another warp than the
    issue, and several operations may be issued before the first is waited
    for. A wait is paired with its issue by order, or by slot when one is
    given. What is measured is how many are in flight and how long each wait
    takes; it is drawn on a track of its own.
    """

    name: Name
    issue: Location
    wait: tuple[Location, ...] = Field(min_length=1)
    # A source expression valid at the issue point and at every wait point;
    # it pairs a wait with the issue that used the same slot.
    slot: str | None = None
    category: Name | None = None  # optional semantic tag (e.g. comm/load/compute/epilogue/wait)


class ProbeSpec(Strict):
    """The whole of probe.json."""

    # Function name of the kernel, without template arguments or namespace.
    kernel: Annotated[str, StringConstraints(pattern=r"^[A-Za-z_]\w*$")]
    # Where recording opens, when it is not the launched function itself: a
    # class's operator() run by a generic kernel (CUTLASS 3), say. Any line
    # of that function's definition. The function must run once per launch
    # on every thread, as the body of a kernel does.
    entry: FileLine | None = None
    # Which launch to profile, counted from 0, when `call` launches the
    # kernel more than once (Spec 8 item 5).
    launch: int | None = Field(default=None, ge=0)
    # Every file the line numbers refer to, relative to the source directory,
    # with its hash at the time the line numbers were read.
    sources: dict[str, Sha256] = Field(min_length=1)
    regions: tuple[Region, ...] = ()
    async_ops: tuple[AsyncOp, ...] = Field(default=(), alias="async")
    # Optional display-only warp lane labels (e.g. {"0-1": "dispatch", "2": "loader"}).
    # Pure presentation metadata: does not affect instrumentation or recording.
    warp_roles: dict[str, Name] = Field(default_factory=dict)

    @field_validator("sources")
    @classmethod
    def _paths_stay_inside(cls, sources: dict[str, str]) -> dict[str, str]:
        for name in sources:
            if not _is_plain_path(name):
                raise ValueError(f"{name!r} must be a plain path relative to the source directory")
        return sources

    @field_validator("warp_roles")
    @classmethod
    def _valid_warp_roles(cls, warp_roles: dict[str, str]) -> dict[str, str]:
        _validated_warp_intervals(warp_roles)
        return warp_roles


def _parse_warp_intervals(spec: str) -> tuple[tuple[int, int], ...]:
    """Parse a warp lane spec like '2', '0-3', or '0-1,4,6-7' into bounded closed intervals.

    Validates syntax, ordering, upper bound (`MAX_WARP_INDEX`), and within-key overlap
    using interval sorting without materializing every integer in a range.
    """
    if not isinstance(spec, str) or not _WARP_SPEC.fullmatch(spec):
        raise ValueError(
            f"invalid warp_roles key {spec!r}; expected warp numbers or ranges like '0-3,5'"
        )
    intervals: list[tuple[int, int]] = []
    for part in spec.split(","):
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"reversed warp range {part!r} in warp_roles key {spec!r}")
        else:
            lo = hi = int(part)
        if hi > MAX_WARP_INDEX:
            raise ValueError(
                f"warp {hi} in warp_roles key {spec!r} exceeds maximum allowed warp index "
                f"{MAX_WARP_INDEX}"
            )
        intervals.append((lo, hi))
    intervals.sort()
    for (prev_lo, prev_hi), (cur_lo, _cur_hi) in zip(intervals, intervals[1:], strict=False):
        if prev_hi >= cur_lo:
            dup = max(prev_lo, cur_lo)
            raise ValueError(f"duplicate warp {dup} in warp_roles key {spec!r}")
    return tuple(intervals)


def _validated_warp_intervals(
    warp_roles: Mapping[str, str],
) -> list[tuple[int, int, str, str]]:
    """Parse all `warp_roles` entries into non-overlapping `(lo, hi, key, role)` intervals."""
    all_ivs: list[tuple[int, int, str, str]] = []
    for spec_key, role in warp_roles.items():
        for lo, hi in _parse_warp_intervals(spec_key):
            all_ivs.append((lo, hi, spec_key, role))
    all_ivs.sort(key=lambda item: (item[0], item[1]))
    for (p_lo, p_hi, p_key, _p_role), (c_lo, _c_hi, c_key, _c_role) in zip(
        all_ivs, all_ivs[1:], strict=False
    ):
        if p_hi >= c_lo:
            overlap = max(p_lo, c_lo)
            raise ValueError(
                f"warp {overlap} is declared more than once in warp_roles ({p_key!r} and {c_key!r})"
            )
    return all_ivs


def expand_warp_roles(
    warp_roles: Mapping[str, str], warps_per_cta: int | None = None
) -> dict[int, str]:
    """Expand validated `warp_roles` specs into a `{warp_index: role_name}` map.

    When `warps_per_cta` is provided, raises `ValueError` if any declared warp index
    falls outside `0..warps_per_cta - 1`.
    """
    if warps_per_cta is not None and warps_per_cta < 0:
        raise ValueError(f"warps_per_cta must be non-negative, got {warps_per_cta}")
    intervals = _validated_warp_intervals(warp_roles)
    if warps_per_cta is not None:
        for _lo, hi, spec_key, _role in intervals:
            if hi >= warps_per_cta:
                if warps_per_cta == 0:
                    raise ValueError(
                        f"warp_roles key {spec_key!r} references warp {hi}, but warps_per_cta is 0"
                    )
                raise ValueError(
                    f"warp_roles key {spec_key!r} references warp {hi}, out of range for "
                    f"warps_per_cta={warps_per_cta} (valid: 0..{warps_per_cta - 1})"
                )
    expanded: dict[int, str] = {}
    for lo, hi, _spec_key, role in intervals:
        for w in range(lo, hi + 1):
            expanded[w] = role
    return expanded


def resolve_warp_roles(
    probe: ProbeSpec,
    warps_per_cta: int,
    executed_region_indices: Mapping[int, Sequence[int]],
    region_durations: Mapping[tuple[int, int], float] | None = None,
    active_issue_warps: Mapping[int, str] | None = None,
) -> dict[int, str]:
    """Resolve a display role name for every warp lane `0..warps_per_cta - 1`.

    Three-tier resolution per warp `w`:
    1. Explicit `probe.warp_roles` (raises `ValueError` if any declared warp is >= `warps_per_cta`).
    2. Deduplicated, order-preserving `Region.role` values from regions executed by `w`
       (joined with `"/"` when multiple roles appear).
    3. Smart fallback when neither is declared:
       - no regions, but `active_issue_warps[w]` present -> that async op name;
       - no regions and no async issues -> `"idle"`;
       - all active warps share identical executed region sets (uniform kernel) -> `""`;
       - differentiated warps -> non-waiting region with largest cumulative duration
         (or first executed when `region_durations` is None; falls back to waiting
         regions when all executed regions are waiting).
    """
    explicit = expand_warp_roles(probe.warp_roles, warps_per_cta=warps_per_cta)
    issues = active_issue_warps or {}
    n_regions = len(probe.regions)
    executed: dict[int, tuple[int, ...]] = {}
    for w in range(warps_per_cta):
        ordered: list[int] = []
        seen_idx: set[int] = set()
        for raw_idx in executed_region_indices.get(w, ()):
            idx = int(raw_idx)
            if 0 <= idx < n_regions and idx not in seen_idx:
                seen_idx.add(idx)
                ordered.append(idx)
        executed[w] = tuple(ordered)

    active_sigs: set[tuple[frozenset[int], str]] = set()
    for w in range(warps_per_cta):
        if executed[w]:
            active_sigs.add((frozenset(executed[w]), ""))
        elif issues.get(w):
            active_sigs.add((frozenset(), str(issues[w])))
    differentiated = len(active_sigs) > 1

    resolved: dict[int, str] = {}
    for w in range(warps_per_cta):
        if w in explicit:
            resolved[w] = explicit[w]
            continue
        reg_indices = executed[w]
        roles_seen: list[str] = []
        for idx in reg_indices:
            role = probe.regions[idx].role
            if role and role not in roles_seen:
                roles_seen.append(role)
        if roles_seen:
            resolved[w] = "/".join(roles_seen)
            continue
        if not reg_indices:
            issue_name = issues.get(w)
            resolved[w] = str(issue_name) if issue_name else "idle"
            continue
        if not differentiated:
            resolved[w] = ""
            continue
        non_waiting = [idx for idx in reg_indices if not probe.regions[idx].waiting]
        pool = non_waiting if non_waiting else list(reg_indices)
        if region_durations is not None:
            best = max(
                pool,
                key=lambda idx: (float(region_durations.get((w, idx), 0.0)), -pool.index(idx)),
            )
        else:
            best = pool[0]
        resolved[w] = probe.regions[best].name
    return resolved


def load(input_dir: Path, source_dir: Path) -> ProbeSpec:
    """Read `<input_dir>/probe.json` and check it; raise Rejected listing every problem.

    One round reports the fields that are wrong, the rules that involve
    several fields, and the sources whose hash no longer matches the file in
    `source_dir`. The rules are checked on whatever part of the file can be
    read, so a wrong field does not hide a broken rule elsewhere. Only a
    file that is not JSON at all stops at that one problem.
    """
    document = read_json(input_dir / FILE_NAME)
    spec, problems = validate(ProbeSpec, document, FILE_NAME)
    stale: list[Problem] = []
    if isinstance(document, dict):
        problems += _rule_problems(document)
        stale = _source_problems(document.get("sources"), source_dir)
    if problems or stale:
        advice = [f"Fix {FILE_NAME} and call again."] if problems else []
        # The two copies of the source differing is usually a version mismatch
        # between machines, so no repair is suggested (UI 4.3).
        advice += [
            f"Do not edit the hashes in {FILE_NAME} or the source: find out why the source "
            "here is not the copy the line numbers were read from."
        ] * bool(stale)
        raise Rejected(problems + stale, next=" ".join(advice))
    return spec


def _is_plain_path(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts and name == str(path)


def _entries(value: Any) -> list[tuple[int, dict]]:
    """The entries of a list that are objects, with their positions. What the
    agent wrote may be anything; a part that cannot be read is left out here
    and reported by the format check."""
    if not isinstance(value, list):
        return []
    return [(i, item) for i, item in enumerate(value) if isinstance(item, dict)]


def _rule_problems(document: dict) -> list[Problem]:
    """The rules that involve more than one field, on what can be read of the file."""
    regions, ops = _entries(document.get("regions")), _entries(document.get("async"))
    problems = []
    if document.get("regions") in (None, []) and document.get("async") in (None, []):
        what = "nothing to probe: no regions and no async operations"
        problems.append(_problem(what, (), action=Action.FIX_INPUT))
    problems += _duplicate_problems(regions, ops)
    sources = document.get("sources")
    if not isinstance(sources, dict):
        return problems
    used = [(("regions", i, "file"), region.get("file")) for i, region in regions]
    if isinstance(document.get("entry"), dict):
        used.append((("entry", "file"), document["entry"].get("file")))
    for i, op in ops:
        if isinstance(op.get("issue"), dict):
            used.append((("async", i, "issue", "file"), op["issue"].get("file")))
        waits = _entries(op.get("wait"))
        used += [(("async", i, "wait", j, "file"), wait.get("file")) for j, wait in waits]
    for where, name in used:
        if isinstance(name, str) and name not in sources:
            what = f"{name} is used here but is not listed in sources"
            problems.append(_problem(what, where, action=Action.ADD_SOURCE, to={"file": name}))
    return problems


def _duplicate_problems(
    regions: list[tuple[int, dict]], ops: list[tuple[int, dict]]
) -> list[Problem]:
    """A region is identified by name + role, an async operation by name."""
    problems = []
    seen: set[tuple[Any, Any]] = set()
    for i, region in regions:
        key = (region.get("name"), region.get("role"))
        if isinstance(key[0], str) and key in seen:
            what = f"two regions are both named {key[0]!r} with role {key[1]!r}"
            problems.append(_problem(what, ("regions", i), action=Action.SET_ROLE))
        seen.add(key)
    names: set[Any] = set()
    for i, op in ops:
        name = op.get("name")
        if isinstance(name, str) and name in names:
            what = f"two async operations are both named {name!r}"
            problems.append(_problem(what, ("async", i, "name"), action=Action.FIX_INPUT))
        names.add(name)
    return problems


def source_problems(input_dir: Path, source_dir: Path) -> list[Problem]:
    """The declared sources that no longer match the files on disk, as facts.

    `load` raises on these, because a call cannot start on sources that are
    not what the line numbers were read from. `verify` needs the same
    comparison without raising: a source that changed since a seal was
    written is the ordinary case, not a refusal (UI 4.4).

    One comparison, called from both places. A second one here would be the
    copy that drifts, and the drift would decide whether a seal verifies.
    """
    document = read_json(input_dir / FILE_NAME)
    sources = document.get("sources") if isinstance(document, dict) else None
    return _source_problems(sources, source_dir)


def _source_problems(sources: Any, source_dir: Path) -> list[Problem]:
    """Compare each declared hash with the file on disk. Facts only."""
    problems = []
    for name, expected in sources.items() if isinstance(sources, dict) else ():
        if not (isinstance(expected, str) and re.match(_SHA256, expected) and _is_plain_path(name)):
            continue
        path = source_dir / name
        if not path.is_file():
            problems.append(_problem(f"source file {name} not found", ("sources", name)))
            continue
        actual = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            what = f"source file {name} differs from the hash in {FILE_NAME}"
            measured = {"file": name, "expected": expected, "actual": actual}
            problems.append(_problem(what, ("sources", name), measured=measured))
    return problems


def _problem(
    what: str,
    where: tuple[str | int, ...],
    *,
    action: Action = Action.NONE,
    measured: dict | None = None,
    to: dict | None = None,
) -> Problem:
    return Problem(
        check=Check.INPUT,
        what=what,
        measured=measured or {},
        where=f"{FILE_NAME}:{pointer(*where)}",
        action=action,
        to=to,
        who="agent",
    )
