"""Capability: seal a passing artifact directory and verify a seal (Spec 6, UI 4.4).

Responsible for: writing seal.json for a call that passed, binding the
artifacts to the inputs, the source hashes and how the call was made
(hardware mode, tolerance); checking later that nothing changed.
Not responsible for: keeping anyone away from the key (hooks); the key's
path is spelled in formats/paths.py, which install reads too.

What a verified seal asserts, and what it does not
--------------------------------------------------
It asserts one thing: **the bytes have not changed since someone ran `seal`
on this directory.** It does not assert that a measurement ever produced
them. Two reasons, both of them in the design rather than in this code:
`seal` reads whether the call passed from the `summary.json` that sits in the
directory it is about to sign, so refusing a failed call stops "it ran and
did not pass" and not "it never ran"; and Spec 6 says plainly that on one
machine the key cannot be kept from the agent. So a person who can re-sign
can make anything consistent.

That is the line Spec 6 draws - "block the common detours and make forged
results fail verification, not build something unbreakable with nobody
watching" - and it is why `verify` reports "matches its seal" rather than
"verified".

Two halves, reported apart
--------------------------
The line between them is whether a file is inside the artifact directory.
The supplied half (the sources probe.json declares) lives outside it and
changes legitimately every time a person edits the kernel and runs again;
the produced half lives inside it and must not change at all. They are
reported apart because one is the ordinary case and the other is an
incident, and a single verdict would raise the same alarm for both.

The supplied half is not stored here: `input/probe.json` already carries
those hashes and is itself in the produced half, so it cannot change.

Two seams, and where each of them landed
----------------------------------------
Both were open while this module could only compare; neither was an
oversight, and while either was open `verify` could not return 0. They are
closed now, each in the one place that can answer it:

1. **What a passing call must have produced.** Checking only "is everything
   the seal lists still here and unchanged" lets a file and its own entry be
   removed together. The set of what *must* be there comes from
   `formats/artifacts.py`, which is already the only place that spells an
   artifact's name, and from the summary's own listing of what this call
   produced - and the summary is inside the sealed half, so it cannot be
   edited to match without the signature failing. No second list of names
   lives in the seal: two lists are two lists that drift (Spec 9).
2. **Where the signing key comes from.** One file per machine, spelled once
   in `formats/paths.py` and made by `ensure_key` here when sealing, because the
   machine that writes seals may run without `install` having been invoked (UI 7).
   `seal` knows only two facts about it - there is a usable key, or there is
   not - and with no key it writes nothing at all: a file called seal.json
   that proves nothing is worse than no file.

Which also means a seal does not verify on another machine: each machine has
its own key, and `verify` says so as NOT_CHECKED rather than as a bad
signature - accusing the artifacts of something this engine cannot know would
be the one answer worse than no answer.
"""

import hashlib
import hmac
import json
import os
import re
import secrets
from importlib import metadata
from pathlib import Path

import weaveprof
from weaveprof.engine.formats import artifacts, declared, paths
from weaveprof.engine.formats import probe as probe_format
from weaveprof.engine.formats import run as run_format
from weaveprof.engine.formats.feedback import Problem, Rejected, pointer, read_json, validate
from weaveprof.engine.formats.run import Tolerance
from weaveprof.engine.formats.seal import (
    Dependency,
    RuntimeManifestRef,
    SealFile,
    Status,
    VerifyResult,
)
from weaveprof.engine.formats.vocab import Action, Check, HardwareMode
from weaveprof.integrations.hosts.base import NAME

VERSION = 1  # the shape of seal.json this code writes and reads

NO_KEY = (
    "the signature was not checked - either the caller asked only for the two halves "
    "(`compare`), or this machine has no usable sealing key - so a good signature "
    "cannot be told from one that was never looked at"
)
NO_REQUIRED = (
    "what a passing call must produce was not checked on this call - `compare` answers "
    "the two halves and nothing else - so a file removed together with its own entry "
    "in the seal would not be noticed above"
)
NO_SOURCES = (
    "the source files were not checked: no source directory was given, which "
    "is not the same as their being unchanged"
)


# How `signature` is computed, recorded inside the signed part so that the algorithm
# cannot be swapped for a weaker one without the signature failing (formats.seal).
ALGORITHM = "hmac-sha256"

# The key a seal is signed with, in bytes. 32 from the system's random source:
# a keyed hash over the artifacts is what this engine can do with the standard
# library alone (UI 9: the seal is one of the three things stdlib covers), and
# adding a signature scheme would add a dependency to the one capability whose
# answer has to be checkable years later with whatever is installed then.
KEY_BYTES = 32

# What the key does and does not prove, said here because the word "signature"
# invites the stronger reading: the seal is a keyed hash, so it proves that the
# bytes have not changed since something holding THIS key sealed them. It does
# not prove who held it. Anyone who can read the file can also re-seal changed
# artifacts, which is why the hooks refuse writes to it and why Spec 5.3 says
# the isolation is only as good as the machine - on a machine where the agent
# can read the key, the seal is a check against accident, not against the agent.
KEY_IS_SYMMETRIC = (
    "the seal is a keyed hash: it shows the artifacts have not changed since "
    "they were sealed on this machine, not who sealed them"
)


def ensure_key(path: Path | None = None) -> Path | None:
    """The sealing key's file, made if it is not there yet; None if it cannot be.

    Here rather than in `install`, for two reasons. One is the layering: `seal`
    may not import an access module, so if only `install` could make the key,
    the capability that needs it could not. The other is that the machine
    writing seals may run without `weaveprof install` (UI 7) - a key only
    `install` could make would never exist there.

    Made with the file created exclusively and 0600 from the start, not written
    and then chmod'ed: between those two there is a moment when anyone on the
    machine can read it, and a secret that was briefly readable is readable.

    None rather than an exception when it cannot be made or read, because the
    caller's answer to that is not an error either: `seal` writes nothing at all,
    and `doctor` reports the fact. The reason is returned by `key_problem` so
    that each of them can say it in its own words.
    """
    where = path or paths.seal_key()
    try:
        where.parent.mkdir(parents=True, exist_ok=True)
        where.parent.chmod(0o700)
        if not where.exists():
            handle = os.open(where, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.write(handle, secrets.token_bytes(KEY_BYTES))
            finally:
                os.close(handle)
        elif not where.is_file() or where.is_symlink():
            return None  # something else is in its place; this does not replace it
        with where.open("rb") as check:
            if len(check.read(KEY_BYTES + 1)) != KEY_BYTES:
                return None  # a key of another length is not this engine's key
    except OSError:
        return None
    return where


def key_problem(path: Path | None = None) -> str | None:
    """Why the key is not usable, or None when it is.

    Said as one sentence rather than a code: every caller of this reports it to a
    person or an agent, and none of them can do anything different about which of
    the ways it failed.
    """
    where = path or paths.seal_key()
    if ensure_key(where) is not None:
        return None
    return (
        f"the sealing key at {where} could not be made or read, so nothing can be "
        "sealed on this machine until that is fixed"
    )


def seal(out_dir: Path, source_dir: Path) -> str | None:
    """Write seal.json into an artifact directory whose checks all passed.

    Returns the reason no seal was written, or None when one was. A reason
    rather than an exception, and never a seal written anyway: a call that
    passed still passed, and the one thing this must not do is leave a file
    called seal.json that no longer proves anything. The caller puts the reason
    where a person will read it; `pipeline` notes it in the summary it has
    already written.

    How the call was made is read from the summary and the input copy in
    `out_dir`, not passed in a second time. `source_dir` is used for one thing:
    the sources are checked against what the call recorded before anything is
    signed. A kernel edited while the call ran would otherwise get a seal
    vouching for sources that are not the ones that were measured.

    Nothing here raises. A file it has to read being absent or unreadable is a
    `Rejected` anywhere else in the engine, and everywhere else that is right: a step
    that cannot go on says so. This one runs after every check of a call that passed,
    so the same exception would make the seal the step that fails the call. [measured]
    against the pipeline's own stand-in for a call, which writes no summary: the
    `Rejected` from reading the input copy reached `profile`'s own handler, which wrote
    feedback.json over the artifacts and returned status 1 for a call that had passed.
    """
    key = ensure_key()
    if key is None:
        return key_problem()
    try:
        return _write(out_dir, source_dir, key)
    except Rejected as unreadable:
        return (
            f"a file this seal had to read is missing or cannot be read ({unreadable}), "
            "so there is nothing to bind the artifacts to; nothing was sealed"
        )


def _write(out_dir: Path, source_dir: Path, key: Path) -> str | None:
    """`seal` itself, once the key is in hand: see its docstring for every decision."""
    stale = probe_format.source_problems(out_dir / artifacts.INPUT, source_dir)
    if stale:
        named = ", ".join(sorted(one.where or "?" for one in stale))
        return (
            f"the sources changed while this call ran ({named}), so a seal would vouch "
            "for files that are not the ones it measured; nothing was sealed"
        )
    # The whole read is inside one handler: parsing the declared requirements can raise
    # the same broken-metadata errors as finding the distribution, and a raise here would
    # turn a call that passed into "the engine itself failed" over the seal alone.
    try:
        try:
            dist = metadata.distribution(NAME)
        except metadata.PackageNotFoundError:
            installed = _installed_off_pythonpath()
        else:
            installed = tuple(
                Dependency(name=one["name"], found=one["found"], tested=one["tested"])
                for one in declared.dependencies(dist)
                if one["found"] is not None
            )
            if not installed:
                return (
                    "what this engine declares could not be read at sealing time "
                    "(its installed metadata names no dependency version), so the seal "
                    "would not say which versions this call ran with; nothing was sealed"
                )
    except declared.UNREADABLE as broken:
        return (
            "what this engine declares could not be read at sealing time "
            f"({type(broken).__name__}: {broken}), so the seal would not say which "
            "versions this call ran with; nothing was sealed"
        )
    # How the call was made, from what the call itself wrote. Asked of the summary
    # rather than taken as an argument, so that the seal cannot say the call was made
    # one way while the summary beside it says another. A summary that does not carry
    # it is not a passing call's: say so and write nothing, rather than raise - this
    # runs at the end of a call that passed, and a crash here would turn that call
    # into "the engine itself failed" (UI 3.2's code 3) over the seal alone.
    summary = read_json(out_dir / artifacts.SUMMARY)
    mode = (summary.get("env", {}).get("hardware", {}) or {}).get("mode")
    if mode is None:
        return (
            f"{artifacts.SUMMARY} does not say how the call was made "
            "(env.hardware.mode), so a seal could not record it; nothing was sealed"
        )
    fields = {
        "version": VERSION,
        "algorithm": ALGORITHM,
        "files": _listing(out_dir),
        "engine": _engine_hash(),
        "python": declared.python_version(),
        "dependencies": installed,
        "hardware": HardwareMode(mode),
        "tolerance": _tolerance(out_dir),
        "runtime_manifests": _runtime_manifests(out_dir),
    }
    unsigned = SealFile(**fields, signature="")
    written = SealFile(**fields, signature=_signature(unsigned, key.read_bytes()))
    (out_dir / artifacts.SEAL).write_text(written.model_dump_json(by_alias=True), encoding="utf-8")
    return None


def _installed_off_pythonpath() -> tuple[Dependency, ...]:
    """The versions to record when the engine runs off PYTHONPATH with no `.dist-info`.

    Missing packaging metadata is not a reason to leave a passing call unsealed: the
    engine carries its own version, and the packages it imported are installed and know
    theirs. What a seal records is what ran, not how it was installed.
    """
    found = [Dependency(name=NAME, found=weaveprof.__version__, tested=False)]
    for package in declared.CORE_PACKAGES:
        try:
            found.append(Dependency(name=package, found=metadata.version(package), tested=False))
        except metadata.PackageNotFoundError:
            continue
    return tuple(found)


def _read_key(path: Path | None = None) -> bytes | None:
    """Read an existing sealing key without creating one; None if absent or unusable."""
    where = path or paths.seal_key()
    try:
        if where.is_symlink() or not where.is_file():
            return None
        with where.open("rb") as handle:
            raw = handle.read(KEY_BYTES + 1)
    except OSError:
        return None
    return raw if len(raw) == KEY_BYTES else None


def verify(out_dir: Path, source_dir: Path | None = None) -> VerifyResult:
    """Check that the artifacts still match their seal: the whole claim.

    Four answers, each apart: the two halves `compare` gives, the signature, and
    whether the seal lists everything a passing call must produce. A result is a pass
    only when none of them is NOT_CHECKED, which is what makes this the whole claim
    and `compare` a part of it.

    The signature reads NOT_CHECKED when this machine has no usable key - it is not a
    bad signature, and saying so would accuse the artifacts of something this engine
    cannot know. `verify` is strictly read-only and never creates a key file. Which
    also means a seal written on one machine does not verify on another: each machine
    has its own key.

    `source_dir` is optional in the library, so that a caller can ask about the
    produced half alone; the command line requires it, because a code 0 from the
    command means both halves were checked.
    """
    recorded = _read(out_dir)
    key_bytes = _read_key()
    signature = Status.NOT_CHECKED
    if key_bytes is not None:
        expected = _signature(recorded, key_bytes)
        same = hmac.compare_digest(expected, recorded.signature)
        signature = Status.OK if same else Status.DIFFERS
    required = _required(out_dir, recorded)
    return _halves(out_dir, source_dir, recorded, signature, required)


def compare(out_dir: Path, source_dir: Path | None = None) -> VerifyResult:
    """Compare an artifact directory and its sources with what a seal recorded.

    Half of what `verify` answers: both halves of the comparison, each reported
    apart, with no verdict on the whole. `verify` is this plus the signature and the
    required set, which is why this one never reports a pass overall - `signature`
    and `required` stay NOT_CHECKED, and a result with any NOT_CHECKED in it is not
    a pass. A caller asks for this when it wants the halves and nothing else.

    `source_dir` is where the sources probe.json names live. It is optional
    so that a caller can ask about the produced half alone; left out, the
    supplied half reads NOT_CHECKED and never "unchanged".
    """
    recorded = _read(out_dir)
    return _halves(out_dir, source_dir, recorded, Status.NOT_CHECKED, Status.NOT_CHECKED)


def _read(out_dir: Path) -> SealFile:
    """The seal in `out_dir`, or a refusal saying which of the three ways it is not there.

    The three are told apart because the answer a person needs differs: a directory
    that was never sealed is what every directory looks like before it passes, a seal
    that cannot be read is a damaged file, and a seal of another version is one this
    engine cannot speak about either way.
    """
    where = out_dir / artifacts.SEAL
    if not where.is_file():
        # Not an error of the engine's: a directory that was never sealed is what every
        # directory looks like before it passes. Reporting it as the engine failing
        # would make the ordinary case read as a fault (UI 3.2's code 3).
        raise Rejected(
            [
                _problem(
                    f"{out_dir} holds no {artifacts.SEAL}, so nothing here has been sealed",
                    (),
                )
            ],
            "Run the call again; a seal is written only when every check passes.",
        )
    recorded, problems = validate(SealFile, read_json(where), artifacts.SEAL)
    if recorded is None:
        # Told apart from "never sealed" on purpose: a seal that cannot be read is not
        # the absence of one, and reading it as absence would hide a damaged file.
        raise Rejected(problems, f"Read {artifacts.SEAL} and fix it, or run the call again.")
    if recorded.version != VERSION:
        # Not "it does not match": this engine cannot say either way, and
        # "does not match" would read as a finding about the artifacts.
        raise Rejected(
            [
                _problem(
                    f"{artifacts.SEAL} says version {recorded.version} and this engine "
                    f"writes {VERSION}, so it cannot say whether the artifacts match it",
                    ("version",),
                )
            ],
            "Use the engine that wrote this seal, or run the call again with this one.",
        )
    return recorded


def _halves(
    out_dir: Path,
    source_dir: Path | None,
    recorded: SealFile,
    signature: Status,
    required: Status,
) -> VerifyResult:
    """The two halves of the comparison, with whatever the caller could say about the
    other two checks. One place, so that `compare` and `verify` cannot drift into two
    answers about the same directory - they differ only in how much they checked."""
    changed, missing = _produced(out_dir, recorded.files)
    unexpected = _unexpected(out_dir, recorded.files)
    produced = Status.OK if not (changed or missing or unexpected) else Status.DIFFERS

    supplied, stale = Status.NOT_CHECKED, ()
    if source_dir is not None:
        problems = probe_format.source_problems(out_dir / artifacts.INPUT, source_dir)
        stale = tuple(one.where for one in problems if one.where)
        supplied = Status.OK if not problems else Status.DIFFERS

    summary_sha256 = (
        recorded.files.get(artifacts.SUMMARY)
        if signature is Status.OK and produced is Status.OK and required is Status.OK
        else None
    )
    return VerifyResult(
        produced=produced,
        supplied=supplied,
        signature=signature,
        required=required,
        changed=changed,
        missing=missing,
        unexpected=unexpected,
        stale=stale,
        why=_why(produced, supplied, signature, required),
        summary_sha256=summary_sha256,
    )


def _listing(out_dir: Path) -> dict[str, str]:
    """Every file in the directory but the seal, by path relative to it, with its hash.

    A seal cannot hash itself. Symlinks are not hashed: `_produced` treats a symlink
    in place of a file as missing, so hashing one here would write a seal that can
    never verify - and whatever a symlink points at is not a file this call produced.
    It lands in `unexpected` at verify time instead, which is what it is.
    """
    return {
        path.relative_to(out_dir).as_posix(): _hash(path)
        for path in sorted(out_dir.rglob("*"))
        if path.is_file()
        and not path.is_symlink()
        and path.relative_to(out_dir).as_posix() != artifacts.SEAL
    }


_ENGINE_SUFFIXES = frozenset({".py", ".cuh", ".cu", ".hpp", ".c", ".cpp", ".json"})


def _engine_hash(root: Path | None = None) -> str:
    """One hash over the engine's own assets: every .py, .cuh, .cu, .hpp, .c, .cpp and .json
    under the package, by sorted relative path.

    The path goes into the hash with the bytes, so moving code or calibration data
    between files changes it even when every byte is still somewhere. Compiled caches
    are left out: they are derived from these files and are not what anyone would check.
    """
    base = root or Path(weaveprof.__file__).resolve().parent
    digest = hashlib.sha256()
    assets = sorted(
        (
            path
            for path in base.rglob("*")
            if path.is_file()
            and not path.is_symlink()
            and "__pycache__" not in path.parts
            and path.suffix in _ENGINE_SUFFIXES
        ),
        key=lambda path: path.relative_to(base).as_posix(),
    )
    for path in assets:
        digest.update(path.relative_to(base).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return "sha256:" + digest.hexdigest()


def _tolerance(out_dir: Path) -> Tolerance | None:
    """What the call allowed outputs to differ by, from the input copy it used.

    Null when the call demanded bitwise equality, which is what no tolerance in
    run.json means. Read from the copy inside the artifacts rather than from the
    caller, because the copy is what the call actually ran with.
    """
    raw = read_json(out_dir / artifacts.INPUT / run_format.FILE_NAME)
    given = raw.get("tolerance") if isinstance(raw, dict) else None
    return Tolerance(**given) if given else None


_REQUIRED_RUNTIME_RUNS = frozenset({"run2-count", "run3-inst", "run4-inst", "run6-record"})


_ID_KEYS = ("plan_digest", "func_digest", "tool_so_sha256", "sm")


def _valid_identity(fields: object) -> bool:
    return (isinstance(fields, dict)
            and all(isinstance(fields.get(k), str) and bool(fields[k]) for k in _ID_KEYS[:3])
            and isinstance(fields.get("sm"), int) and not isinstance(fields["sm"], bool)
            and fields["sm"] > 0)


def _validate_runtime(
    out_dir: Path, summary: dict, refs: list[RuntimeManifestRef], recorded: dict[str, str]
) -> None:
    """The one four-run independence contract shared by seal writing and verification."""
    is_runtime = bool(summary.get("runtime_injection")) or "runtime_evidence" in summary
    want_id = (summary.get("runtime_evidence") or {}).get("identity") or {}
    problems: list[Problem] = []

    def bad(what: str) -> None:
        problems.append(_problem(what, ("runtime_manifests",)))

    if is_runtime and not refs:
        bad("a runtime-injected call has no runtime manifests")
    if is_runtime and not _valid_identity(want_id):
        bad("the sealed runtime identity is incomplete, empty or wrongly typed")
    if is_runtime:
        pairs = [(r.run, r.gpu_uuid) for r in refs]
        if len(set(pairs)) != len(pairs):
            bad("a runtime run names the same device more than once")
        if len({r.name for r in refs}) != len(refs):
            bad("runtime runs reuse one manifest file")
    run_ids: dict[str, str] = {}
    prefixes: set[str] = set()
    wanted = tuple(want_id.get(k) for k in _ID_KEYS)
    for ref in refs:
        fname = Path(ref.name).name
        if (Path(ref.name).parent != Path("runtime_manifests")
                or ref.name != f"runtime_manifests/{fname}"):
            bad(f"runtime evidence {ref.name} is not at its canonical path")
            continue
        path = out_dir / ref.name
        if path.is_symlink() or not path.is_file() or _hash(path) != ref.sha256:
            bad(f"runtime evidence {ref.name} is not kept with its verified hash")
            continue
        if is_runtime and recorded.get(ref.name) != ref.sha256:
            bad(f"runtime evidence {ref.name} is absent from the signed file listing")
        if not is_runtime:
            continue
        fields = read_json(path)
        token = fields.get("launch_token") if isinstance(fields, dict) else None
        run_id = fields.get("run_id") if isinstance(fields, dict) else None
        identity = tuple(fields.get(k) for k in _ID_KEYS) if isinstance(fields, dict) else ()
        if (not _valid_identity(fields) or fields.get("pid") != ref.pid
                or fields.get("gpu_uuid") != ref.gpu_uuid
                or fields.get("launch_committed") is not True
                or not isinstance(token, int) or isinstance(token, bool) or token <= 0
                or identity != wanted):
            bad(f"runtime evidence {ref.name} does not match its sealed identity")
        start, suffix = f"{ref.run}.", f".{run_id}.{ref.pid}.{ref.gpu_uuid}.json"
        if not isinstance(run_id, str) or re.fullmatch(r"[0-9a-f]{16}", run_id) is None:
            bad(f"runtime evidence {ref.name} has no strict run id")
        elif not fname.startswith(start) or not fname.endswith(suffix):
            bad(f"runtime evidence {ref.name} does not match its canonical filename")
        else:
            prefix = fname[len(start):len(fname) - len(suffix)]
            if not prefix or "/" in prefix or "\\" in prefix:
                bad(f"runtime evidence {ref.name} has no single filename prefix")
            else:
                prefixes.add(prefix)
            if run_ids.setdefault(ref.run, run_id) != run_id:
                bad(f"runtime run {ref.run} mixes distinct run ids")
    if is_runtime:
        if len(prefixes) > 1:
            bad("runtime manifests do not share one filename prefix")
        if {r.run for r in refs} != _REQUIRED_RUNTIME_RUNS:
            bad("a runtime-injected call must keep manifests for runs 2, 3, 4 and 6")
        devices = [{r.gpu_uuid for r in refs if r.run == run}
                   for run in _REQUIRED_RUNTIME_RUNS]
        if not devices[0] or any(s != devices[0] for s in devices[1:]):
            bad("the four runtime runs do not cover one identical non-empty device set")
        if len(set(run_ids.values())) != 4:
            bad("the four runtime runs do not have four distinct run ids")
    if problems:
        raise Rejected(problems, "Read the summary's runtime evidence, or run the call again.")


def _runtime_manifests(
    out_dir: Path, recorded: dict[str, str] | None = None
) -> tuple[RuntimeManifestRef, ...]:
    summary = read_json(out_dir / artifacts.SUMMARY)
    raw = summary.get("runtime_manifests") or ()
    refs: list[RuntimeManifestRef] = []
    problems: list[Problem] = []
    for one in raw:
        ref, invalid = validate(RuntimeManifestRef, one, artifacts.SUMMARY)
        if ref is None:
            problems.extend(invalid)
        else:
            refs.append(ref)
    if problems:
        raise Rejected(problems, "Read the summary's runtime evidence, or run the call again.")
    files = recorded if recorded is not None else _listing(out_dir)
    _validate_runtime(out_dir, summary, refs, files)
    return tuple(refs)


def _signature(recorded: SealFile, key: bytes) -> str:
    """A keyed hash over every field of the seal but this one.

    The canonical form is the model's own JSON with sorted keys: one function at
    writing and at checking, so the two cannot disagree about what was signed. The
    algorithm is inside the signed part, so it cannot be swapped for a weaker one
    without the signature failing.
    """
    fields = recorded.model_dump(mode="json", by_alias=True)
    fields.pop("signature")
    body = json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return f"{ALGORITHM}:" + hmac.new(key, body.encode(), hashlib.sha256).hexdigest()


def _required(out_dir: Path, recorded: SealFile) -> Status:
    """Whether the seal lists everything a passing call must have produced.

    Two things, and the second is the one the first cannot see. A passing call always
    writes the names in `artifacts.REQUIRED_ON_PASS`, so a seal missing one of those
    was written over a directory that is not a passing call's. And everything the
    summary says this call produced has to be listed too: the summary is itself in the
    sealed half and cannot change, so a file deleted together with its own line in the
    seal is still named there - which is the hole this check exists for.
    """
    listed = set(recorded.files)
    if not set(artifacts.REQUIRED_ON_PASS) <= listed:
        return Status.DIFFERS
    summary = read_json(out_dir / artifacts.SUMMARY)
    try:
        refs = _runtime_manifests(out_dir, recorded.files)
    except Rejected:
        return Status.DIFFERS
    is_runtime = bool(summary.get("runtime_injection")) or "runtime_evidence" in summary
    if is_runtime:
        if (not recorded.runtime_manifests
                or {r.run for r in recorded.runtime_manifests} != _REQUIRED_RUNTIME_RUNS):
            return Status.DIFFERS
        def key(ref) -> tuple:
            return ref.run, ref.name, ref.sha256, ref.pid, ref.gpu_uuid

        if sorted(map(key, recorded.runtime_manifests)) != sorted(map(key, refs)):
            return Status.DIFFERS
        if any(recorded.files.get(r.name) != r.sha256 for r in recorded.runtime_manifests):
            return Status.DIFFERS
    produced = summary.get("files", {})
    named = {
        name
        for name, size in produced.items()
        if isinstance(size, int) and name != artifacts.SEAL
    }
    named |= {one.name for one in recorded.runtime_manifests}
    return Status.OK if named <= listed else Status.DIFFERS


def _problem(what: str, where: tuple[str | int, ...]) -> Problem:
    """One fact about a seal this engine will not make a claim about.

    `who` is the person every time: an agent cannot fix a seal by changing its
    input files, and running again would write over what is there to look at.
    """
    return Problem(
        check=Check.INPUT,
        what=what,
        where=f"{artifacts.SEAL}:{pointer(*where)}" if where else artifacts.SEAL,
        action=Action.NONE,
        who="user",
    )


def _produced(out_dir: Path, recorded: dict[str, str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Which of the files the seal lists differ now, and which are gone."""
    changed, missing = [], []
    for name, expected in sorted(recorded.items()):
        path = out_dir / name
        if not path.is_file() or path.is_symlink():
            missing.append(name)  # a symlink in place of a file is not that file
        elif _hash(path) != expected:
            changed.append(name)
    return tuple(changed), tuple(missing)


def _unexpected(out_dir: Path, recorded: dict[str, str]) -> tuple[str, ...]:
    """Files in the directory that the seal does not list.

    Checked in both directions on purpose: "nothing the seal lists changed"
    says nothing about a file that was added, and adding one is not a change
    to any file (design note, section 3).
    """
    here = {
        p.relative_to(out_dir).as_posix()
        for p in out_dir.rglob("*")
        # A symlink counts whatever it points at. One pointing at a directory is
        # neither a file nor walked into by rglob, so without this both it and
        # everything under it would be invisible here - a one-way hole in a check
        # whose whole purpose is to look both ways.
        if (p.is_file() or p.is_symlink()) and p.relative_to(out_dir).as_posix() != artifacts.SEAL
    }
    return tuple(sorted(here - set(recorded)))


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _why(produced: Status, supplied: Status, signature: Status, required: Status) -> str | None:
    """What a person should know, most serious first.

    Every check that was not made is named, not only the ones that failed: a reader
    who sees "the files match" and nothing else would take that for the whole answer.
    `verify` leaves none of them unmade, so these sentences are what `compare`'s
    callers read - and what any later check added here starts out saying.
    """
    said = []
    if produced is Status.DIFFERS:
        said.append(
            "the artifact directory is not what the seal says it was. If some file is "
            "missing entirely, this is most likely a copy brought back from the machine "
            "that ran the call rather than the artifact directory itself, which keeps the "
            "records and the trace where they were written: verify it on that machine"
        )
    if supplied is Status.DIFFERS:
        said.append(
            "the source files have changed since this seal was written, so it no longer "
            "vouches for them; run again to get a seal for the sources as they are now"
        )
    if supplied is Status.NOT_CHECKED:
        said.append(NO_SOURCES)
    if required is Status.DIFFERS:
        said.append(
            "the seal does not list everything a passing call produces, so a file "
            "removed together with its own line in the seal would not show up above"
        )
    if required is Status.NOT_CHECKED:
        said.append(NO_REQUIRED)
    if signature is Status.DIFFERS:
        said.append(
            "the seal's own signature does not match it, so the seal itself was "
            "changed after it was written and nothing in it can be relied on"
        )
    if signature is Status.NOT_CHECKED:
        said.append(NO_KEY)
    # None, not an empty string: everything was checked and everything matched, and a
    # reader who sees a sentence will look for what is wrong with it.
    return "; ".join(said) or None
