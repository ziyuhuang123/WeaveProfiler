"""The shape of seal.json, and of what `verify` reports about one (UI 4.4).

Responsible for: the fields a seal carries, and the three states each half of
a check can be in.
Not responsible for: writing or checking one (the seal capability).

Two halves, and the line between them is whether a file is inside the
artifact directory (design note on sealing, section 1):

  the supplied half   the source files probe.json declares, which live
                      outside the artifact directory and change legitimately
                      whenever a person edits the kernel and runs again
  the produced half   everything inside the artifact directory, which must
                      not change at all

The supplied half's hashes are NOT stored here. They are already in
`input/probe.json`, which is itself in the produced half and so cannot
change: storing them again would be a second copy of the same fact (Spec 9).
"""

from pydantic import Field, computed_field

from weaveprof.engine.formats._base import Strict
from weaveprof.engine.formats.probe import Sha256
from weaveprof.engine.formats.run import Tolerance
from weaveprof.engine.formats.vocab import ExitCode, HardwareMode, StrEnum


class Status(StrEnum):
    """What came of one check.

    `NOT_CHECKED` exists because a check that was not made must not read like
    a check that passed. Every caller that reports a pass has to say which of
    the two it means, and no result can be read as a pass while any part of
    it is NOT_CHECKED.
    """

    OK = "ok"
    DIFFERS = "differs"
    NOT_CHECKED = "not_checked"


class Dependency(Strict):
    """One dependency as it was when the call ran.

    `tested` is whether that version is one the engine was tried with. It is
    recorded, not judged: a version outside the tried set does not mean the
    numbers are wrong, and we cannot tell that it does not. The one case we
    have measured went the other way, so this field records what we could not
    decide rather than suggesting it was fine.
    """

    name: str
    found: str  # the version actually installed; a seal is only written when it was
    tested: bool


class RuntimeManifestRef(Strict):
    """One run's verified post-instrumentation evidence, named and hashed by the seal."""

    run: str  # the run that produced it, e.g. "run6-record"
    name: str  # path relative to the artifact directory
    sha256: Sha256  # of the exact bytes the loader verified, before they were copied
    pid: int
    gpu_uuid: str


class SealFile(Strict):
    """seal.json: what a passing call bound to its artifacts.

    `files` is every file in the artifact directory except this one, by path
    relative to that directory, with its hash. A seal cannot hash itself.
    """

    version: int  # this shape; `verify` refuses a version it does not know
    algorithm: str  # how `signature` was computed; inside the signed part on purpose
    signature: str  # over every other field, so the algorithm cannot be swapped
    files: dict[str, Sha256]
    engine: Sha256  # the engine's own code, hashed from its files
    python: str
    dependencies: tuple[Dependency, ...]
    hardware: HardwareMode
    tolerance: Tolerance | None  # null when the call demanded bitwise equality
    # Empty for build-time probes: no runtime evidence to bind, not a claim any was checked.
    runtime_manifests: tuple[RuntimeManifestRef, ...] = ()


class VerifyResult(Strict):
    """Whether the artifacts still match their seal, each half reported apart.

    The halves are reported apart rather than reduced to one verdict, and
    that is the point rather than a convenience: the supplied half differing
    is the ordinary case - it is what happens every time a person edits the
    kernel and runs again - while the produced half differing means the
    evidence itself was altered. One combined "did not verify" would raise
    the same alarm for both, and an alarm that fires daily stops being read.

    `code` is never 0 while any field here is NOT_CHECKED (design note,
    section 6.1): a check nobody made cannot be reported as one that passed.
    """

    produced: Status  # the files inside the artifact directory
    supplied: Status  # the source files probe.json declares
    signature: Status
    required: Status  # whether everything a passing call must produce is listed
    changed: tuple[str, ...]  # produced half: listed, present, and not what it was
    missing: tuple[str, ...]  # produced half: listed in the seal, not found now
    unexpected: tuple[str, ...]  # produced half: in the directory, not in the seal
    stale: tuple[str, ...]  # supplied half: where each differing source is named
    why: str | None  # what a person should know; None when everything is OK
    # Authenticated summary digest from the SealFile verified by `seal.verify()`,
    # populated only when produced, signature, and required are all Status.OK.
    summary_sha256: str | None = Field(default=None, exclude=True)

    @computed_field  # in the JSON: an agent reads this object, and the code is the verdict
    @property
    def code(self) -> ExitCode:
        """The exit status this result means.

        Here rather than in the command that prints it, so that the rule and the three
        states it reads sit in one file: a second copy of this mapping in an access
        module is the copy that would drift from the type.

        The produced half differing is 2 and the person's move - an agent cannot fix
        "the evidence was altered" by changing its input files, and calling again would
        write over the very thing someone needs to look at. The supplied half differing
        is 1: that is the ordinary case, it is what this tool exists to notice, and
        calling again is exactly what the agent itself can do about it. A seal whose own
        signature does not match it, or that does not list everything a passing call
        produces, is 2 for the same reason as the produced half - what is wrong is the
        evidence, not the input.

        Never 0 while any field is NOT_CHECKED: a check nobody made must not read like
        one that passed. Unchecked is 2 as well, because what is missing is a key or an
        argument the caller did not give, and no change to an input file supplies either.
        """
        if Status.DIFFERS in (self.produced, self.signature, self.required):
            return ExitCode.STOP
        if Status.NOT_CHECKED in (self.produced, self.supplied, self.signature, self.required):
            return ExitCode.STOP
        if self.supplied is Status.DIFFERS:
            return ExitCode.AGENT_CAN_FIX
        return ExitCode.PASS
