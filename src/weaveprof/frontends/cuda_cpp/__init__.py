"""The CUDA C++ frontend.

Responsible for: reading CUDA C++ source with a syntax tree, checking each
location of probe.json against the rules of UI 2.4, and writing the
instrumented copy using the macros of the CUDA C++ recorder.
Not responsible for: the recorder itself (recorders), building or running.

    tree        the syntax tree of one file, and how lines map onto it
    local       where probes go, as far as one function can tell
    scope       what probes need between functions: scope objects and call sites
    instrument  the text of the instrumented files
"""

from dataclasses import asdict
from pathlib import Path

from weaveprof.formats.feedback import Problem, Rejected
from weaveprof.formats.probe import ProbeSpec
from weaveprof.formats.vocab import Action, Check
from weaveprof.frontends.base import InjectionPlan, RecorderConstants
from weaveprof.frontends.cuda_cpp import instrument, local, scope
from weaveprof.frontends.cuda_cpp.tree import parse_files
from weaveprof.recorders import cuda_cpp as recorder


class CudaCpp:
    name = "cuda_cpp"
    # Any C or C++ source or header: kernels pull in headers of every spelling.
    suffixes = (".cu", ".cuh", ".c", ".cc", ".cpp", ".cxx")
    suffixes += (".h", ".hh", ".hpp", ".hxx", ".inl", ".ipp", ".tpp")

    def plan(self, probe: ProbeSpec, source_dir: Path) -> InjectionPlan:
        sources = parse_files(probe.sources, source_dir)
        sites = local.place(probe, sources)
        scopes = scope.scopes(probe, sources, sites)
        touched = sorted({site.file for site in sites} | {site.file for site in scopes})
        originals = {name: sources[name].raw for name in touched}
        return InjectionPlan(self.name, sites, scopes, originals)

    def write(self, plan: InjectionPlan, copy_dir: Path, constants: RecorderConstants) -> None:
        """Each file the plan touches, with the recorder for these constants at its top.

        Raises Rejected when a touched file resolves outside `copy_dir`: a symlink,
        in it or in a directory above it, could otherwise carry this write to a file
        this run never made a copy of (N3). Checked again here, not only where the
        copy was made (runner.make_copy): this is the call that actually writes, and
        it must not depend on being called after that check.
        """
        text = recorder.text(**asdict(constants))
        base = copy_dir.resolve()
        for name, data in instrument.files(plan, text).items():
            path = copy_dir / name
            target = _resolved(path)
            if target is None or not target.is_relative_to(base):
                raise _escaped(name, target)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def pasted_header(self) -> str:
        """The recorder, after its constants."""
        return recorder.header()

    def run_env(self, constants: RecorderConstants) -> dict[str, str]:
        """Nothing: the recorder is compiled into the copy."""
        return {}

    def find_binaries(
        self,
        copy_dir: Path,
        home_dir: Path,
        kernel: str,
        binary: str | None = None,
    ) -> list[Path]:
        """Files the build or the run wrote that hold compiled code and name the kernel:
        in the copy, and in its HOME, where compilers that run inside the program keep
        what they build. When `binary` is specified (from `run.json:/binary`), resolve
        that explicit relative or absolute path first instead of scanning. A link is not
        followed during auto-discovery: it points at something this run did not build."""
        if binary is not None:
            return [_resolve_explicit_binary(copy_dir, home_dir, binary)]
        name = kernel.encode()
        found = []
        for root in (copy_dir, home_dir):
            for path in sorted(root.rglob("*")) if root.is_dir() else ():
                if path.is_file() and not path.is_symlink() and _holds(path, name):
                    found.append(path)
        return found


def _resolve_explicit_binary(copy_dir: Path, home_dir: Path, binary: str) -> Path:
    """Resolve `run.json:/binary` against `copy_dir` / `home_dir` or as an absolute path."""
    cleaned = binary.strip()
    if not cleaned:
        raise Rejected(
            [
                Problem(
                    check=Check.INPUT,
                    what="run.json:/binary must be a non-empty path to a compiled binary",
                    measured={"binary": binary},
                    where="run.json:/binary",
                    action=Action.FIX_INPUT,
                    who="agent",
                )
            ],
            "Set run.json:/binary to an existing compiled binary path or remove the field.",
        )
    raw = Path(cleaned)
    candidates = [raw] if raw.is_absolute() else [copy_dir / raw, home_dir / raw]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    checked = [str(c) for c in candidates]
    raise Rejected(
        [
            Problem(
                check=Check.INPUT,
                what=(
                    f"configured binary {cleaned!r} was not found "
                    f"(checked {', '.join(checked)})"
                ),
                measured={"binary": cleaned, "checked": checked},
                where="run.json:/binary",
                action=Action.FIX_INPUT,
                who="agent",
            )
        ],
        "Fix run.json:/binary to point to the compiled binary produced by build (relative to "
        "the copy or HOME, or an absolute path), or remove run.json:/binary to auto-discover.",
    )


def _resolved(path: Path) -> Path | None:
    """`path` with every symlink on the way to it resolved, or None when that
    cannot be done (a symlink loop): nothing then shows where it really lands."""
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return None


def _escaped(name: str, target: Path | None) -> Rejected:
    """`name`, one of the plan's touched files, is a symlink (or sits below one)
    whose target resolves outside the copy (UI 4.3). `who` is the user: the agent
    cannot fix where a link in the source tree points by changing probe.json."""
    shown = str(target) if target is not None else "a symlink loop; cannot be resolved"
    problem = Problem(
        check=Check.INPUT,
        what=f"{name} is a symlink whose target resolves outside the copy",
        measured={"target": shown},
        where=name,
        action=Action.NONE,
        who="user",
    )
    return Rejected([problem], next="Point this link somewhere inside the source directory.")


# An ELF file (object, library, executable, cubin) or a fat binary on its own.
_COMPILED = (b"\x7fELF", b"\x50\xed\x55\xba")
_CHUNK = 16 << 20


def _holds(path: Path, name: bytes) -> bool:
    with path.open("rb") as f:
        if f.read(4) not in _COMPILED:
            return False
        f.seek(0)
        tail = b""
        while chunk := f.read(_CHUNK):
            if name in tail + chunk:
                return True
            tail = chunk[-len(name) :]
    return False
