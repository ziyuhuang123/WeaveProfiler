"""Frontends: the ways of writing kernels the engine understands (Spec 9).

Responsible for: the list of frontends and choosing one for a set of source
files. Adding a frontend is adding a module and one entry to FRONTENDS.
Not responsible for: what a frontend does (base, and each frontend module).
"""

from collections.abc import Iterable
from pathlib import PurePosixPath

from weaveprof.engine.formats.feedback import Problem, Rejected
from weaveprof.engine.formats.vocab import Action, Check
from weaveprof.engine.frontends.ascend_c import AscendC
from weaveprof.engine.frontends.base import Frontend
from weaveprof.engine.frontends.cuda_cpp import CudaCpp
from weaveprof.engine.frontends.hip_cpp import HipCpp
from weaveprof.engine.frontends.sass_binary import SassBinary

FRONTENDS: tuple[Frontend, ...] = (CudaCpp(), HipCpp(), AscendC(), SassBinary())


def get(name: str) -> Frontend:
    """The frontend with this name."""
    return {frontend.name: frontend for frontend in FRONTENDS}[name]


def for_sources(files: Iterable[str]) -> Frontend:
    """The one frontend that reads every one of these files; Rejected if there is none."""
    suffixes = {PurePosixPath(name).suffix for name in files}
    matches = [frontend for frontend in FRONTENDS if suffixes <= set(frontend.suffixes)]
    if len(matches) == 1:
        return matches[0]
    problem = Problem(
        check=Check.INPUT,
        what="no single supported kernel language covers these source files",
        measured={
            "suffixes": sorted(suffixes),
            "supported": {frontend.name: list(frontend.suffixes) for frontend in FRONTENDS},
        },
        where="probe.json:/sources",
        action=Action.NONE,
        who="user",
    )
    raise Rejected([problem], next="Ask the user: this kernel language is not supported.")
