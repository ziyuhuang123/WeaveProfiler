"""Forward legacy vendor imports while consumers move to the backend packages."""

import sys

from weaveprof import backends
from weaveprof.backends.amd import backend as amd
from weaveprof.backends.nvidia import backend as nvidia
from weaveprof.backends.ppu import backend as ppu

for name, backend in (("amd", amd), ("nvidia", nvidia), ("ppu", ppu)):
    setattr(backends, name, backend)
    sys.modules[f"{__name__}.{name}"] = backend
sys.modules[__name__ + ".base"] = backends.base
sys.modules[__name__] = backends
