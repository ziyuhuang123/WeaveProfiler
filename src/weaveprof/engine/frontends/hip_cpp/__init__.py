"""The HIP C++ frontend.

Responsible for: reading HIP C++ source with the same syntax-tree planner as
CUDA C++ (a .hip file is C++ with HIP attributes and builtins), checking each
location of probe.json against the rules of UI 2.4, and writing the
instrumented copy using the macros of the HIP C++ recorder.
Not responsible for: the recorder itself (recorders), building or running.
"""

from weaveprof.backends.runtimes import hip as recorder
from weaveprof.engine.frontends.cuda_cpp import CudaCpp


class HipCpp(CudaCpp):
    name = "hip_cpp"
    suffixes = (".hip",)
    recorder = recorder
