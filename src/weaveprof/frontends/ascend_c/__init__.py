"""The Ascend C frontend.

Responsible for: reading Ascend C kernel source with the same syntax-tree planner
as CUDA C++ (Ascend C is C++ with device attributes), and writing the instrumented
copy with the Ascend C recorder. The record buffer is the kernel's first argument;
its name is discovered here and handed to the recorder as WP_BUF, because the
device runtime allocates the buffer at a real address rather than a fixed one.
Not responsible for: the recorder itself (recorders), building or running.
"""

import re
from dataclasses import asdict
from pathlib import Path

from weaveprof.formats.feedback import Problem, Rejected
from weaveprof.formats.vocab import Action, Check
from weaveprof.frontends.base import InjectionPlan, RecorderConstants
from weaveprof.frontends.cuda_cpp import CudaCpp, _escaped, _resolved, instrument
from weaveprof.recorders import ascend_c as recorder


class AscendC(CudaCpp):
    name = "ascend_c"
    # Only its own suffix: claiming the C++ suffixes too would leave `for_sources`
    # with two frontends for every plain CUDA C++ source.
    suffixes = (".asc",)

    def write(self, plan: InjectionPlan, copy_dir: Path, constants: RecorderConstants) -> None:
        text = recorder.text(**asdict(constants))
        entry = next((s for s in plan.scopes if s.is_kernel_entry), None)
        if entry is not None:
            arg = _buffer_argument(plan.originals[entry.file], entry.function)
            text = f"#define WP_BUF {arg}\n" + text
        base = copy_dir.resolve()
        for name, data in instrument.files(plan, text).items():
            path = copy_dir / name
            target = _resolved(path)
            if target is None or not target.is_relative_to(base):
                raise _escaped(name, target)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def pasted_header(self) -> str:
        return recorder.header()


def _buffer_argument(raw: bytes, kernel: str) -> str:
    """The name of the kernel entry's first parameter: the record-buffer argument."""
    text = raw.decode("utf-8", "replace")
    pattern = r"\b" + re.escape(kernel) + r"\s*\(([^)]*)\)"
    match = re.search(pattern + r"\s*\{", text) or re.search(pattern, text)
    if match is None:
        raise _no_entry(kernel)
    identifiers = re.findall(r"[A-Za-z_]\w*", match.group(1).split(",")[0])
    if not identifiers:
        raise _no_entry(kernel)
    return identifiers[-1]


def _no_entry(kernel: str) -> Rejected:
    return Rejected(
        [Problem(
            check=Check.INPUT,
            what=f"cannot find the record-buffer argument of kernel {kernel!r}",
            measured={"kernel": kernel},
            where="probe.json:/kernel",
            action=Action.NONE,
            who="agent",
        )],
        next="Give the kernel a first parameter that receives the record buffer pointer.",
    )
