"""The Ascend C frontend.

Responsible for: reading Ascend C kernel source with the same syntax-tree planner
as CUDA C++ (Ascend C is C++ with device attributes), and writing the instrumented
copy with the Ascend C recorder. Because the device runtime allocates the record
buffer at a real address rather than a fixed constant, the kernel entry must take
an explicitly designated pointer parameter (`wp_buf` / `wp_record_buf`, passed from
the host via `runonce.buffer_ptr()`), discovered and validated here before execution.
Not responsible for: the recorder itself (runtimes), building or running.
"""

import re
from dataclasses import asdict, replace
from pathlib import Path

from weaveprof.backends.runtimes import ascend_c as recorder
from weaveprof.engine.formats.feedback import Problem, Rejected
from weaveprof.engine.formats.vocab import Action, Check
from weaveprof.engine.frontends.base import InjectionPlan, RecorderConstants
from weaveprof.engine.frontends.cuda_cpp import CudaCpp, _escaped, _resolved, instrument

_WP_BUF_NAME = re.compile(r"^wp_(?:buf|buffer|records?|record_buf)(?:_\w+)?$")
_COMMENT = re.compile(r"/\*.*?\*/|//(?:\\(?:\r?\n)|[^\n])*", re.DOTALL)
_HOMOGENEOUS_KERNEL = re.compile(r"\bKERNEL_TYPE_(?:AIV|AIC)_ONLY\b")
_MIX_1_1_KERNEL = re.compile(r"\bKERNEL_TYPE_MIX_(?:AIC|AIV)_1_1\b")
_MIX_KERNEL = re.compile(r"\bKERNEL_TYPE_MIX_")


class AscendC(CudaCpp):
    name = "ascend_c"
    # Only its own suffix: claiming the C++ suffixes too would leave `for_sources`
    # with two frontends for every plain CUDA C++ source.
    suffixes = (".asc",)
    recorder = recorder
    accepts_unit_group_starts = True

    def write(
        self,
        plan: InjectionPlan,
        copy_dir: Path,
        constants: RecorderConstants,
        *,
        unit_group_starts: tuple[int, ...] = (),
    ) -> None:
        entry = next((s for s in plan.scopes if s.is_kernel_entry), None)
        header_defs: list[str] = []
        effective = constants
        if entry is not None:
            raw = plan.originals[entry.file]
            arg = _buffer_argument(raw, entry.function, entry.lines)
            header_defs.append(f"#define WP_BUF {arg}")
            lanes = _kernel_lanes(raw, constants.warps_per_cta, entry.lines)
            if lanes != constants.warps_per_cta:
                effective = replace(constants, warps_per_cta=lanes)
        if len(unit_group_starts) > 1 and unit_group_starts[1] > 0:
            header_defs.append(f"#define WP_AIV_BASE {unit_group_starts[1]}u")
        text = recorder.text(**asdict(effective))
        if header_defs:
            text = "\n".join(header_defs) + "\n" + text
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


def _entry_text(raw: bytes, entry_lines: tuple[int, int] | None) -> str:
    """Slice to the entry function lines (when known) and strip C/C++ comments."""
    lines = raw.decode("utf-8", "replace").splitlines()
    if entry_lines is not None:
        lo = max(0, entry_lines[0] - 1)
        hi = min(len(lines), entry_lines[1])
        text = "\n".join(lines[lo:hi])
    else:
        text = "\n".join(lines)
    return _COMMENT.sub(" ", text)


def _kernel_lanes(
    raw: bytes, requested_lanes: int, entry_lines: tuple[int, int] | None = None
) -> int:
    """Resolve lane count per block from explicit kernel task-type macros in the entry."""
    text = _entry_text(raw, entry_lines)
    if _MIX_1_1_KERNEL.search(text):
        return 2
    if _MIX_KERNEL.search(text):
        return max(requested_lanes, 1)
    if _HOMOGENEOUS_KERNEL.search(text):
        return 1
    return max(requested_lanes, 1)


def _buffer_argument(
    raw: bytes, kernel: str, entry_lines: tuple[int, int] | None = None
) -> str:
    """Validate and return the kernel entry's explicitly designated record-buffer pointer."""
    window = _entry_text(raw, entry_lines)
    pattern = r"\b" + re.escape(kernel) + r"\s*\(([^)]*)\)"
    match = re.search(pattern + r"\s*\{", window) or re.search(pattern, window)
    if match is None:
        raise _no_entry(kernel, "entry signature not found")
    params = match.group(1).strip()
    if not params:
        raise _no_entry(kernel, "kernel takes no parameters")
    first = params.split(",")[0].strip()
    if "*" not in first:
        raise _no_entry(kernel, f"first parameter {first!r} is not a pointer")
    identifiers = re.findall(r"[A-Za-z_]\w*", first)
    if not identifiers:
        raise _no_entry(kernel, f"first parameter {first!r} has no identifier")
    name = identifiers[-1]
    if not _WP_BUF_NAME.match(name):
        raise _no_entry(
            kernel,
            f"first parameter {name!r} is not an explicitly designated recorder buffer "
            "(expected a pointer named e.g. `wp_buf` / `wp_record_buf` passed from "
            "`runonce.buffer_ptr()`)",
        )
    return name


def _no_entry(kernel: str, detail: str) -> Rejected:
    return Rejected(
        [
            Problem(
                check=Check.INPUT,
                what=f"cannot bind record buffer for kernel {kernel!r}: {detail}",
                measured={"kernel": kernel, "detail": detail},
                where="probe.json:/kernel",
                action=Action.NONE,
                who="agent",
            )
        ],
        next=(
            "Give the kernel an explicitly designated pointer first parameter such as "
            "`__gm__ uint64_t *wp_buf` and pass `runonce.buffer_ptr()` from the host launcher."
        ),
    )
