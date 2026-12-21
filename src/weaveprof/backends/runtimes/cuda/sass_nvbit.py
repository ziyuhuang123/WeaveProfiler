"""The NVBit SASS runtime recorder asset (L5 in-kernel layer).

Responsible for: the recorder source the runtime builder compiles, and the commented
banner the offline `.sass` diff shows. Not responsible for: building it (the frontend's
runtime helper) or for what the records mean (formats.records, decode).
"""

from importlib import resources

TOOL = "wp_nvbit_tool.cu"
_HEADER = (
    "// WeaveProfiler SASS offline probe plan header (plan / plan --diff).\n"
    "// Runtime injection compiles wp_nvbit_tool.cu against the NVBit core library."
)


def source() -> str:
    """The recorder itself: one CUDA translation unit, device half and host half."""
    return resources.files(__package__).joinpath(TOOL).read_text(encoding="utf-8")


def banner(
    *, counting: bool, n_segments: int, launch: int, segment_log2: int, warps_per_cta: int
) -> str:
    defs = [f"// #define WP_NSEGMENTS {n_segments}u", f"// #define WP_LAUNCH {launch}u"]
    if counting:
        defs.append("// #define WP_COUNT_ONLY 1")
    else:
        defs.append(f"// #define WP_SEGMENT_LOG2 {segment_log2}")
        defs.append(f"// #define WP_WARPS_PER_CTA {warps_per_cta}u")
    return "\n".join(defs) + "\n" + commented_header()


def header() -> str:
    return _HEADER


def commented_header() -> str:
    return _HEADER + "\n"
