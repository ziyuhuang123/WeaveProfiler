"""Commented SASS probe header for offline `.sass` instrumentation diffs (L5 in-kernel layer)."""

_HEADER = (
    "// WeaveProfiler SASS offline probe plan header (plan / plan --diff).\n"
    "// Verified runtime profile sealing requires an auditable post-instrumentation binary."
)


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
