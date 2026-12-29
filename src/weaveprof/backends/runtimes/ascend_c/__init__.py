"""The Ascend C recorder, as text to paste into instrumented source files.

Responsible for: the constants of one build followed by the recorder header
(wp_recorder_ascend.h, next to this file). It emits the same 16-byte record wire
format as the CUDA C++ recorder, so decode reads it without change.
Not responsible for: where the text is pasted (the frontend) or what the records
mean (formats.records, decode).
"""

from importlib import resources

HEADER = "wp_recorder_ascend.h"


def text(
    *,
    counting: bool,
    n_segments: int,
    launch: int,
    segment_log2: int,
    warps_per_cta: int,
) -> str:
    """The recorder for one build: its constants as `#define`s, then the header.

    A block whose lanes are heterogeneous (one cube lane plus vector lanes) runs
    each lane on its own physical unit, so the recorder needs the lane count even
    in the counting build, where the launch has not been measured yet.
    """
    lanes = max(warps_per_cta, 1)
    lines = [
        f"#define WP_NSEGMENTS {n_segments}u",
        f"#define WP_LAUNCH {launch}u",
        f"#define WP_WARPS_PER_CTA {lanes}u",
    ]
    if lanes > 1:
        lines += ["#define WP_MIX 1", f"#define WP_MIX_AIV {lanes - 1}u"]
    if counting:
        lines += ["#define WP_COUNT_ONLY 1", f"#define WP_COUNT_LOG2 {segment_log2}"]
    else:
        lines += [
            f"#define WP_SEGMENT_LOG2 {segment_log2}",
            f"#define WP_SEGMENT_MASK {(1 << segment_log2) - 1}",
            f"#define WP_SEGMENT_BYTES {16 << segment_log2}",
        ]
    return "\n".join(lines) + "\n" + header()


def header() -> str:
    """The recorder itself: the same text in every build, after the constants."""
    return resources.files(__package__).joinpath(HEADER).read_text(encoding="utf-8")
