"""The names of the files a profile call writes into an artifact directory.

Responsible for: being the one place those names are spelled. Both the code
that writes them (pipeline) and the code that checks them later (seal)
compare against these, so a renamed artifact cannot be renamed in one place
only.
Not responsible for: which of them a particular call produces - that depends
on the call's outcome and on how many devices it used.

Why this module exists rather than a literal at each site: before it, the
names were spelled at a dozen places in pipeline.py alone (`feedback.json` at
five, `summary.json` at three). A seal that listed them again would have been
one more copy of the same knowledge (Spec 9), and the copy that drifts is the
one that decides whether a seal verifies.

One name is still spelled twice, and that one is not a choice: the helper
library writes `records.bin` in its run directory, and it may import nothing
of weaveprof and nothing outside the standard library, because it runs inside
the program under test. So the two spellings cannot share a constant, and a
test holds them equal instead.
"""

SUMMARY = "summary.json"
FEEDBACK = "feedback.json"
FIGURE = "overview.png"
DIFF = "injected.diff"
SEAL = "seal.json"
INPUT = "input"  # the copy of the input files this call actually used
LOGS = "logs"  # build and run logs, the last lines of each
RECORDS = "records.bin"  # one device; with several, RECORDS_MANY per device
POWER = "power.json"  # raw board-power readouts and their alignment audit
TRACE = "trace.perfetto-trace.gz"


# What a passing call always writes. Not every name above: if the figure fails to be
# drawn, the call stops with code 2 rather than passing, so a sealed directory always
# has one; the records file is named per device and comes in through the summary's own
# listing instead. Kept here rather than in `seal` so the set stays in one place.
REQUIRED_ON_PASS = (SUMMARY, DIFF, FIGURE, f"{INPUT}/probe.json")


def records_name(device: str | None) -> str:
    """What the records of `device` are called, or of the only device when None.

    A call on one device writes `records.bin`; a call on several writes one
    file per device. The caller decides which case applies, because multi-device
    layout is a property of the call rather than the file-name convention.
    """
    return RECORDS if device is None else f"records-{device}.bin"
