"""Access: the MCP server for agent hosts (Spec 5.1).

Responsible for: exposing `profile`, `plan`, `doctor`, `verify`, and `export_trace`
over stdio, delegating directly to the same underlying functions used by the
CLI, and returning identical JSON lines and structured payloads.
Not responsible for: duplicating validation, locking, or environment logic.
"""

import json
import os
from pathlib import Path
from typing import Annotated

from mcp import types
from mcp.server import MCPServer
from pydantic import Field

from weaveprof import doctor as doctor_module
from weaveprof import pipeline, runner, seal
from weaveprof.export import Selection
from weaveprof.formats import paths
from weaveprof.formats.feedback import Feedback, Rejected
from weaveprof.formats.vocab import ExitCode, HardwareMode

NAME = "weaveprof"
INSTRUCTIONS = """In-kernel timelines for one GPU kernel.

`plan` validates probe.json (and optional run.json / goal.json) and computes probe sites
offline without touching GPUs or acquiring the profile lock. Call it before `profile` to
catch bad line ranges, hash mismatches, or missing required categories in ~1 s; set
`include_diff=true` to inspect the unified diff.

`profile` builds an instrumented copy of the kernel, runs it against the original,
checks that it still behaves the same, and writes a figure and a numeric summary. It
answers with `code` 0 (passed, read summary.json), 1 (change your input files and call
again, read feedback.json), 2 (stop and tell the person, read feedback.json) or 3 (the
engine itself failed). `host` and `out` say which machine and directory hold the
artifacts; the big files stay there, so hand the person the path rather than the file.

`doctor` reports the facts about this machine and decides nothing. Call it first. Which
of the three ways to collect hardware data to ask `profile` for is the person's decision,
not yours: report what doctor says and ask them.

`verify` says whether an artifact directory is still the one that was measured. Call it
before you hand numbers from an earlier call back to the person, and whenever a directory
comes from somewhere else. Say "matches its seal", not "verified": it says those bytes
have not changed since this machine sealed them, not that a measurement produced them,
and a seal only checks out on the machine that wrote it.

`export_trace` writes another Perfetto file from the records a passing call kept, with
the SMs or CTAs you name in detail. Call it when the person wants to look at warps the
call's own file left out; `summary.json`'s `files.trace_covers` says which those are, so
read that rather than opening the file. Hand the person the path: these files are large
and stay on this machine."""


def serve() -> None:
    """Serve MCP on standard input and output until the host closes it."""
    server().run("stdio")


def server() -> MCPServer:
    """Build the MCP server with all five tools registered."""
    built: MCPServer = MCPServer(name=NAME, instructions=INSTRUCTIONS)
    built.add_tool(profile, name="profile")
    built.add_tool(plan, name="plan")
    built.add_tool(doctor, name="doctor")
    built.add_tool(verify, name="verify")
    built.add_tool(export_trace, name="export_trace")
    return built


def plan(
    source_dir: Annotated[str, Field(description="the kernel's source; read only")],
    input_dir: Annotated[
        str,
        Field(
            description="the directory holding probe.json (and optional run.json / goal.json); "
            "it must be outside the source directory"
        ),
    ],
    include_diff: Annotated[
        bool,
        Field(description="include unified diff of instrumented source in the JSON output"),
    ] = False,
) -> types.CallToolResult:
    """Validate inputs and compute the read-only instrumentation plan offline."""
    try:
        answer = pipeline.plan_inputs(
            Path(source_dir), Path(input_dir), include_diff=bool(include_diff)
        )
    except Rejected as refused:
        code = (
            ExitCode.STOP
            if any(problem.who == "user" for problem in refused.problems)
            else ExitCode.AGENT_CAN_FIX
        )
        feedback = Feedback(code=code, problems=refused.problems, next=refused.next)
        line = runner.mask_text(feedback.model_dump_json(by_alias=True), os.environ)
        return _answer(line)
    return _answer(runner.mask_text(json.dumps(answer, separators=(",", ":")), os.environ))


def profile(
    source_dir: Annotated[str, Field(description="the kernel's source; read and copied only")],
    input_dir: Annotated[
        str,
        Field(
            description="the directory holding run.json, probe.json and what they need; "
            "it must be outside the source directory"
        ),
    ],
    hardware: Annotated[
        HardwareMode,
        Field(
            description="off: software timeline only. direct: collect hardware counters "
            "without elevation. sudo: elevate the collector alone, never the program under "
            "test. Which one is for the person to decide, from what doctor reports"
        ),
    ],
    out_dir: Annotated[
        str | None,
        Field(description="where the artifacts go; left out, a new directory under the engine's"),
    ] = None,
) -> types.CallToolResult:
    """Profile one kernel and write a figure, summary, trace, and seal."""
    out = Path(out_dir) if out_dir is not None else None
    result = pipeline.profile(Path(source_dir), Path(input_dir), HardwareMode(hardware), out)
    return _answer(result.line())


def doctor() -> types.CallToolResult:
    """Report objective facts about this machine without running sudo or deciding policy."""
    try:
        facts = doctor_module.doctor()
    except Exception as error:
        said = f"doctor could not report the facts: {type(error).__name__}: {error}"
        return _answer(runner.mask_text(said, os.environ), failed=True)
    return _answer(doctor_module.line(facts))


def verify(
    out_dir: Annotated[str, Field(description="the artifact directory to check")],
    source_dir: Annotated[
        str,
        Field(
            description="where the source files that directory's probe.json names live; "
            "required, because a `code` 0 has to mean both halves were checked"
        ),
    ],
) -> types.CallToolResult:
    """Check whether an artifact directory still matches its seal."""
    try:
        answer = seal.verify(Path(out_dir), Path(source_dir))
    except Rejected as refused:
        said = " ".join([*(problem.what for problem in refused.problems), refused.next])
        return _answer(runner.mask_text(said, os.environ), failed=True)
    return _answer(answer.model_dump_json(by_alias=True))


def export_trace(
    out_dir: Annotated[str, Field(description="the artifact directory whose records to read")],
    sm: Annotated[
        list[int] | None,
        Field(description="the SMs to export in detail, e.g. [3, 17]; one of sm or cta"),
    ] = None,
    cta: Annotated[
        list[int] | None, Field(description="the CTAs to export in detail; one of sm or cta")
    ] = None,
    gpu: Annotated[int, Field(description="which GPU's records, by its label in the call")] = 0,
    out: Annotated[
        str | None,
        Field(
            description="trace file to write; left out, writes in the current working "
            "directory, never inside out_dir"
        ),
    ] = None,
) -> types.CallToolResult:
    """Export a Perfetto trace from kept records for the requested SMs or CTAs."""
    if (sm is None) == (cta is None):
        return _answer(
            "export_trace requires exactly one of `sm` or `cta` (non-empty list of integers).",
            failed=True,
        )
    if (sm is not None and len(sm) == 0) or (cta is not None and len(cta) == 0):
        return _answer(
            "export_trace requires a non-empty list for `sm` or `cta`.",
            failed=True,
        )
    shown = Selection(
        sms=tuple(sm) if sm is not None else None,
        ctas=tuple(cta) if cta is not None else None,
    )
    artifact_dir = Path(out_dir)
    target = Path(out) if out is not None else None
    effective = target if target is not None else Path(pipeline._trace_name(gpu, shown))
    try:
        inside = paths.is_inside(effective, artifact_dir)
    except (OSError, RuntimeError) as error:
        said = f"export_trace invalid output path ({effective}): {error}"
        return _answer(runner.mask_text(said, os.environ), failed=True)
    if inside:
        said = (
            f"export_trace refuses output path ({effective}) inside the sealed artifact "
            f"directory ({out_dir}); pass `out` pointing outside `out_dir`."
        )
        return _answer(runner.mask_text(said, os.environ), failed=True)
    try:
        answer = pipeline.export_trace(artifact_dir, gpu, shown, target)
    except Rejected as refused:
        said = " ".join([*(problem.what for problem in refused.problems), refused.next])
        return _answer(runner.mask_text(said, os.environ), failed=True)
    return _answer(json.dumps(answer, separators=(",", ":")))


def _answer(line: str, failed: bool = False) -> types.CallToolResult:
    """Return one tool answer matching the CLI's JSON line and parsed object."""
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=line)],
        structured_content=None if failed else json.loads(line),
        is_error=failed,
    )
