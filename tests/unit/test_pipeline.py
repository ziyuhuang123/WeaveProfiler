"""The pipeline without a GPU: a small program stands in for the tested one.

It does what the helper and the recorder would: it reads the run's plan, writes
result.json with call times and the saved outputs, and, in the instrumented
copy, the record buffer (the counting build's headers, or the final build's
records, from the constants the injector wrote into the copy). The compiled
kernel is given (no disassembler here); there is no collector trace. Board power
is given too for hardware-on calls (no sensor here): the power gate blocks a
hardware-on call without a power curve, and these tests stand in the collector,
not the sensor. The gates' own tests live in test_hw_power_gate.py, which runs
without the power stand-in.
"""

import gzip
import hashlib
import json
import math
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from weaveprof import backends as platforms
from weaveprof.backends.base import Detection
from weaveprof.backends.nvidia.backend import Nvidia
from weaveprof.engine import checks, decode, inject, pipeline, seal
from weaveprof.engine.export import Selection
from weaveprof.engine.formats import paths, records
from weaveprof.engine.formats import probe as probe_format
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.seal import Status
from weaveprof.engine.formats.summary import Summary
from weaveprof.engine.formats.vocab import Action, Check, ExitCode, HardwareMode
from weaveprof.engine.model import Instance, Op, RunOutcome
from weaveprof.integrations import cli

SOURCE = """\
__global__ void k(float* x) {
    int i = threadIdx.x;
    x[i] = 1.0f;
    x[i] += 2.0f;
}
"""

# What the helper and the recorder would leave. Two warps (64 threads, one CTA);
# each records its anchors and one execution of the region (probes 1 and 2).
PROGRAM = r"""
import json, os, re, struct, sys
plan = json.load(open(os.environ["WEAVEPROF_RUNONCE"]))
out = os.path.join(plan["out_dir"], f"process-{os.getpid()}")
os.makedirs(out)
source = open("k.cu").read()
instrumented = "WP_NSEGMENTS" in source
inst_us = float(os.environ.get("INST_US", "102"))
result = {"pid": os.getpid(), "device": {"ordinal": 0, "uuid": "u0"}, "outputs": {},
          "uid": os.getuid() + int(os.environ.get("UID_SHIFT", "0")), "euid": os.geteuid(),
          "call_us": [500.0] * 3 + [inst_us if instrumented else 100.0] * (plan["calls"] - 3)}
for call in plan.get("save_outputs") or ():
    file = f"x.{call}.bin"
    open(os.path.join(out, file), "wb").write(struct.pack("<4f", 3, 3, 3, 3))
    result["outputs"][str(call)] = {"x": {"file": file, "dtype": "<f4", "shape": [4], "bytes": 16}}
if plan.get("record_call"):
    n = int(re.search(r"#define WP_NSEGMENTS (\d+)u", source).group(1))
    log2 = re.search(r"#define WP_SEGMENT_LOG2 (\d+)", source)
    log2 = int(log2.group(1)) if log2 else 0
    seg = 16 << log2
    buf = bytearray(n * seg + 40)
    counted = int(os.environ.get("WP_COUNTED", "7")) if not log2 else 7
    for w in range(2):
        base = w * seg
        struct.pack_into("<4I", buf, base, 2, counted, 1, 0)  # closed, N records, 1 launch, 0 lost
        if log2:
            t0, c0 = 1_000_000 + 10 * w, 5000
            rows = [(t0, 0x40000000, 3), (c0, 0x10000000, 0), (c0 + 100, BEGIN, 0),
                    (c0 + 600, END, 0), (t0 + 2000, 0x08000000, 3), (c0 + 1000, 0x10000000, 0)]
            for i, (clock, tag, aux) in enumerate(rows, start=1):
                struct.pack_into("<QII", buf, base + 16 * i, clock, tag, aux)
    struct.pack_into("<10I", buf, n * seg, 1, 1, 1, 64, 1, 1, 0, 0, 0, 0)
    open(os.path.join(out, "records.bin"), "wb").write(bytes(buf))
    result["records"] = {"file": "records.bin"}
json.dump(result, open(os.path.join(out, "result.json"), "w"))
"""


@pytest.fixture
def call(tmp_path, monkeypatch):
    """Source, inputs and artifact directory; the compiled kernel is given."""
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (source / "k.cu").write_text(SOURCE)
    digest = hashlib.sha256(SOURCE.encode()).hexdigest()
    probe = {
        "kernel": "k",
        "sources": {"k.cu": f"sha256:{digest}"},
        "regions": [{"name": "work", "file": "k.cu", "lines": [3, 4]}],
    }
    (inputs / "probe.json").write_text(json.dumps(probe))
    run = {"build": ["true"], "run": [sys.executable, "run_once.py"]}
    (inputs / "run.json").write_text(json.dumps(run))
    tags = {}

    def given(original, instrumented, plan, platform, **kwargs):
        ids = [s.id | (0 if s.before else records.TAG_END) for s in plan.sites]
        tags["ids"] = ids
        name = "_Z1kPf"
        orig = Instance(Path("k.o"), name, "sm_90a", 32, 0, {"FFMA": 1}, frozenset())
        inst = Instance(Path("k.o"), name, "sm_90a", 32, 0, {"FFMA": 1}, frozenset(ids))
        return orig, inst

    monkeypatch.setattr(checks, "compiled_kernel", given)
    monkeypatch.setattr(pipeline.capture, "available", lambda *a: (False, "no collector here"))
    monkeypatch.setattr(
        pipeline,
        "detect_platform",
        lambda: Detection(
            platform=platforms.load("h20"),
            why="test fixture",
            known=("B200", "B300", "H20"),
            gpus=(),
        ),
    )

    def write_program(begin, end):
        text = PROGRAM.replace("BEGIN", str(begin)).replace("END", str(end))
        (inputs / "run_once.py").write_text(text)

    # The plan's probe ids, as the injector numbers them: 1 before line 3, 2 after line 4.
    write_program(1, 2 | records.TAG_END)
    return source, inputs, tmp_path / "out", write_program


@pytest.fixture(autouse=True)
def given_board_power(monkeypatch):
    """Board power is given for hardware-on calls (no sensor here).

    The power gate blocks a hardware-on call whose platform samples board power but
    has no power curve. These tests stand in the collector with made-up curves, not
    the sensor: the real alignment still runs, and only the curves it cannot produce
    from the made-up collection are filled, on the records' own axis. Hardware-off
    calls are untouched. test_hw_power_gate.py drives the gate without this stand-in.
    """
    import numpy as np

    real_power = pipeline._Call._power

    def power(self, run6, power_box, timelines, mangled, probe, **kwargs):
        rows, summary, payload = real_power(
            self, run6, power_box, timelines, mangled, probe, **kwargs
        )
        if self.hardware == HardwareMode.OFF:
            return rows, summary, payload
        for gpu, (aligned, _block) in rows.items():
            if aligned is not None:
                continue
            timeline = timelines.get(gpu)
            span = (
                int(timeline.warps["end"].max())
                if timeline is not None and len(timeline.warps)
                else 2010
            )
            curve = np.zeros(
                3, dtype=[("time", "<i8"), ("power_w", "<f8"), ("power_limit_w", "<f8")]
            )
            curve["time"] = [span // 6, span // 2, (5 * span) // 6]
            curve["power_w"] = [680.0, 1140.0, 1085.0]
            curve["power_limit_w"] = [1100.0, 1100.0, 1100.0]
            block = {
                "available": True,
                "source": "given (no sensor here)",
                "alignment_confidence": "ok",
                "limit_kind": "enforced",
            }
            rows[gpu] = (curve, block)
            summary.setdefault("gpus", {})[gpu] = dict(block)
            summary["available"] = True
            summary.setdefault("source", "given (no sensor here)")
            summary.setdefault("sample_interval_s", 0.02)
        return rows, summary, payload

    monkeypatch.setattr(pipeline._Call, "_power", power)


def test_a_call_runs_through_to_summary_figure_and_kept_records(call):
    source, inputs, out, _ = call
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.error is None, result.error
    assert result.code == ExitCode.PASS and result.read == "summary.json"
    assert result.flagged == 0
    summary = json.loads((out / "summary.json").read_text())
    parsed = Summary.model_validate_json((out / "summary.json").read_bytes(), by_name=False)
    assert parsed.model_dump(mode="json", by_alias=True, exclude_unset=True) == summary
    # The five blocking checks; hardware/power are request-scoped gates, not checks entries.
    assert set(summary["checks"]) == {"output", "records", "overhead", "structure", "occupancy"}
    assert all(c["pass"] for c in summary["checks"].values()), summary["checks"]
    assert summary["time"]["overhead_pct"] == {"kernel": None, "call": 2.0, "basis": "call"}
    assert summary["kernel"]["grid"] == [1, 1, 1] and summary["kernel"]["warps_per_cta"] == 2
    assert "seal" not in summary["not_done"] and summary["flags"] == []
    assert "register-spill flags" not in summary["not_done"]
    assert summary["env"]["gpus_used"] == [{"uuid": "u0", "pci_bus": None}]
    assert summary["env"]["gpus_by_run"] == {str(n): ["u0"] for n in range(1, 7)}
    assert any("no collector trace" in n for n in summary["notices"])
    for name in ("overview.png", "records.bin", "injected.diff", "input/probe.json"):
        assert (out / name).is_file(), name
    assert not (out / "feedback.json").exists()
    logs = sorted(p.name for p in (out / "logs").iterdir())
    assert "run6-record.log" in logs and "build-inst-final.log" in logs
    assert set(result.files) >= {"summary.json", "overview.png", "records.bin"}




def test_the_summary_says_what_the_final_builds_capacity_was_decided_from(call):
    """`kernel.busiest_warp_records` records the max per-warp count from the counting run."""
    source, inputs, out, _ = call
    pipeline.profile(source, inputs, HardwareMode.OFF, out)
    kernel = json.loads((out / "summary.json").read_text())["kernel"]
    # What the stand-in's header says, and ceil(7 * 1.25) + 1 = 10 rounded up to 2**4.
    assert kernel["busiest_warp_records"] == 7
    assert kernel["segment_records"] == 16


def test_a_busier_counting_run_moves_the_basis_and_the_capacity_with_it(call):
    """A second counting run, because a field that answered the same number whatever was
    counted would pass the test above and tell its reader nothing.

    It also pins the formula rather than one pair of numbers: ceil(busiest * 1.25) + 1,
    rounded up to a power of two and never below 2**3 - the `+ 1` being the header, which
    takes a record's place in the segment.
    """
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"env": {"WP_COUNTED": "20"}}))
    pipeline.profile(source, inputs, HardwareMode.OFF, out)
    kernel = json.loads((out / "summary.json").read_text())["kernel"]
    assert kernel["busiest_warp_records"] == 20
    assert kernel["segment_records"] == 32  # ceil(20 * 1.25) + 1 = 26 -> 2**5
    need = math.ceil(kernel["busiest_warp_records"] * pipeline.HEADROOM) + 1
    assert kernel["segment_records"] == 1 << max(3, math.ceil(math.log2(need)))


def test_the_summary_says_which_program_collected_the_run_or_that_none_did(call):
    """`env.collector_program` is always present (None when no collector ran)."""
    source, inputs, out, _ = call
    pipeline.profile(source, inputs, HardwareMode.OFF, out)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["env"]["collector_program"] is None


def test_the_summary_says_which_version_of_the_engine_ran(call, monkeypatch):
    """`env.weaveprof` reports the installed distribution version from packaging metadata."""
    source, inputs, out, _ = call
    real = pipeline.metadata.version
    monkeypatch.setattr(
        pipeline.metadata,
        "version",
        lambda name: "9.9.9rc1" if name == "weaveprof" else real(name),
    )
    pipeline.profile(source, inputs, HardwareMode.OFF, out)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["env"]["weaveprof"] == "9.9.9rc1"


def test_a_summary_written_where_the_engine_is_not_installed_says_so_rather_than_null(
    call, monkeypatch
):
    """The other way out - and the one every run so far took, since the attribute it asked
    for exists nowhere.

    A separate test from the one above rather than a second assertion in it, because the
    two are different claims about the same field and one of them passing says nothing
    about the other: the old code was right about neither, and a single test that mixed
    them would have been a single number to read as "the field works".

    What is pinned is that the field is not null and says which state it is in; it also
    names where the question is answered for a call that passed, which is the part that
    makes it worth more than null to whoever reads it.

    Not pinned, and said here rather than left to be found: that this sentence and
    `cli._version`'s say the same thing. They are two copies - the layering gate keeps
    this module from reaching either `cli` or `doctor` - and nothing holds them equal, so
    one of them can be reworded alone. This test imports `cli` and could compare the two,
    and does not: the two sentences are written for different readers and are not the same
    string, so the only honest comparison would be over a shared prefix, which buys a
    tie between two wordings rather than a check on either.
    """
    source, inputs, out, _ = call
    real = pipeline.metadata.version

    def version(name: str) -> str:
        if name == "weaveprof":
            raise pipeline.metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(pipeline.metadata, "version", version)
    pipeline.profile(source, inputs, HardwareMode.OFF, out)
    summary = json.loads((out / "summary.json").read_text())
    said = summary["env"]["weaveprof"]
    assert said is not None and "not installed" in said
    assert "seal.json" in said  # where which code ran is recorded instead



def _coded(ids: list[int]) -> tuple[tuple[Op, ...], tuple[Op, ...]]:
    """The two builds' instructions, made so that each level of the flags has one case.

    The original has one stack write of its own, which must not be reported. The
    instrumented build adds one inside each probe's own instructions - the begin probe's
    runs inside the region, the end probe's outside it - and one in the loop between the
    two probes, which is the case the "between these two probes" rule is for.
    """
    begin, end = ids
    original = (
        Op("FFMA", False),
        Op("STL", False),  # the kernel's own: there before instrumenting, never a flag
        Op("FFMA", True),
        Op("FFMA", True),
        Op("EXIT", False),
    )
    instrumented = (
        Op("FFMA", False),
        Op("STL", False),
        Op("CS2R", True, begin),
        Op("STL", True, begin),  # on the begin probe: inside the region
        Op("STG", True, begin),
        Op("FFMA", True),
        Op("LDL", True),  # elsewhere, in the loop, between the two probes
        Op("FFMA", True),
        Op("CS2R", True, end),
        Op("STL", True, end),  # on the end probe: outside the region
        Op("STG", True, end),
        Op("EXIT", False),
    )
    return original, instrumented


def test_a_passing_call_reports_both_levels_of_the_spill_flags(call, monkeypatch):
    """Both probe-level and elsewhere spill flags surface in summary.json, phases[].flags,
    and ProfileResult.flagged without blocking a passing exit code."""
    source, inputs, out, _ = call

    def given(original, instrumented, plan, platform, **kwargs):
        ids = [s.id | (0 if s.before else records.TAG_END) for s in plan.sites]
        orig_code, inst_code = _coded(ids)
        name = "_Z1kPf"
        orig = Instance(Path("k.o"), name, "sm_90a", 32, 0, {"FFMA": 1}, frozenset(), orig_code)
        inst = Instance(Path("k.o"), name, "sm_90a", 32, 0, {"FFMA": 1}, frozenset(ids), inst_code)
        return orig, inst

    monkeypatch.setattr(checks, "compiled_kernel", given)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.PASS, result.error
    summary = json.loads((out / "summary.json").read_text())
    assert "register-spill flags" not in summary["not_done"]
    flags = summary["flags"]
    assert result.flagged == len(flags) == 3
    assert json.loads(result.line())["flagged"] == 3
    (phase,) = summary["per_gpu"][0]["phases"]
    assert phase["flags"] == flags

    probes = [flag for flag in flags if flag["level"] == "probe"]
    assert [(f["declaration"], f["probe"], f["inside"]) for f in probes] == [
        ("probe.json:/regions/0", "region_begin", True),
        ("probe.json:/regions/0", "region_end", False),
    ]
    runs = probes[0]["executions"]
    assert runs > 0 and probes[0]["per_execution"] == 1.0 and probes[0]["total"] == runs
    assert probes[0]["copies"] == 1 and probes[0]["in_loop"] is True

    (elsewhere,) = [flag for flag in flags if flag["level"] == "elsewhere"]
    assert elsewhere["count"] == 1 and elsewhere["in_loop"] is True
    assert elsewhere["between"] == [
        "probe.json:/regions/0 (region_begin)",
        "probe.json:/regions/0 (region_end)",
    ]
    assert elsewhere["declaration"] == "probe.json:/regions/0"


def test_a_passing_call_writes_the_perfetto_file_and_says_what_it_covers(call):
    """A passing call writes the Perfetto trace and reports coverage in summary.json."""
    source, inputs, out, _ = call
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.PASS, result.error
    summary = json.loads((out / "summary.json").read_text())
    assert summary["not_done"] == [] and "not_done" in summary
    assert not [note for note in summary["notices"] if "Perfetto" in note]
    written = out / "trace.perfetto-trace.gz"
    assert written.stat().st_size > 0 and result.files["trace.perfetto-trace.gz"] > 0
    covers = summary["files"]["trace_covers"]
    assert covers["slices_exported"] == covers["slices_total"] > 0
    # The SM the figure enlarged is in the file: that is why both read one Selection.
    assert covers["sms_chosen_for_detail"]
    assert set(summary["shown_in_figure"]["sm"]) <= set(covers["sms_chosen_for_detail"])
    # Readable as a trace: the packets are there and gzip holds them (test_trace.py reads
    # the format itself; here the point is that a real call produced one).
    assert gzip.decompress(written.read_bytes())[:1] == b"\x0a"


def test_a_call_that_did_not_pass_writes_no_perfetto_file(call):
    """Only a passing call writes a Perfetto file."""
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"env": {"INST_US": "130"}}))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.AGENT_CAN_FIX
    assert not (out / "trace.perfetto-trace.gz").exists()
    assert "trace_covers" not in json.loads((out / "summary.json").read_text())["files"]


def test_the_perfetto_file_failing_is_a_notice_and_not_a_failed_call(call, monkeypatch):
    """It can be made again from the kept records with one command, which the figure
    cannot: so a call that passed every check is not failed over it, and the notice says
    where to get one."""
    source, inputs, out, _ = call

    def no(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(pipeline.trace, "write", no)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.PASS, result.error
    summary = json.loads((out / "summary.json").read_text())
    (said,) = [note for note in summary["notices"] if "Perfetto" in note]
    assert "disk full" in said and "weaveprof trace" in said
    assert (out / "logs" / "trace.log").read_text().startswith("Traceback")
    assert not (out / "trace.perfetto-trace.gz").exists()
    assert "trace_covers" not in summary["files"]

def test_a_passing_call_is_sealed_and_that_seal_verifies(call):
    """A passing call writes a seal over final artifacts that passes seal.verify()."""
    source, inputs, out, _ = call
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.PASS, result.error
    summary = json.loads((out / "summary.json").read_text())
    assert "seal" not in summary["not_done"]
    assert not [note for note in summary["notices"] if note.startswith("not sealed")]
    answer = seal.verify(out, source)
    assert (answer.produced, answer.supplied) == (Status.OK, Status.OK)
    assert (answer.signature, answer.required) == (Status.OK, Status.OK)
    assert answer.why is None and answer.code == ExitCode.PASS


def test_a_call_that_did_not_pass_is_not_sealed(call):
    """A seal says "these bytes are a call that passed", so a call that did not pass
    must not carry one - and this is the ordinary failing call, over the overhead limit,
    not a contrived one."""
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"env": {"INST_US": "130"}}))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.AGENT_CAN_FIX and result.failed == (Check.OVERHEAD,)
    assert (out / "summary.json").exists() and not (out / "seal.json").exists()


def test_a_call_whose_artifacts_were_masked_still_verifies(call, monkeypatch):
    """Sealing is the last thing that touches the directory, and this is the test that
    says so. Masking rewrites files inside the artifacts (logs, feedback.json, the
    summary's notices) after every check has passed; a seal written before that would
    stop matching the moment it ran, and `verify` would report the one thing it exists
    to report - the evidence was altered - about a call that was fine.
    """
    source, inputs, out, _ = call
    value = "s3cr3t-v4lue-0123456789"
    monkeypatch.setenv("SOME_API_KEY", value)
    program = (inputs / "run_once.py").read_text()
    (inputs / "run_once.py").write_text(f"print('the key is {value}')\n" + program)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.PASS, result.error
    masked = json.loads((out / "summary.json").read_text())["notices"]
    assert any("SOME_API_KEY" in note for note in masked)  # the masking really happened
    answer = seal.verify(out, source)
    assert (answer.produced, answer.supplied) == (Status.OK, Status.OK)
    assert (answer.signature, answer.required) == (Status.OK, Status.OK)
    assert answer.why is None and answer.code == ExitCode.PASS


def test_the_reason_no_seal_was_written_is_in_the_summary_a_person_reads(call, monkeypatch):
    """A call that passed still passed, so the reason is a notice rather than a problem
    and the code does not change. It has to be somewhere a person will find it: nothing
    else in the artifacts would say why a directory that passed has no seal."""
    source, inputs, out, _ = call
    monkeypatch.setattr(pipeline.seal, "seal", lambda out_dir, source_dir: "no key here")
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.PASS, result.error
    summary = json.loads((out / "summary.json").read_text())
    assert "not sealed: no key here" in summary["notices"]
    assert not (out / "seal.json").exists()



def test_the_summarys_probe_vocabulary_decodes_the_records_the_same_way_the_plan_does(call):
    """What keeps the two from drifting. `export_trace` has no sources and so no plan: it
    rebuilds what decoding needs from `summary.json`'s `probes`, and the tag formula is
    written there as well as in `decode`. Decoding one set of records both ways has to
    give the same timeline, or that second spelling has drifted."""
    source, inputs, out, _ = call
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code == ExitCode.PASS
    summary = json.loads((out / "summary.json").read_text())
    vocabulary = pipeline._vocabulary(summary, out)
    kernel = summary["kernel"]
    constants = pipeline._layout(
        out / "records.bin", kernel["segment_records"], kernel["warps_per_cta"]
    )
    rebuilt = decode.read_timeline(out / "records.bin", constants, vocabulary)
    # The plan the call itself ran with, from the same inputs.
    probe = probe_format.load(inputs, source)
    plan = inject.plan(probe, source)
    original = decode.read_timeline(out / "records.bin", constants, plan)
    assert sorted(rebuilt.spans) == sorted(original.spans) and rebuilt.refs == original.refs
    for ref, rows in original.spans.items():
        assert rows.tolist() == rebuilt.spans[ref].tolist()
    assert rebuilt.warps.tolist() == original.warps.tolist()
    assert (rebuilt.unknown_tags, rebuilt.out_of_order) == (0, 0)


def test_asking_for_a_trace_again_writes_a_new_file_and_leaves_the_sealed_one_alone(call):
    """The point of keeping the records (UI 4.5): other warps, after the fact. The new
    file is not written into the artifact directory - that one is sealed, and a file
    appearing in it is what `verify` reports as the artifacts having been altered - and
    this test is what says so: the directory still matches its seal afterwards.
    """
    source, inputs, out, _ = call
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code == ExitCode.PASS
    summary = json.loads((out / "summary.json").read_text())
    (sm,) = summary["shown_in_figure"]["sm"] or [0]
    before = sorted(p.name for p in out.iterdir())
    answer = pipeline.export_trace(out, 0, Selection((sm,), None), None)
    made = Path(answer["path"])
    try:
        assert made.name == f"trace.gpu0.sm{sm}.perfetto-trace.gz"  # UI 4.5's spelling
        assert answer["bytes"] == made.stat().st_size > 0
        assert answer["covers"]["sms_chosen_for_detail"] == [sm]
        assert made.parent != out and sorted(p.name for p in out.iterdir()) == before
        answered = seal.verify(out, source)
        assert answered.why is None and answered.code == ExitCode.PASS
    finally:
        made.unlink(missing_ok=True)


def test_asking_for_a_trace_from_a_call_that_kept_no_records_is_refused(call):
    """A call that failed a check keeps no records, so export_trace refuses clearly."""
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"env": {"INST_US": "130"}}))
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code != ExitCode.PASS
    with pytest.raises(Rejected) as refused:
        pipeline.export_trace(out, 0, Selection((0,), None), None)
    (problem,) = refused.value.problems
    assert "holds no records for GPU 0" in problem.what and problem.who == "user"
    assert "a call that passed" in refused.value.next.lower()
    assert not list(Path().glob("trace.gpu0*"))


def _multi_domain_call(call, monkeypatch):
    """The fixture's call, but the two warps land on SMs of two declared timer domains
    (3 and 23) and the platform declares those domains. Warp 1's wall timer reads a
    constant +10 ticks; its entry anchor is 10 ticks later in real time too."""
    from weaveprof.backends.base import TimerDomain

    source, inputs, out, _ = call
    program = PROGRAM.replace("(t0, 0x40000000, 3)", "(t0, 0x40000000, 3 + 20 * w)")
    program = program.replace(
        "(t0 + 2000, 0x08000000, 3)", "(t0 + 2000, 0x08000000, 3 + 20 * w)"
    )
    (inputs / "run_once.py").write_text(
        program.replace("BEGIN", "1").replace("END", str(2 | records.TAG_END))
    )
    platform = platforms.load("h20").model_copy(update={
        "timer_domains": (
            TimerDomain(units=tuple(range(20))), TimerDomain(units=tuple(range(20, 40)))
        ),
    })
    monkeypatch.setattr(
        pipeline, "detect_platform",
        lambda: Detection(platform=platform, why="test fixture", known=("H20",), gpus=()),
    )
    return source, inputs, out


def test_multi_domain_records_without_calibration_stop_with_code_2(call, monkeypatch):
    """P0-1: activity spans two declared domains and the machine offers no calibration:
    the call stops (who=user), never fabricating a unified timeline."""
    source, inputs, out = _multi_domain_call(call, monkeypatch)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.STOP
    feedback = json.loads((out / "feedback.json").read_text())
    (problem,) = feedback["problems"]
    assert problem["who"] == "user"
    assert "no calibrated cross-domain offsets" in problem["what"]
    assert not (out / "summary.json").exists()


def test_a_calibration_that_raises_is_uncalibrated_and_says_so(call, monkeypatch):
    from weaveprof.backends.nvidia import backend as nvidia

    source, inputs, out = _multi_domain_call(call, monkeypatch)

    def broken(self, platform, env=None, *, work_dir=None):
        raise RuntimeError("the handshake probe could not run")

    monkeypatch.setattr(nvidia.Nvidia, "calibrate_timer_domains", broken, raising=False)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.STOP
    assert any("calibration did not complete" in note for note in result.notices)


def test_calibrated_offsets_are_measured_once_recorded_and_reused_by_export(call, monkeypatch):
    """P0-1: the vendor's calibration is asked once, its offsets and uncertainty are
    recorded in summary.json's env, and the post-hoc trace export decodes with them."""
    from weaveprof.backends.base import TimerCalibration
    from weaveprof.backends.nvidia import backend as nvidia

    source, inputs, out = _multi_domain_call(call, monkeypatch)
    asked = []

    def calibrate(self, platform, env=None, *, work_dir=None):
        asked.append((dict(env or {}), work_dir))
        return TimerCalibration({0: 0, 1: 10}, 5, "test handshake probe")

    monkeypatch.setattr(nvidia.Nvidia, "calibrate_timer_domains", calibrate, raising=False)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.PASS, result.error
    assert len(asked) == 1  # one measurement per call, reused by decode and summary
    # P2-4: the probe is built and run in the call's own isolated working directory.
    assert asked[0][1] is not None and Path(asked[0][1]).name.startswith("weaveprof-")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["env"]["timer_domain_offsets_ticks"] == {"0": 0, "1": 10}
    assert summary["env"]["timer_domain_uncertainty_ns"] == 5
    assert summary["env"]["timer_domain_calibration_source"] == "test handshake probe"
    assert summary["env"]["timer_domains"] == [list(range(20)), list(range(20, 40))]
    # The measurement is persisted per GPU UUID, with its source, for the post-hoc export.
    (card,) = summary["calibration_by_uuid"].values()
    assert list(summary["calibration_by_uuid"]) == ["u0"]
    assert card["offsets_ticks"] == {"0": 0, "1": 10}
    assert card["uncertainty_ns"] == 5 and card["source"] == "test handshake probe"
    # Both warps start together after the calibrated subtraction: the +10-tick constant
    # is removed, and the timeline is the fixture's ordinary one.
    assert summary["per_gpu"][0]["kernel_window_us"] == [0.0, 2.0]
    (sm,) = summary["shown_in_figure"]["sm"][:1]
    answer = pipeline.export_trace(out, 0, Selection((sm,), None), None)
    made = Path(answer["path"])
    try:
        assert made.is_file() and made.parent != out
    finally:
        made.unlink(missing_ok=True)


@pytest.mark.parametrize(
    "change, match",
    [
        ({"timer_hz": 0}, "not a positive integer"),
        ({"timer_hz": -5}, "not a positive integer"),
        ({"timer_hz": "fast"}, "not a positive integer"),
        ({"timer_domain_offsets_ticks": None}, "no calibrated cross-domain offsets"),
        ({"timer_domain_offsets_ticks": {"0": 0}}, "no calibrated offset"),
        ({"timer_domain_offsets_ticks": {"0": 0, "1": "ten"}}, "domain-to-integer map"),
        ({"timer_domain_offsets_ticks": {"0": 0, "1": 10.5}}, "domain-to-integer map"),
        ({"timer_domain_offsets_ticks": {"0": False, "1": 10}}, "domain-to-integer map"),
        ({"timer_domain_offsets_ticks": {"0": 0, "1": True}}, "domain-to-integer map"),
        ({"timer_domain_offsets_ticks": {"zero": 0, "1": 10}}, "domain-to-integer map"),
    ],
)
def test_export_refuses_invalid_or_uncalibrated_timer_metadata(call, monkeypatch, change, match):
    """P1-3 / P0-1: an explicit invalid rate or incomplete calibration in the artifact's
    metadata refuses the post-hoc trace; only a truly missing timer_hz key defaults."""
    source, inputs, out = _multi_domain_call(call, monkeypatch)
    from weaveprof.backends.base import TimerCalibration
    from weaveprof.backends.nvidia import backend as nvidia

    monkeypatch.setattr(
        nvidia.Nvidia, "calibrate_timer_domains",
        lambda self, platform, env=None, *, work_dir=None: TimerCalibration(
            {0: 0, 1: 10}, 5, "test"
        ),
        raising=False,
    )
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code == ExitCode.PASS
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["env"].update(change)
    if "timer_domain_offsets_ticks" in change:
        # The legacy env view is the only calibration a pre-per-UUID artifact holds:
        # drop the per-card record so this reads as that artifact, not as a newer one
        # whose card entry would still answer for this GPU.
        del summary["calibration_by_uuid"]
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(Rejected) as refused:
        pipeline.export_trace(out, 0, Selection((3,), None), None)
    (problem,) = refused.value.problems
    assert problem.who == "user" and match in problem.what
    assert not list(Path().glob("trace.gpu0*"))


def test_export_defaults_the_rate_only_when_the_legacy_key_is_absent(call, monkeypatch):
    source, inputs, out = _multi_domain_call(call, monkeypatch)
    from weaveprof.backends.base import TimerCalibration
    from weaveprof.backends.nvidia import backend as nvidia

    monkeypatch.setattr(
        nvidia.Nvidia, "calibrate_timer_domains",
        lambda self, platform, env=None, *, work_dir=None: TimerCalibration(
            {0: 0, 1: 10}, 5, "test"
        ),
        raising=False,
    )
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code == ExitCode.PASS
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text())
    del summary["env"]["timer_hz"]  # a legacy artifact that truly lacks the key
    summary_path.write_text(json.dumps(summary))
    answer = pipeline.export_trace(out, 0, Selection((3,), None), None)
    made = Path(answer["path"])
    try:
        assert made.is_file()
    finally:
        made.unlink(missing_ok=True)


def test_the_working_directory_is_removed_and_nothing_lands_outside(call, tmp_path, monkeypatch):
    """The system's temporary directory is shared by everything on the machine, including
    another copy of this suite in another working tree: globbing it for `weaveprof-*`
    sees other people's directories come and go and fails on them. The call is given a
    temporary directory of this test's own instead, so what the glob finds is only ever
    what this call made."""
    source, inputs, out, _ = call
    private = tmp_path / "tmp"
    private.mkdir()
    monkeypatch.setattr(pipeline.tempfile, "tempdir", str(private))
    assert Path(pipeline.tempfile.gettempdir()) == private
    pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert list(private.glob("weaveprof-*")) == []
    assert not list(out.rglob("raw")) and not list(out.rglob("process-*"))


def footprint(root: Path) -> dict[str, tuple]:
    """Every path under `root`, with what a tree nobody touched keeps constant.

    Content as well as metadata, because the two miss different things: bytes written
    back unchanged move the mtime and are caught by that, and bytes changed while the
    mtime was put back are caught by the digest. The mode is in it because a directory
    of the caller's made private is a change to their tree even when nothing in it moved.
    """
    found = {}
    for path in sorted(root.rglob("*")):
        facts = path.stat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        found[str(path.relative_to(root))] = (
            path.is_dir(),
            facts.st_mode,
            facts.st_size,
            facts.st_mtime_ns,
            digest,
        )
    return found


def test_a_whole_call_leaves_the_source_and_the_input_directories_as_they_were(call):
    """Acceptance 5's first half, for the two directories the caller owns.

    The engine reads both of them and copies the source; neither is its to write in. What
    was missing was anyone looking afterwards. The suite had one test that `make_copy`
    does not write a source file's content - one layer of one of the two directories, in
    one refused branch - and nothing that compared either directory before a call with
    the same directory after one.

    The last two lines are a positive control and they run every run. Without them, a
    green here says the two snapshots were equal, which is also what a comparison with no
    sensitivity returns; with them, a green says the comparison was watching.
    """
    source, inputs, out, _ = call
    before_source, before_inputs = footprint(source), footprint(inputs)
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code == ExitCode.PASS
    assert footprint(source) == before_source, "the call wrote in the source directory"
    assert footprint(inputs) == before_inputs, "the call wrote in the input directory"
    (source / "k.cu").write_text(SOURCE + "// one byte more\n")
    assert footprint(source) != before_source, "the comparison above cannot see a change"


def test_an_original_that_does_not_build_is_the_agents_to_fix(call):
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"build": ["echo broken >&2; exit 2"]}))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert (result.code, result.who, result.read) == (
        ExitCode.AGENT_CAN_FIX,
        "agent",
        "feedback.json",
    )
    (problem,) = json.loads((out / "feedback.json").read_text())["problems"]
    assert (problem["check"], problem["action"]) == (Check.BUILD.value, Action.FIX_BUILD.value)
    assert "broken" in problem["measured"]["log_tail"]
    assert not (out / "summary.json").exists()


def test_a_build_command_not_found_is_the_users(call):
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"build": ["no-such-tool-anywhere"]}))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")


def test_overhead_beyond_the_limit_fails_with_feedback_and_keeps_no_records(call, monkeypatch):
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"env": {"INST_US": "130"}}))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.AGENT_CAN_FIX and result.failed == (Check.OVERHEAD,)
    feedback = json.loads((out / "feedback.json").read_text())
    assert feedback["problems"][0]["check"] == "overhead" and feedback["next"]
    assert (out / "summary.json").exists() and (out / "overview.png").exists()
    assert not (out / "records.bin").exists()


def test_hardware_asked_for_and_not_possible_runs_through_and_ends_with_code_2(call, monkeypatch):
    """No silent downgrade and no early stop: the software timeline and summary are
    written, no half-empty figure is drawn, and exit code 2 reports why hardware
    counters were unavailable."""
    source, inputs, out, _ = call
    why = "sudo is not available"

    def available(platform, mode):
        return False, why if mode == HardwareMode.SUDO else "no collector here"

    monkeypatch.setattr(pipeline.capture, "available", available)
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert Check.ENVIRONMENT in result.failed
    problems = json.loads((out / "feedback.json").read_text())["problems"]
    problem = next(p for p in problems if why in p["what"])
    assert problem["check"] == "environment"
    assert any("overview.png was not drawn" in p["what"] for p in problems)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["env"]["hardware"] == {"mode": "sudo"}
    assert summary["per_gpu"][0]["hardware"] == {"available": False, "why": f"not collected: {why}"}
    assert all(c["pass"] for c in summary["checks"].values())
    assert not (out / "overview.png").exists() and not (out / "records.bin").exists()
    assert any("overview.png was not drawn" in n for n in summary["notices"])


def test_hardware_off_says_so_and_changes_nothing(call):
    source, inputs, out, _ = call
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    hardware = json.loads((out / "summary.json").read_text())["per_gpu"][0]["hardware"]
    assert result.code == ExitCode.PASS
    assert hardware == {"available": False, "why": "not asked for (hardware off)"}


@pytest.mark.parametrize("mode", [HardwareMode.DIRECT, HardwareMode.SUDO])
def test_hardware_requested_without_a_curve_never_draws_the_figure(call, monkeypatch, mode):
    """A caller who asked for hardware counters gets no overview.png when the shown GPU
    has no aligned curve: figure.write is never called, and notices/feedback say why."""
    source, inputs, out, _ = call
    def available(platform, requested):
        return False, ("counters unavailable" if requested == mode else "no collector here")

    monkeypatch.setattr(pipeline.capture, "available", available)

    def never_write(*args, **kwargs):
        raise AssertionError("figure.write must not run without an aligned hardware curve")

    monkeypatch.setattr(pipeline.figure, "write", never_write)
    result = pipeline.profile(source, inputs, mode, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert not (out / "overview.png").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert any("overview.png was not drawn" in n for n in summary["notices"])
    assert "panel_c" not in summary["shown_in_figure"]
    feedback = json.loads((out / "feedback.json").read_text())
    refusal = next(p for p in feedback["problems"] if "overview.png was not drawn" in p["what"])
    assert refusal["who"] == "user" and refusal["measured"]["hardware_mode"] == mode.value
    assert "--hardware off" in feedback["next"]


def test_hardware_off_draws_the_software_figure_without_a_hardware_curve(call, monkeypatch):
    """Only an explicit --hardware off asks for the software-only picture: it is drawn,
    with hardware=None, and the call passes."""
    source, inputs, out, _ = call
    seen: list[dict] = []
    real_write = pipeline.figure.write

    def spy_write(*args, **kwargs):
        seen.append(dict(kwargs))
        return real_write(*args, **kwargs)

    monkeypatch.setattr(pipeline.figure, "write", spy_write)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.PASS, result.error
    assert (out / "overview.png").is_file() and seen[-1]["hardware"] is None


def test_a_stale_figure_is_removed_when_the_shown_gpu_has_no_hardware_curve(tmp_path):
    """A picture an earlier call left beside this call's summary would be read as this
    call's, so refusing the figure removes it."""
    artifacts = tmp_path / "art"
    artifacts.mkdir()
    stale = artifacts / "overview.png"
    stale.write_bytes(b"an earlier call's picture")
    probe = probe_format.ProbeSpec.model_validate(
        {
            "kernel": "k",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [{"name": "work", "file": "k.cu", "lines": [3, 4]}],
        }
    )
    one = pipeline._Call(
        tmp_path / "src", tmp_path / "in", HardwareMode.DIRECT, artifacts, tmp_path / "work"
    )
    problem = one._draw(
        [], probe, None, Selection(None, None), platforms.load("h20"),
        {"0": (None, {"available": False, "why": "no samples in the kernel window"})},
        chosen_gpu="0",
    )
    assert problem is not None and problem.who == "user"
    assert problem.measured["why"] == "no samples in the kernel window"
    assert not stale.exists()
    assert any("overview.png was not drawn" in n for n in one.notices)
    assert one.figure_next == pipeline.FIGURE_NO_HARDWARE_NEXT


def test_a_program_that_did_not_run_as_the_caller_is_refused(call):
    """The tested program must run as the caller, never elevated."""
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"env": {"UID_SHIFT": "1"}}))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    (problem,) = json.loads((out / "feedback.json").read_text())["problems"]
    assert problem["check"] == "environment" and "not as the caller" in problem["what"]
    assert not (out / "records.bin").exists()


def test_collected_hardware_is_placed_on_the_records_and_weighted_by_region(call, monkeypatch):
    """Run 6 with hardware: the samples come back with the trace (here made up: no
    collector), are placed on the records' axis, summarised per GPU and per region,
    and drawn; the call passes. The stand-in's warps run 0-2010 ns after the first."""
    import numpy as np

    from weaveprof.engine.model import CaptureData, HardwareData

    source, inputs, out, _ = call
    monkeypatch.setattr(pipeline.capture, "available", lambda platform, mode: (True, "here"))
    real_run = pipeline._Call._run

    seen_mark_calls: dict[str, tuple[int, int] | None] = {}

    def run(self, copy, spec, plan, name, platform, traced, original, mode=HardwareMode.OFF):
        seen_mark_calls[name] = plan.mark_calls
        processes, _ = real_run(self, copy, spec, plan, name, platform, False, original)
        if mode == HardwareMode.OFF:
            return processes, None
        (process,) = processes.values()
        k0 = 7_000_000
        # run6-record marks calls (3, 4): call 3 sits before k0, call 4 sits at [k0, k0+2010].
        kernels = np.zeros(
            2,
            [("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")],
        )
        kernels[0] = (process.result["pid"], 0, k0 - 10_000, k0 - 7_990, 0)
        kernels[1] = (process.result["pid"], 0, k0, k0 + 2010, 0)
        samples = np.zeros(21, [("time", "<i8"), ("tensor_active_pct", "<f8")])
        samples["time"] = k0 + np.arange(21) * 100
        samples["tensor_active_pct"] = 70.0
        hw = HardwareData("made up, 10 MHz", 10_000_000, {3: samples}, {3: "u0"}, ())
        return processes, CaptureData("made up", "3", kernels, ("k",), ("_Z1kPf",), hw)

    monkeypatch.setattr(pipeline._Call, "_run", run)
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert result.code == ExitCode.PASS, json.loads((out / "feedback.json").read_text())
    assert seen_mark_calls["run6-record"] == (3, 4)
    gpu = json.loads((out / "summary.json").read_text())["per_gpu"][0]
    hardware = gpu["hardware"]
    assert hardware["available"] and hardware["alignment_error_pct"] == 0.0
    assert hardware["samples_in_window"] == 21
    assert hardware["curves"] == {"tensor_active_pct": {"mean": 70.0, "peak": 70.0}}
    (phase,) = gpu["phases"]
    assert phase["hardware"] == {"tensor_active_pct": 70.0}
    assert (out / "overview.png").exists()


def test_a_bad_probe_json_is_reported_and_the_default_directory_used(call):
    source, inputs, _, _ = call
    (inputs / "probe.json").write_text("{")
    result = pipeline.profile(source, inputs, HardwareMode.OFF, None)
    assert result.code == ExitCode.AGENT_CAN_FIX
    assert Path(result.out).parent == paths.runs()
    assert Path(result.out).name.startswith("profile-")


def test_the_engines_own_failure_is_code_3_never_raised(call, monkeypatch):
    source, inputs, out, _ = call

    def broken(*args, **kwargs):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(pipeline.decode, "read_timeline", broken)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.INTERNAL and "disk on fire" in result.error
    feedback = json.loads((out / "feedback.json").read_text())  # also said in the directory
    assert feedback["code"] == 3 and "disk on fire" in feedback["problems"][0]["what"]


def test_a_number_outside_a_bound_the_engine_can_prove_is_code_3_with_its_numbers(
    call, monkeypatch
):
    """A violated internal arithmetic invariant ends the call with code 3 and diagnostics."""
    source, inputs, out, _ = call
    monkeypatch.setattr(pipeline.decode._statistics, "_time_of", lambda *args: 0.0)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.INTERNAL and result.who is None
    assert "Impossible" in result.error, result.error
    assert "a phase ran longer than the warps that ran it" in result.error
    # and the numbers: both sides, and what the whole was summed over
    assert "(work, 2 executions by warps 0-1): 2000 is more than 0" in result.error
    feedback = json.loads((out / "feedback.json").read_text())  # also said in the directory
    assert feedback["code"] == 3
    # and `next` is now the step's own sentence, not the outermost handler's: see below
    assert "broke a bound its own arithmetic proves" in feedback["next"]
    assert not (out / "summary.json").exists()  # so that message is all there is


def test_an_unexpected_error_says_the_error_and_claims_nothing_about_whose_fault_it_is(
    call, monkeypatch
):
    """The outermost handler catches anything, so it cannot know a cause. The exception's
    type and message are the only true thing it holds; the two verdicts it used to add
    are gone, and this test names them, because a defect that is a sentence is only
    fixed when that sentence is absent."""
    source, inputs, out, _ = call

    def broken(*args, **kwargs):
        raise RuntimeError("disk on fire")

    # Not `Impossible` any more: a bound the engine proves is reported by the step that
    # proved it, so it no longer reaches this handler (`except decode.Impossible` above).
    monkeypatch.setattr(pipeline.decode, "read_timeline", broken)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.INTERNAL
    feedback = json.loads((out / "feedback.json").read_text())
    what, then = feedback["problems"][0]["what"], feedback["next"]
    assert "this is not the input's fault" not in then and "not the input" not in then
    assert "the tool itself failed" not in what
    assert "RuntimeError" in what  # the exception's type, which is true
    assert "disk on fire" in what  # and its message


def test_an_unexpected_error_says_where_what_the_call_produced_is(call, monkeypatch):
    """Unlike the raw collection a `finally` removes (`capture.read`), the artifact
    directory is still there when anyone reads this, so `next` can send them to it."""
    source, inputs, out, _ = call

    def broken(*args, **kwargs):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(pipeline.decode, "read_timeline", broken)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.INTERNAL and result.out == str(out)
    feedback = json.loads((out / "feedback.json").read_text())
    assert str(out) in feedback["next"]
    assert out.is_dir()  # and it is there to be read


def test_a_bound_the_engine_proves_is_reported_by_the_step_that_proved_it(call, monkeypatch):
    """`Impossible` is the one exception where the engine does know the cause: a bound its
    own arithmetic proves cannot be broken by any input. So it is routed before the
    catch-all, and says what that handler may not.

    The assertion that "an error no step expected" is absent is not a wording check: that
    string occurs only in `_unexpected`, so its absence is what proves the new branch ran
    AND that it sits before `except Exception`. Put the branch after, and nothing else in
    this test would notice.
    """
    source, inputs, out, _ = call
    monkeypatch.setattr(pipeline.decode._statistics, "_time_of", lambda *args: 0.0)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.INTERNAL and result.who is None  # the keystone, kept
    feedback = json.loads((out / "feedback.json").read_text())
    problem, then = feedback["problems"][0], feedback["next"]
    assert "an error no step expected" not in problem["what"]  # the catch-all's own words
    assert "an error no step expected" not in then
    assert "broke a bound its own arithmetic proves" in then  # the step's own sentence
    assert "changing the input will not help" in then.lower()  # which it may say, and does
    assert "a phase ran longer than the warps that ran it" in problem["what"]
    assert problem["measured"]["bound"] == "at_most"  # the derivation, as numbers
    assert problem["measured"]["part"] > problem["measured"]["whole"]
    assert problem["measured"]["slack"] == 1e-6


def _runner_that(**outcome) -> object:
    """Stands in for `runner.run`: leaves the launcher's file behind, so the collection is
    looked for, and reports the outcome the test asks for. Nothing of nsys is needed --
    `capture.available` is faked too, which is what turns `traced` on and is the only way
    this seam is reachable at all (without it the collection is never read and the run's
    own outcome is asked anyway, which is why none of this was covered)."""

    def run(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        raw = out_dir / pipeline.capture.RAW_DIR
        raw.mkdir(parents=True, exist_ok=True)
        (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")  # and no collect* report
        log = out_dir / "run.log"
        log.write_text("what the run wrote\n")
        return RunOutcome(
            exit_code=outcome.get("exit_code", 1),
            started=outcome.get("started", True),
            timed_out=outcome.get("timed_out", False),
            queued_s=0.0,
            ran_s=0.0,
            processes=outcome.get("processes", ({"pid": 1},)),
            log=log,
        )

    return run


@pytest.mark.parametrize(
    ("outcome", "said"),
    [
        ({"timed_out": True, "exit_code": None}, "ran longer than run.json's timeout_s"),
        ({"started": False, "exit_code": 7}, "the program never started"),
        ({"exit_code": 0, "processes": ({"pid": 1, "error": "the device said no"},)},
         "the program reported an error: the device said no"),
        ({"exit_code": 9, "processes": ()}, "no process called wp.run"),
        ({"exit_code": 3}, "exited 3"),
    ],
    ids=["timed_out", "never_started", "process_error", "no_process", "exited"],
)
def test_the_run_is_asked_before_the_collection_is_read(call, monkeypatch, outcome, said):
    """All five of `_run_failed`'s sentences, each against a collection that cannot be read.

    The engine can work out why the run failed, and that sentence used to be unreachable:
    reading the collection came first, and whatever it raised left this method before the
    run's own outcome was ever looked at. The failure of the collection is a consequence of
    the run failing, and a consequence was being reported as the only fact there was.
    """
    source, inputs, out, _ = call
    monkeypatch.setattr(pipeline.capture, "available", lambda *a, **k: (True, "a fake collector"))
    monkeypatch.setattr(pipeline.runner, "run", _runner_that(**outcome))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    # and it is the agent's to fix: run1-orig is the original, so run.json is the place
    assert result.code == ExitCode.AGENT_CAN_FIX
    feedback = json.loads((out / "feedback.json").read_text())
    what = feedback["problems"][0]["what"]
    assert said in what, what
    # and not the consequence, nor the catch-all: both are what came out before
    assert "the collector left no report" not in what
    assert "the tool itself failed" not in what
    assert "an error no step expected" not in what


def test_a_collection_that_cannot_be_read_is_still_reported_when_the_run_was_fine(
    call, monkeypatch
):
    """The other half of the order: holding the collection's failure must not swallow it.
    A run that finished cleanly leaves nothing better to say, so that failure is the
    failure. Green before this change as well -- it gates the hold, not the order."""
    source, inputs, out, _ = call
    monkeypatch.setattr(pipeline.capture, "available", lambda *a, **k: (True, "a fake collector"))
    monkeypatch.setattr(pipeline.runner, "run", _runner_that(exit_code=0))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.STOP  # not the agent's: nothing in its files changes this
    feedback = json.loads((out / "feedback.json").read_text())
    what = feedback["problems"][0]["what"]
    assert "the collector left no report" in what, what


def test_clean_empties_the_default_directory_only(private_runs):
    runs = private_runs
    (runs / "a").mkdir(parents=True)
    (runs / "a" / "summary.json").write_text("x" * 10)
    (runs / "b.txt").write_text("y" * 5)
    assert pipeline.clean() == (15, None)
    assert runs.is_dir() and not list(runs.iterdir())


def test_gpus_used_lists_each_physical_gpu_once_and_each_runs_gpus(tmp_path):
    """Physical GPUs are deduplicated across runs while splitting timing vs count/record moves."""

    def run(*buses):
        return {
            str(i): checks.Process(tmp_path, {"device": {"ordinal": i, "uuid": b, "pci_bus": b}})
            for i, b in enumerate(buses)
        }

    cards, by_run, timing_moved, other_moved = pipeline._gpus_used(
        {1: run("7E", "C6"), 4: run("C6", "A3")}
    )
    assert timing_moved and not other_moved
    assert cards == [{"uuid": b, "pci_bus": b} for b in ("7E", "A3", "C6")]  # 3 GPUs, not 4
    assert by_run == {"1": ["7E", "C6"], "4": ["C6", "A3"]}
    _, _, timing_moved, other_moved = pipeline._gpus_used({1: run("C6", "09"), 4: run("C6", "09")})
    assert not timing_moved and not other_moved


def test_a_secret_the_program_prints_never_stays_in_the_artifacts(call, monkeypatch):
    """Secret values printed into logs are replaced by names without changing exit code."""
    source, inputs, out, _ = call
    value = "s3cr3t-v4lue-0123456789"
    monkeypatch.setenv("SOME_API_KEY", value)
    program = (inputs / "run_once.py").read_text()
    (inputs / "run_once.py").write_text(f"print('the key is {value}')\n" + program)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert (result.code, result.who, result.read) == (ExitCode.PASS, None, "summary.json")
    # Every file but the records, and the value is in none of them. Said about this
    # sweep rather than left to be assumed: the Perfetto trace is among the files it
    # reads and is one it **cannot** fail on, because its bytes are compressed - so this
    # line covers the text artifacts, and `test_runner.py`'s
    # `test_mask_cannot_see_into_the_two_largest_files_a_call_keeps` is where the two it
    # cannot answer for are pinned. A sweep that silently includes a file where it can
    # never fail is the shape of a check read as covering more than it does.
    kept = [p for p in out.rglob("*") if p.is_file() and p.suffix != ".bin"]
    assert not any(value.encode() in p.read_bytes() for p in kept)
    squeezed = [p for p in kept if p.suffix == ".gz"]
    assert squeezed, "the trace is one of the files above, and the reason this is said"
    assert "[SOME_API_KEY removed]" in (out / "logs" / "run1-orig.log").read_text()
    feedback = json.loads((out / "feedback.json").read_text())
    (problem,) = feedback["problems"]
    assert feedback["code"] == ExitCode.PASS
    assert (problem["check"], problem["who"]) == ("environment", "user")
    assert problem["measured"]["names"] == ["SOME_API_KEY"]
    assert "logs/run1-orig.log" in problem["measured"]["files"]
    assert value not in (out / "feedback.json").read_text()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["code"] == ExitCode.PASS
    assert any("SOME_API_KEY" in n and "not affected" in n for n in summary["notices"])


def test_the_engines_own_error_text_is_masked_too(call, monkeypatch):
    source, inputs, out, _ = call
    value = "an0ther-s3cret-value"
    monkeypatch.setenv("OTHER_TOKEN", value)

    def broken(*args, **kwargs):
        raise RuntimeError(f"could not open {value}")

    monkeypatch.setattr(pipeline.decode, "read_timeline", broken)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.INTERNAL and "[OTHER_TOKEN removed]" in result.error
    assert value not in (out / "feedback.json").read_text()


def test_a_callers_existing_directory_keeps_its_permissions(call):
    """An empty caller directory is used as-is; a non-empty one gets a subdirectory."""
    source, inputs, out, _ = call
    out.mkdir()
    out.chmod(0o755)
    pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert (out / "feedback.json").exists() and (out.stat().st_mode & 0o777) == 0o755
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert Path(result.out).parent == out and Path(result.out).name.startswith("k-")


def test_a_figure_that_cannot_be_drawn_leaves_the_summary_and_does_not_pass(call, monkeypatch):
    """A figure failure still writes the summary but exits code 2 (`who: user`)."""
    source, inputs, out, _ = call

    def broken(*args, **kwargs):
        raise MemoryError("no room for the picture")

    monkeypatch.setattr(pipeline.figure, "write", broken)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert result.failed == ()  # not a check: nothing the five of them measured failed
    assert not (out / "overview.png").exists()

    summary = json.loads((out / "summary.json").read_text())
    assert summary["code"] == ExitCode.STOP
    assert all(check["pass"] for check in summary["checks"].values())  # they did pass
    assert any("figure could not be drawn" in n for n in summary["notices"])
    assert any("logs/figure.log" in n for n in summary["notices"])

    # Every verdict surface agrees on ExitCode.STOP while keeping `failed` empty.
    assert result.read == "feedback.json"
    feedback = json.loads((out / "feedback.json").read_text())
    assert feedback["code"] == ExitCode.STOP
    (problem,) = [p for p in feedback["problems"] if "figure" in p["what"]]
    assert problem["who"] == "user" and problem["measured"]["traceback"] == "logs/figure.log"
    assert "changing the input will not help" in feedback["next"]


def test_a_figure_that_cannot_be_drawn_is_the_same_verdict_at_the_command_line(
    call, monkeypatch, capsys
):
    """The last place a verdict appears: the process's exit status, and the one line the
    command line prints. The old engine's lesson, from its own main branch, is that a
    missing artifact must not read as a pass in any of the places that report one
    (ef5e060, test_m2b_nsys_capture_failure_without_overview_png_fails_in_all_four_places)."""
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.figure, "write", lambda *a, **k: (_ for _ in ()).throw(MemoryError("no room"))
    )
    status = cli.main(
        ["profile", str(source), str(inputs), "--hardware", "off", "--out", str(out)]
    )
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert status == printed["code"] == ExitCode.STOP
    assert printed["who"] == "user" and printed["read"] == "feedback.json"


def test_a_failed_figure_keeps_the_whole_traceback_and_the_records(call, monkeypatch):
    """A figure crash writes the full traceback to logs/figure.log and retains records.bin."""
    source, inputs, out, _ = call

    def recurses(*args, **kwargs):
        def deeper(n):
            return deeper(n + 1)

        deeper(0)

    monkeypatch.setattr(pipeline.figure, "write", recurses)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.STOP
    written = (out / "logs" / "figure.log").read_text()
    # What identifies a runaway recursion: the error, the function it is in, and the line
    # Python prints instead of the thousand repeated frames. On the GPU box the same three
    # named matplotlib's own Path.__deepcopy__ in the first few frames.
    assert "RecursionError" in written
    assert "in deeper" in written and "Previous line repeated" in written
    assert (out / "records.bin").is_file()  # kept although the code is not 0
    files = json.loads((out / "summary.json").read_text())["files"]
    assert files["records.bin"] == (out / "records.bin").stat().st_size


def test_the_summary_says_how_big_each_file_is_and_where_they_all_are(call):
    """UI 4.2 asks for each file's size and they were not there at all. That is what
    makes "the big files are on that machine, here is the path" something the artifacts
    say for themselves; the path of any one of them is `dir` and its name.

    And summary.json's own `files` is not the whole list, which is the thing the next
    reader will get wrong: it is written before summary.json and feedback.json exist. The
    complete list is the result's own `files` (UI 3.2), taken at the end of the call.

    Three of its keys are not files: where the artifacts are, on which machine, and what
    the Perfetto file covers (UI 4.3's shape, 4.5's field).
    """
    source, inputs, out, _ = call
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    files = json.loads((out / "summary.json").read_text())["files"]
    assert files["dir"] == str(out) and files["host"]
    for name, size in files.items():
        if name in ("host", "dir", "trace_covers"):
            continue
        assert size == (out / name).stat().st_size  # `dir` + the name is where it is
    assert files["overview.png"] > 0 and files["records.bin"] > 0
    assert "summary.json" not in files and "feedback.json" not in files
    assert result.files["summary.json"] > 0  # the complete list, taken at the end


def test_platform_detection_supports_multiple_platforms_and_reports_unknown(call, monkeypatch):
    """_platform() delegates to platforms.detect(): works across B300/B200/H20 and cleanly
    stops with code 2 when no platform description matches the machine."""
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline,
        "detect_platform",
        lambda: Detection(
            platform=platforms.load("b300"),
            why="matched B300",
            known=("B200", "B300", "H20"),
            gpus=(),
        ),
    )
    passed = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert passed.code == ExitCode.PASS, passed.error
    summary = json.loads((out / "summary.json").read_text())
    assert summary["env"]["device"] == "B300" and summary["env"]["sm_count"] == 160

    monkeypatch.setattr(
        pipeline,
        "detect_platform",
        lambda: Detection(
            platform=None,
            why="no device description matches this GPU",
            known=("B200", "B300", "H20"),
            gpus=(),
        ),
    )
    missing = pipeline.profile(source, inputs, HardwareMode.OFF, out.parent / "out-unknown")
    assert (missing.code, missing.who) == (ExitCode.STOP, "user")
    (problem,) = json.loads((Path(missing.out) / "feedback.json").read_text())["problems"]
    assert problem["check"] == "environment"
    assert "no device description matches this GPU" in problem["what"]


def test_sudo_mode_passes_sudo_cleanup_true_to_capture_read(call, monkeypatch):
    """Run 6 under HardwareMode.SUDO forwards sudo_cleanup=True to capture.read(),
    while ordinary traced runs (runs 1, 3, 4, 5) forward sudo_cleanup=False."""
    import numpy as np

    from weaveprof.engine.model import CaptureData, HardwareData

    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode in (HardwareMode.OFF, HardwareMode.SUDO), "ready"),
    )
    prefixes = {}

    def remember_prefix(platform, mode, trace_only, out_dir, **kwargs):
        prefixes[out_dir.name] = (mode, trace_only)
        return []

    monkeypatch.setattr(pipeline.capture, "command_prefix", remember_prefix)
    real_runner_run = pipeline.runner.run
    seen_cleanup: list[tuple[str, bool]] = []
    traced_runs = {"run1-orig", "run3-inst", "run4-inst", "run5-orig", "run6-record"}

    def fake_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name in traced_runs:
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def fake_read(platform, out_dir, sudo_cleanup=False):
        seen_cleanup.append((out_dir.name, sudo_cleanup))
        (proc_dir,) = out_dir.glob("process-*")
        pid = json.loads((proc_dir / "result.json").read_text())["pid"]
        dtype = [
            ("pid", "<i8"),
            ("device", "<i8"),
            ("start", "<i8"),
            ("end", "<i8"),
            ("name", "<i8"),
        ]
        if out_dir.name == "run6-record":
            k0 = 7_000_000
            kernels = np.zeros(2, dtype)
            # Call 3 (warmup mark) + Call 4 (recorded steady-state launch).
            kernels[0] = (pid, 0, k0 - 200_000, k0 - 200_000 + 2010, 0)
            kernels[1] = (pid, 0, k0, k0 + 2010, 0)
            samples = np.zeros(21, [("time", "<i8"), ("tensor_active_pct", "<f8")])
            samples["time"] = k0 + np.arange(21) * 100
            samples["tensor_active_pct"] = 50.0
            hw = HardwareData("fake, 10 MHz", 10_000_000, {0: samples}, {0: "u0"}, ())
            return CaptureData("fake", "0", kernels, ("k",), ("_Z1kPf",), hw)
        kernels = np.zeros(pipeline.TIMED, dtype)
        for i in range(pipeline.TIMED):
            start = 1_000_000 + i * 200_000
            kernels[i] = (pid, 0, start, start + 100_000, 0)
        return CaptureData("fake", "0", kernels, ("k",), ("_Z1kPf",), None)

    monkeypatch.setattr(pipeline.runner, "run", fake_runner_run)
    monkeypatch.setattr(pipeline.capture, "read", fake_read)
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert result.code == ExitCode.PASS, result.error
    assert prefixes == {
        name: (HardwareMode.SUDO, name != "run6-record") for name in traced_runs
    }
    assert seen_cleanup == [
        ("run1-orig", False),
        ("run3-inst", False),
        ("run4-inst", False),
        ("run5-orig", False),
        ("run6-record", True),
    ]


def test_sudo_run6_failure_falls_back_to_software_timeline_with_code_2(call, monkeypatch):
    """If run 6 fails under HardwareMode.SUDO, pipeline retries run 6 without hardware,
    produces the software summary but no overview.png, and exits code 2 (`who: user`)."""
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.SUDO, "sudo ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run

    def fail_run6(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        if out_dir.name == "run6-record":
            out_dir.mkdir(parents=True, exist_ok=True)
            log = out_dir / "run.log"
            log.write_text("sudo: a password is required\n")
            return RunOutcome(
                exit_code=1,
                started=False,
                timed_out=False,
                queued_s=0.0,
                ran_s=0.0,
                processes=(),
                log=log,
            )
        return real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)

    monkeypatch.setattr(pipeline.runner, "run", fail_run6)
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["per_gpu"][0]["hardware"]["available"] is False
    assert "run 6 with the hardware counters failed" in summary["per_gpu"][0]["hardware"]["why"]
    assert not (out / "overview.png").exists()


@pytest.mark.parametrize("mode", [HardwareMode.SUDO, HardwareMode.DIRECT])
def test_hardware_export_failure_falls_back_once_to_software_timeline(call, monkeypatch, mode):
    """When run 6's tested program succeeds (exit 0) but collector export/read fails,
    raw is cleaned up, pipeline falls back once to the software timeline, keeps the
    reason and summary, draws no figure without Panel A, and returns code 2."""
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, requested: (requested == mode, "hw ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run
    real_cleanup = pipeline.capture._cleanup_raw
    seen_runs: list[str] = []
    cleanup_calls: list[tuple[Path, Path, bool]] = []
    run6_raw: list[Path] = []

    def fake_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        seen_runs.append(out_dir.name)
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name == "run6-record":
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
            run6_raw.append(raw)
        return outcome

    def spy_cleanup(raw_dir, out_dir, sudo_cleanup):
        cleanup_calls.append((raw_dir, out_dir, sudo_cleanup))
        return real_cleanup(raw_dir, out_dir, sudo_cleanup)

    def fail_export(self, raw_dir, platform, visible_devices, devices=(), targets=()):
        raise subprocess.CalledProcessError(1, ["export"], stderr=b"export boom\n")

    monkeypatch.setattr(pipeline.runner, "run", fake_runner_run)
    monkeypatch.setattr(pipeline.capture, "_cleanup_raw", spy_cleanup)
    monkeypatch.setattr(Nvidia, "read", fail_export)

    result = pipeline.profile(source, inputs, mode, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert seen_runs[-2:] == ["run6-record", "run6-record-again"]
    assert len(cleanup_calls) == 1
    assert cleanup_calls[0] == (run6_raw[0], run6_raw[0].parent, mode == HardwareMode.SUDO)
    assert not run6_raw[0].exists()
    summary = json.loads((out / "summary.json").read_text())
    hw_block = summary["per_gpu"][0]["hardware"]
    assert hw_block["available"] is False
    assert "CalledProcessError" in hw_block["why"] and "export boom" in hw_block["why"]
    assert not (out / "overview.png").exists()
    feedback = json.loads((out / "feedback.json").read_text())
    assert feedback["code"] == 2
    hw_problem = next(p for p in feedback["problems"] if p["check"] == "environment")
    assert hw_problem["measured"]["error"] == "CalledProcessError"
    assert hw_problem["measured"]["exit"] == 1


def test_hardware_export_fallback_retries_at_most_once(call, monkeypatch):
    """If the software-timeline fallback (`run6-record-again`) also fails, pipeline stops
    without retrying a third time."""
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, requested: (requested == HardwareMode.SUDO, "sudo ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run
    seen_runs: list[str] = []

    def fake_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        seen_runs.append(out_dir.name)
        if out_dir.name == "run6-record-again":
            out_dir.mkdir(parents=True, exist_ok=True)
            log = out_dir / "run.log"
            log.write_text("fallback crashed\n")
            return RunOutcome(1, True, False, 0.0, 0.0, (), log)
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name == "run6-record":
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def fail_export(self, raw_dir, platform, visible_devices, devices=(), targets=()):
        raise subprocess.CalledProcessError(1, ["export"])

    monkeypatch.setattr(pipeline.runner, "run", fake_runner_run)
    monkeypatch.setattr(Nvidia, "read", fail_export)

    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert [name for name in seen_runs if name.startswith("run6-")] == [
        "run6-record",
        "run6-record-again",
    ]


def test_hardware_read_internal_error_does_not_fallback_and_returns_code_3(call, monkeypatch):
    """Unexpected internal errors during hardware read are not mistaken for recoverable
    export failures: raw is still cleaned up, no fallback runs, and exit code is 3."""
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, requested: (requested == HardwareMode.SUDO, "sudo ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run
    real_cleanup = pipeline.capture._cleanup_raw
    seen_runs: list[str] = []
    cleanup_calls: list[tuple[Path, Path, bool]] = []

    def fake_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        seen_runs.append(out_dir.name)
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name == "run6-record":
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def spy_cleanup(raw_dir, out_dir, sudo_cleanup):
        cleanup_calls.append((raw_dir, out_dir, sudo_cleanup))
        return real_cleanup(raw_dir, out_dir, sudo_cleanup)

    def internal_bug(self, raw_dir, platform, visible_devices, devices=(), targets=()):
        raise RuntimeError("internal decoder bug")

    monkeypatch.setattr(pipeline.runner, "run", fake_runner_run)
    monkeypatch.setattr(pipeline.capture, "_cleanup_raw", spy_cleanup)
    monkeypatch.setattr(Nvidia, "read", internal_bug)

    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert result.code == ExitCode.INTERNAL and "internal decoder bug" in result.error
    assert seen_runs[-1] == "run6-record"
    assert len(cleanup_calls) == 1 and cleanup_calls[0][2] is True


@pytest.mark.parametrize("failure_point", ["runner", "keep_log", "collector_used"])
@pytest.mark.parametrize(
    ("mode", "expected_sudo"),
    [
        (HardwareMode.SUDO, True),
        (HardwareMode.OFF, False),
        (HardwareMode.DIRECT, False),
    ],
)
def test_raw_dir_is_cleaned_when_runner_log_or_metadata_fails(
    call, monkeypatch, failure_point, mode, expected_sudo
):
    """When runner.run, log retention, or collector_used raises after raw/ exists,
    scoped cleanup still runs, preserves the primary error, and never escalates
    cleanup for non-sudo runs."""
    source, inputs, out, _ = call
    target_run = "run1-orig" if mode == HardwareMode.OFF else "run6-record"
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, requested: (requested == mode, "ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run
    real_keep = pipeline._Call._keep
    real_cleanup = pipeline.capture._cleanup_raw
    cleanup_calls: list[tuple[Path, Path, bool]] = []
    read_calls: list[Path] = []
    target_raw: list[Path] = []

    def fake_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        if out_dir.name == target_run:
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
            target_raw.append(raw)
            if failure_point == "runner":
                raise ValueError("invalid process result")
        return real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)

    def fake_keep(self, log, name):
        if failure_point == "keep_log" and name == f"{target_run}.log":
            raise OSError("cannot keep log")
        return real_keep(self, log, name)

    def fake_collector_used(platform, out_dir):
        if failure_point == "collector_used" and out_dir.name == target_run:
            raise ValueError("bad metadata")
        return None

    def spy_cleanup(raw_dir, out_dir, sudo_cleanup):
        cleanup_calls.append((raw_dir, out_dir, sudo_cleanup))
        return real_cleanup(raw_dir, out_dir, sudo_cleanup)

    def spy_read(platform, out_dir, sudo_cleanup=False):
        read_calls.append(out_dir)
        raise AssertionError("capture.read should not have been reached")

    monkeypatch.setattr(pipeline.runner, "run", fake_runner_run)
    monkeypatch.setattr(pipeline._Call, "_keep", fake_keep)
    monkeypatch.setattr(pipeline.capture, "collector_used", fake_collector_used)
    monkeypatch.setattr(pipeline.capture, "_cleanup_raw", spy_cleanup)
    monkeypatch.setattr(pipeline.capture, "read", spy_read)

    result = pipeline.profile(source, inputs, mode, out)
    expected_msg = {
        "runner": "invalid process result",
        "keep_log": "cannot keep log",
        "collector_used": "bad metadata",
    }[failure_point]
    assert result.code == ExitCode.INTERNAL and expected_msg in result.error
    assert read_calls == []
    assert cleanup_calls == [(target_raw[0], target_raw[0].parent, expected_sudo)]
    assert not target_raw[0].exists()


def test_cleanup_error_in_finally_does_not_mask_primary_error(call, monkeypatch):
    """If scoped cleanup itself raises in _run()'s finally block, the primary failure is kept."""
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, requested: (requested == HardwareMode.SUDO, "sudo ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run

    def fake_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        if out_dir.name == "run6-record":
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
            raise ValueError("primary runner failure")
        return real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)

    def broken_cleanup(raw_dir, out_dir, sudo_cleanup):
        raise RuntimeError("cleanup exploded")

    monkeypatch.setattr(pipeline.runner, "run", fake_runner_run)
    monkeypatch.setattr(pipeline.capture, "_cleanup_raw", broken_cleanup)

    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert result.code == ExitCode.INTERNAL
    assert "primary runner failure" in result.error
    assert "cleanup exploded" not in result.error


def test_hardware_alignment_matches_by_uuid_without_leaking_across_gpus(monkeypatch):
    """Single-sample fallback only applies to a single device lacking UUID identity;
    multi-GPU runs or explicit UUID mismatches report missing metrics instead."""
    monkeypatch.setattr(pipeline.capture, "profiled_windows", lambda *a: [(10, 30)])
    monkeypatch.setattr(
        pipeline.decode, "align_hardware", lambda tl, win, samples, src, **kw: (samples, {})
    )
    probe = SimpleNamespace(launch=0)

    def run_hw(uuids_by_proc, hw_uuids):
        fake_call = object.__new__(pipeline._Call)
        fake_call.hardware = HardwareMode.DIRECT
        procs = {
            str(i): SimpleNamespace(result={"pid": 11 + i, "device": {"uuid": u}})
            for i, u in enumerate(uuids_by_proc)
        }
        hw = SimpleNamespace(
            uuids=hw_uuids, samples={0: "samples-A"}, source="mock",
            frequency_hz=50000, resolution="time_series",
        )
        return fake_call._hardware(
            (procs, SimpleNamespace(hardware=hw)),
            "k",
            dict.fromkeys(procs),
            probe,
            None,
        )

    # Multi-GPU with only GPU 0's samples: GPU 1 must report missing, not reuse GPU 0.
    two_gpu = run_hw(("aaaa", "bbbb"), {0: "aaaa"})
    assert two_gpu["0"] == ("samples-A", {})
    assert two_gpu["1"][0] is None and two_gpu["1"][1]["available"] is False
    assert two_gpu["1"][1]["not_collected"] is True

    # Single GPU with explicit UUID mismatch: must report missing.
    mismatch = run_hw(("bbbb",), {0: "aaaa"})
    assert mismatch["0"][0] is None and mismatch["0"][1]["available"] is False
    assert mismatch["0"][1]["not_collected"] is True

    # Single GPU without UUID identity: fallback to the sole sample set is allowed.
    no_id = run_hw(("",), {0: "aaaa"})
    assert no_id["0"] == ("samples-A", {})


def _make_hw_capture(
    pids_and_uuids: list[tuple[int, str]],
    freq_hz: int,
    *,
    in_window: bool = True,
    sampled_indices: set[int] | None = None,
):
    """Build a synthetic CaptureData with per-GPU kernel windows and hardware samples."""
    import numpy as np

    from weaveprof.engine.model import CaptureData, HardwareData

    k0 = 7_000_000
    k_dtype = [
        ("pid", "<i8"),
        ("device", "<i8"),
        ("start", "<i8"),
        ("end", "<i8"),
        ("name", "<i8"),
    ]
    kernels = np.zeros(len(pids_and_uuids), k_dtype)
    for i, (pid, _) in enumerate(pids_and_uuids):
        kernels[i] = (pid, i, k0, k0 + 2010, 0)
    samples_by_idx = {}
    uuids_by_idx = {}
    for i, (_, uuid) in enumerate(pids_and_uuids):
        if sampled_indices is not None and i not in sampled_indices:
            continue
        samples = np.zeros(21, [("time", "<i8"), ("tensor_active_pct", "<f8")])
        # In-window spans [k0, k0 + 2000]; out-of-window sits well before k0 (ring overflow).
        samples["time"] = (k0 if in_window else k0 - 1_000_000) + np.arange(21) * 100
        samples["tensor_active_pct"] = 60.0
        samples_by_idx[i] = samples
        uuids_by_idx[i] = uuid
    hw = HardwareData(
        f"fake, {freq_hz} Hz", freq_hz, samples_by_idx, uuids_by_idx, ()
    )
    return CaptureData("fake", "0", kernels, ("k",), ("_Z1kPf",), hw)


def test_draw_forwards_publication_metadata_to_figure_write(call, monkeypatch):
    """_draw() forwards curves, device_name, arch (with platform fallback), hw_freq_hz,
    and n_gpus to figure.write() for both hardware-off and hardware-on calls."""
    source, inputs, out, _ = call
    captured: list[dict] = []
    real_write = pipeline.figure.write

    def spy_write(*args, **kwargs):
        captured.append(dict(kwargs))
        return real_write(*args, **kwargs)

    monkeypatch.setattr(pipeline.figure, "write", spy_write)

    # 1. Hardware OFF: curves/device_name/arch/n_gpus forwarded, hw_freq_hz is None.
    res_off = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert res_off.code == ExitCode.PASS, res_off.error
    h20 = platforms.load("h20")
    assert captured[-1]["curves"] == h20.curves
    assert captured[-1]["device_name"] == "H20"
    assert captured[-1]["arch"] == "sm_90a"
    assert captured[-1]["hw_freq_hz"] is None
    assert captured[-1]["n_gpus"] == 1

    # 2. Hardware ON with empty kernel.arch: arch falls back to platform.archs[0],
    # and hw_freq_hz carries actual capture frequency.
    real_compiled = checks.compiled_kernel

    def empty_arch(orig_bins, inst_bins, plan, platform, **kwargs):
        o, i = real_compiled(orig_bins, inst_bins, plan, platform, **kwargs)
        return o, Instance(i.file, i.name, "", i.registers, i.shared, i.instructions, i.probes)

    monkeypatch.setattr(checks, "compiled_kernel", empty_arch)
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.DIRECT, "hw ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run

    def fake_runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name == "run6-record":
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def fake_read(platform, out_dir, sudo_cleanup=False):
        (proc_dir,) = out_dir.glob("process-*")
        pid = json.loads((proc_dir / "result.json").read_text())["pid"]
        return _make_hw_capture([(pid, "u0")], 50000, in_window=True)

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.capture, "read", fake_read)
    res_on = pipeline.profile(source, inputs, HardwareMode.DIRECT, out.parent / "out-on")
    assert res_on.code == ExitCode.PASS, res_on.error
    assert captured[-1]["curves"] == h20.curves
    assert captured[-1]["device_name"] == "H20"
    assert captured[-1]["arch"] == h20.archs[0]
    assert captured[-1]["hw_freq_hz"] == 50000
    assert captured[-1]["n_gpus"] == 1


def test_high_freq_missed_window_retries_once_at_secondary_freq_and_passes(call, monkeypatch):
    """When run6-record samples at > secondary_hz and misses the kernel window
    (samples_in_window == 0), pipeline retries once at metric_frequency_secondary_hz,
    records a notice, updates hw_freq_hz to 20000, and exits code 0."""
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.SUDO, "sudo ready"),
    )
    prefix_calls: list[tuple[str, int | None]] = []

    def spy_prefix(platform, mode, trace_only, out_dir, freq_override_hz=None):
        prefix_calls.append((out_dir.name, freq_override_hz))
        return []

    real_runner_run = pipeline.runner.run
    seen_runs: list[str] = []

    def fake_runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        seen_runs.append(out_dir.name)
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name in ("run6-record", "run6-record-lowfreq"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def fake_read(platform, out_dir, sudo_cleanup=False):
        (proc_dir,) = out_dir.glob("process-*")
        pid = json.loads((proc_dir / "result.json").read_text())["pid"]
        if out_dir.name == "run6-record":
            return _make_hw_capture([(pid, "u0")], 200000, in_window=False)
        return _make_hw_capture([(pid, "u0")], 20000, in_window=True)

    draw_kwargs: list[dict] = []
    real_write = pipeline.figure.write

    def spy_write(*args, **kwargs):
        draw_kwargs.append(dict(kwargs))
        return real_write(*args, **kwargs)

    monkeypatch.setattr(pipeline.capture, "command_prefix", spy_prefix)
    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.capture, "read", fake_read)
    monkeypatch.setattr(pipeline.figure, "write", spy_write)

    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert result.code == ExitCode.PASS, result.error
    assert [n for n in seen_runs if n.startswith("run6-")] == [
        "run6-record",
        "run6-record-lowfreq",
    ]
    assert prefix_calls == [("run6-record", None), ("run6-record-lowfreq", 20000)]
    summary = json.loads((out / "summary.json").read_text())
    assert any(
        "200000 Hz" in n and "retried once at 20000 Hz" in n for n in summary["notices"]
    )
    assert summary["per_gpu"][0]["hardware"]["available"] is True
    assert draw_kwargs[-1]["hw_freq_hz"] == 20000


def test_capture_and_low_freq_retry_decode_through_one_path(call, monkeypatch):
    """The first capture and the low-frequency retry read timelines, recorded windows and
    hardware rows through the same helper, over the same GPU labels, so the two cannot
    drift apart."""
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.SUDO, "sudo ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run

    def fake_runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name in ("run6-record", "run6-record-lowfreq"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def fake_read(platform, out_dir, sudo_cleanup=False):
        (proc_dir,) = out_dir.glob("process-*")
        pid = json.loads((proc_dir / "result.json").read_text())["pid"]
        low = out_dir.name == "run6-record-lowfreq"
        return _make_hw_capture([(pid, "u0")], 20000 if low else 200000, in_window=low)

    real_decode = pipeline._Call._decode_recording_run
    decoded: list[dict] = []

    def spy_decode(self, run6, *args, **kwargs):
        timelines, windows, rows = real_decode(self, run6, *args, **kwargs)
        assert set(timelines) == set(rows) and set(windows) <= set(timelines)
        decoded.append(
            {
                "gpus": sorted(timelines),
                "available": [r[1].get("available") for _, r in sorted(rows.items())],
            }
        )
        return timelines, windows, rows

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.capture, "read", fake_read)
    monkeypatch.setattr(pipeline._Call, "_decode_recording_run", spy_decode)
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert result.code == ExitCode.PASS, result.error
    assert len(decoded) == 2
    assert decoded[0]["gpus"] == decoded[1]["gpus"] == ["0"]
    assert decoded[0]["available"] == [False]  # 200 kHz missed the window
    assert decoded[1]["available"] == [True]  # 20 kHz aligned


def test_low_freq_retry_skips_at_secondary_and_does_not_loop_when_still_empty(call, monkeypatch):
    """Initial sampling already at <= secondary_hz does not retry; a low-freq retry that
    still misses the window does not loop and exits code 2."""
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.DIRECT, "hw ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run

    for label, first_hz, expected_run6s in (
        ("already-20k", 20000, ["run6-record"]),
        ("retry-still-empty", 50000, ["run6-record", "run6-record-lowfreq"]),
    ):
        seen_runs: list[str] = []

        def fake_runner(
            copy_dir, spec, plan, command_prefix, extra_env, out_dir, runs=seen_runs
        ):
            runs.append(out_dir.name)
            outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
            if out_dir.name.startswith("run6-"):
                raw = out_dir / pipeline.capture.RAW_DIR
                raw.mkdir(parents=True, exist_ok=True)
                (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
            return outcome

        def fake_read(platform, out_dir, sudo_cleanup=False, hz=first_hz):
            (proc_dir,) = out_dir.glob("process-*")
            pid = json.loads((proc_dir / "result.json").read_text())["pid"]
            freq = hz if out_dir.name == "run6-record" else 20000
            return _make_hw_capture([(pid, "u0")], freq, in_window=False)

        monkeypatch.setattr(pipeline.runner, "run", fake_runner)
        monkeypatch.setattr(pipeline.capture, "read", fake_read)
        result = pipeline.profile(source, inputs, HardwareMode.DIRECT, out.parent / label)
        assert (result.code, result.who) == (ExitCode.STOP, "user")
        assert Check.ENVIRONMENT in result.failed
        assert [n for n in seen_runs if n.startswith("run6-")] == expected_run6s


def test_low_freq_retry_export_failure_falls_back_to_software_timeline_and_cleans_raw(
    call, monkeypatch
):
    """If run6-record-lowfreq fails with a recoverable export error, raw/ is cleaned up,
    pipeline falls back once to run6-record-again, keeps software artifacts, and exits 2."""
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.SUDO, "sudo ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run
    real_capture_read = pipeline.capture.read
    real_cleanup = pipeline.capture._cleanup_raw
    seen_runs: list[str] = []
    cleanup_calls: list[tuple[Path, Path, bool]] = []
    lowfreq_raw: list[Path] = []

    def fake_runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        seen_runs.append(out_dir.name)
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name in ("run6-record", "run6-record-lowfreq"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
            if out_dir.name == "run6-record-lowfreq":
                lowfreq_raw.append(raw)
        return outcome

    def hybrid_read(platform, out_dir, sudo_cleanup=False):
        if out_dir.name == "run6-record":
            (proc_dir,) = out_dir.glob("process-*")
            pid = json.loads((proc_dir / "result.json").read_text())["pid"]
            return _make_hw_capture([(pid, "u0")], 50000, in_window=False)
        return real_capture_read(platform, out_dir, sudo_cleanup=sudo_cleanup)

    def spy_cleanup(raw_dir, out_dir, sudo_cleanup):
        cleanup_calls.append((raw_dir, out_dir, sudo_cleanup))
        return real_cleanup(raw_dir, out_dir, sudo_cleanup)

    def fail_export(self, raw_dir, platform, visible_devices, devices=(), targets=()):
        raise subprocess.CalledProcessError(1, ["export"], stderr=b"lowfreq export boom\n")

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.capture, "read", hybrid_read)
    monkeypatch.setattr(pipeline.capture, "_cleanup_raw", spy_cleanup)
    monkeypatch.setattr(Nvidia, "read", fail_export)

    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert [n for n in seen_runs if n.startswith("run6-")] == [
        "run6-record",
        "run6-record-lowfreq",
        "run6-record-again",
    ]
    assert cleanup_calls == [(lowfreq_raw[0], lowfreq_raw[0].parent, True)]
    assert not lowfreq_raw[0].exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["per_gpu"][0]["hardware"]["available"] is False
    assert "lowfreq export boom" in summary["per_gpu"][0]["hardware"]["why"]
    assert not (out / "overview.png").exists()


def test_hw_devices_first_multi_gpu_passes_primary_only_and_retries_if_primary_misses(
    call, monkeypatch
):
    """Under WEAVEPROF_HW_DEVICES=first on multi-GPU:
    - when the primary GPU has samples, non-primary GPUs report available=False without
      not_collected, no low-freq retry runs, figure gets primary curves, and code == 0;
    - when the primary GPU itself misses the window, low-freq retry still triggers;
    - when zero GPUs match hardware metrics, the call does not falsely pass."""
    source, inputs, out, _ = call
    # Patch run_once.py so every run spawns two GPU process records (GPU 0: u0, GPU 1: u1).
    orig_prog = (inputs / "run_once.py").read_text()
    two_gpu_prog = (
        orig_prog
        + """
out2 = os.path.join(plan["out_dir"], f"process-{os.getpid() + 100000}")
os.makedirs(out2)
result2 = dict(result, pid=os.getpid() + 100000, device={"ordinal": 1, "uuid": "u1"}, outputs={})
for c_num, outs in result["outputs"].items():
    result2["outputs"][c_num] = {}
    for k_name, meta in outs.items():
        open(os.path.join(out2, meta["file"]), "wb").write(
            open(os.path.join(out, meta["file"]), "rb").read()
        )
        result2["outputs"][c_num][k_name] = dict(meta)
if plan.get("record_call"):
    open(os.path.join(out2, "records.bin"), "wb").write(
        open(os.path.join(out, "records.bin"), "rb").read()
    )
json.dump(result2, open(os.path.join(out2, "result.json"), "w"))
"""
    )
    (inputs / "run_once.py").write_text(two_gpu_prog)
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.DIRECT, "hw ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run

    def procs_of(out_dir: Path) -> list[tuple[int, str]]:
        loaded = [json.loads((p / "result.json").read_text()) for p in out_dir.glob("process-*")]
        loaded.sort(key=lambda r: (r["device"]["ordinal"], r["pid"]))
        return [(r["pid"], r["device"]["uuid"]) for r in loaded]

    # Case 1: spec.env sets WEAVEPROF_HW_DEVICES=first, only GPU 0 sampled -> PASS, no retry.
    run_cfg = json.loads((inputs / "run.json").read_text())
    run_cfg["env"] = {"WEAVEPROF_HW_DEVICES": "first"}
    (inputs / "run.json").write_text(json.dumps(run_cfg))
    seen_runs: list[str] = []
    draw_calls: list[dict] = []
    real_write = pipeline.figure.write

    def fake_runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        seen_runs.append(out_dir.name)
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name.startswith("run6-"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def read_primary_ok(platform, out_dir, sudo_cleanup=False):
        return _make_hw_capture(procs_of(out_dir), 200000, in_window=True, sampled_indices={0})

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.capture, "read", read_primary_ok)
    monkeypatch.setattr(
        pipeline.figure,
        "write",
        lambda *a, **k: (draw_calls.append(dict(k)), real_write(*a, **k))[1],
    )

    res1 = pipeline.profile(source, inputs, HardwareMode.DIRECT, out.parent / "first-ok")
    assert res1.code == ExitCode.PASS, res1.error
    assert [n for n in seen_runs if n.startswith("run6-")] == ["run6-record"]
    summary1 = json.loads((out.parent / "first-ok" / "summary.json").read_text())
    assert summary1["per_gpu"][0]["hardware"]["available"] is True
    assert summary1["per_gpu"][1]["hardware"] == {
        "available": False,
        "why": pipeline._FIRST_ONLY_WHY,
        "skipped_first": True,
    }
    assert draw_calls[-1]["n_gpus"] == 2
    assert draw_calls[-1]["hw_freq_hz"] == 200000
    assert draw_calls[-1]["hardware"] is not None

    # Case 2: Primary GPU 0 misses window at 200 kHz -> triggers low-freq retry and passes.
    seen_runs.clear()

    def read_primary_misses_then_recovers(platform, out_dir, sudo_cleanup=False):
        if out_dir.name == "run6-record":
            return _make_hw_capture(procs_of(out_dir), 200000, in_window=False, sampled_indices={0})
        return _make_hw_capture(procs_of(out_dir), 20000, in_window=True, sampled_indices={0})

    monkeypatch.setattr(pipeline.capture, "read", read_primary_misses_then_recovers)
    res2 = pipeline.profile(source, inputs, HardwareMode.DIRECT, out.parent / "first-retry")
    assert res2.code == ExitCode.PASS, res2.error
    assert [n for n in seen_runs if n.startswith("run6-")] == [
        "run6-record",
        "run6-record-lowfreq",
    ]

    # Case 3: Neither GPU matches hw.samples -> must NOT falsely pass (code 2).
    seen_runs.clear()

    def read_none_matched(platform, out_dir, sudo_cleanup=False):
        return _make_hw_capture([(999, "unrelated")], 20000, in_window=True, sampled_indices={0})

    monkeypatch.setattr(pipeline.capture, "read", read_none_matched)
    res3 = pipeline.profile(source, inputs, HardwareMode.DIRECT, out.parent / "first-nomatch")
    assert (res3.code, res3.who) == (ExitCode.STOP, "user")
    assert Check.ENVIRONMENT in res3.failed


def test_hw_devices_first_label_1_primary_launch_loss_and_clock_skew(call, monkeypatch):
    """Under WEAVEPROF_HW_DEVICES=first when the sampled GPU lands on label '1':
    - aligned curves on label '1' -> PASS, figure uses GPU '1', trace keeps numeric order [0, 1];
    - missing target launch on initial run or after low-freq retry -> Check.ENVIRONMENT (no false
      PASS), figure shows label '1' and its launch-missing reason (not first-only skip), and
      initial missing launch does not trigger a pointless low-freq retry;
    - clock skew (>1%) on label '1' -> distinct from zero-sample (no low-freq retry), passes
      with curves omitted and explicit notice (unified with WEAVEPROF_HW_DEVICES=all), and figure
      shows label '1' with the skew reason."""
    source, inputs, out, _ = call
    orig_prog = (inputs / "run_once.py").read_text()
    two_gpu_prog = (
        orig_prog
        + """
out2 = os.path.join(plan["out_dir"], f"process-{os.getpid() + 100000}")
os.makedirs(out2)
result2 = dict(result, pid=os.getpid() + 100000, device={"ordinal": 1, "uuid": "u1"}, outputs={})
for c_num, outs in result["outputs"].items():
    result2["outputs"][c_num] = {}
    for k_name, meta in outs.items():
        open(os.path.join(out2, meta["file"]), "wb").write(
            open(os.path.join(out, meta["file"]), "rb").read()
        )
        result2["outputs"][c_num][k_name] = dict(meta)
if plan.get("record_call"):
    open(os.path.join(out2, "records.bin"), "wb").write(
        open(os.path.join(out, "records.bin"), "rb").read()
    )
json.dump(result2, open(os.path.join(out2, "result.json"), "w"))
"""
    )
    (inputs / "run_once.py").write_text(two_gpu_prog)
    run_cfg = json.loads((inputs / "run.json").read_text())
    run_cfg["env"] = {"WEAVEPROF_HW_DEVICES": "first"}
    (inputs / "run.json").write_text(json.dumps(run_cfg))

    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.DIRECT, "hw ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run
    real_read_timeline = pipeline.decode.read_timeline
    real_fig_write = pipeline.figure.write
    real_trace_write = pipeline.trace.write

    def procs_of(out_dir: Path) -> list[tuple[int, str]]:
        loaded = [json.loads((p / "result.json").read_text()) for p in out_dir.glob("process-*")]
        loaded.sort(key=lambda r: (r["device"]["ordinal"], r["pid"]))
        return [(r["pid"], r["device"]["uuid"]) for r in loaded]

    seen_runs: list[str] = []
    tl_gpu: dict[int, str] = {}
    draw_calls: list[tuple[list[str], dict]] = []
    trace_calls: list[tuple[list[str], list[bool]]] = []

    def fake_runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        seen_runs.append(out_dir.name)
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name.startswith("run6-"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def spy_read_timeline(path, final, plan, **kwargs):
        tl = real_read_timeline(path, final, plan, **kwargs)
        res = json.loads((path.parent / "result.json").read_text())
        tl_gpu[id(tl)] = str(res["device"]["ordinal"])
        return tl

    def spy_fig_write(timelines, *args, **kwargs):
        draw_calls.append(([tl_gpu[id(t)] for t in timelines], dict(kwargs)))
        return real_fig_write(timelines, *args, **kwargs)

    def spy_trace_write(timelines, *args, **kwargs):
        trace_calls.append(
            ([tl_gpu[id(t)] for t in timelines], [h is not None for h in kwargs["hardware"]])
        )
        return real_trace_write(timelines, *args, **kwargs)

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.decode, "read_timeline", spy_read_timeline)
    monkeypatch.setattr(pipeline.figure, "write", spy_fig_write)
    monkeypatch.setattr(pipeline.trace, "write", spy_trace_write)

    def assert_no_internal_keys(summary: dict) -> None:
        for row in summary["per_gpu"]:
            hw = row["hardware"]
            assert "not_collected" not in hw
            assert not any(k.startswith("_") for k in hw)

    # 1. Sampled primary GPU on label "1" succeeds -> PASS, draw order ["1", "0"], trace ["0", "1"].
    monkeypatch.setattr(
        pipeline.capture,
        "read",
        lambda platform, out_dir, sudo_cleanup=False: _make_hw_capture(
            procs_of(out_dir), 50000, in_window=True, sampled_indices={1}
        ),
    )
    res_ok = pipeline.profile(source, inputs, HardwareMode.DIRECT, out.parent / "lbl1-ok")
    assert res_ok.code == ExitCode.PASS, res_ok.error
    assert [n for n in seen_runs if n.startswith("run6-")] == ["run6-record"]
    assert draw_calls[-1][0] == ["1", "0"]
    assert draw_calls[-1][1]["hardware"] is not None
    assert draw_calls[-1][1]["hardware_why"] is None
    assert trace_calls[-1] == (["0", "1"], [False, True])
    summary_ok = json.loads((out.parent / "lbl1-ok" / "summary.json").read_text())
    assert_no_internal_keys(summary_ok)
    assert summary_ok["per_gpu"][0]["hardware"] == {
        "available": False,
        "why": pipeline._FIRST_ONLY_WHY,
        "skipped_first": True,
    }
    assert summary_ok["per_gpu"][1]["hardware"]["available"] is True

    # 2. Initial run loses target launch on label "1" -> Check.ENVIRONMENT, NO low-freq retry,
    #    no figure (the shown GPU has no curve), launch-missing reason reported (not first-only).
    seen_runs.clear()
    draw_calls.clear()

    def read_no_launch(platform, out_dir, sudo_cleanup=False):
        cap = _make_hw_capture(procs_of(out_dir), 50000, in_window=True, sampled_indices={1})
        cap.kernels["pid"][1] = 999_999
        return cap

    monkeypatch.setattr(pipeline.capture, "read", read_no_launch)
    res_nol = pipeline.profile(source, inputs, HardwareMode.DIRECT, out.parent / "lbl1-nolaunch")
    assert (res_nol.code, res_nol.who) == (ExitCode.STOP, "user")
    assert Check.ENVIRONMENT in res_nol.failed
    assert [n for n in seen_runs if n.startswith("run6-")] == ["run6-record"]
    no_launch_why = "the profiled launch is not in the collector's trace"
    assert not draw_calls
    assert not (out.parent / "lbl1-nolaunch" / "overview.png").exists()
    summary_nol = json.loads((out.parent / "lbl1-nolaunch" / "summary.json").read_text())
    assert_no_internal_keys(summary_nol)
    assert summary_nol["per_gpu"][0]["hardware"]["why"] == pipeline._FIRST_ONLY_WHY
    assert summary_nol["per_gpu"][0]["hardware"]["skipped_first"] is True
    assert summary_nol["per_gpu"][1]["hardware"]["why"] == no_launch_why
    assert "expected 1, observed 0" in summary_nol["per_gpu"][1]["hardware"]["launch_detail"]
    feedback_nol = json.loads((out.parent / "lbl1-nolaunch" / "feedback.json").read_text())
    assert any(no_launch_why in p["what"] for p in feedback_nol["problems"])

    # 3. Initial miss at 50 kHz retries once at 20 kHz, then retry loses target launch on label "1"
    #    -> Check.ENVIRONMENT, no figure, launch-missing reason reported.
    seen_runs.clear()
    draw_calls.clear()

    def read_retry_lost(platform, out_dir, sudo_cleanup=False):
        low = out_dir.name == "run6-record-lowfreq"
        cap = _make_hw_capture(
            procs_of(out_dir), 20000 if low else 50000, in_window=low, sampled_indices={1}
        )
        if low:
            cap.kernels["pid"][1] = 999_999
        return cap

    monkeypatch.setattr(pipeline.capture, "read", read_retry_lost)
    res_rl = pipeline.profile(source, inputs, HardwareMode.DIRECT, out.parent / "lbl1-retrylost")
    assert (res_rl.code, res_rl.who) == (ExitCode.STOP, "user")
    assert Check.ENVIRONMENT in res_rl.failed
    assert [n for n in seen_runs if n.startswith("run6-")] == [
        "run6-record",
        "run6-record-lowfreq",
    ]
    assert not draw_calls
    assert not (out.parent / "lbl1-retrylost" / "overview.png").exists()
    summary_rl = json.loads((out.parent / "lbl1-retrylost" / "summary.json").read_text())
    assert_no_internal_keys(summary_rl)
    assert summary_rl["per_gpu"][1]["hardware"]["why"] == no_launch_why

    # 4. Clock skew (>1%) on label "1" -> NO low-freq retry (distinct from zero-sample), unified
    #    with WEAVEPROF_HW_DEVICES=all: omission notice, and no figure without Panel A.
    seen_runs.clear()
    draw_calls.clear()

    def read_skew(platform, out_dir, sudo_cleanup=False):
        cap = _make_hw_capture(procs_of(out_dir), 50000, in_window=True, sampled_indices={1})
        cap.kernels["end"][1] += 500
        return cap

    monkeypatch.setattr(pipeline.capture, "read", read_skew)
    res_sk = pipeline.profile(source, inputs, HardwareMode.DIRECT, out.parent / "lbl1-skew")
    assert (res_sk.code, res_sk.who) == (ExitCode.STOP, "user")
    assert [n for n in seen_runs if n.startswith("run6-")] == ["run6-record"]
    assert not draw_calls
    assert not (out.parent / "lbl1-skew" / "overview.png").exists()
    summary_sk = json.loads((out.parent / "lbl1-skew" / "summary.json").read_text())
    assert_no_internal_keys(summary_sk)
    assert summary_sk["per_gpu"][1]["hardware"]["alignment_error_pct"] > 1.0
    assert "not placed" in summary_sk["per_gpu"][1]["hardware"]["why"]
    assert any("hardware curves omitted on GPU 1:" in n for n in summary_sk["notices"])


def test_hw_devices_first_single_gpu_skew_retry_skew_and_aligned_control(call, monkeypatch):
    """Under explicit WEAVEPROF_HW_DEVICES=first on a single GPU:
    - direct clock skew (>1%) does NOT trigger a low-frequency PMU retry: curves are omitted
      with a notice and no figure is drawn (unified with WEAVEPROF_HW_DEVICES=all);
    - initial zero-sample miss at 50 kHz retries once at 20 kHz, and if that retry hits clock skew
      it likewise omits curves with a notice and draws no figure;
    - normal aligned curves on the single GPU pass (code 0) with curves, figure and trace."""
    source, inputs, out, _ = call
    run_cfg = json.loads((inputs / "run.json").read_text())
    run_cfg["env"] = {"WEAVEPROF_HW_DEVICES": "first"}
    (inputs / "run.json").write_text(json.dumps(run_cfg))

    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.DIRECT, "hw ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run
    real_fig_write = pipeline.figure.write

    def procs_of(out_dir: Path) -> list[tuple[int, str]]:
        loaded = [json.loads((p / "result.json").read_text()) for p in out_dir.glob("process-*")]
        return [(r["pid"], r["device"]["uuid"]) for r in loaded]

    seen_runs: list[str] = []
    draw_calls: list[dict] = []

    def fake_runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        seen_runs.append(out_dir.name)
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name.startswith("run6-"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def spy_fig_write(timelines, *args, **kwargs):
        draw_calls.append(dict(kwargs))
        return real_fig_write(timelines, *args, **kwargs)

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.figure, "write", spy_fig_write)

    def assert_no_internal_keys(summary: dict) -> None:
        for row in summary["per_gpu"]:
            hw = row["hardware"]
            assert "not_collected" not in hw
            assert not any(k.startswith("_") for k in hw)

    # 1. Single-GPU direct clock skew -> NO low-freq retry, omission notice and no figure.
    def read_single_skew(platform, out_dir, sudo_cleanup=False):
        cap = _make_hw_capture(procs_of(out_dir), 50000, in_window=True, sampled_indices={0})
        cap.kernels["end"][0] += 500
        return cap

    monkeypatch.setattr(pipeline.capture, "read", read_single_skew)
    out_skew = out.parent / "single-first-skew"
    res_skew = pipeline.profile(source, inputs, HardwareMode.DIRECT, out_skew)
    assert (res_skew.code, res_skew.who) == (ExitCode.STOP, "user")
    assert [n for n in seen_runs if n.startswith("run6-")] == ["run6-record"]
    assert not draw_calls and not (out_skew / "overview.png").exists()
    summary_skew = json.loads((out_skew / "summary.json").read_text())
    assert_no_internal_keys(summary_skew)
    assert summary_skew["per_gpu"][0]["hardware"]["available"] is False
    assert summary_skew["per_gpu"][0]["hardware"]["alignment_error_pct"] > 1.0
    assert any("hardware curves omitted on GPU 0:" in n for n in summary_skew["notices"])
    assert any("hardware curves omitted on GPU 0:" in n for n in res_skew.notices)

    # 2. Single-GPU miss at 50 kHz -> retries once at 20 kHz, hits skew -> notice, no figure.
    seen_runs.clear()
    draw_calls.clear()

    def read_single_retry_skew(platform, out_dir, sudo_cleanup=False):
        low = out_dir.name == "run6-record-lowfreq"
        cap = _make_hw_capture(
            procs_of(out_dir), 20000 if low else 50000, in_window=low, sampled_indices={0}
        )
        if low:
            cap.kernels["end"][0] += 500
        return cap

    monkeypatch.setattr(pipeline.capture, "read", read_single_retry_skew)
    out_rskew = out.parent / "single-first-retryskew"
    res_rskew = pipeline.profile(source, inputs, HardwareMode.DIRECT, out_rskew)
    assert (res_rskew.code, res_rskew.who) == (ExitCode.STOP, "user")
    assert [n for n in seen_runs if n.startswith("run6-")] == [
        "run6-record",
        "run6-record-lowfreq",
    ]
    assert not draw_calls and not (out_rskew / "overview.png").exists()
    summary_rskew = json.loads((out_rskew / "summary.json").read_text())
    assert_no_internal_keys(summary_rskew)
    assert summary_rskew["per_gpu"][0]["hardware"]["alignment_error_pct"] > 1.0
    assert any("hardware curves omitted on GPU 0:" in n for n in summary_rskew["notices"])

    # 3. Single-GPU normal aligned control -> code 0, curves & trace written.
    seen_runs.clear()
    draw_calls.clear()
    monkeypatch.setattr(
        pipeline.capture,
        "read",
        lambda platform, out_dir, sudo_cleanup=False: _make_hw_capture(
            procs_of(out_dir), 50000, in_window=True, sampled_indices={0}
        ),
    )
    out_ok = out.parent / "single-first-ok"
    res_ok = pipeline.profile(source, inputs, HardwareMode.DIRECT, out_ok)
    assert res_ok.code == ExitCode.PASS, res_ok.error
    assert res_ok.failed == ()
    assert [n for n in seen_runs if n.startswith("run6-")] == ["run6-record"]
    assert draw_calls[-1]["hardware"] is not None
    assert draw_calls[-1]["hardware_why"] is None
    assert (out_ok / pipeline.TRACE).exists()
    assert (out_ok / pipeline.RECORDS).exists()
    assert (out_ok / "seal.json").exists()
    summary_ok = json.loads((out_ok / "summary.json").read_text())
    assert_no_internal_keys(summary_ok)
    assert summary_ok["per_gpu"][0]["hardware"]["available"] is True


def test_p0_1_capture_sync_timeout_is_environment_and_fallback_preserves_first_failure(
    call, monkeypatch
):
    """P0-1: profiler lock/barrier timeout is classified as Check.ENVIRONMENT (origin='collector',
    phase='capture_start_timeout', retryable=True), never Check.BUILD; and when run6-record-again
    also fails after run6-record fails, both failures are preserved in feedback.json."""
    source, inputs, out, _ = call
    real_runner_run = pipeline.runner.run

    # Part A: lock timeout on run3-inst -> Check.ENVIRONMENT, not Check.BUILD.
    def runner_lock_timeout(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        if out_dir.name == "run3-inst":
            out_dir.mkdir(parents=True, exist_ok=True)
            log = out_dir / "run.log"
            log.write_text("waiting for sibling profiler start...\n")
            return RunOutcome(
                exit_code=1,
                started=True,
                timed_out=False,
                queued_s=0.0,
                ran_s=120.1,
                processes=(
                    {
                        "pid": 42,
                        "error": (
                            "RunOnceError: timed out after 120.0s acquiring profiler start lock "
                            "[pid=42, phase=start, waited_s=120.01]"
                        ),
                    },
                ),
                log=log,
            )
        return real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)

    monkeypatch.setattr(pipeline.runner, "run", runner_lock_timeout)
    res_lock = pipeline.profile(source, inputs, HardwareMode.OFF, out.parent / "p0-1-lock")
    assert (res_lock.code, res_lock.who) == (ExitCode.STOP, "user")
    fb_lock = json.loads((out.parent / "p0-1-lock" / "feedback.json").read_text())
    (prob_lock,) = fb_lock["problems"]
    assert prob_lock["check"] == "environment"
    assert prob_lock["action"] == "none" and prob_lock["who"] == "user"
    assert prob_lock["measured"]["origin"] == "collector"
    assert prob_lock["measured"]["phase"] == "capture_start_timeout"
    assert prob_lock["measured"]["retryable"] is True
    assert "instrumented build fails to run" not in fb_lock["next"]

    # Part B: run6-record fails with barrier timeout in log, then run6-record-again fails with
    # SIGSEGV crash -> feedback.json preserves BOTH first_failure and fallback failure.
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.DIRECT, "hw ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])

    def runner_dual_fail(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        if out_dir.name == "run6-record":
            out_dir.mkdir(parents=True, exist_ok=True)
            log = out_dir / "run.log"
            log.write_text(
                "RunOnceError: timed out after 120.0s waiting for sibling processes "
                "at profiler start barrier (1/4 arrived) [pid=50, phase=start, waited_s=120.02]\n"
            )
            return RunOutcome(1, True, False, 0.0, 120.1, (), log)
        if out_dir.name == "run6-record-again":
            out_dir.mkdir(parents=True, exist_ok=True)
            log = out_dir / "run.log"
            log.write_text("process 1 terminated with signal SIGSEGV\n")
            return RunOutcome(
                1,
                True,
                False,
                0.0,
                1.0,
                (),
                log,
                crashed=({"pid": 51, "stage": "call_4_mark_start", "dir": "process-51"},),
                signal_name="SIGSEGV",
            )
        return real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)

    monkeypatch.setattr(pipeline.runner, "run", runner_dual_fail)
    res_dual = pipeline.profile(source, inputs, HardwareMode.DIRECT, out.parent / "p0-1-dual")
    assert (res_dual.code, res_dual.who) == (ExitCode.STOP, "user")
    fb_dual = json.loads((out.parent / "p0-1-dual" / "feedback.json").read_text())
    (prob_dual,) = fb_dual["problems"]
    assert "SIGSEGV" in prob_dual["what"] and "call_4_mark_start" in prob_dual["what"]
    assert "software fallback after run6-record failed" in prob_dual["what"]
    first = prob_dual["measured"]["first_failure"]
    assert first["run"] == "run6-record"
    assert first["problems"][0]["check"] == "environment"
    assert first["problems"][0]["measured"]["origin"] == "collector"
    assert first["problems"][0]["measured"]["phase"] == "capture_start_timeout"


def test_p0_2_with_kernel_times_forwards_diagnostics_and_keeps_all_or_nothing_fallback(tmp_path):
    """P0-2: _with_kernel_times passes pre-filter launch_diagnostics and run_name into
    checks.launches_per_call, distinguishes capture_missing vs symbol_mismatch, and withholds
    kernel_ns from ALL GPUs of the run whenever any process fails launch validation."""
    import numpy as np

    from weaveprof.backends.nvidia.backend import KERNEL
    from weaveprof.engine.formats.probe import ProbeSpec
    from weaveprof.engine.model import CaptureData

    probe = ProbeSpec.model_validate({"kernel": "k", "sources": {"a.cu": "sha256:" + "0" * 64}})
    procs = {
        "0": checks.Process(tmp_path / "p0", {"pid": 100, "call_us": [10.0] * 19}),
        "1": checks.Process(tmp_path / "p1", {"pid": 101, "call_us": [10.0] * 19}),
    }
    matched_rows = [(100, 0, i * 1000, i * 1000 + 500, 0) for i in range(pipeline.TIMED)]

    # Case 1: PID 101 absent from trace -> capture_missing, neither GPU gets kernel_ns.
    cap_missing = CaptureData(
        source="nsys",
        visible_devices="0,1",
        kernels=np.array(matched_rows, dtype=KERNEL),
        names=("k",),
        mangled=("_Z1kPf",),
        hardware=None,
    )
    out_missing, probs_missing = pipeline._with_kernel_times(
        [(procs, cap_missing)], ("_Z1kPf",), probe, run_names=("run1-orig",)
    )
    assert out_missing[0][0]["0"].kernel_ns is None
    assert out_missing[0][0]["1"].kernel_ns is None
    assert len(probs_missing) == 1
    m1 = probs_missing[0].measured
    assert m1["run"] == "run1-orig" and m1["origin"] == "capture_missing"
    assert m1["diagnostics"] == {
        "seen_in_trace": False,
        "total_kernels": 0,
        "matched_kernels": 0,
        "trace_devices": [],
    }

    # Case 2: PID 101 ran other kernels (0 matches) -> symbol_mismatch with sample_names.
    other_rows = [(101, 1, i * 1000, i * 1000 + 400, 1) for i in range(3)]
    cap_mismatch = CaptureData(
        source="nsys",
        visible_devices="0,1",
        kernels=np.array(matched_rows + other_rows, dtype=KERNEL),
        names=("k", "other"),
        mangled=("_Z1kPf", "_Z5otherPf"),
        hardware=None,
    )
    out_mismatch, probs_mismatch = pipeline._with_kernel_times(
        [(procs, cap_mismatch)], ("_Z1kPf",), probe, run_names=("run3-inst",)
    )
    assert out_mismatch[0][0]["0"].kernel_ns is None
    assert out_mismatch[0][0]["1"].kernel_ns is None
    assert len(probs_mismatch) == 1
    m2 = probs_mismatch[0].measured
    assert m2["run"] == "run3-inst" and m2["origin"] == "symbol_mismatch"
    assert m2["diagnostics"]["sample_names"] == ["_Z5otherPf"]
    assert m2["diagnostics"]["total_kernels"] == 3 and m2["diagnostics"]["matched_kernels"] == 0


def test_p1_1_crashed_process_reports_stage_and_signal_instead_of_no_wp_run(call, monkeypatch):
    """P1-1: when processes is empty but crashed status.json / SIGSEGV exist, _run_failed reports
    the abnormal termination stage and signal rather than 'no process called wp.run'."""
    source, inputs, out, _ = call
    real_runner_run = pipeline.runner.run

    def runner_crash(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        if out_dir.name == "run3-inst":
            out_dir.mkdir(parents=True, exist_ok=True)
            log = out_dir / "run.log"
            log.write_text("process 0 terminated with signal SIGSEGV\n")
            return RunOutcome(
                exit_code=1,
                started=True,
                timed_out=False,
                queued_s=0.0,
                ran_s=0.4,
                processes=(),
                log=log,
                crashed=({"pid": 777, "stage": "call_1_exec", "dir": "process-777"},),
                signal_name="SIGSEGV",
            )
        return real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)

    monkeypatch.setattr(pipeline.runner, "run", runner_crash)
    res = pipeline.profile(source, inputs, HardwareMode.OFF, out.parent / "p1-1-crash")
    assert (res.code, res.who) == (ExitCode.STOP, "user")
    fb = json.loads((out.parent / "p1-1-crash" / "feedback.json").read_text())
    (prob,) = fb["problems"]
    assert "no process called wp.run" not in prob["what"]
    assert "entered wp.run" in prob["what"]
    assert "SIGSEGV" in prob["what"] and "call_1_exec" in prob["what"]
    assert prob["measured"]["signal_name"] == "SIGSEGV"
    assert prob["measured"]["exit"] == 1
    assert prob["measured"]["crashed"] == [
        {"pid": 777, "stage": "call_1_exec", "dir": "process-777"}
    ]


def test_p1_2_gpu_movement_splits_timing_runs_from_count_and_record_runs(
    call, tmp_path, monkeypatch
):
    """P1-2: only timing runs (1, 3, 4, 5) trigger the timing-GPU-mismatch warning (including rank
    swaps); moves restricted to run2-count / run6-record emit an info notice instead."""

    def mk(*uuids):
        return {
            str(i): checks.Process(
                tmp_path, {"device": {"ordinal": i, "uuid": u, "pci_bus": f"00:{i:02d}"}}
            )
            for i, u in enumerate(uuids)
        }

    # 1. Only run2 and run6 changed GPUs (or swapped ranks); timing 1/3/4/5 stayed identical.
    _, _, timing_moved, other_moved = pipeline._gpus_used(
        {
            1: mk("GPU-a", "GPU-b"),
            2: mk("GPU-c", "GPU-d"),
            3: mk("GPU-a", "GPU-b"),
            4: mk("GPU-a", "GPU-b"),
            5: mk("GPU-a", "GPU-b"),
            6: mk("GPU-b", "GPU-a"),
        }
    )
    assert timing_moved is False and other_moved is True

    # 2. Only run5 changed one GPU -> timing_moved is True.
    _, _, timing_moved, _ = pipeline._gpus_used(
        {
            1: mk("GPU-a", "GPU-b"),
            2: mk("GPU-a", "GPU-b"),
            3: mk("GPU-a", "GPU-b"),
            4: mk("GPU-a", "GPU-b"),
            5: mk("GPU-a", "GPU-c"),
            6: mk("GPU-a", "GPU-b"),
        }
    )
    assert timing_moved is True

    # 3. Same GPU set across timing runs, but run5 swapped rank order -> timing_moved is True.
    _, _, timing_moved, _ = pipeline._gpus_used(
        {
            1: mk("GPU-a", "GPU-b"),
            3: mk("GPU-a", "GPU-b"),
            4: mk("GPU-a", "GPU-b"),
            5: mk("GPU-b", "GPU-a"),
        }
    )
    assert timing_moved is True

    # 4. All 6 runs identical -> both False.
    _, _, timing_moved, other_moved = pipeline._gpus_used(
        {n: mk("GPU-a", "GPU-b") for n in (1, 2, 3, 4, 5, 6)}
    )
    assert timing_moved is False and other_moved is False

    # 5. End-to-end summary.json notices: run2/run6 GPU swap emits info notice (not timing warn),
    #    whereas run5 GPU swap emits the timing comparison warning.
    source, inputs, out, _ = call
    real_runner_run = pipeline.runner.run

    def run_with_gpu_map(gpu_by_run: dict[str, tuple[str, str]], label: str) -> list[str]:
        def wrapped_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
            outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
            if out_dir.name in gpu_by_run:
                uuid, bus = gpu_by_run[out_dir.name]
                updated = []
                for proc in outcome.processes:
                    dev = dict(proc.get("device") or {}, uuid=uuid, pci_bus=bus)
                    updated.append(dict(proc, device=dev))
                return RunOutcome(
                    outcome.exit_code,
                    outcome.started,
                    outcome.timed_out,
                    outcome.queued_s,
                    outcome.ran_s,
                    tuple(updated),
                    outcome.log,
                    outcome.crashed,
                    outcome.signal_name,
                )
            return outcome

        monkeypatch.setattr(pipeline.runner, "run", wrapped_run)
        dest = out.parent / label
        res = pipeline.profile(source, inputs, HardwareMode.OFF, dest)
        assert res.code == ExitCode.PASS, res.error
        return json.loads((dest / "summary.json").read_text())["notices"]

    notices_other = run_with_gpu_map(
        {"run2-count": ("GPU-other-2", "00:02"), "run6-record": ("GPU-other-6", "00:06")},
        "p1-2-other-only",
    )
    assert any("timing runs stayed on the same GPUs" in n for n in notices_other)
    assert not any("compare different physical GPUs" in n for n in notices_other)

    notices_timing = run_with_gpu_map(
        {"run5-orig": ("GPU-other-5", "00:05")},
        "p1-2-timing-moved",
    )
    assert any("compare different physical GPUs" in n for n in notices_timing)
    assert not any("timing runs stayed on the same GPUs" in n for n in notices_timing)


def test_h20_p0_1_dual_mark_window_selection_and_shortest_display_gpu(call, tmp_path, monkeypatch):
    """H20 P0-1:
    - _hardware() with marked_calls=2 selects the recorded call's window for single/multi launch
      and refuses odd/incomplete window counts instead of mis-picking call 3;
    - _choose_display_gpu() prefers the shortest positive timeline among tied candidates;
    - end-to-end multi-GPU profile passes mark_calls=(3, 4), aligns Panel A & B/C/D to the same
      shortest steady GPU via chosen_gpu, records shown_in_figure['gpu'], and writes a notice."""
    from types import SimpleNamespace

    import numpy as np

    from tests.unit.test_decode import A_, PLAN, A, make
    from weaveprof.engine.formats.probe import ProbeSpec
    from weaveprof.engine.model import CaptureData, HardwareData

    # 1. _hardware() window selection under marked_calls=2, recorded_offset=1.
    def eval_hw(
        windows: list[tuple[int, int]], *, launch: int | None = None, marked_calls: int = 2
    ):
        seen_windows: list[tuple[int, int] | None] = []
        with monkeypatch.context() as mp:
            mp.setattr(pipeline.capture, "profiled_windows", lambda *a: list(windows))
            mp.setattr(
                pipeline.decode,
                "align_hardware",
                lambda tl, win, samples, src, **kw: (
                    seen_windows.append(win),
                    (samples, {"available": True})
                    if win is not None
                    else (None, {"available": False, "why": "the profiled launch is not in trace"}),
                )[1],
            )
            fake_call = SimpleNamespace(hardware=HardwareMode.DIRECT)
            procs = {"0": checks.Process(tmp_path, {"pid": 10, "device": {"uuid": "u0"}})}
            hw = HardwareData("fake", 50000, {0: "samples"}, {0: "u0"}, ())
            cap = CaptureData("fake", "0", None, (), (), hw)
            probe_data = {"kernel": "k", "sources": {"a.cu": "sha256:" + "0" * 64}}
            if launch is not None:
                probe_data["launch"] = launch
            probe_spec = ProbeSpec.model_validate(probe_data)
            rows = pipeline._Call._hardware(
                fake_call,
                (procs, cap),
                "_Z1kPf",
                {"0": "tl0"},
                probe_spec,
                None,
                marked_calls=marked_calls,
                recorded_offset=1 if marked_calls == 2 else None,
            )
        return seen_windows[0], rows["0"]

    # Single launch per call: picks windows[1] (call 4), never windows[0] (call 3).
    win_single, row_single = eval_hw([(100, 200), (300, 400)], launch=0)
    assert win_single == (300, 400) and row_single[0] == "samples"
    # Multi-launch (per_call=2, launch=1): picks windows[3].
    win_multi, row_multi = eval_hw([(10, 20), (30, 40), (50, 60), (70, 80)], launch=1)
    assert win_multi == (70, 80) and row_multi[0] == "samples"
    # Out-of-range launch for per_call=2 -> None (_launch_missing).
    win_oob, row_oob = eval_hw([(10, 20), (30, 40), (50, 60), (70, 80)], launch=2)
    assert win_oob is None and row_oob[1].get("_launch_missing") is True
    # Incomplete / odd window count (1 or 3) -> None, never mis-picks call 3!
    for bad_windows in ([(100, 200)], [(10, 20), (30, 40), (50, 60)]):
        win_bad, row_bad = eval_hw(bad_windows, launch=0)
        assert win_bad is None and row_bad[1].get("_launch_missing") is True

    # 2. _choose_display_gpu() shortest positive span among tied candidates.
    def mk_tl(end_ns: int):
        return pipeline.decode.timeline_of(
            make({0: dict(sm=0, records=[(110, A, 0), (120, A_, 0)], end=end_ns)}, 1),
            1,
            PLAN,
        )

    tls = {"0": mk_tl(3000), "1": mk_tl(1500), "2": mk_tl(1500), "3": mk_tl(2200)}
    hw_all = {g: (f"hw-{g}", {"available": True}) for g in tls}
    assert pipeline._choose_display_gpu(["0", "1", "2", "3"], hw_all, tls) == "1"
    # Hardware-aligned tier still beats shorter unaligned GPU.
    hw_only_3 = {
        "0": (None, {"available": False, "_skipped_first": True}),
        "1": (None, {"available": False, "_skipped_first": True}),
        "2": (None, {"available": False, "_skipped_first": True}),
        "3": ("hw-3", {"available": True}),
    }
    assert pipeline._choose_display_gpu(["0", "1", "2", "3"], hw_only_3, tls) == "3"

    # 3. End-to-end 2-GPU profile: GPU 0 has longer window (4000 ns) than GPU 1 (2010 ns).
    source, inputs, out, _ = call
    orig_prog = (inputs / "run_once.py").read_text()
    two_gpu_prog = (
        orig_prog
        + """
out2 = os.path.join(plan["out_dir"], f"process-{os.getpid() + 100000}")
os.makedirs(out2)
result2 = dict(result, pid=os.getpid() + 100000, device={"ordinal": 1, "uuid": "u1"}, outputs={})
for c_num, outs in result["outputs"].items():
    result2["outputs"][c_num] = {}
    for k_name, meta in outs.items():
        open(os.path.join(out2, meta["file"]), "wb").write(
            open(os.path.join(out, meta["file"]), "rb").read()
        )
        result2["outputs"][c_num][k_name] = dict(meta)
if plan.get("record_call"):
    open(os.path.join(out2, "records.bin"), "wb").write(
        open(os.path.join(out, "records.bin"), "rb").read()
    )
json.dump(result2, open(os.path.join(out2, "result.json"), "w"))
"""
    )
    (inputs / "run_once.py").write_text(two_gpu_prog)
    monkeypatch.setattr(pipeline.capture, "available", lambda platform, mode: (True, "ready"))
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run
    real_read_timeline = pipeline.decode.read_timeline
    real_fig_write = pipeline.figure.write
    real_draw = pipeline._Call._draw

    seen_plans: dict[str, tuple[int, int] | None] = {}
    tl_gpu: dict[int, str] = {}
    draw_meta: list[dict] = []

    def fake_runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        seen_plans[out_dir.name] = plan.mark_calls
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name.startswith("run6-"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def spy_read_timeline(path, final, plan_arg, **kwargs):
        tl = real_read_timeline(path, final, plan_arg, **kwargs)
        ordinal = str(json.loads((path.parent / "result.json").read_text())["device"]["ordinal"])
        if ordinal == "0":
            # Stretch GPU 0's recorded warp end to 4000 ns (GPU 1 stays at 2010 ns).
            warps = tl.warps.copy()
            warps["end"] = np.where(warps["end"] > 0, warps["end"] + 1990.0, warps["end"])
            tl = type(tl)(**{**tl.__dict__, "warps": warps})
        tl_gpu[id(tl)] = ordinal
        return tl

    def read_two_gpu_dual_call(platform, out_dir, sudo_cleanup=False):
        loaded = [json.loads((p / "result.json").read_text()) for p in out_dir.glob("process-*")]
        loaded.sort(key=lambda r: (r["device"]["ordinal"], r["pid"]))
        k_dtype = [
            ("pid", "<i8"),
            ("device", "<i8"),
            ("start", "<i8"),
            ("end", "<i8"),
            ("name", "<i8"),
        ]
        k0 = 7_000_000
        # For run1/3/4/5 (16 timed calls) return 16 launches; for run6 (2 marked calls) return 2.
        if out_dir.name.startswith("run6-"):
            rows = []
            samples_by_idx = {}
            uuids_by_idx = {}
            spans = {0: 4000, 1: 2010}
            for i, rec in enumerate(loaded):
                span = spans[i]
                # Call 3 window before k0, Call 4 window at [k0, k0 + span].
                rows.append((rec["pid"], i, k0 - 20_000, k0 - 20_000 + span, 0))
                rows.append((rec["pid"], i, k0, k0 + span, 0))
                s = np.zeros(21, [("time", "<i8"), ("tensor_active_pct", "<f8")])
                s["time"] = k0 + np.arange(21) * (span // 20)
                s["tensor_active_pct"] = 50.0 + i * 25.0  # GPU 0 -> 50%, GPU 1 -> 75%
                samples_by_idx[i] = s
                uuids_by_idx[i] = rec["device"]["uuid"]
            hw = HardwareData("fake, 50000 Hz", 50000, samples_by_idx, uuids_by_idx, ())
            return CaptureData(
                "fake", "0,1", np.array(rows, dtype=k_dtype), ("k",), ("_Z1kPf",), hw
            )
        rows = [
            (rec["pid"], i, k0 + c * 5000, k0 + c * 5000 + 2010, 0)
            for i, rec in enumerate(loaded)
            for c in range(pipeline.TIMED)
        ]
        return CaptureData("fake", "0,1", np.array(rows, dtype=k_dtype), ("k",), ("_Z1kPf",), None)

    def spy_draw(self, timelines, *args, **kwargs):
        draw_meta.append({"chosen_gpu": kwargs.get("chosen_gpu")})
        return real_draw(self, timelines, *args, **kwargs)

    def spy_fig_write(timelines, *args, **kwargs):
        draw_meta[-1]["tl_order"] = [tl_gpu[id(t)] for t in timelines]
        draw_meta[-1]["hw_mean"] = float(kwargs["hardware"]["tensor_active_pct"].mean())
        return real_fig_write(timelines, *args, **kwargs)

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.decode, "read_timeline", spy_read_timeline)
    monkeypatch.setattr(pipeline.capture, "read", read_two_gpu_dual_call)
    monkeypatch.setattr(pipeline._Call, "_draw", spy_draw)
    monkeypatch.setattr(pipeline.figure, "write", spy_fig_write)

    dest = out.parent / "p0-1-shortest-gpu"
    res = pipeline.profile(source, inputs, HardwareMode.DIRECT, dest)
    assert res.code == ExitCode.PASS, res.error
    assert seen_plans["run6-record"] == (3, 4)
    # GPU 1 (2010 ns < 4000 ns) is chosen for BOTH Panel A (75.0%) and Panels B/C/D!
    assert draw_meta[-1] == {"chosen_gpu": "1", "tl_order": ["1", "0"], "hw_mean": 75.0}
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["shown_in_figure"]["gpu"] == 1
    assert any(
        "overview.png shows GPU 1 (shortest recorded kernel window 2.0 us among 2 GPUs; "
        "range 2.0..4.0 us)" in n
        for n in summary["notices"]
    )


def test_h20_p0_1_boundary_guards_launches_unaligned_shortest_and_inverted_timelines(
    tmp_path, monkeypatch
):
    """Verify multi-launch window validation, unaligned target shortest selection, and
    inverted/partial timeline filtering and multi-GPU notice wording."""
    from types import SimpleNamespace

    import numpy as np

    from weaveprof.engine.formats.probe import ProbeSpec
    from weaveprof.engine.model import CaptureData, HardwareData

    def synth_tl(
        rows: list[tuple[float, float]],
        *,
        launches: int | None = 1,
    ):
        fields = [("start", "<f8"), ("end", "<f8")]
        if launches is not None:
            fields.append(("launches", "<i8"))
        warps = np.zeros(len(rows), dtype=fields)
        for i, (s, e) in enumerate(rows):
            warps["start"][i] = s
            warps["end"][i] = e
            if launches is not None:
                warps["launches"][i] = launches
        return SimpleNamespace(warps=warps)

    def eval_hw(
        windows: list[tuple[int, int]],
        tl: object,
        *,
        launch: int = 0,
        marked_calls: int = 2,
    ):
        seen_windows: list[tuple[int, int] | None] = []
        with monkeypatch.context() as mp:
            mp.setattr(pipeline.capture, "profiled_windows", lambda *a: list(windows))
            mp.setattr(
                pipeline.decode,
                "align_hardware",
                lambda _tl, win, samples, src, **kw: (
                    seen_windows.append(win),
                    (samples, {"available": True})
                    if win is not None
                    else (None, {"available": False, "why": "the profiled launch is not in trace"}),
                )[1],
            )
            fake_call = SimpleNamespace(hardware=HardwareMode.DIRECT)
            procs = {"0": checks.Process(tmp_path, {"pid": 10, "device": {"uuid": "u0"}})}
            hw = HardwareData("fake", 50000, {0: "samples"}, {0: "u0"}, ())
            cap = CaptureData("fake", "0", None, (), (), hw)
            probe_spec = ProbeSpec.model_validate(
                {"kernel": "k", "sources": {"a.cu": "sha256:" + "0" * 64}, "launch": launch}
            )
            rows = pipeline._Call._hardware(
                fake_call,
                (procs, cap),
                "_Z1kPf",
                {"0": tl},
                probe_spec,
                None,
                marked_calls=marked_calls,
                recorded_offset=1,
            )
        return seen_windows[0], rows

    # 1. Per-call launch count check prevents dropped Call 4 from matching Call 3's even windows.
    tl_2_launches = synth_tl([(0.0, 1000.0)], launches=2)
    # Complete 2 marked calls * 2 launches = 4 windows -> selects Call 4's launch 0/1.
    w_ok2, rows_ok2 = eval_hw([(1, 2), (3, 4), (5, 6), (7, 8)], tl_2_launches, launch=0)
    assert w_ok2 == (5, 6) and rows_ok2["0"][0] == "samples"
    # Dropped Call 4 leaving only Call 3's 2 windows (even!) -> rejected as _launch_missing.
    w_drop2, rows_drop2 = eval_hw([(1, 2), (3, 4)], tl_2_launches, launch=0)
    assert w_drop2 is None and rows_drop2["0"][1].get("_launch_missing") is True
    assert pipeline._retryable_hardware_missing(rows_drop2) == []
    assert pipeline._hardware_env_failures(rows_drop2)

    # Same check for per_call = 4: only 4 windows (Call 4 dropped) is rejected; 8 windows passes.
    tl_4_launches = synth_tl([(0.0, 1000.0)], launches=4)
    w_drop4, rows_drop4 = eval_hw([(i, i + 1) for i in range(4)], tl_4_launches, launch=0)
    assert w_drop4 is None and rows_drop4["0"][1].get("_launch_missing") is True
    assert pipeline._retryable_hardware_missing(rows_drop4) == []
    assert pipeline._hardware_env_failures(rows_drop4)
    w_ok4, rows_ok4 = eval_hw([(i, i + 1) for i in range(8)], tl_4_launches, launch=2)
    assert w_ok4 == (6, 7) and rows_ok4["0"][0] == "samples"

    # Synthetic timeline without `launches` column (or 0) falls back to divisibility check.
    tl_no_col = synth_tl([(0.0, 1000.0)], launches=None)
    tl_zero_launches = synth_tl([(0.0, 1000.0)], launches=0)
    for fallback_tl in (tl_no_col, tl_zero_launches):
        w_fb, rows_fb = eval_hw([(10, 20), (30, 40)], fallback_tl, launch=0)
        assert w_fb == (30, 40) and rows_fb["0"][0] == "samples"

    # 2. When no GPU has aligned hardware, pick shortest valid positive span across non-skipped
    #    target GPUs (even when GPU 0 failed with not_collected/_launch_missing and GPU 1 skewed).
    tls_unaligned = {"0": synth_tl([(0.0, 2000.0)]), "1": synth_tl([(0.0, 1000.0)])}
    for gpu0_block in (
        {"available": False, "why": "zero samples", "not_collected": True},
        {"available": False, "why": "missing launch", "_launch_missing": True},
    ):
        hw_unaligned = {
            "0": (None, gpu0_block),
            "1": (None, {"available": False, "why": "clock skew > 1%"}),
        }
        assert pipeline._choose_display_gpu(["0", "1"], hw_unaligned, tls_unaligned) == "1"
        assert pipeline._hardware_env_failures(hw_unaligned) == [gpu0_block["why"]]

    # Deliberately skipped GPUs (`_skipped_first`) remain excluded even when shorter.
    hw_first_skip = {
        "0": (None, {"available": False, "why": "skipped", "_skipped_first": True}),
        "1": (None, {"available": False, "why": "clock skew > 1%"}),
    }
    tls_skip_shorter = {"0": synth_tl([(0.0, 500.0)]), "1": synth_tl([(0.0, 2000.0)])}
    assert pipeline._choose_display_gpu(["0", "1"], hw_first_skip, tls_skip_shorter) == "1"

    # When no non-skipped target has a valid positive span, fall back to non-skipped failed target.
    tls_all_empty = {"0": synth_tl([]), "1": synth_tl([])}
    hw_fallback_fail = {
        "0": (None, {"available": False, "why": "clock skew > 1%"}),
        "1": (None, {"available": False, "why": "zero samples", "not_collected": True}),
    }
    assert pipeline._choose_display_gpu(["0", "1"], hw_fallback_fail, tls_all_empty) == "1"

    # 3. Inverted (`end < start`) and non-finite warps are rejected by _timeline_span_ns().
    tl_inverted_single = synth_tl([(500.0, 100.0)])
    tl_inverted_mixed = synth_tl([(0.0, 100.0), (500.0, 400.0)])  # end.max=400 > start.min=0!
    tl_nan = synth_tl([(0.0, float("nan"))])
    tl_zero = synth_tl([(100.0, 100.0)])
    assert pipeline._timeline_span_ns(tl_inverted_single) is None
    assert pipeline._timeline_span_ns(tl_inverted_mixed) is None
    assert pipeline._timeline_span_ns(tl_nan) is None
    assert pipeline._timeline_span_ns(tl_zero) is None
    assert pipeline._timeline_span_ns(synth_tl([])) is None

    # Inverted GPU 0 (looks like 400 ns if unguarded) must not beat valid GPU 1 (2000 ns).
    tls_inv_vs_valid = {"0": tl_inverted_mixed, "1": synth_tl([(0.0, 2000.0)])}
    hw_both_ok = {
        "0": ("hw-0", {"available": True}),
        "1": ("hw-1", {"available": True}),
    }
    assert pipeline._choose_display_gpu(["0", "1"], hw_both_ok, tls_inv_vs_valid) == "1"

    # Multi-GPU display notices reflect actual valid-span counts and never misreport "among 2 GPUs".
    # 3a. 2 of 3 GPUs valid (GPU 0 inverted) -> reports "among 2/3 GPUs".
    tls_2_of_3 = {
        "0": tl_inverted_mixed,
        "1": synth_tl([(0.0, 2000.0)]),
        "2": synth_tl([(0.0, 4000.0)]),
    }
    hw_3_ok = {g: (f"hw-{g}", {"available": True}) for g in tls_2_of_3}
    note_2_of_3 = pipeline._display_gpu_notice(["0", "1", "2"], "1", hw_3_ok, tls_2_of_3)
    assert note_2_of_3 == (
        "overview.png shows GPU 1 (shortest recorded kernel window 2.0 us among 2/3 GPUs; "
        "range 2.0..4.0 us)"
    )

    # 3b. Only 1 of 2 GPUs valid and GPU 1 chosen -> explains why without "among 2 GPUs".
    note_1_of_2 = pipeline._display_gpu_notice(["0", "1"], "1", hw_both_ok, tls_inv_vs_valid)
    assert note_1_of_2 is not None
    assert "overview.png shows GPU 1 instead of GPU 0" in note_1_of_2
    assert "among 2 GPUs" not in note_1_of_2

    # 3c. 0 of 2 GPUs valid and GPU 1 chosen (aligned hw) -> concise notice, no "among 2 GPUs".
    hw_only_1_aligned = {
        "0": (None, {"available": False, "_skipped_first": True}),
        "1": ("hw-1", {"available": True}),
    }
    note_0_of_2 = pipeline._display_gpu_notice(["0", "1"], "1", hw_only_1_aligned, tls_all_empty)
    assert note_0_of_2 is not None
    assert "overview.png shows GPU 1 instead of GPU 0" in note_0_of_2
    assert "among 2 GPUs" not in note_0_of_2

    # 3d. Only GPU 0 valid and GPU 0 chosen -> no spurious multi-GPU span notice.
    tls_only_0 = {"0": synth_tl([(0.0, 2000.0)]), "1": tl_inverted_mixed}
    assert pipeline._display_gpu_notice(["0", "1"], "0", hw_both_ok, tls_only_0) is None

    # 3e. GPU 0 is sole aligned-hardware GPU (e.g., first_only) with an inverted warp (span=None),
    #     while GPU 1 (1000 ns) and GPU 2 (2000 ns) vary >10%: must still emit skew notice without
    #     attributing shortest duration to GPU 0.
    tls_gpu0_inv_skew = {
        "0": tl_inverted_mixed,
        "1": synth_tl([(0.0, 1000.0)]),
        "2": synth_tl([(0.0, 2000.0)]),
    }
    hw_only_0_aligned = {
        "0": ("hw-0", {"available": True}),
        "1": (None, {"available": False, "_skipped_first": True}),
        "2": (None, {"available": False, "_skipped_first": True}),
    }
    assert pipeline._choose_display_gpu(["0", "1", "2"], hw_only_0_aligned, tls_gpu0_inv_skew) == (
        "0"
    )
    note_gpu0_inv = pipeline._display_gpu_notice(
        ["0", "1", "2"], "0", hw_only_0_aligned, tls_gpu0_inv_skew
    )
    assert note_gpu0_inv is not None
    assert note_gpu0_inv.startswith("overview.png shows GPU 0 (aligned hardware, no valid timeline")
    assert "2/3 GPUs; range 1.0..2.0 us" in note_gpu0_inv
    assert "shortest" not in note_gpu0_inv

    # 3f. Same skew when non-default GPU 2 is sole aligned-hardware GPU with inverted warp.
    tls_gpu2_inv_skew = {
        "0": synth_tl([(0.0, 1000.0)]),
        "1": synth_tl([(0.0, 2000.0)]),
        "2": tl_inverted_mixed,
    }
    hw_only_2_aligned = {
        "0": (None, {"available": False, "_skipped_first": True}),
        "1": (None, {"available": False, "_skipped_first": True}),
        "2": ("hw-2", {"available": True}),
    }
    assert pipeline._choose_display_gpu(["0", "1", "2"], hw_only_2_aligned, tls_gpu2_inv_skew) == (
        "2"
    )
    note_gpu2_inv = pipeline._display_gpu_notice(
        ["0", "1", "2"], "2", hw_only_2_aligned, tls_gpu2_inv_skew
    )
    assert note_gpu2_inv is not None
    assert note_gpu2_inv.startswith("overview.png shows GPU 2 instead of GPU 0 (aligned hardware")
    assert "2/3 GPUs; range 1.0..2.0 us" in note_gpu2_inv
    assert "shortest" not in note_gpu2_inv

    # 3g. Exhaustive matrix check across 2-GPU and 3-GPU hardware/timeline states:
    #     zero invalid choices, zero missing notices, zero extra/misleading notices.
    from itertools import product

    hw_states = (
        ("aligned", ("hw", {"available": True})),
        ("not_collected", (None, {"available": False, "not_collected": True})),
        ("launch_missing", (None, {"available": False, "_launch_missing": True})),
        ("skew", (None, {"available": False, "why": "skew"})),
        ("skipped", (None, {"available": False, "_skipped_first": True})),
    )
    tl_states = (
        (None, synth_tl([])),
        (None, tl_inverted_mixed),
        (1000, synth_tl([(0.0, 1000.0)])),
        (1050, synth_tl([(0.0, 1050.0)])),
        (2000, synth_tl([(0.0, 2000.0)])),
    )
    for n_gpus in (2, 3):
        keys = [str(i) for i in range(n_gpus)]
        for hw_combo in product(hw_states, repeat=n_gpus):
            hw_map = {keys[i]: hw_combo[i][1] for i in range(n_gpus)}
            for tl_combo in product(tl_states, repeat=n_gpus):
                tl_map = {keys[i]: tl_combo[i][1] for i in range(n_gpus)}
                expected_spans = {
                    keys[i]: tl_combo[i][0]
                    for i in range(n_gpus)
                    if tl_combo[i][0] is not None
                }
                chosen = pipeline._choose_display_gpu(keys, hw_map, tl_map)
                chosen_pre = pipeline._choose_display_gpu(
                    keys, hw_map, tl_map, valid_spans=expected_spans
                )
                assert chosen == chosen_pre
                notice = pipeline._display_gpu_notice(keys, chosen, hw_map, tl_map)
                notice_pre = pipeline._display_gpu_notice(
                    keys, chosen, hw_map, tl_map, valid_spans=expected_spans
                )
                assert notice == notice_pre

                has_skew = (
                    len(expected_spans) >= 2
                    and max(expected_spans.values()) * 10 > min(expected_spans.values()) * 11
                )
                should_notice = chosen != keys[0] or has_skew
                assert (notice is not None) == should_notice
                if notice is not None:
                    assert notice.startswith(f"overview.png shows GPU {chosen}")
                    if "shortest" in notice:
                        assert chosen in expected_spans
                        assert expected_spans[chosen] == min(expected_spans.values())
                    if f"among {n_gpus} GPUs" in notice:
                        assert len(expected_spans) == n_gpus
                    if len(expected_spans) < 2:
                        assert "among " not in notice
                    if chosen not in expected_spans and has_skew:
                        assert f"{len(expected_spans)}/{n_gpus} GPUs; range " in notice
                        assert "no valid timeline span" in notice


def test_profile_exports_perfetto_trace_with_only_selected_false(call, monkeypatch):
    """Default Perfetto export passes only_selected=False so all SMs within budget are kept."""
    source, inputs, out, _ = call
    seen: list[bool] = []
    real_write = pipeline.trace.write

    def spy(*args, **kwargs):
        seen.append(kwargs.get("only_selected"))
        return real_write(*args, **kwargs)

    monkeypatch.setattr(pipeline.trace, "write", spy)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.PASS, result.error
    assert seen == [False]


# One profile call at a time on a machine (Spec 3). The three outcomes must stay distinct:
# acquired (proceed), already held (code 2), and lock mechanism failure (code 3).


def test_a_second_call_on_this_machine_is_refused_and_says_so(call):
    """And the refusal has somewhere to be read: the call is refused before it makes its
    own directory now (the lock comes first), so one is made for the feedback alone,
    because UI 3.2 says a code 2 always has a feedback.json."""
    source, inputs, out, _ = call
    with pipeline.OneCall():
        result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert (result.code, result.who) == (2, "user")
    assert result.out is not None and result.read == "feedback.json"
    feedback = json.loads((Path(result.out) / "feedback.json").read_text())
    (problem,) = feedback["problems"]
    assert problem["what"] == pipeline.HELD and problem["who"] == "user"


def test_a_result_with_no_directory_names_no_file_to_read(call, monkeypatch):
    """A call refused before it had a directory has nothing for the caller to read, so
    `read` is None. It used to say "summary.json", which sends the reader after a file
    that was never written - and `out` is None in the same breath, so there is not even
    a directory to look in."""
    source, inputs, out, _ = call

    def nowhere(input_dir, out_dir):
        return None

    monkeypatch.setattr(pipeline, "_somewhere_to_explain", nowhere)
    with pipeline.OneCall():
        result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert result.out is None and result.read is None and result.files == {}
    assert json.loads(result.line())["read"] is None  # and it says so on the wire


def test_the_lock_is_taken_before_the_artifact_directory_is_made(call, monkeypatch):
    """`clean` takes the same lock, so acquiring it before creating the artifact directory
    prevents `clean` from removing the directory under an active call."""
    made = []
    directory = pipeline._artifact_dir

    def watched(input_dir, out_dir):
        made.append(pipeline.clean())  # refused, so the lock is held; deletes nothing
        return directory(input_dir, out_dir)

    monkeypatch.setattr(pipeline, "_artifact_dir", watched)
    source, inputs, out, _ = call
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == 0
    assert made == [(0, pipeline.HELD_FOR_CLEAN)]


def test_the_fallback_name_is_explained_to_whoever_is_refused(call, monkeypatch):
    """When hostname falls back to ANY_MACHINE, the refusal message includes that notice."""
    monkeypatch.setattr(pipeline.socket, "gethostname", lambda: "")
    source, inputs, out, _ = call
    with pipeline.OneCall() as lock:
        assert lock.notice is not None
        result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    (problem,) = json.loads((Path(result.out) / "feedback.json").read_text())["problems"]
    assert problem["what"].startswith(pipeline.HELD)
    assert pipeline.ANY_MACHINE in problem["what"]
    assert problem["who"] == "user"


def test_the_lock_is_given_back_after_a_call(call):
    """Whatever the call did: the next one on this machine must not be refused."""
    source, inputs, out, _ = call
    first = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    second = pipeline.profile(source, inputs, HardwareMode.OFF, out / "again")
    assert first.code == 0 and second.code == 0
    with pipeline.OneCall():  # free again
        pass


def test_a_lock_that_does_not_work_is_the_engines_own_failure(call, monkeypatch):
    """A file system that has no flock, or no permission to take one: code 3, and the
    call is not started. Going on without the lock is what must not happen."""
    started = []
    monkeypatch.setattr(pipeline._Call, "run", lambda self: started.append(1))

    def refuses(handle, how):
        raise OSError(45, "Operation not supported")

    monkeypatch.setattr(pipeline.fcntl, "flock", refuses)
    source, inputs, out, _ = call
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == 3 and started == []
    assert "could not be taken" in result.error and "was not started" in result.error


def test_the_lock_file_is_named_after_this_machine():
    """Several machines can share one home directory: the two containers of the GPU box
    do, so a lock without the machine's name in it would refuse a call on the other one."""
    file, notice = pipeline._lock_file()
    assert file.parent == paths.engine_dir() and notice is None
    assert file.name == f"profile.{socket.gethostname()}.lock"


@pytest.mark.parametrize(
    "name", ["", ".", "../elsewhere", "a/b", "-dash"], ids=lambda n: n or "empty"
)
def test_a_machine_name_that_cannot_be_a_file_name_falls_back_and_says_so(name, monkeypatch):
    monkeypatch.setattr(pipeline.socket, "gethostname", lambda: name)
    file, notice = pipeline._lock_file()
    assert file.name == f"profile.{pipeline.ANY_MACHINE}.lock"
    assert notice is not None and repr(name) in notice


def test_the_fallback_name_is_said_in_the_summary(call, monkeypatch):
    monkeypatch.setattr(pipeline.socket, "gethostname", lambda: "")
    source, inputs, out, _ = call
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    summary = json.loads((Path(result.out) / "summary.json").read_text())
    assert any(pipeline.ANY_MACHINE in notice for notice in summary["notices"])


def test_clean_refuses_while_a_call_is_running(private_runs):
    """A call's own artifacts are under this directory: emptying it while one runs would
    delete the call's own output from under it."""
    (private_runs / "old").mkdir(parents=True)
    (private_runs / "old" / "summary.json").write_text("x" * 7)
    with pipeline.OneCall():
        freed, refused = pipeline.clean()
    assert (freed, refused) == (0, pipeline.HELD_FOR_CLEAN)
    assert (private_runs / "old" / "summary.json").exists()
    assert pipeline.clean() == (7, None)  # and it works once the call is over


def test_a_whole_call_leaves_nothing_in_the_home_outside_the_engines_own_directory(
    call, private_home
):
    """A full profile call writes inside HOME only under paths.engine_dir()."""
    source, inputs, out, _ = call
    assert sorted(private_home.rglob("*")) == [], "this test's home did not start empty"
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code == ExitCode.PASS
    allowed = paths.left_by_a_call(out)
    outside = [
        str(one)
        for one in sorted(private_home.rglob("*"))
        if not any(one == where or where in one.parents for where in allowed)
    ]
    assert outside == [], f"a call left these in the home: {outside}"
    assert paths.engine_dir().parent == private_home, (
        "the engine's own directory is not under the home this call ran under, so the "
        "sweep above was looking at a home the engine never writes in - which is what a "
        "path worked out when the module was imported does"
    )
    assert sorted(one.name for one in paths.engine_dir().iterdir()), (
        "the engine's own directory under this home is empty, so the call wrote none of "
        "its own things and the sweep above was looking at nothing"
    )


def test_default_hw_devices_is_first_with_public_skipped_first_and_explicit_all_override(
    call, monkeypatch
):
    """P0-2: WEAVEPROF_HW_DEVICES defaults to primary-only (`first`) with public
    `skipped_first: True` in summary.json; explicit `WEAVEPROF_HW_DEVICES=all` samples all GPUs."""
    from weaveprof.engine.formats.run import RunSpec

    # 1. Unit precedence checks for _hw_devices_first().
    monkeypatch.delenv("WEAVEPROF_HW_DEVICES", raising=False)
    assert pipeline._hw_devices_first(RunSpec(run=["true"])) is True
    assert pipeline._hw_devices_first(RunSpec(run=["true"], env={"WEAVEPROF_HW_DEVICES": ""}))
    assert pipeline._hw_devices_first(RunSpec(run=["true"], env={"WEAVEPROF_HW_DEVICES": "first"}))
    assert pipeline._hw_devices_first(
        RunSpec(run=["true"], env={"WEAVEPROF_HW_DEVICES": "all"})
    ) is False
    assert pipeline._hw_devices_first(
        RunSpec(run=["true"], env={"WEAVEPROF_HW_DEVICES": "  ALL "})
    ) is False
    monkeypatch.setenv("WEAVEPROF_HW_DEVICES", "all")
    assert pipeline._hw_devices_first(RunSpec(run=["true"])) is False
    # Explicit spec.env overrides os.environ.
    assert pipeline._hw_devices_first(RunSpec(run=["true"], env={"WEAVEPROF_HW_DEVICES": "first"}))
    assert pipeline._hw_devices_first(RunSpec(run=["true"], env={"WEAVEPROF_HW_DEVICES": ""}))
    monkeypatch.delenv("WEAVEPROF_HW_DEVICES", raising=False)

    # 2. End-to-end 2-GPU default (WEAVEPROF_HW_DEVICES unset) vs explicit "all".
    source, inputs, out, _ = call
    orig_prog = (inputs / "run_once.py").read_text()
    two_gpu_prog = (
        orig_prog
        + """
out2 = os.path.join(plan["out_dir"], f"process-{os.getpid() + 100000}")
os.makedirs(out2)
result2 = dict(result, pid=os.getpid() + 100000, device={"ordinal": 1, "uuid": "u1"}, outputs={})
for c_num, outs in result["outputs"].items():
    result2["outputs"][c_num] = {}
    for k_name, meta in outs.items():
        open(os.path.join(out2, meta["file"]), "wb").write(
            open(os.path.join(out, meta["file"]), "rb").read()
        )
        result2["outputs"][c_num][k_name] = dict(meta)
if plan.get("record_call"):
    open(os.path.join(out2, "records.bin"), "wb").write(
        open(os.path.join(out, "records.bin"), "rb").read()
    )
json.dump(result2, open(os.path.join(out2, "result.json"), "w"))
"""
    )
    (inputs / "run_once.py").write_text(two_gpu_prog)
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.DIRECT, "hw ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run

    def procs_of(out_dir: Path) -> list[tuple[int, str]]:
        loaded = [json.loads((p / "result.json").read_text()) for p in out_dir.glob("process-*")]
        loaded.sort(key=lambda r: (r["device"]["ordinal"], r["pid"]))
        return [(r["pid"], r["device"]["uuid"]) for r in loaded]

    seen_runs: list[str] = []

    def fake_runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        seen_runs.append(out_dir.name)
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name.startswith("run6-"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(
        pipeline.capture,
        "read",
        lambda platform, out_dir, sudo_cleanup=False: _make_hw_capture(
            procs_of(out_dir), 200000, in_window=True, sampled_indices={0}
        ),
    )

    # Default (no WEAVEPROF_HW_DEVICES): GPU 0 sampled -> PASS, GPU 1 has public skipped_first=True,
    # GPU 0 displayed without spurious non-default notice.
    out_def = out.parent / "default-first"
    res_def = pipeline.profile(source, inputs, HardwareMode.DIRECT, out_def)
    assert res_def.code == ExitCode.PASS, res_def.error
    assert [n for n in seen_runs if n.startswith("run6-")] == ["run6-record"]
    summary_def = json.loads((out_def / "summary.json").read_text())
    assert summary_def["per_gpu"][0]["hardware"]["available"] is True
    assert summary_def["per_gpu"][1]["hardware"] == {
        "available": False,
        "why": pipeline._FIRST_ONLY_WHY,
        "skipped_first": True,
    }
    assert summary_def["shown_in_figure"]["gpu"] == 0
    assert not any("overview.png shows GPU" in n for n in summary_def["notices"])

    # Explicit WEAVEPROF_HW_DEVICES=all: missing GPU 1 is NOT skipped -> triggers retry & fails.
    seen_runs.clear()
    run_cfg = json.loads((inputs / "run.json").read_text())
    run_cfg["env"] = {"WEAVEPROF_HW_DEVICES": "all"}
    (inputs / "run.json").write_text(json.dumps(run_cfg))
    out_all = out.parent / "explicit-all"
    res_all = pipeline.profile(source, inputs, HardwareMode.DIRECT, out_all)
    assert (res_all.code, res_all.who) == (ExitCode.STOP, "user")
    assert Check.ENVIRONMENT in res_all.failed
    assert [n for n in seen_runs if n.startswith("run6-")] == [
        "run6-record",
        "run6-record-lowfreq",
    ]
    summary_all = json.loads((out_all / "summary.json").read_text())
    assert "skipped_first" not in summary_all["per_gpu"][1]["hardware"]


def test_profile_forwards_observed_mangled_symbols_to_compiled_kernel_disambiguation(
    call, monkeypatch
):
    """P0-3: _observed_mangled extracts launch-ordered unique symbols from Run 1/3 and forwards
    them to checks.compiled_kernel so multi-template / anonymous-namespace builds disambiguate."""
    import numpy as np

    from weaveprof.engine.model import CaptureData

    k_dtype = [
        ("pid", "<i8"),
        ("device", "<i8"),
        ("start", "<i8"),
        ("end", "<i8"),
        ("name", "<i8"),
    ]
    # 1. Direct unit check of _observed_mangled().
    assert pipeline._observed_mangled(None) == ()
    empty_cap = CaptureData("fake", "0", np.zeros(0, k_dtype), (), (), None)
    assert pipeline._observed_mangled(empty_cap) == ()
    mixed_rows = np.array(
        [(1, 0, 10, 20, 1), (1, 0, 30, 40, 0), (1, 0, 50, 60, 1), (1, 0, 70, 80, 99)],
        dtype=k_dtype,
    )
    mixed_cap = CaptureData("fake", "0", mixed_rows, ("a", "b"), ("_Z1av", "_Z1bv"), None)
    assert pipeline._observed_mangled(mixed_cap) == ("_Z1bv", "_Z1av")

    # 2. End-to-end disambiguation with real checks._binary.compiled_kernel (not fixture stub!).
    from weaveprof.engine.checks._binary import compiled_kernel as real_compiled

    source, inputs, out, _ = call
    orig_int = "_ZN38_GLOBAL__N__6a1b2c3d_9_foo_cu_123456781kIiEEvPT_"
    orig_float = "_ZN38_GLOBAL__N__6a1b2c3d_9_foo_cu_123456781kIfEEvPT_"
    inst_int = "_ZN46_GLOBAL__N__deadbeefcafebabe_9_foo_cu_998877661kIiEEvPT_"
    inst_float = "_ZN46_GLOBAL__N__deadbeefcafebabe_9_foo_cu_998877661kIfEEvPT_"

    probe = pipeline.probe_format.load(inputs, source)
    plan = pipeline.inject.plan(probe, source)
    tag_ids = frozenset(s.id | (0 if s.before else records.TAG_END) for s in plan.sites)

    seen_observed: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def spy_compiled(orig_bins, inst_bins, plan_arg, plat, *, observed_inst=(), observed_orig=()):
        seen_observed.append((tuple(observed_inst), tuple(observed_orig)))
        return real_compiled(
            orig_bins,
            inst_bins,
            plan_arg,
            plat,
            observed_inst=observed_inst,
            observed_orig=observed_orig,
        )

    monkeypatch.setattr(checks, "compiled_kernel", spy_compiled)
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.OFF, "trace ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])

    class FakeFrontend:
        def find_binaries(self, copy, home, kernel_name):
            return [copy / "k.o"]

    class FakeVendor:
        name = "nvidia"

        def power_scope(self, env=None, *, wide=False):
            return dict(env or {})

        def read_binaries(self, files):
            path = files[0]
            if path.parent.name == "orig":
                return (
                    Instance(path, orig_int, "sm_90a", 32, 0, {"HGMMA": 1}, frozenset()),
                    Instance(path, orig_float, "sm_90a", 32, 0, {"HGMMA": 1}, frozenset()),
                )
            return (
                Instance(path, inst_int, "sm_90a", 32, 0, {"HGMMA": 1}, tag_ids),
                Instance(path, inst_float, "sm_90a", 32, 0, {"HGMMA": 1}, tag_ids),
            )

    monkeypatch.setattr(pipeline, "frontend_of", lambda name: FakeFrontend())
    monkeypatch.setattr(pipeline, "vendor_of", lambda platform: FakeVendor())
    real_runner_run = pipeline.runner.run

    def fake_runner(copy_dir, spec, run_plan, command_prefix, extra_env, out_dir):
        outcome = real_runner_run(copy_dir, spec, run_plan, command_prefix, extra_env, out_dir)
        if out_dir.name in {"run1-orig", "run3-inst", "run4-inst", "run5-orig", "run6-record"}:
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def fake_read(platform, out_dir, sudo_cleanup=False):
        (proc_dir,) = out_dir.glob("process-*")
        pid = json.loads((proc_dir / "result.json").read_text())["pid"]
        sym = orig_int if out_dir.name in {"run1-orig", "run5-orig"} else inst_int
        n_calls = 2 if out_dir.name == "run6-record" else pipeline.TIMED
        rows = [
            (pid, 0, 1_000_000 + i * 200_000, 1_000_000 + i * 200_000 + 2010, 0)
            for i in range(n_calls)
        ]
        return CaptureData("fake", "0", np.array(rows, dtype=k_dtype), ("k",), (sym,), None)

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.capture, "read", fake_read)

    dest = out.parent / "disambig-anon"
    res = pipeline.profile(source, inputs, HardwareMode.OFF, dest)
    assert res.code == ExitCode.PASS, res.error
    assert seen_observed == [((inst_int,), (orig_int,))]
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["kernel"]["compiled"] == inst_int


def test_short_kernel_alignment_omission_surfaces_in_summary_and_result_notices(call, monkeypatch):
    """P1-4: when hardware curves are omitted due to >1% alignment error, both
    summary.json['notices'] and ProfileResult.notices explicitly report the mismatch,
    and no overview.png is drawn without the Panel A the caller asked for."""
    source, inputs, out, _ = call
    # Explicit WEAVEPROF_HW_DEVICES=all: >1% alignment skew omits the curves and refuses the figure.
    run_cfg = json.loads((inputs / "run.json").read_text())
    run_cfg["env"] = {"WEAVEPROF_HW_DEVICES": "all"}
    (inputs / "run.json").write_text(json.dumps(run_cfg))

    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.DIRECT, "hw ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run

    def fake_runner(copy_dir, spec, run_plan, command_prefix, extra_env, out_dir):
        outcome = real_runner_run(copy_dir, spec, run_plan, command_prefix, extra_env, out_dir)
        if out_dir.name.startswith("run6-"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def read_skewed(platform, out_dir, sudo_cleanup=False):
        loaded = [json.loads((p / "result.json").read_text()) for p in out_dir.glob("process-*")]
        procs = [(r["pid"], r["device"]["uuid"]) for r in loaded]
        cap = _make_hw_capture(procs, 50000, in_window=True, sampled_indices={0})
        # Stretch 2010 ns kernel window by 70 ns (~3.37%, >3% cap) so align_hardware omits curves.
        cap.kernels["end"][0] += 70
        return cap

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.capture, "read", read_skewed)

    dest = out.parent / "align-omit"
    res = pipeline.profile(source, inputs, HardwareMode.DIRECT, dest)
    assert (res.code, res.who) == (ExitCode.STOP, "user")
    assert not (dest / "overview.png").exists()
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["per_gpu"][0]["hardware"]["available"] is False
    assert summary["per_gpu"][0]["hardware"]["alignment_error_pct"] > 3.0

    def has_omission_notice(ns: list[str] | tuple[str, ...]) -> bool:
        return any(
            "hardware curves omitted on GPU 0:" in n
            and "%" in n
            and "exceeds alignment tolerance" in n
            for n in ns
        )

    assert has_omission_notice(summary["notices"])
    assert has_omission_notice(res.notices)
    assert has_omission_notice(json.loads(res.line())["notices"])

    # Boundary precision check: notice reports "1.001%" (never contradictory "1.00%").
    notice_1001 = pipeline._alignment_omission_notice("0", 1.001)
    assert "1.001%" in notice_1001 and "1.00%" not in notice_1001
    assert "exceeds alignment tolerance" in notice_1001
    notice_tiny = pipeline._alignment_omission_notice("0", 1.0)
    assert ">1.000%" in notice_tiny and "1.00%" not in notice_tiny

    # End-to-end 1.001% boundary: 1_000_000 ns kernel vs 1_010_010 ns timeline (10_010 ns > 5 us).
    real_read_tl = pipeline.decode.read_timeline

    def stretch_tl_1001(path, final, plan_arg, **kwargs):
        tl = real_read_tl(path, final, plan_arg, **kwargs)
        warps = tl.warps.copy()
        warps["start"] = 0.0
        warps["end"] = 1_010_010.0
        return type(tl)(**{**tl.__dict__, "warps": warps})

    def read_window_1m(platform, out_dir, sudo_cleanup=False):
        loaded = [json.loads((p / "result.json").read_text()) for p in out_dir.glob("process-*")]
        procs = [(r["pid"], r["device"]["uuid"]) for r in loaded]
        cap = _make_hw_capture(procs, 50000, in_window=True, sampled_indices={0})
        cap.kernels["end"][0] = cap.kernels["start"][0] + 1_000_000
        return cap

    monkeypatch.setattr(pipeline.decode, "read_timeline", stretch_tl_1001)
    monkeypatch.setattr(pipeline.capture, "read", read_window_1m)
    dest_1001 = out.parent / "align-omit-1001"
    res_1001 = pipeline.profile(source, inputs, HardwareMode.DIRECT, dest_1001)
    assert (res_1001.code, res_1001.who) == (ExitCode.STOP, "user")
    assert not (dest_1001 / "overview.png").exists()
    summary_1001 = json.loads((dest_1001 / "summary.json").read_text())
    assert summary_1001["per_gpu"][0]["hardware"]["alignment_error_pct"] == 1.001
    for ns in (
        summary_1001["notices"],
        res_1001.notices,
        json.loads(res_1001.line())["notices"],
    ):
        matches = [n for n in ns if "hardware curves omitted on GPU 0:" in n]
        assert len(matches) == 1
        assert "1.001%" in matches[0] and "1.00%" not in matches[0]
        assert "exceeds alignment tolerance" in matches[0]


def test_figure_zoom_metadata_written_to_shown_in_figure_and_omitted_when_absent(
    call, monkeypatch
):
    """P1-6: figure.write() zoom metadata populates shown_in_figure['zoom_cta'/'zoom_reason']
    only when Panel D was rendered, and stays absent when omitted or mocked as None/{}."""
    source, inputs, out, _ = call
    real_write = pipeline.figure.write

    # 1. Panel D rendered with zoom_cta and zoom_reason.
    monkeypatch.setattr(
        pipeline.figure,
        "write",
        lambda *a, **k: (
            real_write(*a, **k),
            {"zoom_cta": 2, "zoom_reason": "highest wait share (p50=12.3 us)"},
        )[1],
    )
    out1 = out.parent / "zoom-present"
    res1 = pipeline.profile(source, inputs, HardwareMode.OFF, out1)
    assert res1.code == ExitCode.PASS, res1.error
    shown1 = json.loads((out1 / "summary.json").read_text())["shown_in_figure"]
    assert shown1["zoom_cta"] == 2
    assert shown1["zoom_reason"] == "highest wait share (p50=12.3 us)"

    # 2. Panel D rendered with zoom_cta=0 and zoom_reason=None (zero is valid, null reason omitted).
    monkeypatch.setattr(
        pipeline.figure,
        "write",
        lambda *a, **k: (real_write(*a, **k), {"zoom_cta": 0, "zoom_reason": None})[1],
    )
    out2 = out.parent / "zoom-cta0"
    res2 = pipeline.profile(source, inputs, HardwareMode.OFF, out2)
    assert res2.code == ExitCode.PASS, res2.error
    shown2 = json.loads((out2 / "summary.json").read_text())["shown_in_figure"]
    assert shown2["zoom_cta"] == 0
    assert "zoom_reason" not in shown2

    # 3. Sparse kernel / mock returning {} or None -> no zoom_cta or zoom_reason keys written.
    for fake_ret, label in (({}, "zoom-empty"), (None, "zoom-none")):
        monkeypatch.setattr(
            pipeline.figure,
            "write",
            lambda *a, _ret=fake_ret, **k: (real_write(*a, **k), _ret)[1],
        )
        dest = out.parent / label
        res = pipeline.profile(source, inputs, HardwareMode.OFF, dest)
        assert res.code == ExitCode.PASS, res.error
        shown = json.loads((dest / "summary.json").read_text())["shown_in_figure"]
        assert set(shown) == {"gpu", "sm", "cta"}


def test_plan_inputs_offline_validation_diff_errors_and_strict_read_only(
    call, tmp_path, private_home, monkeypatch
):
    """P2-7: pipeline.plan_inputs() validates inputs offline without GPUs, locks, or writes,
    optionally emits an injection diff, and raises Rejected on invalid paths/probe/run specs."""
    source, inputs, _, _ = call

    # Fail loudly if plan_inputs ever touches platform detection or the profile lock.
    monkeypatch.setattr(
        pipeline,
        "detect_platform",
        lambda: (_ for _ in ()).throw(AssertionError("plan_inputs must not touch GPUs")),
    )
    src_before = {
        str(p.relative_to(source)): p.read_bytes() for p in sorted(source.rglob("*")) if p.is_file()
    }
    in_before = {
        str(p.relative_to(inputs)): p.read_bytes() for p in sorted(inputs.rglob("*")) if p.is_file()
    }

    # 1. Succeeds offline with include_diff=False and include_diff=True, even while OneCall is held!
    assert not paths.engine_dir().exists()
    plan_no_diff = pipeline.plan_inputs(source, inputs, include_diff=False)
    assert not paths.engine_dir().exists()  # no lock or cache directory created
    assert plan_no_diff["schema"] == 1
    assert plan_no_diff["code"] == int(ExitCode.PASS)
    assert plan_no_diff["kernel"] == "k"
    assert plan_no_diff["frontend"] == "cuda_cpp"
    assert "k.cu" in plan_no_diff["sources"]
    assert len(plan_no_diff["sites"]) == 2
    assert all(
        {"id", "file", "line", "before", "sync", "slot", "marks"} <= set(s)
        for s in plan_no_diff["sites"]
    )
    assert len(plan_no_diff["scopes"]) == 1 and plan_no_diff["scopes"][0]["is_kernel_entry"] is True
    assert "diff" not in plan_no_diff
    assert json.loads(json.dumps(plan_no_diff)) == plan_no_diff

    with pipeline.OneCall():
        plan_with_diff = pipeline.plan_inputs(source, inputs, include_diff=True)
    assert "diff" in plan_with_diff
    assert "WP_KERNEL_SCOPE();" in plan_with_diff["diff"]
    assert "WP_REC(" in plan_with_diff["diff"]

    # Source and input directories remain byte-for-byte untouched.
    assert {
        str(p.relative_to(source)): p.read_bytes() for p in sorted(source.rglob("*")) if p.is_file()
    } == src_before
    assert {
        str(p.relative_to(inputs)): p.read_bytes() for p in sorted(inputs.rglob("*")) if p.is_file()
    } == in_before

    # 2. Works without run.json (probe.json-only offline planning).
    probe_only = tmp_path / "probe_only"
    probe_only.mkdir()
    (probe_only / "probe.json").write_bytes((inputs / "probe.json").read_bytes())
    assert pipeline.plan_inputs(source, probe_only)["kernel"] == "k"

    # 3. Rejects missing directories and input_dir inside source_dir.
    with pytest.raises(Rejected) as missing_src:
        pipeline.plan_inputs(tmp_path / "no-src", inputs)
    assert missing_src.value.problems[0].where == "source_dir"
    with pytest.raises(Rejected) as missing_in:
        pipeline.plan_inputs(source, tmp_path / "no-in")
    assert missing_in.value.problems[0].where == "input_dir"
    nested_in = source / "nested_inputs"
    nested_in.mkdir()
    with pytest.raises(Rejected) as inside_err:
        pipeline.plan_inputs(source, nested_in)
    assert "inside the source directory" in inside_err.value.problems[0].what
    nested_in.rmdir()

    # 4. Rejects invalid run.json when present and illegal probe.json line.
    bad_run = tmp_path / "bad_run"
    bad_run.mkdir()
    (bad_run / "probe.json").write_bytes((inputs / "probe.json").read_bytes())
    (bad_run / "run.json").write_text("{not valid json")
    with pytest.raises(Rejected):
        pipeline.plan_inputs(source, bad_run)

    bad_probe = tmp_path / "bad_probe"
    bad_probe.mkdir()
    probe_doc = json.loads((inputs / "probe.json").read_text())
    probe_doc["regions"][0]["lines"] = [1, 1]  # outside function body / illegal line
    (bad_probe / "probe.json").write_text(json.dumps(probe_doc))
    with pytest.raises(Rejected):
        pipeline.plan_inputs(source, bad_probe)

    # 5. Temp-root isolation: TMPDIR / tempfile.tempdir pointing inside source_dir,
    #    source_dir/cache, input_dir, or a symlink to source_dir never touches protected trees.
    src_cache = source / "cache"
    src_cache.mkdir()
    link_to_src = tmp_path / "link_to_src"
    link_to_src.symlink_to(source)
    for bad_tmp in (source, src_cache, inputs, link_to_src):
        with monkeypatch.context() as mp:
            mp.setattr(pipeline.tempfile, "tempdir", str(bad_tmp))
            mp.setenv("TMPDIR", str(bad_tmp))
            planned = pipeline.plan_inputs(source, inputs, include_diff=True)
            assert "diff" in planned and "WP_KERNEL_SCOPE();" in planned["diff"]
        # Neither source_dir (nor cache/) nor input_dir gained any temp subdir or file.
        assert list(src_cache.iterdir()) == []
        assert {
            str(p.relative_to(source)): p.read_bytes()
            for p in sorted(source.rglob("*"))
            if p.is_file()
        } == src_before
        assert {
            str(p.relative_to(inputs)): p.read_bytes()
            for p in sorted(inputs.rglob("*"))
            if p.is_file()
        } == in_before
    src_cache.rmdir()

    # When NO writable temp root outside source/inputs exists (both when TMPDIR points inside
    # source_dir AND when all temp env vars are cleared while cwd == source_dir), refuse cleanly
    # with Check.ENVIRONMENT and perform zero O_CREAT write probes inside source_dir or input_dir.
    import os

    real_os_open = os.open
    create_calls: list[str] = []

    def spy_open(path, flags, *args, **kwargs):
        if flags & os.O_CREAT:
            create_calls.append(os.fspath(path))
        return real_os_open(path, flags, *args, **kwargs)

    for tmpdir_val in (str(source), None):
        create_calls.clear()
        with monkeypatch.context() as mp:
            mp.chdir(source)
            mp.setattr(pipeline.tempfile, "tempdir", None)
            if tmpdir_val is None:
                mp.delenv("TMPDIR", raising=False)
            else:
                mp.setenv("TMPDIR", tmpdir_val)
            mp.delenv("TEMP", raising=False)
            mp.delenv("TMP", raising=False)
            mp.setattr(pipeline, "_PLAN_TMP_FALLBACKS", ())
            mp.setattr(os, "open", spy_open)
            with pytest.raises(Rejected) as no_tmp:
                pipeline.plan_inputs(source, inputs, include_diff=True)
            assert no_tmp.value.problems[0].check == Check.ENVIRONMENT
        assert create_calls == []
    assert {
        str(p.relative_to(source)): p.read_bytes() for p in sorted(source.rglob("*")) if p.is_file()
    } == src_before


# --- Card 011 Phase 1B end-to-end regressions --------------------------------


def test_run6_output_verification_closes_loop_and_alerts_degenerate_outputs(call, monkeypatch):
    """Run 6 saves call RECORD_CALL outputs (including low-freq retry), blocks if run 6 diverges
    from original, reports recorded_call_verified & verified_tensors, and emits a non-blocking
    notice on degenerate all-zero outputs."""
    source, inputs, out, _ = call
    real_runner_run = pipeline.runner.run
    seen_save_outputs: dict[str, tuple[int, ...]] = {}

    def spy_runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        seen_save_outputs[out_dir.name] = plan.save_outputs
        return real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)

    monkeypatch.setattr(pipeline.runner, "run", spy_runner)

    # 1. Normal pass verifies run 6 call 4 without touching run 4 timing.
    out_ok = out.parent / "run6-ok"
    res_ok = pipeline.profile(source, inputs, HardwareMode.OFF, out_ok)
    assert res_ok.code == ExitCode.PASS, res_ok.error
    assert seen_save_outputs["run6-record"] == (pipeline.RECORD_CALL,)
    assert seen_save_outputs["run4-inst"] == ()
    sum_ok = json.loads((out_ok / "summary.json").read_text())
    out_chk = sum_ok["checks"]["output"]
    assert out_chk["recorded_call_verified"] is True
    assert out_chk["verified_tensors"] == [
        {"name": "x", "dtype": "<f4", "shape": [4], "elements": 4, "comparisons": 7}
    ]
    assert out_chk["degenerate_outputs"] == []

    # 2. Corrupt ONLY run 6's recorded call output while runs 1, 3, 5 match -> MUST block!
    orig_prog = (inputs / "run_once.py").read_text()
    corrupt_run6 = orig_prog.replace(
        'struct.pack("<4f", 3, 3, 3, 3)',
        (
            'struct.pack("<4f", 9, 3, 3, 3) if plan.get("record_call") '
            'else struct.pack("<4f", 3, 3, 3, 3)'
        ),
    )
    (inputs / "run_once.py").write_text(corrupt_run6)
    out_bad = out.parent / "run6-bad"
    res_bad = pipeline.profile(source, inputs, HardwareMode.OFF, out_bad)
    assert (res_bad.code, res_bad.who) == (ExitCode.STOP, "user")
    assert Check.OUTPUT in res_bad.failed
    sum_bad = json.loads((out_bad / "summary.json").read_text())
    assert sum_bad["checks"]["output"]["recorded_call_verified"] is False
    fb_bad = json.loads((out_bad / "feedback.json").read_text())
    assert any(p["measured"].get("run") == 6 for p in fb_bad["problems"])

    # 3. Low-frequency retry run6-record-lowfreq also saves RECORD_CALL and verifies output.
    (inputs / "run_once.py").write_text(orig_prog)
    seen_save_outputs.clear()
    with monkeypatch.context() as mp:
        mp.setattr(
            pipeline.capture,
            "available",
            lambda platform, mode: (mode == HardwareMode.DIRECT, "hw ready"),
        )
        mp.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])

        def spy_runner_hw(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
            seen_save_outputs[out_dir.name] = plan.save_outputs
            outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
            if out_dir.name.startswith("run6-"):
                raw = out_dir / pipeline.capture.RAW_DIR
                raw.mkdir(parents=True, exist_ok=True)
                (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
            return outcome

        def read_retry_ok(platform, out_dir, sudo_cleanup=False):
            loaded = [
                json.loads((p / "result.json").read_text()) for p in out_dir.glob("process-*")
            ]
            procs = [(r["pid"], r["device"]["uuid"]) for r in loaded]
            low = out_dir.name == "run6-record-lowfreq"
            return _make_hw_capture(procs, 20000 if low else 50000, in_window=low)

        mp.setattr(pipeline.runner, "run", spy_runner_hw)
        mp.setattr(pipeline.capture, "read", read_retry_ok)
        out_lf = out.parent / "run6-lowfreq-ok"
        res_lf = pipeline.profile(source, inputs, HardwareMode.DIRECT, out_lf)
        assert res_lf.code == ExitCode.PASS, res_lf.error
        assert seen_save_outputs["run6-record-lowfreq"] == (pipeline.RECORD_CALL,)
        sum_lf = json.loads((out_lf / "summary.json").read_text())
        assert sum_lf["checks"]["output"]["recorded_call_verified"] is True

    # 4. Degenerate all-zero output still passes bitwise but alerts in summary & notices.
    zero_prog = orig_prog.replace(
        'struct.pack("<4f", 3, 3, 3, 3)',
        'struct.pack("<4f", 0, 0, 0, 0)',
    )
    (inputs / "run_once.py").write_text(zero_prog)
    out_zero = out.parent / "run6-zero"
    res_zero = pipeline.profile(source, inputs, HardwareMode.OFF, out_zero)
    assert res_zero.code == ExitCode.PASS, res_zero.error
    sum_zero = json.loads((out_zero / "summary.json").read_text())
    assert sum_zero["checks"]["output"]["recorded_call_verified"] is True
    assert sum_zero["checks"]["output"]["degenerate_outputs"][0]["reason"] == "all_zero"
    assert any("all_zero" in n for n in sum_zero["notices"])
    assert any("all_zero" in n for n in res_zero.notices)


def test_pipeline_passthroughs_structured_shown_in_figure_diagnostic_quality_and_spill(
    call, monkeypatch
):
    """Pipeline passes through structured panel_c/panel_d in shown_in_figure, diagnostic_quality
    from decode.summarize, build-log correlated spill summary with severity='high', and
    near-threshold overhead warnings."""
    source, inputs, out, _ = call
    real_write = pipeline.figure.write
    real_summarize = pipeline.decode.summarize

    # 1. Structured panel_c / panel_d metadata from figure.write + diagnostic_quality from decode.
    panel_c = {"sm": 3, "scope": "all_ctas_on_sm", "cta_count": 4, "representative_cta": 0}
    panel_d = {
        "sm": 3,
        "cta": 1,
        "window_us": [10.0, 20.0],
        "selection": "steady_state",
        "iteration_count": 16,
    }
    monkeypatch.setattr(
        pipeline.figure,
        "write",
        lambda *a, **k: (real_write(*a, **k), {"panel_c": panel_c, "panel_d": panel_d})[1],
    )
    diag_q = {
        "grade": "B",
        "events_per_warp": 8.01,
        "unobserved_warps": [],
        "warnings": [],
    }
    monkeypatch.setattr(
        pipeline.decode,
        "summarize",
        lambda *a, **k: {**real_summarize(*a, **k), "diagnostic_quality": diag_q},
    )

    # 2. Build command prints compiler spill stats (0 B in orig, 156 B stores + 84 B loads in final)
    #    and compiled_kernel returns in-loop added stack instruction -> spill severity='high'.
    build_script = (
        "import pathlib, sys; "
        "src = pathlib.Path('k.cu').read_text(); "
        "inst = 'WP_SEGMENT_LOG2' in src; "
        "print(\"compiler info : Compiling entry function '_Z1kPf' for 'sm_90a'\"); "
        "print('compiler info : Function properties for _Z1kPf'); "
        "print('    64 bytes stack frame, 156 bytes spill stores, 84 bytes spill loads' "
        "if inst else '    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads')"
    )
    import shlex

    run_cfg = json.loads((inputs / "run.json").read_text())
    run_cfg["build"] = [f"{shlex.quote(sys.executable)} -c {shlex.quote(build_script)}"]
    run_cfg["env"] = {"INST_US": "109.96"}  # 9.96% near-limit cliff
    (inputs / "run.json").write_text(json.dumps(run_cfg))

    def given_with_loop_spill(original, instrumented, plan, platform, **kwargs):
        ids = [s.id | (0 if s.before else records.TAG_END) for s in plan.sites]
        orig_ops = (Op("FFMA", True),)
        inst_ops = (Op("CS2R", True, ids[0]), Op("STL", True, ids[0]), Op("STG", True, ids[0]))
        orig = Instance(Path("k.o"), "_Z1kPf", "sm_90a", 32, 0, {"HGMMA": 4}, frozenset(), orig_ops)
        inst = Instance(
            Path("k.o"), "_Z1kPf", "sm_90a", 32, 0, {"HGMMA": 4}, frozenset(ids), inst_ops
        )
        return orig, inst

    monkeypatch.setattr(checks, "compiled_kernel", given_with_loop_spill)

    dest = out.parent / "passthrough-all"
    res = pipeline.profile(source, inputs, HardwareMode.OFF, dest)
    assert res.code == ExitCode.PASS, res.error
    summary = json.loads((dest / "summary.json").read_text())

    shown = summary["shown_in_figure"]
    assert shown["gpu"] == 0 and "sm" in shown and "cta" in shown
    assert shown["panel_c"] == panel_c
    assert shown["panel_d"] == panel_d
    assert shown["zoom_cta"] == 1 and shown["zoom_reason"] == "steady_state"

    assert summary["diagnostic_quality"] == diag_q
    assert summary["per_gpu"][0]["diagnostic_quality"] == diag_q

    spill = summary["spill"]
    assert spill["analysis_available"] is True and spill["build_log_available"] is True
    assert spill["original_spill_bytes"]["total_bytes"] == 0
    assert spill["instrumented_spill_bytes"]["spill_stores_bytes"] == 156
    assert spill["instrumented_spill_bytes"]["spill_loads_bytes"] == 84
    assert spill["delta_spill_bytes"]["total_bytes"] == 240
    assert spill["attribution"] == "heuristic" and spill["severity"] == "high"
    assert any("multi-pass profiling" in n for n in summary["notices"])

    assert summary["checks"]["overhead"]["overhead_pct"] == 9.96
    assert summary["checks"]["overhead"]["inst_drift_pct"] == 0.0
    assert "near_limit_warning" in summary["checks"]["overhead"]
    assert any("+9.96%" in n for n in summary["notices"])


def test_overhead_instrumented_drift_notice_reaches_summary_once(call):
    """Runs 3 and 4 at 95 and 125 us: +31.58% between themselves, pooled +10% against the
    original. The call still passes, and summary.json carries one drift notice naming the GPU
    and the re-measurement beside the near-limit notice, under an unchanged top-level schema."""
    source, inputs, out, _ = call
    program = (inputs / "run_once.py").read_text()
    (inputs / "run_once.py").write_text(
        program.replace(
            'inst_us = float(os.environ.get("INST_US", "102"))',
            'inst_us = (95.0 if plan.get("save_outputs") else 125.0) if instrumented else 100.0',
        )
    )
    res = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert res.code == ExitCode.PASS, res.error
    Summary.model_validate_json((out / "summary.json").read_bytes(), by_name=False)
    summary = json.loads((out / "summary.json").read_text())
    overhead = summary["checks"]["overhead"]
    assert overhead["overhead_pct"] == 10.0
    assert overhead["inst_drift_pct"] == 31.58
    drift = [n for n in summary["notices"] if "timed runs (3 and 4)" in n]
    assert drift == [overhead["inst_drift_warning"]]
    assert "GPU 0 +31.58%" in drift[0] and "re-measure" in drift[0]
    assert any("+10.00%" in n for n in summary["notices"])


def test_hardware_env_failures_unified_across_first_only_and_low_confidence(call, monkeypatch):
    """_hardware_env_failures treats real collection failures & all-skipped rows as
    Check.ENVIRONMENT, while low-confidence alignment and alignment-only omissions stay
    non-fatal with explicit notices."""
    # 1. Direct contract checks.
    assert pipeline._hardware_env_failures(
        {"0": (None, {"available": False, "why": "zero samples", "not_collected": True})}
    ) == ["zero samples"]
    assert pipeline._hardware_env_failures(
        {"0": (None, {"available": False, "why": "missing launch", "_launch_missing": True})}
    ) == ["missing launch"]
    assert pipeline._hardware_env_failures(
        {"0": (None, {"available": False, "why": "no hardware samples for this GPU"})}
    ) == ["no hardware samples for this GPU"]
    # All GPUs marked skipped_first with zero targets is never silently ignored.
    assert pipeline._hardware_env_failures(
        {
            "0": (None, {"available": False, "why": "skipped", "skipped_first": True}),
            "1": (None, {"available": False, "why": "skipped", "skipped_first": True}),
        }
    )
    # Low-confidence aligned curves and alignment-only omissions do not fail Check.ENVIRONMENT.
    assert (
        pipeline._hardware_env_failures(
            {
                "0": (
                    "aligned-arr",
                    {
                        "available": True,
                        "alignment_confidence": "low",
                        "alignment_error_pct": 1.4,
                    },
                ),
                "1": (None, {"available": False, "why": "skipped", "skipped_first": True}),
            }
        )
        == []
    )
    assert (
        pipeline._hardware_env_failures(
            {
                "0": (
                    None,
                    {"available": False, "alignment_error_pct": 3.4, "why": "mismatch"},
                )
            }
        )
        == []
    )

    # 2. End-to-end low-confidence alignment under default WEAVEPROF_HW_DEVICES=first -> PASS.
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.DIRECT, "hw ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run
    real_align = pipeline.decode.align_hardware

    def fake_runner(copy_dir, spec, run_plan, command_prefix, extra_env, out_dir):
        outcome = real_runner_run(copy_dir, spec, run_plan, command_prefix, extra_env, out_dir)
        if out_dir.name.startswith("run6-"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def read_ok(platform, out_dir, sudo_cleanup=False):
        loaded = [json.loads((p / "result.json").read_text()) for p in out_dir.glob("process-*")]
        procs = [(r["pid"], r["device"]["uuid"]) for r in loaded]
        return _make_hw_capture(procs, 50000, in_window=True, sampled_indices={0})

    def low_conf_align(timeline, window_ns, samples, hw_source, **kw):
        aligned, block = real_align(timeline, window_ns, samples, hw_source, **kw)
        block["alignment_confidence"] = "low"
        block["alignment_error_pct"] = 1.4
        return aligned, block

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.capture, "read", read_ok)
    monkeypatch.setattr(pipeline.decode, "align_hardware", low_conf_align)

    dest = out.parent / "low-conf"
    res = pipeline.profile(source, inputs, HardwareMode.DIRECT, dest)
    assert res.code == ExitCode.PASS, res.error
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["per_gpu"][0]["hardware"]["alignment_confidence"] == "low"
    assert any("alignment confidence is low on GPU 0 (1.400%" in n for n in summary["notices"])
    assert any("alignment confidence is low on GPU 0 (1.400%" in n for n in res.notices)


def test_hardware_empty_and_all_nan_trigger_retry_and_env_failure(call, monkeypatch):
    """Empty (0-sample) and all-NaN hardware captures—even when carrying alignment_error_pct—
    must trigger low-frequency retry and Check.ENVIRONMENT failure, never alignment-only pass."""
    # 1. Direct contract: not_collected, samples_in_window == 0, and all-None curves all retry
    # and fail Check.ENVIRONMENT even when alignment_error_pct is present.
    row_not_collected = {
        "0": (
            None,
            {
                "available": False,
                "not_collected": True,
                "alignment_error_pct": 0.2,
                "why": "not collected: 0 samples",
            },
        )
    }
    assert pipeline._retryable_hardware_missing(row_not_collected) == ["not collected: 0 samples"]
    assert pipeline._hardware_env_failures(row_not_collected) == ["not collected: 0 samples"]

    row_zero_samples = {
        "0": (
            None,
            {
                "available": False,
                "samples_in_window": 0,
                "alignment_error_pct": 0.2,
                "why": "no sample in window",
            },
        )
    }
    assert pipeline._retryable_hardware_missing(row_zero_samples) == ["no sample in window"]
    assert pipeline._hardware_env_failures(row_zero_samples) == ["no sample in window"]

    row_all_nan = {
        "0": (
            "aligned-arr",
            {
                "available": True,
                "alignment_error_pct": 0.0,
                "curves": {"sm_active": None, "dram_read": None},
            },
        )
    }
    assert pipeline._retryable_hardware_missing(row_all_nan)
    assert pipeline._hardware_env_failures(row_all_nan)

    # 2. End-to-end under HardwareMode.DIRECT: all-NaN aligned curves trigger run6-record-lowfreq
    # retry and block with Check.ENVIRONMENT (never emitting an alignment-omission notice).
    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.DIRECT, "hw ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run
    real_align = pipeline.decode.align_hardware
    run_names: list[str] = []

    def fake_runner(copy_dir, spec, run_plan, command_prefix, extra_env, out_dir):
        run_names.append(out_dir.name)
        outcome = real_runner_run(copy_dir, spec, run_plan, command_prefix, extra_env, out_dir)
        if out_dir.name.startswith("run6-"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def read_all_nan(platform, out_dir, sudo_cleanup=False):
        loaded = [json.loads((p / "result.json").read_text()) for p in out_dir.glob("process-*")]
        procs = [(r["pid"], r["device"]["uuid"]) for r in loaded]
        freq = 10000 if "lowfreq" in out_dir.name else 50000
        return _make_hw_capture(procs, freq, in_window=True, sampled_indices={0})

    def all_nan_align(timeline, window_ns, samples, hw_source, **kw):
        aligned, block = real_align(timeline, window_ns, samples, hw_source, **kw)
        block["curves"] = {k: None for k in (block.get("curves") or {"sm_active": None})}
        block["alignment_error_pct"] = 0.0
        return aligned, block

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.capture, "read", read_all_nan)
    monkeypatch.setattr(pipeline.decode, "align_hardware", all_nan_align)

    dest = out.parent / "all-nan-hw"
    res = pipeline.profile(source, inputs, HardwareMode.DIRECT, dest)
    assert "run6-record-lowfreq" in run_names
    assert (res.code, res.who) == (ExitCode.STOP, "user")
    assert Check.ENVIRONMENT in res.failed
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["per_gpu"][0]["hardware"]["available"] is False
    assert "NaN" in summary["per_gpu"][0]["hardware"]["why"]
    assert not any("exceeds alignment tolerance" in n for n in summary["notices"])


def test_draw_forwards_actual_gpu_index_for_nonzero_and_noncontiguous_gpus(call, monkeypatch):
    """_draw() passes the actual chosen GPU id as `gpu_index` to real `figure.write()` so
    overview.png matches `summary['shown_in_figure']['gpu']` for non-zero and non-contiguous
    GPU ids (e.g. two GPUs '1' and '5' selecting '5')."""
    import numpy as np

    source, inputs, out, _ = call
    orig_prog = (inputs / "run_once.py").read_text()
    two_gpu_prog = (
        orig_prog
        + """
out2 = os.path.join(plan["out_dir"], f"process-{os.getpid() + 100000}")
os.makedirs(out2)
result2 = dict(result, pid=os.getpid() + 100000, device={"ordinal": 5, "uuid": "u5"}, outputs={})
for c_num, outs in result["outputs"].items():
    result2["outputs"][c_num] = {}
    for k_name, meta in outs.items():
        open(os.path.join(out2, meta["file"]), "wb").write(
            open(os.path.join(out, meta["file"]), "rb").read()
        )
        result2["outputs"][c_num][k_name] = dict(meta)
if plan.get("record_call"):
    open(os.path.join(out2, "records.bin"), "wb").write(
        open(os.path.join(out, "records.bin"), "rb").read()
    )
json.dump(result2, open(os.path.join(out2, "result.json"), "w"))
"""
    )
    (inputs / "run_once.py").write_text(two_gpu_prog)

    real_call_run = pipeline._Call._run
    real_read_timeline = pipeline.decode.read_timeline
    real_fig_write = pipeline.figure.write
    fig_calls: list[dict] = []

    def rekey_run(self, *args, **kwargs):
        procs, data = real_call_run(self, *args, **kwargs)
        rekeyed = {"1": procs["0"], "5": procs["1"]}
        return rekeyed, data

    def stretch_gpu1(path, final, plan_arg, **kwargs):
        tl = real_read_timeline(path, final, plan_arg, **kwargs)
        ordinal = json.loads((path.parent / "result.json").read_text())["device"]["ordinal"]
        if ordinal != 5:
            # Make GPU '1' slower (4000 ns) so GPU '5' (2010 ns) is chosen as primary_gpu.
            warps = tl.warps.copy()
            warps["end"] = np.where(warps["end"] > 0, warps["end"] + 1990.0, warps["end"])
            tl = type(tl)(**{**tl.__dict__, "warps": warps})
        return tl

    def spy_fig_write(*args, **kwargs):
        fig_calls.append({"gpu_index": kwargs.get("gpu_index"), "n_gpus": kwargs.get("n_gpus")})
        return real_fig_write(*args, **kwargs)

    monkeypatch.setattr(pipeline._Call, "_run", rekey_run)
    monkeypatch.setattr(pipeline.decode, "read_timeline", stretch_gpu1)
    monkeypatch.setattr(pipeline.figure, "write", spy_fig_write)

    dest = out.parent / "noncontiguous-gpu-5"
    res = pipeline.profile(source, inputs, HardwareMode.OFF, dest)
    assert res.code == ExitCode.PASS, res.error
    assert (dest / "overview.png").is_file()
    assert fig_calls == [{"gpu_index": 5, "n_gpus": 2}]
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["shown_in_figure"]["gpu"] == 5


def test_pipeline_forwards_diagnostic_grade_without_duplicate_summarize(call, monkeypatch):
    """Pipeline precomputes decode.summarize() once per GPU, forwards primary_gpu's
    diagnostic_quality['grade'] to figure.write(diagnostic_grade=...), and reuses the result."""
    source, inputs, out, _ = call
    real_summarize = pipeline.decode.summarize
    real_fig_write = pipeline.figure.write
    summarize_calls = 0
    seen_grades: list[str | None] = []

    def spy_summarize(*args, **kwargs):
        nonlocal summarize_calls
        summarize_calls += 1
        base = real_summarize(*args, **kwargs)
        return {**base, "diagnostic_quality": {"grade": "F", "coverage_pct": 12.0}}

    def spy_fig_write(*args, **kwargs):
        seen_grades.append(kwargs.get("diagnostic_grade"))
        return real_fig_write(*args, **kwargs)

    monkeypatch.setattr(pipeline.decode, "summarize", spy_summarize)
    monkeypatch.setattr(pipeline.figure, "write", spy_fig_write)

    dest = out.parent / "diag-grade-forward"
    res = pipeline.profile(source, inputs, HardwareMode.OFF, dest)
    assert res.code == ExitCode.PASS, res.error
    assert (dest / "overview.png").is_file()
    assert summarize_calls == 1
    assert seen_grades == ["F"]
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["per_gpu"][0]["diagnostic_quality"]["grade"] == "F"


def test_draw_forwards_hardware_alignment_note_on_low_confidence(call, monkeypatch, tmp_path):
    """_draw() forwards `hardware_alignment_note` only when chosen GPU has aligned hardware
    with `alignment_confidence == 'low'` (`low alignment (±1.1%)` for finite error,
    `low alignment` otherwise), and passes `None` for `'high'` or missing hardware."""
    from weaveprof import backends as platforms
    from weaveprof.engine.export import Selection
    from weaveprof.engine.formats import probe as probe_format

    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture,
        "available",
        lambda platform, mode: (mode == HardwareMode.DIRECT, "hw ready"),
    )
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run
    real_align = pipeline.decode.align_hardware
    real_fig_write = pipeline.figure.write
    seen_notes: list[str | None] = []

    def fake_runner(copy_dir, spec, run_plan, command_prefix, extra_env, out_dir):
        outcome = real_runner_run(copy_dir, spec, run_plan, command_prefix, extra_env, out_dir)
        if out_dir.name.startswith("run6-"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    def read_ok(platform, out_dir, sudo_cleanup=False):
        loaded = [json.loads((p / "result.json").read_text()) for p in out_dir.glob("process-*")]
        procs = [(r["pid"], r["device"]["uuid"]) for r in loaded]
        return _make_hw_capture(procs, 50000, in_window=True, sampled_indices={0})

    def low_conf_align(timeline, window_ns, samples, hw_source, **kw):
        aligned, block = real_align(timeline, window_ns, samples, hw_source, **kw)
        block["alignment_confidence"] = "low"
        block["alignment_error_pct"] = 1.101
        return aligned, block

    def spy_fig_write(*args, **kwargs):
        seen_notes.append(kwargs.get("hardware_alignment_note"))
        return real_fig_write(*args, **kwargs)

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.capture, "read", read_ok)
    monkeypatch.setattr(pipeline.decode, "align_hardware", low_conf_align)
    monkeypatch.setattr(pipeline.figure, "write", spy_fig_write)

    # 1. End-to-end low confidence with finite 1.101% error -> "low alignment (±1.1%)".
    dest = out.parent / "low-align-note"
    res = pipeline.profile(source, inputs, HardwareMode.DIRECT, dest)
    assert res.code == ExitCode.PASS, res.error
    assert (dest / "overview.png").is_file()
    assert seen_notes == ["low alignment (±1.1%)"]

    # 2. Direct _draw() branch checks: non-finite/missing error, high confidence, aligned=None.
    direct_notes: list[str | None] = []

    def stub_fig_write(*a, **k):
        direct_notes.append(k.get("hardware_alignment_note"))
        a[4].write_bytes(b"png")  # the renderer owns the path it is handed; _draw publishes it
        return {}

    monkeypatch.setattr(pipeline.figure, "write", stub_fig_write)
    art = tmp_path / "draw-branches"
    art.mkdir()
    runner_call = pipeline._Call(source, inputs, HardwareMode.DIRECT, art, tmp_path / "work")
    probe = probe_format.load(inputs, source)
    h20 = platforms.load("h20")
    import numpy as np

    aligned = np.zeros(3, dtype=[("time", "<i8"), ("tensor_active_pct", "<f8")])
    aligned["time"] = [0, 1_000, 2_000]
    aligned["tensor_active_pct"] = 50.0
    for row in (
        (aligned, {"available": True, "alignment_confidence": "low"}),
        (
            aligned,
            {"available": True, "alignment_confidence": "low", "alignment_error_pct": float("nan")},
        ),
        (
            aligned,
            {"available": True, "alignment_confidence": "high", "alignment_error_pct": 0.2},
        ),
    ):
        assert (
            runner_call._draw(
                ["fake-tl"],
                probe,
                None,
                Selection(None, None),
                h20,
                {"0": row},
                chosen_gpu="0",
            )
            is None
        )
    assert direct_notes == ["low alignment", "low alignment", None]
    # No aligned curve under a requested hardware mode: refused, never drawn half-empty.
    assert runner_call._draw(
        ["fake-tl"], probe, None, Selection(None, None), h20,
        {"0": (None, {"available": False, "alignment_confidence": "low"})}, chosen_gpu="0",
    ) is not None
    assert direct_notes == ["low alignment", "low alignment", None]
