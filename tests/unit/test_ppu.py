"""Astra round-3 blocking counterexamples: each one fails on the pre-fix engine.

P0  cross-domain calibration is bound to each GPU's own UUID, never broadcast;
P1  the ping-pong causality math, its monotonic handshake, same-source dispatch
    alignment, the ordering uncertainty of a calibrated axis, and the runtime the
    target process really loaded;
P2  strict domain/offset inputs, the signed branch immediate, and the vendor default.

No GPU is needed: the probe, the collector reports and the target process are stood
in for by recorded answers, hand-made records and the offline pipeline fixture.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.unit.test_decode import PLAN, make
from tests.unit.test_pipeline import call  # noqa: F401 - the offline profile fixture
from tests.unit.test_ppu_platform import _Done, _gpu, _kern_row, _kernel_db
from weaveprof import backends as platforms
from weaveprof.backends import load
from weaveprof.backends.base import TimerCalibration, TimerDomain
from weaveprof.backends.nvidia.backend import _uuid
from weaveprof.backends.ppu.backend import (
    _CALIBRATION_PROBE,
    _CALIBRATION_ROUNDS,
    Ppu,
    _branch_target,
    _card_calibration,
    _dispatch_offset,
    _pingpong_offset,
)
from weaveprof.engine import decode, pipeline
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.vocab import ExitCode, HardwareMode

# --- P0: one card's offsets are not another card's -----------------------------

UUID_A = "GPU-AAAAAAAA-1111-2222-3333-444444444444"
UUID_B = "GPU-BBBBBBBB-1111-2222-3333-444444444444"
# What the target process itself reports (wp_open reads the driver's 16 UUID bytes).
REPORTED_A = "aaaaaaaa111122223333444444444444"
REPORTED_B = "bbbbbbbb111122223333444444444444"
DOMAINS = ((0,), (20,))


def _two_card_records(offset: int):
    """Domain 0 (SM 0) works [0,1000] ns; domain 1 (SM 20) really works [100,200] ns,
    and its wall timer reads `offset` ticks off domain 0's. The total span is 1000 ns
    whatever the offset is -- only the placement of domain 1's work tells them apart."""
    return make(
        {
            0: {"t0": 1_000_000, "c0": 5000, "rate": 1.0, "end": 6000, "sm": 0,
                "records": [(5010, 1, 0), (5060, 2 | decode.END, 0)]},
            1: {"t0": 1_000_000 + 100 + offset, "c0": 5000, "rate": 1.0, "end": 5100,
                "sm": 20, "records": [(5010, 1, 0), (5060, 2 | decode.END, 0)]},
        },
        2,
    )


def test_broadcasting_one_cards_offset_fabricates_concurrency_at_the_same_span():
    """The counterexample: GPU 0's domain-1 offset is +100 ticks, GPU 1's is 0. Both
    cards really run domain 1's work at [100,200]. Applying GPU 0's offset to GPU 1
    moves that work to [0,100] -- parallel with domain 0 instead of after its start --
    while the kernel's total span stays exactly 1000 ns, so the span cannot catch it."""
    gpu0 = decode.timeline_of(
        _two_card_records(100), 2, PLAN, timer_domains=DOMAINS,
        timer_domain_offsets_ticks={0: 0, 1: 100},
    )
    gpu1 = decode.timeline_of(
        _two_card_records(0), 2, PLAN, timer_domains=DOMAINS,
        timer_domain_offsets_ticks={0: 0, 1: 0},
    )
    for tl in (gpu0, gpu1):
        assert list(tl.warps["start"]) == [0.0, 100.0]
        assert list(tl.warps["end"]) == [1000.0, 200.0]
        assert float(tl.warps["end"].max()) == 1000.0
    borrowed = decode.timeline_of(
        _two_card_records(0), 2, PLAN, timer_domains=DOMAINS,
        timer_domain_offsets_ticks={0: 0, 1: 100},  # GPU 0's offsets, on GPU 1's records
    )
    assert list(borrowed.warps["start"]) == [0.0, 0.0]  # fabricated concurrency
    assert list(borrowed.warps["end"]) == [1000.0, 100.0]
    assert float(borrowed.warps["end"].max()) == 1000.0  # the same total span


def _probe_answers(offsets: dict[str, int]):
    """Per-card probe stdout: the card's own physical-UUID self-report plus 16 causal
    rounds whose feasible interval pins `offset`."""
    answers = {}
    for uuid, offset in offsets.items():
        lines = [f"UUID {_uuid(uuid)}", "SM 3 23"]
        for i in range(_CALIBRATION_ROUNDS):
            a = 1_000_000 + i * 100_000
            rtt = 20_000 + 1000 * i
            lines.append(f"ROUND {a} {a + rtt // 2 + offset} {a + rtt}")
        answers[uuid] = "\n".join(lines) + "\n"
    return answers


def _two_card_probe(monkeypatch, answers, devices=((2, UUID_A), (3, UUID_B)), fail=()):
    """Stub the listing, the compiler and one probe run per visible device."""
    from weaveprof.backends.ppu import backend as ppu_module

    asked = []

    def fake_ask(command, timeout=60, env=None):
        asked.append((list(command), env))
        if command[0] == "/usr/bin/nvcc":
            return _Done("")
        visible = (env or {}).get("CUDA_VISIBLE_DEVICES")
        uuid = next(u for i, u in devices if str(i) == visible)
        if uuid in fail:
            return _Done("FAULT no representative on both domains\n")
        return _Done(answers[uuid])

    monkeypatch.setattr(Ppu, "gpus", lambda self: [_gpu("ZW-M890P")])
    monkeypatch.setattr(Ppu, "hardware_devices", lambda self, env: list(devices))
    monkeypatch.setattr(
        ppu_module.shutil, "which", lambda name: "/usr/bin/nvcc" if name == "nvcc" else None
    )
    monkeypatch.setattr(ppu_module, "_ask", fake_ask)
    return asked


def test_the_probe_runs_once_per_card_and_every_answer_is_kept_under_its_uuid(monkeypatch):
    """P0: two cards with different zeros are measured separately, and each card's
    offsets, error bound, source and representative units are its own."""
    asked = _two_card_probe(monkeypatch, _probe_answers({UUID_A: 100, UUID_B: 0}))
    calibration = Ppu().calibrate_timer_domains(load("zw_m890p"), {})
    assert calibration is not None
    assert set(calibration.by_uuid) == {UUID_A, UUID_B}
    card_a, card_b = calibration.by_uuid[UUID_A], calibration.by_uuid[UUID_B]
    assert card_a.offsets_ticks == {0: 0, 1: 100}
    assert card_b.offsets_ticks == {0: 0, 1: 0}
    for card in (card_a, card_b):
        assert card.uncertainty_ns > 0 and "ping-pong" in card.source
        assert card.representative_units == (3, 23)
    assert UUID_A in card_a.source and UUID_B in card_b.source
    # One compile, then one run per card, each restricted to that physical device.
    assert len(asked) == 3 and asked[0][0][0] == "/usr/bin/nvcc"
    assert [env["CUDA_VISIBLE_DEVICES"] for _, env in asked[1:]] == ["2", "3"]
    # No single offset is true of both cards, so the single-card view stays empty.
    assert calibration.offsets_ticks == {}


def test_a_card_whose_probe_failed_is_left_out_not_answered_with_another_cards(monkeypatch):
    """P0: the failing card is missing from `by_uuid` (the gate then refuses it); the
    other card's measurement is never offered in its place."""
    _two_card_probe(monkeypatch, _probe_answers({UUID_A: 100, UUID_B: 0}), fail=(UUID_B,))
    calibration = Ppu().calibrate_timer_domains(load("zw_m890p"), {})
    assert calibration is not None
    assert set(calibration.by_uuid) == {UUID_A}
    assert calibration.by_uuid[UUID_A].offsets_ticks == {0: 0, 1: 100}


def test_the_probe_is_built_and_run_in_the_callers_work_directory(monkeypatch, tmp_path):
    """P2-4: no hardcoded system-global temporary directory for the calibration."""
    work = tmp_path / "isolated-work"
    work.mkdir()
    asked = _two_card_probe(monkeypatch, _probe_answers({UUID_A: 100}), devices=((2, UUID_A),))
    calibration = Ppu().calibrate_timer_domains(load("zw_m890p"), {}, work_dir=work)
    assert calibration is not None
    compile_cmd, run_cmd = asked[0][0], asked[1][0]
    for path in (compile_cmd[-3], compile_cmd[-1], run_cmd[0]):
        assert Path(path).is_relative_to(work), path
    assert not list(Path("/tmp").glob("weaveprof-calibrate-*"))


# --- P1-1: the probe self-reports the physical UUID it ran on ------------------


def test_a_probe_reporting_another_cards_uuid_is_refused(monkeypatch):
    """Astra P1-1 counterexample: the probe restricted to card A self-reports card B's
    UUID. The identity loop (expected == probe_reported) must refuse card A's calibration
    instead of attributing B's measurement to A; card B's own honest run is still kept."""
    answers = _probe_answers({UUID_A: 100, UUID_B: 0})
    answers[UUID_A] = answers[UUID_A].replace(f"UUID {_uuid(UUID_A)}", f"UUID {_uuid(UUID_B)}")
    _two_card_probe(monkeypatch, answers)
    calibration = Ppu().calibrate_timer_domains(load("zw_m890p"), {})
    assert calibration is not None
    assert set(calibration.by_uuid) == {UUID_B}  # A refused, never answered with B's
    assert calibration.by_uuid[UUID_B].offsets_ticks == {0: 0, 1: 0}


def test_a_probe_that_never_reports_its_uuid_is_refused(monkeypatch):
    """A probe whose stdout carries no UUID self-report leaves the card identity unproven:
    its calibration is refused (None), never attributed to the card it was meant for."""
    answers = _probe_answers({UUID_A: 100})
    answers[UUID_A] = "\n".join(
        line for line in answers[UUID_A].splitlines() if not line.startswith("UUID ")
    ) + "\n"
    _two_card_probe(monkeypatch, answers, devices=((2, UUID_A),))
    assert Ppu().calibrate_timer_domains(load("zw_m890p"), {}) is None


def test_the_probe_source_queries_and_prints_the_runtime_device_uuid():
    """The identity loop is closed in the probe itself: it asks the runtime API for the
    device it actually ran on and prints that physical UUID, not a hardcoded value."""
    assert "cudaGetDeviceProperties" in _CALIBRATION_PROBE
    assert "cudaGetDevice(&dev)" in _CALIBRATION_PROBE
    assert "prop.uuid.bytes" in _CALIBRATION_PROBE
    assert 'printf("UUID %s\\n", uuid)' in _CALIBRATION_PROBE


def test_card_calibration_binds_the_reported_uuid_to_the_expected_card():
    """`_card_calibration` accepts only a self-report equal to the expected card's UUID
    (normalized across the listing's `GPU-` spelling and the runtime's raw hex)."""
    platform = load("zw_m890p")
    units0, units1 = platform.timer_domains[0].units, platform.timer_domains[1].units
    good = _probe_answers({UUID_A: 100})[UUID_A]
    assert _card_calibration(good, platform, units0, units1, UUID_A) is not None
    # The raw-hex spelling the runtime reports is the same card as the listing's GPU- form.
    assert _card_calibration(good, platform, units0, units1, REPORTED_A) is not None
    assert _card_calibration(good, platform, units0, units1, UUID_B) is None
    silent = "\n".join(
        line for line in good.splitlines() if not line.startswith("UUID ")
    ) + "\n"
    assert _card_calibration(silent, platform, units0, units1, UUID_A) is None


# --- P0: the pipeline binds each GPU to its own card ---------------------------

_TWO_CARD_PROGRAM = r"""
import json, os, re, struct, sys
plan = json.load(open(os.environ["WEAVEPROF_RUNONCE"]))
source = open("k.cu").read()
instrumented = "WP_NSEGMENTS" in source
inst_us = float(os.environ.get("INST_US", "102"))
CARDS = [(0, "aaaaaaaa111122223333444444444444", 100),
         (1, "bbbbbbbb111122223333444444444444", 0)]
for ordinal, uuid, offset in CARDS:
    pid = os.getpid() + 100000 * ordinal
    out = os.path.join(plan["out_dir"], f"process-{pid}")
    os.makedirs(out)
    result = {"pid": pid, "device": {"ordinal": ordinal, "uuid": uuid}, "outputs": {},
              "uid": os.getuid(), "euid": os.geteuid(),
              "call_us": [500.0] * 3 + [inst_us if instrumented else 100.0] * (plan["calls"] - 3)}
    for call in plan.get("save_outputs") or ():
        file = f"x.{call}.bin"
        open(os.path.join(out, file), "wb").write(struct.pack("<4f", 3, 3, 3, 3))
        result["outputs"][str(call)] = {"x": {"file": file, "dtype": "<f4", "shape": [4],
                                              "bytes": 16}}
    if plan.get("record_call"):
        n = int(re.search(r"#define WP_NSEGMENTS (\d+)u", source).group(1))
        log2 = re.search(r"#define WP_SEGMENT_LOG2 (\d+)", source)
        log2 = int(log2.group(1)) if log2 else 0
        seg = 16 << log2
        buf = bytearray(n * seg + struct.calcsize("<10I"))
        counted = int(os.environ.get("WP_COUNTED", "7")) if not log2 else 7
        for w in range(2):
            base = w * seg
            struct.pack_into("<4I", buf, base, 2, counted, 1, 0)
            if log2:
                sm = 3 + 20 * w
                t0 = 1_000_000 + (DOMAIN1_GAP + offset if w else 0)
                span = 1000 if w == 0 else 100
                c0 = 5000
                rows = [(t0, 0x40000000, sm), (c0, 0x10000000, 0),
                        (c0 + 10, BEGIN, 0), (c0 + 60, END, 0),
                        (t0 + span, 0x08000000, sm), (c0 + span, 0x10000000, 0)]
                for i, (clock, tag, aux) in enumerate(rows, start=1):
                    struct.pack_into("<QII", buf, base + 16 * i, clock, tag, aux)
        struct.pack_into("<10I", buf, n * seg, 1, 1, 1, 64, 1, 1, 0, 0, 0, 0)
        open(os.path.join(out, "records.bin"), "wb").write(bytes(buf))
        result["records"] = {"file": "records.bin"}
    json.dump(result, open(os.path.join(out, "result.json"), "w"))
"""


def _two_card_call(call, monkeypatch, by_uuid, gap=100):  # noqa: F811 - the imported profile fixture
    """The offline fixture, but two GPUs of two timer domains whose real cross-domain
    offsets differ (GPU 0: +100 ticks, GPU 1: 0), and a vendor that measured both.
    `gap` is the real ns between domain 0's entry and domain 1's."""
    from weaveprof.backends.nvidia import backend as nvidia

    source, inputs, out, _ = call
    (inputs / "run_once.py").write_text(
        _TWO_CARD_PROGRAM.replace("BEGIN", "1").replace("END", str(2 | 0x8000_0000))
        .replace("DOMAIN1_GAP", str(gap))
    )
    platform = platforms.load("h20").model_copy(update={
        "timer_domains": (
            TimerDomain(units=tuple(range(20))), TimerDomain(units=tuple(range(20, 40)))
        ),
    })
    monkeypatch.setattr(
        pipeline, "detect_platform",
        lambda: platforms.Detection(platform=platform, why="two cards", known=("H20",), gpus=()),
    )
    measured = []

    def calibrate(self, platform, env=None, *, work_dir=None):
        measured.append(work_dir)
        return TimerCalibration({}, 0, "per-UUID probe", by_uuid=dict(by_uuid))

    monkeypatch.setattr(nvidia.Nvidia, "calibrate_timer_domains", calibrate, raising=False)
    return source, inputs, out, measured


def _cards(offset_a: int = 100, offset_b: int = 0):
    return {
        UUID_A: TimerCalibration({0: 0, 1: offset_a}, 5, f"probe on {UUID_A}", (3, 23)),
        UUID_B: TimerCalibration({0: 0, 1: offset_b}, 7, f"probe on {UUID_B}", (3, 23)),
    }


def _spy_on_decode(monkeypatch):
    """Record, per reported GPU UUID, the offsets the pipeline decoded it with and the
    warp times that came out -- the placement the broadcast bug would have falsified."""
    seen = {}
    real = pipeline.decode.read_timeline

    def spy(path, constants, plan, **kwargs):
        tl = real(path, constants, plan, **kwargs)
        uuid = None
        if path.name == "records.bin" and path.parent.name.startswith("process-"):
            uuid = json.loads((path.parent / "result.json").read_text())["device"]["uuid"]
        elif (m := re.fullmatch(r"records-(\d+)\.bin", path.name)):
            uuid = {0: REPORTED_A, 1: REPORTED_B}[int(m.group(1))]
        if uuid is not None:
            seen[uuid] = (
                kwargs.get("timer_domain_offsets_ticks"),
                kwargs.get("timer_domain_uncertainty_ns"),
                tl.warps["start"].tolist(),
                tl.warps["end"].tolist(),
            )
        return tl

    monkeypatch.setattr(pipeline.decode, "read_timeline", spy)
    return seen


def test_each_gpu_is_decoded_with_its_own_cards_offsets(call, monkeypatch):  # noqa: F811 - the imported profile fixture
    """P0: the two cards' serial scheduling is preserved on BOTH GPUs, and the same
    total span on both is what makes the broadcast bug invisible to the window."""
    source, inputs, out, measured = _two_card_call(call, monkeypatch, _cards())
    seen = _spy_on_decode(monkeypatch)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.PASS, result.error
    assert len(measured) == 1 and measured[0] is not None  # once, in the call's work dir
    assert seen[REPORTED_A][0] == {0: 0, 1: 100}
    assert seen[REPORTED_B][0] == {0: 0, 1: 0}
    assert seen[REPORTED_A][1] == 5 and seen[REPORTED_B][1] == 7
    for uuid in (REPORTED_A, REPORTED_B):
        assert seen[uuid][2] == [0.0, 100.0], uuid  # domain 1 really starts 100 ns later
        assert seen[uuid][3] == [1000.0, 200.0], uuid
    summary = json.loads((out / "summary.json").read_text())
    assert [r["kernel_window_us"] for r in summary["per_gpu"]] == [[0.0, 1.0], [0.0, 1.0]]
    # Persisted per UUID, with the source of each measurement.
    assert set(summary["calibration_by_uuid"]) == {UUID_A, UUID_B}
    assert summary["calibration_by_uuid"][UUID_A]["offsets_ticks"] == {"0": 0, "1": 100}
    assert summary["calibration_by_uuid"][UUID_B]["offsets_ticks"] == {"0": 0, "1": 0}
    assert summary["calibration_by_uuid"][UUID_A]["source"] == f"probe on {UUID_A}"
    assert summary["calibration_by_uuid"][UUID_B]["representative_units"] == [3, 23]
    # The cards disagree, so no single offset is recorded as true of the whole call.
    assert summary["env"]["timer_domain_offsets_ticks"] is None


def test_a_gpu_missing_from_the_calibration_stops_the_call(call, monkeypatch):  # noqa: F811 - the imported profile fixture
    """P0: GPU 1 has no measurement of its own; the call stops (who=user) instead of
    decoding it with GPU 0's offsets."""
    cards = _cards()
    del cards[UUID_B]
    source, inputs, out, _ = _two_card_call(call, monkeypatch, cards)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.STOP
    feedback = json.loads((out / "feedback.json").read_text())
    (problem,) = feedback["problems"]
    assert problem["who"] == "user"
    assert "no calibrated cross-domain offsets" in problem["what"]
    assert not (out / "summary.json").exists()


def test_the_post_hoc_export_uses_each_gpus_own_calibration(call, monkeypatch):  # noqa: F811 - the imported profile fixture
    """P0: `export_trace --gpu N` looks the calibration up by that GPU's UUID; removing
    that card's entry refuses the export instead of borrowing the other card's."""
    from weaveprof.engine.export import Selection

    source, inputs, out, _ = _two_card_call(call, monkeypatch, _cards())
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code == ExitCode.PASS
    seen = _spy_on_decode(monkeypatch)
    for gpu, uuid in ((0, REPORTED_A), (1, REPORTED_B)):
        answer = pipeline.export_trace(out, gpu, Selection((3,), None), None)
        made = Path(answer["path"])
        try:
            assert made.is_file() and made.parent != out
        finally:
            made.unlink(missing_ok=True)
        assert seen[uuid][0] == ({0: 0, 1: 100} if gpu == 0 else {0: 0, 1: 0})
        assert seen[uuid][2] == [0.0, 100.0]
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text())
    del summary["calibration_by_uuid"][UUID_B]
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(Rejected) as refused:
        pipeline.export_trace(out, 1, Selection((3,), None), None)
    (problem,) = refused.value.problems
    assert problem.who == "user"
    assert "no cross-domain calibration" in problem.what
    assert "never borrowed" in problem.what
    # The card that IS calibrated still exports: the refusal is per UUID, not global.
    answer = pipeline.export_trace(out, 0, Selection((3,), None), None)
    Path(answer["path"]).unlink(missing_ok=True)


def test_a_legacy_single_card_measurement_cannot_answer_for_two_gpus(call, monkeypatch):  # noqa: F811 - the imported profile fixture
    """P0: a backend that returns one measurement without naming its card (the old
    single-card shape) cannot be attributed to either of two GPUs, so the call stops."""
    from weaveprof.backends.nvidia import backend as nvidia

    source, inputs, out, _ = _two_card_call(call, monkeypatch, _cards())
    monkeypatch.setattr(
        nvidia.Nvidia, "calibrate_timer_domains",
        lambda self, platform, env=None, *, work_dir=None: TimerCalibration(
            {0: 0, 1: 100}, 5, "one unnamed card"
        ),
        raising=False,
    )
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.STOP
    (problem,) = json.loads((out / "feedback.json").read_text())["problems"]
    assert problem["who"] == "user"
    assert "no calibrated cross-domain offsets" in problem["what"]


@pytest.mark.parametrize(
    "corrupt, match",
    [
        ({"offsets_ticks": {"0": 0, "1": 10.5}}, "not a domain-to-integer map"),
        ({"offsets_ticks": {"0": 0}}, "no calibrated offset"),
        ({"uncertainty_ns": -1}, "uncertainty_ns"),
        ({"uncertainty_ns": True}, "uncertainty_ns"),
        ({"source": None}, "source"),
        ({"source": ""}, "source"),
    ],
)
def test_a_broken_per_uuid_calibration_entry_refuses_the_export(call, monkeypatch, corrupt, match):  # noqa: F811 - the imported profile fixture
    """The per-card record is validated like any other decode input: a fractional tick,
    an incomplete map, a negative bound or a missing source refuses the post-hoc trace."""
    from weaveprof.engine.export import Selection

    source, inputs, out, _ = _two_card_call(call, monkeypatch, _cards())
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code == ExitCode.PASS
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["calibration_by_uuid"][UUID_B].update(corrupt)
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(Rejected) as refused:
        pipeline.export_trace(out, 1, Selection((3,), None), None)
    (problem,) = refused.value.problems
    assert problem.who == "user" and match in problem.what


def test_env_offsets_that_disagree_with_the_gpus_own_card_refuse_the_export(call, monkeypatch):  # noqa: F811 - the imported profile fixture
    """The legacy env view and the per-card record must say the same thing about the card
    they are read for: an artifact that disagrees with itself is not decoded."""
    from weaveprof.engine.export import Selection

    source, inputs, out, _ = _two_card_call(call, monkeypatch, _cards())
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code == ExitCode.PASS
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["env"]["timer_domain_offsets_ticks"] = {"0": 0, "1": 100}  # GPU 0's, on GPU 1
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(Rejected) as refused:
        pipeline.export_trace(out, 1, Selection((3,), None), None)
    assert "disagrees with itself" in refused.value.problems[0].what


def test_a_legacy_broadcast_offset_cannot_answer_for_several_gpus(call, monkeypatch):  # noqa: F811 - the imported profile fixture
    """P0: an artifact with one broadcast offset and no per-UUID record cannot say which
    card it was measured on, so it is refused for a multi-GPU call."""
    from weaveprof.engine.export import Selection

    source, inputs, out, _ = _two_card_call(call, monkeypatch, _cards())
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code == ExitCode.PASS
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text())
    del summary["calibration_by_uuid"]
    summary["env"]["timer_domain_offsets_ticks"] = {"0": 0, "1": 100}
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(Rejected) as refused:
        pipeline.export_trace(out, 1, Selection((3,), None), None)
    assert "no per-UUID calibration" in refused.value.problems[0].what


def test_a_legacy_offset_cannot_answer_for_a_gpu_whose_row_lost_its_uuid():
    """Astra P0-1 counterexample: `per_gpu` has two rows, gpu 0 -> GPU-A and gpu 1 -> {}
    (empty UUID). The old `cards = len(uuids - {""}) or len(rows)` counted ONE card and
    let the legacy global offset answer for gpu 1. The missing UUID must now refuse the
    legacy attribution for every GPU, and gpu 1 must never borrow GPU-A's identity."""
    summary = {
        "per_gpu": [
            {"gpu": 0, "device": {"uuid": UUID_A}},
            {"gpu": 1, "device": {}},
        ],
        # The call's other card is recorded here, but it is NOT proof gpu 1 ran on it.
        "env": {"gpus_used": [{"uuid": UUID_A}]},
    }
    assert pipeline._artifact_cards(summary) == 2  # not collapsed to 1
    assert not pipeline._artifact_proves_one_card(summary)
    assert pipeline._gpu_uuid(summary, 1) is None  # no blind env.gpus_used fallback
    assert pipeline._gpu_uuid(summary, 0) == UUID_A
    offsets = {0: 0, 1: 100}
    domains = [(0,), (20,)]
    for gpu in (0, 1):
        with pytest.raises(decode.Uncalibrated):
            pipeline._export_calibration(summary, summary["env"], offsets, gpu, domains)


def test_single_card_attribution_needs_a_positive_proof():
    """The legacy single-card measurement is attributed only when every row names the same
    non-empty normalized UUID; a missing or conflicting UUID proves nothing."""
    assert pipeline._proves_one_card([UUID_A, UUID_A])
    assert pipeline._proves_one_card([UUID_A, REPORTED_A])  # same card, two spellings
    assert not pipeline._proves_one_card([UUID_A, ""])
    assert not pipeline._proves_one_card([UUID_A, UUID_B])
    assert not pipeline._proves_one_card([""])
    assert not pipeline._proves_one_card([])
    legacy = TimerCalibration({0: 0, 1: 100}, 5, "one unnamed card")
    assert pipeline._bound_calibration(legacy, UUID_A, single_card=True) is legacy
    assert pipeline._bound_calibration(legacy, UUID_A, single_card=False) is None


def test_the_single_view_requires_the_calibrated_set_to_cover_the_target_cards():
    """`_calibration_single_view` broadcasts an offset only when the successfully
    calibrated cards cover EVERY target card of the call; a target left uncalibrated (or
    unnamed) leaves no offset true of all, so nothing is broadcast."""
    card_a = TimerCalibration({0: 0, 1: 100}, 5, f"probe on {UUID_A}", (3, 23))
    per_uuid = TimerCalibration({}, 0, "per-UUID", by_uuid={UUID_A: card_a})
    # Only A measured, but the call targeted A and B: B is uncovered -> no single view.
    assert pipeline._calibration_single_view(per_uuid, [UUID_A, UUID_B]) == (None, None, None)
    # A target that never named its card is also uncovered.
    assert pipeline._calibration_single_view(per_uuid, [UUID_A, ""]) == (None, None, None)
    # Covered single target: its own measurement is the view.
    assert pipeline._calibration_single_view(per_uuid, [UUID_A]) == (
        {0: 0, 1: 100}, 5, card_a.source
    )
    # A legacy measurement is only attributed to a positively proven single card.
    legacy = TimerCalibration({0: 0, 1: 100}, 5, "legacy")
    assert pipeline._calibration_single_view(legacy, [UUID_A])[0] == {0: 0, 1: 100}
    assert pipeline._calibration_single_view(legacy, [UUID_A, UUID_B]) == (None, None, None)
    assert pipeline._calibration_single_view(legacy, [""]) == (None, None, None)


# --- P1-1: causality constrains the offset, not the raw readings -----------------


def test_a_legal_offset_larger_than_the_one_way_delay_is_calibrated():
    """a=1000, t=1105, b=1010 with d=100: 1000 <= 1105-100 <= 1010 holds, although t is
    outside [a,b]. Comparing the uncalibrated clocks would refuse every real offset."""
    assert _pingpong_offset([(1000, 1105, 1010)], 1_000_000_000) == (100, 5)


def test_contradictory_rounds_are_intersected_not_min_rtt_picked():
    """Round 1 allows [-1,9] (min-RTT would pick 4), round 2 only [-11,1]: the answer
    must satisfy both, and an empty intersection refuses the calibration."""
    round1, round2 = (0, 9, 10), (0, 1, 12)
    offset, uncertainty = _pingpong_offset([round1, round2], 1_000_000_000)
    assert (offset, uncertainty) == (0, 1)
    assert -1 <= offset <= 9 and -11 <= offset <= 1
    assert _pingpong_offset([(0, 9, 10), (10, 30, 20)], 1_000_000_000) is None
    assert _pingpong_offset([(100, 150, 50)], 1_000_000_000) is None  # b < a


# --- P1-2: the handshake has no transient zero state ---------------------------


def test_the_probe_handshake_tags_are_monotonic_and_never_return_to_zero():
    """The protocol's source: round r is announced with 2*r+1 and answered with 2*r+2,
    every flag access is atomic, and both sides fence system-wide. A handshake that
    recycled 0 between rounds could write 0 and then the next 1 before the other domain
    ever saw the 0, which waits until it faults."""
    source = _CALIBRATION_PROBE
    assert "post_flag(flag, 2 * r + 1)" in source
    assert "post_flag(flag, 2 * r + 2)" in source
    assert "wait_flag(flag, 2 * r + 2, fault)" in source
    assert "wait_flag(flag, 2 * r + 1, fault)" in source
    assert "atomicExch(flag, tag)" in source and "atomicAdd(flag, 0)" in source
    assert source.count("__threadfence_system()") >= 3
    # No write of a recycled 0 to the handshake flag anywhere in the kernel.
    assert not re.search(r"atomicExch\([^)]*,\s*0\s*\)", source)
    assert not re.search(r"wait_flag\([^)]*,\s*0\s*,", source)


def test_the_monotonic_protocol_survives_a_domain_that_runs_ahead():
    """Drive the source's own tag expressions through an adversarial schedule: domain 0
    posts every request before domain 1 reads any of them. With recycled states this
    loses a round; with 2*r+1 / 2*r+2 every wait is satisfied and no tag is ever 0."""
    source = _CALIBRATION_PROBE
    request = re.search(r"post_flag\(flag, (2 \* r \+ 1)\)", source).group(1)
    reply = re.search(r"post_flag\(flag, (2 \* r \+ 2)\)", source).group(1)
    waited_reply = re.search(r"wait_flag\(flag, (2 \* r \+ 2), fault\)", source).group(1)
    waited_request = re.search(r"wait_flag\(flag, (2 \* r \+ 1), fault\)", source).group(1)
    assert request == waited_request and reply == waited_reply
    flag, seen, rounds = 0, [], 16
    for r in range(rounds):
        # Domain 0 runs ahead: it posts the request and only then waits for the reply.
        flag = eval(request, {"r": r})  # the source's own tag expression, matched above
        seen.append(flag)
        assert flag != 0
        # Domain 1 arrives late, reads the request, answers, and domain 0 observes it.
        assert flag == eval(waited_request, {"r": r})
        flag = eval(reply, {"r": r})
        seen.append(flag)
        assert flag == eval(waited_reply, {"r": r})
    assert seen == list(range(1, 2 * rounds + 1))  # strictly monotonic, no transient 0
    assert len(set(seen)) == len(seen)


# --- P1-3: a same-named foreign report is not aligned by one coincidence ---------


def test_a_foreign_report_with_one_coincident_dispatch_is_refused(tmp_path):
    """The export holds (device 2, pid 347322); a report of another capture shares that
    one dispatch and adds a group the export does not know. Skipping the unknown group
    would align the two through the single coincidence."""
    database = tmp_path / "collect-x.sqlite"
    _kernel_db(database, [(347322 << 24, 2, 1000, 1100)])
    report = tmp_path / "collect-x.asysrep"
    report.write_bytes(b"")
    foreign = [_kern_row(2, 347322, 500), _kern_row(0, 999, 500)]
    with pytest.raises(ValueError, match="same device/process groups"):
        _dispatch_offset(database, foreign, [(2, "GPU-a")])
    # The same report without the foreign group is the same capture, and aligns.
    assert _dispatch_offset(database, foreign[:1], [(2, "GPU-a")]) == 500


def test_a_traced_group_the_report_omits_is_refused(tmp_path):
    database = tmp_path / "collect-x.sqlite"
    _kernel_db(database, [(347322 << 24, 2, 1000, 1100), (347322 << 24, 3, 2000, 2100)])
    with pytest.raises(ValueError, match="same device/process groups"):
        _dispatch_offset(database, [_kern_row(2, 347322, 500)], [(2, "GPU-a")])


def test_a_target_device_verified_in_neither_report_is_refused(tmp_path):
    """The run's own device must be verified in both views: a report that only matches
    some other device's process is not this run's capture."""
    database = tmp_path / "collect-x.sqlite"
    _kernel_db(database, [(347322 << 24, 2, 1000, 1100)])
    rows = [_kern_row(2, 347322, 500)]
    with pytest.raises(ValueError, match="none of the run's devices"):
        _dispatch_offset(database, rows, [(7, "GPU-other")])


def test_a_report_of_another_pid_on_the_target_device_is_refused(tmp_path):
    """Astra P1-2 counterexample: the export and the report both hold (device 2, pid 987)
    and agree dispatch-by-dispatch, but the run's own process was pid 123 on device 2. The
    old non-empty device intersection (`target & verified`) passed this foreign-process
    report because device 2 is verified in both; the full target (device, pid) set must
    refuse it -- a shared device does not prove the report belongs to the target PID."""
    database = tmp_path / "collect-x.sqlite"
    _kernel_db(database, [(987 << 24, 2, 1000, 1100)])
    rows = [_kern_row(2, 987, 500)]
    # Without target pairs the device-level check still sees device 2 verified in both.
    assert _dispatch_offset(database, rows, [(2, "GPU-a")]) == 500
    # The run's actual (device, pid) is (2, 123): pid 987's report is not its capture.
    with pytest.raises(ValueError, match="not all verified"):
        _dispatch_offset(database, rows, [(2, "GPU-a")], [(2, 123)])
    # The honest target (2, 987) is verified in both views and aligns.
    assert _dispatch_offset(database, rows, [(2, "GPU-a")], [(2, 987)]) == 500


def test_every_target_device_pid_pair_must_be_verified_in_both_views(tmp_path):
    """The target set is verified as a WHOLE: both views agree with each other, but the
    run's second process was pid 456 while they hold pid 999 on that device. Covering only
    one of the run's (device, pid) groups is not the full capture."""
    database = tmp_path / "collect-x.sqlite"
    _kernel_db(database, [(123 << 24, 2, 1000, 1100), (999 << 24, 3, 2000, 2100)])
    rows = [_kern_row(2, 123, 500), _kern_row(3, 999, 1500)]
    devices = [(2, "GPU-a"), (3, "GPU-b")]
    with pytest.raises(ValueError, match="not all verified"):
        _dispatch_offset(database, rows, devices, [(2, 123), (3, 456)])
    # The honest full target set is present in both views and aligns.
    assert _dispatch_offset(database, rows, devices, [(2, 123), (3, 999)]) == 500


# --- P1-1 (R5): a lost target identity never degrades to a device intersection ----


def test_a_production_capture_without_target_identities_is_refused(tmp_path):
    """Astra R5 P1-1 counterexample: the run was (device 2, pid 123) but its helper
    result.json was missing/corrupt/mistyped, so no target pair reached the reader. The
    export and the report both hold pid 987 on device 2 and agree dispatch by dispatch,
    which the device intersection alone accepts. A production capture must refuse the
    alignment outright instead of falling through to `elif devices:`."""
    database = tmp_path / "collect-x.sqlite"
    _kernel_db(database, [(987 << 24, 2, 1000, 1100)])
    rows = [_kern_row(2, 987, 500)]
    devices = [(2, "GPU-a")]
    # Without the production declaration the device-level check still sees device 2.
    assert _dispatch_offset(database, rows, devices) == 500
    with pytest.raises(ValueError, match="missing verified target"):
        _dispatch_offset(database, rows, devices, (), require_targets=True)
    # Refused before the export is even opened: no path can reach the device branch.
    with pytest.raises(ValueError, match="missing verified target"):
        _dispatch_offset(tmp_path / "absent.sqlite", rows, devices, (), require_targets=True)
    # The run's real pid 123 is absent from both views: still refused, not degraded.
    with pytest.raises(ValueError, match="not all verified"):
        _dispatch_offset(database, rows, devices, [(2, 123)], require_targets=True)
    # A capture that really is pid 987's aligns under the same production declaration.
    assert _dispatch_offset(database, rows, devices, [(2, 987)], require_targets=True) == 500


def _pid_collection(tmp_path, monkeypatch, pid):
    """A collection whose export and report both describe (device 2, `pid`)."""
    raw = tmp_path / "raw"
    raw.mkdir()
    _kernel_db(raw / "collect-x.sqlite", [(pid << 24, 2, 1000, 1100)])
    (raw / "collect-x.asysrep").write_bytes(b"")
    monkeypatch.setattr(
        "weaveprof.backends.ppu.backend._stats_csv",
        lambda _report, stem, _rule: [
            {"Device ID": "2", "Start (ns)": "0",
             "Name": curve.metrics[0], "Value": "42.0"}
            for curve in load("zw_m890p").curves
        ] if stem == "metrics" else [_kern_row(2, pid, 500)],
    )
    return raw


def test_the_read_refuses_a_device_intersection_when_process_dirs_exist(tmp_path, monkeypatch):
    """The run left process-0 (its real target was pid 123, written as a string) and no
    target pair reached `Ppu.read`. The collection describes pid 987 on the same card:
    a device intersection would accept another process's report as this run's."""
    raw = _pid_collection(tmp_path, monkeypatch, 987)
    (tmp_path / "process-0").mkdir()
    (tmp_path / "process-0" / "result.json").write_text(json.dumps({"pid": "123"}))
    devices = [(2, "GPU-a")]
    with pytest.raises(ValueError, match=r"no verified \(device, pid\)"):
        Ppu().read(raw, load("zw_m890p"), None, devices)
    # Sampling no hardware metrics does not excuse the missing identity either.
    with pytest.raises(ValueError, match=r"no verified \(device, pid\)"):
        Ppu().read(raw, load("zw_m890p"), None)
    # The run's real pid 123 is not in the collection: refused by the target check.
    with pytest.raises(ValueError, match="not all verified"):
        Ppu().read(raw, load("zw_m890p"), None, devices, targets=[("GPU-a", 123)])
    # pid 987's own capture aligns, and its metrics land on the offset-corrected axis.
    data = Ppu().read(raw, load("zw_m890p"), None, devices, targets=[("GPU-a", 987)])
    assert data.hardware is not None
    assert data.hardware.samples[2]["time"].tolist() == [500]
    assert data.hardware.samples[2]["sm_active_pct"].tolist() == [42.0]


def test_an_honest_collection_is_still_refused_without_target_identities(tmp_path, monkeypatch):
    """Even when the collection really is the run's own (pid 123), a production capture
    with no verified target pair is refused: a shared device is not the proof."""
    raw = _pid_collection(tmp_path, monkeypatch, 123)
    (tmp_path / "process-0").mkdir()
    (tmp_path / "process-0" / "result.json").write_text(json.dumps({"pid": 123}))
    with pytest.raises(ValueError, match=r"no verified \(device, pid\)"):
        Ppu().read(raw, load("zw_m890p"), None, [(2, "GPU-a")])
    data = Ppu().read(
        raw, load("zw_m890p"), None, [(2, "GPU-a")], targets=[("GPU-a", 123)]
    )
    assert data.hardware is not None
    assert data.hardware.samples[2]["time"].tolist() == [500]


def test_a_collection_without_process_dirs_keeps_the_device_level_check(tmp_path, monkeypatch):
    """The stricter rule is bound to the production path: a caller with no `process-*`
    helper directories still aligns on the verified device intersection."""
    raw = _pid_collection(tmp_path, monkeypatch, 987)
    data = Ppu().read(raw, load("zw_m890p"), None, [(2, "GPU-a")])
    assert data.hardware is not None
    assert data.hardware.samples[2]["time"].tolist() == [500]


# --- P1-4: the error window enters the scientific interpretation -----------------


def test_cross_domain_orderings_inside_the_error_window_are_reported():
    """Two warps 4 ns apart on different domains, with a +/-5 ns offset bound on the
    non-reference one: their order is not proven, and the decode says so instead of
    printing a strict order. Domain 0 is the reference, so the window is 5 ns, not 10."""
    buf = make(
        {
            0: {"t0": 1000, "c0": 100, "rate": 1.0, "end": 200, "sm": 0,
                "records": [(110, 1, 0), (130, 2 | decode.END, 0)]},
            1: {"t0": 1004, "c0": 100, "rate": 1.0, "end": 200, "sm": 20,
                "records": [(110, 1, 0), (130, 2 | decode.END, 0)]},
        },
        2,
    )
    kwargs = {"timer_domains": DOMAINS, "timer_domain_offsets_ticks": {0: 0, 1: 0}}
    exact = decode.timeline_of(buf, 2, PLAN, **kwargs)
    assert exact.cross_domain_ordering is None
    unsure = decode.timeline_of(buf, 2, PLAN, timer_domain_uncertainty_ns=5, **kwargs)
    block = unsure.cross_domain_ordering
    assert block is not None
    assert block["cross_domain_ordering_uncertainty_ns"] == 5
    assert block["widest_ordering_window_ns"] == 5
    assert block["domains_active"] == [0, 1]
    assert block["cross_domain_warp_pairs"] == 1
    assert block["ordering_ambiguous_warp_pairs"] == 1  # the 4 ns gap is inside 5 ns
    assert block["examples"][0]["kind"] == "warp_start"
    assert block["examples"][0]["gap_ns"] == 4.0
    assert "not a proven ordering" in block["note"]
    # A gap wider than the window is a proven ordering, and is not counted.
    far = make(
        {
            0: {"t0": 1000, "c0": 100, "rate": 1.0, "end": 200, "sm": 0,
                "records": [(110, 1, 0), (130, 2 | decode.END, 0)]},
            1: {"t0": 1100, "c0": 100, "rate": 1.0, "end": 200, "sm": 20,
                "records": [(110, 1, 0), (130, 2 | decode.END, 0)]},
        },
        2,
    )
    settled = decode.timeline_of(far, 2, PLAN, timer_domain_uncertainty_ns=5, **kwargs)
    assert settled.cross_domain_ordering["ordering_ambiguous_warp_pairs"] == 0


def test_a_cross_domain_async_edge_inside_the_window_is_not_a_proven_causality():
    """An issue on domain 0 and a wait on domain 1 only 2 ns apart: with a +/-5 ns bound
    on domain 1's offset the wait may have preceded the issue, so the edge is reported
    as ordering-ambiguous rather than as a proven producer-consumer causality."""
    from tests.unit.test_decode import ISSUE, WAIT, WAIT_

    buf = make(
        {
            0: {"t0": 1000, "c0": 100, "rate": 1.0, "end": 200, "sm": 0,
                "records": [(110, ISSUE, 0)]},
            1: {"t0": 1000, "c0": 100, "rate": 1.0, "end": 200, "sm": 20,
                "records": [(112, WAIT, 0), (118, WAIT_, 0)]},
        },
        2,
    )
    tl = decode.timeline_of(
        buf, 2, PLAN, timer_domains=DOMAINS, timer_domain_offsets_ticks={0: 0, 1: 0},
        timer_domain_uncertainty_ns=5,
    )
    block = tl.cross_domain_ordering
    assert block["cross_domain_async_pairs"] == 1
    assert block["ordering_ambiguous_async_pairs"] == 1
    edge = next(e for e in block["examples"] if e["kind"] == "async_issue_wait")
    assert edge["op"] == "/async/0" and edge["gap_ns"] == 2.0 and edge["window_ns"] == 5


def test_the_summary_records_the_ordering_uncertainty_of_each_gpu(call, monkeypatch):  # noqa: F811 - the imported profile fixture
    """P1-4: summary.json carries the cross-domain ordering bandwidth, so a reader of
    the artifact is not left to take an error-window ordering as strict causality. The
    two warps start 4 ns apart, inside both cards' error windows (5 ns and 7 ns)."""
    source, inputs, out, _ = _two_card_call(call, monkeypatch, _cards(), gap=4)
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code == ExitCode.PASS
    summary = json.loads((out / "summary.json").read_text())
    assert summary["env"]["cross_domain_ordering_uncertainty_ns"] == 7
    bounds = []
    for row in summary["per_gpu"]:
        block = row["cross_domain_ordering"]
        bounds.append(block["cross_domain_ordering_uncertainty_ns"])
        assert block["domains_active"] == [0, 1]
        assert block["cross_domain_warp_pairs"] == 1
        assert block["ordering_ambiguous_warp_pairs"] == 1
        assert block["examples"][0]["gap_ns"] == 4.0
        assert "not a proven ordering" in block["note"]
    assert sorted(bounds) == [5, 7]  # each GPU its own card's bound, not one broadcast


# --- P2: strict inputs, the signed immediate, and the vendor default -------------


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"timer_domains": ((0.9,), (20,))}, "not an integer compute-unit"),
        ({"timer_domains": ((True,), (20,))}, "not an integer compute-unit"),
        ({"timer_domains": ((0,), (20.0,))}, "not an integer compute-unit"),
        ({"timer_domain_offsets_ticks": {0: 0, 1: 1 << 63}}, "int64"),
        ({"timer_domain_offsets_ticks": {0: 0, 1: -(1 << 63) - 1}}, "int64"),
        ({"timer_domain_offsets_ticks": {0: 0, 1: 0.9}}, "not an integer"),
        ({"timer_domain_offsets_ticks": {0: 0, 1: True}}, "not an integer"),
    ],
)
def test_fractional_units_and_out_of_range_offsets_are_refused(kwargs, match):
    """`int(0.9)` is 0 and `int(True)` is 1: coercing them would place a warp in a domain
    it was never declared in. An offset beyond int64 would wrap the anchor subtraction."""
    buf = make(
        {
            0: {"t0": 1000, "c0": 100, "rate": 1.0, "end": 200, "sm": 0,
                "records": [(110, 1, 0), (130, 2 | decode.END, 0)]},
            1: {"t0": 6000, "c0": 100, "rate": 1.0, "end": 200, "sm": 20,
                "records": [(110, 1, 0), (130, 2 | decode.END, 0)]},
        },
        2,
    )
    base = {"timer_domains": DOMAINS, "timer_domain_offsets_ticks": {0: 0, 1: 5000}}
    with pytest.raises(decode.Uncalibrated, match=match):
        decode.timeline_of(buf, 2, PLAN, **{**base, **kwargs})


def test_the_longest_back_edge_immediate_stays_negative():
    """`-0x80000000` is the int32 minimum: sign-extending the magnitude and negating it
    afterwards overflowed to +0x80000000, turning the longest back-edge forward."""
    here = 0x1000
    assert _branch_target("-0x80000000", "nomatch", here, {}) == here + 8 - 0x80000000 * 8
    assert _branch_target("0x80000000", "nomatch", here, {}) == here + 8 - 0x80000000 * 8
    assert _branch_target("-0x3", "nomatch", 0x18, {}) == 0x08
    assert _branch_target("0xfffffffd", "nomatch", 0x10, {}) == 0x00
    assert _branch_target("0x1", "nomatch", 0x28, {}) == 0x38


def test_the_vendor_base_answers_uncalibrated_by_default():
    """P2-1: a vendor whose devices have one wall timer inherits the default None; the
    method is not an abstract burden every backend must implement."""
    from weaveprof.backends.base import Vendor
    from weaveprof.backends.nvidia.backend import Nvidia

    assert Nvidia().calibrate_timer_domains(load("h20"), {}) is None
    assert Vendor.calibrate_timer_domains(Nvidia(), load("h20")) is None
    assert Ppu().calibrate_timer_domains(load("h20"), {}) is None  # single-domain platform


# --- P1-5: the runtime the target really loaded ---------------------------------


def test_the_marker_binds_the_loaded_runtime_and_degrades_when_ambiguous(tmp_path):
    """dl_iterate_phdr finds the runtime the target loaded: a unique match is bound with
    RTLD_NOLOAD (nothing new loaded), several versions degrade to the driver pair rather
    than guessing .13/.12, and only a target with no runtime uses the soname order."""
    compiler = shutil.which("cc") or shutil.which("gcc")
    from weaveprof import runonce

    include = runonce._cuda_include()
    if compiler is None or include is None:
        pytest.skip("a C compiler and the CUDA headers are needed for the dlopen fixture")
    harness = tmp_path / "loaded.c"
    harness.write_text(
        r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <stdio.h>
#include <string.h>

#define MAX_CALLS 16
static const char* loaded_paths[4];
static unsigned long loaded_addrs[4];
static unsigned loaded_count;
static const char* loadable;
static int calls;
static const char* seen_names[MAX_CALLS];
static int seen_flags[MAX_CALLS];
static void* fake_dlopen(const char* filename, int flags);
static void* fake_dlsym(void* handle, const char* name);
static int fake_phdr(int (*cb)(struct dl_phdr_info*, size_t, void*), void* data);

#define dlopen fake_dlopen
#define dlsym fake_dlsym
#define dl_iterate_phdr fake_phdr
#include "wp_runonce.c"
#undef dl_iterate_phdr
#undef dlsym
#undef dlopen

static int fake_start(void) { return 0; }
static int fake_stop(void) { return 0; }

static int fake_phdr(int (*cb)(struct dl_phdr_info*, size_t, void*), void* data) {
    for (unsigned i = 0; i < loaded_count; ++i) {
        struct dl_phdr_info info;
        memset(&info, 0, sizeof info);
        info.dlpi_name = loaded_paths[i];
        info.dlpi_addr = (ElfW(Addr))loaded_addrs[i];
        if (cb(&info, sizeof info, data)) return 1;
    }
    return 0;
}

static void* fake_dlopen(const char* filename, int flags) {
    if (calls >= MAX_CALLS) return NULL;
    seen_names[calls] = filename;
    seen_flags[calls++] = flags;
    if (flags & RTLD_NOLOAD) {
        for (unsigned i = 0; i < loaded_count; ++i)
            if (!strcmp(filename, loaded_paths[i])) return (void*)filename;
        return NULL;
    }
    if (loadable && !strcmp(filename, loadable)) return (void*)filename;
    return NULL;
}

static void* fake_dlsym(void* handle, const char* name) {
    (void)handle;
    if (!strcmp(name, "cudaProfilerStart")) return (void*)fake_start;
    if (!strcmp(name, "cudaProfilerStop")) return (void*)fake_stop;
    return NULL;
}

static void reset_marks(void) {
    calls = 0;
    p_rt_start = NULL;
    p_rt_stop = NULL;
    g_rt_looked = 0;
}

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "check failed at line %d\n", __LINE__); \
    return 1; } } while (0)

int main(void) {
    /* One runtime loaded, under its full path: bind exactly it, load nothing new. */
    loaded_paths[0] = "/opt/cuda/lib64/libcudart.so.12.4";
    loaded_addrs[0] = 0x7000;
    loaded_count = 1;
    loadable = "libcudart.so.13";
    reset_marks();
    wp_runtime_marks();
    CHECK(calls == 1);
    CHECK(p_rt_start == fake_start && p_rt_stop == fake_stop);
    CHECK(!strcmp(seen_names[0], "/opt/cuda/lib64/libcudart.so.12.4"));
    CHECK(seen_flags[0] & RTLD_NOLOAD);

    /* Two versions loaded at once: no guessing, degrade to the driver markers. */
    loaded_paths[1] = "/usr/lib/libcudart.so.13";
    loaded_addrs[1] = 0x8000;
    loaded_count = 2;
    reset_marks();
    wp_runtime_marks();
    CHECK(calls == 0);
    CHECK(p_rt_start == NULL && p_rt_stop == NULL);

    /* Two names for ONE object (one load base) is still a unique runtime. */
    loaded_paths[1] = "/usr/lib/libcudart.so.12";
    loaded_addrs[1] = 0x7000;
    reset_marks();
    wp_runtime_marks();
    CHECK(calls == 1 && p_rt_start == fake_start);

    /* Nothing loaded: the original soname order, NOLOAD first then a real load. */
    loaded_count = 0;
    loadable = "libcudart.so.12";
    reset_marks();
    wp_runtime_marks();
    CHECK(calls == 5);
    CHECK(p_rt_start == fake_start);
    for (int i = 0; i < 3; ++i) CHECK(seen_flags[i] & RTLD_NOLOAD);
    for (int i = 3; i < 5; ++i) CHECK(!(seen_flags[i] & RTLD_NOLOAD));
    CHECK(!strcmp(seen_names[3], "libcudart.so.13"));
    CHECK(!strcmp(seen_names[4], "libcudart.so.12"));
    return 0;
}
''',
        encoding="utf-8",
    )
    binary = tmp_path / "loaded"
    built = subprocess.run(
        [compiler, "-std=gnu11", f"-I{include}", f"-I{runonce._SOURCE.parent}",
         str(harness), "-ldl", "-o", str(binary)],
        capture_output=True, text=True,
    )
    assert built.returncode == 0, built.stderr
    done = subprocess.run([binary], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
