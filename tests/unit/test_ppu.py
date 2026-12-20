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
from pathlib import Path

import pytest

from tests.unit.test_decode import PLAN, make
from tests.unit.test_pipeline import call  # noqa: F401 - the offline profile fixture
from tests.unit.test_ppu_platform import _Done, _gpu
from weaveprof import decode, pipeline, platforms
from weaveprof.formats.feedback import Rejected
from weaveprof.formats.vocab import ExitCode, HardwareMode
from weaveprof.platforms import load
from weaveprof.platforms.base import TimerCalibration, TimerDomain
from weaveprof.platforms.nvidia import _uuid
from weaveprof.platforms.ppu import (
    _CALIBRATION_PROBE,
    _CALIBRATION_ROUNDS,
    Ppu,
    _card_calibration,
)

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
    from weaveprof.platforms import ppu as ppu_module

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
    from weaveprof.platforms import nvidia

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
    from weaveprof.export import Selection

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
    from weaveprof.platforms import nvidia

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
    from weaveprof.export import Selection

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
    from weaveprof.export import Selection

    source, inputs, out, _ = _two_card_call(call, monkeypatch, _cards())
    assert pipeline.profile(source, inputs, HardwareMode.OFF, out).code == ExitCode.PASS
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["env"]["timer_domain_offsets_ticks"] = {"0": 0, "1": 100}  # GPU 0's, on GPU 1
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(Rejected) as refused:
        pipeline.export_trace(out, 1, Selection((3,), None), None)
    assert "disagrees with itself" in refused.value.problems[0].what
