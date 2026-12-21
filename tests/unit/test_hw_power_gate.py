"""The hardware and power gates: asked-for curves are blocking evidence.

`--hardware sudo|direct` asks for hardware metric curves and, on a platform whose
backend declares a board-power sampler, the power curve too. A curve that was not
collected, came back empty, or was omitted beyond the alignment tolerance blocks the
call (code 2, who=user, the gate's word in `failed`) instead of passing on a notice.
An empty row set, or an expected GPU whose whole row is missing, blocks too.
An explicit `--hardware off` keeps the software-only behavior.

The pure rules are tested on the row shapes decode and the pipeline produce. The
end-to-end tests reuse test_pipeline's stand-in program (`call` fixture) but run
without its board-power stand-in, so the real gate decides; power is controlled by
standing in the sensor context with either no data or samples that really align.
"""

import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.test_pipeline import _make_hw_capture
from tests.unit.test_pipeline import call as _given_call
from weaveprof.backends.base import HardwareCurve
from weaveprof.engine import checks, pipeline
from weaveprof.engine.export import figure
from weaveprof.engine.formats.vocab import Check, ExitCode, HardwareMode
from weaveprof.engine.model import PowerData

# Re-register test_pipeline's stand-in program fixture here under its own name. Its
# module's autouse board-power stand-in deliberately does not apply to these tests:
# the real gate must decide, with power controlled by the sensor stand-ins below.
call = pytest.fixture(_given_call.__wrapped__)

MODES = [HardwareMode.DIRECT, HardwareMode.SUDO]
SESSION_MONO = 10_000_000_000
SESSION_UNIX = 1_797_574_000_000_000_000
K0 = 7_000_000  # the kernel window _make_hw_capture places at [K0, K0 + 2010]
POWER_DTYPE = [
    ("mono_ns", "<i8"), ("unix_ns", "<i8"), ("query_ns", "<i8"), ("sensor_ts_us", "<i8"),
    ("power_w", "<f8"), ("power_limit_w", "<f8"), ("limit_code", "<i1"), ("sensor_code", "<i1"),
]
ALIGNED = np.zeros(2, dtype=[("time", "<i8"), ("tensor_active_pct", "<f8")])
POWER_ALIGNED = np.zeros(
    3, dtype=[("time", "<i8"), ("power_w", "<f8"), ("power_limit_w", "<f8")]
)
POWER_ALIGNED["time"] = [0, 1000, 2000]
POWER_ALIGNED["power_w"] = [600.0, 900.0, 600.0]
POWER_ALIGNED["power_limit_w"] = 1100.0


def _panel_a(aligned, _block):
    return figure.has_panel_a_curves(aligned, None)


def _renderable_power(aligned, block):
    return (
        figure._prepare_power_strip(aligned) is not None
        or figure._prepare_run_power_strip(block) is not None
    )


# --- the pure rules -----------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_hardware_gate_blocks_uncollected_error_and_alignment_omission(mode):
    rows = {
        "0": (
            None,
            {"available": False, "not_collected": True, "why": "not collected: no metrics"},
        ),
        "1": (None, {"available": False, "why": "collection error: the collector failed"}),
        "2": (
            None,
            {
                "available": False,
                "alignment_error_pct": 3.4,
                "why": "the records' window and the kernel's duration differ: not placed",
            },
        ),
    }
    problems = checks.hardware_gate(mode, rows, renderable=_panel_a)
    assert [p.check for p in problems] == [Check.HARDWARE] * 3
    assert all(p.who == "user" and p.action == "none" for p in problems)
    assert [p.measured["gpu"] for p in problems] == ["0", "1", "2"]
    assert all(p.measured["hardware_mode"] == mode.value for p in problems)
    assert problems[2].measured["alignment_error_pct"] == 3.4
    assert "not placed" in problems[2].what


@pytest.mark.parametrize("mode", MODES)
def test_hardware_gate_passes_valid_curves_and_deliberate_skips(mode):
    rows = {
        "0": (ALIGNED, {"available": True, "alignment_confidence": "ok"}),
        "1": (None, {"available": False, "skipped_first": True, "why": "primary GPU only"}),
    }
    assert checks.hardware_gate(mode, rows, renderable=_panel_a) == ()
    assert (
        checks.hardware_gate(mode, rows, renderable=_panel_a, expected=("0", "1")) == ()
    )


@pytest.mark.parametrize("mode", MODES)
def test_empty_rows_block_both_gates(mode):
    """An empty row set is a missing measurement, never a pass on an empty set."""
    (hw_problem,) = checks.hardware_gate(mode, {}, renderable=_panel_a)
    assert hw_problem.check == Check.HARDWARE and hw_problem.who == "user"
    assert hw_problem.action == "none"
    assert hw_problem.measured == {
        "gpu": None,
        "hardware_mode": mode.value,
        "why": "no GPU rows were produced",
    }
    (pw_problem,) = checks.power_gate(
        mode, {}, supported=True, renderable=_renderable_power
    )
    assert pw_problem.check == Check.POWER and pw_problem.who == "user"
    assert pw_problem.action == "none"
    assert pw_problem.measured == {
        "gpu": None,
        "hardware_mode": mode.value,
        "why": "no GPU rows were produced",
    }


def test_power_gate_direct_empty_rows_counterexample():
    """Astra R4 P1-1: the deterministic counterexample must block, not return ()."""
    (problem,) = checks.power_gate(
        HardwareMode.DIRECT, {}, supported=True, renderable=lambda a, b: False
    )
    assert problem.check == Check.POWER and problem.who == "user"
    assert problem.action == "none"
    assert problem.measured["gpu"] is None
    assert problem.measured["why"] == "no GPU rows were produced"


@pytest.mark.parametrize("mode", MODES)
def test_expected_gpu_with_no_row_blocks(mode):
    """Astra R4 P1-1: rows covering only GPU "0" must not hide GPU "1"'s missing row."""
    (hw_problem,) = checks.hardware_gate(
        mode,
        {"0": (ALIGNED, {"available": True, "alignment_confidence": "ok"})},
        renderable=_panel_a,
        expected=("0", "1"),
    )
    assert hw_problem.check == Check.HARDWARE and hw_problem.who == "user"
    assert hw_problem.measured["gpu"] == "1"
    assert hw_problem.measured["why"] == "no curve row was produced for this GPU"
    (pw_problem,) = checks.power_gate(
        mode,
        {"0": (POWER_ALIGNED, {"available": True})},
        supported=True,
        renderable=_renderable_power,
        expected=("0", "1"),
    )
    assert pw_problem.check == Check.POWER and pw_problem.who == "user"
    assert pw_problem.measured["gpu"] == "1"
    assert pw_problem.measured["why"] == "no curve row was produced for this GPU"


@pytest.mark.parametrize("mode", MODES)
def test_expected_gpu_explicitly_skipped_passes(mode):
    """A deliberately skipped GPU is out of scope even when its whole row is absent."""
    assert (
        checks.power_gate(
            mode,
            {"0": (POWER_ALIGNED, {"available": True})},
            supported=True,
            renderable=_renderable_power,
            skipped={"1"},
            expected=("0", "1"),
        )
        == ()
    )
    assert (
        checks.power_gate(
            mode,
            {},
            supported=True,
            renderable=_renderable_power,
            skipped={"0", "1"},
            expected=("0", "1"),
        )
        == ()
    )


def test_hardware_off_is_never_gated():
    rows = {"0": (None, {"available": False, "not_collected": True, "why": "anything"})}
    assert checks.hardware_gate(HardwareMode.OFF, rows, renderable=_panel_a) == ()
    assert (
        checks.power_gate(
            HardwareMode.OFF, rows, supported=True, renderable=_renderable_power
        )
        == ()
    )


@pytest.mark.parametrize("mode", MODES)
def test_power_gate_blocks_missing_power_only_when_the_platform_samples_it(mode):
    rows = {
        "0": (None, {"available": False, "why": "no power curve: no board power samples"}),
        "1": (POWER_ALIGNED, {"available": True}),
    }
    (problem,) = checks.power_gate(
        mode, rows, supported=True, renderable=_renderable_power
    )
    assert problem.check == Check.POWER and problem.who == "user"
    assert problem.measured["gpu"] == "0"
    assert "no board power samples" in problem.what
    # A backend without a power sampler declares no support: nothing is demanded.
    assert (
        checks.power_gate(mode, rows, supported=False, renderable=_renderable_power) == ()
    )
    # The primary-only device scope deliberately leaves GPUs out: they are not failures.
    assert (
        checks.power_gate(
            mode, rows, supported=True, renderable=_renderable_power, skipped={"0"}
        )
        == ()
    )
    assert (
        checks.power_gate(
            mode, {"1": rows["1"]}, supported=True, renderable=_renderable_power
        )
        == ()
    )


# --- the utilization contradiction rule ---------------------------------------


def _aligned(**columns):
    n = len(next(iter(columns.values())))
    table = np.zeros(n, dtype=[("time", "<i8")] + [(name, "<f8") for name in columns])
    table["time"] = np.arange(n) * 1000
    for name, values in columns.items():
        table[name] = values
    return table


def _records(rows):
    """A decoded timeline stand-in: (cta, warp, start_ns, end_ns) per warp segment."""
    warps = np.zeros(
        len(rows), dtype=[("cta", "<i8"), ("warp", "<i8"), ("start", "<f8"), ("end", "<f8")]
    )
    for i, row in enumerate(rows):
        warps[i] = row
    return SimpleNamespace(warps=warps)


BUSY = _records([(0, 0, 0.0, 2000.0), (0, 1, 0.0, 2000.0), (1, 0, 100.0, 1900.0)])
IDLE = _records([])
ZERO_LENGTH = _records([(0, 0, 500.0, 500.0)])
CURVES = (
    HardwareCurve(name="sm_active_pct", metrics=("counter",), unit="pct", reference=False),
    HardwareCurve(name="memory_bw_pct", metrics=("counter",), unit="pct", reference=False),
    HardwareCurve(name="sm_clock_mhz", metrics=("counter",), unit="mhz", reference=False),
    HardwareCurve(name="boost_clock_mhz", metrics=("counter",), unit="mhz", reference=True),
)


@pytest.mark.parametrize("mode", MODES)
def test_utilization_gate_passes_a_real_non_zero_curve(mode):
    rows = {"0": (_aligned(sm_active_pct=[0.0, 42.0, 100.0], memory_bw_pct=[0.0, 0.0, 0.0]),
                  {"available": True})}
    assert checks.utilization_gate(mode, rows, records={"0": BUSY}, curves=CURVES) == ()


@pytest.mark.parametrize("mode", MODES)
def test_utilization_gate_blocks_all_zero_curves_over_busy_records(mode):
    """The rejected picture: Panel B shows every SM busy, Panel A flatlines at 0%."""
    rows = {"0": (_aligned(sm_active_pct=[0.0, 0.0], memory_bw_pct=[0.0, 0.0]),
                  {"available": True})}
    (problem,) = checks.utilization_gate(mode, rows, records={"0": BUSY}, curves=CURVES)
    assert problem.check == Check.HARDWARE
    assert problem.who == "user" and problem.action == "none"
    assert problem.measured["gpu"] == "0"
    assert problem.measured["hardware_mode"] == mode.value
    assert problem.measured["active_ctas"] == 2
    assert problem.measured["active_warp_segments"] == 3
    assert problem.measured["utilization_peaks_pct"] == {
        "memory_bw_pct": 0.0, "sm_active_pct": 0.0,
    }
    assert problem.measured["samples_in_window"] == 2
    assert "every utilization curve peaked at 0%" in problem.what
    assert "3 warp segment(s)" in problem.what


@pytest.mark.parametrize("mode", MODES)
def test_utilization_gate_blocks_when_only_the_clock_is_non_zero(mode):
    """A clock is not utilization: 1300 MHz with every utilization at 0% still blocks."""
    rows = {"0": (_aligned(sm_active_pct=[0.0], memory_bw_pct=[0.0], sm_clock_mhz=[1300.0]),
                  {"available": True})}
    (problem,) = checks.utilization_gate(mode, rows, records={"0": BUSY}, curves=CURVES)
    assert problem.measured["utilization_curves"] == ["memory_bw_pct", "sm_active_pct"]


@pytest.mark.parametrize("mode", MODES)
def test_utilization_gate_blocks_when_only_power_or_a_reference_line_is_non_zero(mode):
    rows = {"0": (
        _aligned(
            sm_active_pct=[0.0], power_w=[900.0], power_limit_w=[1100.0],
            boost_clock_mhz=[1500.0],
        ),
        {"available": True},
    )}
    (problem,) = checks.utilization_gate(mode, rows, records={"0": BUSY}, curves=CURVES)
    assert problem.measured["utilization_curves"] == ["sm_active_pct"]


@pytest.mark.parametrize("active", [0.0, np.nan])
def test_memory_traffic_cannot_validate_a_dead_active_unit_counter(active):
    table = _aligned(sm_active_pct=[active], tensor_active_pct=[0.0], memory_bw_pct=[49.7])
    (problem,) = checks.utilization_gate(
        HardwareMode.DIRECT, {"0": (table, {})}, records={"0": BUSY}, curves=CURVES
    )
    assert "sm_active_pct" in problem.measured["why"]
    assert problem.measured["utilization_peaks_pct"]["memory_bw_pct"] == 49.7
    table["sm_active_pct"] = 80.0  # A memory-only kernel may leave the tensor unit idle.
    assert not checks.utilization_gate(
        HardwareMode.DIRECT, {"0": (table, {})}, records={"0": BUSY}, curves=CURVES
    )


def test_utilization_gate_is_silent_without_hardware_or_without_busy_records():
    rows = {"0": (_aligned(sm_active_pct=[0.0]), {"available": True})}
    assert checks.utilization_gate(
        HardwareMode.OFF, rows, records={"0": BUSY}, curves=CURVES
    ) == ()
    for records in ({"0": IDLE}, {"0": ZERO_LENGTH}, {}):
        assert checks.utilization_gate(
            HardwareMode.DIRECT, rows, records=records, curves=CURVES
        ) == ()


def test_utilization_gate_leaves_unavailable_and_skipped_rows_to_the_presence_gates():
    zero = _aligned(sm_active_pct=[0.0])
    rows = {
        "0": (None, {"available": False, "not_collected": True, "why": "no metrics"}),
        "1": (zero, {"available": False, "skipped_first": True, "why": "primary GPU only"}),
    }
    assert checks.utilization_gate(
        HardwareMode.DIRECT, rows, records={"0": BUSY, "1": BUSY}, curves=CURVES
    ) == ()
    assert checks.utilization_gate(
        HardwareMode.DIRECT, {"1": (zero, {"available": True})},
        records={"1": BUSY}, curves=CURVES, skipped={"1"},
    ) == ()


def test_utilization_gate_reports_every_contradicting_gpu():
    rows = {
        "0": (_aligned(sm_active_pct=[0.0]), {"available": True}),
        "1": (_aligned(sm_active_pct=[7.0]), {"available": True}),
        "2": (_aligned(sm_active_pct=[0.0]), {"available": True}),
    }
    problems = checks.utilization_gate(
        HardwareMode.DIRECT, rows, records={g: BUSY for g in rows}, curves=CURVES
    )
    assert [p.measured["gpu"] for p in problems] == ["0", "2"]


# --- end to end through the pipeline ------------------------------------------


def _procs(out_dir):
    loaded = [json.loads((p / "result.json").read_text()) for p in out_dir.glob("process-*")]
    loaded.sort(key=lambda r: (r["device"]["ordinal"], r["pid"]))
    return [(r["pid"], r["device"]["uuid"]) for r in loaded]


def _hw_on(monkeypatch, mode, read):
    """Run 6 collects hardware in `mode`; the collector is stood in by `read`."""
    monkeypatch.setattr(pipeline.capture, "available", lambda platform, m: (m == mode, "ready"))
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    real_runner_run = pipeline.runner.run

    def fake_runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        outcome = real_runner_run(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if out_dir.name.startswith("run6-"):
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        return outcome

    monkeypatch.setattr(pipeline.runner, "run", fake_runner)
    monkeypatch.setattr(pipeline.capture, "read", read)


def _read_anchored(platform, out_dir, sudo_cleanup=False):
    cap = _make_hw_capture(_procs(out_dir), 50000, in_window=True)
    return replace(cap, session_start_mono_ns=SESSION_MONO, session_start_unix_ns=SESSION_UNIX)


def _never_write(*args, **kwargs):
    raise AssertionError("figure.write must not run when a requested-curve gate failed")


@contextmanager
def _no_power(vendor, env=None, platform=None):
    yield {"data": None, "why": "not available: no power sensor in this test"}


def _power_rows():
    """Instant-sensor samples that really align inside [K0, K0 + 2010]: five polls,
    four verified refreshes (power changes each poll, spaced 300 ns >= min_refresh)."""
    arr = np.zeros(5, dtype=POWER_DTYPE)
    t = np.array([200, 600, 1000, 1400, 1800], dtype=np.int64)
    arr["mono_ns"] = SESSION_MONO + K0 + t
    arr["unix_ns"] = SESSION_UNIX + K0 + t
    arr["query_ns"] = 100
    arr["power_w"] = [600.0, 900.0, 600.0, 900.0, 600.0]
    arr["power_limit_w"] = 1100.0
    arr["limit_code"] = 1
    arr["sensor_code"] = 1
    return arr


@contextmanager
def _given_power(vendor, env=None, platform=None):
    yield {
        "data": PowerData(
            source="given instant", interval_s=0.000001,
            samples={"u0": _power_rows()},
            names={"u0": "given"}, sources={"u0": "given instant"},
            sensor_kinds={"u0": "instant"},
            min_refresh_by_uuid={"u0": 200},
            capture_window_mono_ns=(SESSION_MONO + K0 - 1000, SESSION_MONO + K0 + 3010),
        ),
        "why": None,
    }


@contextmanager
def _run_only_power(vendor, env=None, platform=None):
    """A 20 ms sensor straddles the 2 us kernel without producing an in-window curve."""
    arr = np.zeros(2, dtype=POWER_DTYPE)
    offsets = np.array([-20_000_000, 20_000_000], dtype=np.int64)
    arr["mono_ns"] = SESSION_MONO + K0 + offsets
    arr["unix_ns"] = SESSION_UNIX + K0 + offsets
    arr["query_ns"] = 100
    arr["power_w"] = [400.0, 650.0]
    arr["power_limit_w"] = 1100.0
    arr["limit_code"] = 1
    arr["sensor_code"] = 1
    yield {
        "data": PowerData(
            source="20 ms instant", interval_s=0.02,
            samples={"u0": arr},
            names={"u0": "given"}, sources={"u0": "20 ms instant"},
            sensor_kinds={"u0": "instant"}, min_refresh_by_uuid={"u0": 200},
            capture_window_mono_ns=(
                SESSION_MONO + K0 - 30_000_000,
                SESSION_MONO + K0 + 30_000_000,
            ),
        ),
        "why": None,
    }


@pytest.mark.parametrize("mode", MODES)
def test_hardware_not_collected_blocks_with_hardware_in_failed(call, monkeypatch, mode):
    source, inputs, out, _ = call
    monkeypatch.setattr(pipeline, "_power_capture", _no_power)
    result = pipeline.profile(source, inputs, mode, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert Check.HARDWARE in result.failed and "hardware" in result.failed
    problems = json.loads((out / "feedback.json").read_text())["problems"]
    gate = next(p for p in problems if p["check"] == "hardware")
    assert gate["who"] == "user" and gate["measured"]["hardware_mode"] == mode.value
    assert not (out / "seal.json").exists() and not (out / "records.bin").exists()


@pytest.mark.parametrize("mode", MODES)
def test_power_missing_blocks_with_power_in_failed(call, monkeypatch, mode):
    source, inputs, out, _ = call
    _hw_on(
        monkeypatch, mode,
        lambda platform, out_dir, sudo_cleanup=False: _make_hw_capture(
            _procs(out_dir), 50000, in_window=True
        ),
    )
    monkeypatch.setattr(pipeline, "_power_capture", _no_power)
    result = pipeline.profile(source, inputs, mode, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert Check.POWER in result.failed and "power" in result.failed
    assert Check.HARDWARE not in result.failed  # the hardware curve itself was fine
    summary = json.loads((out / "summary.json").read_text())
    assert summary["per_gpu"][0]["hardware"]["available"] is True
    problems = json.loads((out / "feedback.json").read_text())["problems"]
    gate = next(p for p in problems if p["check"] == "power")
    assert gate["who"] == "user" and "no power sensor" in gate["measured"]["why"]
    assert "--hardware off" in json.loads((out / "feedback.json").read_text())["next"]
    assert not (out / "seal.json").exists()


@pytest.mark.parametrize("mode", MODES)
def test_both_curves_valid_passes(call, monkeypatch, mode):
    source, inputs, out, _ = call
    _hw_on(monkeypatch, mode, _read_anchored)
    monkeypatch.setattr(pipeline, "_power_capture", _given_power)
    result = pipeline.profile(source, inputs, mode, out)
    assert result.code == ExitCode.PASS, json.loads((out / "feedback.json").read_text())
    assert result.failed == ()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["per_gpu"][0]["hardware"]["available"] is True
    assert summary["power"]["available"] is True
    assert (out / "overview.png").is_file() and (out / "seal.json").is_file()


def _read_all_zero(platform, out_dir, sudo_cleanup=False):
    """A capture that aligns perfectly and is finite everywhere, yet saw no work."""
    cap = _read_anchored(platform, out_dir, sudo_cleanup)
    for samples in cap.hardware.samples.values():
        samples["tensor_active_pct"] = 0.0
    return cap


@pytest.mark.parametrize("mode", MODES)
def test_pipeline_blocks_all_zero_utilization_over_busy_records(call, monkeypatch, mode):
    """The pipeline must really call the contradiction gate: finite, aligned, renderable
    curves that all peak at 0% over a busy recorded launch are a stop, not a sealed figure."""
    source, inputs, out, _ = call
    _hw_on(monkeypatch, mode, _read_all_zero)
    monkeypatch.setattr(pipeline, "_power_capture", _given_power)
    result = pipeline.profile(source, inputs, mode, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert Check.HARDWARE in result.failed
    problems = json.loads((out / "feedback.json").read_text())["problems"]
    gate = next(p for p in problems if p["check"] == "hardware")
    assert gate["who"] == "user" and gate["action"] == "none"
    assert "every utilization curve peaked at 0%" in gate["what"]
    assert gate["measured"]["utilization_peaks_pct"] == {"tensor_active_pct": 0.0}
    assert gate["measured"]["active_warp_segments"] > 0
    assert gate["measured"]["active_ctas"] > 0
    assert not (out / "overview.png").exists()
    assert not (out / "seal.json").exists()


def test_pipeline_gates_receive_the_run6_gpu_set_as_expected(call, monkeypatch):
    """The gates must know every GPU run 6 ran on, so a dropped whole row cannot pass."""
    source, inputs, out, _ = call
    _hw_on(monkeypatch, HardwareMode.DIRECT, _read_anchored)
    monkeypatch.setattr(pipeline, "_power_capture", _given_power)
    seen = {}
    real_hardware_gate, real_power_gate = checks.hardware_gate, checks.power_gate

    def hardware_spy(mode, rows, *, renderable, expected=None):
        seen["hardware"] = expected
        return real_hardware_gate(mode, rows, renderable=renderable, expected=expected)

    def power_spy(mode, rows, *, supported, renderable, skipped=(), expected=None):
        seen["power"] = expected
        return real_power_gate(
            mode,
            rows,
            supported=supported,
            renderable=renderable,
            skipped=skipped,
            expected=expected,
        )

    monkeypatch.setattr(pipeline.checks, "hardware_gate", hardware_spy)
    monkeypatch.setattr(pipeline.checks, "power_gate", power_spy)
    result = pipeline.profile(source, inputs, HardwareMode.DIRECT, out)
    assert result.code == ExitCode.PASS, result.error
    assert seen == {"hardware": ("0",), "power": ("0",)}


@pytest.mark.parametrize("mode", MODES)
def test_short_kernel_full_run_power_passes_gate_and_profile(call, monkeypatch, mode):
    """No in-window samples is not a failure when the verified full-run strip is drawable."""
    source, inputs, out, _ = call
    _hw_on(monkeypatch, mode, _read_anchored)
    monkeypatch.setattr(pipeline, "_power_capture", _run_only_power)
    result = pipeline.profile(source, inputs, mode, out)
    assert result.code == ExitCode.PASS, result.error
    assert result.failed == ()
    summary = json.loads((out / "summary.json").read_text())
    block = summary["power"]["gpus"]["0"]
    assert summary["power"]["available"] is False  # no aligned in-kernel array
    assert block["samples_in_window"] == 0
    assert block["run_power_w"]["trace"]["verified"] is True
    assert _renderable_power(None, block)
    assert (
        checks.power_gate(
            mode,
            {"0": (None, block)},
            supported=True,
            renderable=_renderable_power,
        )
        == ()
    )
    assert (out / "overview.png").is_file() and (out / "seal.json").is_file()


@pytest.mark.parametrize("mode", MODES)
def test_unrenderable_hardware_blocks_and_removes_stale_figure(call, monkeypatch, mode):
    """Clock-only and all-NaN arrays are aligned evidence, but neither is a Panel A curve."""
    clock_only = np.zeros(
        2,
        dtype=[
            ("time", "<i8"),
            ("sm_clock_mhz", "<f8"),
            ("sm_clock_max_mhz", "<f8"),
        ],
    )
    clock_only["time"] = [0, 1000]
    clock_only["sm_clock_mhz"] = 1800.0
    clock_only["sm_clock_max_mhz"] = 2000.0
    all_nan = ALIGNED.copy()
    all_nan["tensor_active_pct"] = np.nan
    for bad in (clock_only, all_nan):
        assert not _panel_a(bad, {})
        (problem,) = checks.hardware_gate(
            mode, {"0": (bad, {"available": True})}, renderable=_panel_a
        )
        assert problem.check == Check.HARDWARE and problem.who == "user"

    source, inputs, out, _ = call
    out.mkdir()
    stale = out / "overview.png"
    stale.write_bytes(b"old overview")
    monkeypatch.setattr(pipeline, "_artifact_dir", lambda _inputs, target: target)
    _hw_on(monkeypatch, mode, _read_anchored)
    monkeypatch.setattr(pipeline, "_power_capture", _given_power)
    monkeypatch.setattr(pipeline.figure, "write", _never_write)

    def clock_only_align(*args, **kwargs):
        return clock_only, {
            "available": True,
            "alignment_confidence": "ok",
            "alignment_error_pct": 0.0,
            "curves": {},
        }

    monkeypatch.setattr(pipeline.decode, "align_hardware", clock_only_align)
    result = pipeline.profile(source, inputs, mode, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert Check.HARDWARE in result.failed and Check.POWER not in result.failed
    assert not stale.exists() and not stale.is_symlink()
    assert not (out / "seal.json").exists()
    problems = json.loads((out / "feedback.json").read_text())["problems"]
    assert any(p["check"] == "hardware" for p in problems)


@pytest.mark.parametrize("mode", MODES)
def test_unrenderable_power_blocks_and_removes_stale_symlink(call, monkeypatch, mode):
    """An all-NaN aligned power array without a full-run trace must not false-pass."""
    nan_power = POWER_ALIGNED.copy()
    nan_power["power_w"] = np.nan
    assert not _renderable_power(nan_power, {"available": True})
    (problem,) = checks.power_gate(
        mode,
        {"0": (nan_power, {"available": True})},
        supported=True,
        renderable=_renderable_power,
    )
    assert problem.check == Check.POWER and problem.who == "user"

    source, inputs, out, _ = call
    out.mkdir()
    stale = out / "overview.png"
    stale.symlink_to(out.parent / "previous-overview.png")
    assert stale.is_symlink()
    monkeypatch.setattr(pipeline, "_artifact_dir", lambda _inputs, target: target)
    _hw_on(monkeypatch, mode, _read_anchored)
    monkeypatch.setattr(pipeline, "_power_capture", _given_power)
    monkeypatch.setattr(pipeline.figure, "write", _never_write)

    def nan_power_align(*args, **kwargs):
        return nan_power, {
            "available": True,
            "alignment_confidence": "ok",
            "alignment_error_pct": 0.0,
        }

    monkeypatch.setattr(pipeline.decode, "align_power", nan_power_align)
    result = pipeline.profile(source, inputs, mode, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert Check.POWER in result.failed and Check.HARDWARE not in result.failed
    assert not stale.exists() and not stale.is_symlink()
    assert not (out / "seal.json").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["power"]["available"] is True  # non-None alone would have false-passed
    problems = json.loads((out / "feedback.json").read_text())["problems"]
    assert any(p["check"] == "power" for p in problems)


def test_hardware_off_still_passes_without_any_curves(call, monkeypatch):
    source, inputs, out, _ = call
    monkeypatch.setattr(pipeline, "_power_capture", _no_power)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.PASS, result.error
    assert result.failed == ()
    assert (out / "overview.png").is_file()


@pytest.mark.parametrize("mode", MODES)
def test_a_backend_without_a_power_sampler_is_not_asked_for_power(call, monkeypatch, mode):
    source, inputs, out, _ = call

    class _NoPowerVendor:
        def read_binaries(self, *args, **kwargs):
            return []

        def power_scope(self, env=None, *, wide=False):
            return dict(env or {})

    _hw_on(
        monkeypatch, mode,
        lambda platform, out_dir, sudo_cleanup=False: _make_hw_capture(
            _procs(out_dir), 50000, in_window=True
        ),
    )
    monkeypatch.setattr(pipeline, "vendor_of", lambda platform: _NoPowerVendor())
    result = pipeline.profile(source, inputs, mode, out)
    assert result.code == ExitCode.PASS, json.loads((out / "feedback.json").read_text())
    assert result.failed == ()


@pytest.mark.parametrize("mode", MODES)
def test_alignment_omission_beyond_tolerance_blocks(call, monkeypatch, mode):
    source, inputs, out, _ = call

    def read_skewed(platform, out_dir, sudo_cleanup=False):
        cap = _make_hw_capture(_procs(out_dir), 50000, in_window=True)
        cap.kernels["end"][0] += 70  # 2080 ns window vs 2010 ns records: ~3.37% > 3%
        return cap

    _hw_on(monkeypatch, mode, read_skewed)
    monkeypatch.setattr(pipeline, "_power_capture", _no_power)
    result = pipeline.profile(source, inputs, mode, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert Check.HARDWARE in result.failed
    problems = json.loads((out / "feedback.json").read_text())["problems"]
    gate = next(p for p in problems if p["check"] == "hardware")
    assert gate["measured"]["alignment_error_pct"] > 3.0
    assert not (out / "overview.png").exists() and not (out / "seal.json").exists()


def test_omission_on_a_non_display_gpu_no_longer_passes_silently(call, monkeypatch):
    """Two GPUs, only the non-display one omitted: the display GPU has its Panel A, so
    the figure is drawn — but the call must not pass while a requested curve is missing."""
    source, inputs, out, _ = call
    orig_prog = (inputs / "run_once.py").read_text()
    (inputs / "run_once.py").write_text(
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
    run_cfg = json.loads((inputs / "run.json").read_text())
    run_cfg["env"] = {"WEAVEPROF_HW_DEVICES": "all"}
    (inputs / "run.json").write_text(json.dumps(run_cfg))

    def read_gpu1_skewed(platform, out_dir, sudo_cleanup=False):
        cap = _make_hw_capture(_procs(out_dir), 50000, in_window=True)
        cap.kernels["end"][1] += 500  # GPU 1 far beyond tolerance; GPU 0 aligns exactly
        return cap

    _hw_on(monkeypatch, HardwareMode.DIRECT, read_gpu1_skewed)
    monkeypatch.setattr(pipeline, "_power_capture", _no_power)
    dest = out.parent / "non-display-omission"
    result = pipeline.profile(source, inputs, HardwareMode.DIRECT, dest)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert Check.HARDWARE in result.failed
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["per_gpu"][0]["hardware"]["available"] is True
    assert summary["per_gpu"][1]["hardware"]["available"] is False
    assert summary["shown_in_figure"]["gpu"] == 0  # the display GPU had its curve
    problems = json.loads((dest / "feedback.json").read_text())["problems"]
    gate = next(p for p in problems if p["check"] == "hardware")
    assert gate["measured"]["gpu"] == "1"
    assert not (dest / "seal.json").exists() and not (dest / "records.gpu0.bin").exists()


@pytest.mark.parametrize("compute", [0.0, np.nan])
def test_allocated_capacity_and_reference_cannot_prove_activity(compute):
    table = _aligned(compute=[compute], capacity=[70.0], static=[100.0], clock=[1300.0])
    curves = (
        HardwareCurve(name="compute", metrics=("counter",), unit="pct"),
        HardwareCurve(name="capacity", metrics=("counter",), unit="pct", activity=False),
        HardwareCurve(name="static", metrics=("counter",), unit="pct", reference=True),
        HardwareCurve(name="clock", metrics=("counter",), unit="mhz"),
    )
    (p,) = checks.utilization_gate(
        HardwareMode.DIRECT, {"0": (table, {})}, records={"0": BUSY}, curves=curves
    )
    assert p.check == Check.HARDWARE and p.who == "user"
    assert "kernel window" in p.measured["why"]
