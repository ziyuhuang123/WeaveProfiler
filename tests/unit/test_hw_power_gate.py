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

from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.test_pipeline import call as _given_call
from weaveprof import checks
from weaveprof.export import figure
from weaveprof.formats.vocab import Check, HardwareMode
from weaveprof.platforms.base import HardwareCurve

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
