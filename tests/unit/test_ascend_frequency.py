"""Regression tests: WEAVEPROF_HW_FREQ_HZ must reach the Ascend msprof command.

The env override used to be dropped silently: ``_sample_hz`` only saw the explicit
``freq_override_hz``, so ``CapturePlan.freq_hz``, ``effective_frequency_hz`` and the
literal frequency handed to msprof all ignored ``WEAVEPROF_HW_FREQ_HZ``. These tests
pin the precedence (positive explicit override > env > platform default), the BiuPerf
and AIC caps, invalid-value fallback, and agreement across all three surfaces.

Offline only: no msprof exec, no device access.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from weaveprof import backends
from weaveprof.backends.ascend import _devices, _metrics
from weaveprof.backends.ascend.backend import Ascend
from weaveprof.engine.formats.vocab import HardwareMode

HW_FREQ_ENV = "WEAVEPROF_HW_FREQ_HZ"
DEVICES = ((0, "npu-0"),)


@pytest.fixture
def vendor(monkeypatch: pytest.MonkeyPatch) -> Ascend:
    monkeypatch.setattr(_devices, "_msprof", lambda: "/usr/bin/msprof")
    return Ascend()


def _command(
    vendor: Ascend, platform, env, override, tmp_path: Path, *, trace_only: bool = False
) -> list[str]:
    return vendor.collector_command(
        HardwareMode.DIRECT, trace_only, env, tmp_path, platform, DEVICES,
        freq_override_hz=override,
    )


def _freq_token(platform, hz: int) -> str:
    """The literal frequency the shim forwards to msprof for a resolved ``hz``."""
    if platform.metric_set == "BiuPerf":
        return str(_metrics._biu_cycles(hz))
    return str(hz)


def _surfaces(vendor: Ascend, platform, env, override, tmp_path: Path):
    cmd = _command(vendor, platform, env, override, tmp_path)
    plan = vendor.capture_plan(
        HardwareMode.DIRECT, False, env, tmp_path, platform, DEVICES,
        freq_override_hz=override,
    )
    eff = vendor.effective_frequency_hz(platform, DEVICES, env, override)
    return cmd, plan, eff


def test_biu_default_without_config_is_six_megahertz(vendor: Ascend, tmp_path: Path) -> None:
    p3 = backends.load("910b3")
    cmd, plan, eff = _surfaces(vendor, p3, {}, None, tmp_path)
    assert eff == 6_000_000
    assert plan.freq_hz == 6_000_000
    assert cmd[4] == "300" and cmd[5] == "BiuPerf"  # 1800 MHz / 6 MHz = 300 cycles
    assert "--instr-profiling-freq=" in cmd[2]


def test_biu_env_three_megahertz_is_effective(vendor: Ascend, tmp_path: Path) -> None:
    p3 = backends.load("910b3")
    env = {HW_FREQ_ENV: "3000000"}
    cmd, plan, eff = _surfaces(vendor, p3, env, None, tmp_path)
    assert eff == 3_000_000
    assert plan.freq_hz == 3_000_000
    assert cmd[4] == "600"  # 1800 MHz / 3 MHz = 600 cycles
    assert "--instr-profiling-freq=" in cmd[2]


@pytest.mark.parametrize("raw", ["10000000", "100000000"])
def test_biu_env_over_cap_still_capped(vendor: Ascend, tmp_path: Path, raw: str) -> None:
    p3 = backends.load("910b3")
    cmd, plan, eff = _surfaces(vendor, p3, {HW_FREQ_ENV: raw}, None, tmp_path)
    assert eff == 6_000_000
    assert plan.freq_hz == 6_000_000
    assert cmd[4] == "300"


def test_biu_env_below_floor_is_clamped(vendor: Ascend, tmp_path: Path) -> None:
    p3 = backends.load("910b3")
    cmd, plan, eff = _surfaces(vendor, p3, {HW_FREQ_ENV: "1000"}, None, tmp_path)
    assert eff == 440_000
    assert plan.freq_hz == 440_000
    assert cmd[4] == _freq_token(p3, 440_000)


def test_pipe_env_thirty_seven_hertz(vendor: Ascend, tmp_path: Path) -> None:
    p1 = backends.load("910b1")
    cmd, plan, eff = _surfaces(vendor, p1, {HW_FREQ_ENV: "37"}, None, tmp_path)
    assert eff == 37
    assert plan.freq_hz == 37
    assert cmd[4] == "37" and cmd[5] == "PipeUtilization"
    assert "--aic-freq=" in cmd[2]


def test_pipe_env_over_cap_is_capped(vendor: Ascend, tmp_path: Path) -> None:
    p1 = backends.load("910b1")
    cmd, plan, eff = _surfaces(vendor, p1, {HW_FREQ_ENV: "500"}, None, tmp_path)
    assert eff == _metrics.MAX_AIC_FREQ_HZ == 100
    assert plan.freq_hz == 100
    assert cmd[4] == "100"


def test_positive_explicit_override_beats_env(vendor: Ascend, tmp_path: Path) -> None:
    p3 = backends.load("910b3")
    env = {HW_FREQ_ENV: "3000000"}
    cmd, plan, eff = _surfaces(vendor, p3, env, 4_000_000, tmp_path)
    assert eff == 4_000_000
    assert plan.freq_hz == 4_000_000
    assert cmd[4] == "450"  # 1800 MHz / 4 MHz = 450 cycles


@pytest.mark.parametrize("raw", ["abc", "", "0", "-5", "   ", "3.5"])
def test_invalid_env_falls_back_to_platform_default(
    vendor: Ascend, tmp_path: Path, raw: str
) -> None:
    p3 = backends.load("910b3")
    cmd, plan, eff = _surfaces(vendor, p3, {HW_FREQ_ENV: raw}, None, tmp_path)
    assert eff == 6_000_000
    assert plan.freq_hz == 6_000_000
    assert cmd[4] == "300"


@pytest.mark.parametrize(
    ("name", "raw", "want"),
    [
        ("910b3", None, 6_000_000),
        ("910b3", "3000000", 3_000_000),
        ("910b3", "10000000", 6_000_000),
        ("910b3", "1000", 440_000),
        ("910b1", None, 100),
        ("910b1", "37", 37),
        ("910b1", "500", 100),
    ],
)
def test_plan_effective_and_command_agree(
    vendor: Ascend, tmp_path: Path, name: str, raw: str | None, want: int
) -> None:
    platform = backends.load(name)
    env = {} if raw is None else {HW_FREQ_ENV: raw}
    cmd, plan, eff = _surfaces(vendor, platform, env, None, tmp_path)
    assert eff == want
    assert plan.freq_hz == eff
    assert cmd[4] == _freq_token(platform, want)
    # The decode/metadata path re-resolves from the effective rate; it must not drift.
    assert _metrics._sample_hz(platform, eff) == eff


def test_sample_hz_precedence_and_caps() -> None:
    p3 = backends.load("910b3")
    p1 = backends.load("910b1")
    env = {HW_FREQ_ENV: "3000000"}
    assert _metrics._sample_hz(p3, None, env) == 3_000_000
    assert _metrics._sample_hz(p3, 4_000_000, env) == 4_000_000  # explicit wins
    assert _metrics._sample_hz(p3, None, {}) == 6_000_000  # platform default
    assert _metrics._sample_hz(p3, None, {HW_FREQ_ENV: "99000000"}) == 6_000_000
    assert _metrics._sample_hz(p1, None, {HW_FREQ_ENV: "37"}) == 37
    assert _metrics._sample_hz(p1, None, {HW_FREQ_ENV: "999"}) == 100


def test_env_hz_parser() -> None:
    assert _metrics._env_hz({HW_FREQ_ENV: "37"}) == 37
    assert _metrics._env_hz({HW_FREQ_ENV: " 3000000 "}) == 3_000_000
    for raw in ("abc", "", "0", "-5"):
        assert _metrics._env_hz({HW_FREQ_ENV: raw}) is None
    assert _metrics._env_hz({}) is None
    assert _metrics._env_hz(None) is None


def test_trace_only_task_based_does_not_arm_sampling(vendor: Ascend, tmp_path: Path) -> None:
    p3 = backends.load("910b3")
    cmd = _command(vendor, p3, {HW_FREQ_ENV: "3000000"}, None, tmp_path, trace_only=True)
    assert cmd[5] == "-"
    assert "--aic-mode=task-based" in cmd[2]
