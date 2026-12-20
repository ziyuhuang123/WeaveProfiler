"""SM clock curve and effective tensor utilization (tensor active x clock / boost clock)."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.test_decode import PLAN, PROBE, two_warps
from weaveprof.backends import load as load_platform
from weaveprof.backends.nvidia import backend as nvidia
from weaveprof.engine import decode
from weaveprof.engine.export import Selection, figure


def _hw(clock_mhz: float | None, with_ref: bool, n: int = 12) -> np.ndarray:
    names = [("time", "<i8"), ("tensor_active_pct", "<f8")]
    if clock_mhz is not None:
        names.append(("sm_clock_mhz", "<f8"))
    if with_ref:
        names += [("sm_clock_max_mhz", "<f8"), ("effective_tensor_pct", "<f8")]
    hw = np.zeros(n, dtype=names)
    hw["time"] = np.arange(n) * 10
    hw["tensor_active_pct"] = 60.0
    if clock_mhz is not None:
        hw["sm_clock_mhz"] = clock_mhz
    if with_ref:
        hw["sm_clock_max_mhz"] = 2000.0
        hw["effective_tensor_pct"] = 60.0 * clock_mhz / 2000.0
    return hw


def test_hz_stored_clock_is_normalized_to_mhz_and_mhz_left_alone():
    hz = np.array([2_035_381_611.0, 2_022_765_725.0, np.nan])
    nvidia._normalize_mhz(hz)
    assert hz[0] == pytest.approx(2035.381611) and np.isnan(hz[2])
    mhz = np.array([2035.0, 1500.0])
    nvidia._normalize_mhz(mhz)
    assert mhz.tolist() == [2035.0, 1500.0]


def test_effective_tensor_uses_boost_clock_and_masks_invalid_clocks(monkeypatch):
    platform = load_platform("b300")
    dtype = np.dtype([("time", "<i8")] + [(c.name, "<f8") for c in platform.curves])
    table = np.zeros(6, dtype)
    table["tensor_active_pct"] = [90.0, 100.0, np.nan, 80.0, 80.0, 80.0]
    table["sm_clock_mhz"] = [1600.0, 2060.0, 1800.0, 0.0, -50.0, np.inf]
    devices = [(0, "GPU-ABCD-0001")]
    monkeypatch.setattr(nvidia, "_sm_max_clocks_mhz", lambda uuids: {"abcd0001": 2000.0})
    out = nvidia._with_effective_tensor({0: table}, platform, devices)[0]
    assert out["sm_clock_max_mhz"].tolist() == [2000.0] * 6
    assert out["effective_tensor_pct"][:2].tolist() == pytest.approx([72.0, 103.0])
    assert np.isnan(out["effective_tensor_pct"][2:]).all()
    monkeypatch.setattr(nvidia, "_sm_max_clocks_mhz", lambda uuids: {})
    same = nvidia._with_effective_tensor({0: table}, platform, devices)[0]
    assert "effective_tensor_pct" not in (same.dtype.names or ())


def test_clock_strip_stays_out_of_panel_a_and_reports_boost_share():
    hw = _hw(1600.0, with_ref=True)
    names = [c.name for c in figure._prepare_hardware_curves(hw)]
    assert "sm_clock_mhz" not in names and "sm_clock_max_mhz" not in names
    assert "effective_tensor_pct" in names
    clock = figure._prepare_clock_strip(hw)
    assert clock is not None and clock.peak == 2000.0 and clock.mean == pytest.approx(1600.0)
    assert "80% of boost" in clock.label
    assert figure._prepare_clock_strip(_hw(None, with_ref=False)) is None
    no_ref = figure._prepare_clock_strip(_hw(1700.0, with_ref=False))
    assert no_ref is not None and "boost" not in no_ref.label


def test_overview_draws_clock_strip_with_nan_zero_inf_and_turbo_above_100pct(tmp_path):
    pytest.importorskip("matplotlib")
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    panels = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=2)
    hw = _hw(2060.0, with_ref=True, n=6)
    hw["tensor_active_pct"] = 100.0
    hw["sm_clock_mhz"] = [2060.0, np.nan, 0.0, -10.0, np.inf, 2060.0]
    hw["effective_tensor_pct"] = [103.0, np.nan, np.nan, np.nan, np.nan, 103.0]
    curves = (SimpleNamespace(name="tensor_active_pct", label="Tensor Active %", short=None),)
    info = figure._draw(
        panels, tl, PROBE, None, tmp_path / "turbo_nan.png",
        hardware=hw, curves=curves, hw_freq_hz=200_000,
    )
    card = " | ".join(info["hw_card_texts"])
    assert info["clock_drawn"] is True and "103.0%" in card


@pytest.mark.parametrize(
    "clock_mhz,with_ref", [(1600.0, True), (2060.0, True), (1700.0, False), (None, False)]
)
def test_overview_draws_clock_strip_only_when_collected(tmp_path, clock_mhz, with_ref):
    pytest.importorskip("matplotlib")
    tl = decode.timeline_of(two_warps(), 2, PLAN)
    panels = figure.layout(tl, PROBE, Selection((0,), (0,)), sm_count=2)
    curves = (SimpleNamespace(name="tensor_active_pct", label="Tensor Active %", short=None),)
    info = figure._draw(
        panels, tl, PROBE, None, tmp_path / "clock.png",
        hardware=_hw(clock_mhz, with_ref), curves=curves, hw_freq_hz=200_000,
    )
    card = " | ".join(info["hw_card_texts"])
    assert ("SM Clock" in card) == (clock_mhz is not None)
    assert ("Eff. Tensor" in card) == with_ref
    assert info["clock_drawn"] == (clock_mhz is not None)


def test_sm_max_clocks_mhz_bounds_hung_nvml_driver_call(monkeypatch):
    release = threading.Event()

    def _hung_cdll(_name):
        class _Fn:
            argtypes = None
            restype = None

            def __call__(self):
                release.wait(timeout=2.0)
                return 0

        return SimpleNamespace(nvmlInit_v2=_Fn())

    monkeypatch.setattr(nvidia.ctypes, "CDLL", _hung_cdll)
    try:
        assert nvidia._sm_max_clocks_mhz(["GPU-ABCD-0001"], timeout_s=0.03) == {}
    finally:
        release.set()
