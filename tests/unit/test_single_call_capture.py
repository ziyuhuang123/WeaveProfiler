"""One-call counter captures keep the warm timing pass and compare the right outputs."""

import json
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest

from tests.unit import test_pipeline as pipeline_fixtures
from weaveprof import backends
from weaveprof.engine import pipeline
from weaveprof.engine.formats.vocab import Check, ExitCode, HardwareMode

call = pipeline_fixtures.call
given_board_power = pipeline_fixtures.given_board_power


@pytest.mark.parametrize("scenario", ["off", "direct", "retry", "retry-invalid", "corrupt"])
def test_single_call_capture_keeps_verification_and_power(call, monkeypatch, scenario):
    source, inputs, out, _ = call
    platform = backends.load("h20").model_copy(update={"single_call_capture": True})
    monkeypatch.setattr(pipeline, "_platform", lambda: platform)
    monkeypatch.setattr(pipeline.capture, "available", lambda *a: (True, "ready"))
    mode = HardwareMode.OFF if scenario == "off" else HardwareMode.DIRECT
    retry = scenario in ("retry", "retry-invalid")
    overrides = []
    plans = {}
    sampled = []
    runner = pipeline.runner.run
    active = False

    def prefix(platform, mode, trace_only, out_dir, freq_override_hz=None):
        if not trace_only:
            overrides.append(freq_override_hz)
        return []

    @contextmanager
    def power(*args):
        nonlocal active
        active = True
        try:
            yield {"data": None, "why": "no sensor here"}
        finally:
            active = False

    def run(copy_dir, spec, plan, command_prefix, extra_env, out_dir):
        plans[out_dir.name] = plan
        if active:
            sampled.append(out_dir.name)
        result = runner(copy_dir, spec, plan, command_prefix, extra_env, out_dir)
        if plan.mark_calls:
            raw = out_dir / pipeline.capture.RAW_DIR
            raw.mkdir(parents=True, exist_ok=True)
            (raw / pipeline.capture.LAUNCH_FILE).write_text("{}")
        if scenario == "corrupt" and out_dir.name == "run6-record":
            (tensor,) = out_dir.glob("process-*/x.1.bin")
            tensor.write_bytes(np.ones(4, dtype="<f4").tobytes())
        return result

    def read(platform, out_dir, sudo_cleanup=False):
        (proc,) = out_dir.glob("process-*/result.json")
        pid = json.loads(proc.read_text())["pid"]
        low = out_dir.name == "run6-record-lowfreq"
        attempted = 20_000 if low else 50_000
        trace = pipeline_fixtures._make_hw_capture([(pid, "u0")], attempted)
        first, last = plans[out_dir.name].mark_calls
        if out_dir.name.startswith("run6-") and mode != HardwareMode.OFF:
            if retry and (not low or scenario == "retry-invalid"):
                # Samples in the window still belong to a failed metric stream.
                # Its reported rate is below the retry rate, its requested rate above.
                hw = replace(
                    trace.hardware,
                    frequency_hz=10_000,
                    metadata={"attempted_hz": attempted, "failed_metrics": {0: "bad"}},
                )
                return replace(trace, hardware=hw)
            return trace
        kernels = np.repeat(trace.kernels, last - first + 1)
        for field in ("start", "end"):
            kernels[field] += np.arange(len(kernels)) * 4000
        return replace(trace, kernels=kernels, hardware=None)

    monkeypatch.setattr(pipeline, "_power_capture", power)
    monkeypatch.setattr(pipeline.runner, "run", run)
    monkeypatch.setattr(pipeline.capture, "command_prefix", prefix)
    monkeypatch.setattr(pipeline.capture, "read", read)
    result = pipeline.profile(source, inputs, mode, out)
    expected = (4, 5) if scenario == "off" else (1, 4, 5)
    for name in ("run1-orig", "run3-inst", "run4-inst", "run5-orig"):
        assert plans[name].calls == 19
        assert plans[name].mark_calls == (4, 19)
        assert plans[name].save_outputs == (() if name == "run4-inst" else expected)
    assert plans["run2-count"].record_call == 3
    assert sampled == (["run6-record", "run6-record-lowfreq"] if retry else ["run6-record"])
    if retry:
        assert overrides == [None, 20_000]
        assert any("50000 Hz" in note and "20000 Hz" in note for note in result.notices)
    for name in sampled:
        plan = plans[name]
        assert plan.calls == plan.record_call == expected[0]
        assert plan.save_outputs == (expected[0],)
        assert plan.mark_calls == ((3, 4) if scenario == "off" else (1, 1))
    output = json.loads((out / "summary.json").read_text())["checks"]["output"]
    if scenario == "corrupt":
        assert result.code == ExitCode.STOP and Check.OUTPUT in result.failed
        assert output["recorded_call_verified"] is False
    elif scenario == "retry-invalid":
        assert result.code == ExitCode.STOP
        assert Check.ENVIRONMENT in result.failed and Check.HARDWARE in result.failed
        assert output["recorded_call_verified"] is True
    else:
        assert result.code == ExitCode.PASS, result.error
        assert output["recorded_call_verified"] is True
