"""ci_policy.json and gate output schemas (L4 description)."""

from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from weaveprof.engine.formats._base import Strict
from weaveprof.engine.formats.feedback import Rejected, read_json, validate
from weaveprof.engine.formats.vocab import ExitCode

GateStatus = Literal["pass", "fail", "warn_throttled", "retest_required", "incomparable", "skip"]
ThrottlePolicy = Literal["retest", "warn", "fail"]
GateDecision = Literal["pass", "block", "retest", "inconclusive", "repair"]


class CorrectnessPolicy(Strict):
    require_seal: bool = True
    require_baseline_seal: bool = False
    allow_occupancy_drop: bool = False
    max_loop_spill_flags: int = Field(default=0, ge=0)
    require_main_instructions_preserved: bool = True


class PerformancePolicy(Strict):
    require_hardware: bool = False
    max_latency_regression_pct: float = Field(default=3.0, ge=0.0)
    max_hw_drop_pp: dict[str, float] = Field(
        default_factory=lambda: {"effective_compute_pct": 3.0, "memory_bw_pct": 3.0}
    )
    max_wait_increase_pp: float = Field(default=3.0, ge=0.0)
    min_sm_balance_ratio: float = Field(default=0.85, ge=0.0, le=1.0)
    max_multi_gpu_skew_ratio: float = Field(default=1.15, ge=1.0)
    clock_throttle_warn_drop_pct: float = Field(default=8.0, ge=0.0)
    power_cap_ratio_threshold: float = Field(default=0.95, ge=0.5, le=1.2)
    throttle_clock_ratio_threshold: float = Field(default=0.85, ge=0.1, le=1.0)
    throttle_policy: ThrottlePolicy = "retest"
    require_probe_correspondence: bool = True
    max_event_count_ratio_drift: float = Field(default=0.25, ge=0.0)


class CiPolicy(Strict):
    schema_: Literal[1] = Field(default=1, alias="schema")
    correctness: CorrectnessPolicy = Field(default_factory=CorrectnessPolicy)
    performance: PerformancePolicy = Field(default_factory=PerformancePolicy)


class GateCheckItem(Strict):
    category: Literal["correctness", "performance", "environment", "comparability"]
    name: str
    status: GateStatus
    baseline: str | None = None
    candidate: str | None = None
    threshold: str
    detail: str | None = None
    measured: dict[str, Any] = Field(default_factory=dict)


class GateResult(Strict):
    schema_: Literal[1] = Field(default=1, alias="schema")
    code: ExitCode
    decision: GateDecision = "pass"
    passed: bool
    kernel: str | None = None
    device: str | None = None
    throttle_suspected: bool = False
    throttle_reason: str | None = None
    incomparable_regions: tuple[str, ...] = ()
    checks: tuple[GateCheckItem, ...]
    failed_checks: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    summary_line: str
    markdown_path: str | None = None


def load(path: Path | None) -> CiPolicy:
    """Load `ci_policy.json`, or return defaults when `path` is None."""
    if path is None:
        return CiPolicy()
    parsed, problems = validate(CiPolicy, read_json(path), path.name)
    if parsed is None:
        raise Rejected(problems, f"Fix {path} to match ci_policy.json schema and re-run.")
    return parsed
