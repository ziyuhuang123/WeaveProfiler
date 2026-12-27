"""summary.json: the numbers of one profile call (UI 4.2).

Responsible for: the shape of summary.json. Facts only, no conclusions.
Not responsible for: computing any of the numbers.

summary.json is written only when a call got as far as decoding records. A
call that stops earlier (bad input, a build that fails) leaves feedback.json
only.

The top-level keys are closed. Stage-specific payloads follow their producers
and can include platform-specific metrics. Older summaries may omit sections.
"""

from typing import Any, Literal

from pydantic import Field

from weaveprof.engine.formats._base import Strict
from weaveprof.engine.formats.vocab import ExitCode


class Summary(Strict):
    """The whole of summary.json."""

    schema_: Literal[1] = Field(default=1, alias="schema")
    code: ExitCode
    kernel: dict[str, Any] | None = None
    probes: list[dict[str, Any]] | None = None
    env: dict[str, Any] | None = None
    time: dict[str, Any] | None = None
    per_gpu: list[dict[str, Any]] | None = None
    calibration_by_uuid: dict[str, dict[str, Any]] | None = None
    checks: dict[str, dict[str, Any]] | None = None
    flags: list[dict[str, Any]] | None = None
    spill: dict[str, Any] | None = None
    diagnostic_quality: dict[str, Any] | None = None
    power: dict[str, Any] | None = None
    not_done: list[str] | None = None
    notices: list[str] | None = None
    inputs: dict[str, Any] | None = None
    shown_in_figure: dict[str, Any] | None = None
    files: dict[str, Any] | None = None
    runtime_injection: bool | None = None
    runtime_manifests: list[dict[str, Any]] | None = None
    runtime_evidence: dict[str, Any] | None = None
