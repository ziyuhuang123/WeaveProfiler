"""Capability: deterministic bottleneck diagnosis helpers and rules.

Responsible for: normalizing verified summary metrics and ranking evidence-backed
bottleneck hypotheses with explicit counter-evidence.
Not responsible for: calling sibling capabilities, running GPU code, or CLI I/O.
"""

from weaveprof.engine.diagnose._metrics import check_summary_digest, extract_gpu

SCHEMA = 1

__all__ = ["SCHEMA", "check_summary_digest", "extract_gpu"]
