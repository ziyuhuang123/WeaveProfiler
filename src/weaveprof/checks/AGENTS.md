# Checks (`src/weaveprof/checks/`)

L3 Capability package deciding whether a profiling run is scientifically trustworthy. `__init__.py` exports the five blocking gates in `CHECKS`, binary selection (`compiled_kernel`), launch validation (`launches_per_call`), non-blocking register-spill attribution (`stack_flags`), and shared evidence types (`Evidence`, `Process`, `Run`, `CheckResult`).

## Layering & Isolation Rules

- **Strict L3 boundary**: modules in `checks/` may import ONLY from `weaveprof.checks.*` and L4 Descriptions (`formats/`, `model.py`, `frontends/base.py`, `platforms/base.py`).
- NEVER import sibling L3 capabilities (`inject`, `runner`, `capture`, `decode`, `export`, `seal`), L1/L2, or L5.
- **Zero vendor/tool leakage**: NEVER embed hardware vendor, GPU SKU, vendor-tool, or kernel-language strings in `checks/*.py` (`test_layering.py`). Target properties arrive solely via `Evidence.platform` (`warp_size`, `unit`, `main_instructions`, `sync_instructions`, `stack_instructions`).

## Registration & Non-Relaxation Contract

- Five blocking gates register via `@_blocking` (`_common.py`) and run in `vocab.Check` order (`output`, `records`, `overhead`, `structure`, `occupancy`): `_output.py`, `_records.py`, and `_overhead.py` hold one gate each, while `_binary.py` implements both `structure` and `occupancy` (plus `compiled_kernel`).
- Inner check functions return a 3-tuple `(summary, problems, next_step)`; `@_blocking` wraps each into `CHECKS` returning `CheckResult`. Any non-empty `problems` blocks `ExitCode.PASS`; when `pipeline.py` aggregates all problems, it returns `ExitCode.AGENT_CAN_FIX` (`1`) ONLY if EVERY problem has `who == "agent"` (otherwise `ExitCode.STOP` (`2`)).
- NEVER relax thresholds, silence failures, or guess past ambiguity:
  - **`output` (`_output.py`)**: compares instrumented outputs against original runs `1` and `5` across repeated calls to distinguish stateful calls from non-determinism.
  - **`records` (`_records.py`)**: verifies begin/end pairing, zero dropped records (no full segments), warp open/close anchors, execution of every declared region/async op, absence of unwrapped-call/stale-cursor header flags, monotonic timestamps, valid probe tags, launch grid/block consistency, and per-slot async issue/wait ordering.
  - **`overhead` (`_overhead.py`)**: first rejects missing runs and zero-duration original baselines; with valid timings, rejects runs where original runs `1` and `5` drift by more than `DRIFT_LIMIT_PCT = 5.0` (±5%, half the limit) on any GPU, then fails a GPU only when the instrumented combined median deviates by more than `LIMIT_PCT = 10.0` (±10%) against **both** individual original run medians (`min(map(abs, against_each_run_pct)) > LIMIT_PCT`, on `"kernel"` basis when traced or `"call"` fallback). Multi-GPU asymmetric drift appends a diagnostic hint without weakening the gate.
  - **`launches_per_call` (`_launches.py`)**: requires identical positive integer launches per call across all processes, separating zero-match `capture_missing` vs `symbol_mismatch` from non-multiple counts.
  - **`structure` & `occupancy` (`_binary.py`)**: `structure` requires exact per-mnemonic equality of `platform.main_instructions` (cross-checking statically absent probe tags against runtime records as `static_unmatched_but_observed` vs `missing_probes`), and reports `instruction_evidence` (`disassembled` / `unavailable` / `one_build_only`) so a parity number computed from two empty readings is never read as a measurement; a build only one side could disassemble is a blocking `who="user"` problem. `occupancy` computes CTAs per compute unit from compiled `registers`/`shared` plus runtime-recorded `block` and `dynamic_shared` and fails if occupancy drops. A resource the toolchain never reported is `None`, not `0`: it contributes no limit, `resource_evidence` names it `not_reported_by_toolchain`, `limits_applied` lists the limits that really bounded residency, and `resource_note` discloses that the architecture's thread/CTA limits stood in for the unmeasured resource.

## Two-Phase Binary Matching Contracts (`_binary.py`)

- **Phase 1 (instrumented selection)**: `compiled_kernel(original, instrumented, plan, platform, *, observed_inst=(), observed_orig=())` picks the highest-priority-arch instrumented candidates holding plan probes plus entry anchor/probes. When `len(probed) > 1`, `_narrow_by_observed()` first checks exact membership in `observed_inst` (preserving full ambiguity immediately if exact yields >1 hit; falling back to `_normalize_symbol()` against `observed_inst` only on 0 exact hits, and likewise preserving full ambiguity immediately if normalized yields >1 hit). Cross-build `observed_orig` is consulted ONLY when `observed_inst` is empty or yields 0 exact and 0 normalized hits, normalizing across all candidates (never exact short-circuiting) and accepting only a unique match.
- **Phase 2 (original match)**: after selecting the unique instrumented instance, matches original instances by exact `(name, arch)` first; only on 0 hits does it fall back to `_normalize_symbol()` (Itanium ABI `_GLOBAL__N__...` build-path hash stripping) on the same `arch`, and if that yields >1 hit with `observed_orig` present, narrows via exact `i.name in observed_orig`.
- **Diagnostic keys**: `binaries_scanned` and `files_scanned` are included ONLY on 0-hit rejections; multi-hit rejections report `build`, `candidates`, `name`, and (for instrumented builds) `not_running_the_entry`.

## Output Comparison Contracts (`_output.py`)

- **Bitwise by default**: numerical tolerance applies ONLY when the user declares finite, non-negative `Tolerance(rtol, atol)` in `run.json:/tolerance`.
- **Precision & scaling**: `rtol` and `max_rel_diff` scale by reference magnitude `|a|`; 64-bit integer comparisons use exact arithmetic and `Fraction` boundary checks; float64 paths avoid overflow and preserve exact `inf`. `orig_repeat_identical` / `orig_rerun_identical` remain strictly bitwise alongside `*_within_tolerance` flags, and `orig_vs_orig_bitwise` is surfaced when a tolerance failure coincides with original bitwise noise.
- **Byte-only outputs**: opaque dtypes without numeric decoding (such as `<V2` / FP8) are compared byte-for-byte. When `total == 0` and `bytes_total > 0`, summaries MUST report `"max_abs_diff": None` and `"max_rel_diff": None` (never fabricate `0.0`), and emit `"compared": "bytes"` ONLY when there are no `shape_or_dtype_mismatches` (otherwise omit `compared`).

## Transparent Register-Spill Flags (`_stack.py`)

- `stack_flags(evidence)` stays outside `CHECKS` and NEVER alters exit status.
- Uses heuristic `difflib.SequenceMatcher(..., autojunk=False)` mnemonic diffing to attribute added `platform.stack_instructions` at two levels: `probe` (exact declaration) and `elsewhere` (grouped between neighboring probes, where either boundary may be `None` before the first or after the last probe, attributing `declaration` only when bounded by a matching begin/end pair). `summary.json` stores full detailed flags; `figure.py` marks affected regions with `*` in the legend plus a concise summary note.

## Verification

```bash
uv run pytest -q tests/unit/test_checks.py tests/unit/test_binaries.py tests/unit/test_layering.py
```
