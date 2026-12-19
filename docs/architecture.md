# WeaveProfiler Architecture

WeaveProfiler is a focused, five-layer profiler designed around one clear
boundary criterion:

> Anything that changes from one user or cluster to another (remote access,
> package installation, GPU selection, job queueing/locking, privilege policy)
> belongs to the user and their agent. Only the invariant core belongs to
> WeaveProfiler.

## Layer Structure

Dependency flow is strictly top-down and enforced mechanically by
`tests/unit/test_layering.py`:

```
Access          cli.py, mcp_server.py, install/
    |
Orchestration   pipeline.py, doctor.py
    |
Capabilities    inject.py, runner.py, capture.py, decode.py, checks/, export/, seal.py
    |
Descriptions    formats/, model.py, frontends/, platforms/, hosts/
    |
In-Kernel       recorders/, runonce/
```

Key isolation invariants:
- **Capabilities do not import each other**: only `pipeline.py` sequences them.
- **Orchestration never imports Access**: `doctor.py` and `pipeline.py` stay
  independent of CLI/MCP presentation.
- **No vendor or language names above Descriptions**: capability, orchestration,
  and access modules remain hardware- and frontend-agnostic.
- **In-Kernel uses standard library only**: `weaveprof.runonce` runs inside the
  target program's Python environment without pulling engine dependencies into it.

## In-Kernel Recorder & 3-Build / 6-Run Pipeline

1. **AST Instrumentation (`frontends/cuda_cpp/`, `inject.py`)**: Parses kernel
   source with `tree-sitter-cpp` without preprocessing or compiler flags, checks
   statement/block legality, and injects low-overhead single-register probes
   into a temporary working copy of the source tree.
2. **Fixed-Address Buffer (`runonce/`, `recorders/cuda_cpp/`)**: Maps a private
   record buffer at a fixed virtual address before launch so the kernel signature
   never changes. Probes record 16-byte `(clock, tag, aux)` entries without
   introducing warp-wide collective synchronizations.
3. **Validation Pipeline (`pipeline.py`, `checks/`)**:
   - Builds original + counting-instrumented copy -> times original (Run 1) and
     measures per-warp record counts (Run 2).
   - Rebuilds final instrumented copy with exact buffer sizing -> times final
     copy twice (Runs 3–4), re-times original for drift/repeatability (Run 5),
     and collects records + optional hardware counters (Run 6).
   - Enforces five scientific checks: **output equivalence**, **record
     completeness**, **instrumentation overhead**, **main instruction
     structure**, and **SM occupancy**, plus non-blocking **register spill
     flagging**.
4. **Outputs (`decode.py`, `export/`, `seal.py`)**:
   - Vectorized NumPy decoding of millions of records (`summary.json`) with
     shared warp role resolution (`probe.warp_roles` > `regions[].role` >
     inferred fallback).
   - Publication-grade 4-panel static visualization (`overview.png`, 260 DPI):
     - **Panel A**: High-frequency hardware utilization curves with external top
       legend, `y=100` reference line, magenta zoom band, and bottom 2-row
       Hardware Summary Card (`peak` / `mean`).
     - **Panel B**: Vectorized RGB all-SM phase waterfall with sub-pixel short
       wait suppression, idle SM whitespace, and magenta zoom link band.
     - **Panel C**: Representative SM/CTA full-duration warp timeline with
       `W00 · role` labels, async in-flight depth bars, adaptive-LOD green `▼`
       issue markers, per-warp summary column, and magenta dashed zoom box.
     - **Panel D**: Deterministic local zoom window (up to 32 iterations in a
       steady-state/peak window or a high-wait/active CTA window) linked across
       Panels A–C, omitted automatically for sparse kernels that are already
       resolved at full scale.
   - Native protobuf Perfetto trace (`trace.perfetto-trace.gz`) covering all SMs
     up to a 5M-slice budget with role-annotated warp tracks
     (`CTA <cta> · W<w> (<role>)`), plus on-demand SM/CTA re-export from
     `records.bin`.
   - Read-only verifiable HMAC-SHA256 `seal.json` binding artifacts and source
     hashes.

## GPU Platform Generalization & PMU Sampling Controls

`platforms/` combines generic NVIDIA architecture profiles (SM80 Ampere, SM89
Ada, SM90 Hopper, SM100–103 Blackwell) with runtime SM-count discovery via CUDA
driver attributes (`cuDeviceGetAttribute`). Calibrated SKU presets (`H20`,
`B200`, `B300`) override architecture defaults where vendor counters require
scaling or custom sampling rates, and `WEAVEPROF_PLATFORM_FILE` lets users
supply custom SKU JSON files without modifying the package (driver SM overrides
do not replace an explicit `WEAVEPROF_PLATFORM_FILE`).

Hardware PMU sampling defaults to high frequency on single-GPU runs (200 kHz on
H20, 100 kHz on B200/B300 and generic profiles) and auto-budgets across devices
on multi-GPU runs. A single retry at the platform's secondary frequency
(built-in preset 20 kHz) triggers only when hardware sampling is enabled, no
prior hardware error occurred, at least one GPU reports a retryable uncollected
reason, and the original frequency is known and strictly above a positive
secondary frequency. Users can explicitly tune sampling via
`WEAVEPROF_HW_FREQ_HZ` (frequency override in Hz) and
`WEAVEPROF_HW_DEVICES=first|all` (default `first` samples only the primary GPU
at full single-GPU rate; `all` samples every visible GPU with device-budgeted
frequency).
