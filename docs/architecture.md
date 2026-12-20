# WeaveProfiler Architecture

WeaveProfiler is a focused, five-layer profiler designed around one clear
boundary criterion:

> Anything that changes from one user or cluster to another (remote access,
> package installation, GPU selection, job queueing/locking, privilege policy)
> belongs to the user and their agent. Only the invariant core belongs to
> WeaveProfiler.

## Source layout

```text
src/weaveprof/
├── integrations/         CLI, MCP, installation and host profiles
├── engine/               Probe planning, build, six runs, checks and export
├── backends/
│   ├── base.py           Platform schema and Vendor protocol
│   ├── __init__.py       Detection, model lookup and vendor registry
│   ├── nvidia/           backend.py and H20, B200, B300 profiles
│   ├── amd/              backend.py, MI308X profile and wp_rocm_dcs.cpp
│   ├── ppu/              backend.py and ZW-M890P profile
│   └── runtimes/         CUDA and HIP headers and target-process C helpers
└── runonce.py            Public target API with standard library imports only
```

The model identifies code regions in `probe.json`. The project supplies
`run.json` and a launcher. CLI and MCP share the execution protocol in
`engine/pipeline.py`. Kernel instrumentation, output comparisons, sampling
alignment and figure generation run in the package.

## Add a device

1. For an existing vendor, add a uniquely named JSON profile beside its
   `backend.py`. Start with [MI308X](../src/weaveprof/backends/amd/mi308x.json)
   or [ZW-M890P](../src/weaveprof/backends/ppu/zw_m890p.json). Check the
   architecture, unit count, lane width, resource limits, clock domains,
   counter names, units and requested sampling rates against the device.
2. Use `WEAVEPROF_PLATFORM_FILE=/path/to/model.json weaveprof doctor` to
   test an override. Run `weaveprof doctor` again without the override to
   confirm automatic selection. Add offline detection and parsing tests.
3. For a new vendor, implement [Vendor](../src/weaveprof/backends/base.py)
   in its own directory and register it in
   [VENDORS](../src/weaveprof/backends/__init__.py). Implement tool checks,
   device matching, binary inspection and collector parsing. Return samples
   with the device identity, process, launch window and time units.
4. Reuse a compatible runtime. A different device ABI requires a recorder
   and target helper, including support in `runonce.py`. Add a frontend
   only for a different source language or instrumentation scheme.
5. Run the offline suite and profile a matching example on an idle device.
   Inspect output equivalence, launch identity, event completeness, overhead,
   occupancy, counter coverage and alignment. Verify the sealed directory.
   A software-only run cannot validate hardware sampling.

## Dependency layers

The five dependency rules still apply across package directories.
`tests/unit/test_layering.py` checks the following order.

```text
Access          integrations/{cli, mcp_server, install}
Orchestration   engine/{pipeline, doctor}
Capabilities    engine/{inject, runner, capture, decode, checks, export, seal}
Descriptions    engine/{formats, model, frontends}, backends, integrations/hosts
In-Kernel       backends/runtimes, runonce.py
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
2. **Fixed-Address Buffer (`runonce.py`, `backends/runtimes/cuda/`)**: Maps a private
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
4. **Outputs (`decode/`, `export/`, `seal.py`)**:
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

`backends/` combines generic NVIDIA architecture profiles (SM80 Ampere, SM89
Ada, SM90 Hopper, SM100–103 Blackwell) with runtime SM-count discovery via CUDA
driver attributes (`cuDeviceGetAttribute`). Calibrated SKU presets (`H20`,
`B200`, `B300`) override architecture defaults where vendor counters require
scaling or custom sampling rates, and `WEAVEPROF_PLATFORM_FILE` lets users
supply custom SKU JSON files without modifying the package (driver SM overrides
do not replace an explicit `WEAVEPROF_PLATFORM_FILE`).

NVIDIA PMU sampling defaults to high frequency on single-GPU runs (200 kHz on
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
