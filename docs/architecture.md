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
├── engine/               Probe planning, build, six runs, checks, diagnosis and export
├── backends/
│   ├── base.py           Platform schema and Vendor protocol
│   ├── __init__.py       Detection, model lookup and vendor registry
│   ├── nvidia/           backend.py and H20, B200, B300 profiles
│   ├── amd/              backend.py, MI308X profile and wp_rocm_dcs.cpp
│   ├── ppu/              backend.py and ZW-M890P profile
│   ├── ascend/           backend.py and 910B1, 910B3 profiles
│   └── runtimes/         CUDA, HIP and Ascend C headers and target-process C helpers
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
Capabilities    engine/{inject, runner, capture, decode, checks, export, seal, diagnose}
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

1. **Source AST & Closed-Source SASS Frontends (`frontends/`, `inject.py`)**:
   - `cuda_cpp`, `hip_cpp`, and `ascend_c` parse source with `tree-sitter-cpp`
     without preprocessing or compiler flags, check statement/block legality, and
     inject probes into an isolated copy of
     `source_dir`; `ascend_c` binds the record buffer through an explicitly
     designated kernel pointer (`wp_buf` / `wp_record_buf`) passed from
     `runonce.buffer_ptr()`.
   - `sass_binary` analyzes disassembled `.sass` with a two-state CFG pairing
     proof (including predicated `EXIT`/`RET` and trailing branch fall-off),
     hashes the raw-byte `.wp_sass_plan.tsv` plan, and compiles the NVBit
     runtime tool (`wp_nvbit_tool.cu`) when `WEAVEPROF_NVBIT_DIR` is set.
2. **Fixed-Address VMM Buffer (`runonce.py`, `backends/runtimes/`)**: For CUDA and
   HIP, maps a private record buffer at fixed virtual address `WP_BASE` before
   launch so kernel signatures never change, binding physical ownership via VMM
   buffer ID, allocation handle, and monotonic `clear_seq` (unlinking before
   `unmap`); Ascend C instead passes a runtime-allocated buffer pointer as the
   kernel's first argument. Probes write 16-byte `(clock, tag, aux)` entries
   without warp-wide synchronization; the 40-byte buffer tail (`10 × u32`)
   records launch geometry (`grid`, `block`, `dynamic_shared`),
   `FLAG_MIXED_LAUNCH`, and a 64-bit `launch_owner` token.
3. **Validation Pipeline (`pipeline.py`, `checks/`)**:
   - Builds original + counting-instrumented copy -> times original (Run 1) and
     measures per-warp record counts (Run 2).
   - Rebuilds final instrumented copy with exact buffer sizing -> times final
     copy twice (Runs 3–4), re-times original for drift/repeatability (Run 5),
     and collects records + optional hardware counters and board power (Run 6).
     For runtime-injected `.sass` runs, Run 6 decouples software recording
     (`run6-record` under NVBit) and uninstrumented hardware/power sampling
     (`run6-hw` under `nsys` + NVML), cross-checking device UUID bijection,
     launch counts/geometry, bitwise output equivalence, and joint duration
     tolerance (confidence capped at `low`).
   - Enforces five scientific checks: **output equivalence**, **record
     completeness** (including `launch_owner == launch_token`), **instrumentation
     overhead** (`<= ±10%`, baseline drift `<= ±5%`), **main instruction
     structure / binary evidence** (with honest `post_binary_observable: false`
     disclosure under NVBit), and **SM/CU occupancy + hardware sanity**, plus
     non-blocking **register spill flagging**.
4. **Outputs (`decode/`, `export/`, `seal.py`)**:
   - Vectorized NumPy decoding of millions of records (`summary.json`) with
     shared warp role resolution (`probe.warp_roles` > `regions[].role` >
     inferred fallback).
   - Publication-grade static visualization (`overview.png`, 260 DPI):
     - **Single-GPU 4-panel top-down `(A)-(D)`**: **Panel A** aligned hardware
       utilization curves + live SM/CU clock (MHz) + effective utilization +
       board-power trace + bottom Hardware Summary Card; **Panel B** all-SM/CU
       concurrency and dominant-stage waterfall; **Panel C** representative
       physical core's full-life CTA/warp timeline with async depth bars and
       issue pins; **Panel D** deterministic micro-zoom linked across Panels
       A–C (omitted automatically when Panel C is already legible).
     - **Multi-GPU 5-panel top-down `(A)-(E)`**: prepends **Panel A** showing
       all GPUs on a shared timeline (cross-GPU stagger, skew ratio, fastest and
       slowest devices), followed by the representative GPU's hardware/clock/
       power (**Panel B**), all-SM waterfall (**Panel C**), representative SM
       warps (**Panel D**), and micro-zoom (**Panel E**).
   - Native protobuf Perfetto trace (`trace.perfetto-trace.gz`) covering all SMs
     up to a 5M-slice budget with role-annotated warp tracks
     (`CTA <cta> · W<w> (<role>)`), plus on-demand SM/CTA re-export from
     `records.bin`.
   - Read-only verifiable HMAC-SHA256 `seal.json` binding artifacts, source
     hashes, and (for runtime-injected runs) four independent canonical
     `runtime_manifests/<run>.<prefix>.<run_id>.<pid>.<uuid>.json` records with
     four distinct `run_id`s across Runs 2, 3, 4, and 6.

## Multi-Vendor Platform Generalization & PMU Sampling Controls

`backends/` pairs vendor-specific collectors with calibrated SKU JSON profiles:
- **NVIDIA (`backends/nvidia/`)**: generic SM80/SM89/SM90/SM100–103 profiles
  with dynamic SM-count discovery via `cuDeviceGetAttribute`, plus calibrated
  presets (`H20`, `B200`, `B300`, all defaulting to 200 kHz `nsys` sampling and
  NVML board-power capture up to 180,000 rows; generic fallback defaults to
  100 kHz). Supports both CUDA C++ AST and closed-source `.sass` NVBit runs.
- **AMD (`backends/amd/`)**: `MI308X` (`gfx942`, 80 CUs) with HIP C++ AST
  instrumentation, 11 kHz DCS (`wp_rocm_dcs.cpp`, checking Linux `CAP_PERFMON`
  and safely falling back to 6-PMC `rocprofv3` when unprivileged), and `hwmon`
  board-power capture up to 180,000 rows.
- **PPU (`backends/ppu/`)**: `ZW-M890P` (39 compute units) reusing the CUDA
  recorder with multi-domain timer calibration, `asight`/`asys` hardware
  counters, and `ppu-smi` board power.
- **Huawei Ascend (`backends/ascend/`)**: `910B1` (72 AI Cores) and `910B3`
  (60 AI Cores) with Ascend C (`.asc`) instrumentation, `msprof` hardware
  sampling (`PipeUtilization` on 910B1; BIU Perf 6 MHz with a 3 MHz retry and
  single-call capture on 910B3), and DCMI board power.

`WEAVEPROF_PLATFORM_FILE` loads a custom SKU JSON without modifying the package
(driver SM overrides do not replace an explicit `WEAVEPROF_PLATFORM_FILE`). On
NVIDIA multi-GPU runs, sampling auto-budgets across devices unless
`WEAVEPROF_HW_DEVICES=first` (default, samples only the primary GPU at full
single-GPU rate). A single retry at the platform's secondary frequency (e.g.,
20 kHz on NVIDIA) triggers only on retryable uncollected hardware reasons when
no prior hardware error occurred and the original rate strictly exceeds the
secondary rate. Users can explicitly tune sampling via `WEAVEPROF_HW_FREQ_HZ`
and `WEAVEPROF_HW_DEVICES=first|all`.
