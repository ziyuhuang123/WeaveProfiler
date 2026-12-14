# WeaveProfiler

[中文](README.md)

**An in-kernel GPU timeline profiler built for AI coding agents and CUDA engineers** — zero kernel signature edits, low-overhead (~2–5%) single-register AST instrumentation, five scientific validation gates, high-frequency hardware curves, publication-grade 4-panel `overview.png`, `summary.json`, full-SM Perfetto traces, and tamper-evident `seal.json`.

## Highlights

- **Non-invasive AST instrumentation**: Copies the kernel source tree and instruments the copy via `tree-sitter-cpp` (no preprocessor or build-flag capture needed). Uses a fixed-address virtual buffer and a single-register cursor without changing kernel signatures or adding warp-wide synchronizations.
- **Five scientific validation gates + register spill flagging**: A 3-build, 6-run pipeline verifies **output equivalence**, **record completeness**, **instrumentation overhead**, **main instruction structure**, and **SM occupancy**, while surfacing register spill flags.
- **Publication-grade 4-panel `overview.png` (200 DPI) & multi-resolution artifacts**:
  - **Panel A (Hardware Curves)**: High-frequency hardware utilization curves (compute, memory bandwidth, SM active, multi-GPU links) with an external top legend, `y=100` reference line, kernel-end marker, magenta zoom link band, and a 2-row **Hardware Summary Card** (`peak` / `mean`) below;
  - **Panel B (All-SM Phase Waterfall)**: Vectorized RGB raster showing color-coded phases across all SMs, sub-pixel short-wait suppression so brief waits never drown out compute, idle SMs left blank, and a magenta zoom link band;
  - **Panel C (Representative SM/CTA Full-Duration Warp View)**: `W00 · role` warp labels (driven by `probe.json`'s `warp_roles` / `regions[].role`), async in-flight depth bars, adaptive-LOD green `▼` issue needles, per-warp summary column, and a magenta dashed zoom selection box;
  - **Panel D (Deterministic 32-iter Local Zoom Window)**: Zoomed steady-state/peak 32-iteration window (or high-wait/p50 CTA view) with integer depth numbers, dense `▼` issue markers, and in-window stats linked to Panels A–C; automatically omitted when sparse kernels are already clearly resolved;
  - **`summary.json`, `trace.perfetto-trace.gz`, & `seal.json`**: Structured per-phase latency and async `in_flight` metrics; native protobuf Perfetto trace covering all SMs within a 5M-slice budget (tracks named `CTA <n> · W00 (role)`, open locally at `ui.perfetto.dev`, re-exportable by SM/CTA via `weaveprof trace` or MCP `export_trace`); read-only verifiable HMAC-SHA256 `seal.json`.
- **Broad NVIDIA GPU support & PMU sampling controls**:
  - Generic architecture profiles for SM80 (Ampere), SM89 (Ada), SM90 (Hopper), and SM100–103 (Blackwell) with runtime SM-count detection, plus calibrated presets (`H20`, `B200`, `B300`);
  - High-frequency single-GPU defaults (e.g., 200 kHz on H20, 100 kHz on B200/B300), automatic multi-GPU frequency budgeting across devices, and a single automatic 20 kHz fallback if any GPU records zero samples;
  - Environment overrides: `WEAVEPROF_HW_FREQ_HZ` (explicit PMU sampling frequency in Hz), `WEAVEPROF_HW_DEVICES=first|all` (default `first` samples the primary GPU at full rate; set `all` to sample every GPU with budgeted frequency), `WEAVEPROF_HOME` (relocate `~/.weaveprof` locks, runs, and caches), `WEAVEPROF_PLATFORM_FILE` (custom SKU JSON), and `WEAVEPROF_NSYS` (custom collector binary path).
- **Clean responsibility boundary**: Supports Python 3.10–3.14; `doctor` makes zero `sudo` calls, imposes no `.dist-info` startup refusal, and installs no host interceptor hooks. Remote access, package installs, GPU selection, queueing, and privilege policy stay with the user and their agent.

## 5-Minute Single-GPU Quickstart (No `sudo` Required)

The repository includes a self-contained single-GPU CUDA GEMM example in [`examples/quickstart-gemm/`](examples/quickstart-gemm/) requiring only `nvcc` and Python (no PyTorch dependency; compiles with `nvcc -arch=native` to match the host GPU; if installed via `pip`, clone the repository first to access `examples/`):

### 1. Install

```bash
# Option A: uv (recommended; include [mcp] for local MCP server support)
uv tool install "weaveprof[mcp] @ ."

# Option B: standard pip (CLI / profiling engine only on GPU nodes)
pip install .
```

### 2. Inspect machine facts (zero `sudo`)

```bash
weaveprof doctor
```

Prints one compact JSON line reporting detected GPUs, `hardware.is_root`, `off`/`direct`/`sudo` readiness, build tools, and installed core packages.

### 3. Profile the bundled CUDA GEMM example (no `sudo`)

```bash
# Software warp timeline only (works out of the box on any GPU with nvcc)
weaveprof profile examples/quickstart-gemm/src examples/quickstart-gemm/input --hardware off

# If doctor reports hardware.direct.available == true (or inside a root container):
weaveprof profile examples/quickstart-gemm/src examples/quickstart-gemm/input --hardware direct
```

> To collect hardware counters with `sudo` as a non-root user, explicitly pass `--hardware sudo`. WeaveProfiler elevates only the collector (`sudo -n nsys profile --run-as=<user> ...`) while keeping the profiled process unprivileged.

### 4. Inspect artifacts and verify the seal

The final stdout line is compact JSON (`code`, `out`, `files`):
- When `code == 0`, open `<out>/overview.png` for the publication-grade 4-panel timeline and inspect `<out>/summary.json` for per-phase metrics.
- Open `<out>/trace.perfetto-trace.gz` in [ui.perfetto.dev](https://ui.perfetto.dev) (parsed locally in your browser; nothing is uploaded).
- Verify artifact integrity anytime:

```bash
weaveprof verify <out> examples/quickstart-gemm/src
```

## AI Agent Integration (MCP + Skill)

Supports **Claude Code, Codex, Antigravity, and Qwen Code**:

```bash
weaveprof install --agent claude-code   # claude-code | codex | antigravity | qwen
```

`install` registers the user-level skill, registers the MCP server by absolute path when a GPU is present locally (never touching shell rc files or `PATH`), and initializes the sealing key. The MCP server exposes `profile`, `doctor`, `verify`, and `export_trace`.

For remote GPUs (SSH, Docker, Slurm, Kubernetes), install `weaveprof` on the GPU machine and drive the non-interactive CLI; place any device lock or job wrapper in `run.json`'s `wrap` field.

## CLI Reference

| Command | Purpose |
|---|---|
| `weaveprof profile <source_dir> <input_dir> --hardware off\|direct\|sudo [--out <dir>]` | Profile a kernel; last stdout line is compact JSON |
| `weaveprof plan <source_dir> <input_dir> [--diff]` | 1 s offline check of `probe.json`/`run.json` and AST probe sites (no GPU) |
| `weaveprof doctor` | Report objective machine facts (single JSON line, zero `sudo`) |
| `weaveprof verify <out_dir> <source_dir>` | Verify artifact directory and source files against `seal.json` |
| `weaveprof trace <out_dir> (--sm 3,17 \| --cta 0,4) [--gpu 0] [--out <file>]` | Re-export a Perfetto trace from `records.bin` for specific SMs or CTAs |
| `weaveprof clean` | Empty the default `~/.weaveprof/runs` directory |
| `weaveprof install --agent claude-code\|codex\|antigravity\|qwen` | Register user-level skill and MCP server |
| `weaveprof mcp` | Start the stdio MCP server (requires `weaveprof[mcp]`) |

## Development & Documentation

```bash
uv sync            # install runtime and dev dependencies
uv run ruff check  # lint
uv run pytest      # run unit tests (no GPU required)
```

- [docs/ui.md](docs/ui.md): Input/output schemas, CLI/MCP contract, and dependencies (Chinese)
- [docs/architecture.md](docs/architecture.md): Five-layer architecture, in-kernel recorder, and GPU platform model
- [examples/quickstart-gemm/README.md](examples/quickstart-gemm/README.md): Single-GPU CUDA GEMM quickstart walkthrough

## License

[Apache License 2.0](LICENSE)
