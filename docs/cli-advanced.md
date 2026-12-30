# WeaveProfiler CLI & Advanced Reference

> Looking for the fastest way to get started? Give your AI coding agent a single
> prompt — see [README.md](../README.md) (中文) or [README_EN.md](../README_EN.md) (English).
> This guide covers manual installation, all 10 CLI commands, the three input files,
> exit codes, environment variables, and local developer testing.

## 1. Manual Installation

WeaveProfiler supports **Python 3.10–3.14** on Linux across:
- **NVIDIA GPUs** (`H20`, `B200`, `B300`, and generic SM80–SM103): CUDA toolchain (`nvcc`, `cuobjdump`), optional Nsight Systems (`nsys`) + NVML board power, and optional NVBit (`WEAVEPROF_NVBIT_DIR`) for closed-source `.sass` runtime profiling.
- **AMD GPUs** (`MI308X` / `gfx942`): ROCm toolchain (`hipcc`, `llvm-objdump`), optional `rocprofv3` / DCS (`CAP_PERFMON` or `CAP_SYS_ADMIN` auto-detected with safe PMC fallback) + `hwmon` board power.
- **PPU GPUs** (`ZW-M890P`): CUDA-compatible toolchain, optional `asight`/`asys` hardware counters + `ppu-smi` board power.

```bash
# Recommended: install CLI + MCP server via uv
uv tool install "weaveprof[mcp] @ git+https://github.com/ziyuhuang123/WeaveProfiler.git"

# CLI and profiling engine only (e.g., on headless GPU nodes without MCP)
pip install "git+https://github.com/ziyuhuang123/WeaveProfiler.git"

# Or from a local checkout
uv tool install "weaveprof[mcp] @ ."
pip install .
```

### Register with an AI Coding Agent (Optional)

```bash
weaveprof install --agent claude-code   # claude-code | codex | antigravity | qwen
```

`install` operates strictly at user level: it copies the bundled skill, registers
the MCP server by absolute executable path when a local GPU is present (without
editing shell startup files or `PATH`; `--agent codex` prints manual TOML
configuration instructions), and initializes the sealing key under
`~/.weaveprof/seal.key` (`0600`, printing an explicit diagnostic if key creation
fails). System-wide installation (`--system`) is not supported.

On remote GPU machines (SSH, containers, Slurm, Kubernetes), install `weaveprof`
on the GPU host and invoke the non-interactive CLI directly; put any device lock
or job wrapper inside `run.json`'s `wrap` field.

## 2. Single-GPU Walkthrough (`examples/quickstart-gemm/`)

The repository includes a self-contained single-GPU CUDA GEMM example in
[examples/quickstart-gemm/](../examples/quickstart-gemm/README.md) (no PyTorch
required; compiles with `nvcc -arch=native`):

```bash
# 1. Inspect GPUs, hardware counter readiness, and build tools (never calls sudo)
weaveprof doctor

# 2. 1-second offline preflight check of probe.json, run.json, and AST probe sites
weaveprof plan examples/quickstart-gemm/src examples/quickstart-gemm/input --diff

# 3. Profile (software warp timeline only — works without elevated privileges)
weaveprof profile examples/quickstart-gemm/src examples/quickstart-gemm/input --hardware off

# 3b. With hardware utilization curves when doctor reports hardware.direct.available == true
#     (or inside a root container; use --hardware sudo only when explicitly authorized)
weaveprof profile examples/quickstart-gemm/src examples/quickstart-gemm/input --hardware direct

# 4. Read the final JSON line for <out>, then verify the tamper-evident seal
weaveprof verify <out> examples/quickstart-gemm/src

# 5. Optional: re-export a Perfetto trace for specific SMs or CTAs (outside <out>)
weaveprof trace <out> --sm 0,1 --gpu 0 --out ./sm01.perfetto-trace.gz
```

> With `--hardware sudo` under a non-root user, WeaveProfiler elevates only the
> collector (`sudo -n nsys profile --run-as=<user> ...`) while keeping the target
> program unprivileged. `doctor` never calls `sudo` and never modifies repository
> or artifact files (querying `nsys profile --gpu-metrics-set=help` only sets an
> isolated temporary `TMPDIR` for the subprocess while inheriting the current
> working directory). If all five quality gates pass during `profile` but
> writing `seal.json` fails, `profile` still exits with `code=0` and marks the
> result `not sealed` — run `weaveprof verify` afterward to confirm seal state.

### PPU GPM

If Asight returns no counters or reports `PCM is in use`, check
`hardware.metric_set.gpm` in `weaveprof doctor`. Each entry in `devices` has a
physical `index`, `stream` and `sample` (unknown flags are `null`). A successful
Asight device listing or metric-list check does not reserve the counters.
An enabled GPM stream can compete for them even as root. These flags cannot
identify the owner. WeaveProfiler only reads them, never changes them.

```bash
smi=$(command -v ppu-smi || echo /usr/local/PPU_SDK/ppu-smi/bin/ppu-smi)
"$smi" gpm -g
"$smi" gpm --get-sample-state
```

The unscoped command `ppu-smi gpm -s 0` can affect every card on the host.
Only pause monitoring with explicit authorization and exclusive access to
the selected physical IDs. Keep the reservation through restoration. Record
both states first. Leave disabled or unknown streams alone. Do not use
process-local ordinals after device remapping.

This Bash example checks a single, initially enabled stream. Replace the ID
and set `source_dir`, `input_dir`, and `out_dir` for a run already assigned to
that physical card. Use site-approved privileges for state changes if required.

```bash
(
  set -euo pipefail
  id=2
  : "${source_dir:?}" "${input_dir:?}" "${out_dir:?}"
  state() { "$smi" gpm -i "$id" -g | grep -Fx "PPU $id GPM stream state: $1."; }
  state Enabled
  restore() {
    "$smi" gpm -i "$id" -s 1 && state Enabled || {
      echo "Check GPM restoration on PPU $id" >&2
      exit 1
    }
    "$smi" gpm -i "$id" --get-sample-state
  }
  trap restore EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  "$smi" gpm -i "$id" -s 0
  state Disabled
  "$smi" gpm -i "$id" --get-sample-state
  weaveprof profile "$source_dir" "$input_dir" --hardware direct --out "$out_dir"
)
```

Compare both flags to their initial values before releasing the device.
After a forced termination, verify restoration manually. If counters are
still unavailable, check for competing collectors with the operator.
`--hardware off` explicitly requests a software-only timeline.

## 3. Complete CLI Reference (10 Commands)

| Command | Description |
|---|---|
| `weaveprof profile <source_dir> <input_dir> --hardware off\|direct\|sudo [--out <dir>]` | Run full isolated profiling pipeline; last stdout line is compact JSON |
| `weaveprof plan <source_dir> <input_dir> [--diff]` | Read-only ~1 s offline check of `probe.json` (and `run.json` when present) plus AST/CFG probe sites; `--diff` writes only inside an isolated temporary directory strictly outside `<source_dir>` and `<input_dir>` |
| `weaveprof inspect <source_dir> [--file <rel>] [--kernel <name>]` | Extract an offline `.sass` loop/branch skeleton and CFG-safe closed probe candidates with risk tags before writing `probe.json` |
| `weaveprof gate <out_dir> <source_dir> [--baseline <dir>] [--policy <file>] [--markdown <file>]` | Validate tamper-evident seals, check cross-revision probe correspondence and throttle state, and emit a structured regression verdict (`pass` / `block` / `retest` / `inconclusive`) |
| `weaveprof doctor` | Print single-line JSON of detected GPUs, `compute_units`, `metric_set`, tools, and disk space (zero `sudo`, never edits repo/artifact files) |
| `weaveprof verify <out_dir> <source_dir>` | Read-only check that an artifact directory and its sources still match `seal.json` |
| `weaveprof trace <out_dir> (--sm <list> \| --cta <list>) [--gpu 0] [--out <file>]` | Re-export a Perfetto trace from `records.bin` for specific SMs or CTAs (must write outside `<out_dir>`) |
| `weaveprof clean` | Empty the default run directory (`~/.weaveprof/runs`, or `$WEAVEPROF_HOME/runs`) |
| `weaveprof install --agent claude-code\|codex\|antigravity\|qwen` | Register user-level skill, MCP server (when local GPU present), and sealing key |
| `weaveprof mcp` | Start the stdio MCP server (`profile`, `doctor`, `verify`, `export_trace`; requires `[mcp]`) |

### Exit Codes

| Code | Meaning | Typical Next Step |
|---|---|---|
| `0` | Passed all validation checks | Read `summary.json`, open `overview.png`, share artifact paths (if sealing failed, output notes `not sealed`; run `verify`) |
| `1` | Fixable input or probe declaration issue | Read `feedback.json` (or `plan` stdout JSON), update input files, rerun |
| `2` | Environment, permission, or baseline kernel issue | Read `feedback.json` / stderr, stop and resolve with the user |
| `3` | Internal engine error | Check stderr traceback (uncaught CLI exception) or the final stdout JSON `error` field and any written `feedback.json` (`pipeline` failure) |
| `64` | Invalid CLI arguments | Fix command-line syntax |

## 4. The Three Input Files

Place the input directory **outside** `<source_dir>` (WeaveProfiler refuses an
input directory located inside the source tree):

```text
<input_dir>/
  run_once.py   Default entry script calling weaveprof.runonce.run(call, outputs) (overridable via run.json's `run`)
  run.json      Build commands, run argv, optional wrap, env, tolerance, timeout_s, binary
  probe.json    Kernel name, source SHA-256 hashes, regions, async ops, optional warp_roles
```

- **`run_once.py`** *(default entry script; replaceable via `run.json`'s `run`)*:
  Call `wp.run(lambda: launch(...), outputs={"C": out})` once.
  `call` must be repeatable, perform launch only (no sync or device switch), and
  never launch the target kernel before `wp.run`.
- **`run.json`**: Put toolchain activation and compile flags in `build`, GPU locks
  or job wrappers in `wrap` (so compilation and decoding stay outside the lock),
  and extra variables in `env`.
- **`probe.json`**: Declare exact SHA-256 hashes of every referenced source file,
  plus `regions` (1-based whole-statement line spans in one braced block, optional
  `role` and `waiting`) and/or `async` issue/wait points. See [docs/ui.md](ui.md)
  for full schemas and placement rules.

### Pre-Building the `wp_runonce` Helper Outside a GPU Lock

Before entering a time-limited GPU allocation, you can verify the C compiler and
CUDA headers offline using a Python interpreter that can import `weaveprof` and
passing a **fresh empty directory** (an existing built library in that directory
short-circuits compilation):

```bash
python -c "from pathlib import Path; from weaveprof import runonce; print(runonce.build(Path('/tmp/wp-lib')))"
```

> This command only pre-checks compiler/header availability; `profile` does not
> reuse `/tmp/wp-lib` and always builds into its own isolated working `lib`
> directory per run.

## 5. Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `WEAVEPROF_HW_DEVICES` | `first` | Multi-GPU hardware counter scope: `first` samples only the primary GPU at full single-GPU rate (secondary GPUs are marked `skipped_first: true` when the primary GPU matches hardware metrics); `all` samples every visible GPU with device-budgeted frequency |
| `WEAVEPROF_HW_FREQ_HZ` | Platform preset (e.g., 200 kHz / 100 kHz) | Override hardware PMU sampling frequency in Hz. A single retry at the platform's secondary frequency (built-in preset `20 kHz`) triggers only when hardware sampling is enabled, no prior hardware error occurred, a GPU reports a retryable uncollected reason, and the original frequency is known and strictly above a positive secondary frequency |
| `WEAVEPROF_HOME` | `~/.weaveprof` | Relocate locks, `runs/`, `seal.key`, and `drawing-cache/` (respects an already-set `MPLCONFIGDIR`; useful when `$HOME` has tight inode quotas or multiple single-GPU jobs run concurrently on one host) |
| `WEAVEPROF_PLATFORM_FILE` | Built-in detection | Load a custom GPU platform description JSON (calibrated counter scaling and sampling rates) without modifying the package. Dynamic SM-count queries via CUDA driver attributes apply to built-in/generic matches and do **not** override an explicit `WEAVEPROF_PLATFORM_FILE` |
| `WEAVEPROF_NSYS` | `PATH` lookup | Override the Nsight Systems (`nsys`) collector executable path |
| `WEAVEPROF_NVBIT_DIR` | Unset (offline `.sass` plan only) | Path to an unpacked NVIDIA NVBit SDK directory (containing `core/`); enables closed-source `.sass` runtime instrumentation, decoupled Run-6 hardware capture, and 4-run independent sealing |
| `WEAVEPROF_MARK_TIMEOUT_S` | `120` (max `600`) | Override the multi-process synchronization/mark handshake timeout during target runs |

## 6. Local Development & Testing

All unit tests run offline without a GPU:

```bash
uv sync --locked
uv run ruff check src/ tests/ examples/
uv run pytest
```

Further references:
- [docs/ui.md](ui.md) — Input/output schemas, `summary.json`, `feedback.json`, `seal.json`, and dependency boundaries
- [docs/architecture.md](architecture.md) — Five-layer architecture, in-kernel recorder design, and platform generalization
- [examples/quickstart-gemm/README.md](../examples/quickstart-gemm/README.md) — Bundled single-GPU CUDA GEMM example
