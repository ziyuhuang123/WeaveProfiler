# WeaveProfiler Engineering Guide

WeaveProfiler (`weaveprof`) produces verified in-kernel timelines for GPU kernels. Given a kernel source directory and declarative `run.json` / `probe.json` inputs, the engine copies `source_dir` into an isolated working tree and executes a six-run protocol: original timed runs `1` and `5`, counting build run `2` (sizing warp segments), instrumented timed runs `3` and `4`, and recording/hardware-sampling run `6`. It then enforces five blocking scientific gates, decodes per-warp timelines, renders `overview.png`, writes a native Perfetto trace (`.perfetto-trace.gz`), and signs a tamper-evident `seal.json`.

## Architecture: Strict 5-Layer Dependency Map

Every component under `src/weaveprof/` belongs to exactly one layer. Dependencies allow no upward imports (with same-layer / same-package exceptions per the table below) and MUST use absolute `weaveprof.*` paths (relative imports are forbidden).

| Layer | Modules (`src/weaveprof/`) | Responsibility & Allowed Imports |
| --- | --- | --- |
| **L1 Access** | `integrations/{cli.py,mcp_server.py,install/}` | CLI, optional stdio MCP server, and AI-host registration. Allows same-layer L1 imports plus L2–L4. |
| **L2 Orchestration** | `engine/{pipeline.py,doctor.py}` | End-to-end profiling workflow (`profile`, `plan_inputs`, `export_trace`, `clean`) and read-only machine probe. Imports ONLY L3 and L4 (never L1 or L5). |
| **L3 Capabilities** | `engine/{inject.py,runner.py,capture.py,decode/,checks/,export/,seal.py,diagnose/}` | Independent single-purpose stages. Allows intra-package imports within its own capability plus L4; NEVER imports sibling L3 capabilities, L1, L2, or L5. |
| **L4 Descriptions** | `engine/{formats/,model.py,frontends/}`, `backends/` except runtimes, `integrations/hosts/` | Schemas, data models, language frontends, GPU/platform profiles, and host descriptors. Allows same-layer L4 imports plus L5. |
| **L5 In-Kernel** | `backends/runtimes/`, `runonce.py` | Device-side recorder templates and target-process runtime helper. Imports NOTHING from `weaveprof`. |

### Repository Layout

- `src/weaveprof/`: three directories for integrations, the fixed engine and hardware backends. The five layers govern imports across them.
- `tests/unit/`: offline unit tests runnable without GPUs (AST layering, frontends, checks, decoding, figures, Perfetto wire reader, sealing, CLI, MCP, docs, and skill integrity).
- `examples/quickstart-gemm/`: self-contained runnable example validated offline by `tests/unit/test_docs.py`.
- `pyproject.toml` / `uv.lock`: Python `>=3.10` dependency pins, optional `mcp` extra, `dev` group (`pytest`, `ruff`, `weaveprof[mcp]`), and `ruff` configuration (line-length 100; lint rules `E`, `F`, `I`, `B`, `UP`).

## Non-Negotiable Engineering Invariants

1. **AST-enforced layering & package hygiene** (`tests/unit/test_layering.py`):
   - Never import upward across layers and never use relative imports inside `src/weaveprof/`.
   - L3 capability modules MUST NEVER import sibling L3 capabilities (intra-package imports within one capability are allowed; only `pipeline.py` orchestrates across capabilities). L1 and L4 permit same-layer internal imports.
   - Never place loose files or undocumented folders directly under `src/weaveprof/`; `test_every_module_belongs_to_a_layer` checks the three package roots, the public run helper and component ownership.

2. **Hardware, vendor, and frontend isolation**:
   - `test_no_device_or_frontend_names_above_the_descriptions` scans the Python (`*.py`) source text of `L1–L3` plus `model.py` (excluding L5 In-Kernel and other L4 packages), case-insensitively with word boundaries on short tokens, forbidding vendor, GPU SKU, tool, and kernel-language names (`cuda`, `cupti`, `cuobjdump`, `nvidia`, `nvcc`, `nvdisasm`, `nsys`, `h20`, `b300`, `sm_90`, `hgmma`, `qgmma`, `tree-sitter`, `triton`, `cutedsl`, `rocm`, `rocprof`, `mi308`, `amd`, `hip`, `ptx`, `sass`, `ppu`, `asys`, `zw-m890p`, `t-head`, `ascend`, `msprof`, `bisheng`, `cann`, `npu-smi`, `davinci`, `910b`).
   - Keep all target-specific knowledge encapsulated behind L4 protocols (`backends/`, `frontends/`) and L5 (`backends/runtimes/`).

3. **In-kernel purity**:
   - `runonce.py` MUST use only the Python standard library and import nothing from `weaveprof` (sharing only the `records.bin` filename contract checked by `test_layering.py`).
   - In `backends/runtimes/`, the injected device-side header (`wp_recorder.cuh`) MUST stay pure C/CUDA with zero external dependencies and MUST NEVER alter target kernel signatures; `backends/runtimes/cuda/__init__.py` is a stdlib-only Python helper that assembles build constants and the header template while importing nothing from `weaveprof`.

4. **Clean responsibility boundary (first principle)**:
   - Anything varying by user or cluster—remote access/SSH, package installation, GPU allocation, job queueing/locking, and privilege policy—belongs outside the engine (configured via user-supplied `run.json` commands or `wrap`).
   - `weaveprof doctor` (`doctor.py`) MUST stay strictly read-only: emit objective machine facts as one compact JSON line, and NEVER invoke `sudo`, modify files, or prepare environments.
   - `weaveprof profile` MUST operate on an isolated copy of `source_dir` and NEVER edit user source files.

5. **Scientific gate & seal integrity**:
   - NEVER relax, bypass, or downgrade the five blocking checks (`output`, `records`, `overhead`, `structure`, `occupancy`) to force a passing result.
   - NEVER weaken `seal.json` or `weaveprof verify`, and NEVER write post-hoc files (such as `weaveprof trace`) inside a sealed artifact directory.

## Standard Development & Verification Workflow

Run lint and tests before every commit; all unit tests run offline without GPU hardware.

```bash
uv sync --locked                                            # sync pinned dev environment (pytest, ruff, mcp)
uv run ruff check src/ tests/ examples/                     # lint & import order (line-length 100)
uv run pytest                                               # full offline unit test suite
uv run pytest -q tests/unit/test_layering.py                # 5-layer AST & vendor-isolation gate
uv run pytest -q tests/unit/test_docs.py                    # dependency table, quickstart plan & doc hygiene
uv run pytest -q tests/unit/test_skill.py                   # bundled AI-host skill integrity
```

### Runtime Environment Variables

- `WEAVEPROF_HOME`: overrides the default `~/.weaveprof` engine directory (working runs, locks, and machine sealing key).
- `WEAVEPROF_PLATFORM_FILE`: loads a custom GPU platform JSON description directly instead of built-in detection.
- `WEAVEPROF_NSYS`: overrides the default collector executable name or path (bare names are resolved via `PATH`).
- `WEAVEPROF_HW_DEVICES`: `first` (default, samples the primary GPU) or `all` (samples every GPU of a multi-GPU call).
- `WEAVEPROF_HW_FREQ_HZ`: overrides hardware metric sampling frequency (Hz).
- `WEAVEPROF_MARK_TIMEOUT_S`: overrides the synchronization/mark handshake timeout during target runs (default `120`s, capped at `600`s).

### CLI Subcommands & Exit Code Contract

CLI subcommands (`weaveprof --version`):

- `profile <source_dir> <input_dir> --hardware <mode> [--out <dir>]`: full six-run profiling workflow.
- `plan <source_dir> <input_dir> [--diff]`: offline input validation and read-only AST probe planning.
- `inspect <source_dir> [--file <rel>] [--kernel <name>]`: offline `.sass` loop/branch skeleton and closed probe candidates.
- `doctor`: read-only machine capability probe (single compact JSON line).
- `verify <out_dir> <source_dir>`: verify `seal.json` against both produced artifacts and declared source hashes.
- `gate <out_dir> <source_dir> [--baseline <dir>] [--baseline-source <dir>] [--policy <file>] [--markdown <file>]`: CI correctness/performance gate verdict from sealed artifacts.
- `trace <out_dir> (--sm <list> | --cta <list>) [--gpu <n>] [--out <path>]`: post-hoc Perfetto trace export.
- `diagnose <out_dir> [--source <dir>] [--allow-unsealed] [--out <file>]`: deterministic read-only bottleneck guidance from a sealed artifact directory.
- `clean`, `mcp`, `install --agent <host>`: working-directory cleanup, optional stdio MCP server, and user-level host setup.

The optional stdio MCP server exposes only four tools (`profile`, `doctor`, `verify`, `export_trace`); `diagnose` is CLI-only.

| Exit Code | Constant (`formats/vocab.py`, `cli.py`) | Meaning |
| --- | --- | --- |
| `0` | `ExitCode.PASS` | Command succeeded (`verify` confirms both sealed artifacts and declared source hashes match). |
| `1` | `ExitCode.AGENT_CAN_FIX` | Actionable input, probe-placement, or overhead failure where every reported problem has `who="agent"`. |
| `2` | `ExitCode.STOP` | Environment, hardware, non-determinism, binary structure/occupancy, seal failure, or any `who="user"` problem. |
| `3` | `ExitCode.INTERNAL` | Unexpected internal exception inside the engine. |
| `64` | `USAGE_ERROR` | CLI argument parsing error (kept distinct from `ExitCode` 0–3). |

### Coding Conventions

- Keep pure data layout/validation separate from rendering and subprocess I/O so edge cases stay deterministically unit-testable.
- Prefer explicit `Problem` objects with `who="agent"` or `who="user"` and concrete `measured` payloads over silent fallbacks or guessed defaults.
- Run `uv run ruff check` and `tests/unit/test_layering.py` after every structural edit.
- Keep pull requests small and single-purpose: CI (`pr-hygiene`) enforces `<= 10` changed files, `<= 500` non-test changed lines, `<= 800` total changed lines (excluding lockfiles and binary assets), and a descriptive PR title/body (`large-pr-approved` label overrides size caps for maintainer-approved refactors).

### Probe Granularity & Diagnostic Quality Guidance

- **Per-tile stage granularity (`load` / `mma` / `store` / `sched` / key `wait`)**: place probes **inside** the tile or persistent work-item loop so each tile records discrete stages (~6-12 core hot-loop regions plus 1-3 repeating hot-loop `async` ops; see `src/weaveprof/integrations/install/skill/SKILL.md` and `src/weaveprof/integrations/install/skill/references/inputs.md`).
- **Avoid both outer-loop monolith shells and micro-fragmentation**:
  - NEVER wrap an entire persistent or tile loop from outside into a single full-warp monolith span with no inner probes (`weaveprof plan` warns on outer-loop shells and `Check.RECORDS` rejects full-warp outer-loop shells with `code == 1`, `who="agent"`). When inner K-loop probing exceeds the 10% overhead gate, move probes to the per-output-tile level inside the persistent tile loop rather than outside the tile loop.
  - Do NOT micro-fragment 1-line boilerplate: skip one-shot setup/init (`setup_init_*`, descriptor prefetch, startup waits) and trivial pointer/state updates (`tile_advance`, `state_update`, `release_lock`) that flood the legend without adding bottleneck insight.
  - Declare `async` (`issue` -> `wait`) **only for repeating hot-loop producer-consumer pipelines** (e.g., async tile loads or work-queue queries) so issue pins and in-flight depth illuminate steady-state execution — never one-shot allocation/teardown calls.
- **Adaptive fallback under the exit-code contract**: if measured instrumentation triggers `overhead` (`|overhead_pct| > 10`) or introduces register spills, inspect the reported `Problem` objects and honor `code == 2` stops; for agent-fixable (`code == 1`) cases, first split probes into focused multi-pass runs (e.g. load/wait pass vs compute/epilogue pass), or selectively coarsen only the highest-frequency inner probe to a repeating outer stage while documenting lost inner detail.

## Extension Guide & Subdirectory `AGENTS.md` Index

Read the matching subdirectory `AGENTS.md` before modifying any subsystem:

| Goal | Where to Edit | Subdirectory Guide |
| --- | --- | --- |
| Add a GPU SKU or hardware collector/disassembler backend | `src/weaveprof/backends/` | [`src/weaveprof/backends/AGENTS.md`](src/weaveprof/backends/AGENTS.md) |
| Add a kernel language frontend or adjust AST probe legality | `src/weaveprof/engine/frontends/` | [`src/weaveprof/engine/frontends/AGENTS.md`](src/weaveprof/engine/frontends/AGENTS.md) |
| Modify in-kernel recorder macros or binary record wire format | `src/weaveprof/backends/runtimes/` | [`src/weaveprof/backends/runtimes/AGENTS.md`](src/weaveprof/backends/runtimes/AGENTS.md) |
| Add or adjust a scientific gate, binary matcher, or spill flag | `src/weaveprof/engine/checks/` | [`src/weaveprof/engine/checks/AGENTS.md`](src/weaveprof/engine/checks/AGENTS.md) |
| Change `overview.png` panels, `summary.json` view metadata, or Perfetto export | `src/weaveprof/engine/export/` | [`src/weaveprof/engine/export/AGENTS.md`](src/weaveprof/engine/export/AGENTS.md) |
| Change the target-process runtime helper (`wp_runonce.c` / `runonce`) | `src/weaveprof/runonce.py` | [`src/weaveprof/backends/runtimes/RUNONCE.md`](src/weaveprof/backends/runtimes/RUNONCE.md) |
| Add an AI coding host or update the bundled skill | `src/weaveprof/integrations/hosts/`, `src/weaveprof/integrations/install/` | [`src/weaveprof/integrations/install/AGENTS.md`](src/weaveprof/integrations/install/AGENTS.md) |
