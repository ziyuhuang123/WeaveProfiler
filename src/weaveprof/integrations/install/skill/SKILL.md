---
name: weaveprof
description: Profile the inside of a GPU kernel — where each warp spends time, what waits on what, async pipeline depth, and hardware utilization — by AST-instrumenting a copy, validating against the original, and generating a timeline figure, summary, and Perfetto trace. Use when asked what a GPU kernel is doing internally, why it is slow, or where its time goes.
---

# WeaveProfiler (wp)

WeaveProfiler instruments a copy of your GPU kernel without editing the source,
validates the instrumented build against the original across five checks, and
produces a numeric summary (`summary.json`), a static timeline (`overview.png`),
an interactive Perfetto file (`trace.perfetto-trace.gz`), and a tamper-evident
seal (`seal.json`).

**Boundary of responsibility**: wp handles instrumentation, isolated execution,
decoding, validation, plotting, Perfetto export, and sealing. Everything that
varies by user or cluster — connecting to remote GPUs, installing packages,
picking GPUs, queueing or locking devices, and deciding whether to authorize
`sudo` — belongs to you and the user.

## 1. Setup and interface choice

- **Local GPU machine**: MCP (`profile`, `doctor`, `verify`, `export_trace`) is
  recommended, and the CLI works identically. If the tools are not registered:

  ```
  uv tool install "weaveprof[mcp] @ <the repository>"
  weaveprof install --agent <host>
  ```

  `--agent` accepts `claude-code`, `qwen`, `antigravity`, or `codex`. If your
  host does not load new MCP tools in an open session, ask the user to start a
  new session (or use the CLI directly).
- **Remote GPU machine**: install `weaveprof` on the GPU host (without `[mcp]`
  is enough) and drive the non-interactive CLI. See `references/remote.md`.

## 2. Inspect machine facts with `doctor`

Call `doctor` (or `weaveprof doctor`) first. It is read-only and never runs `sudo`.

- `device`: detected GPUs and matching `platform` (if `null`, check
  `WEAVEPROF_PLATFORM_FILE` in `references/inputs.md` or ask the user).
- `hardware`: `is_root`, collector, `off` / `trace` / `direct` / `sudo` status.
- `engine`: Python, libraries and `warnings` (including Python >= 3.14 library floors).
- `disk`: default run directory usage and free space.

Never select `sudo` without user confirmation. Root can use `direct`.
On PPU, check `hardware.metric_set.gpm` and `ppu-smi gpm -g` if Asight lacks counters.
Only when authorized with exclusive access, pause originally enabled streams using
`ppu-smi gpm -i <physical-ids> -s 0`. Restore those IDs with `-s 1` even on failure.

## 3. Read source and prepare three input files

Read the kernel source to identify logical regions and async issue/wait points.
If the user did not supply a launch command, adapt an existing test or
benchmark rather than inventing kernel arguments from scratch; stop and ask if
none exists or if only a C++ binary with no Python entry point exists.

Create an input directory **outside** the source tree containing:

| file | purpose |
|---|---|
| `run_once.py` | launches the kernel once via `weaveprof.runonce.run` |
| `run.json` | build commands, run command, optional `wrap`, `env`, `tolerance` |
| `probe.json` | kernel name, source SHA-256 hashes, `regions`, and/or `async` |

See `references/inputs.md` for schemas and placement rules. Do not run
`run_once.py` directly (`pitfalls.md` item 4); `profile` validates it during its
first uninstrumented pass. Before acquiring a GPU lock, run
`weaveprof plan <source dir> <input dir>` (add `--diff` for the unified diff)
for a ~1 s offline check of `probe.json`/`run.json` and AST probe sites; on
multi-GPU runs, hardware sampling defaults to the primary GPU at full rate
(`WEAVEPROF_HW_DEVICES=first`, set `all` to sample every GPU).

### Probe design requirements

- Identify the hot loop, active warp roles, and producer-consumer dependencies
  before choosing regions; declare `warp_roles` for warp-specialized kernels.
- Target **per-tile stage granularity** inside the tile/work-item loop (~6-12
  core regions): split `load` / prefetch, real waits (`"waiting": true` or
  `async`), `mma` / compute, `sched`, and `epilogue` / `store` (`references/inputs.md`).
- Avoid **both** extremes: never wrap an outer persistent/tile loop into one full-warp monolith
  (`records` rejects a shell with `code == 1` only when it has no inner probes, `epw <= 1.05`,
  `mean_ns >= 25000` (25 us), and spans >=65% of warp lifetime via `share >= 0.65`;
  `pitfalls.md` 13); declare `async` only for repeating hot-loop pipelines, never micro-fragment.
- Step back on perturbation: if `overhead` fails (`|overhead_pct| > 10` against both original runs
  and `|against_each_run_pct| > 10` against each; original's own runs within 5% drift) or spills
  appear, honor exit codes (`code == 2` stops; for `code == 1` split passes first, `pitfalls.md` 12,
  then coarsen hot probes).
- Preserve the requested workload and output contract: do not silently alter
  shape, input distribution, cache reuse, determinism, or omit validated
  outputs (disclose any required change explicitly).

## 4. Run `profile`

Call `profile` (MCP) or:

```
weaveprof profile <source dir> <input dir> --hardware <mode>
```

Never wrap the entire `profile` call in a GPU lock or scheduler command: put
device locking or queueing inside `run.json`'s `wrap` so only timed runs hold
the GPU while building and decoding stay outside.

## 5. Read `code` and review diagnostic quality

`code` is the sole execution/validation verdict (`pitfalls.md` item 5);
**`code == 0` confirms the checks passed, not that diagnostic coverage is
sufficient**:

| `code` | meaning | next step |
|---|---|---|
| `0` | passed all checks | complete diagnostic review below, then deliver artifacts |
| `1` | input/probe issue | read `feedback.json`, update input files, rerun |
| `2` | environment/kernel stop | read `feedback.json`, stop and report to the user |
| `3` | internal engine error | report the error to the user |
| `64` | invalid CLI arguments | fix command syntax |

### Post-run diagnostic quality review

Before stating a bottleneck conclusion after `code == 0`:
1. Inspect `overview.png` and `injected.diff`.
2. Check `summary.json`'s `diagnostic_quality` plus per-warp and per-CTA region
   counts and durations.
3. Identify `unobserved` roles and missing wait probes.
4. Compare `self_pct` (exclusive) against `total_pct` (inclusive) for nested
   phases.
5. Check spill byte deltas and instrumentation overhead (when overhead > 10%,
   split into focused passes rather than coarse shells; `pitfalls.md` item 12).
6. Confirm the representative CTA executed the intended active path (not an
   idle 2-CTA follower branch).
7. Report unresolved measurement limits honestly — never present unmeasured
   source-code speculation as an observed bottleneck.

## 6. Deliver artifacts and verify seals

- Summarize findings from `summary.json`, deliver `overview.png`, and report the
  machine (`host`) and path of large files (`trace.perfetto-trace.gz`,
  `records.bin`) rather than copying them around.
- Before reusing numbers from a prior run, call `verify` (or
  `weaveprof verify <artifact dir> <source dir>`). See `references/seal.md`.

## References

- `references/inputs.md` — `run_once.py`, `run.json`, `probe.json`, `--hardware`
- `references/remote.md` — running on a remote GPU host via CLI
- `references/pitfalls.md` — common CUDA profiling traps (read before first run)
- `references/seal.md` — `verify` semantics and sealing rules
- `references/trace.md` — Perfetto traces and `export_trace` / CLI `trace`
