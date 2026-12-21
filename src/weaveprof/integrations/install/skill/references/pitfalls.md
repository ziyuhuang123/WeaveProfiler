# Common profiling pitfalls

Read once before your first `profile` call.

## 1. A wait that shares a line with other statements

AST rules differ: a `region` needs whole statements in one braced block; an `issue`/`wait`
needs a statement start with nothing else after that statement on its ending line. Two traps:
- A 1-line `waiting: true` region over multiple statements on one line passes and silently
  bills non-wait work to waiting time.
- When rejected, `feedback.json` suggests the nearest enclosing range (often a whole loop);
  widening `waiting: true` to cover the loop passes every check while inflating waiting share.

Inspect `first_line`/`last_line` in `summary.json` and async `issue`/`wait` source lines. If a
wait shares a line with other work, ask the user before splitting (never widen `waiting: true`).

## 2. Never edit kernel source to make probes fit

Adding braces or splitting lines shifts line numbers and breaks SHA-256 hashes in `probe.json`.
On a hash mismatch, do not overwrite either copy — find which copy is stale and ask the user.

## 3. Line numbers are 1-based by newlines only

Count lines the same way `nl`, `grep -n`, and `sed -n` do (first line is 1).

## 4. Do not run `run_once.py` directly; put build setup in `run.json`

`weaveprof.runonce` is added to `PYTHONPATH` only inside wp-launched processes, so running
`run_once.py` directly fails. Call `profile` instead — its first pass runs the uninstrumented
build and surfaces script errors immediately. Put every toolchain activation step and compiler
flag in `run.json`'s `build` list rather than relying on interactive shell state.

## 5. Read `code` for the verdict, not `checks`

`summary.json` carries both `code` and `checks`: `checks` reports whether instrumentation
altered the kernel (output, records, overhead, structure, occupancy), while `code` is the
overall verdict (all five `checks` can pass while `code` is `2`, e.g., when hardware counters
are unavailable). Always check `code` first, and read `feedback.json` whenever `code != 0`.

## 6. External JIT cache directories bypass binary scanning

wp builds and captures under a private temporary `HOME` and scans it for compiled binaries
(cubin/fatbin). If external JIT cache vars (`DG_JIT_CACHE_DIR`, `TRITON_CACHE_DIR`,
`TORCH_EXTENSIONS_DIR`, `CUDA_CACHE_PATH`) are set, artifacts land outside that `HOME` and
trigger `0 compiled kernels`. Clear them or point them inside the working copy via `run.json`'s
`env` (or set `run.json`'s `binary`).

## 7. `wrap` wrappers that close inherited file descriptors

Some job launchers or device locks used in `wrap` close inherited extra file
descriptors, breaking multi-process libraries that rely on parent-child FDs. If
IPC or handle errors appear only under `wrap`, preserve FDs via a wrapper flag
or initialize process groups inside `run` instead.

## 8. Overhead triage: look at `per_cta` alongside `loops`

When `overhead` fails, `feedback.json`'s `declarations` reports `loops`, `slot`,
and `per_cta` together. A probe outside loops inside a helper called on every
tile or stage can show `loops: 0` with a high `per_cta` count — inspect
high-`per_cta` and `slot`-bearing declarations first.

## 9. Runtime JIT kernels need build-time headers on disk and runtime toolchain in `env`

For runtime JIT projects, ensure `run.json`'s `build` keeps every JIT header
tree (`cutlass/`, `cute/`, etc.) in the working copy or at an explicit path, and
pass JIT compiler/toolchain env vars in `run.json`'s `env` (or `run`) rather than
only during `build`, because compilation happens inside the profiled process.

## 10. Persistent kernels: read `self_pct` for nested work, not `total_pct ≈ 100%`

In persistent kernels, an outer role loop typically spans the entire kernel
lifetime, so `total_pct ≈ 100%` reflects warp lifetime coverage rather than
useful compute. Place nested sub-regions inside the loop and read `self_pct`
alongside concrete wait and compute phase shares.

## 11. 2-CTA Clusters and inline PTX barriers without `"memory"` clobber

In 2-CTA Cluster kernels, probes inside an `is_leader_cta` branch do not run on
follower CTAs and measure the leader's perspective — do not treat absent follower
records as a failure, and interpret durations with cluster semantics. Even with
`waiting: true`, if user inline PTX (`barrier.sync` / `BAR.SYNC.DEFER_BLOCKING`)
omits `"memory"`, the assembler can reorder clock reads across the barrier and
show tiny nanosecond waits; verify the inline-asm constraints in source.

## 12. Multi-pass overhead strategy when probes exceed 10%

When overhead exceeds 10%, do not fall back to coarse outer shells. Split probes into focused
independent passes with identical inputs, shapes, and build flags so each clears all five
gates: **Pass A** (role lifetimes, macro loop & CTA handoff), **Pass B** (compute & inner wait
barriers), **Pass C** (memory/TMA loads & gather waits), **Pass D** (epilogue, softmax, or
reduction barriers). Compare statistics across passes; never fabricate a single-run
micro-order across separate passes.

## 13. Anti-shell, anti-speculation, and real-kernel build notes

- **No outer-loop monolith shells or empty branches**: probe **inside** the
  tile/persistent loop (`records` rejects full-warp outer-loop shells with
  `code == 1`, `who: "agent"`, and `plan` warns offline); if inner K-loop probes
  exceed 10% overhead, probe per output tile inside the tile loop. Wrapping an
  `if`/loop skipped by inactive warps also dilutes timing.
- **No speculation**: separate measured durations from source hypotheses and
  state uninstrumented boundaries explicitly.
- **Build & parsing**: keep JIT headers on disk with runtime toolchain vars in
  `env` (item 9); add `--expt-relaxed-constexpr` when required; reset reverse-
  pass/atomic semaphores deterministically inside `call`; anonymous-namespace
  kernels and `.template` / `->template` call chains work without source edits.

## 14. Do not place both a `region` and `async.wait` on the same source line

Double-marking a wait line with both a `region` and `async` `wait` duplicates
records and overhead — pick either `async` `wait` or `waiting: true`, not both.

## 15. CUDA 13.x / PyTorch extension and pure-C++ example builds

- **Blackwell PyTorch `cpp_extension`**: if CUDA 13.x fails with
  `Unknown CUDA arch (10.0f)` or a family-suffix mismatch, set
  `TORCH_CUDA_ARCH_LIST=10.0` explicitly and pass `-arch=sm_100` to emit native
  SASS (not PTX-only code).
- **Pure-C++ executables without Python bindings**: compile a thin shared-library
  wrapper in `run.json`'s `build`, call it via `ctypes` in `run_once.py`, and
  pass output buffers zero-copy via `__cuda_array_interface__` to
  `wp.run(..., outputs=...)` (see `examples/quickstart-gemm/`).
