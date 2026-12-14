# Common profiling pitfalls

Read once before your first `profile` call.

## 1. A wait that shares a line with other statements

Region probes and async issue/wait probes enforce different AST rules:
- A `region` requires whole statements inside one braced block.
- An `issue` or `wait` requires a statement start with nothing else after that
  statement on its ending line.

Watch out for two traps when a wait shares a line with other code:
- A 1-line `waiting: true` region covering multiple statements on the same line
  is accepted and silently bills non-wait work to waiting time.
- When a `waiting: true` region is rejected, `feedback.json` suggests the
  nearest legal enclosing range (often an entire loop). Widening a `waiting`
  region to cover the whole loop passes every check while inflating the waiting
  share.

Always inspect `first_line` and `last_line` echoed in `summary.json`, and check
the source lines of async `issue`/`wait` points. If a wait shares a line with
other work, ask the user before splitting the source line (do not silently
widen `waiting: true`).

## 2. Never edit kernel source to make probes fit

Inserting braces or splitting lines shifts downstream line numbers and breaks
source hashes. `probe.json` records every declared file's SHA-256 hash; if wp
reports a hash mismatch, do not blindly overwrite either the hash or the source
— determine which copy is stale and resolve it with the user.

## 3. Line numbers are 1-based by newlines only

Count lines the same way `nl`, `grep -n`, and `sed -n` do (first line is 1).

## 4. Do not run `run_once.py` directly; put build setup in `run.json`

`weaveprof.runonce` is injected on `PYTHONPATH` only inside processes launched
by wp, so running `run_once.py` directly fails. Call `profile` instead — its
first pass runs the uninstrumented build and surfaces script errors immediately.

Likewise, wp starts build commands in a controlled environment. Put every
required toolchain activation step and compiler flag inside `run.json`'s `build`
list rather than relying on interactive shell state.

## 5. Read `code` for the verdict, not `checks`

`summary.json` carries both `code` and `checks`, and they answer different
questions:
- `checks` reports whether instrumentation altered the kernel (output, records,
  overhead, structure, occupancy).
- `code` is the overall verdict. All five `checks` can say `pass` while `code`
  is `2` (for example, when requested hardware counters could not be collected).

Always check `code` first, and read `feedback.json` whenever `code != 0`.

## 6. External JIT cache directories bypass binary scanning

wp runs builds and captures under a private temporary `HOME` and scans it for
compiled binaries (cubin/fatbin). If external JIT cache variables (such as
`DG_JIT_CACHE_DIR`, `TRITON_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, or
`CUDA_CACHE_PATH`) are set in the environment, compiled artifacts land outside
that isolated `HOME` and trigger `0 compiled kernels`. Clear them or point them
inside the working copy via `run.json`'s `env` (or set `run.json`'s `binary`).

## 7. `wrap` wrappers that close inherited file descriptors

Some job launchers or device locks used in `wrap` close inherited extra file
descriptors, which can break multi-process communication libraries that rely on
parent-child FDs. If IPC or handle errors appear only under `wrap`, check
whether the wrapper has a flag to preserve FDs or initialize process groups
inside `run` instead.

## 8. Overhead triage: look at `per_cta` alongside `loops`

When the `overhead` check fails, `feedback.json`'s `declarations` reports
`loops`, `slot`, and `per_cta` together. A probe placed outside loops inside a
helper called on every tile or stage can show `loops: 0` while still incurring
a high `per_cta` count — inspect high-`per_cta` and `slot`-bearing declarations
first.

## 9. Runtime JIT kernels need build-time headers on disk and runtime toolchain in `env`

For runtime JIT projects, make sure `run.json`'s `build` keeps every header tree
needed by the JIT compiler (such as `cutlass/`, `cute/`, or other third-party
header directories) present in the working copy or at an explicit path. Pass any
JIT compiler or toolchain environment variables in `run.json`'s `env` (or `run`)
rather than only during `build`, because compilation happens inside the profiled
process.

## 10. Persistent kernels: read `self_pct` for nested work, not `total_pct ≈ 100%`

In persistent kernels, an outer role loop typically spans the entire kernel
lifetime, so `total_pct ≈ 100%` reflects warp lifetime coverage rather than
useful compute. Place nested sub-regions inside the loop and read `self_pct`
alongside concrete wait and compute phase shares.

## 11. 2-CTA Clusters and inline PTX barriers without `"memory"` clobber

In 2-CTA Cluster kernels, probes inside an `is_leader_cta` branch do not execute
on follower CTAs and measure the leader's perspective — do not treat absent
follower records as a failure, and interpret leader durations with cluster
semantics. Separately, even with `waiting: true`, if user inline PTX
(`barrier.sync` / `BAR.SYNC.DEFER_BLOCKING`) omits a `"memory"` clobber, the
backend assembler can reorder clock reads across the barrier and report
implausibly short nanosecond waits; verify the inline-asm constraints in source.
