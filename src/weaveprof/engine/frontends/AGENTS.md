# Frontends (`src/weaveprof/engine/frontends/`)

L4 Description package translating declarative `probe.json` locations into a deterministic `InjectionPlan` and instrumented source bytes.

- `base.py`: `Frontend` protocol and exchange types (`ProbeSite`, `ScopeSite`, `InjectionPlan`, `RecorderConstants`, `SiteKind`, `Mark`).
- `__init__.py`: `FRONTENDS` registry, `get()`, and `for_sources()` suffix dispatch.
- `cuda_cpp/`: `CudaCpp` implementation split across `tree.py`, `local.py`, `scope.py`, and `instrument.py`.

## Preprocessor-Free AST Parsing (`cuda_cpp/tree.py`)

- Parse raw source files directly with `tree-sitter` (`tree-sitter-cpp`); never require build-flag capture or preprocessor expansion.
- **Prefix handling**: matched standalone macro lines (`_MACRO_LINE`, e.g., `_Pragma(...)` or uppercase macros without semicolons) are space-filled in `Source.data` to keep byte offsets identical while collecting callee names from their macro arguments into `Source.hidden_calls`. Plain `#pragma` lines (`_PRAGMA_LINE`) stay unmodified in `Source.data` and are marked in `Source.prefixes` alongside semicolon-less call prefix lines (`_call_lines`).
- Emit every instrumented file and echoed source line from `Source.raw` (never `Source.data`), preserving UTF-8 BOM and LF/CRLF endings.
- Lift before-statement insertions above prefix lines via `Source.lifted()`, and paste the recorder header below `#pragma once` or an opening include guard (`instrument._top()`).
- **Symlink safety (`CudaCpp.write`)**: re-resolve every touched path against `copy_dir.resolve()` and raise `Rejected` if any symlink or ancestor escapes `copy_dir`.

## Statement & Block Legality Rules (`cuda_cpp/local.py`)

Never silently repair an illegal probe location; raise `Rejected` with `Action.MOVE` (and a nearest legal widened range via `_widened()` when possible).

- **Regions**: must span consecutive whole statements inside one block (`compound_statement`, `case_statement`, or `#if`/`#ifdef`/`#else`/`#elif` block), must not end on a prefix line, and must not sit inside a macro definition.
- **Async points (`issue`, `wait`)**: must name a single statement starting on that line with nothing except a trailing comment on its final line; labels and preprocessor directives are forbidden.
- **Control-flow integrity**: reject jumps into a spot (`case` labels, external `goto`), early exits out of a region or wait (`return`, `co_return`, unenclosed `break`/`continue`, external `goto`), and cross-overlapping regions (`a < c <= b < d`; strict nesting is allowed).
- **Closure & parse integrity**: probes inside a lambda require `[&]` default reference capture (value-capturing lambdas and local-class member functions cannot access the enclosing scope object). Reject `ERROR` nodes inside the declared spot and broken brace/`#if` nesting enclosing it, without blanket-rejecting unrelated balanced `ERROR` nodes elsewhere in the function.

## Cross-File Call-Chain Scope Tracking (`cuda_cpp/scope.py`)

- Resolve the entry function from `probe.kernel` (or explicit `probe.entry` for functor methods such as `operator()`).
- Build the call-graph closure across all files in `probe.sources` by plain callee name, descending through `dependent_name` nodes so `.template`, `->template`, and `::template` dependent calls (`obj.template store<...>(...)`, `ptr->template method<T>(...)`) link cleanly; `tree.first_error()` also skips the isolated `ERROR('typename')` leaf that `tree-sitter-cpp` emits before dependent-type constructors inside `argument_list` (e.g., `scheduler.template fixup<IsSplitK>(typename T::Op{})`). Reject functions with broken brace/`#if` levels, unreachable probes (`Action.ADD_SOURCE`), or recursion along the chain.
- Emit one `ScopeSite` per function on the chain: `WP_KERNEL_SCOPE()` before the first readable statement of the entry body (descending into a branch when the entry body contains a single readable `#if`/`#ifdef` block whose branch holds all needs), and `WP_SCOPE()` in callees right before the first statement needing it (descending into a single holding `#if` branch when applicable).
- Require every call to a downstream function on the chain to stand as its own statement so `instrument.py` wraps it with `WP_OUT()` before and `WP_IN()` after; reject probes inside wrapped call statements and recording lambdas passed into wrapped calls (preventing stale cursor overwrites).

## Same-Line Ordering, Barrier Marking & Two-Phase Build (`cuda_cpp/instrument.py`)

- **Same-line order**: before a line: `WP_KERNEL_SCOPE`/`WP_SCOPE` -> probes -> `WP_OUT`; after a line: `WP_IN` -> probes. Insertions after line `N` precede insertions before line `N + 1`.
- **Wait-probe barriers (`ProbeSite.sync` -> `WP_REC_SYNC`)**: `local.py` sets `sync=True` on both ends of `waiting: true` regions and both `wait_begin`/`wait_end` sites of async `wait`s (never on `issue` or non-waiting regions); shared sites merge `sync` via logical OR. `instrument.py` emits `WP_REC_SYNC(tag)` / `WP_REC_SLOT_SYNC(tag, (slot))` when `site.sync` is true (else `WP_REC` / `WP_REC_SLOT`). In `wp_recorder.cuh`, `WP_REC_SYNC`/`WP_REC_SLOT_SYNC` emit the `"memory"` compiler barrier ONLY in recording builds (`counting=False`); in counting builds (`counting=True`, `WP_COUNT_ONLY`) they alias directly to `WP_REC`/`WP_REC_SLOT`.
- **Tags & `RecorderConstants`**: end tags set `END = 0x8000_0000` (`LAST_ID = 0x07FF_FFFF`). Re-emitting `InjectionPlan.originals` with `RecorderConstants(counting, n_segments, launch, segment_log2, warps_per_cta)` (all five fields required) switches cleanly between counting (`counting=True`) and recording (`counting=False`) builds.

## Adding a New Kernel Language Frontend

1. Create `src/weaveprof/engine/frontends/<lang>/` implementing `Frontend` (`name`, `suffixes`, `plan`, `write`, `pasted_header`, `run_env`, `find_binaries`) and pair it with an L5 recorder under `src/weaveprof/backends/runtimes/<runtime>/`.
2. Register one instance in `FRONTENDS` inside `src/weaveprof/engine/frontends/__init__.py`.
3. Keep all language and parser identifiers strictly inside `frontends/<lang>/` and `backends/runtimes/<runtime>/`—never leak them above L4 (`test_layering.py`).

## Verification

```bash
uv run pytest -q tests/unit/test_inject_local.py tests/unit/test_inject_scope.py \
  tests/unit/test_inject_write.py tests/unit/test_cuda_cpp_write_symlink.py \
  tests/unit/test_layering.py
```
