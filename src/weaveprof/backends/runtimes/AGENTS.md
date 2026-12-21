# Recorders (`src/weaveprof/backends/runtimes/`)

This package belongs to the **L5 In-Kernel** layer. It holds header-only device recording code pasted into instrumented kernel files (`cuda/wp_recorder.cuh` and loader `cuda/__init__.py`).

## Layer & Dependency Invariants

- **Pure header-only CUDA C++**: `wp_recorder.cuh` depends solely on `<cstdint>` and inline PTX, with zero external device runtime libraries.
- **Zero upward imports**: Modules under `backends/runtimes/` must never import from `weaveprof` (enforced by `tests/unit/test_layering.py::test_in_kernel_layer_imports_nothing_of_weaveprof`). `cuda.text(...)` accepts plain keyword arguments matching `RecorderConstants` fields.
- **Safe multi-TU inclusion**: Include guard `WP_RECORDER_CUH` keeps repeated header pasting across translation units idempotent.

## Fixed Virtual Address & Cursor State

- **Unchanged kernel ABI**: The host maps the record buffer at fixed device address `WP_BASE` (`0x600000000000`) before launch, so kernel signatures and launch ABIs are never modified.
- **Cursor & scope state**: Fast-path probes operate on one 32-bit register cursor `wp_s.cur`—encoding `(segment << WP_SEGMENT_LOG2) | index` in final builds, or just the record count `index` under `WP_COUNT_ONLY` (`WP_INERT = 0xffffffffu` for non-recording threads). `Scope` and `KernelScope` also store a `held` cursor snapshot across `WP_OUT()`/`WP_IN()` to flag stale caller writes (`WP_FLAG_STALE`) alongside `WP_FLAG_UNWRAPPED`. Only lane 0 of each warp records.
- **No collective synchronization**: Probes and scope guards must **never** call `__syncwarp`, `__syncthreads`, or any warp/block barrier so conditional branches remain safe.
- **Injected macro surface (8 macros)**: `WP_KERNEL_SCOPE()`, `WP_SCOPE()`, `WP_OUT()`, `WP_IN()`, `WP_REC(id)`, `WP_REC_SLOT(id, expr)`, `WP_REC_SYNC(id)`, and `WP_REC_SLOT_SYNC(id, expr)`.
- **Build constants & `static_assert`s**: Counting builds define `WP_COUNT_ONLY`; final builds define `WP_SEGMENT_LOG2`, `WP_SEGMENT_MASK`, `WP_SEGMENT_BYTES`, and `WP_WARPS_PER_CTA`. Compile-time `static_assert` checks validate `WP_SEGMENT_MASK`, `WP_SEGMENT_BYTES`, `WP_SEGMENT_LOG2 >= 3`, and `(WP_NSEGMENTS << WP_SEGMENT_LOG2) < 2^32` (not `WP_WARPS_PER_CTA`).

## 16-Byte Binary Record ABI

Shared across `wp_recorder.cuh`, `backends/runtimes/cuda/wp_runonce.c`, `formats/records.py`, and `decode/`:

| Region | Layout | Write Path & Semantics |
| --- | --- | --- |
| Record 0 (header) | `4 × uint32_t` | `{state_and_flags, count_and_handed, launches, lost}` |
| Probe records (`1..2^K - 2`) | `{clock: uint64_t, tag: uint32_t, aux: uint32_t}` | Single 16-byte vector store (`st.global.cs.v4.u32`) per probe |
| Anchor pair (`anchor()`) | Two consecutive 16-byte records | Field-by-field `uint32_t` stores: `{wall_ns, OPEN\|CLOSE, smid}` then `{cycles, CLOCK, 0}` |
| Full segment (index `2^K - 1`) | Reserved sentinel | Next-index check `((cur + 1) & WP_SEGMENT_MASK) == 0` skips write; `cur` stays put (never overwrites header) and increments `lost` at `segment * WP_SEGMENT_BYTES + WP_LOST_WORD` (`~KernelScope()` adds `2` if the closing anchor does not fit) |
| Trailing info | `7 × uint32_t` after last segment | `{grid.x, grid.y, grid.z, block.x, block.y, block.z, dynamic_smem_bytes}` |

- Reserved anchor tags: `WP_TAG_OPEN` (`0x40000000`), `WP_TAG_CLOSE` (`0x08000000`), and `WP_TAG_CLOCK` (`0x10000000`). Probe IDs stay below `0x08000000` with `0x80000000` marking end probes.
- Any change to `WP_BASE`, tags, flags, or record layout must stay synchronized across all four modules.

## Compiler Ordering & Sync Probes

- Plain compute probes (`WP_REC`, `WP_REC_SLOT`) omit `"memory"` clobbers to avoid adding register pressure to hot loops.
- Wait and barrier probes (`WP_REC_SYNC`, `WP_REC_SLOT_SYNC`) **must** retain `: "memory"` in final builds (aliasing plain macros under `WP_COUNT_ONLY`) so `cicc`/`ptxas` cannot reorder probes across inline PTX `barrier.sync` or `mbarrier` instructions.

## Verification

```bash
.venv/bin/pytest -q tests/unit/test_recorder.py tests/unit/test_decode.py tests/unit/test_layering.py
```
