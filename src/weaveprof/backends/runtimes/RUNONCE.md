# Run-Once Helper (`src/weaveprof/runonce/`)

This package belongs to the **L5 In-Kernel** layer. It runs inside the target program's process via `wp.run(call, outputs=...)` (`__init__.py`) backed by the small C driver shim (`wp_runonce.c`).

## Layer & Standard-Library Invariants

- **Python standard library only**: `runonce/__init__.py` executes inside the user's Python runtime and must import **only** standard-library modules and **nothing** from `weaveprof`.
- **Mechanically enforced gates** (`tests/unit/test_layering.py`):
  - `test_helper_library_uses_only_the_standard_library`
  - `test_in_kernel_layer_imports_nothing_of_weaveprof`
  - `test_the_helper_library_and_the_engine_spell_the_records_file_the_same` (`"records.bin"` must match `formats.artifacts.RECORDS`)
- **Single-use per process**: `wp.run` runs once per process (`_ran` guard). `call` launches the kernel without syncing or switching devices; `outputs` accepts contiguous GPU tensors or objects implementing `__cuda_array_interface__` whose `strides` entry is omitted or `None` (an explicit non-`None` `strides` raises `RunOnceError` even when contiguous) with safe filenames (`_OUTPUT_NAME`).

## `WEAVEPROF_RUNONCE` Plan Contract

| Field | Meaning |
| --- | --- |
| `calls` / `save_outputs` | Total invocations and 1-based call numbers whose outputs are saved as `<name>.<call>.bin` |
| `record_call` / `buffer_bytes` | 1-based call dumping `records.bin`, and device buffer size (`null` when uninstrumented) |
| `mark_calls` / `mark_timeout_s` | `[first, last]` profiler range bounds; `mark_timeout_s` is an optional JSON override accepted by `runonce` (`model.RunPlan` does not currently emit it) |
| `out_dir` / `lib_dir` | Per-run root directory (helper creates `process-<pid>/` under it) and explicit directory for the compiled C shim |

## Fixed-Address Buffer & Helper Build (`wp_runonce.c`)

- **Fixed virtual address**: `WP_BASE` (`0x600000000000ULL`) must stay equal to `WP_BASE` in `recorders/cuda_cpp/wp_recorder.cuh` and `BASE` in `formats/records.py`.
- **1 GiB address reservation**: `wp_map()` reserves virtual address space in whole 1 GiB multiples (`WP_ALIGN = 1ULL << 30`) via `cuMemAddressReserve` while backing only the requested size rounded up to allocation granularity.
- **Dynamic driver shim**: `wp_runonce.c` loads `libcuda.so.1` via `dlopen`/`dlsym` (`wp_open`, `wp_sync`, `wp_base`, `wp_map`, `wp_zero`, `wp_read`, `wp_copy`, `wp_mark`, `wp_unmap`, `wp_error`). Building needs only `$CC`/`cc`/`gcc` and `cuda.h` + `cudaProfiler.h` (`_cuda_include()` searches host and `targets/{x86_64,sbsa,aarch64}-linux/include`).
- **Explicit build target vs `WEAVEPROF_HOME`**: `runonce.build(target_dir)` compiles `libwp_runonce-<sha256[:16]>.so` atomically via `os.replace` strictly inside the explicitly passed `target_dir` (enabling off-lock precompilation into a chosen path). During profiled runs, `runner.py` passes each run's `work_dir / "lib"` and does **not** automatically reuse a library prebuilt under `WEAVEPROF_HOME`; `WEAVEPROF_HOME` decouples engine-root state (locks, default `runs/`, sealing key, and drawing cache) via `formats.paths.engine_dir()`.

## Multi-Process CUPTI Barrier & Crash Status Persistence

- **Serialized profiler markers**: `_serialized_mark()` coordinates sibling processes via `mark.lock` (`fcntl.flock`) and `mark.start.<pid>` / `mark.done.<pid>` barrier files so concurrent `cuProfilerStart`/`cuProfilerStop` calls do not race inside CUPTI. Never add cross-process shared-memory spinlocks.
- **Adaptive polling & bounded timeout**: `_wait_barrier()` polls at `_MARK_FAST_POLL_S` (`0.0002` s) during `_MARK_FAST_WINDOW_S` (`0.05` s), backs off to `_MARK_POLL_S` (`0.005` s), and clamps sleep to remaining deadline. Timeout resolves as `plan["mark_timeout_s"] > WEAVEPROF_MARK_TIMEOUT_S > 120.0s`, capped at `_MAX_MARK_TIMEOUT_S` (`600.0` s).
- **Best-effort stage persistence**: `_write_status()` writes `process-<pid>/status.json` at lifecycle milestones (`entered`, `opened`, `mapped`, `call_N_mark_start`, `call_N_exec`, `call_N_mark_stop`, `done`), and `result.json` is written in `finally`. When a process exits without `result.json`, `runner.py` distinguishes three cases: an empty `process-<pid>/` directory with neither `result.json` nor `status.json` is ignored (`pipeline.py` may report the exit signal alone); a corrupted or unreadable `status.json` records stage `"unknown"`; and a readable `status.json` reports the last persisted stage.

## Verification

```bash
.venv/bin/pytest -q tests/unit/test_runonce.py tests/unit/test_runner.py tests/unit/test_layering.py
```
