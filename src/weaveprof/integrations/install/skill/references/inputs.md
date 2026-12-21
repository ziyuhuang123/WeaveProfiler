# The three input files and `--hardware`

Place the three input files in a directory **outside** the kernel's source tree
(wp refuses an input directory inside the source tree):

```
<input dir>/run_once.py     launches the kernel once via weaveprof.runonce.run
<input dir>/run.json        build commands, run command, wrap, env, tolerance
<input dir>/probe.json      kernel name, source hashes, regions, async ops
```

Any extra file in `<input dir>` is copied into the root of wp's temporary copy
of the source tree (colliding with an existing source filename is an error).
See `examples/quickstart-gemm/` and `tests/data/examples/` for concrete shapes.

## `run_once.py`

Launch the kernel once inside `wp.run(call, outputs)`:

```python
import weaveprof.runonce as wp

# Allocate/prepare inputs and output buffers (torch.Tensor or __cuda_array_interface__).
wp.run(lambda: launch_kernel(A, B, C), outputs={"C": C})
```

Requirements on `call`:
1. **Repeatable**: wp invokes `call` repeatedly for warm-up, timing, and
   recording. Reset any in-place state inside `call` so outputs stay identical.
2. **Launch only**: do not synchronize, time, or switch GPUs inside `call`.
3. **No prior launch**: never launch the tested kernel before `wp.run`, because
   the instrumented build writes to a fixed-address buffer mapped by `wp.run`.

Do not execute `run_once.py` directly (`pitfalls.md` item 4). For column-major
contiguous output buffers of logical shape `(M, N)` (e.g., linear-algebra
template libraries), expose a zero-copy `(N, M)` row-major view via
`__cuda_array_interface__` in `outputs` for bitwise verification.

### Multi-GPU `run_once.py` pattern

```python
import torch, torch.distributed as dist, torch.multiprocessing as mp
import weaveprof.runonce as wp

def worker(rank: int, world: int) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    inputs, out = prepare_tensors(rank)
    dist.barrier()  # align ranks before wp.run to reduce startup-skew drift
    wp.run(lambda: launch_kernel(*inputs, out), outputs={"out": out})
    dist.destroy_process_group()

if __name__ == "__main__":
    n = torch.cuda.device_count()
    mp.spawn(worker, args=(n,), nprocs=n)
```

Call `dist.barrier()` right before `wp.run(...)` so all ranks enter timed passes
together. For very short kernels (especially after cold compilation), a brief
unrelated GPU warm-up before `wp.run` can stabilize GPU clocks — never launch
the tested kernel itself before `wp.run` (rule 3).

## `run.json`

| field | default | meaning |
|---|---|---|
| `build` | `[]` | shell commands run in order in the working copy root (must be repeatable across builds; put toolchain activation here) |
| `run` | `["python", "run_once.py"]` | argv list for the program under test (no shell) |
| `wrap` | `[]` | argv prefix placed outermost around each GPU run (device locks, scheduler submit commands, `numactl`, etc.) |
| `env` | `{}` | extra environment variables for build and run (e.g., `CUDA_VISIBLE_DEVICES`, rendezvous ports) |
| `tolerance` | bitwise | optional `{"rtol": ..., "atol": ...}` approved by the user |
| `timeout_s` | `600` | per-run timeout in seconds after the tested process starts |
| `binary` | auto | specify only if wp finds multiple candidate binaries |

Pass sensitive values via `env`, never as command-line arguments. Put GPU locks
in `wrap` (not `run`) so the lock selects the device before the collector starts.

## `probe.json`

| key | required | meaning |
|---|---|---|
| `kernel` | yes | launched kernel function name (no template args or namespace) |
| `entry` | no | `{"file": ..., "line": ...}` if the body lives in a callee such as a functor `operator()` |
| `launch` | no | 0-based launch index when `call` launches the kernel multiple times |
| `sources` | yes | map of source path (relative to `<source dir>`) to `"sha256:<hex>"` |
| `regions` | at least one | list of `{name, file, lines: [first, last]}` plus optional `role` (<=16 chars), `waiting` |
| `async` | of the two | list of `{name, issue: {file, line}, wait: [{file, line}, ...]}` plus optional `slot` |
| `warp_roles` | no | optional map of warp index/range to role name (e.g. `{"0-1": "dispatch", "2": "loader_a"}`); display-only |

Note: the key in `probe.json` is `regions` (while `summary.json` reports them
under `phases`). Unknown keys are rejected. There are no warp numbers in
`regions` or `async` — wp measures which warps execute each probe.

Warp role naming (recommended for warp-specialized kernels):
- Set a concise `regions[].role` (<=16 chars, e.g. `dispatch`, `loader_a`,
  `loader_b`, `math`, `epilogue`) on each specialized phase. wp automatically
  labels warps in `overview.png` Panels C/D (`W00 · role`), `summary.json`
  `groups`, and Perfetto tracks (`CTA <n> · W00 (role)`).
- Use top-level `"warp_roles": {"0-1": "dispatch", "2": "loader_a", ...}` if
  you also want explicit labels for idle warps or custom divisions (pure
  presentation metadata; never affects instrumentation).

Granularity (**right-sized stage granularity, ~6-12 core hot-loop regions**):
- Split `load`, `wait`/`barrier`, `mma`/compute, `sched`, `epilogue`/`store`;
  skip one-shot setup/init and trivial index/state updates. Put only repeating
  hot-loop producer-consumer pipelines (not 1-shot init/free) in `async`.
- On `overhead` (`|overhead_pct| > 10`) or spills, honor `code == 2` stops; for
  `code == 1`, split passes (`pitfalls.md` 12) or coarsen only hot inner loops.

Placement rules:
- Each region's `lines` (`[first, last]`, inclusive) must span whole consecutive
  statements inside one braced block, with no `return`/`break`/`continue`/`goto`
  exiting the region. Regions may nest but not partially overlap.
- Each `issue` or `wait` `line` must start a statement with nothing following
  that statement on its ending line (`pitfalls.md` item 1).
- Regions may live in called helper functions across files; list every file on
  the call chain in `sources`. Calls to probed functions must be standalone
  statements (not inside `if (...)`, loop conditions, or `return f();`).
- Probes are not supported inside value-capturing lambdas or recursive functions.
- Every declared region and async op must execute at least once.
- Hash each source file as read; if wp reports a hash mismatch, see
  `pitfalls.md` item 2.

## `--hardware` modes and environment overrides

| mode | behavior |
|---|---|
| `off` | software warp timeline only (no hardware counters) |
| `direct` | collect hardware counters without `sudo` (also use this when `is_root: true`, e.g. root containers) |
| `sudo` | elevate only the collector (`sudo -n nsys profile --run-as=<user> ...`); the tested program stays unprivileged |

Ask the user before using `sudo`. wp never silently falls back from `direct` or
`sudo` to `off`: if requested counters are unavailable, it exits with `code` 2.

Optional environment variables:
- `WEAVEPROF_NSYS`: override the collector binary path instead of `PATH` lookup.
- `WEAVEPROF_PLATFORM_FILE`: load a custom GPU platform JSON description for
  calibrated hardware limits on custom or private SKUs.
- `WEAVEPROF_HW_FREQ_HZ`: explicitly override hardware PMU sampling frequency
  in Hz (multi-GPU runs auto-budget frequency across devices and fall back once
  to 20 kHz if any GPU records zero samples).
- `WEAVEPROF_HW_DEVICES`: `first` (default — sample only the primary GPU at full
  single-GPU rate; other GPUs report `skipped_first: true`) or `all` (sample
  every visible GPU with device-budgeted frequency).
- `WEAVEPROF_HOME`: relocate the default `~/.weaveprof` root (locks, `runs/`,
  `seal.key`, `drawing-cache/`) when `$HOME` has tight inodes or multiple
  single-GPU jobs run concurrently on one host.
- `WEAVEPROF_MARK_TIMEOUT_S`: multi-GPU profiler start synchronization timeout
  in seconds (default `120`, cap `600`).

Before entering a restricted GPU lock, you can pre-build `wp_runonce` outside
the lock to verify the C compiler and CUDA headers:
`python -c "from pathlib import Path; import weaveprof.runonce as r; print(r.build(Path('/tmp/wp-lib')))"`.
