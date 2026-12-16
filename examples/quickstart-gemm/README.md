# 5-Minute Single-GPU Quickstart (CUDA GEMM, No `sudo`)

A self-contained 2D register-tiled FP32 shared-memory CUDA GEMM example requiring only
`nvcc`, an NVIDIA GPU (SM70+), and Python 3.10+ (no PyTorch required).

> If you installed `weaveprof` via `pip` or `uv tool install`, clone the
> repository first so the `examples/` directory is available locally.

## Layout

- `src/kernel.cu`: 2D register-tiled shared-memory GEMM kernel (`tiled_gemm`,
  `64x64x32` CTA tile with `4x4` per-thread register tiling, grouped into macro
  K-stages of 8 tiles) plus minimal `cudaMalloc`/`cudaMemcpy` C helpers.
- `input/run_once.py`: Launches `tiled_gemm` (`2048x2048x4096` FP32, 16 macro
  K-stages per CTA) once through `weaveprof.runonce.run` using `ctypes` and
  `__cuda_array_interface__`.
- `input/run.json`: Compiles `kernel.cu` into `libgemm.so` using `-arch=native`
  (auto-detects the host GPU's SM architecture on CUDA 11.6+; on older `nvcc`
  releases, replace `-arch=native` with an explicit target such as `-arch=sm_80`
  or `-arch=sm_90`) and runs `run_once.py`.
- `input/probe.json`: Declares three macro phases (`init_accum`, `gemm_stage`
  with `"role": "gemm"`, `store`) with the exact SHA-256 of `src/kernel.cu`.
  While WeaveProfiler generally recommends starting fine-grained inside hot
  loops (`load`, `wait`/`barrier`, `mma`/compute, `store`), this lightweight
  scalar example uses the outer `gemm_stage` loop to reduce inner-loop
  instrumentation perturbation and help keep overhead within the blocking
  ±10% gate.

> Note: `src/` and `input/` are sibling directories because WeaveProfiler
> requires the input directory to sit outside the source directory.

## Run

From the repository root:

```bash
# 1. Check detected GPU and hardware-counter permissions (never calls sudo)
weaveprof doctor

# 2. Software warp timeline only (works without admin privileges)
weaveprof profile examples/quickstart-gemm/src examples/quickstart-gemm/input --hardware off

# 3. Optional: include hardware utilization curves if `hardware.direct.available` is true
weaveprof profile examples/quickstart-gemm/src examples/quickstart-gemm/input --hardware direct
```

Read the final JSON line printed to stdout to find `<out>`, then inspect:
- `<out>/overview.png`: four-panel timeline figure
- `<out>/summary.json`: per-phase duration, waiting share, and check verdicts
- `<out>/trace.perfetto-trace.gz`: open locally at `ui.perfetto.dev`
- `weaveprof verify <out> examples/quickstart-gemm/src`: verify the seal
