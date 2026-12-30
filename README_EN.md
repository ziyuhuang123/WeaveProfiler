# WeaveProfiler

[中文](README.md)

**WeaveProfiler aligns nanosecond in-kernel timelines with hardware utilization, clock and power measurements.** It instruments an isolated copy of your source, runs six passes to check correctness and overhead, and shows compute, wait and asynchronous work on a shared timeline. Use `weaveprof verify` to check the resulting `seal.json` against the artifacts and source.

| Dimension | Nsight Systems (`nsys`) | Nsight Compute (`ncu`) | **WeaveProfiler** |
|---|---|---|---|
| **In-kernel visibility** | Kernel-level black box | Kernel-wide aggregate metrics, no live timeline | **Per-warp stage roles, waiting union & async depth aligned with high-rate HW curves** |
| **Measurement fidelity** | Low overhead, no intra-kernel detail | Multi-pass replay can perturb async & multi-GPU timing | **Single-pass trace + 6-run distortion gates (output / ISA / occupancy / overhead / coverage)** |
| **Source impact** | No source edits | No source edits | **Zero repo edits & zero signature changes** (isolated copy + fixed-VA buffer) |

---

## ⚡ Quick Start (One Prompt in Your AI Agent)

Point your AI coding agent (Claude Code, Codex, Antigravity, Cursor, Qwen Code) at `https://github.com/ziyuhuang123/WeaveProfiler` and your kernel repo, then paste:

> Read the docs and bundled Skill in `https://github.com/ziyuhuang123/WeaveProfiler`. Install the tool, run `weaveprof doctor` and `weaveprof plan`, then profile `<kernel_name>` in `<target_repo>`. **Leave all files in the target repository unchanged.** Return `overview.png`, key stage metrics from `summary.json`, the result of `weaveprof verify` and an optimization suggestion supported by the trace.

- Use `weaveprof plan --diff` to preview the probes, `weaveprof profile` to collect data and `weaveprof trace` to export a Perfetto trace on demand.
- See [docs/cli-advanced.md](docs/cli-advanced.md) for manual CLI flags and [docs/ui.md](docs/ui.md) for schemas.

---

## Hardware Support

| Accelerator | Probe Input | Hardware & Power Capture |
| --- | --- | --- |
| NVIDIA H20, B200, B300 (SM80–SM103) | CUDA C++, closed-source `.sass` (NVBit) | Nsight Systems (up to 200 kHz) + NVML board power |
| AMD MI308X (`gfx942`) | HIP C++ (`.hip`) | `rocprofv3` + 11 kHz live DCS curves (`CAP_PERFMON`/`CAP_SYS_ADMIN` auto-detected) + `hwmon` power |
| T-Head ZW-M890P | CUDA C++ compatible source | Asight counters for active CUs, Tensor/FP32, DRAM reads/writes + `ppu-smi` power |
| Huawei Ascend 910B3 (`dav-c220`) | Ascend C (`.asc`) | `msprof` BIU Perf at 6 MHz (300 cycles) with one 3 MHz retry for missing samples, 10 kHz `AIC_DAT_QOS` HBM bandwidth, 20 kHz AI Core clock and DCMI board power |
| Huawei Ascend 910B1 (`dav-c220`) | Ascend C (`.asc`) | `msprof` `PipeUtilization` (100 Hz) + 10 kHz `AIC_DAT_QOS` HBM bandwidth + DCMI board power |

> **Missing PPU counters?** Inspect `hardware.metric_set.gpm` in `weaveprof doctor`. GPM can contend with Asight even as root. See [checking, pausing and restoring GPM on selected devices](docs/cli-advanced.md#ppu-gpm).

> Extending hardware: add a board JSON following [MI308X](src/weaveprof/backends/amd/mi308x.json) / [ZW-M890P](src/weaveprof/backends/ppu/zw_m890p.json), or implement [Vendor](src/weaveprof/backends/base.py) and register in [VENDORS](src/weaveprof/backends/__init__.py).

---

## 🔍 Hardware captures from four vendors

- **Panel A** aligns compute and memory utilization with board power and, where available, measured clock speed.
- **Panel B / C / D (All-SM/CU waterfall + Representative SM/CTA + Micro-Zoom)**: Physical SM/CU balance and per-warp stage/wait/async depth details.

**Example 1: NVIDIA B300 SM103 Closed-Source cuBLAS GEMM (200 kHz curves + SM clock drop + board power)**

![NVIDIA B300 cuBLAS 200kHz power and frequency overview](docs/assets/example_b300_cublas_power.png)

> `NVIDIA B300 (SM103 · 148 SMs)` · `78,473.9 µs` · NVBit closed-source instrumentation · 200 kHz. All 148 SMs are busy with raw Tensor Active `98.0%`, yet Panel A's clock & power strips catch **`t = 18 ms` peaking at 1,487 W against the 1,100 W TDP limit**, dropping **SM clock from 1,605 to 1,146 MHz (56% boost)** and cutting **Effective Tensor to 55.4%**.

**Example 2: AMD MI308X HIP MFMA GEMM (10.8 kHz live DCS + live CU clock & board power)**

![AMD MI308X 10.8 kHz DCS overview](docs/assets/example_amd_mi308x.png)

> `AMD MI308X (gfx942 · 80 CUs)` · `4,226.5 µs` · 532,480 events · 10.8 kHz DCS (35 samples). MFMA Active mean 55.9%, **Effective MFMA 42.2%** (**CU clock 1,394 MHz = 75% boost**), Active CUs 96.3%, **Board Power 225 W / 650 W**.

**Example 3 · FlashAttention 4K on Ascend 910B3 (FP16 causal GQA)**

![FlashAttention overview showing 20 AIC and 40 AIV cores on Ascend 910B3](docs/assets/example_ascend_910b3_flash_attention_4k.png)

> `catlass_flash_attn_fp16` processes one sequence of 4,096 tokens with 32 query heads, 8 KV heads and a head dimension of 128. A single launch yielded 40,960 software intervals and 8,035 AIV samples. BIU samples every 300 cycles, a nominal **6 MHz** at 1,800 MHz. Separate timing runs measured **6.71%** kernel overhead. Outputs matched bit for bit.

**How do you read a gap at the end of a trace?** In the [tail comparison](docs/assets/example_ascend_910b3_flash_attention_tail.png), the earlier capture has 253 consecutive zero values followed by 207.375 µs without AIV samples. With single-launch capture and device-clock alignment, the last AIV sample falls within **0.157 µs** of the end of the software window. Each run starts at its own first software entry. Missing samples leave vector activity unknown.

<details>
<summary>More GEMM captures on Ascend 910B1, T-Head ZW-M890P and Ascend 910B3</summary>

**Example 4 · Huawei Ascend 910B1 CATLASS GEMM `18432³`** (`53,272.0 µs` · 5.22M events · `+0.49%` overhead · 10 kHz HBM mean 31.0%, AIC Cube 66.8%, **AI Core clock 1,850 MHz (100% boost)**, **Board Power 269 W**)
![Ascend 910B1 CATLASS 10 kHz HBM bandwidth, AI Core clock and board power overview](docs/assets/example_ascend_910b1_power.png)

**Example 5 · T-Head ZW-M890P Async GEMM** (`4,287.1 µs` · 258,048 events · 9.1 kHz Asight · Tensor Active 26.1%, Active CU 97.1%, **Board Power 220 W / 950 W**)
![T-Head ZW-M890P overview](docs/assets/example_ppu_zwm890p.png)

**Example 6 · Ascend 910B3 FP16 GEMM recorded at 3 MHz**

![Huawei Ascend 910B3 3 MHz BIU Perf overview](docs/assets/example_ascend_910b3.png)

> `catlass_peak_gemm_910b3` ran for 1,997.8 µs at **280.4 TFLOPS** (95.1% of peak) with **0.65%** instrumentation overhead. This run recorded 34,856 software events and 5,999 BIU Perf samples at **3 MHz**. All 20 AICs were active and all 40 AIVs stayed idle. Cube utilization averaged 95.0% and peaked at 100.0% after an initial 150 µs ramp. DRAM bandwidth averaged 11.6% of peak, the AI Core clock reached 1,800 MHz and board power measured 93 W.

</details>

---

## 📊 Profiling Cost Breakdown (4B–4E) & Closed-Loop Optimization Ablation

Across **NVIDIA B300, H20, and AMD MI308X** spanning **GEMM, FlashAttention, and Persistent MegaMoE**, we ran **92 zero-memory sandboxed breakdown runs** (decomposing wall-clock time, output/thinking tokens, and input/cached tokens), plus **12 AMD direct-source-editing runs** and an **80-session controlled optimization ablation**:

### Across 6 Frontier & Open Models (Fig 4B)

![6-Model Time and Token Breakdown](docs/assets/benchmark_4b_models.png)

> The 0-LLM deterministic backend (blue) stays flat at **2m02s–2m42s** across all 6 models; `GPT-6.3-Astra` uses the fewest output tokens (**6.2k**) while `DeepSeek-V4.1` is fastest overall (**7m35s**, 8/9 sealed).

### Across Thinking Depth (`off / low / medium / max`, Fig 4E)

![Thinking Depth U-Shaped Breakdown](docs/assets/benchmark_4e_effort.png)

> Paired AMD MegaMoE sweeps reveal a crisp **U-shaped curve**: `off` blows up to 20.15M input tokens (timeout), `max` over-thinks, and **`low / medium` is the sweet spot** (saving **1.6×–1.8× wall time** and **2.0×–3.1× output tokens** across all 5 models).

<details>
<summary>More breakdowns: 3 Kernel Tiers & Repair Retry Cost (Fig 4C) and 3-GPU Fine Backend Decomposition (Fig 4D)</summary>

**Fig 4C · Kernel Tiers & Repair Cost**: Persistent MegaMoE (83% sealed, 876k input) beats tight-loop GEMM (50%, 1.50M); ≥1 repair retry adds +32% wall time and 1.85× input tokens.
![3-Kernel Tier and Repair Cost Breakdown](docs/assets/benchmark_4c_kernels.png)

**Fig 4D · 3-GPU Fine Backend Breakdown**: AMD MI308X (10.8 kHz DCS) finishes in 41s–1m01s, H20/B300 (200 kHz `nsys`) in 1m25s–4m00s; all **5 blocking quality gates take <4s (<2%)** across all chips.
![3-Hardware Fine Backend Breakdown](docs/assets/benchmark_4d_hardware.png)

</details>

### Contract Decoupling & 0-LLM Diagnosis Ablation Summary

| Real-Hardware Controlled Study | Compared Arms | Measured Result |
| --- | --- | --- |
| **Direct Source Editing vs Contract Split**<br>(MI308X · 12 zero-memory runs) | Direct edits to `kernel.hip` vs `probe.json` split | Direct editing passes only **58.3% (7/12)** (incl. broken compiles & 10× clock-unit bugs); exact pairs reach **100%** pass, **4.23×** fewer output tokens (`32.1k → 7.6k`), **1.90×** faster wall time, **0** repo edits |
| **Multi-Hardware Contract Split**<br>(B300/H20/MI308X · 17 exact pairs) | Unsplit vs 0.05s pre-pack + 1s static `plan` | Failure rate **35.3% → 5.9% (6.0× lower)**, output **3.75×** lower, input **1.90×** lower, wall **1.72×** faster |
| **80-Session Closed-Loop Ablation**<br>(MI308X · 4 atomic bottleneck kernels × 4 models) | `B0` runtime / `B1` `rocprofv3` / `B2` SW-only / `B3` raw SW+HW JSON / **`B4` + 0-LLM `diagnose`** | Raw SW+HW JSON (`B3`) suffers signal overload (37.5% first-try hit, 0.94 wasted trials); adding 0-LLM diagnosis & Exclusion Rules (`B4`) jumps to **62.5% (+25 pp)** first-try hit, **3.99×** first-try speedup, and **0.44** wasted trials (**↓2.27× vs B0, ↓2.14× vs B3**) |

---

## 🧠 Five-Layer Architecture & Documentation

![WeaveProfiler Five-Layer Unidirectional Architecture](docs/assets/architecture_en.png)

Organized strictly across **L1 Access → L2 Orchestration → L3 Isolated Capabilities (incl. `diagnose`, no cross-imports) → L4 Schemas & Hardware Backends → L5 Lock-Free In-Kernel Timers**, enforced by `tests/unit/test_layering.py`.

- [CLI & Env Reference](docs/cli-advanced.md) · [Schemas](docs/ui.md) · [Architecture](docs/architecture.md) · [Agent Guide](AGENTS.md) · [CUDA GEMM Quickstart](examples/quickstart-gemm/README.md) · [Apache-2.0](LICENSE)
