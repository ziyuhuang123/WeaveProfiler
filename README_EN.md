# WeaveProfiler

[中文](README.md)

**A nanosecond-resolution in-kernel GPU timeline profiler built for AI coding agents and GPU engineers** — **without editing a single byte of your target repository**, WeaveProfiler places when each warp computes, when it waits, who it waits on, and the GPU's simultaneous hardware utilization curves onto one unified timeline, guarded by five automatic quality checks so you know the numbers are accurate, low-overhead, and trustworthy.

| Dimension | Nsight Systems (`nsys`) | Nsight Compute (`ncu`) | **WeaveProfiler** |
|---|---|---|---|
| **What you see** | Each kernel launch as one opaque bar with no internal pipeline view | Aggregate instruction & memory counters without a live execution timeline | **Per-warp roles, compute/wait phases, and async pipeline depth aligned with high-frequency hardware curves** |
| **Effect on async timing** | Minimal overhead, but lacks in-kernel visibility | Replays kernels many times, which can distort real async overlap and multi-GPU rhythm | **Captures real execution directly (no replay) and validates overhead against the uninstrumented build** |
| **Source edits required** | None | None | **None** (instruments an isolated copy; target repository stays untouched) |

---

## ⚡ Quick Start: One Prompt with Your AI Agent

You do not need to memorize CLI flags or hand-craft configuration files first. Simply point your AI coding agent (**Claude Code, Codex, Antigravity, Cursor, Qwen Code**, etc.) at this repository (`https://github.com/ziyuhuang123/WeaveProfiler`) and your target kernel repository, and paste any prompt below:

### Prompt 1: Single-GPU CUDA Kernel Profiling

> Read the docs and bundled skill in `https://github.com/ziyuhuang123/WeaveProfiler`, install WeaveProfiler in my GPU environment, run a read-only environment check and an offline probe preflight, then profile `<kernel_name>` in `<target_repo_path>` **without modifying any file in the target repository**. Deliver `overview.png`, a summary of the main bottlenecks, and the `seal.json` verification verdict.

### Prompt 2: Multi-GPU / Async Warp-Specialized Kernel

> Use WeaveProfiler to profile `<kernel_name>` in `<target_repo_path>` without editing the source repo. Name the distinct warp roles (e.g., load / compute / epilogue), mark key async issue and wait points, sample hardware curves on the primary GPU at full rate by default, and pinpoint what waiting stalls the pipeline most.

### Prompt 3: Read-Only Seal Verification & On-Demand Perfetto Export

> Use WeaveProfiler to run a read-only integrity check on `<artifact_dir>` against `<source_dir>`. Once verified, export SMs `<e.g. 3,17>` from the saved records into a `.perfetto-trace.gz` file outside `<artifact_dir>` so I can zoom into it locally at `ui.perfetto.dev`.

**What the agent handles automatically vs. what you review:**
- **Read-only inspection & 1-second offline preflight**: The agent checks detected GPUs, hardware-counter readiness, and build tools (never silently elevating privileges), then validates probe line ranges offline before reserving any GPU time.
- **Isolated profiling & self-iteration**: The agent prepares an external input directory and runs isolated A/B builds and quality gates; if probes are placed too tightly inside a hot loop, structured feedback lets the agent refine them and rerun.
- **You review only verified results**: Check the final pass verdict, inspect `overview.png` for the bottleneck, and verify `seal.json`. For manual installation, CLI flags, and environment variables, see [docs/cli-advanced.md](docs/cli-advanced.md).

---

## Hardware support and extensions

| Device | Probe input | Hardware collection |
| --- | --- | --- |
| NVIDIA H20, B200, B300 (SM80–SM103) | CUDA C++, closed-source `.sass` (NVBit) | Nsight Systems (up to 200 kHz) + NVML board power |
| AMD MI308X (`gfx942`) | HIP C++ (`.hip`) | `rocprofv3` + 11 kHz live DCS curves (`CAP_PERFMON`/`CAP_SYS_ADMIN` auto-detected) + `hwmon` power |
| T-Head ZW-M890P | CUDA C++ compatible source | Asight counters for active CUs, Tensor/FP32, DRAM reads/writes + `ppu-smi` power |
| Huawei Ascend 910B3 (`dav-c220`) | Ascend C (`.asc`) | `msprof` BIU Perf at 6 MHz (300 cycles) with one 3 MHz retry for missing samples, 10 kHz `AIC_DAT_QOS` HBM bandwidth, 20 kHz AI Core clock and DCMI board power |
| Huawei Ascend 910B1 (`dav-c220`) | Ascend C (`.asc`) | `msprof` `PipeUtilization` (100 Hz) + 10 kHz `AIC_DAT_QOS` HBM bandwidth + DCMI board power |

Run `weaveprof doctor` to check devices and tools; for closed-source `.sass` binaries, run `weaveprof inspect` first to extract an offline CFG skeleton and pre-verified probe candidates. The model describes probes in `probe.json`, and the project supplies build and run commands in `run.json`. Preview changes with `weaveprof plan --diff`, then run `weaveprof profile` in an isolated copy to instrument, execute six alternating passes, verify outputs, align hardware samples, render figures, and seal artifacts. For cross-revision regression checks, run `weaveprof gate` to verify seals, cross-revision probe correspondence, and throttle state (`pass` / `block` / `retest` / `inconclusive`). A run without a verifiable instrumented binary cannot produce a sealed report.

To add a model to an existing backend, start with the [MI308X](src/weaveprof/backends/amd/mi308x.json) or [ZW-M890P](src/weaveprof/backends/ppu/zw_m890p.json) description and test your JSON via `WEAVEPROF_PLATFORM_FILE`. For a new vendor, implement [Vendor](src/weaveprof/backends/base.py) and register it in [VENDORS](src/weaveprof/backends/__init__.py). Extend `engine/frontends/`, `backends/runtimes/` or `runonce.py` when the source language or recording mechanism requires it.

## 🔍 Real Open-Source Kernel Results (Read All 4 Panels in 30 Seconds)

All four figures below were produced directly by WeaveProfiler on real GPUs (single-GPU `NVIDIA Blackwell SM100 (152 SMs)` and 4-GPU `NVIDIA Hopper H20 (78 SMs/GPU)`) with zero modifications to the target repositories, passing all five automatic quality gates (**0 register spills**) and cryptographic sealing. On multi-GPU workloads, hardware curves default to full-rate sampling on the primary GPU (GPU 0) to avoid cross-GPU sampling contention:

**Example 1: SGLang DeepSeek Top-K (4-slot concurrent folding + Panel D unfolding all 16 warps + scalar zero-Tensor signature)**

![SGLang DeepSeek Top-K overview](docs/assets/example_sglang_topk.png)

> `NVIDIA Blackwell SM100 (152 SMs)` · `deepseek_v4_topk_transform_kernel — 496.8 µs` · 255,648 events · kernel overhead **`+3.64%`** · 0 spills. **Panel C** (SM 88) folds `8 CTAs in 4 slots` (`4×16 concurrent warps folded`), while **Panel D** (`CTA 234`, `0.0–235.9 µs`) unfolds all 16 worker warps cleanly; the hardware summary confirms a pure scalar kernel: **DRAM BW peak 76.0% / mean 40.2%**, **SM Active mean 97.7%**, and **Tensor Active 0.0% (no activity)**.

**Example 2: FlashAttention-2 Backward (Full 4-panel A–D view revealing causal long tail and 32-iteration inner cadence)**

![FlashAttention-2 Backward overview](docs/assets/example_fabwd.png)

> `NVIDIA Blackwell SM100 (152 SMs)` · `flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel — 639.1 µs` · 327,168 events · kernel overhead **`+6.50%`** · 0 spills. **Panels A/B** visually expose the causal-attention long tail after `300 µs` and matching staircase drop in SM Active; **Panel C** covers SM 2 · CTA 16 while **Panel D** (`72.7–221.7 µs` micro-zoom) resolves tile-boundary prologue/epilogue transitions and alternating two-phase cadence (`qk_softmax_dp_ds` / `dv_dq_dk_atomic`). Hardware summary: **Tensor Active peak 61.0% / mean 35.3%**, **DRAM BW peak 41.0% / mean 18.3%**, **SM Active mean 62.9%**.

**Example 3: 4× Hopper H20 DeepGEMM MegaMoE (Primary-GPU 200 kHz 5-curve capture + NVLink burst aligned to `dispatch_sync`)**

![4x H20 DeepGEMM MegaMoE overview](docs/assets/example_megamoe_h20.png)

> `4× NVIDIA Hopper H20 (78 SMs/GPU)` · `sm90_fp8_mega_moe_l1_impl — 358.0 µs` · 196,526 events · kernel overhead **`+7.11%`** · 0 spills. Primary-GPU full-rate capture (`GPU 0 of 4, 200 kHz, 72 samples`) aligns all 5 hardware curves: **NVLink TX/RX bidirectional peak 21.0%** at `t ≈ 31 µs` lines up precisely with `dispatch_sync`, alongside **DRAM BW peak 93.0% / mean 76.3%**, **Tensor Active ×4 peak 24.0% / mean 16.7%**, and **SM Active mean 96.6%**. **Panel C** (SM 50 · CTA 36) unpacks 12 warps across 5 roles (`dispatch`, `loader_a`, `loader_b`, `math_wg0`, `math_wg1`) with green async issue pins.

**Example 4: CUTLASS 4.x Blackwell FP16 2-SM UMMA GEMM (8-warp specialization + exposed 8-SM idle band)**

![CUTLASS 4.x Blackwell FP16 GEMM overview](docs/assets/example_cutlass.png)

> `NVIDIA Blackwell SM100 (152 SMs)` · `device_kernel — 195.2 µs` · 106,092 events · kernel overhead **`+7.62%`** · 0 spills. **Panel B** shows 144 of 152 active SMs (clearly exposing the 8-SM idle white band) across 14 regular mainloop waves; **Panel C** (SM 8 · CTA 8) displays 8 specialized warps (`mma`, `sched`, `main_load`, `idle`, and `epilogue` 8-subtile stores with green async issue pins and in-flight depth). Hardware summary: **Tensor Active peak 85.0% / mean 71.4%**, **DRAM BW peak 60.0% / mean 24.8%**, **SM Active mean 91.5%**.

### Multi-GPU 5-Panel Drill-Down & Cross-Vendor (AMD / PPU / Ascend) Captures

**Example 5: 4× NVIDIA B300 SM103 MoE Sharded GEMM (5-panel top-down drill-down: 4-GPU skew → GPU 0 200.3 kHz curves → 148 SMs → SM 12 → micro-zoom)**

![4x B300 SM103 multi-GPU 5-panel overview](docs/assets/example_b300_multigpu.png)

> `4× NVIDIA B300 (SM103 · 148 SMs)` · `moe_sharded_gemm — 2,404.8 µs` · 2,129,920 events · 200.3 kHz observed hardware curves. **Panel A** compares all 4 GPUs on one axis (`1.33×` skew, `2,404.8 µs` min vs `3,189.9 µs` max, `Δ 785.1 µs`); **Panel B** aligns GPU 0 utilization curves, SM clock (`1,905 MHz` mean, 94% of boost), and board power (`228 W / 1,100 W`); **Panels C–E** drill down cleanly from 148 SMs to SM 12 and a 32-iteration steady-state micro-zoom.

**Example 6: AMD MI308X HIP MFMA GEMM (10.8 kHz live DCS dynamic curves + live CU clock and board power)**

![AMD MI308X 10.8 kHz DCS overview](docs/assets/example_amd_mi308x.png)

> `AMD MI308X (gfx942 · 80 Physical CUs)` · `gemm_mfma — 4,226.5 µs` · 532,480 events · 10.8 kHz observed live DCS curves (35 kernel samples). Hardware summary: **MFMA Active peak 62.8% / mean 55.9%**, **Effective MFMA mean 42.2%**, **DRAM BW peak 101.3% / mean 21.5%**, **Active CUs mean 96.3%**, **CU Clock mean 1,394 MHz (75% of boost)**, and **Board Power mean 225 W / 650 W**.

**Example 7: T-Head ZW-M890P Async GEMM (9.1 kHz Asight hardware curves + all 39 physical SMs)**

![T-Head ZW-M890P overview](docs/assets/example_ppu_zwm890p.png)

> `T-Head ZW-M890P (ppu1.5 · 39 Physical SMs)` · `gemm_async — 4,287.1 µs` · 258,048 events · 9.1 kHz observed hardware curves. Hardware summary: **Tensor Active peak 28.7% / mean 26.1%**, **Active CU mean 97.1%**, **DRAM read peak 19.0% / mean 13.6%**, and **Board Power 220 W / 950 W**.

**Example 8: Huawei Ascend 910B3 FP16 GEMM (3 MHz BIU Perf Cube curve + 20 AIC / 40 AIV decoupled-core view)**

![Huawei Ascend 910B3 3 MHz BIU Perf overview](docs/assets/example_ascend_910b3.png)

> `Huawei Ascend 910B3 (dav-c220 · 60 Physical AI Cores: 20 AIC + 40 AIV)` · `catlass_peak_gemm_910b3 — 1,997.8 µs` · 34,856 software events · kernel overhead **`+0.65%`** · **`280.4 TFLOPS` (95.1% peak)** · 5,999 BIU Perf samples at 3 MHz. **Panel A** aligns 3 MHz **AIC Cube peak 100.0% / mean 95.0%** (visibly resolving the `0–150 µs` initial warm-up ramp), 10 kHz **DRAM BW peak 14.9% / mean 11.6%**, 20 kHz **AI Core Clock 1,800 MHz (100% of boost)**, and DCMI **Board Power 93 W**; **Panel B** shows all 20 `AIC` cores active while 40 `AIV` cores remain idle for pure Cube GEMM, and **Panels C–D** (`AI Core 17 · Block 17`, `994.4–1035.5 µs` micro-zoom) expose individual `k_stage_issue` and `fixpipe_store_issue` stages.

**Example 9 · FlashAttention 4K on Ascend 910B3 (FP16 causal GQA)**

![FlashAttention overview showing 20 AIC and 40 AIV cores on Ascend 910B3](docs/assets/example_ascend_910b3_flash_attention_4k.png)

> `catlass_flash_attn_fp16` processes one sequence of 4,096 tokens with 32 query heads, 8 KV heads and a head dimension of 128. A single launch yielded 40,960 software intervals and 8,035 AIV samples. BIU samples every 300 cycles, a nominal **6 MHz** at 1,800 MHz. Separate timing runs measured **6.71%** kernel overhead. Outputs matched bit for bit.

**How do you read a gap at the end of a trace?** In the [tail comparison](docs/assets/example_ascend_910b3_flash_attention_tail.png), the earlier capture has 253 consecutive zero values followed by 207.375 µs without AIV samples. With single-launch capture and device-clock alignment, the last AIV sample falls within **0.157 µs** of the end of the software window. Each run starts at its own first software entry. Missing samples leave vector activity unknown.

**How to read the 4 panels in 30 seconds:**
- **Panel A (Top hardware curves + bottom summary card)**: Shows how busy the GPU hardware actually is over the exact same window (Tensor compute, HBM/DRAM memory bandwidth, active SMs, plus NVLink TX/RX on multi-GPU — sampled on primary GPU 0 at full rate by default), summarized in the peak/mean Hardware Summary card at the bottom.
- **Panel B (All-SM waterfall)**: Stacks every physical SM on one timeline using soft low-saturation stage hues and concurrency depth shading (plus a top CTA concurrency strip) so idle SM bands, load imbalance, or tail stragglers jump out immediately.
- **Panel C (Representative SM/CTA warp timeline)**: Shows each warp's role label, stage blocks, and async issue pins / in-flight depth; when multiple CTAs share one SM concurrently (e.g., 4×16 warps in SGLang Top-K), concurrent warps fold cleanly into CTA slots while Panel D unfolds one full CTA.
- **Panel D (On-demand automatic micro-zoom)**: Automatically unfolds a folded single CTA or zooms a dense inner-loop slice, linked across Panels A–C with magenta dashed markers; omitted cleanly when Panel C is already legible.

---

## 🧠 How It Works & Architecture

### Core Ideas in 3 Plain Answers

1. **Why can't traditional profilers show the in-kernel warp pipeline?**
   System tracers (`nsys`) draw each kernel launch as one solid bar without revealing warp-to-warp interaction inside it, while hardware counter profilers (`ncu`) rely on multi-pass kernel replay that can alter real asynchronous overlap and multi-GPU timing.
2. **How does WeaveProfiler capture an in-kernel timeline with zero repo edits and zero signature changes?**
   It copies your source into a temporary workspace, parses the syntax tree automatically to inject lightweight timer calls around declared regions, and maps a hidden record buffer at a fixed GPU virtual address before launch — so the kernel's parameter list never changes and your original repository stays untouched byte-for-byte.
3. **Why can you trust that measurement itself didn't distort the kernel?**
   Every profile builds both the uninstrumented original and the instrumented copy, runs alternating A/B comparisons, and enforces **5 automatic quality checks**: (1) bitwise identical math output (or user-approved tolerance), (2) zero dropped or unpaired records, (3) stable baseline timing with bounded instrumentation overhead, (4) preserved main compute instructions, and (5) preserved SM concurrency. Only runs that pass all five receive a tamper-evident `seal.json` (and non-blocking effects like extra register spills are explicitly flagged).

### Five-Layer Unidirectional Architecture & Extensibility

![WeaveProfiler Five-Layer Unidirectional Architecture](docs/assets/architecture_en.png)

| Layer | Role | Modules / Directories | Responsibility |
|---|---|---|---|
| **L1 Access** | User & agent interface | `integrations/{cli.py,mcp_server.py,install/}` | CLI commands, MCP tools, and bundled skill — argument parsing and delivery only, zero profiling logic |
| **L2 Orchestration** | End-to-end controller | `engine/{pipeline.py,doctor.py}` | Sequences isolated builds, A/B runs, validation, plotting, and sealing; read-only machine inspection (zero `sudo`) |
| **L3 Capabilities** | 7 isolated stations | `engine/{inject,runner,capture,decode,checks,export,seal}` | AST injection, isolated build/run, hardware capture, decoding, 5 checks, figure/Perfetto export, sealing — **no cross-imports** |
| **L4 Descriptions** | Schemas & adapters | `engine/formats/`, `engine/model.py`, `engine/frontends/`, `backends/`, `integrations/hosts/` | Shared data schemas isolating GPU models, kernel languages, and AI coding host specifics from the core engine |
| **L5 In-Kernel** | Minimal GPU runtime | `backends/runtimes/`, `runonce.py` | Zero-dependency GPU timer macros and fixed-address buffer mapping that keep kernel signatures untouched |

Three directories group tools, the fixed engine and device code. The five dependency layers are checked by `tests/unit/test_layering.py`. See [layout and hardware setup](docs/architecture.md).

---

## 📊 Cross-Agent 4 × 6 Open-Source Kernel Benchmark

On `NVIDIA Blackwell SM100 (152 SMs)`, four major AI coding agents received the **exact same 6-round prompt** and independently used WeaveProfiler with **zero source-repository modifications** across six production open-source kernel libraries (CUTLASS 4.x, SGLang Top-K, Marlin INT4, FlashMLA, FlashAttention Backward, and DeepGEMM MegaMoE EP4):

![WeaveProfiler 4x6 Cross-Agent Open-Source Kernel Benchmark](docs/assets/benchmark_4x6.png)

> Fair timing formula: `Net Active Time = (Round End − Prompt Start) − HTTP 429 rate-limit retries − Human prompt intervals`. Both **R1–R5 20/20 (100%)** and **R6 2/2 attempted** passed all five quality checks (bitwise output equivalence, full-SM Perfetto export, valid HMAC-SHA256 seal) with **0** target-repo edits.

| Model & Reasoning Setting | R1 CUTLASS 4.x | R2 SGLang Top-K | R3 Marlin INT4 | R4 FlashMLA | R5 FlashAttn Bwd | R6 DeepGEMM MegaMoE (4 GPUs) | R1–R5 Total |
|---|---|---|---|---|---|---|---|
| **#1 `gpt-6.3-astra`** `(effort: ultra)` | 23.6m (`+1.23%`, 8.3k) | 8.7m (`+9.96%`, 525k) | 9.3m (`+2.96%`, 15.6k) | 21.6m (`+4.17%`, 80.3k) | 13.5m (`+5.63%`, 606k) | `Not run (5/5 R1–R5)` | **76.6m** · 40 regions · 1.24M slices |
| **#2 `deepseek-v4.1-flash-1017`** `(thinking: adaptive, effort: max)` | 19.5m (`+0.26%`, 4.5k) | 11.2m (`+9.47%`, 786k) | 23.2m (`+7.91%`, 81.6k) | 26.9m (`-0.79%`, 5.0k) | 20.8m (`+1.16%`, 81.9k) | `code=0, +3.46%, 6 reg, 9.7k slices` (4×152 SM) | **101.6m** · 27 regions · 0.96M slices |
| **#3 `qwen4-max`** `(thinking: adaptive, effort: max)`\* | 31.8m (`+0.99%`, 9.1k) | 18.6m (`+6.39%`, 328k) | 17.8m (`+1.52%`, 19.3k) | 30.7m (`-1.26%`, 2.7k) | 14.7m (`+1.06%`, 32.8k) | `code=0, +3.78%, 2 reg*, 1.2k slices` (4×152 SM) | **113.6m** · 21 regions · 0.39M slices |
| **#4 `gemini-4-neon-xhigh`** `(extra high)` | 23.7m (`+1.87%`, 18.3k) | 15.8m (`+7.30%`, 360k) | 34.6m (`+7.33%`, 166k) | 26.3m (`+6.37%`, 164k) | 17.8m (`+8.55%`, 639k) | `Not run (5/5 R1–R5)` | **118.1m** · 56 regions · 1.35M slices |

\* Note: `qwen4-max` R1–R5 net active time excludes `63.2m` of `HTTP 429 rate-limit retries`; its R6 `2 reg*` result wrapped only outer-shell loops (304 events), transparently asterisked for granularity clarity. Parentheses show kernel-level overhead and exported Perfetto slices; per-round times are rounded to one decimal place, so their displayed sum may differ by `0.1m` from the exact unrounded total (e.g., `76.6m` / `118.1m`).

---

## 📈 Multi-Dimensional Time & Token Cost Breakdown (6 Models × 3 Kernel Tiers × 3 GPUs × Thinking Depth)

Beyond the 4 × 6 open-source benchmark above, we ran **92 zero-memory sandboxed breakdown runs** across **NVIDIA B300, NVIDIA H20, and AMD MI308X** spanning **GEMM, FlashAttention, and Persistent MegaMoE**, decomposing every run into **wall-clock time**, **output tokens (including thinking tokens)**, and **input tokens (with prompt-cache hit rates)**:

### Across 6 Frontier & Open Models (Fig 4B)

![6-Model Time and Token Breakdown](docs/assets/benchmark_4b_models.png)

> The deterministic 0-LLM backend (blue) takes a nearly constant **2m02s–2m42s** across all six models; end-to-end variance comes almost entirely from first-pass thinking and repair retries. `GPT-6.3-Astra` uses the fewest output tokens (**6.2k**), while `DeepSeek-V4.1` achieves the fastest overall median (**7m35s**, 8/9 sealed).

### Across 3 Kernel Tiers & Repair Retry Cost (Fig 4C)

![3-Kernel Tier and Repair Cost Breakdown](docs/assets/benchmark_4c_kernels.png)

> Persistent **MegaMoE** (**83%** sealed, **876k** input) does not burn more tokens than tight-inner-loop GEMM (50% sealed, 1.50M input). Triggering ≥1 repair retry adds **+32%** wall time (8m24s → 11m07s), **+33%** output tokens, and **1.85×** input tokens.

### Across 3 GPU Platforms with Fine Backend Decomposition (Fig 4D)

![3-Hardware Fine Backend Breakdown](docs/assets/benchmark_4d_hardware.png)

> Breaking down the deterministic backend shows AMD MI308X (10.8 kHz DCS) finishes in **41s–1m01s** and NVIDIA H20 / B300 (200 kHz `nsys`) in **1m25s–4m00s**, with all **5 blocking quality gates taking <4s (<2%)** across all three chips.

### Across Thinking Depth (`off / low / medium / max`, Fig 4E)

![Thinking Depth U-Shaped Breakdown](docs/assets/benchmark_4e_effort.png)

> Paired sweeps on AMD MegaMoE reveal a clear **U-shaped curve**: turning thinking `off` causes blind file loops blowing up to 20.15M input tokens (timeout), while `max` over-thinks; **`low / medium` hits the sweet spot**, saving **1.6×–1.8× wall time** and **2.0×–3.1× output tokens** across all five models.

### Contract Decoupling & 0-LLM Bottleneck Diagnosis Ablation Summary

| Real-Hardware Controlled Study | Compared Arms | Measured Result |
| --- | --- | --- |
| **Direct Source Editing vs Contract Split**<br>(AMD MI308X · 12 zero-memory cells) | Direct edits to `kernel.hip` vs `probe.json` split | Direct source editing passes only **58.3% (7/12)** (including broken compiles and 10× clock-unit bugs); on exact `(kernel, model)` pairs, contract decoupling raises pass rate to **100%**, cuts output tokens **4.23×** (`32.1k → 7.6k`), speeds up wall time **1.90×** (`7m32s → 3m58s`), with **0** target-repo edits |
| **Multi-Hardware Contract Split**<br>(B300 / H20 / MI308X · 17 exact pairs) | Unsplit vs 0.05s pre-pack + 1s static `plan` | Failure/timeout rate drops **35.3% → 5.9% (6.0× lower)**, output tokens **3.75×** lower, input tokens **1.90×** lower, wall time **1.72×** faster |
| **80-Session Closed-Loop Optimization Ablation**<br>(MI308X · 4 distinct atomic bottleneck kernels × 4 models) | `B0` runtime-only / `B1` `rocprofv3` / `B2` WP SW-only / `B3` raw SW+HW JSON / **`B4` + 0-LLM `diagnose`** | Feeding raw SW+HW JSON (`B3`) suffers signal overload (**37.5%** first-try hit, 0.94 wasted trials); adding 0-LLM deterministic bottleneck diagnosis & Exclusion Rules (`B4`, `weaveprof diagnose`) boosts first-try hit rate to **62.5% (+25 pp)**, raises first-try speedup to **3.99×**, and slashes wasted trials to **0.44 (↓2.27× vs B0, ↓2.14× vs B3)** |

> Together with the upcoming read-only `weaveprof diagnose <artifact_dir>` command (PR #173 / #174), sealed artifact directories yield auditable 0-LLM bottleneck diagnoses and Exclusion Rules before editing kernel code.

---

## 🛠️ Manual / CLI Reference & Developer Documentation

- [Manual Installation, CLI Reference & Environment Variables](docs/cli-advanced.md) (`docs/cli-advanced.md`)
- [Input/Output Schemas & Interface Reference](docs/ui.md) (`docs/ui.md`)
- [System Architecture Overview](docs/architecture.md) (`docs/architecture.md`)
- [Contributor & Coding Agent Guide](AGENTS.md) (`AGENTS.md`)
- [Single-GPU CUDA GEMM Quickstart Example](examples/quickstart-gemm/README.md) (`examples/quickstart-gemm/`)
- License: [Apache License 2.0](LICENSE)
