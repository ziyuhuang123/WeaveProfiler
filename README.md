# WeaveProfiler

[English](README_EN.md)

**让 AI 助手与 GPU 开发者一眼看透 GPU Kernel 内部的纳秒级时间线剖析工具** — **完全不改你的原仓库代码**，把一个 GPU Kernel 内部不同线程束（Warp）什么时候在算、什么时候在等、到底在等谁，以及同一时刻显卡的硬件利用率曲线画在同一张纳秒级时间线上；并通过五道自动质检门禁，确保测量本身没算错、没拖慢、没失真。

| 维度 | Nsight Systems (`nsys`) | Nsight Compute (`ncu`) | **WeaveProfiler** |
|---|---|---|---|
| **能看到什么** | 整个 Kernel 表现为一条黑盒长条，看不到内部流水线 | 单个 Kernel 的指令/内存汇总指标，没有真实时间线 | **Kernel 内部每条 Warp 的角色分工、计算/等待阶段与异步流水深度，同屏对齐高频硬件利用率曲线** |
| **对异步节奏的影响** | 几乎无影响，但缺乏核内细节 | 需多次重放 Kernel，容易改变真实异步重叠与多卡通信节奏 | **不靠重放，直接记录真实执行时间线，并自动对照原版核验偏差** |
| **是否需要改源码** | 不需要 | 不需要 | **不需要**（自动复制临时副本插桩，原仓库一字节不动） |

---

## ⚡ 快速开始：用你的 AI Agent 一句话上手

你不需要先背命令或手写配置文件。只要把本仓库（`https://github.com/ziyuhuang123/WeaveProfiler`）和你的目标算子仓库交给常用的 AI Coding Agent（**Claude Code、Codex、Antigravity、Cursor、Qwen Code** 等），直接复制下面任一 Prompt 即可：

### 范例 1：单卡 CUDA 算子入门剖析

> 请先阅读 `https://github.com/ziyuhuang123/WeaveProfiler` 里的文档与内置 Skill，在我的 GPU 环境中安装 WeaveProfiler。先做一次只读环境体检并离线预检探针位置，然后**在不修改目标算子仓库任何文件的前提下**，剖析 `<目标仓库路径>` 中的 `<kernel 名称>`，找出主要耗时和等待瓶颈，最后把 `overview.png`、关键数据摘要以及 `seal.json` 的验签结论发给我。

### 范例 2：多卡 / 异步流水线复杂算子剖析

> 请使用 WeaveProfiler 剖析 `<目标仓库路径>` 中的 `<kernel 名称>`（不要改动原仓库）。请结合源码为不同分工的 Warp 命名清晰的角色（如加载 / 计算 / 归约），标注关键的异步发射与等待点，按默认主卡满速高频模式采集硬件利用率曲线，帮我定位是什么等待拖慢了整体流水线。

### 范例 3：事后只读验签 & 按需导出指定 SM 的 Perfetto 轨迹

> 请用 WeaveProfiler 对已有产物目录 `<artifact 目录>` 和源码目录 `<source 目录>` 做一次只读防篡改验签；确认通过后，从保存的原始记录中导出 SM `<如 3,17>` 的 `.perfetto-trace.gz` 到产物目录外，方便我拖进 `ui.perfetto.dev` 缩放查看。

**Agent 在后台会自动帮你完成哪些事，你需要关注什么？**
- **自动体检与 1 秒离线预检**：Agent 会先只读检查 GPU 型号、硬件计数器权限与编译工具（绝不悄悄提权），在上卡前先离线校验探针行号是否合法，避免白占 GPU 时间。
- **自动隔离剖析与迭代**：Agent 准备独立输入目录并驱动 WeaveProfiler 在临时副本上编译、对照实测与质检；如果探针放得太密导致开销偏高，Agent 会根据结构化反馈自动调整后重跑。
- **你只需要审核结论**：验收时只看最终状态码是否通过、阅读 `overview.png` 直观判断瓶颈，并确认 `seal.json` 验签有效即可。如需手动安装或 CLI 进阶用法，请参阅 [docs/cli-advanced.md](docs/cli-advanced.md)。

---

## 硬件支持与扩展

| 设备 | 探针输入 | 硬件采集 |
| --- | --- | --- |
| NVIDIA H20、B200、B300（SM80–SM103） | CUDA C++、闭源 `.sass`（NVBit） | Nsight Systems（最高 200 kHz）+ NVML 板级功耗 |
| AMD MI308X（`gfx942`） | HIP C++（`.hip`） | `rocprofv3` + 11 kHz DCS 动态硬件曲线（自动检测 `CAP_PERFMON`/`CAP_SYS_ADMIN`）+ `hwmon` 功耗 |
| 平头哥 ZW-M890P | CUDA C++ 兼容源码 | Asight 的 CU 活跃度、Tensor/FP32、DRAM 读写计数器 + `ppu-smi` 功耗 |
| 华为昇腾 910B3（`dav-c220`） | Ascend C（`.asc`） | `msprof` BIU Perf 默认 6 MHz（300 周期），采样缺失时以 3 MHz 重试一次。另采集 10 kHz `AIC_DAT_QOS` HBM 带宽、20 kHz AI Core 频率和 DCMI 板级功耗 |
| 华为昇腾 910B1（`dav-c220`） | Ascend C（`.asc`） | `msprof` `PipeUtilization`（100 Hz）+ 10 kHz `AIC_DAT_QOS` HBM 带宽 + DCMI 板级功耗 |

先运行 `weaveprof doctor` 检查设备和工具；对闭源 `.sass` 可先用 `weaveprof inspect` 离线提取控制流骨架与合法候选区。模型根据源码写 `probe.json`，项目用 `run.json` 指定构建与运行命令。`weaveprof plan --diff` 预览改动，`weaveprof profile` 在隔离副本中完成插桩、六次运行、输出核对、采样对齐、绘图与签封；跨版本性能回归核验可运行 `weaveprof gate` 检查封签、探针对应关系与降频状态（输出 `pass` / `block` / `retest` / `inconclusive`）。无法核验插桩后二进制的运行不会生成已签封报告。

同一后端的新型号可参照 [MI308X](src/weaveprof/backends/amd/mi308x.json) 和 [ZW-M890P](src/weaveprof/backends/ppu/zw_m890p.json) 添加配置，先用 `WEAVEPROF_PLATFORM_FILE` 指定本地 JSON 验证。新厂商需实现 [Vendor 接口](src/weaveprof/backends/base.py) 并在 [VENDORS](src/weaveprof/backends/__init__.py) 注册。如果源语言或设备记录方式变化，再扩展 `engine/frontends/`、`backends/runtimes/` 或 `runonce.py`。

## 🔍 真实开源算子效果图（30 秒看懂这 4 个面板）

下面 4 张图全部由 WeaveProfiler 在真实 GPU（单卡 `NVIDIA Blackwell SM100 (152 SMs)` 与 4 卡 `NVIDIA Hopper H20 (78 SMs/GPU)`）上直接产出，原算子仓库零改动，全部通过五道自动质检（**0 寄存器溢出**）并完成防篡改封签；多卡场景默认仅采集主卡（GPU 0）满频硬件曲线，避免多卡同时采样互相干扰：

**示例 1：SGLang DeepSeek Top-K（并发槽折叠 + Panel D 展开单 CTA 全部 16 条 Warp + 零 Tensor 标量核特征）**

![SGLang DeepSeek Top-K overview](docs/assets/example_sglang_topk.png)

> `NVIDIA Blackwell SM100 (152 SMs)` · `deepseek_v4_topk_transform_kernel — 496.8 µs` · 255,648 条事件 · 核开销 **`+3.64%`** · 0 溢出。**Panel C**（SM 88）将并发驻留的 `8 CTAs in 4 slots`（4×16 条并发 Warp）折叠为 4 条槽位，**Panel D**（`CTA 234`，`0.0–235.9 µs`）自动展开单 CTA 全部 16 条 Worker Warp 的直方图/筛选/回写细节；硬件汇总清晰印证标量核特征：**DRAM 带宽峰值 76.0% / 均值 40.2%**、**SM 活跃均值 97.7%**、**Tensor Active 0.0%（无矩阵计算）**。

**示例 2：FlashAttention-2 反向传播（完整 4 面板 A–D，直观捕获因果长尾与 32 轮内循环节拍）**

![FlashAttention-2 Backward overview](docs/assets/example_fabwd.png)

> `NVIDIA Blackwell SM100 (152 SMs)` · `flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel — 639.1 µs` · 327,168 条事件 · 核开销 **`+6.50%`** · 0 溢出。**Panel A/B** 直观呈现因果注意力在 `300 µs` 后的长尾拖尾及同步跌落的 SM Active 台阶；**Panel C** 展示 SM 2 · CTA 16 全程，**Panel D**（`72.7–221.7 µs` 局部放大）清晰露出 Tile 边界的 prologue/epilogue 与两阶段交替计算节拍；硬件汇总：**Tensor Active 峰值 61.0% / 均值 35.3%**、**DRAM 带宽峰值 41.0% / 均值 18.3%**、**SM 活跃均值 62.9%**。

**示例 3：4× Hopper H20 DeepGEMM MegaMoE（多卡默认主卡 200 kHz 五曲线 + NVLink 通信峰值精准对齐）**

![4x H20 DeepGEMM MegaMoE overview](docs/assets/example_megamoe_h20.png)

> `4× NVIDIA Hopper H20 (78 SMs/GPU)` · `sm90_fp8_mega_moe_l1_impl — 358.0 µs` · 196,526 条事件 · 核开销 **`+7.11%`** · 0 溢出。默认主卡满频采样（`GPU 0 of 4, 200 kHz, 72 samples`）同步绘制 5 条硬件曲线：**NVLink TX/RX 双向峰值 21.0%** 在 `t ≈ 31 µs` 精准对应 `dispatch_sync` 阶段，**DRAM 带宽峰值 93.0% / 均值 76.3%**、**Tensor Active ×4 峰值 24.0% / 均值 16.7%**、**SM 活跃均值 96.6%**；**Panel C**（SM 50 · CTA 36）清晰呈现 12 条 Warp 的 5 角色分工（`dispatch` / `loader_a` / `loader_b` / `math_wg0` / `math_wg1`）与绿色异步发射针。

**示例 4：CUTLASS 4.x Blackwell FP16 2-SM UMMA GEMM（8-Warp 专业化流水 + 露出 8 个空闲 SM 空带）**

![CUTLASS 4.x Blackwell FP16 GEMM overview](docs/assets/example_cutlass.png)

> `NVIDIA Blackwell SM100 (152 SMs)` · `device_kernel — 195.2 µs` · 106,092 条事件 · 核开销 **`+7.62%`** · 0 溢出。**Panel B** 显示 144/152 个 SM 活跃（清晰露出 8 个空闲 SM 的白色空带）与 14 轮规则主循环波次；**Panel C**（SM 8 · CTA 8）完整呈现 8 条 Warp 的专业化分工（`mma`、`sched`、`main_load`、`idle`、`epilogue` 8-subtile 存储及绿色异步发射针与在途深度）；硬件汇总：**Tensor Active 峰值 85.0% / 均值 71.4%**、**DRAM 带宽峰值 60.0% / 均值 24.8%**、**SM 活跃均值 91.5%**。

### 多卡 5 层钻取 & 跨厂商（AMD / PPU / 昇腾）真机实测

**示例 5：4× NVIDIA B300 SM103 MoE Sharded GEMM（5 面板严格自顶向下：全 4 卡偏斜 → 主卡 200.3 kHz 曲线 → 148 SM → 单 SM → 微秒放大）**

![4x B300 SM103 multi-GPU 5-panel overview](docs/assets/example_b300_multigpu.png)

> `4× NVIDIA B300 (SM103 · 148 SMs)` · `moe_sharded_gemm — 2,404.8 µs` · 2,129,920 条事件 · 200.3 kHz 实采硬件曲线。**Panel A** 同轴对比 4 张卡的跨卡偏斜（`1.33×`，最快 `2,404.8 µs` vs 最慢 `3,189.9 µs`，`Δ 785.1 µs`）；**Panel B** 展示 GPU 0 硬件曲线、SM 实时主频（均值 `1,905 MHz`，达 Boost 94%）与板级功耗（`228 W / 1,100 W`）；**Panel C–E** 逐层下钻至全 148 SM、SM 12 串行链与 32 轮稳态微秒放大窗。

**示例 6：AMD MI308X HIP MFMA GEMM（10.8 kHz 真动态 DCS 硬件曲线 + 实时 CU 主频与功耗）**

![AMD MI308X 10.8 kHz DCS overview](docs/assets/example_amd_mi308x.png)

> `AMD MI308X (gfx942 · 80 Physical CUs)` · `gemm_mfma — 4,226.5 µs` · 532,480 条事件 · 10.8 kHz 实时 DCS 硬件曲线（35 采样点）。硬件汇总：**MFMA Active 峰值 62.8% / 均值 55.9%**、**Effective MFMA 均值 42.2%**、**DRAM 带宽峰值 101.3% / 均值 21.5%**、**Active CUs 均值 96.3%**、**CU 主频均值 1,394 MHz（75% Boost）**、**板级功耗均值 225 W / 650 W**。

**示例 7：平头哥 ZW-M890P 异步 GEMM（9.1 kHz Asight 硬件曲线 + 39 物理 SM 全景）**

![T-Head ZW-M890P overview](docs/assets/example_ppu_zwm890p.png)

> `T-Head ZW-M890P (ppu1.5 · 39 Physical SMs)` · `gemm_async — 4,287.1 µs` · 258,048 条事件 · 9.1 kHz 实采硬件曲线。硬件汇总：**Tensor Active 峰值 28.7% / 均值 26.1%**、**Active CU 均值 97.1%**、**DRAM 读峰值 19.0% / 均值 13.6%**、**板级功耗 220 W / 950 W**。

**示例 8：华为昇腾 910B3 FP16 GEMM（3 MHz BIU Perf 矩阵核曲线 + 20 AIC / 40 AIV 分离架构全景）**

![Huawei Ascend 910B3 3 MHz BIU Perf overview](docs/assets/example_ascend_910b3.png)

> `Huawei Ascend 910B3 (dav-c220 · 60 Physical AI Cores: 20 AIC + 40 AIV)` · `catlass_peak_gemm_910b3 — 1,997.8 µs` · 34,856 条软件事件 · 核开销 **`+0.65%`** · 实测 **`280.4 TFLOPS`（95.1% 峰值）** · 5,999 点 3 MHz BIU Perf 硬件采样。**Panel A** 同轴呈现 3 MHz **AIC Cube 峰值 100.0% / 均值 95.0%**（清晰捕获 `0–150 µs` 初始预热爬坡阶段）、10 kHz **DRAM 带宽峰值 14.9% / 均值 11.6%**、20 kHz **AI Core 主频 1,800 MHz（100% Boost）**与 DCMI **板级功耗 93 W**；**Panel B** 直观展示 20 个 `AIC` 满载而 40 个 `AIV` 空闲的分离架构特征，**Panel C–D**（`AI Core 17 · Block 17`，`994.4–1035.5 µs` 局部放大）精确解析 `k_stage_issue` 与 `fixpipe_store_issue` 稳态节拍。

**示例 9 · 昇腾 910B3 上的 4K FlashAttention（FP16 因果 GQA）**

![昇腾 910B3 上的 FlashAttention 全景图，展示 20 个 AIC 与 40 个 AIV 的协作](docs/assets/example_ascend_910b3_flash_attention_4k.png)

> `catlass_flash_attn_fp16` 处理一条 4,096 token 的序列，使用 32 个查询头、8 个 KV 头，头维度为 128。一次调用记录了 40,960 个软件区间和 8,035 个 AIV 硬件采样点。BIU 每 300 个周期采样一次，在 1,800 MHz 下标称 **6 MHz**。独立计时测得 kernel 插桩开销为 **6.71%**，插桩前后输出逐位一致。

**怎么看尾部的空白？** [放大对照图](docs/assets/example_ascend_910b3_flash_attention_tail.png)中的早期录制在 253 个连续零值之后还有 207.375 µs 缺少 AIV 采样。改用单次调用录制并按设备时钟对齐后，最后一个采样点距软件窗口结束约 **0.157 µs**。两次录制的时间轴分别从各自的首个软件入口开始。缺样区间无法用来判断向量核是否空闲。

**30 秒读懂 4 个面板：**
- **Panel A（顶部硬件曲线 + 底部汇总卡片）**：同一时间窗口内，显卡到底忙不忙（Tensor 计算、HBM/DRAM 显存带宽、活跃 SM 占比，多卡含 NVLink TX/RX；多卡默认仅采主卡 GPU 0 满频曲线），底部硬件汇总卡片直接给出峰值与均值。
- **Panel B（全卡瀑布图）**：把整张显卡所有物理 SM 的任务排布叠在一屏，采用柔和低饱和阶段色块加并发深浅编码（顶部附并发 CTA 数曲线），一眼揪出空闲 SM 空带、负载不均或尾部拖尾。
- **Panel C（代表性 SM/CTA 的 Warp 分工）**：展示典型 SM/CTA 上每条 Warp 的角色名、各阶段色块与异步发射针/在途深度；当单 SM 并发驻留多个 CTA（如 4×16 条并发 Warp）时，自动按并发槽折叠，把单 CTA 全部 Warp 细节交给 Panel D 展开。
- **Panel D（按需自动局部放大窗）**：当单 SM 并发 CTA 较多或核内循环过密时，自动展开单个代表性 CTA 或放大最拥挤的局部切片，并用洋红虚线与 Panel A–C 联动定位；结构已清晰可见的核则自动省略，保持版面干净。

---

## 🧠 工作原理与架构设计

### 3 个问题讲透核心原理

1. **为什么常见剖析器看不到核内流水线？**
   系统级工具（如 `nsys`）只把一次 Kernel 启动记作一条完整的黑盒长条，看不到里面不同 Warp 的协作；指令级工具（如 `ncu`）依赖多次重放收集计数器，容易打乱真实异步重叠与多卡同步节奏。
2. **怎么做到零改原仓库、零改函数签名，却拿到核内时间线？**
   WeaveProfiler 会自动把你的源码复制到隔离临时目录，通过语法树分析在指定代码段首尾插入极轻量的计时语句；运行前在显存固定虚拟地址预留一块隐形记录区，因此**完全不需要修改 Kernel 的参数列表或函数签名**，你的原仓库连一个字节都不会被改动。
3. **为什么敢相信这些数字没有被“测量行为本身”毁掉？**
   每次剖析都会自动编译“原版”和“插桩版”并交替多趟实测对照，强制闯过 **5 道自动质检门禁**：① 数学输出逐位一致（或满足用户显式批准的容差）、② 记录零丢失零未配对、③ 原版自身耗时稳定且插桩耗时开销受控、④ 核心计算指令未被编译器改变形、⑤ SM 并发占用率未下降。全部通过后才写入防篡改数字封签 `seal.json`（寄存器溢出等非阻断变化也会如实标星提示）。

### 五层单向架构与可扩展性

![WeaveProfiler 五层单向架构图](docs/assets/architecture_zh.png)

| 层级 | 通俗角色 | 目录 / 模块 | 一句话职责 |
|---|---|---|---|
| **L1 入口层** | 对外窗口（Access） | `integrations/{cli.py,mcp_server.py,install/}` | 提供 CLI、MCP 工具与内置 Skill，只管收发参数与结果，不含剖析逻辑 |
| **L2 编排层** | 总控调度（Orchestration） | `engine/{pipeline.py,doctor.py}` | 串联隔离构建、对照实测、质检出图与封签；只读体检机器环境（永不提权） |
| **L3 能力层** | 7 个独立工位（Capabilities） | `engine/{inject,runner,capture,decode,checks,export,seal}` | 插桩、构建运行、硬件采集、解码、质检、出图/Perfetto 与封签，**彼此严禁互调** |
| **L4 适配层** | 硬件/语言/宿主协议（Descriptions） | `engine/formats/`, `engine/model.py`, `engine/frontends/`, `backends/`, `integrations/hosts/` | 统一数据协议，把显卡差异、算子语言与 AI 助手配置全部隔离在此层 |
| **L5 核内层** | 极简计时器（In-Kernel） | `backends/runtimes/`, `runonce.py` | 零外部依赖的 GPU 核内计时宏与隐形缓冲映射，不改动被测 Kernel 签名 |

源代码按工具、固定引擎、硬件分成三个目录，五层依赖规则由 `tests/unit/test_layering.py` 检查。详见[目录结构和新增硬件步骤](docs/architecture.md)。

---

## 📊 跨 Agent 4 × 6 开源算子基准实测

我们在 `NVIDIA Blackwell SM100 (152 SMs)` 上，使用**完全相同的 6 关 Prompt**，让四大主流 AI Coding Agent 在**零修改目标源码仓库**的前提下独立使用 WeaveProfiler 挑战 6 大主流开源算子库（CUTLASS 4.x、SGLang Top-K、Marlin INT4、FlashMLA、FlashAttention Backward、DeepGEMM MegaMoE EP4）：

![WeaveProfiler 4x6 Cross-Agent Open-Source Kernel Benchmark](docs/assets/benchmark_4x6.png)

> 公平去噪计时口径：`Net Active Time = (回合结束 − 发送 Prompt) − HTTP 429 rate-limit retries − 人工输入间隔`。**R1–R5 共 20/20（100%）** 与 **R6 2/2 attempted** 全部通过五道质检门禁（逐位输出一致、全 SM 导出 Perfetto、HMAC-SHA256 封签通过），目标算子源码仓污染次数为 **0**。

| 模型与思考配置 | R1 CUTLASS 4.x | R2 SGLang Top-K | R3 Marlin INT4 | R4 FlashMLA | R5 FlashAttn Bwd | R6 DeepGEMM MegaMoE (4 GPUs) | R1–R5 合计 |
|---|---|---|---|---|---|---|---|
| **#1 `gpt-6.3-astra`** `(effort: ultra)` | 23.6m (`+1.23%`, 8.3k) | 8.7m (`+9.96%`, 525k) | 9.3m (`+2.96%`, 15.6k) | 21.6m (`+4.17%`, 80.3k) | 13.5m (`+5.63%`, 606k) | `Not run (5/5 R1–R5)` | **76.6m** · 40 区段 · 1.24M slices |
| **#2 `deepseek-v4.1-flash-1017`** `(thinking: adaptive, effort: max)` | 19.5m (`+0.26%`, 4.5k) | 11.2m (`+9.47%`, 786k) | 23.2m (`+7.91%`, 81.6k) | 26.9m (`-0.79%`, 5.0k) | 20.8m (`+1.16%`, 81.9k) | `code=0, +3.46%, 6 reg, 9.7k slices` (4×152 SM) | **101.6m** · 27 区段 · 0.96M slices |
| **#3 `qwen4-max`** `(thinking: adaptive, effort: max)`\* | 31.8m (`+0.99%`, 9.1k) | 18.6m (`+6.39%`, 328k) | 17.8m (`+1.52%`, 19.3k) | 30.7m (`-1.26%`, 2.7k) | 14.7m (`+1.06%`, 32.8k) | `code=0, +3.78%, 2 reg*, 1.2k slices` (4×152 SM) | **113.6m** · 21 区段 · 0.39M slices |
| **#4 `gemini-4-neon-xhigh`** `(extra high)` | 23.7m (`+1.87%`, 18.3k) | 15.8m (`+7.30%`, 360k) | 34.6m (`+7.33%`, 166k) | 26.3m (`+6.37%`, 164k) | 17.8m (`+8.55%`, 639k) | `Not run (5/5 R1–R5)` | **118.1m** · 56 区段 · 1.35M slices |

\* 注：`qwen4-max` 的 R1–R5 净耗时已剔除 `63.2m` 的 `HTTP 429 rate-limit retries`；其 R6 的 `2 reg*` 仅包裹外层主循环（304 条事件，外层包壳粒度），已透明加星标明。括号内分别为核级实测开销与 Perfetto 导出切片数；各单轮耗时保留一位小数，因四舍五入，单轮之和与未舍入精确总净耗时（如 `76.6m` / `118.1m`）可能相差 `0.1m`。

---

## 📈 多维剖析耗时与 Token 成本拆解（6 大模型 × 3 类算子 × 3 款硬件 × 思考深度）

除上述 4 × 6 开源算子基准外，我们还在 **NVIDIA B300 / NVIDIA H20 / AMD MI308X** 三款真机上，围绕 **GEMM / FlashAttention / Persistent MegaMoE** 三档算子开展了 **92 组零记忆沙箱拆解基准**（横向拆解**端到端耗时**、**输出 Token（含思考链）**与**输入 Token（含缓存命中率）**）：

### 按 6 大模型横向对比（图 4B）

![6-Model Time and Token Breakdown](docs/assets/benchmark_4b_models.png)

> 确定性后端引擎（0 LLM，蓝色）耗时在 6 款模型间几乎恒定（2m02s–2m42s）；端到端差异主要来自模型首轮思考与打回重修。`GPT-6.3-Astra` 输出 Token 最省（**6.2k**），`DeepSeek-V4.1` 综合端到端最快（**7m35s**，签封 8/9）。

### 按 3 类算子复杂度与打回重修代价拆解（图 4C）

![3-Kernel Tier and Repair Cost Breakdown](docs/assets/benchmark_4c_kernels.png)

> Persistent **MegaMoE**（签封率 **83%**，均值输入 **876k**）并未比普通紧内循环 GEMM（签封率 50%，输入 1.50M）烧更多 Token；触发 ≥1 次打回重修会使总耗时 **+32%**（8m24s → 11m07s）、输出 Token **+33%**、总输入暴涨 **1.85×**。

### 按 3 款 GPU 硬件细拆确定性后端（图 4D）

![3-Hardware Fine Backend Breakdown](docs/assets/benchmark_4d_hardware.png)

> 细拆 0-LLM 后端后可见：AMD MI308X（10.8 kHz DCS）后端仅需 **41s–1m01s**，NVIDIA H20 / B300（200 kHz `nsys`）后端为 **1m25s–4m00s**，且三款芯片的 **5 道自动质检门禁耗时均 <4s（<2%）**。

### 按思考深度扫参（`off / low / medium / max`，图 4E）

![Thinking Depth U-Shaped Breakdown](docs/assets/benchmark_4e_effort.png)

> 在 AMD MegaMoE 同算子配对扫参中呈现明显 **U 型曲线**：关闭思考（`off`）会因盲目翻代码暴涨至 20.15M 输入超时；最高档存在过度思考；**`low / medium` 处于最优甜点**，5 款模型全部立省 **1.6×–1.8× 耗时**与 **2.0×–3.1× 输出 Token**。

### 职责拆分与 0-LLM 确定性瓶颈诊断实测摘要

| 实机对照实验 | 对比组 | 核心实测结果 |
| --- | --- | --- |
| **直接改源码 vs 声明契约拆分**<br>（AMD MI308X · 12 组零记忆） | 模型直改 `kernel.hip` vs `probe.json` 拆分 | 直改源码通过率仅 **58.3% (7/12)**（含编译失败与 10× 时钟换算错）；同算子同模型配对下，职责拆分将通过率拉升至 **100%**，输出 Token 省 **4.23×**（`32.1k → 7.6k`），耗时快 **1.90×**（`7m32s → 3m58s`），且 **0 改动原仓库** |
| **多硬件职责拆分**<br>（B300/H20/MI308X · 17 组配对） | 未拆分 vs 0.05s 前置备料 + 1s 静态验错 | 失败/超时率 **35.3% → 5.9%（降 6.0×）**，输出 Token 省 **3.75×**，总输入省 **1.90×**，端到端快 **1.72×** |
| **80 组闭环优化受控消融**<br>（MI308X · 4 类瓶颈原子算子 × 4 模型） | `B0` 仅耗时 / `B1` `rocprofv3` / `B2` 纯软 / `B3` 软硬原始 JSON / **`B4` + 0-LLM `diagnose`** | 原始软硬 JSON 直接喂模型（`B3`）反因信号过载降到 37.5% 首试命中（0.94 无效试错）；叠加确定性瓶颈诊断与反证规则（`B4`，`weaveprof diagnose`）后首试命中率飙升至 **62.5%（+25 pp）**、首试加速 **3.99×**、无效试错降至 **0.44 次（↓2.27× vs B0、↓2.14× vs B3）** |

> 配合即将合入的只读命令 `weaveprof diagnose <artifact_dir>`（PR #173 / #174），可在验签通过的产物目录上零 LLM 产出结构化瓶颈诊断与反证排除报告。

---

## 🛠️ 手动 / CLI 高级用法与开发文档

- [高级手动安装、CLI 命令与环境变量手册](docs/cli-advanced.md)（`docs/cli-advanced.md`）
- [输入输出 Schema 与接口完整参考](docs/ui.md)（`docs/ui.md`）
- [系统架构说明](docs/architecture.md)（`docs/architecture.md`）
- [贡献者与 Coding Agent 工程指南](AGENTS.md)（`AGENTS.md`）
- [单卡 CUDA GEMM 快速示例](examples/quickstart-gemm/README.md)（`examples/quickstart-gemm/`）
- 许可证：[Apache License 2.0](LICENSE)
