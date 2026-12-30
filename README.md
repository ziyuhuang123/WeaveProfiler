# WeaveProfiler

[English](README_EN.md)

**WeaveProfiler 把核内纳秒级时间线与硬件利用率、主频和功耗对齐。** 它在隔离的源码副本中插桩，通过六轮运行核对结果和测量开销，在同一时间轴上展示计算、等待和异步任务。使用 `weaveprof verify` 可根据 `seal.json` 核验产物与源文件。

| 维度 | Nsight Systems (`nsys`) | Nsight Compute (`ncu`) | **WeaveProfiler** |
|---|---|---|---|
| **核内可见性** | Kernel 级黑盒长条，看不到内部流水线 | 单核指令/内存汇总，无真实时间线 | **每条 Warp 阶段分工、等待并集与异步深度，同轴对齐高频硬件曲线** |
| **执行保真度** | 扰动低，但无核内细节 | 多轮重放，易改变真实异步与多卡节奏 | **单次真实录轨 + 六轮夹心门禁（输出 / SASS / 占用率 / 开销 / 覆盖）** |
| **源码侵入性** | 不改源码 | 不改源码 | **零改原仓库、零改函数签名**（隔离副本插桩 + 固定虚拟地址缓冲） |

---

## ⚡ 快速开始（AI Agent 一句话上手）

将本仓库（`https://github.com/ziyuhuang123/WeaveProfiler`）与目标算子仓库交给任意 AI Coding Agent（Claude Code、Codex、Antigravity、Cursor、Qwen Code 等），直接复制即可：

> 请先阅读 `https://github.com/ziyuhuang123/WeaveProfiler` 的文档与内置 Skill，安装后运行 `weaveprof doctor` 和 `weaveprof plan`，再剖析 `<目标仓库路径>` 中的 `<kernel 名称>`。**请保留目标仓库所有文件的原始内容。** 返回 `overview.png`、`summary.json` 中的关键阶段指标、`weaveprof verify` 核验结果，并结合时间线给出优化建议。

- 运行 `weaveprof plan --diff` 预览探针位置，`weaveprof profile` 完成采集，`weaveprof trace` 按需导出 Perfetto 轨迹。
- 手动安装与完整 CLI 见 [docs/cli-advanced.md](docs/cli-advanced.md)，Schema 参考见 [docs/ui.md](docs/ui.md)。

---

## 硬件支持

| 设备 | 探针输入 | 硬件与功耗采集 |
| --- | --- | --- |
| NVIDIA H20、B200、B300（SM80–SM103） | CUDA C++、闭源 `.sass`（NVBit） | Nsight Systems（最高 200 kHz）+ NVML 板级功耗 |
| AMD MI308X（`gfx942`） | HIP C++（`.hip`） | `rocprofv3` + 11 kHz DCS 动态硬件曲线（自动检测 `CAP_PERFMON`/`CAP_SYS_ADMIN`）+ `hwmon` 功耗 |
| 平头哥 ZW-M890P | CUDA C++ 兼容源码 | Asight 的 CU 活跃度、Tensor/FP32、DRAM 读写计数器 + `ppu-smi` 功耗 |
| 华为昇腾 910B3（`dav-c220`） | Ascend C（`.asc`） | `msprof` BIU Perf 默认 6 MHz（300 周期），采样缺失时以 3 MHz 重试一次。另采集 10 kHz `AIC_DAT_QOS` HBM 带宽、20 kHz AI Core 频率和 DCMI 板级功耗 |
| 华为昇腾 910B1（`dav-c220`） | Ascend C（`.asc`） | `msprof` `PipeUtilization`（100 Hz）+ 10 kHz `AIC_DAT_QOS` HBM 带宽 + DCMI 板级功耗 |

> **PPU 没有硬件曲线时**，先看 `weaveprof doctor` 的 `hardware.metric_set.gpm`。GPM 可能占用 Asight 需要的计数器，即使以 root 运行也会遇到。参见[按卡检查、暂停和恢复 GPM](docs/cli-advanced.md#ppu-gpm)。

> 扩展新卡/新厂商：同后端参照 [MI308X](src/weaveprof/backends/amd/mi308x.json) / [ZW-M890P](src/weaveprof/backends/ppu/zw_m890p.json) 添加配置；新厂商实现 [Vendor 接口](src/weaveprof/backends/base.py) 并在 [VENDORS](src/weaveprof/backends/__init__.py) 注册。

---

## 🔍 四家厂商的实机采集结果

- **Panel A** 在同一时间窗内展示计算利用率、内存带宽与板级功耗。支持时钟采集的设备还会显示实测主频。
- **Panel B / C / D（全卡瀑布 + 代表 SM/CTA + 按需放大）**：展示全物理 SM/CU 负载排布与各 Warp 计算/等待/异步深度细节。

**示例 1：NVIDIA B300 SM103 闭源 cuBLAS GEMM（200 kHz 硬件曲线 + 实时 SM 主频 + 板级功耗）**

![NVIDIA B300 cuBLAS 200kHz power and frequency overview](docs/assets/example_b300_cublas_power.png)

> `NVIDIA B300 (SM103 · 148 SMs)` · `78,473.9 µs` · NVBit 闭源二进制插桩 · 200 kHz 实采。软件 148/148 SM 全忙且原始 Tensor Active `98.0%`，但 Panel A 功耗与主频曲线直接捕获 **`t = 18 ms` 峰值 1,487 W 撞 1,100 W TDP 墙**、**SM 主频从 1,605 骤降至 1,146 MHz（56% Boost）**，真实 **Effective Tensor 仅 55.4%**。

**示例 2：AMD MI308X HIP MFMA GEMM（10.8 kHz 真动态 DCS + 实时 CU 主频与板级功耗）**

![AMD MI308X 10.8 kHz DCS overview](docs/assets/example_amd_mi308x.png)

> `AMD MI308X (gfx942 · 80 CUs)` · `4,226.5 µs` · 532,480 事件 · 10.8 kHz DCS（35 点）。MFMA Active 均值 55.9%、**Effective MFMA 均值 42.2%**（**CU 主频 1,394 MHz = 75% Boost**）、Active CUs 96.3%、**板级功耗 225 W / 650 W**。

**示例 3 · 昇腾 910B3 上的 4K FlashAttention（FP16 因果 GQA）**

![昇腾 910B3 上的 FlashAttention 全景图，展示 20 个 AIC 与 40 个 AIV 的协作](docs/assets/example_ascend_910b3_flash_attention_4k.png)

> `catlass_flash_attn_fp16` 处理一条 4,096 token 的序列，使用 32 个查询头、8 个 KV 头，头维度为 128。一次调用记录了 40,960 个软件区间和 8,035 个 AIV 硬件采样点。BIU 每 300 个周期采样一次，在 1,800 MHz 下标称 **6 MHz**。独立计时测得 kernel 插桩开销为 **6.71%**，插桩前后输出逐位一致。

**怎么看尾部的空白？** [放大对照图](docs/assets/example_ascend_910b3_flash_attention_tail.png)中的早期录制在 253 个连续零值之后还有 207.375 µs 缺少 AIV 采样。改用单次调用录制并按设备时钟对齐后，最后一个采样点距软件窗口结束约 **0.157 µs**。两次录制的时间轴分别从各自的首个软件入口开始。缺样区间无法用来判断向量核是否空闲。

<details>
<summary>展开查看昇腾 910B1、平头哥 ZW-M890P 和昇腾 910B3 的 GEMM 实测图</summary>

**示例 4 · 华为昇腾 910B1 CATLASS GEMM `18432³`**（`53,272.0 µs` · 522 万事件 · `+0.49%` 开销 · 10 kHz HBM 均值 31.0% + AIC Cube 66.8% + **AI Core 主频 1,850 MHz (100% Boost)** + **板级功耗 269 W**）
![Ascend 910B1 CATLASS 10 kHz HBM bandwidth, AI Core clock and board power overview](docs/assets/example_ascend_910b1_power.png)

**示例 5 · 平头哥 ZW-M890P 异步 GEMM**（`4,287.1 µs` · 258,048 事件 · 9.1 kHz Asight · Tensor Active 26.1%、Active CU 97.1%、**板级功耗 220 W / 950 W**）
![T-Head ZW-M890P overview](docs/assets/example_ppu_zwm890p.png)

**示例 6 · 昇腾 910B3 FP16 GEMM（本次采集为 3 MHz）**

![Huawei Ascend 910B3 3 MHz BIU Perf overview](docs/assets/example_ascend_910b3.png)

> `catlass_peak_gemm_910b3` 用时 1,997.8 µs，实测 **280.4 TFLOPS**（峰值的 95.1%），插桩开销 **0.65%**。本次以 **3 MHz** 采集了 5,999 个 BIU Perf 样本，同步记录 34,856 个软件事件。20 个 AIC 全部参与计算，40 个 AIV 保持空闲。Cube 利用率在前 150 µs 逐步上升，峰值 100.0%，均值 95.0%。DRAM 带宽均值为峰值的 11.6%，AI Core 主频 1,800 MHz，板级功耗 93 W。

</details>

---

## 📊 剖析成本拆解（4B–4E）与闭环优化实测

我们在 **NVIDIA B300 / H20 / AMD MI308X** 上围绕 **GEMM / FlashAttention / Persistent MegaMoE** 开展了 **92 组零记忆沙箱拆解基准**（拆解端到端耗时、输出/思考 Token、输入/缓存 Token），以及 **AMD 12 组直接改源码对照**与 **80 组闭环优化受控消融**：

### 按 6 大模型横向拆解（图 4B）

![6-Model Time and Token Breakdown](docs/assets/benchmark_4b_models.png)

> 0-LLM 确定性后端（蓝）在 6 款模型间恒定在 **2m02s–2m42s**；`GPT-6.3-Astra` 输出最省（**6.2k**），`DeepSeek-V4.1` 综合最快（**7m35s**，签封 8/9）。

### 按思考深度扫参（`off / low / medium / max`，图 4E）

![Thinking Depth U-Shaped Breakdown](docs/assets/benchmark_4e_effort.png)

> AMD MegaMoE 配对扫参呈典型 **U 型曲线**：关思考（`off`）暴涨至 20.15M 输入超时，最高档过度思考；**`low / medium` 为甜点**，5 模型立省 **1.6×–1.8× 耗时**与 **2.0×–3.1× 输出 Token**。

<details>
<summary>展开查看：按 3 类算子与打回重修代价拆解（图 4C）及 3 硬件后端细拆（图 4D）</summary>

**图 4C · 3 档算子复杂度与打回重修代价**：MegaMoE（签封 83%，输入 876k）反而省于紧内循环 GEMM（50%，1.50M）；触发 ≥1 次重修使总耗时 +32%、输入暴涨 1.85×。
![3-Kernel Tier and Repair Cost Breakdown](docs/assets/benchmark_4c_kernels.png)

**图 4D · 3 款 GPU 确定性后端细拆**：MI308X（10.8 kHz DCS）后端仅 41s–1m01s，H20/B300（200 kHz `nsys`）为 1m25s–4m00s；三款芯片 **5 道质检门禁均 <4s（<2%）**。
![3-Hardware Fine Backend Breakdown](docs/assets/benchmark_4d_hardware.png)

</details>

### 职责拆分与 0-LLM 瓶颈诊断消融摘要

| 真机对照实验 | 对比组 | 核心实测结果 |
| --- | --- | --- |
| **直接改源码 vs 声明契约拆分**<br>（MI308X · 12 组零记忆） | 直改 `kernel.hip` vs `probe.json` 拆分 | 直改源码仅过 **58.3% (7/12)**（含编译失败与 10× 时钟错）；精确配对下拆分后通过率 **100%**、输出 Token 省 **4.23×**（`32.1k → 7.6k`）、耗时快 **1.90×**，且 **0 改原仓** |
| **多硬件职责拆分**<br>（B300/H20/MI308X · 17 组配对） | 未拆分 vs 0.05s 备料 + 1s 静态验错 | 失败率 **35.3% → 5.9%（降 6.0×）**、输出省 **3.75×**、输入省 **1.90×**、耗时快 **1.72×** |
| **80 组闭环优化受控消融**<br>（MI308X · 4 类原子瓶颈 × 4 模型） | `B0` 仅耗时 / `B1` `rocprofv3` / `B2` 纯软 / `B3` 原始 SW+HW JSON / **`B4` + 0-LLM `diagnose`** | 原始软硬 JSON 直接喂模型（`B3`）因信号过载仅 37.5% 首试命中（0.94 无效试错）；叠加 0-LLM 确定性诊断与反证规则（`B4`）后首试命中飙升至 **62.5%（+25 pp）**、首试加速 **3.99×**、无效试错降至 **0.44 次（↓2.27× vs B0、↓2.14× vs B3）** |

---

## 🧠 五层单向架构与开发文档

![WeaveProfiler 五层单向架构图](docs/assets/architecture_zh.png)

核心引擎按 **L1 入口 → L2 编排 → L3 独立能力（含 `diagnose`，严禁互调）→ L4 协议与硬件适配 → L5 核内无锁计时器** 分层，由 `tests/unit/test_layering.py` 强制校验。

- [手动安装、CLI 与环境变量手册](docs/cli-advanced.md) · [Schema 参考](docs/ui.md) · [架构与硬件扩展](docs/architecture.md) · [贡献者指南](AGENTS.md) · [CUDA GEMM 快速示例](examples/quickstart-gemm/README.md) · [Apache-2.0](LICENSE)
