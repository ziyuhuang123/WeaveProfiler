# WeaveProfiler

[English](README_EN.md)

**零改动原仓库的 GPU Kernel 核内纳秒级时间线剖析与 0-LLM 瓶颈诊断工具** — 自动在隔离副本上插桩并运行六轮对照实测，把 Kernel 内部每条 Warp 的计算/等待阶段、异步在途深度与同一时刻的高频硬件利用率、主频和功耗画在同一张时间线上；通过自动失真门禁后写入防篡改 `seal.json`，并可由只读命令 `weaveprof diagnose` 零 LLM 产出带反证排除规则的结构化瓶颈诊断。

| 维度 | Nsight Systems (`nsys`) | Nsight Compute (`ncu`) | **WeaveProfiler** |
|---|---|---|---|
| **核内可见性** | Kernel 级黑盒长条，看不到内部流水线 | 单核指令/内存汇总，无真实时间线 | **每条 Warp 阶段分工、等待并集与异步深度，同轴对齐高频硬件曲线** |
| **执行保真度** | 扰动低，但无核内细节 | 多轮重放，易改变真实异步与多卡节奏 | **单次真实录轨 + 六轮夹心门禁（输出 / SASS / 占用率 / 开销 / 覆盖）** |
| **源码侵入性** | 不改源码 | 不改源码 | **零改原仓库、零改函数签名**（隔离副本插桩 + 固定虚拟地址缓冲） |

---

## ⚡ 快速开始（AI Agent 一句话上手）

将本仓库（`https://github.com/ziyuhuang123/WeaveProfiler`）与目标算子仓库交给任意 AI Coding Agent（Claude Code、Codex、Antigravity、Cursor、Qwen Code 等），直接复制即可：

> 请先阅读 `https://github.com/ziyuhuang123/WeaveProfiler` 文档与内置 Skill，安装后只读体检环境并离线预检探针位置；**不要改动目标仓库任何文件**，剖析 `<目标仓库路径>` 中的 `<kernel 名称>`，输出 `overview.png`、关键阶段摘要与 `seal.json` 验签结果，并运行只读 `weaveprof diagnose` 给出下一步优化建议。

- **自动职责拆分**：0.05s 前置备料 + 1s CPU 离线静态验错（`weaveprof plan`）+ 隔离构建/六轮实测/质检封签（`weaveprof profile`）+ 只读瓶颈诊断（`weaveprof diagnose`，PR #173 / #174）+ 按需导出指定 SM 的 Perfetto 轨迹（`weaveprof trace`）。
- 手动安装与完整 CLI 见 [docs/cli-advanced.md](docs/cli-advanced.md)，Schema 参考见 [docs/ui.md](docs/ui.md)。

---

## 硬件支持

| 设备 | 探针输入 | 硬件与功耗采集 |
| --- | --- | --- |
| NVIDIA H20、B200、B300（SM80–SM103） | CUDA C++、闭源 `.sass`（NVBit） | Nsight Systems（最高 200 kHz）+ NVML 板级功耗 |
| AMD MI308X（`gfx942`） | HIP C++（`.hip`） | `rocprofv3` + 11 kHz DCS 动态硬件曲线 + `hwmon` 功耗 |
| 平头哥 ZW-M890P | CUDA C++ 兼容源码 | Asight 9.1 kHz CU/Tensor/DRAM 计数器 + `ppu-smi` 功耗 |

> 扩展新卡/新厂商：同后端参照 [MI308X](src/weaveprof/backends/amd/mi308x.json) / [ZW-M890P](src/weaveprof/backends/ppu/zw_m890p.json) 添加配置；新厂商实现 [Vendor 接口](src/weaveprof/backends/base.py) 并在 [VENDORS](src/weaveprof/backends/__init__.py) 注册。

---

## 🔍 真机效果图（四厂商实机签封，均含主频与功耗曲线，原仓库 0 改动）

- **Panel A（硬件利用率 + 实时主频 MHz + 板级功耗 W）**：同时间窗对齐 Tensor/MFMA/Cube 算力、HBM 带宽、SM/CU 活跃度、实测主频与板级功耗。
- **Panel B / C / D（全卡瀑布 + 代表 SM/CTA + 按需放大）**：展示全物理 SM/CU 负载排布与各 Warp 计算/等待/异步深度细节。

**示例 1：NVIDIA B300 SM103 闭源 cuBLAS GEMM（200 kHz 硬件曲线 + 实时 SM 主频 + 板级功耗）**

![NVIDIA B300 cuBLAS 200kHz power and frequency overview](docs/assets/example_b300_cublas_power.png)

> `NVIDIA B300 (SM103 · 148 SMs)` · `78,473.9 µs` · NVBit 闭源二进制插桩 · 200 kHz 实采。软件 148/148 SM 全忙且原始 Tensor Active `98.0%`，但 Panel A 功耗与主频曲线直接捕获 **`t = 18 ms` 峰值 1,487 W 撞 1,100 W TDP 墙**、**SM 主频从 1,605 骤降至 1,146 MHz（56% Boost）**，真实 **Effective Tensor 仅 55.4%**。

**示例 2：AMD MI308X HIP MFMA GEMM（10.8 kHz 真动态 DCS + 实时 CU 主频与板级功耗）**

![AMD MI308X 10.8 kHz DCS overview](docs/assets/example_amd_mi308x.png)

> `AMD MI308X (gfx942 · 80 CUs)` · `4,226.5 µs` · 532,480 事件 · 10.8 kHz DCS（35 点）。MFMA Active 均值 55.9%、**Effective MFMA 均值 42.2%**（**CU 主频 1,394 MHz = 75% Boost**）、Active CUs 96.3%、**板级功耗 225 W / 650 W**。

<details>
<summary>展开查看更多跨厂商实机图（华为昇腾 910B1 CATLASS 10 kHz+主频+功耗 / 平头哥 ZW-M890P 9.1 kHz+功耗）</summary>

**示例 3：华为昇腾 910B1 CATLASS GEMM `18432³`**（`53,272.0 µs` · 522 万事件 · `+0.49%` 开销 · 10 kHz HBM 均值 31.0% + AIC Cube 66.8% + **AI Core 主频 1,850 MHz (100% Boost)** + **板级功耗 269 W**）
![Ascend 910B1 CATLASS 10kHz frequency and power overview](docs/assets/example_ascend_910b1_power.png)

**示例 4：平头哥 ZW-M890P 异步 GEMM**（`4,287.1 µs` · 258,048 事件 · 9.1 kHz Asight · Tensor Active 26.1%、Active CU 97.1%、**板级功耗 220 W / 950 W**）
![T-Head ZW-M890P overview](docs/assets/example_ppu_zwm890p.png)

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
