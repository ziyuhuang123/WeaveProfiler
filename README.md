# WeaveProfiler

[English](README_EN.md)

**面向 AI Agent 与 CUDA 工程师的 GPU Kernel 内部时间线剖析引擎** — 零签名修改、单寄存器低开销（~2–5%）AST 自动插桩，结合 5 项科学校验门禁与高频硬件性能曲线，输出出版级 4 面板 `overview.png`、`summary.json`、全 SM Perfetto 轨迹与防篡改 `seal.json`。

## 核心特性

- **零源码修改、零签名侵入**：自动复制源码副本并以 `tree-sitter` 无预处理 AST 插桩，核内仅使用固定虚拟地址缓冲与单寄存器探针，不改 kernel 参数表、不引入额外 warp 同步。
- **5 项科学校验门禁 + 寄存器 Spill 标记**：通过"三编六跑"自动核对**输出等价性、记录完整性、插桩开销、主指令结构、SM 占用率**，并透出寄存器溢出（Spill）告警。
- **出版级 4 面板 `overview.png`（200 DPI）与多粒度产物**：
  - **Panel A（硬件曲线）**：外置上方图例的高频硬件利用率曲线（计算 / 显存带宽 / SM 活跃度 / 多卡互联）、`y=100` 参考线、核尾竖线、洋红放大联动带，以及底部 2 行 **Hardware Summary Card**（`peak` / `mean`）；
  - **Panel B（全 SM 彩色阶段瀑布图）**：向量化 RGB 光栅绘制每个 SM 上 CTA 的彩色阶段排布，自动抑制极短 wait 防淹没计算区间，空闲 SM 留白并与放大窗联动；
  - **Panel C（代表性 SM/CTA 全时长 Warp 视图）**：`W00 · role` Warp 角色标签（优先读取 `probe.json` 的 `warp_roles` / `regions[].role`）、异步在途深度条、自适应 LOD 绿 `▼` 发射针、右侧每 warp 统计列与洋红虚线选框；
  - **Panel D（确定性 32-iter 局部放大窗）**：对高密度持久核/多 CTA 核自动放大稳态/峰值 32-iter 窗（带整数深度数字、高密度 `▼` 发射针与窗内统计），与 Panel A–C 洋红选框联动；稀疏核清晰可读时自动省略冗余面板；
  - **`summary.json` & `trace.perfetto-trace.gz` & `seal.json`**：结构化阶段耗时/在途深度统计；默认 500 万 slice 预算内导出全 SM Perfetto 轨迹（轨名同步显示 `CTA <n> · W00 (role)`，可在 `ui.perfetto.dev` 本地打开，支持 `weaveprof trace` / MCP `export_trace` 按 SM/CTA 重导出）；对称 HMAC-SHA256 封签支持 `weaveprof verify` 事后核验。
- **跨架构 NVIDIA GPU 与高频 PMU 采样控制**：
  - 内置 SM80（Ampere）/ SM89（Ada）/ SM90（Hopper）/ SM100–103（Blackwell）通用模板与运行时 SM 数动态探测，预置 H20 / B200 / B300 校准配置；
  - 单卡默认高频采集（如 H20 200 kHz、B200/B300 100 kHz），多卡按卡数自动预算采样频率，若任一卡出现 0 采样自动降频至 20 kHz 重试一次；
  - 支持环境变量 `WEAVEPROF_HW_FREQ_HZ`（显式覆写 PMU 采样频率，单位 Hz）、`WEAVEPROF_HW_DEVICES=first|all`（默认 `first` 仅采主卡满速高频；设 `all` 采全卡并折算频率）、`WEAVEPROF_HOME`（重定向默认 `~/.weaveprof` 锁/运行/缓存目录）、`WEAVEPROF_PLATFORM_FILE`（挂载自定义卡型 JSON）与 `WEAVEPROF_NSYS`（覆写采集器路径）。
- **清晰职责边界**：支持 Python 3.10–3.14，`doctor` 全程零 `sudo` 调用、无 `.dist-info` 启动硬拒、无宿主机拦截 Hook；远端连接、装包、选卡、排队加锁与权限策略完全交由用户及用户的 Agent 自主管理。

## 5 分钟单卡无 `sudo` Quickstart

仓库内置零 PyTorch 依赖、仅需 `nvcc` 与 Python 的单卡 CUDA GEMM 示例（[`examples/quickstart-gemm/`](examples/quickstart-gemm/)，通过 `nvcc -arch=native` 自动匹配宿主机架构；若通过 pip 安装请先 clone 仓库以获取 `examples/` 目录）：

### 1. 安装

```bash
# 方式 A：使用 uv（推荐；本地带 MCP 服务加 [mcp]）
uv tool install "weaveprof[mcp] @ ."

# 方式 B：标准 pip 安装（纯 CLI / GPU 节点无需 [mcp]）
pip install .
```

### 2. 检查机器环境（不调用 `sudo`）

```bash
weaveprof doctor
```

输出单行 JSON，包含检测到的 GPU、`hardware.is_root`、`off`/`direct`/`sudo` 可用状态、构建工具与依赖版本。

### 3. 运行 5 分钟单卡 CUDA GEMM 剖析（无需 `sudo`）

```bash
# 仅软件时间线（任何具备 nvcc + NVIDIA GPU 的环境均可零权限直接跑）
weaveprof profile examples/quickstart-gemm/src examples/quickstart-gemm/input --hardware off

# 若 doctor 报告 hardware.direct.available == true（或处于 root 容器中），可直接采集硬件曲线：
weaveprof profile examples/quickstart-gemm/src examples/quickstart-gemm/input --hardware direct
```

> 如需在非 root 普通用户下用 `sudo` 采集硬件计数器，**必须由用户显式指定** `--hardware sudo`；引擎仅对 `nsys` 使用 `sudo -n ... --run-as=<user>`，被测程序仍以普通用户身份运行。

### 4. 查看产物与核验封签

命令最后一行输出紧凑 JSON（含 `code`、`out` 与 `files`）：
- `code == 0` 时，打开 `<out>/overview.png` 查看出版级 4 面板时间线，阅读 `<out>/summary.json` 获取各阶段统计；
- 将 `<out>/trace.perfetto-trace.gz` 拖入 [ui.perfetto.dev](https://ui.perfetto.dev)（浏览器本地解析，不上传）细看每条 warp 轨；
- 随时校验产物完整性：

```bash
weaveprof verify <out> examples/quickstart-gemm/src
```

## 接入 AI Agent（MCP + Skill）

支持 **Claude Code、Codex、Antigravity、Qwen Code**：

```bash
weaveprof install --agent claude-code   # 可选: claude-code | codex | antigravity | qwen
```

`install` 仅在用户级安装 Skill、注册 MCP 服务（仅本机有 GPU 时，使用绝对路径，不修改 shell 启动文件或 `PATH`）并初始化封签密钥。暴露 4 个 MCP 工具：`profile`、`doctor`、`verify`、`export_trace`。

当 GPU 位于远端机器（SSH / Docker / Slurm / Kubernetes）时，在 GPU 机器安装 `weaveprof` 并让 Agent 直接调用非交互 CLI 即可；设备锁与作业提交命令写入 `run.json` 的 `wrap` 字段。

## 命令行参考

| 命令 | 说明 |
|---|---|
| `weaveprof profile <source_dir> <input_dir> --hardware off\|direct\|sudo [--out <dir>]` | 剖析 kernel，最后一行 stdout 为 JSON 结果 |
| `weaveprof plan <source_dir> <input_dir> [--diff]` | 1 秒离线校验 `probe.json`/`run.json` 与 AST 位点（可选 diff，不占 GPU） |
| `weaveprof doctor` | 报告客观环境事实（单行 JSON，零 `sudo`） |
| `weaveprof verify <out_dir> <source_dir>` | 校验产物目录与源码是否匹配 `seal.json` |
| `weaveprof trace <out_dir> (--sm 3,17 \| --cta 0,4) [--gpu 0] [--out <file>]` | 从 `records.bin` 按 SM/CTA 重导出 Perfetto 轨迹 |
| `weaveprof clean` | 清理默认运行目录 `~/.weaveprof/runs` |
| `weaveprof install --agent claude-code\|codex\|antigravity\|qwen` | 登记用户级 Skill 与 MCP 服务 |
| `weaveprof mcp` | 启动 stdio MCP 服务（需安装 `weaveprof[mcp]`） |

## 开发与文档

```bash
uv sync            # 同步开发与测试环境
uv run ruff check  # 代码风格检查
uv run pytest      # 运行全部单元测试（无需 GPU）
```

- [docs/ui.md](docs/ui.md)：输入/输出 Schema、CLI/MCP 与依赖完整参考
- [docs/architecture.md](docs/architecture.md)：五层架构、核内记录器与通用 GPU 平台设计
- [examples/quickstart-gemm/README.md](examples/quickstart-gemm/README.md)：单卡 CUDA GEMM 快速上手说明

## 许可证

[Apache License 2.0](LICENSE)
