# WeaveProfiler 接口与 Schema 参考手册

本文档定义 WeaveProfiler 的输入契约、CLI/MCP 接口、产物目录 Schema 与引擎依赖边界，不涉及特定集群环境或传输通道假设。底层分层与架构设计见 [docs/architecture.md](architecture.md)。

## 1. 运行入口与构建配置

### 1.1 `run_once.py`

被测程序的默认入口脚本（可通过 `run.json` 的 `run` 字段替换）只需调用一次 `weaveprof.runonce.run(call, outputs)`：

```python
import weaveprof.runonce as wp

# 准备输入和输出缓冲区（torch.Tensor，或支持 __cuda_array_interface__ 且 strides 缺失或为 None 的连续设备数组）
wp.run(lambda: launch_kernel(A, B, C), outputs={"C": C})
```

### 1.2 对 `call` 的三条要求

1. **可重复**：引擎会多次调用 `call`（预热、计时、采样），每次调用必须产出相同结果；若存在原地写，应在 `call` 内重置输入状态。
2. **仅负责发射 kernel**：不要在 `call` 内做同步、计时或切换设备，这些由 `wp.run` 统一控制。
3. **禁止在 `wp.run` 之前提前发射被测 kernel**：插桩版会向 `wp.run` 在固定地址映射的记录缓冲区写入数据，提前发射会导致非法访存。

### 1.4 `run.json` 的字段

默认三个输入文件（`run_once.py`、`run.json`、`probe.json`；其中 `run_once.py` 可通过 `run.json` 的 `run` 字段替换为自定义入口命令）必须放在源码目录**之外**的独立输入目录中。

| 字段 | 默认值 | 说明 |
|---|---|---|
| `build` | `[]` | 在源码工作副本根目录按顺序执行的 shell 构建命令，需可重复执行（工具链激活与编译参数写在此处） |
| `run` | `["python", "run_once.py"]` | 被测程序命令行参数列表（不经 shell） |
| `wrap` | `[]` | 套在每次 GPU 运行最外层的参数前缀（如设备锁、作业调度提交命令、`numactl`）；编译与解码在其之外 |
| `env` | `{}` | 额外传递给构建和运行的环境变量（如 `CUDA_VISIBLE_DEVICES`、分布式端口） |
| `tolerance` | 缺失 = 逐位一致 | 可选 `{"rtol": ..., "atol": ...}`，由用户决定数值容差 |
| `timeout_s` | `600` | 单次运行超时（秒），从被测进程真正启动后计起 |
| `binary` | 自动发现 | 仅当引擎发现多个候选二进制且要求消歧时填写 |

### 1.5 三编六跑流水线

一次 `profile` 调用执行 **3 次构建、6 趟隔离运行**：
- 构建原版与计数插桩版 → Run 1（原版计时并保存输出）→ Run 2（计数插桩，统计各 warp 最大记录数与 launch 规模）→ 构建最终插桩版 → Run 3/4（最终版计时，Run 3 保存输出）→ Run 5（原版再次计时并保存输出，用于漂移与重复性检查）→ Run 6（最终版采集记录与硬件曲线）。

### 1.6 输出比较

输出校验区分三种情况：
1. 原版连续调用输出不一致 → 提示使 `call` 可重复（`make_call_repeatable`）。
2. 两趟原版自身不一致 → 由用户确认是否声明 `tolerance`（`declare_tolerance`）。
3. 原版自身一致但插桩版与之不同 → 立即中止并报告差异位置（`code: 2`, `who: "user"`）。

### 1.7 开销计算

当采集器可跟踪 kernel 时，优先以采集器测得的 **kernel 自身中位耗时** 计算插桩开销（`overhead_pct.basis = "kernel"`）；若无采集器时间线，则回退为 `call` 级中位耗时（`basis = "call"`）。

### 1.8 多卡与特殊运行形态

引擎原生支持单机单卡、单机多卡（每卡一进程）、多次 kernel 发射（通过 `probe.json` 的 `launch` 字段选定 0-based 发射次序）以及容器内/非交互批处理运行。多进程并发启动采集标记时，运行时通过内部串行屏障规避 CUPTI 并发冲突。

## 2. `probe.json`

### 2.2 字段

| 键 | 是否必填 | 说明 |
|---|---|---|
| `kernel` | 是 | 被发射的 kernel 函数名（不含模板参数与命名空间） |
| `entry` | 否 | `{"file": ..., "line": ...}`，当实际逻辑在被调函数（如 functor `operator()`）中时指定入口 |
| `launch` | 否 | 0-based 发射序号（单次 `call` 多次发射同一 kernel 时使用） |
| `sources` | 是 | 相对源码目录的路径到 `"sha256:<64位十六进制>"` 的映射，覆盖所有声明文件及调用链文件 |
| `regions` | 与 `async` 至少填其一 | `{name, file, lines: [first, last], role?, waiting?}` 列表，行号 1-based 闭区间；推荐 `role` ≤16 字符 |
| `async` | 与 `regions` 至少填其一 | `{name, issue: {file, line}, wait: [{file, line}, ...], slot?}` 列表 |
| `warp_roles` | 否 | 可选的 warp 编号/区间到角色名映射（如 `{"0-1": "dispatch", "2": "loader_a"}`），纯展示元信息，不影响插桩 |

`regions` 与 `async` 中不填写 warp 编号：哪些 warp 实际执行了某个阶段由引擎实测并报告。展示角色按 `probe.warp_roles` > `regions[].role` > 实测主阶段/空闲回退自动解析，并统一用于 `overview.png`（`W00 · role`）、`summary.json` `groups` 与 Perfetto 轨名（`CTA <n> · W00 (role)`）。未知键一律拒绝。

### 2.4 插桩放置规矩

- `regions` 的行范围必须是同一花括号块内的完整连续语句，不允许跨分支/跨函数或在范围内通过 `return`/`break`/`continue`/`goto` 跳出；允许嵌套，禁止部分交叉。
- `async` 的 `issue`/`wait` 行号必须是单条语句的起始行，且该语句结束行后不得跟随其他语句。
- 可跨文件对被调函数插桩，但调用点本身必须是独立语句，且调用链涉及的全部文件须列入 `sources`。
- 不支持值捕获 lambda 内插桩或递归函数；每个声明的阶段与异步操作必须至少执行一次。
- 函数头含宏导致的局部语法树错误节点可容忍（只要函数名与函数体可解析），但阶段范围及作用域放置路径上不允许存在错误节点。

### 2.5 异步操作配对细节

- 每个 `async` 操作记录发射点（`issue`）与一个或多个等待点（`wait`）。
- 若提供 `slot` 表达式，按 `(CTA, slot)` 顺序配对发射与等待；否则按 CTA 内顺序配对，据此计算平均/最大在途深度（`in_flight`；当消费端不满足全量配对条件时可为 `null`）与暴露等待时长（`exposed_wait`）。
- 同一行可同时承载多个等待或与阶段重合，引擎会合并为同一探针点。

## 3. 调用接口与权限边界

### 3.1 MCP 工具（`weaveprof mcp`）

`weaveprof mcp` 通过 stdio 提供 4 个工具，返回与 CLI 一致的紧凑 JSON 行与结构化对象：
- `profile(source_dir, input_dir, hardware, out_dir=None)`
- `doctor()`
- `verify(out_dir, source_dir)`
- `export_trace(out_dir, sm=None, cta=None, gpu=0, out=None)`（必须且只能提供一个非空 `sm` 或 `cta`；`out` 及省略时的默认路径均禁止落入封签产物目录内）

### 3.2 结果格式与退出码

`profile` 在标准输出最后一行打印单行 JSON，并以 `code` 作为进程退出码：

| `code` | 含义 | 下一步 |
|---|---|---|
| `0` | 全部校验通过 | 读取 `summary.json`，交付 `overview.png` 及大文件路径（若封签写入失败会提示 `not sealed`，可随后 `verify` 复核） |
| `1` | 输入或探针声明可修正 | 读取 `feedback.json`，修改输入文件后重跑 |
| `2` | 环境/硬件权限/原版行为阻断 | 读取 `feedback.json`，停止并汇报用户 |
| `3` | 引擎内部异常 | 查看 stderr traceback（CLI 未捕获异常）或末行 JSON `error` 字段与已落盘的 `feedback.json`（`pipeline` 内部失败） |
| `64` | 命令行参数解析错误 | 修正 CLI 参数 |

### 3.3 Agent 集成安装（`weaveprof install`）

`weaveprof install --agent <claude-code|qwen|antigravity|codex>` 仅在用户级执行三件事：
1. 复制内置 Skill 目录到宿主配置目录（对无独立 skill 目录的宿主则在指令文件中写入带标记的绝对路径指针块）；
2. 若本机检测到 GPU，注册 MCP 服务（采用 `weaveprof` 的绝对路径，不修改 shell 启动文件或 `PATH`，已有不同配置时拒绝覆盖并保留备份；`--agent codex` 会输出手工 TOML 配置步骤）；
3. 确保 `~/.weaveprof/seal.key`（`0600`）就绪（若密钥创建失败会输出明确诊断信息）。

不注册任何宿主机拦截器，`--system` 明确拒绝（退出码 2）。

### 3.4 `doctor` 客观事实与 `--hardware` 三档

`doctor` 全程**不调用 `sudo`**、不修改仓库或产物目录中的任何文件（查询 `nsys profile --gpu-metrics-set=help` 仅为子进程设置隔离的临时 `TMPDIR`，继承当前工作目录），只以单行 JSON 报告机器事实：
- `engine`：`weaveprof`（未安装时为 `null`）、`python`、`executable`、核心库实装版本及 `warnings`（仅当 `Python >= 3.14` 且 `numpy < 2.3.5` 或 `matplotlib < 3.10.9` 时提示）；不因缺少 `.dist-info` 拒绝运行。
- `device`：GPU 列表（`index`/`name`/`uuid`/`pci`/`processes_seen`）、`compute_units`（通过 CUDA 驱动属性动态读取 SM 数并优先于内置静态默认；不覆盖显式指定的 `WEAVEPROF_PLATFORM_FILE`）及匹配平台（支持 SM80/SM89/SM90/SM100–103 通用架构，可通过 `WEAVEPROF_PLATFORM_FILE` 挂载自定义卡型 JSON）。
- `hardware`：`collector`、`is_root`、`off`、`trace`、`direct`、`sudo`，以及 `metric_set`（包含指标集名称及 `nsys profile --gpu-metrics-set=help` 校验结果 `supported`/`why`）。

`--hardware` 三档：
- `off`：仅软件时间线，不采硬件计数器。
- `direct`：无提权直接采集（容器内 `is_root: true` 时直接使用此档）。
- `sudo`：仅在用户显式授权时使用；非 root 下执行 `sudo -n <nsys> profile --run-as=<user> ...` 并通过 `0600` 临时环境文件恢复被测程序环境，被测程序仍以普通用户身份运行。可通过 `WEAVEPROF_NSYS` 覆盖 `nsys` 路径。

硬件 PMU 采样与目录控制环境变量：
- `WEAVEPROF_HW_FREQ_HZ`：显式覆写硬件 PMU 采样频率（Hz）。未覆写时单卡默认高频（H20 / B200 / B300 预设 200 kHz、NVIDIA 通用模板 100 kHz、AMD MI308X 11 kHz DCS、PPU ZW-M890P 10 kHz），多卡按卡数自动预算采样频率；仅当硬件采集启用、无前置硬件错误、存在可重试未采集原因且原频率已知并严格高于正数次级频率（NVIDIA 内置预设 20 kHz）时，自动降频至次级频率重试一次。
- `WEAVEPROF_NVBIT_DIR`：指向解压后的 NVIDIA NVBit SDK 目录（含 `core/`），用于闭源 `.sass` 运行态插桩、解耦双轨采集（`run6-record` + `run6-hw`）与 4 轮独立签封。
- `WEAVEPROF_HW_DEVICES`：取值 `first`（默认）或 `all`。多卡默认仅采主卡以保持单卡满速高频，仅在主卡匹配到指标时将其余卡在 `summary.json` 的 `hardware` 中标记 `skipped_first: true`；显式设为 `all` 才采集全部可见卡并按卡数折算采样频率。
- `WEAVEPROF_HOME`：重定向默认 `~/.weaveprof` 根目录（锁文件、运行目录 `runs/`、封签密钥 `seal.key` 与绘图字体缓存 `drawing-cache/`，尊重已设置的 `MPLCONFIGDIR`），用于在 `$HOME` 分区 inode 紧张或同机多单卡并发时解耦路径。

### 3.5 远端 GPU 场景契约

WeaveProfiler 不内置任何特定集群传输或远程代理协议。任何远端方式（SSH、容器、Slurm、Kubernetes 等）只需满足：
1. 在 GPU 机器上以非交互方式调用 CLI，读取 stdout 最后一行 JSON；
2. 同步源码与 3 个输入文件（引擎通过 `probe.json` SHA-256 自动核对一致性）；
3. 回传小文件（`summary.json`/`feedback.json`/`overview.png`）阅读，将大文件（`records.bin`/`trace.perfetto-trace.gz`）留在 GPU 机器并报告 `host` 与路径。

### 3.6 命令行入口

| 命令 | 说明 |
|---|---|
| `weaveprof profile <source_dir> <input_dir> --hardware off\|direct\|sudo [--out <dir>]` | 执行完整剖析流水线 |
| `weaveprof plan <source_dir> <input_dir> [--diff]` | 只读离线预检：约 1 秒校验 `probe.json`（及存在的 `run.json`）与 AST 插桩位点；`--diff` 仅在源/输入目录之外的隔离临时目录生成差异，不占 GPU 不改动源码与输入 |
| `weaveprof doctor` | 输出单行 JSON 环境事实 |
| `weaveprof verify <out_dir> <source_dir>` | 校验产物与源码是否匹配封签 |
| `weaveprof trace <out_dir> (--sm <list> \| --cta <list>) [--gpu 0] [--out <file>]` | 从 `records.bin` 重导出 Perfetto 轨迹（禁止写入 `<out_dir>` 内） |
| `weaveprof clean` | 清理默认运行目录（`~/.weaveprof/runs`，可通过 `WEAVEPROF_HOME` 重定向） |
| `weaveprof install --agent claude-code\|qwen\|antigravity\|codex` | 登记用户级 Skill、MCP 服务与封签密钥 |
| `weaveprof mcp` | 启动 stdio MCP 服务（需安装 `[mcp]` extra） |

默认 `~/.weaveprof/`（可通过 `WEAVEPROF_HOME` 重定向）下存放 `runs/`、`seal.key` 与 `drawing-cache/`（如用户已设置 `MPLCONFIGDIR` 则尊重用户设置）。在进入受限 GPU 锁环境前，可在能导入 `weaveprof` 的 Python 环境中传入全新空目录预编译 `wp_runonce` 辅助库（已有产物会短路跳过编译；该命令仅用于提前验证 C 编译器与 CUDA 头文件，不会被 `profile` 复用，每次 `profile` 会在独立工作目录 `lib` 中构建）：`python -c "from pathlib import Path; from weaveprof import runonce; print(runonce.build(Path('/tmp/wp-lib')))"`。

## 4. 产物目录

### 4.1 目录内容

```
<out_dir>/
  summary.json             数值摘要与校验事实（小文件）
  feedback.json            失败或脱敏提示时的结构化反馈（小文件）
  overview.png             出版级时间线与硬件曲线图（单卡 4 层 A–D / 多卡 5 层 A–E，260 DPI，小文件）
  seal.json                仅通过时写入的 HMAC-SHA256 封签（运行态插桩同时绑定 4 份 runtime_manifests/，小文件）
  injected.diff            插桩前后源码统一差异（小文件）
  input/                   本次使用的输入副本
  logs/                    编译与运行日志末尾 200 行
  trace.perfetto-trace.gz  仅通过时保留的 Perfetto 轨迹（大文件，留原地）
  records.bin              全部科学门禁通过且无附加失败（如硬件采集不可用或启动次数异常）时保留的完整记录（单卡；多卡为 records-<gpu>.bin；即便后续绘图失败返回 code=2 仍可能保留，大文件，留原地）
```

### 4.2 `summary.json`

核心顶层字段：`schema`、`code`、`kernel`、`env`、`time`、`per_gpu`、`shown_in_figure`、`notices`、`checks`、`flags`、`not_done`、`probes`、`inputs`、`files`。
- `per_gpu[]` 每卡一项，含 `kernel_window_us`、`groups`（未覆盖任何阶段的空闲 warp 组显示为 `(no phase)`）、`phases`（含 `first_line`/`last_line` 原文回显、`total_pct`/`self_pct`、延迟分布及每阶段 `flags` 寄存器溢出标记）、`async`（消费端不满足全量配对时 `in_flight` 可为 `null`）、`sm`、`hardware`（多卡默认仅采主卡且主卡匹配指标时，其余卡标 `skipped_first: true`）。
  - `warp_time.total_ns` 为所有已记录 warp 的运行时长之和。`compute_exclusive_ns` 合计标为 compute 且非等待阶段的排他时间。`waiting_union_ns` 先在同一 warp 内合并等待阶段与异步等待的重叠区间，再跨 warp 求和。未观测到相应区间时分子记为 `null`。各阶段 `self_pct` 的分母可能不同，不能直接相加。
  - `hardware.curve_sampling` 按曲线给出有效点数和间距。可测的非参考曲线频率一致时，`observed_kernel_frequency_hz` 才有值。`merged_row_frequency_hz` 是合表行频。若后端提供量化后的采样间隔，`configured_interval_ns` 和 `configured_frequency_hz` 记录配置值，`requested_frequency_hz` 记录请求值。跨越内核边界的计数窗口保留供绘图，在内核和阶段统计中均剔除。
- `shown_in_figure`（顶层字段）记录 `overview.png` 实际展示的 `gpu`、`sm`、`cta`，以及 Panel D 重选放大 CTA 时的 `zoom_cta` 与 `zoom_reason`。
- `notices`（顶层字段，并同步在 CLI 摘要输出）记录非阻断运行提示；例如硬件曲线采集成功但因与核窗对齐偏差 >1% 而从图表与 Perfetto 省略时，会在 `notices` 与 CLI 摘要显式说明原因与实际偏差。
- `checks` 包含 5 项科学门禁：`output`、`records`、`overhead`、`structure`、`occupancy`。
- `flags` 汇总寄存器溢出等非阻断告警；`ProfileResult.flagged` 透出 `len(flags)`。
- `files.trace_covers` 记录默认 Perfetto 文件覆盖的 slice 数量与 SM 列表。
- `overview.png`（260 DPI 出版级布局）：
  - **单卡 4 层自顶向下（A–D）**：**Panel A** 对齐硬件利用率曲线 + 实时 SM/CU 频率（MHz）+ 有效利用率 + 板级功耗轨迹 + 底部 2 行 **Hardware Summary Card**；**Panel B** 全 SM/CU 向量化阶段瀑布图；**Panel C** 代表物理核（SM/CU）全生命周期的 CTA/Warp 视图（含角色标签、异步在途深度与发射针）；**Panel D** 确定性微秒级局部放大窗（稀疏核自动省略）。
  - **多卡 5 层严格自顶向下（A–E）**：最上方新增 **Panel A（全卡对比）**，同轴展示全部 GPU 的跨卡错峰、偏斜比与最快/最慢卡，下方依次为代表卡硬件/频率/功耗（**Panel B**）、代表卡全 SM（**Panel C**）、代表 SM 每条 Warp（**Panel D**）与微秒级放大镜（**Panel E**）。

### 4.3 `feedback.json`

结构化问题数组 `problems[]`，每项必含 `check`、`what`、`measured`、`action`、`who`，可选含 `where`、`why`、`to`，以及汇总指引 `next`。`who: "agent"` 表示调整输入文件可解决，`who: "user"` 表示需要人工决策或处理环境问题。

### 4.4 `seal.json`

对产物目录内除 `seal.json` 自身外的全部文件哈希、引擎源码哈希（含 `.py`/`.cuh`/`.c`/`.json`）、Python 版本、依赖列表、硬件模式与容差做对称 HMAC-SHA256 签名。若五项门禁全部通过但封签写入失败，`profile` 仍返回 `code: 0` 并在结果提示 `not sealed`（可随后运行 `weaveprof verify` 复核）。`verify()` 严格只读：本机无密钥时绝不新建密钥，明确返回 `signature: "not_checked"`（`code: 2`）。

### 4.5 Perfetto 轨迹文件

`trace.perfetto-trace.gz` 采用无第三方依赖的原生 protobuf 编码，可直接拖入 `ui.perfetto.dev` 在浏览器本地打开。默认以 **500 万 slice** 总预算导出全 SM 的 warp 细节（与静态图 `overview.png` 的代表性 CTA 视图解耦），具备角色的 warp 轨名显示为 `CTA <cta> · W<w> (<role>)`；超预算时均匀抽样 SM 并在 `files.trace_covers` 报告覆盖范围，其余 SM/CTA 可通过 `weaveprof trace` 或 MCP `export_trace` 按需重导出。

## 5. 语法树与二进制控制流前端

- **源码前端（`cuda_cpp` / `hip_cpp`）**：采用 `tree-sitter` + `tree-sitter-cpp` 解析 CUDA C++ / HIP C++ 源码，**无需预处理，也无需获取用户的完整编译参数**。解析器精确定位语句边界、函数作用域、外层循环与非法跳出语句，并对跨文件函数调用链执行结构化校验。
- **闭源二进制前端（`sass_binary`）**：对反汇编 `.sass` 做 2-状态 CFG 配对证明，生成带原始字节 SHA-256 的 `.wp_sass_plan.tsv`；配置 `WEAVEPROF_NVBIT_DIR` 后自动编译 NVBit 运行态插桩库，以解耦双轨（`run6-record` + `run6-hw`）和 4 轮独立运行态 manifest 完成验证与签封，并诚实披露 `post_binary_observable: false`。

## 6. 核内记录器特性

- **单寄存器低开销**：通过固定虚拟内存地址缓冲区与单寄存器游标记录，仅需少量标量指令与全局时钟采样，不改变原 kernel 的函数签名。
- **无整 warp 集体操作**：探针不引入额外 warp 同步，可安全放置于条件分支。
- **跨函数与跨文件**：作用域状态自动在被调函数边界保存与恢复，仅在入口开启记录的 warp 写入事件。

## 7. 依赖和安装

### 引擎的依赖

| 依赖 | 用途 | 备注 |
|---|---|---|
| Python ≥ 3.10 | 运行环境 | 见 `pyproject.toml` `requires-python` |
| `pydantic` | 校验 `run.json`、`probe.json`、`seal.json` 与反馈模型 | `>=2.11` |
| `numpy` | 向量化解码数百万条 16 字节事件记录与统计聚合 | `<3.14`: `>=1.26`；`>=3.14`: `>=2.3.5` |
| `matplotlib` | 绘制四层静态图 `overview.png` | `<3.14`: `>=3.8`；`>=3.14`: `>=3.10.9` |
| `tree-sitter`、`tree-sitter-cpp` | 无预处理解析 CUDA C++ 语法树 | `tree-sitter>=0.26`、`tree-sitter-cpp>=0.23.4` |
| `packaging` | 解析与比对依赖版本规范 | `>=23` |
| `tomli` | Python 3.10 下读取 TOML 宿主配置 | 仅 `python_version < "3.11"` 安装，`>=2` |
| `mcp` | 可选 MCP stdio 服务（`weaveprof[mcp]`） | 仅运行 `weaveprof mcp` 时需要，`>=2.3` |

### 安装

```bash
# 带 MCP 服务（本地 Agent + GPU 机器）
uv tool install "weaveprof[mcp] @ git+https://github.com/ziyuhuang123/WeaveProfiler.git"
# 或仅 CLI / 剖析引擎（纯 GPU 节点）
pip install "git+https://github.com/ziyuhuang123/WeaveProfiler.git"
```

## 8. 平台扩展与自定义卡型

引擎内置 NVIDIA 通用架构模板（SM80 Ampere / SM89 Ada / SM90 Hopper / SM100–103 Blackwell），运行时通过 CUDA 驱动属性动态读取 SM 数量（不覆盖显式指定的 `WEAVEPROF_PLATFORM_FILE`）；已知型号预设（如 H20、B200、B300）覆盖特定硬件校准倍率与采样频率。用户可通过 `WEAVEPROF_PLATFORM_FILE=/path/to/platform.json` 挂载自定义卡型描述，无需修改源码。

## 9. 标准库零依赖能力

以下三项核心能力完全基于 Python 标准库实现，不引入额外运行时依赖：
1. 读取采集器导出的 SQLite 数据（`sqlite3`）；
2. 手写 protobuf 编码输出 Perfetto 轨迹（`gzip` + 位编码，运行时零联网下载）；
3. `seal.json` 对称签名与校验（`hashlib` + `hmac` + `secrets`）。
