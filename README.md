# EGG 与 EGG 2.0

## 从一个 KernelBench 任务开始

从仓库根目录运行。第一次跑建议先选一个任务，确认模型服务能生成代码、GPU 能完成正确性检查和计时，再用同一套参数扩到整层。环境安装见下方 Build Environment。

| 任务层级 | 任务内容 | 本仓库示例 | EGG / EGG 2.0 参数 |
|---|---|---|---|
| Level 1 | 单个算子 | `KernelBench/level1/24_LogSoftmax.py` | `--model single`（默认） |
| Level 2 | 多算子组合 | `KernelBench/level2/1_Conv2D_ReLU_BiasAdd.py` | `--model fusion` |
| Level 3 | 完整网络 | `KernelBench/level3/1_MLP.py` | `--model network` |

**选任务。** 在 Bash 或 Zsh 中复制下段，只改第一行的 `level`（1、2 或 3）即可选择对应示例。`--model` 指定任务类型，`--model_name` 指定生成代码的 LLM。EGG 的 CLI 默认使用 `single`，因此运行 Level 2、3 时要传入对应类型。下面的数组会自动配好。

```bash
level=1
case "$level" in
  1) kind=single;  example=24_LogSoftmax.py ;;
  2) kind=fusion;  example=1_Conv2D_ReLU_BiasAdd.py ;;
  3) kind=network; example=1_MLP.py ;;
esac
tasks="$PWD/KernelBench/level$level"
task="$tasks/$example"
out="$PWD/run/level$level"
# 将 GPU 名称、设备编号、服务类型和 LLM 名称改为本次实验实际使用的值。
common=(--gpu "Quadro RTX 6000" --device 0 --server_type openai --model_name o3
        --warmup 5 --repeat 20 --tol 0.01)
egg=("${common[@]}" --model "$kind" --rtol 0.01 --num_steps 3)
```

**性能采样。** 所有任务和实验组统一使用 Nsight Systems（`nsys`）。上面的命令可直接运行；先在实验环境中用 `nsys --version` 确认工具可用。时间线提供各 kernel 的启动次数、平均耗时和时间占比。正式延迟和加速比来自单独的 benchmark。

如需硬件计数器，可在 `egg=(...)` 中追加 `--profiler ncu`。也可选择 `--profiler auto`，在 NCU 计数器权限被拒绝时回退到 `nsys`。比较同一任务时，各组使用相同的采样设置。

**试跑一个任务。** 在同一个终端运行默认 EGG 2.0。切换 Level 时重新执行上面的配置块。

```bash
python3 main.py "$task" "${egg[@]}" --work_dir "$out/egg2"
```

终端的 `[BATCH] Output folder` 给出本次输出目录。打开其中的 `summary.json`，确认 `tasks[0].task` 对应所选文件、`best_runnable` 为真、`hardware_search.policy` 为 `branch_hco`。任务失败时先查该任务的 `console.log` 和 `console_stderr.log`。

**按编号选题。** 把输入从文件 `"$task"` 换成当前 Level 的目录 `"$tasks"`。`--task_ids` 接收以空格分隔的文件编号，按填写顺序运行。例如，Level 1 的编号 24 对应 `24_LogSoftmax.py`。不同 Level 分开运行。

```bash
# 当前 Level 的一个任务
python3 main.py "$tasks" "${egg[@]}" --task_ids 24 --work_dir "$out/egg2"

# 多个不连续的任务；对照组复用同一个数组
ids=(24 1 7)
python3 main.py "$tasks" "${egg[@]}" --task_ids "${ids[@]}" --work_dir "$out/selected/egg2"

# 当前 Level 的全部编号任务
python3 main.py "$tasks" "${egg[@]}" --start_idx 1 --work_dir "$out/full/egg2"
```

只传目录默认运行编号最小的一个任务。`--first_n N` 按编号顺序取前 N 个。正式消融可把每层选定的 20 个编号填入 `ids` 数组。批次日志会打印选中的文件，`summary.json` 的 `tasks[].task` 保存实际运行顺序。

## 期刊实验运行开关

### 一条命令跑完 KernelBench 250 题

在实验环境中从仓库根目录运行。脚本会从当前仓库读取全部 250 题（100 + 100 + 50），按编号顺序执行，自动选择任务模板，所有任务统一使用默认的 `nsys`。

```bash
python3 scripts/run_kernelbench250.py
```

默认运行 EGG 2.0，共 250 次任务。主表若要同时运行 EGG 与 EGG 2.0，用下面这条命令直接启动两组，共 500 次任务：

```bash
python3 scripts/run_kernelbench250.py --mode both
```

仅跑基线用 `--mode egg`。默认沿用仓库已配置的 OpenAI 兼容服务，GPU 为 RTX PRO 5000 72GB、设备 0。换卡用 `--gpu "GPU 名称" --device 0`（名称须在 `prompts/hardware/gpu_specs.py` 中）。脚本使用 5 次预热、20 次计时、绝对和相对容差各 0.01。加 `--dry-run` 可先核对任务覆盖和实际命令。每次运行新建 `run/kernelbench250/<运行目录>/`；各批次的 `summary.json` 保存在配置和层级子目录中，顶层 `coverage.json` 列出各批次成功数量和失败题目。

下面的单任务命令沿用开头的参数。


### 主表

本版 EGG 基线和 EGG 2.0 共用双 seed、三阶段控制器、失败反馈及最终复测。EGG 2.0 默认开启硬件联合调优和后续重构，分支切换默认关闭。

```bash
python3 main.py "$task" "${egg[@]}" --no_joint_tuning --no_restructure --work_dir "$out/egg"
python3 main.py "$task" "${egg[@]}" --work_dir "$out/egg2"

```

### 核心消融：硬件联合调优 × 后续重构

Level 1–3 各选 20 个任务，四组复用相同的任务编号、模型、GPU、计时设置及搜索预算。两项全关是本版 EGG 基线，两项全开是 EGG 2.0。在相同版本和配置下，直接复用主表中这些任务的结果，只需补跑中间两组。历史版本中 `hardware_search.policy=fixed` 的结果使用了不同的反馈和选优流程，需用本版重跑才能纳入此对照。

| 联合调优 | 后续重构 | 搜索开关 |
|---|---|---|
| 关 | 关 | `--no_joint_tuning --no_restructure` |
| 开 | 关 | `--no_restructure` |
| 关 | 开 | `--no_joint_tuning` |
| 开 | 开 | 默认，省略这两个开关 |

仅开重构时，普通调优按阶段逐维进行，重构可占用一个阶段。在每项任务的 `hardware_search` 中核对 `policy=branch_hco` 以及对应的 `joint_tuning`、`restructure` 两个布尔值。

### 三阶段反馈与最终复测

分支控制器最多执行并行、分块和内存三个硬件阶段。Profile Agent 根据当前保留源码、实测延迟和分支历史判断下一步，Code Agent 会收到与当前计划相关的一次失败记录，包括修改摘录和已验证的耗时变化。

多个候选进入最终复测时，控制器保留最后一个阶段开始时的当前版本。四批复测使用不同输入种子（101–104），每批各候选共享输入和预热设置，执行顺序按正、反、反、正交错。候选须通过四批正确性检查，并在四批都快于当前版本，才可替换它；多个符合条件者取平均延迟最低者。当前版本验证失败时，在通过全部检查的候选中取平均最快者。逐批耗时记录在 `evaluation/inner_final_selection.json`。

### 等候选预算的单／双 seed 消融 （实验先不做）

```bash
python3 main.py "$task" "${egg[@]}" --matched_seed_budget --num_seeds 1 --work_dir "$out/seed1"
python3 main.py "$task" "${egg[@]}" --matched_seed_budget --num_seeds 2 --work_dir "$out/seed2"
```

| 配置 | 初始 seed | 算法优化机会 | 后续硬件机会 | 首次生成候选数上限 |
|---|---:|---:|---:|---:|
| 单 seed | 1 | 3 | 3 | 7 |
| 双 seed | 2 | 2 | 3 | 7 |

单 seed 把省下的第二个起点及其算法优化机会用于沿现有候选继续优化。第一轮分析该 seed，后两轮都从当时得分最高的正确候选出发。双 seed 分别分析每个通过检查的起点。两组每个候选最多一次正确性修复；截断重试沿用共同规则。分析判断无需生成、seed 验证失败或硬件计时预算耗尽时，实际调用可少于上限。这里匹配的是候选机会，实际 token 和耗时需另行报告。双 seed 对照也须带 `--matched_seed_budget`，以使用相同的修复上限。

可在批次的 `summary.json` 中核对 `tasks[].hardware_search` 的 `num_seeds`、`matched_seed_budget`、`algorithm_slots`、`joint_tuning` 和 `restructure`。每个任务的 `usage.csv` 记录实际调用，`evaluation/inner_trace.jsonl` 记录新版硬件阶段的决策。

## 🔧 Build Environment
```
conda env create -f environment.yml
```

Note: Some packages may fail to install automatically when creating the environment.
If that happens, please install the missing packages manually using conda install or pip install.
```
pip install torch
pip install openai
pip install pandas
pip install matplotlib
```
## ⚙️ CUDA Toolkit and Build Tools
Please make sure that CUDA Toolkit and Ninja are correctly installed on your system.
Check the CUDA compiler with `nvcc --version`. For hardware counters, check `ncu --version` and ensure your account has access to GPU counters. For CUDA timelines or automatic fallback, check that `nsys --version` works in the same environment used to launch EGG.
