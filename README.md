# EGG 与 EGG 2.0

## 期刊实验运行开关

以下命令从本仓库根目录启动，使用 Bash 或 Zsh。以 Level 1 的 LogSoftmax 为例，先设置共同参数，将 GPU 和模型替换为实验所用值。Level 2 和 Level 3 的 EGG 命令分别追加 `--model fusion --fusion` 和 `--model network`。

```bash
task="$PWD/KernelBench/level1/24_LogSoftmax.py"
out="$PWD/run"
common=("$task" --gpu "Quadro RTX 6000" --device 0 --server_type openai --model_name o3
        --warmup 5 --repeat 20 --tol 0.01)
egg=("${common[@]}" --rtol 0.01 --profiler auto --num_steps 3)
```

### 主表

```bash
python3 main.py "${egg[@]}" --no_joint_tuning --no_restructure --work_dir "$out/egg"
python3 main.py "${egg[@]}" --work_dir "$out/egg2"

# CUDAFORGE_DIR 指向上游 CudaForge 的独立 checkout，在其运行环境中执行
(cd "${CUDAFORGE_DIR:?set CUDAFORGE_DIR}" && python3 main.py "${common[@]}" --round 10 --work_dir "$out/cudaforge")
```

EGG 与 EGG 2.0 默认生成两个初始 seed。EGG 2.0 默认开启硬件联合调优和后续重构，分支切换默认关闭。CudaForge 使用其原生入口。示例中的 10 轮是上游设置，各方法的实际生成、修复次数、token 和运行时间应分别报告。跨框架比较时，对交付代码统一复验正确性和延迟。[CudaForge 官方实现](https://github.com/OptimAI-Lab/CudaForge)

### 核心消融：硬件联合调优 × 后续重构

统一使用上面的 `egg` 参数，每行使用独立的 `--work_dir`。四组默认使用双 seed 和相同的硬件阶段顺序。

| 联合调优 | 后续重构 | 传给本仓库 main.py 的搜索开关 |
|---|---|---|
| 关 | 关 | `--no_joint_tuning --no_restructure` |
| 开 | 关 | `--no_restructure` |
| 关 | 开 | `--no_joint_tuning` |
| 开 | 开 | 省略两项开关（默认 EGG 2.0） |

仅开重构时，普通调优仍按当前阶段逐维进行，允许一次结构重构占用一个阶段。两项全关会运行原版 EGG，包含原版的候选选择流程。全关和全开两行可复用同配置的主表结果。若要严格隔离两个功能的贡献，可在全关命令中显式加旧参数 `--branch_hco`，使四组都使用新版控制器和最终复测。

### 等候选预算的单／双 seed 消融

```bash
python3 main.py "${egg[@]}" --matched_seed_budget --num_seeds 1 --work_dir "$out/seed1"
python3 main.py "${egg[@]}" --matched_seed_budget --num_seeds 2 --work_dir "$out/seed2"
```

| 配置 | 初始 seed | 算法优化机会 | 后续硬件机会 | 首次生成候选数上限 |
|---|---:|---:|---:|---:|
| 单 seed | 1 | 3 | 3 | 7 |
| 双 seed | 2 | 2 | 3 | 7 |

单 seed 把省下的第二个起点及其算法优化机会用于沿现有候选继续优化。第一轮分析该 seed，后两轮都从当时得分最高的正确候选出发。双 seed 分别分析每个通过检查的起点。两组每个候选最多一次正确性修复；截断重试沿用共同规则。分析判断无需生成、seed 验证失败或硬件计时预算耗尽时，实际调用可少于上限。这里匹配的是候选机会，实际 token 和耗时需另行报告。双 seed 对照也须带 `--matched_seed_budget`，以使用相同的修复上限。

可在批次的 `summary.json` 中核对 `tasks[].hardware_search` 的 `num_seeds`、`matched_seed_budget`、`algorithm_slots`、`joint_tuning` 和 `restructure`。每个任务的 `usage.csv` 记录实际调用，`evaluation/inner_trace.jsonl` 记录新版硬件阶段的决策。[更多运行参数与性能采样说明](docs/egg-modes.md)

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
Both nvcc (the CUDA compiler) and Nsight Compute (NCU) should be accessible and have matching versions with your installed CUDA Toolkit.

You can verify their availability and version consistency using:
```
nvcc --version
ncu --version
```
If either command is not found or versions are mismatched, please reinstall or update your CUDA Toolkit and Nsight Compute accordingly.
## 🔒 Permission Setup for Nsight Compute
Nsight Compute (ncu) requires elevated privileges to access GPU performance counters.
Please ensure that you have sudo or root privileges on the system.

If you need to enable password-less sudo for profiling commands, you can configure it as follows:
```
sudo visudo
```
Then add the following line (replace <username> with your actual user name):
```
<username> ALL=(ALL) NOPASSWD: ALL
```
After this setup, you can run profiling commands such as sudo ncu without being prompted for a password.
