# EGG 与 EGG 2.0

**要复跑期刊主表的 EGG 和 EGG 2.0，请直接使用下方的全量入口。** [两组各跑 250 题](#一条命令跑完-kernelbench-250-题)

## 从一个 KernelBench 任务开始

从仓库根目录运行。第一次跑建议先选一个任务，确认模型服务能生成代码、GPU 能完成正确性检查和计时，再用同一套参数扩到整层。环境安装见下方 Build Environment；运行前按全量实验小节设置 `DASU_API_KEY`。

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
common=(--gpu "NVIDIA RTX PRO 5000 72GB Blackwell" --device 0 --server_type dasu --model_name gpt-6.2-sol
        --warmup 5 --repeat 20 --tol 0.01)
egg=("${common[@]}" --model "$kind" --rtol 0.01 --num_steps 3 --profiler nsys)
```

**采样参数用 `--profiler nsys`。** 单任务命令和全量脚本都接受下面三种写法，所有任务、所有实验组使用相同规则。期刊实验统一选第一行。

| 命令行参数 | Profile Agent 收到的反馈 |
|---|---|
| `--profiler nsys`（默认） | 使用 Nsight Systems 采 CUDA 时间线，按单次 forward 报告各 kernel 的平均启动次数、累计耗时、占采集到的 kernel 总耗时的比例，以及相对正式计时的估算比例。省略参数时也使用此模式。 |
| `--profiler ncu` | 使用 Nsight Compute 采硬件计数器。计数器权限被拒绝时，继续搜索，常规优化反馈中缺少 NCU 指标。 |
| `--profiler auto` | 先用 NCU，检测到计数器权限被拒绝后自动切换到 `nsys`。 |

Nsight Systems 在预热后单独采集 10 次 forward，支持时启用 CUDA Graph 节点采集。正式计时与采样分开运行。两者的差额可能来自图内节点缺失、拷贝、主机等待、并发重叠或采样开销。耗时比例可能超过 100%，不能仅靠差额定位瓶颈。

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

在 `egg2` 分支的仓库根目录运行。脚本自动选择任务模板，按编号跑完 250 题，所有任务统一使用 `nsys`。全量脚本独立读取命令行参数，可以直接运行，无需执行前面的单任务配置块。[查看全量脚本](scripts/run_kernelbench250.py)

首次交接，在有 NVIDIA GPU 的 Linux 机器上获取本分支并激活实验环境。已有检出的机器可直接进入对应仓库；已有可用环境可直接激活。

```bash
git clone --branch egg2 --single-branch https://github.com/Alisehen/LLMKernel.git
cd LLMKernel
conda env create -f environment.yml
conda activate CudaForge
git rev-parse HEAD
python3 main.py --help
nsys --version
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python3 -c 'import torch, triton; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
```

**配置模型服务。** 在实验进程的环境中设置 `DASU_API_KEY`。例如在 Bash 中执行下列命令，然后在提示符输入该服务的密钥：

```bash
read -rs -p 'Dasu API key: ' DASU_API_KEY; echo
export DASU_API_KEY
```

**主表分两次运行，每次 250 题。** 在默认机器（RTX PRO 5000 72GB，设备 0）上分别执行以下命令，每次运行单独保存结果。

EGG 基线（联合调优和重构全关）

```bash
python3 scripts/run_kernelbench250.py --mode egg --profiler nsys
```

EGG 2.0（联合调优和重构全开）

```bash
python3 scripts/run_kernelbench250.py --mode egg2 --profiler nsys
```

可选的 `--dry-run` 用于预览：它核对 250 个任务编号并打印将执行的命令，不调用模型，也不运行 GPU 测试。正式实验直接使用上面的命令。

**换 GPU 时改两个参数。** 先用 `nvidia-smi --query-gpu=index,name,memory.total --format=csv` 查看设备。用 `--gpu` 告诉 Agent 目标卡的硬件规格，用 `--device` 选择实际运行的卡。例如，在设备 1 的 A100 80GB 上运行时，在对应实验命令末尾追加 `--gpu "A100-80GB" --device 1`。`--gpu` 要使用 `GPU_SPEC_INFO` 中的准确名称，例如 `H100`、`L40S`、`RTX 5090`。同型号换卡只改 `--device`。新型号若未收录，先按文件中的格式添加该卡名称和已核实的硬件规格，再将该名称传给 `--gpu`。[支持的 GPU 名称和规格](prompts/hardware/gpu_specs.py)

首次使用一台机器或一个模型服务时，可先用同一组参数跑一个真实任务，确认 API、GPU 正确性检查和采样链路都能工作。例如在默认机器上：

```bash
python3 main.py KernelBench/level1/24_LogSoftmax.py --model single \
  --server_type dasu --model_name gpt-6.2-sol \
  --gpu "NVIDIA RTX PRO 5000 72GB Blackwell" --device 0 --profiler nsys \
  --num_steps 3 --warmup 5 --repeat 20 --tol 0.01 --rtol 0.01 --work_dir run/smoke
```

检查终端打印的批次目录：`summary.json` 中该题的 `best_runnable` 应为 true，任务目录的 `evaluation/profiles/` 中可查看实际采集的时间线。换卡时让试跑和全量命令使用相同的 `--gpu` 和 `--device`。

**其他设置按需修改。**

| 设置 | 当前值与修改位置 |
|---|---|
| 模型服务 | 两组均通过 `https://dasuapi.com/v1` 请求 `gpt-6.2-sol`，与前期 GPT 实验使用的服务和模型名一致。单任务和全量运行都读取 `DASU_API_KEY`；dry-run 可直接执行。 |
| 评测参数 | 全量脚本的 `cmd` 中设置了 5 次预热、20 次计时、绝对和相对容差各 0.01、最多 3 个硬件阶段。主表两组共用这套设置。 |
| 采样环境 | 在运行实验的环境中执行 `nsys --version` 确认可用。更换 GPU 或实验组沿用同一采样方式。 |

EGG 和 EGG 2.0 采用 method2 原生验证。参考和候选对齐参数后在 eval 模式比较输出，按本次运行的 `--tol` 和 `--rtol` 调用 `torch.allclose`。运行或数值比较失败的候选进入修复流程。验证、搜索计时、最终复测及 NCU/NSYS 独立采样均调用 `.eval()`，采用 PyTorch 默认梯度模式和 cuDNN 设置，仅执行前向。Torch 基线使用相同计时模式。

搜索、最终复测和独立采样在预热前调用两次 `get_inputs()`，预热和计时连续交替使用两组输入。Torch 与候选使用相同的输入顺序，输入生成和传输耗时不计入前向延迟。正确性由外部评测器检查。候选可以复用按参数版本更新的权重打包结果，禁止跨调用复用输入相关的验证结论、分支选择或输出。

**查看结果。** 每次正式运行都会新建 `run/kernelbench250/run-*/`。顶层 `coverage.json` 按组列出完成的批次、可运行任务数、失败题目及各批次 `summary.json` 的路径。全部批次结束后，如有任务失败，脚本返回退出码 1。重新执行同一命令会开始一次新的全量实验。

**主表完成判据。** 分别检查两次运行目录中的 `coverage.json`，每份应有 3 条记录。EGG 和 EGG 2.0 各覆盖 100、100、50 题；脚本会逐批核验实际文件名和顺序。`tasks` 统计已记录的题目，`runnable` 统计有可运行结果的题目。保留失败题目并报告，不能将它们从 250 的分母中删掉。在各批次的 `summary.json` 中查看 `tasks[]`：对成功完成搜索的任务，核对 `hardware_search.profiler=nsys`、`policy=branch_hco`，EGG 的 `joint_tuning/restructure` 应均为 false，EGG 2.0 均为 true。

### 主表

EGG 固定并发生成两个 seed，按编号串行验证和修复，硬件调优按并行、分块、内存的顺序进行。EGG 2.0 默认开启联合调优、后续重构、动态第二个 seed 和提前停止。两组共用失败反馈和最终选优，默认关闭分支切换。

EGG 2.0 先验证第一颗 seed，再由 Profile Agent 在同一次算法分析中决定是否值得尝试另一种计算结构。仅改变分块或线程配置时不生成第二颗。若首颗修复后仍失败，则直接生成第二颗兜底。决策缺失或无法解析时保留已验证的首颗。省下的机会不转给后续轮次。需要第二颗时，两次生成有先后依赖，实际耗时可能高于并发双 seed。

以下开关同时适用于 `main.py` 和 `scripts/run_kernelbench250.py --mode egg2`。

| EGG 2.0 追加参数 | 初始 seed | 硬件阶段 |
|---|---|---|
| 无 | 按需 1–2 颗 | 可提前停止 |
| `--no_adaptive_seeds` | 固定并发 2 颗 | 可提前停止 |
| `--no_early_stop` | 按需 1–2 颗 | 禁止主动停止 |
| `--no_adaptive_seeds --no_early_stop` | 固定并发 2 颗 | 禁止主动停止 |

在 `tasks[].hardware_search` 中检查 `adaptive_seeds`、`early_stop`、实际生成数 `num_seeds` 和 `second_seed_decision`。动态模式的决策包含是否生成、结构和理由。主动停止时 `stop_reason=agent_stop`，具体依据见 `evaluation/inner_trace.jsonl` 的 `plan.why`。

```bash
python3 main.py "$task" "${egg[@]}" --no_joint_tuning --no_restructure --work_dir "$out/egg"
python3 main.py "$task" "${egg[@]}" --work_dir "$out/egg2"

```

### 核心消融：硬件联合调优 × 后续重构

Level 1–3 各选 20 个任务，四组复用相同的任务编号、模型、GPU、计时设置及搜索预算。**四组均追加 `--no_adaptive_seeds --no_early_stop`**，单独比较联合调优和后续重构。两项未同时开启时默认已固定预算。全开组须使用固定预算重新跑，不能直接复用动态版 EGG 2.0 主表结果。等候选预算的 `--matched_seed_budget` 也自动关闭两项动态策略。

| 联合调优 | 后续重构 | 搜索开关 |
|---|---|---|
| 关 | 关 | `--no_joint_tuning --no_restructure` |
| 开 | 关 | `--no_restructure` |
| 关 | 开 | `--no_joint_tuning` |
| 开 | 开 | 默认，省略这两个开关 |

仅开重构时，普通调优按阶段逐维进行，重构可占用一个阶段。在每项任务的 `hardware_search` 中核对 `policy=branch_hco` 以及对应的 `joint_tuning`、`restructure` 两个布尔值。

### 三阶段反馈与最终复测

硬件优化上限为三轮。开启联合调优后，每轮可任选并行、分块、内存中的一项或多项，有新依据时可重复维度。开启重构后，若有证据表明主要开销来自算法结构且普通调优无法消除，优先尽早重构，最多一次。允许提前停止时，Profile Agent 从第一轮起就可说明依据并退出，仍执行最终选优。连续两轮正确但未达推进门槛时，若没有新的、能解释端到端收益的方案，提示 Agent 优先停止。Profile Agent 根据当前保留源码、实测延迟和分支历史判断下一步，Code Agent 会收到与当前计划相关的一次失败记录，包括修改摘录和已验证的耗时变化。

Profile Agent 用 `why` 说明可消除的实测开销、新增代价和与历史尝试的区别，不再输出高、中、低潜力评分。联合调优要说明各维度如何相互补偿。重构需比较每次前向计算节省的工作与新增的打包、启动、同步或归约成本。

多个候选进入最终复测时，控制器保留最后一个阶段开始时的当前版本。四批复测使用不同输入种子（101–104），每批各候选共享输入和预热设置，执行顺序按正、反、反、正交错。候选须通过四批正确性检查，并在四批都快于当前版本，才可替换它；多个符合条件者取平均延迟最低者。当前版本验证失败时，在通过全部检查的候选中取平均最快者。逐批耗时记录在 `evaluation/inner_final_selection.json`。

若本轮允许重构，候选通过正确性检查且快于父版本，但结构核验无法确认其归类，则只参加最终复测，不推进搜索、不新建分支，也不计为已验证的重构收益。已判定越界的候选仍排除。此类候选在每批计时后用同一模型原地更新权重并再次对照参考输出，没有浮点参数时跳过该项。检查时间不计入延迟。查看 `unclassified_roles`、逐批的 `weight_update_check` 和 `winner_structure_unconfirmed` 区分性能结果与结构证据。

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
conda activate CudaForge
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
Check the compiler with `nvcc --version` and the profiler with `nsys --version` in the experiment environment.
