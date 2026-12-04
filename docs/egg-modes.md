# 在 EGG 和 EGG 2.0 之间切换

两种模式都从 `egg2` 分支的 `main.py` 启动。沿用已有运行命令中的算子、GPU 和模型服务参数，只调整下表中的搜索参数。

| 要运行的模式 | 搜索参数 | 硬件优化流程 |
|---|---|---|
| EGG（统一反馈基线） | `--no_joint_tuning --no_restructure` | 从算法分析后的候选中选出起点，按并行映射、分块、内存优化的既定阶段推进。 |
| EGG 2.0 | 默认 | 默认生成两个 seed，从算法分析后的领先候选开始。三个硬件阶段共享预算，可联合调整并行映射、分块和内存访问，也可重构一次。新结构达到推进门槛后成为下一轮起点；另一初始分支保留到最终复测。 |
| EGG 2.0 加分支切换 | `--branch_switch` | 在上述功能基础上，允许 Profile Agent 按证据选择另一初始分支进行优化。 |

旧命令若省略所有模式开关，现在会运行 EGG 2.0。两项全关同样使用三阶段控制器、失败反馈和最终复测。单独使用 `--inner_hco` 运行单分支自适应模式。

旧实验仍可使用 `--branch_policy`：`restructure` 对应新版默认策略，`full` 对应显式开启分支切换，`fixed` 和 `switch` 用于关闭重构的消融。复现旧版默认配置时请显式传 `--branch_policy full`。`--branch_switch` 与 `--branch_policy` 二选一。

EGG 2.0 默认保留 2% 的推进门槛（`--inner_min_gain 0.02`）。连续低收益仍会记入历史，后续硬件阶段在剩余预算内继续。通过正确性检查的更快候选仍可参与最终复测。

## 2.0 硬件阶段的独立消融

| 搜索开关 | 普通硬件调优 | 后续结构重构 |
|---|---|---|
| 无 | 可联合 P/T/M | 开 |
| `--no_restructure` | 可联合 P/T/M | 关 |
| `--no_joint_tuning` | 按阶段仅调 P、T 或 M | 开 |
| `--no_joint_tuning --no_restructure` | 按阶段仅调 P、T 或 M | 关 |

四组均保留初始化阶段的双 seed 和算法分析，初始分支切换默认关闭。重构占用一个硬件阶段。
`tasks[].hardware_search` 中的 `joint_tuning` 和 `restructure` 记录实际配置。逐维限制作用于计划、生成和修复提示；发表结果时应结合源码 diff 检查实际修改的维度。

单／双 seed 等预算实验用 `--matched_seed_budget --num_seeds 1` 或 `--matched_seed_budget --num_seeds 2`，详见 [README 实验配置](../README.md)。

## 两种模式共用的性能采样

所有任务和实验组统一使用 `--profiler nsys`，省略该参数也使用 Nsight Systems。正式计时和时间线采样分开进行。

## 同一算子的运行示例

在仓库根目录用 Bash 或 Zsh 执行。示例使用 RTX PRO 5000 和 Level 1 的 LogSoftmax。将已有命令中的模型服务参数填入 `service` 数组；留空会使用仓库的默认模型配置。

```bash
# 请先按 README 设置 DASU_API_KEY
service=(--server_type dasu --model_name gpt-6.2-sol)
common=(KernelBench/level1/24_LogSoftmax.py
        --gpu "NVIDIA RTX PRO 5000 72GB Blackwell" --profiler nsys
        --num_seeds 2 --num_steps 3 --warmup 5 --repeat 20 --tol 0.01 --rtol 0.01)

# EGG
python3 main.py "${common[@]}" "${service[@]}" --no_joint_tuning --no_restructure --work_dir run/egg

# EGG 2.0
python3 main.py "${common[@]}" "${service[@]}" --work_dir run/egg2
```

## 确认模式

打开对应输出目录下本次批次的 `summary.json`，查看每个算子的 `tasks[].hardware_search`。两组的 `policy` 均为 `branch_hco`，用 `joint_tuning` 和 `restructure` 区分两组，默认 `branch_policy` 为 `restructure`，显式启用分支切换后为 `full`。要查看每一轮实际扩展了哪个分支、是否发生重构，打开该算子的 `evaluation/inner_trace.jsonl`。
