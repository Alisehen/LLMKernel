# 在 EGG 和 EGG 2.0 之间切换

两种模式都从 `egg2` 分支的 `main.py` 启动。沿用已有运行命令中的算子、GPU 和模型服务参数，只调整下表中的搜索参数。

| 要运行的模式 | 搜索参数 | 硬件优化流程 |
|---|---|---|
| EGG（会议版流程） | 省略 `--branch_hco` 和 `--inner_hco` | 从算法分析后的候选中选出起点，按并行映射、分块、内存优化的既定阶段推进。 |
| EGG 2.0 | `--branch_hco` | 默认生成两个 seed，从算法分析后的领先候选开始。三个硬件阶段共享预算，可联合调整并行映射、分块和内存访问，也可重构一次。新结构达到推进门槛后成为下一轮起点；另一初始分支保留到最终复测。 |
| EGG 2.0 加分支切换 | `--branch_hco --branch_switch` | 在上述功能基础上，允许 Profile Agent 按证据选择另一初始分支进行优化。 |

日常切换只需加上或去掉 `--branch_hco`。回到 EGG 时也去掉显式传入的 `--branch_switch` 和 `--inner_hco`。单独使用 `--inner_hco` 运行单分支自适应模式。

旧实验仍可使用 `--branch_policy`：`restructure` 对应新版默认策略，`full` 对应显式开启分支切换，`fixed` 和 `switch` 用于关闭重构的消融。复现旧版默认配置时请显式传 `--branch_policy full`。`--branch_switch` 与 `--branch_policy` 二选一。

EGG 2.0 默认保留 2% 的推进门槛（`--inner_min_gain 0.02`）。连续低收益仍会记入历史，后续硬件阶段在剩余预算内继续。通过正确性检查的更快候选仍可参与最终复测。

## 2.0 硬件阶段的独立消融

| 在 `--branch_hco` 后追加 | 普通硬件调优 | 后续结构重构 |
|---|---|---|
| 无 | 可联合 P/T/M | 开 |
| `--no_restructure` | 可联合 P/T/M | 关 |
| `--no_joint_tuning` | 按阶段仅调 P、T 或 M | 开 |
| `--no_joint_tuning --no_restructure` | 按阶段仅调 P、T 或 M | 关 |

四组均保留初始化阶段的双 seed 和算法分析，初始分支切换默认关闭。重构占用一个硬件阶段。
`tasks[].hardware_search` 中的 `joint_tuning` 和 `restructure` 记录实际配置。逐维限制作用于计划、生成和修复提示；发表结果时应结合源码 diff 检查实际修改的维度。

单／双 seed 等预算实验用 `--matched_seed_budget --num_seeds 1` 或 `--matched_seed_budget --num_seeds 2`，详见 [README 实验配置](../README.md)。

## 两种模式共用的性能采样

两组对照均建议显式使用 `--profiler auto`。常规采样优先使用 Nsight Compute（`ncu`）；当 GPU 性能计数器访问被拒时，自动回退到 Nsight Systems（`nsys`）采集 CUDA 时间线。当前实现只对计数器权限错误触发这个回退，其他 NCU 错误会记录警告。省略参数时，当前 CLI 默认为 `ncu`；显式指定 `--profiler nsys` 会直接使用时间线采样。

EGG 2.0 另有一步结构核验。需要核对实际执行的 kernel 时，控制器会复用已有的 Nsight Systems 时间线；缺少时间线时会单独采集。这一步独立于常规采样的回退策略。

## 同一算子的运行示例

在仓库根目录用 Bash 或 Zsh 执行。示例使用 RTX PRO 5000 和 Level 1 的 LogSoftmax。将已有命令中的模型服务参数填入 `service` 数组；留空会使用仓库的默认模型配置。

```bash
service=()
common=(KernelBench/level1/24_LogSoftmax.py
        --gpu "NVIDIA RTX PRO 5000 72GB Blackwell" --profiler auto
        --num_seeds 2 --num_steps 3 --warmup 5 --repeat 20 --tol 0.01 --rtol 0.01)

# EGG
python3 main.py "${common[@]}" "${service[@]}" --work_dir run/egg

# EGG 2.0
python3 main.py "${common[@]}" "${service[@]}" --branch_hco --work_dir run/egg2
```

## 确认模式

打开对应输出目录下本次批次的 `summary.json`，查看每个算子的 `tasks[].hardware_search`。EGG 的 `policy` 为 `fixed`；EGG 2.0 的 `policy` 为 `branch_hco`，默认 `branch_policy` 为 `restructure`，显式启用分支切换后为 `full`。要查看每一轮实际扩展了哪个分支、是否发生重构，打开该算子的 `evaluation/inner_trace.jsonl`。
