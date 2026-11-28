# 补充对照：在 JEV 检查时刻直接调用 VLA

新路线为 `pi05-checkpoint-replan`。复用已完成的 50 任务、每任务 10 场景实验，只补跑这一条路线，共 **500 次执行**。已有原生 VLA、JEV + VLA 和随机重规划的 1500 次结果保留。

## 检查点如何对齐

从旧实验 `full-clean-20261024T132502-8737a7` 的完整逐局记录提取 **1760 个实际 JEV 判断时刻**，包括判断“继续”与“重规划”的所有请求。新的 VLA 对照在相同场景、相同控制步直接重新预测，丢弃旧队列。动作队列耗尽时仍照常调用 VLA；两种触发重叠时只请求一次。

例如参考组的 JEV 在第 10、110 步判断，则对照组在第 10、110 步直接调用 VLA。中间队列耗尽时仍会调用，例如第 60 步。不会因对照组轨迹变化而重新计算“每 8 个机会”，否则其检查时刻可能变成 10、100 等，与参考不一致。

这是**冻结检查时刻的回放消融**，不是新的在线决策策略。对照组成功或达到预算时立即结束；参考 JEV 轨迹结束后，不外推其不存在的未来检查时刻，只按动作队列耗尽重规划。每局记录实际到达的参考检查点和超出参考轨迹的控制步数。两组实际 VLA 调用次数和执行长度可能不同，需一起报告。

## 保持一致的设置

- 使用旧实验全部 500 个有效场景的任务、种子和原始任务文本。直接读取冻结清单，省去重复专家场景筛选，不按新路线表现重新挑场景。
- 每局开始时严格匹配旧实验的图像、状态、任务指纹；指纹不一致作为环境错误，不算策略失败。
- 同一 π0.5 检查点 29999、官方 14 维动作接口、50 步动作块、10 步观察间隔，以及按场景与预测序号固定的采样噪声。
- 官方 `demo_clean` 场景、各任务原有步数预算、相同运行环境及权重；不修改机器人动作、物理参数或成功条件。
- 正式执行不调用 JEV 判断。启动器仍保持原有两模型服务常驻，避免额外改变 VLA 的显存驻留环境；服务启动、模型预热单独计时。
- 冻结清单只包含场景身份、初态指纹、检查时刻和参考轨迹长度。参考成功标签、未来画面和专家动作不进入新策略；旧结果只在完成后用于对比。

旧结果归档 SHA-256：`32de0e62a31f93a20f453f98937ba68feb03b4cb90d685d00bf576a977a84cdd`。冻结检查清单 SHA-256：`a4ea741a218e76617e7de93fda47622d15f8709580295a00f1c84e9a5058636f`。

## DLC 页面与命令

克隆上一轮成功的 DLC 配置，保持镜像、OSS → `/mnt/oss`、CPFS → `/mnt/data`、`NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`、**1 Worker / 1 张 H20**。保持此前实际成功的 CPU、内存、共享内存规格，`/tmp` 至少 100 GiB 可用。不改全局环境，不下载新模型。

新发布版本：`/mnt/oss/users/zyh/releases/jev-robotwin2-checkpoint-replan-20261031-v1`。先提交一个场景、最多 40 步的接口检查：

```bash
python3 -u /mnt/oss/users/zyh/releases/jev-robotwin2-checkpoint-replan-20261031-v1/dlc_robotwin_scale.py \
  --config /mnt/oss/users/zyh/releases/jev-robotwin2-checkpoint-replan-20261031-v1/job.json \
  --profile smoke --gpus 1
```

成功后新建正式任务，使用相同配置：

```bash
python3 -u /mnt/oss/users/zyh/releases/jev-robotwin2-checkpoint-replan-20261031-v1/dlc_robotwin_scale.py \
  --config /mnt/oss/users/zyh/releases/jev-robotwin2-checkpoint-replan-20261031-v1/job.json \
  --profile full-clean --gpus 1
```

`--plan` 只读显示计划，不加载模型。附加 `--tasks open_microwave` 可以按单任务补测（10 次），输出明确标记任务子集。冻结清单只对应 clean 场景，不允许用这份时序运行 `full-randomized`。

## 结果与解释

输出：`/mnt/oss/users/zyh/experiments/robotwin2-checkpoint-replan-v1/<profile>-<时间>-<后缀>/`。

总 `report.json` 包含本组成功率、执行耗时、调用次数和 `reference_comparison`，按相同场景对比旧三组的成功增减及共同成功场景耗时。`lane-00/results.tar.gz` 保留逐局完整动作、触发原因、GIF、MP4 和服务日志。

本组与旧实验运行日期不同，耗时属于跨次运行的描述性对照，不能把差异完全归因于策略。若 JEV 比“相同时刻一律重规划”完成率更高，支持选择性保留动作队列的价值；若后者相近或更好，则需要重新评估 JEV 判断的额外贡献。实际结果以新组运行后为准。

仍沿用流程结束后集中归档，未增加自动断点续跑。新旧归档和 release 均不覆盖，用户在 DLC 页面提交任务，准备过程不占用 GPU。
