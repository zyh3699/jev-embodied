# RoboTwin 全 50 任务：DLC 单卡与多卡评测

固定版本：`/mnt/oss/users/zyh/releases/jev-robotwin2-full50-20261021-v1`。

当前使用单卡。已发布版本支持 `--gpus 1`，下方命令明确传入该参数，无需覆盖旧版本或重装环境。本地启动脚本的默认 GPU 数量也已调整为 1；旧发布版本的默认值保持不变，因此运行旧版本时请保留显式参数。

## 实验设置

沿用已通过 DLC 验证的 π0.5 检查点 29999、Mapika/decider-2b-vision 权重、CUDA 12.1 基础运行包及独立 SAPIEN/CuRobo 仿真包。代码作为新版本归档，旧版本与旧结果保留。

`full-clean`：官方 50 个任务，每任务 10 个有效种子，3 条路线，共 **1500 个 episode**。从种子 1000 开始，每任务最多尝试 100 个种子，先按官方专家可解性筛选；有效性筛选在模型 rollout 之前完成，各路线使用完全相同的场景、任务和初态。当前六个开发任务与新增 44 个任务分开统计；新增任务指门控开发集以外的任务，VLA 仍是共同训练权重。

| 路线 | 策略 |
|---|---|
| `pi05-native` | 执行原生 50 步后再请求动作 |
| `pi05-decider-sparse` | 固定 10 步观察边界、每 8 个可复用边界调用 Decider；继续阈值 0.55、证据阈值 0.65 |
| `pi05-random-sparse` | 相同稀疏检查频率，以固定概率触发重规划，完全独立于图像与模型判断 |

随机对照的概率为 `41/145 ≈ 0.28276`，来自上一轮六任务开发实验的 41 次提前重规划 / 145 次门控请求。它匹配开发集的触发概率，**并非严格匹配新测试中实际发生的 VLA 调用次数**；实际次数分别记录。模型采样噪声按场景和预测序号固定，随机对照使用独立的随机数流。

各任务使用官方自己的步数上限（400～1700 步）；正式评测外层 `max_steps=0` 表示读取该上限。场景准备不足、初态不一致、服务异常和缺失 episode 单独记录；汇总保留原计划分母，完整性标志为 false，避免把环境错误计为策略失败或静默删掉困难任务。

## 多 GPU 怎么工作

单个 DLC Worker 内，每张卡对应一条完整流程：VLA、Decider 和一个仿真进程。任务按官方步数预算进行确定性分片；同一场景的三条路线在同一张卡上依次运行。每条流程分别绑定 CUDA UUID、渲染 PCI 设备、端口、CPU 核心和缓存目录。

运行环境、源码和资产在该 Worker 的 `/tmp` 只恢复一次，各 GPU 共用只读资产。逐步日志和 GIF/MP4 先写本地，再按 GPU 流程打包成少量归档写入个人 OSS。未采用 DDP，也不把单次模型请求拆到多卡。

1、2、4、8 卡均由同一启动脚本支持。卡数增加可以并行处理更多任务；总体加速受任务长短、CPU、存储和启动恢复开销影响。并行测试的耗时属于该资源配置下的测评结果，推理延迟需另做独占设备测试。

## DLC 页面配置

当前推荐 **1 Worker、1 张 H20、16 核 CPU、128 GiB 内存、16 GiB 共享内存**，作为沿用原每卡资源配比的起始配置。GPU 卡数要与命令中的 `--gpus` 一致。后续恢复 4 卡可用 64 核 CPU、512 GiB 内存、64 GiB 共享内存；8 卡可用 128 核 CPU、1024 GiB 内存、128 GiB 共享内存，以配额和节点可用规格为准。

- 沿用此前成功的 Ubuntu 22.04 / Python 3.11 GPU 镜像。
- OSS：组内 bucket 根路径 → `/mnt/oss`，可写。
- CPFS：组内已有文件系统根路径 `/` → `/mnt/data`，读取已有模型目录。
- 创建任务前配置环境变量：`NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`。
- 保留调度器的 GPU 可见性设置；启动脚本仅在已分配的设备范围内为各子进程缩小可见设备。
- 单卡 `/tmp` 建议至少 100 GiB 可用；4 卡至少 120 GiB，8 卡至少 160 GiB。共享内存与 `/tmp` 磁盘分别计算。
- Worker 数量保持 1；任务内自行启动 GPU 流程，直接执行下面命令，使用普通 Python 启动。

## 启动命令

先提交单卡链路检查，一个场景、每路线最多 40 步，总计 3 个短 episode；此检查验证接口与执行链路，不用于评价任务成功率：

```bash
python3 -u /mnt/oss/users/zyh/releases/jev-robotwin2-full50-20261021-v1/dlc_robotwin_scale.py \
  --config /mnt/oss/users/zyh/releases/jev-robotwin2-full50-20261021-v1/job.json \
  --profile smoke --gpus 1
```

通过后复制配置，新建正式任务：

```bash
python3 -u /mnt/oss/users/zyh/releases/jev-robotwin2-full50-20261021-v1/dlc_robotwin_scale.py \
  --config /mnt/oss/users/zyh/releases/jev-robotwin2-full50-20261021-v1/job.json \
  --profile full-clean --gpus 1
```

单卡正式评测仍是 50 个任务、每任务 10 个场景、三条路线共 1500 个 episode，全部任务串行执行。单卡耗时预计比四卡长，不能承诺固定倍数。

此前的外部终止、OSS 挂载断开和结束时才集中归档的问题，并未因切换单卡得到修复。旧版本没有自动断点续跑；避免直接把完整单卡长任务当作已具备中断恢复能力的方案。资源紧张时，建议先按任务分批提交，每个任务结束即可独立归档，例如：

```bash
python3 -u /mnt/oss/users/zyh/releases/jev-robotwin2-full50-20261021-v1/dlc_robotwin_scale.py \
  --config /mnt/oss/users/zyh/releases/jev-robotwin2-full50-20261021-v1/job.json \
  --profile full-clean --gpus 1 --tasks open_microwave
```

此命令仅测一个任务，共 30 个 episode，报告会标记为任务子集；更换任务名后再提交下一批，仍使用原种子、门控参数和三路线设置。每批会重复恢复运行环境，但没有额外模型下载。各批结果独立存放，不能将单批结果宣称为全 50 任务结果。

若页面分配了 4 或 8 张卡，改为 `--gpus 4` 或 `--gpus 8`，同时相应增加 CPU、内存和临时磁盘。脚本会检查实际可见设备，分配不足直接退出。

`--plan` 仅输出任务分片与 episode 数，无环境恢复、模型加载或评测写入。可附加 `--tasks task_a task_b` 对明确选定的任务单独复测；此时结果范围标注为该任务子集。

Clean 完成后，可另提交 `--profile full-randomized`，运行同一套门控参数和官方随机化场景。两种设置独立归档，分别汇总。

## 结果

主日志输出 `Group results:`：

```text
/mnt/oss/users/zyh/experiments/robotwin2-full50-v1/
  <profile>-<UTC时间>-<后缀>/
    run.json                  # 任务分片、GPU UUID、CPU 绑定、源码身份
    status.json               # 各流程退出状态、总任务耗时、完整性
    report.json               # 总汇总、任务成功率、成对增益/损失、置信区间
    lane-00-launcher.log
    lane-00/
      archive.json
      report.json
      results.tar.gz          # 本流程所有 GIF/MP4、详细动作及服务日志
    lane-01/ ...
```

汇总同时提供成功率、任务等权平均、每任务结果、Wilson 区间，以及相对原生的成对新增/损失案例。成对成功率差还提供任务层面的 bootstrap 区间。报告区分总体任务耗时和共同成功场景耗时，完整动作证据保存在各 episode 的 `result.json` 与 `transitions.jsonl` 中。

只对单个结果归档进行复制、下载和本地解压；保持 OSS 作为少量大文件与摘要的持久存储。每条流程独立归档，某条流程异常时其他流程继续运行并保留结果；以 `status.json` 和总报告的完整性标志判断最终是否完成。

## 验证边界

本版本复用已在单卡 DLC 完成过真实评测的模型与仿真环境；多卡编排、随机对照及完整任务目录会单独做测试。服务器 DSW 只有两张卡且已有服务，因此只进行小型双卡设备绑定检查和必要的接口检查；实际 4/8 卡冷启动由用户提交的 DLC `smoke` 确认。任何结果仅在真实执行后记录，不预先宣称成功率或加速倍数。
