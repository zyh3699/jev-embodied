# RoboTwin 2.0：DLC 运行说明

## 启动配置

固定版本：`/mnt/oss/users/zyh/releases/jev-robotwin2-dlc-20261019-v1`。代码、资产、Python/CUDA 环境均已归档；GPU 任务离线恢复，不现场下载或安装依赖。

| DLC 项目 | 配置 |
|---|---|
| 资源配额 | 组内 `灵骏智算-world_model` |
| Worker / GPU | 1 节点、1 张 H20 |
| CPU / 内存 / 共享内存 | 23 核 / 225 GiB / 32 GiB |
| 镜像 | 使用此前成功运行 adaptive 实验的 Ubuntu 22.04、Python 3.11 GPU 镜像；实际模型与仿真使用归档环境，不使用镜像自带 PyTorch |
| OSS | `oss://ali-pai-tz-bj-oss.oss-cn-beijing-internal.aliyuncs.com/` → `/mnt/oss`，可写 |
| CPFS | 组内已有 `ai-cpfs` 文件系统，文件系统路径 `/` → `/mnt/data`；本实验只读已有权重 |
| 环境变量 | `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics` |
| 临时磁盘 | `/tmp` 启动时至少有 80 GiB 可用；不需要在页面挂载 `/tmp` |

环境变量在 DLC 页面“环境变量”中填写，必须在容器创建前生效。不要手工填写 `CUDA_VISIBLE_DEVICES`，保留调度器分配。共享内存不是临时磁盘；不要把环境或资产解压到 OSS。没有 CPFS 选项时，需要管理员将现有文件系统授权给此工作空间，不能新建另一块空盘代替。

### 先做一次链路检查

在“启动命令”粘贴：

```bash
python3 -u /mnt/oss/users/zyh/releases/jev-robotwin2-dlc-20261019-v1/dlc_robotwin.py \
  --config /mnt/oss/users/zyh/releases/jev-robotwin2-dlc-20261019-v1/job.json \
  --profile smoke
```

`smoke` 使用 `open_microwave`、1 个有效种子、4 条路线，各执行最多 40 步，检查模型、动作、门控、仿真和结果归档。**40 步到上限是正常结束，不用于判断完整任务成功率。** 任一门控请求异常会使检查失败，不会把静默回退当成门控正常工作。

启动会校验归档身份，在任务自己的 `/tmp` 恢复环境、源码和资产，进行 GPU 矩阵运算及 SAPIEN 渲染检查，启动两个本地模型服务，运行测评，再将结果打包写回个人 OSS。冷启动恢复耗时单独记录，不算成模型推理速度。

### 再跑六任务测评

复制成功的 DLC 配置，新建任务，仅将最后一项改为：

```bash
python3 -u /mnt/oss/users/zyh/releases/jev-robotwin2-dlc-20261019-v1/dlc_robotwin.py \
  --config /mnt/oss/users/zyh/releases/jev-robotwin2-dlc-20261019-v1/job.json \
  --profile development
```

任务：`open_microwave`、`open_laptop`、`handover_block`、`lift_pot`、`stack_bowls_three`、`put_bottles_dustbin`。每任务取 5 个有效种子，4 条路线，共 120 个 episode；每个 episode 外层上限 2000 步，环境仍按官方各任务自身步数上限提前结束。每任务最多尝试 20 个种子，不足 5 个有效场景时报告准备错误，不悄悄减少样本数。

## 实验内容

本轮使用官方 RoboTwin 数据共同训练的 π0.5 Aloha AgileX 检查点 `29999`，统计文件为 `RoboTwin_lerobot_v30`。这不是未见任务泛化实验。输入为三相机 RGB、任务文本、14 维本体状态；π0.5 原生输出 50 步的双臂关节/夹爪动作，保留官方增量与绝对关节转换，不增加抓放、物体坐标或接触轨迹规则。

| 路线 | 何时请求新 π0.5 动作 |
|---|---|
| `pi05-native` | 原生 50 步动作耗尽后 |
| `pi05-short` | 每执行 10 步后 |
| `pi05-decider-compact` | 每 10 步由门控选择继续已有动作或重新请求；动作耗尽必重规划 |
| `pi05-decider-sparse` | 每 8 个可复用检查点调用一次门控，其余检查点直接继续；动作耗尽必重规划 |

门控为本地 `Mapika/decider-2b-vision`，属于第三方 JEV 式判别模型，**不是 AutoTrust JEV-27B-VL**。读取任务、前后相机图像、本体状态、近期执行效果和下一段数值动作，输出“继续 / 重规划”及证据置信度，不生成或改写动作。不向模型提供物体真值位置、成功标签或专家动作。门控概率阈值 0.55、证据阈值 0.65 尚未做机器人数据校准；稀疏路线未经门控的复用单独计数。请求异常时回退到短周期路线并记录错误。

四路线使用相同官方专家可解的场景种子、任务描述和初始状态；首次控制前严格核对图像及状态指纹。π0.5 的采样噪声按场景和预测序号固定，不按路线改变。专家只用于官方场景有效性筛选，不参与模型 rollout。

每个 episode 的模型预热单独计时；主要耗时 `rollout_seconds` 包含执行、图像获取、模型请求及等待。`vla_seconds`、`gate_seconds` 和调用次数分别记录；不能只以减少 VLA 调用次数声称整体加速。原生 50 步路线同样参加比较，用于判断门控是否真正优于直接复用完整动作。

## 结果与 GIF

任务日志中会出现 `Results:` 和 `Archived:`。输出目录为：

```text
/mnt/oss/users/zyh/experiments/robotwin2-adaptive-v1/
  <profile>-<UTC时间>-<随机后缀>/
    report.json
    archive.json
    results.tar.gz
    failure.json          # 出错时
```

只向 OSS 写少量归档和汇总，不直接写每帧。把 `results.tar.gz` 复制到本地磁盘或任务 `/tmp` 后解压；不要在 OSS 上解压。归档包含：

```text
output/
  job-config.json, driver.json, gpu-checks.json, render.json
  restore-timing.json, startup.json
  pi05-service.log, gate-service.log
  evaluation/
    report.json, case-preparation.json
    <任务-种子>--<路线>/
      result.json, transitions.jsonl, warmup.json, worker.log
      rollout.gif, rollout.mp4
```

`result.json` 的 `events` 保存完整预测动作、门控输入与决定，`transitions.jsonl` 保存逐步动作和前后本体状态。GIF/MP4 是三相机动作预览，按控制步采样、固定预览帧率播放，不表示真实运行速度。`archive.json` 包含结果归档 SHA-256、退出状态和任务总耗时。

## 已验证范围

2026-10-19：21 项 RoboTwin 测试与 37 项既有 adaptive 测试通过；DSW 实际完成官方 `open_microwave` 场景筛选、同初态四路线各 40 步、真实 π0.5/门控调用，门控请求无异常，并生成 GIF/MP4。H20 的 CuRobo 融合 LBFGS 内核发生非法指令后，统一改用 CuRobo 官方支持的 PyTorch 优化器后端，实际 reset、专家筛选和 rollout 已通过。未更改任务成功条件、物理参数或 VLA 输出。

仿真包为 Python 3.10.21、PyTorch 2.4.1/CUDA 12.1、SAPIEN 3.0.0b1、CuRobo 0.7.8、Warp 1.0.2，使用私有 CUDA 工具链及图形加载配置，无系统安装。基础 CUDA 12.1 模型包沿用此前在 DLC 驱动 535.183.06 上验证过的包；新仿真包面向 H20 / sm_90。

DSW 当前已有其他服务占用显存，接口检查将 π0.5/仿真放 GPU0、门控放 GPU1，没有停止已有服务，也不把双卡耗时当单卡成绩。**新 RoboTwin 包在 DLC 实际节点的单卡冷启动仍需由第一次 `smoke` 验证；尚无正式六任务成功率或加速结论。**

持久文件在个人 OSS，模型在获准 CPFS 模型目录；任务结束后临时环境可丢弃，后续任务直接复用归档。不修改全局环境、其他人的目录或 Git 身份，不需要 API 密钥，也未推送 GitHub。
