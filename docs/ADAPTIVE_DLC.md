# π0.5 + 本地视觉决策：DSW 调试与 DLC 提交

后续状态：CUDA-12 运行包已构建，并通过 DLC 的 48 局 development（48/48 成功），但 Decider 未获得加速。下一轮独立版本、详细结果和启动命令见 [门控成本实验 v2](ADAPTIVE_EFFICIENCY_V2.md)。以下诊断/构建步骤保留为部署记录，不要重新构建已存在的包。

## 当前状态：诊断完成，下一步构建候选环境（2026-10-18）

DLC 任务 `dlc19soqh7rd5csd` 的首次 smoke 在 Decider 移入 GPU 时失败：旧运行包为 CUDA 13.0，而该节点暴露的 CUDA 驱动 API 为 `12020`。文件检查通过不等于 GPU 可用。

部署代码已加入诊断、GPU 运算检查和运行包版本标记；`job.json` 现在指向新的 CUDA 12.1 **候选包**，而不是继续使用已知不兼容的旧包。候选包尚未下载依赖、构建或通过实际 GPU 验证，故文件预检暂时不应为全通过。不要因此切回旧 CUDA 13 包或跳过检查。

诊断任务 `driver-diagnostics-20261018T040040-1` 已确认 H20 节点驱动为 `535.183.06`、实际 CUDA 驱动 API 为 `12020`，且 DLC 镜像中未找到 `uv`。这证实了原 CUDA 13 环境的不兼容，不是模型权重缺失。没有修改节点驱动或全局环境。

用户已同意候选环境的数 GiB 依赖下载。个人工具副本使用 DSW 已有的 `uv 0.12.5`，位置为 `/mnt/oss/users/zyh/tools/uv-0.12.5-linux-x86_64/uv`；SHA-256 为 `b65f23a420c4acc96427efb30e5ed9bc0f7e25d2d712000f6ede77c1a0de5f46`。构建入口会核对哈希并复制到本次容器的专用 `/tmp` 后执行，不安装到全局目录。

**下一次提交新的 DLC 构建任务**，名称建议 `zyh-adaptive-runtime-cu121-build`，沿用诊断任务有效的镜像、OSS/CPFS 挂载及组内配额；启动命令：

```bash
bash /mnt/oss/users/zyh/releases/jev-adaptive-20261016/deployment/adaptive/build-cu121.sh
```

此任务不加载模型、不运行实验。可以沿用单卡配置以减少配置变动，但构建本身不使用 GPU；任务完成即退出，不保留实例。最长运行时间可先设 4 小时，是否继续或延长以真实日志为准。构建日志保存到个人目录的 `experiments/adaptive-vla/runtime-build-cu121-*/build.log`。构建前必须有足够临时磁盘空间，脚本会检查基底解压体积加 12 GiB 的余量。若失败，不要覆盖残留候选归档或在 DSW 删除已有环境，应先检查日志。

以下是已完成的诊断命令，仅供复查：

```bash
python3 /mnt/oss/users/zyh/releases/jev-adaptive-20261016/scripts/dlc_adaptive.py --config /mnt/oss/users/zyh/releases/jev-adaptive-20261016/deployment/adaptive/job.json --diagnostics-only
```

此模式只检查节点驱动、实际加载的 `libcuda` 和 `uv` 是否存在，不恢复 8.65 GiB 运行包，不加载模型，不运行实验。输出位于 `experiments/adaptive-vla/driver-diagnostics-<UTC>-<pid>/driver-diagnostics.json`；诊断成功不代表模型兼容。

本轮研究的是：保持同一个 `pi05_libero` 动作策略不变，由本地 `Mapika/decider-2b-vision` 决定是否复用剩余动作。没有 Qwen 像素规划、手写抓放候选、远端 GPT 或远端 Jev。

Mapika/decider 是第三方的 JEV 风格开源决策模型，不是 AutoTrust 官方 JEV 权重；本轮以其原生视觉接口验证动作复用框架，不将其结果等同于官方 JEV 的能力。

本协议是 **LIBERO 锁步实验**：所有路线在推理期间暂停仿真，等待时间完整计入墙钟。它不包含 RTC，不代表真实机器人在推理等待期间仍可及时处理扰动，也不提供尚未测量的端侧能耗结论。

## 文件与数据位置

| 内容 | 服务器位置 |
|---|---|
| 本次独立代码 | `/mnt/oss/users/zyh/releases/jev-adaptive-20261016` |
| Decider 视觉权重 | `/mnt/data/share/checkpoints/Mapika/decider-2b-vision` |
| 固定版本 Decider 源码 | 代码目录下 `third_party/decider` |
| 已有 π0.5 权重 | `/mnt/oss/users/zyh/models/openpi/pi05_libero` |
| 新 CUDA 12.1 候选运行包 | `/mnt/oss/users/zyh/runtime/adaptive-runtime-cu121-20261018-v1.tar.gz`，尚未生成 |
| 保留的旧运行包/构建基底 | `/mnt/oss/users/zyh/runtime/adaptive-runtime-20261016.tar.gz`，不覆盖、不删除 |
| DLC 容器内临时解包路径 | `/tmp/phase2-bootstrap`，因旧 venv 使用绝对路径而固定 |
| 结果、日志、GIF、MP4 | `/mnt/oss/users/zyh/experiments/adaptive-vla` |

π0.5 复用历史已下载的个人副本，避免再次下载、擅自搬动或向共享目录复制大量旧权重。新 Decider 权重使用组内共享模型目录。`/tmp` 不是持久权重位置；DLC 的临时运行环境由个人目录内经过校验的归档恢复。

模型版本及逐文件校验在 [`model-lock.json`](../deployment/adaptive/model-lock.json)。模型权重 SHA-256、源代码 commit 和运行环境都需要固定；不能用浮动 `latest` 替换后混合统计。

## 实验路线与预算

| 路线 | 每执行 5 步以后做什么 |
|---|---|
| `pi05-fixed` | 重新调用 π0.5 |
| `pi05-long` | 继续执行队列，累计最多执行原预测的 20 步 |
| `pi05-threshold` | 双相机与规划时图像的平均变化超过阈值时重规划 |
| `pi05-shadow` | 记录 Decider 建议，但仍每 5 步重规划，用于旁路调试 |
| `pi05-decider` | Decider 判断是否继续；证据不足、概率未过阈值、请求失败或队列耗尽时重规划 |

Decider 读取同样的任务、双相机 RGB、机器人本体状态、最近执行动作和下一段待执行动作。参考/当前画面组成一张标有时间角色与相机名称的对照图。它不接收深度、物体真值位姿、环境奖励或成功谓词。

原模型未针对机器人动作复用训练。`0.8` 仅是冻结的初始门控阈值，不是执行成功率。两个问题的输出也不是独立的安全保证。失败后的 π0.5 回退单独计数，不能当作 Decider 判断正确。

| 提交配置 | 规模 | 用途 |
|---|---|---|
| `smoke` | 1 初态 × 3 路线 × 最多 30 步 | 检查环境、服务、图像输入与执行，不要求完整任务成功 |
| `development` | 6 任务 × 2 初态 × 4 路线，共 48 局 | 比较成功率、模型调用和完整耗时 |
| `holdout` | 5 个不同任务 × 2 初态 × 4 路线，共 40 局 | 参数冻结以后评估，不据此声称任务从未出现在 π0.5 训练或项目历史中 |

每局正式预算 500 步、1800 秒；所有路线同预算，逐步读取 LIBERO 官方成功谓词。运行顺序随 case 轮换，防止一个模式始终先承受冷启动。模型首次启动和环境恢复时间单独保留；门控的拼图、网络及推理开销计入 rollout。未测量功耗，不能由调用次数推算能耗。

`max_plan_steps=20` 是队列上限，不补齐或外推模型动作；本次 DSW 的策略服务实际返回 10 步，所以最多复用这 10 步。case 的 seed 控制环境，不能据此保证 π0.5 服务的内部采样噪声在各路线间完全相同；配对的是初始仿真状态和图像，不是每次预测动作。

## 提交前检查

先运行 CPU 文件检查，不启动模型、不提交 DLC：

```bash
python3 /mnt/oss/users/zyh/releases/jev-adaptive-20261016/scripts/dlc_adaptive.py \
  --config /mnt/oss/users/zyh/releases/jev-adaptive-20261016/deployment/adaptive/job.json \
  --preflight-only
```

该命令只检查文件，输出明确标记 `scope: files_only`、`gpu_verified: false`，不能当成 GPU 验证。新包尚未构建时，`runtime_archive` 为 false 是预期状态。完整的 SHA-256 校验由模型准备脚本和运行包恢复负责。DLC 镜像应使用 Python 3.11.8 或更高版本，以及能够访问 NVIDIA 驱动和 EGL 的 Linux GPU 镜像。

## 构建候选环境（诊断后、明确同意依赖下载后才执行）

候选顶层版本为 `torch==2.5.1+cu121`、`torchvision==0.20.1+cu121`、`transformers==5.18.0`；其余三个环境继承 SHA-256 固定的基底，π0.5 的 JAX 保持 0.5.3 CUDA-12 分支。版本来自现有依赖要求和官方构建渠道，但**没有经过解析安装或 DLC GPU 验证**。

先在任意已有 Python 的环境预览计划，默认不写文件、不下载：

```bash
python3 /mnt/oss/users/zyh/releases/jev-adaptive-20261016/scripts/build_dlc_compatible_runtime.py
```

实际构建会下载数 GiB 软件依赖，本轮已得到用户同意；若组内另有流量审批仍需遵守。只能在**新的专用 Linux x86_64 容器**执行；不能在已有 `/tmp/phase2-bootstrap` 的 DSW 上运行，也不能为了让脚本通过而删除旧环境。推荐使用本页开头的封装入口，它已指定个人目录中的 `uv`。手动执行构建器时，也必须明确指定该工具：

```bash
python3 /mnt/oss/users/zyh/releases/jev-adaptive-20261016/scripts/build_dlc_compatible_runtime.py --uv /mnt/oss/users/zyh/tools/uv-0.12.5-linux-x86_64/uv --execute --allow-downloads
```

脚本校验旧基底，恢复到新容器中的原绝对路径，保留三个已有环境，只重建 Decider 的 venv。它先解析完整带哈希依赖锁，再按锁安装，并检查 CPU 导入和具体版本。`gate-requirements.lock`、`gate-installed.txt`、环境标记及归档 `.json/.sha256` 保存构建信息。CPU 导入通过后才能生成归档；归档仍标记 `gpu_validated: false`。

新包构建完成后，在目标 DLC 节点提交下面的 GPU/EGL 检查，不加载模型：

```bash
python3 /mnt/oss/users/zyh/releases/jev-adaptive-20261016/scripts/dlc_adaptive.py --config /mnt/oss/users/zyh/releases/jev-adaptive-20261016/deployment/adaptive/job.json --gpu-check-only
```

它实际执行 Torch BF16 GPU 矩阵乘法、JAX GPU JIT 运算及 LIBERO 环境的 EGL 渲染，任何一项失败都拒绝继续。不允许 JAX 静默回退 CPU。通过后再提交 smoke，检查真实视觉 forward、π0.5 动作输出以及单卡共存峰值显存。

为了兼容旧节点，候选配置禁用了 Torch 编译优化；该执行后端差异保存在配置中，性能比较必须记录，不能与旧 CUDA 13 数据混合后宣称同一环境。既有模型权重、候选判断逻辑、任务与评测预算保持不变。

## 在阿里云网页提交这次任务

1. 登录组内 RAM/SSO 账号，进入华北 2（北京）的 PAI 工作空间 `world_model`，打开 **模型训练 → 分布式训练 DLC → 创建任务**。实际菜单名称以控制台为准。
2. **资源来源选择组内已经授权的资源配额**，避免误选公共按量资源。优先参考或克隆组内已有的单机单卡任务，保留其有效镜像与网络配置。
3. 设为 **1 个 Worker 节点、1 张 H20、23 CPU、225 GiB 内存**，共享内存建议 32 GiB。若配额页面规定了不同合法规格，采用组内现有单卡模板；不要用 `torchrun` 启动多个进程。π0.5 与 Decider 在同一张卡上服务，所有比较共享相同硬件预算。
4. **镜像**：选择组内已有的、包含 Python ≥3.11.8 的 NVIDIA GPU 镜像。镜像仍须具备兼容系统库与 EGL 支持，DLC 节点驱动要以诊断结果为准，不能用 DSW 的驱动版本代替。无需额外安装 requirements.txt 或在实验任务里下载权重；环境构建是单独、经确认的步骤。
5. **存储挂载**：把组内同一份 OSS 挂载为 `/mnt/oss`，使 `/mnt/oss/users/zyh` 与 DSW 指向相同数据；把包含共享权重的 CPFS 挂载为 `/mnt/data`，可设置只读。也可只挂载你的个人 OSS 前缀，但容器内必须映射到相同的 `/mnt/oss/users/zyh` 路径。CPFS 的 VPC、交换机等沿用组内配置，不能仅创建一个同名本地目录。
6. **代码配置**：代码已经在 OSS 挂载中，不需要再关联 GitHub 或上传另一份代码。镜像、挂载、工作空间与资源配额的实际 ID 需在你已登录的页面选择，不能由 SSH 的 Linux 身份推断。
7. 驱动诊断已完成。当前先提交本页开头的 `zyh-adaptive-runtime-cu121-build` 构建任务，完成后不保留实例。完成环境构建、GPU 检查后，再创建 `zyh-adaptive-vla-smoke`，启动命令如下：

```bash
python3 /mnt/oss/users/zyh/releases/jev-adaptive-20261016/scripts/dlc_adaptive.py --config /mnt/oss/users/zyh/releases/jev-adaptive-20261016/deployment/adaptive/job.json --profile smoke
```

8. 提交 smoke，通过日志确认两个服务启动、3 条路线完成、`gate_errors` 为 0。30 步内任务未成功是正常的链路测试结果；`runtime_error`、门控超时和模型加载错误不是正常通过。
9. smoke 通过后，克隆该任务，名称改为 `zyh-adaptive-vla-development`，最长运行时间可先设置 12 小时，只把启动命令的 `--profile smoke` 改为 `--profile development`。检查预计排队及资源使用后由你点击提交。
10. development 分析并冻结阈值后，再提交 `--profile holdout`。不要根据 holdout 结果反复改参数后仍称它为独立测试集。

没有必要填写 TypeSafe、OpenAI 或阿里云 AccessKey。模型服务只监听容器内部回环地址。任务进程只清理本次自己启动的服务，不会停止 DSW 原有服务。

## 结果在哪里看

每次启动创建新目录，目录名含 profile、UTC 时间和进程号：

```text
/mnt/oss/users/zyh/experiments/adaptive-vla/<profile>-<UTC>-<pid>/
├── job-config.json
├── pi05-service.log
├── decider-service.log
├── evaluation.log
├── job-status.json
├── startup-timing.json
├── driver-diagnostics.json
├── gpu-checks.json
├── evaluation/
│   ├── protocol.json
│   ├── report.json
│   ├── reproduction/
│   └── <case>--<mode>/
│       ├── episode.json
│       ├── events.jsonl
│       ├── inputs/                 # Decider 真正读取的对照图
│       └── frames/
└── media/<case>/
    ├── comparison.gif
    ├── comparison.mp4
    ├── poster.png
    └── media.json
```

`report.json` 给出成功率、区间、步数、墙钟、π0.5 请求数、门控调用与异常数、各模型总推理时间。推理错误保留，完整结果不只统计成功片段。退出码 0 表示协议执行完成，不表示全部任务成功；媒体生成异常返回非零状态并保留原始结果。

诊断或环境失败时不会有 `evaluation/report.json`，应看 `job-status.json`、`driver-diagnostics.json` 和 `gpu-checks.json`。服务异常退出或启动超时会在主日志打印服务名、退出码及服务日志末尾，不再只给出泛化的启动错误。已存在但标记不匹配的运行目录会被拒绝，不会自动覆盖。

## 本轮准备记录

真实服务器验证与环境信息记录在 [`ADAPTIVE_PREPARATION.md`](ADAPTIVE_PREPARATION.md)。没有 DLC Job ID 就表示尚未提交；只有 DSW 冒烟结果不能冒充正式 DLC 实验结果。

参考：[阿里云 DLC 创建任务](https://help.aliyun.com/zh/pai/create-a-training-task)、[Decider 视觉模型与限制](https://github.com/Mapika/decider/blob/main/MODEL_CARD_VISION.md)。
