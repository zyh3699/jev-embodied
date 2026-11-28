# DLC 准备与环境验证记录

## 2026-10-18：CUDA-12 构建与正式 development 完成

个人归档 `adaptive-runtime-cu121-20261018-v1.tar.gz` 已构建，8,254,360,797 字节，SHA-256 `675c74029dd13e0f9188a03440a554ed7850b9b0b16c4dad32234a4467d08f59`。H20 驱动 535.183.06 上的 Torch、JAX GPU 和 EGL 检查通过。DLC 输出 `development-20261018T052723-1` 完整记录 48 局，均成功且门控错误 0，已生成 12 组 GIF/MP4；原始记录保留。

Decider 动作复用仍为 0，平均每局耗时 53.95 秒，高于固定前缀的 48.88 秒。原始分数均未过 0.8 双阈值，且门控单次请求成本高于 π0.5。完整统计、边界和下一轮代码设置见 [动作复用门控成本实验](ADAPTIVE_EFFICIENCY_V2.md)。以下诊断和首次准备内容是各时点的历史状态，不代表当前仍未完成部署。

## 2026-10-18：DLC 启动诊断与兼容性代码

已提交任务 `dlc19soqh7rd5csd`，输出目录 `smoke-20261018T032235-1`。权重 617/617 读取完成，但 Decider 在 `.to(cuda)` 时退出：`NVIDIA driver ... too old (found version 12020)`。旧归档为 CUDA 13.0，DLC 实际加载的驱动 API 为 12.2。π0.5 尚未启动，没有生成本次任务成功率结果。缺少 `requirements.txt` 的警告不是该次故障原因。

已修改部署代码：纯驱动诊断模式、GPU/EGL 自检、明确区分文件检查与 GPU 验证、运行包标记/候选锁身份检查，以及主日志中的服务异常详情。新的构建脚本默认只预览计划，需要同时传入 `--execute --allow-downloads` 才执行；已有 `/tmp/phase2-bootstrap` 的环境会被拒绝，旧 DSW 不会被覆盖。

候选依赖在 [`runtime-lock-cu12.json`](../deployment/adaptive/runtime-lock-cu12.json)：PyTorch 2.5.1 CUDA 12.1、torchvision 0.20.1、Transformers 5.18.0；JAX 0.5.3 CUDA-12 环境继承旧基底，仍需在目标节点实测。顶层版本候选并不等于完整已验证环境，构建时才生成传递依赖哈希锁及安装清单。

本次本地代码测试 47 项通过。**尚未下载新软件依赖、构建新运行包、执行真实 GPU 自检、重新提交 DLC 或运行模型 smoke；没有声称故障已经在 DLC 修复。** `job.json` 指向的新候选包还不存在，不能直接拿它重跑实验。现在应由用户先提交 `--diagnostics-only`，得到该 DLC 节点的真实驱动、加载库及 `uv` 信息，再安排构建和 GPU 验证。

旧 CUDA 13 归档及所有历史记录保留不动。没有修改模型权重、实验算法、任务、阈值、预算或成功判定。兼容候选关闭 Torch 编译优化，后续性能报告需要明确该后端差异。

## 2026-10-16：首次准备（以下为当时的历史记录）

本轮只做代码实现、权重准备、DSW 小规模调试和离线运行包准备。**未提交 DLC，未执行 development 或 holdout，未训练或微调 Decider，未推送 GitHub。**

## 已验证的链路

```text
任务 + 双相机 RGB + 本体状态 → 同一个 π0.5 → 原始连续动作队列
                                              ↓ 每 5 步
参考/当前画面 + 实测动作效果 + 队列下一段 → 本地 Decider
                                              ↓
                                继续队列 / 重新调用 π0.5
```

没有手写抓放技能、物体坐标真值或远端 API。所有路线均为暂停仿真等待推理的锁步协议，不是 RTC 实验。

Decider 使用第三方 `Mapika/decider-2b-vision` 原生视觉接口，不是 AutoTrust 官方 JEV 权重。它未针对机器人动作复用训练；两个概率阈值都为 0.8，不是已校准的安全概率。

## 测试记录

- 本地与服务器的 29 项单元测试均通过，覆盖动作原样执行、队列复用、旁路不改变动作、证据不足/超时回退、输入不泄露真值、划分不重叠及运行包路径保护。
- DSW 三条无门控基线各运行 15 步；固定前缀调用 π0.5 3 次，长前缀与图像变化阈值各 2 次。
- DSW 真实视觉测试：同一 LIBERO object task 0、init 0、seed 7，三条路线各运行 30 步。初始状态/图像指纹相同：`b23dc6f6fcf2846e6ab38a808fb4016f891301c3ac11f9d26b5e42b790358808`。
- 10 次真实视觉请求全部返回有效概率，`gate_errors=0`；GIF 和 MP4 已生成，并检查对比画面。

| 30 步链路测试 | π0.5 调用 | 视觉门控调用 | 复用步数 | rollout 墙钟 | 含环境初始化墙钟 |
|---|---:|---:|---:|---:|---:|
| 固定每 5 步重规划 | 6 | 0 | 0 | 5.92 s | 12.44 s |
| 旁路记录门控，仍每 5 步重规划 | 6 | 5 | 0 | 17.26 s | 24.04 s |
| 由视觉门控决定复用 | 6 | 5 | 0 | 8.28 s | 15.30 s |

**这次只通过了运行链路检查，没有取得提速收益。** 10 次门控的继续概率约为 0.50–0.62，证据充分概率约为 0.72–0.75，均未同时达到 0.8，因此全部重规划。首次视觉 forward 为 7.86 秒，后续 9 次的中位数约 0.284 秒；闭环门控路线还包含拼图、序列化和 HTTP 开销。门控路线 π0.5 总请求时间约 0.512 秒，即每次约 0.085 秒。当前 H20 上视觉门控并不比 π0.5 单次动作预测便宜，不能把“模型较小”当作已提速的证据。

30 步均以 `step_budget` 结束，不作为完整任务成功率实验。旁路路线包含首次视觉推理开销；这张小样本表也不能替代正式性能统计。后续是否值得运行 development，应结合成本和目标判断；不能通过随意降低阈值把复用次数当作成功。

![DSW 30 步链路测试，不是完整任务成功案例](results/adaptive-preparation-20261016/comparison.gif)

[真实原始汇总报告](results/adaptive-preparation-20261016/vision-smoke-report.json)

## 服务器上的文件

| 内容 | 位置 |
|---|---|
| 独立实验代码 | `/mnt/oss/users/zyh/releases/jev-adaptive-20261016` |
| 视觉权重 | `/mnt/data/share/checkpoints/Mapika/decider-2b-vision` |
| 固定源码 | 上述代码目录的 `third_party/decider` |
| 既有 π0.5 权重 | `/mnt/oss/users/zyh/models/openpi/pi05_libero` |
| 无门控冒烟原始记录 | `/mnt/oss/users/zyh/experiments/adaptive-dsw-baseline-smoke-20261016-002` |
| 真实视觉冒烟原始记录与视频 | `/mnt/oss/users/zyh/experiments/adaptive-dsw-vision-smoke-20261016-001` |
| 离线运行包 | `/mnt/oss/users/zyh/runtime/adaptive-runtime-20261016.tar.gz` |
| 正式任务新结果根目录 | `/mnt/oss/users/zyh/experiments/adaptive-vla` |

模型 revision：`863e290863655f1d6b69324d77d09ac972d21609`。主权重 SHA-256：`ac99c16652524d0c6a8017c987efb8aeaca5050f0bf3c7a3d92b927a57ec17ec`。源代码 commit：`d6fc522aed7fc392576a9b66a330409bc6c382bd`。所有必需模型文件均按 [model-lock.json](../deployment/adaptive/model-lock.json) 校验后发布。

没有改动旧仓库、全局 Git/代理/Conda 配置，也没有停止既有 π0.5 或 JEV-27B 服务。本次临时启动的视觉服务已结束。共享目录只新增了获准的这一个 Decider 权重目录。

首次无门控调试因缺少 LIBERO 的 `PYTHONPATH` 失败，记录保留在 `adaptive-dsw-baseline-smoke-20261016-001`。启动脚本现已显式设置相应路径，后续真实调试通过。失败尝试没有覆盖为成功结果。

## 离线环境与提交边界

运行包由已用于真实调试的四个环境打包，不把 DSW 的 `/tmp` 误认为 DLC 共享目录。DLC 在自己的容器中校验并恢复到 `/tmp/phase2-bootstrap`；权重仍从持久挂载读取，不在 GPU 任务内重新下载。

为避免影响 DSW 正在运行的服务，没有在 DSW 删除现有 `/tmp/phase2-bootstrap` 进行冷恢复，也没有另加载一份 π0.5。**完整 DLC 冷启动、实际镜像与挂载兼容性仍要由首次网页提交的 smoke 验证。** DSW 调试使用本人已有的 π0.5 服务，不能声称已测试 DLC 新进程共卡的峰值显存。

| 隔离环境 | Python | 主要依赖 |
|---|---|---|
| 评测调度/媒体 | 3.11.16 | MuJoCo 3.13.0、Pillow 12.3.0、openpi-client 0.1.0 |
| LIBERO 仿真子进程 | 3.8.20 | MuJoCo 3.2.3、robosuite 1.4.1 |
| π0.5 服务 | 3.11.16 | JAX/jaxlib 0.5.3、transformers 4.53.2 |
| 视觉门控服务 | 3.11.16 | torch 2.13.0 + CUDA 13.0、transformers 5.18.0 |

不同进程使用不同环境，不能合并 pip 安装到全局 Python。运行包已完成，大小为 **9,289,464,149 字节**（约 8.65 GiB），SHA-256：`50faa5fa4d2cea6f7e181ddf8eb26657bb1bbd132ee04411362944c0c5d89c97`。同目录的 `.json` 保存四个环境的完整已安装包版本，`.sha256` 用于恢复前校验。

[运行环境完整版本记录](results/adaptive-preparation-20261016/runtime-environments.json)

模型/源码/运行包文件预检为 `ready: true`；包含现有四个解释器的预检也为 `ready: true`。运行包已重新计算 SHA-256 并遍历校验 **150,176 个归档条目**，检查路径、链接和必需文件，结果为 `ready: true`，详见 [归档验证记录](results/adaptive-preparation-20261016/runtime-verification.json)。未对正在使用的 DSW 环境执行解包覆盖。

提交方法见 [DLC 网页提交步骤](ADAPTIVE_DLC.md)。先运行 smoke；其成功只意味着程序链路完成，不意味着正式任务全部成功或已有速度优势。
