# RoboTwin 2.0 准备记录

## 当前状态（2026-10-19）

四个官方资源包已下载、校验并归档；任务临时下载文件已清理。源码和 16.6 GB 仿真资产已在 DSW 的专用 `/tmp` 成功恢复，推理权重已在获准的 CPFS 模型目录提取。

离线仿真环境、双臂原生 π0.5 接口及四路线门控对照已接入；DSW 实际完成同一场景四路线各 40 步，无门控请求错误，并生成 GIF/视频。这是链路检查，不是完整任务成功率。DLC 配置、命令、已验证范围与结果位置见 [RoboTwin DLC 运行说明](ROBOTWIN2_DLC.md)。单卡 DLC 冷启动尚需提交 `smoke` 验证，没有正式六任务成绩或速度结论。

## 存储约定

| 内容 | 持久目录 / 任务目录 |
|---|---|
| 三个官方资产 ZIP | `/mnt/oss/users/zyh/data/robotwin2/` |
| 固定版本源码压缩包 | `/mnt/oss/users/zyh/data/robotwin2/sources/` |
| 官方 RoboTwin π0.5 权重归档 | `/mnt/data/share/checkpoints/pi05-robotwin2/` |
| 提取的推理权重 | `/mnt/data/share/checkpoints/pi05-robotwin2/weights/RoboTwin-lerobot_v30-aloha_agilex-joint-0/29999/` |
| 解压后的仿真资产 | `/tmp/robotwin2/assets/` |
| 任务本地源码 | `/tmp/robotwin2/RoboTwin/` |
| 本轮资源准备代码 | `/mnt/oss/users/zyh/releases/jev-robotwin2-20261019/` |

DLC 页面挂载 OSS 到 `/mnt/oss`、CPFS 到 `/mnt/data`。`/tmp` 是每个任务自己的临时存储，**不在页面添加挂载，也不与 DSW 共享**。每个新任务都需要在自己的 `/tmp` 恢复源码、仿真资产和运行环境。

DSW 本次 `/tmp` 约有 1.3 TB 可用，**不能据此推定 DLC 任务也有相同容量**。DLC 启动时要检查 `df -h /tmp`，空间必须能容纳运行环境、已解压资产及正在解压的压缩包。共享内存配置不是 `/tmp` 磁盘容量。空间不足应停止，调整任务临时存储方案，不应回退到 OSS 海量小文件解压。

OSS 只保存少量压缩包和汇总记录。资源下载分片、解压、Python 环境、仿真运行时文件都放 `/tmp`。不对 OSS 执行递归 `find`、`du`、`rm`、源码克隆、环境安装或资产解压。实验帧先写任务本地，后续应打包视频/GIF/结果再归档个人 OSS。

## 本轮固定资源

[assets-lock.json](../deployment/robotwin2/assets-lock.json) 固定官方仓库、提交、文件大小及 SHA-256。只准备评测必需的机器人、物体、背景资产和一个 π0.5 检查点，**没有下载 100,000 条训练轨迹**。

- 资产 ZIP：14,928,313,317 字节。
- 权重归档：12,443,100,901 字节。
- 合计：27,371,414,218 字节，不含解压空间、源码和环境。
- RoboTwin：`ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`。
- XPolicyLab：`fa431ecd893ee706883e64fe5fe1464ec8cd928d`，使用 RoboTwin 子模块所固定的版本，不擅自更新到最新 main。
- HF 数据集：`TianxingChen/RoboTwin2.0`，revision `3dc3b798668feb99ac61cc9086d84cbcc3d79186`。

固定 XPolicyLab 归档含无关策略指向其作者个人路径的绝对符号链接。安全解压拒绝了首次尝试；没有跟随这些链接或访问其目标。当前解压器只保留 `Pi_05` 策略及公共设施，其他策略不解压，仍执行路径/链接安全检查。首次尝试保留于本次专用 `/tmp`，不影响任何既有仓库。

三个资产包已完成真实解压验证：机器人资产 943,557,086 字节、物体资产 4,636,105,578 字节、背景资产 11,025,457,080 字节，共 16,605,119,744 字节、21,320 个条目。`__MACOSX` 和 `.DS_Store` 不作为资产解压。官方路径配置脚本已在 `/tmp` 成功更新六个机器人配置模板；新任务的资源恢复脚本也会执行这一步。

模型实际提取了 17 个推理文件，共 12,441,049,445 字节。检查点为 `29999`；归一化统计的 asset ID 是 **`RoboTwin_lerobot_v30`**，`state`、`actions` 的 mean/std/q01/q99 均为 **14 维**。没有提取训练状态/优化器。CPFS 保留原始归档和推理目录；详细结果为模型根目录下的 `checkpoint-extraction-report.json`。

本轮本地代码验证：11 项资源安全测试、10 项原生动作/门控协议测试、37 项既有 adaptive 测试通过。没有改动 LIBERO 基准或旧实验记录。

## 准备脚本

以下仅是资源准备命令，**不是正式评测启动命令**。其中默认模式不下载、不创建目录；必须明确 `--execute` 才写入。

```bash
cd /mnt/oss/users/zyh/releases/jev-robotwin2-20261019

# 查看下载计划；已归档文件在真正执行时重新校验，不覆盖不同文件。
PYTHONDONTWRITEBYTECODE=1 python3 scripts/prepare_robotwin2.py

# 服务器直连 HF 超时后，本轮使用公开镜像与官方 SHA-256 校验。
# 这是恢复命令；不要与已在运行的同一下载进程同时启动。
PYTHONDONTWRITEBYTECODE=1 python3 scripts/prepare_robotwin2.py \
  --endpoint https://hf-mirror.com --workers 1 --execute

# DLC 每个新任务复制压缩包到自己的 /tmp，再解压。
PYTHONDONTWRITEBYTECODE=1 python3 scripts/stage_robotwin2.py --execute

# 权重归档准备完成后，只需在共享模型目录提取一次。
# 已有 weights 目录时拒绝覆盖；不提取 train_state / optimizer。
PYTHONDONTWRITEBYTECODE=1 python3 scripts/stage_robotwin_checkpoint.py --execute
```

下载临时目录是 `/tmp/robotwin2-preparation-20261019`。归档到持久存储并通过完整 SHA-256 复核后，脚本才删除对应的任务临时下载文件。传输中断或哈希异常会保留现场，不会把文件检查通过等同于实验可运行。

## 2026-10-19 图形后端检查

DSW：双 H20，驱动 `580.95.05`。系统有 NVIDIA 图形库，但没有 Vulkan loader/ICD 目录。未执行系统安装、驱动升级或全局配置变更。

最小检查环境位于 `/tmp/robotwin2-render-probe-20261019`，Python 3.10.12、SAPIEN 3.0.0b1、NumPy 1.26.4、setuptools 80.9.0。Vulkan loader 使用 Ubuntu 官方包的已校验副本，仅解包到该临时目录：`libvulkan1_1.3.204.1-2_amd64.deb`，SHA-256 `192adcff489996b3398e7e7c0012b98e9586b46fe9a9eb13fb02c0feba88548b`。

三次检查均保留真实记录：

1. 缺少旧版 SAPIEN 所需的 `pkg_resources`，未进入渲染。
2. 补充固定版 setuptools 后，SAPIEN 的 EGL 配置目录检查因系统目录不存在退出。
3. 使用任务私有 Vulkan ICD、虚拟环境自带 EGL 配置和进程私有 `LD_LIBRARY_PATH`，成功输出 `64×64×4` 有效画面，RGB 标准差 `0.0824784860`。

审查 SAPIEN `_vulkan_tricks.py` 后确认其配置逻辑只设进程环境变量，没有写系统图形目录。未修改 `/usr`、`/etc` 或其他人的目录，也未停止已有模型服务。

记录归档位置：`/mnt/oss/users/zyh/data/robotwin2/preparation-reports/`。这个检查**不是完整 RoboTwin 任务验证，也不能代表 DLC 节点已通过渲染检查**。

## 离线运行包与原生策略接入

完整运行包为 `/mnt/oss/users/zyh/runtime/robotwin2-sim-cu121-20261019-v1.tar.gz`，4,088,932,331 字节，SHA-256 `32331305195b12a157ca0effcae65dce412da3ee17e093bc9f9472eec26a1481`。它包含独立 Python、仿真环境、私有 CUDA 12.1 工具链、五个已编译 CuRobo 扩展和图形加载配置；不依赖上述最小渲染检查环境，不修改系统 CUDA。

完整场景初始化暴露了 H20 融合 LBFGS 内核的非法指令问题；统一改为 CuRobo 支持的 PyTorch 后端后，官方专家有效性筛选和真实 rollout 通过。兼容配置、原文件备份、哈希和包版本均随运行包归档。其余采用官方必要安装补丁，未放宽物理或成功判据。

接入使用检查点 `29999`、`RoboTwin_lerobot_v30` 统计、三相机 RGB、14 维双臂关节/夹爪状态及原生 50 步预测，保留官方增量关节转换。没有照搬 RoboDojo ARX 的统计或 LIBERO H×7 控制器。

后续由用户在 DLC 页面提交：先做单卡 `smoke`，再运行六任务、五种子、四路线成对测评。正式结果同时记录成功率、VLA/门控调用、端到端耗时、异常和 GIF。DSW 双卡接口检查不能替代 DLC 单卡测评。目前未提交 DLC 任务、训练新模型或推送 GitHub。

官方来源：[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)、[RoboTwin 安装文档](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)、[XPolicyLab π0.5](https://github.com/XPolicyLab/XPolicyLab/tree/main/policy/Pi_05)、[官方资源仓库](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)、[Ubuntu Vulkan loader](https://packages.ubuntu.com/jammy/amd64/libvulkan1/download)。
