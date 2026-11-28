# 仓库与产物指南

合并后的本机规范工作副本为 `/Users/zephyr/Desktop/jev-embodied`。后续修改、提交与本地检查从该仓库进行；其他人的 clone 可使用不同绝对路径。实验入口见[实验导航](EXPERIMENTS.md)。

## 目录职责

| 路径 | 内容与约定 |
| --- | --- |
| `src/embodied_jev/` | Python 包、服务、策略、评测与环境 worker；保留既有模块名和导入路径 |
| `frontend/` | 实验界面源代码；构建命令 `npm run build` |
| `scripts/` | 部署、打包、模型适配、回放与分析脚本；部分脚本互相导入，不随意移动 |
| `benchmarks/` | 冻结任务清单与协议；变更清单意味着变更实验条件，应明确记录 |
| `deployment/` | 资源、模型、运行环境锁文件及启动配置；不保存凭据或模型权重 |
| `experiments/` | 独立实验源码与各自 README，不自动接入主 CLI；不混入生成数据和模型产物 |
| `tests/` | 本地单元、runner、部署协议与模拟服务测试 |
| `docs/`、`docs/results/` | 操作说明、历史报告、冻结配置与经筛选的既有证据 |
| `runs/` | 新实验的本地产物目录，默认由 Git 忽略；原始日志、帧、数据、标签与 checkpoint 不直接加入源码提交 |

独立实验的说明入口：

- [Decider 重规划训练与数据](../experiments/decider_replan/README.md)。
- [RoboTwin 离线评估](../experiments/robotwin_offline_eval/README.md)。
- [标注 pilot](../experiments/annotation_pilot/README.md)。
- [机制审计](../experiments/mechanism_audit/README.md)。

这些代码的归档不等于论文设想已落地。尤其 FlowMatching 论文方法尚未实现为完整链路，不能把现有 flow 求解轮数参数或训练入口视为该方法的验证结果。

## 保持路径兼容

本轮以新增导航和归档独立源码完成整理，不搬动原有 `src/`、`scripts/`、`benchmarks/` 或历史报告。原因包括：

- Python 模块之间存在相对导入，worker 通过同目录脚本定位。
- DLC 脚本按仓库根目录定位 `src/`、`scripts/`、模型锁文件和任务清单。
- release 包会核验 archive 根目录、bootstrap 副本、清单和源码哈希。
- 已保存的协议、报告与复现命令引用历史路径。

`docs/results/` 不能整体当作可删除缓存。以下历史文件仍是打包输入：

| 文件 | 使用者 |
| --- | --- |
| `docs/results/robotwin2-preparation-20261019/dlc-job.json` | `scripts/package_robotwin_scale.py` |
| `docs/results/robotwin2-full50-preparation-20261021/dlc-job.json` | checkpoint、mechanism、research packager |
| `docs/results/robotwin2-mechanism-preparation-20261107/task-selection.json` | `scripts/package_robotwin_mechanism.py` |

这些文件和既有报告、媒体保留原位。历史工作目录也不在此次整理中删除、覆盖或充当新的默认工作副本；它们保留作来源与回溯依据。需要改变既有路径时，应同时迁移调用者、测试、文档与发布校验，不仅修改文件夹名称。

## 新运行与源码分离

为每次运行选择独立输出目录，例如 `runs/robotwin-pilot-<时间>/`。保持旧输出不覆盖；成功、失败、超时和缺失项都应留在同一轮审计范围内。

源码提交不应夹带模型权重、完整训练数据、临时环境、下载缓存、打包 release 或原始大批量帧。确需归档新结果时，先确认来源、协议、有效性、隐私与体积，再单独选择需保留的脱敏报告、摘要和证据。不要因为文件被 Git 忽略就把它当作备份；重要产物需要另行备份并校验。

文档中的 `/mnt/oss/users/zyh/...` 是历史个人 OSS 路径示例，不是任意用户可写的默认目标，也不表示本机存在该挂载。云端只使用获准的个人前缀；不要向 bucket 根目录或他人目录写入。共享模型和既有 release 保持只读或不可覆盖，新产物使用明确的新路径。具体运行仍以对应冻结配置及部署说明为准。

## 安装与验证边界

普通 Python 包安装并不提供完整 DLC 部署材料。DLC launcher 和 packager 依赖 `scripts/`、`benchmarks/`、`deployment/` 以及上述历史配置；**必须使用完整 clone / 项目 checkout 或经校验的项目归档，不能假定 wheel 自包含**。

主项目与 LIBERO、Meta-World、RoboTwin 的仿真及模型环境按各实验手册隔离配置，不把这些 GPU 依赖混装到全局 Python。准备好项目依赖后，可在规范工作副本中进行本地检查：

```bash
cd /Users/zephyr/Desktop/jev-embodied
python -m embodied_jev.cli --help
python -m unittest discover -s tests
npm run build
```

这些命令是本地验证入口，不会替用户提交 DLC 作业。单元或模拟测试通过，不等于真实模型效果、GPU 兼容性或仿真状态重放已验证。运行服务器、下载资源、发布 release、训练或提交正式实验均是独立操作，不能作为“整理仓库”的隐含步骤。

本仓库整理不需要修改全局 Git 配置、用户 shell 配置或系统环境，也不应写入 `~/.gitconfig`。检查提交内容时只在目标仓库内操作；不要重置、删除或覆盖不属于本次整理的用户改动。
