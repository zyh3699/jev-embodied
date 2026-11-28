# 实验导航

本页按研究问题组织入口，不移动既有模块、脚本或冻结清单。仓库与产物约定见[仓库指南](REPOSITORY_GUIDE.md)。下表中的“已实现”仅表示存在代码，不等于已完成真实模型实验、通过 GPU 验证或取得性能提升。

## 主实验链路

命令均从仓库根目录执行。`jev-embodied` 与 `embodied-jev` 是同一 CLI 的两个名称；也可使用 `python -m embodied_jev.cli`。RoboTwin 当前使用独立模块和 DLC 脚本，不是该 CLI 的子命令。

| 阶段与问题 | 代码 / 入口 | 冻结清单或配置 | 操作说明与证据边界 |
| --- | --- | --- | --- |
| 一阶段：结构化技能与分层决策 | `runtime.py`、`evaluation.py`、`benchmark_hierarchy.py`；`jev-embodied benchmark` / `evaluate`；`scripts/run_metaworld_hierarchical_comparison.py` | `benchmarks/builtin-smoke.json`、`metaworld-hierarchical-compare.json`、`metaworld-fixtures-compare.json` | [一阶段报告](results/reproduction-fixed-2026-09-24/RESULTS.md)；已归档实验仅支持报告限定的任务与样本范围 |
| 一阶段 LIBERO：视觉候选选择 | `libero_compare.py`、`libero_policy.py`、`libero_supervisor.py`；`jev-embodied libero-compare` | `benchmarks/libero-drawer-compare.json`、`libero-vision-compare.json` | 同上；候选选择不是端到端连续动作预测 |
| 二阶段：π0.5 与 VLM + Jev 连续动作块 | `phase2_compare.py`、`phase2_chunks.py`；`jev-embodied phase2-compare` | `benchmarks/libero-phase2-supported-smoke.json`、`libero-phase2-assisted-final.json`、`libero-phase2-generalization-dev.json`、`libero-phase2-generalization-holdout.json` | [服务器手册](PHASE2_SERVER.md)；动作接口、受控抓放和泛化实验应分开解读，报告索引见下文 |
| 三阶段：统一本地 JEV-VL 规划与候选裁决 | `phase3_compare.py` 复用二阶段 runner；`jev-embodied phase3-compare` | 复用 `benchmarks/libero-phase2-supported-smoke.json`；模型与模式由 CLI 参数固定 | [三阶段报告](results/phase3-jev27vl-2026-10-09/RESULTS.md)；仍有外部几何和候选生成层，不是端到端 VLA |
| LIBERO 自适应动作复用 / 门控成本 v2 | `adaptive_compare.py`、`adaptive_policy.py`、`adaptive_codec.py`；`jev-embodied adaptive-compare`；`scripts/dlc_adaptive.py` | `benchmarks/libero-adaptive-smoke.json`、`libero-adaptive-development.json`、`libero-adaptive-holdout.json`；`deployment/adaptive/job.json`、`job-efficiency-v2.json` | [DLC 说明](ADAPTIVE_DLC.md)、[效率 v2](ADAPTIVE_EFFICIENCY_V2.md)、[准备记录](ADAPTIVE_PREPARATION.md)；旧 development 结果与 v2 候选方案不可混为一轮 |
| RoboTwin 原生策略与门控开发实验 | `robotwin_compare.py`、`robotwin_protocol.py`、`robotwin_worker.py`；`python -m embodied_jev.robotwin_compare`；`scripts/dlc_robotwin.py` | `deployment/robotwin2/assets-lock.json`；历史配置 `docs/results/robotwin2-preparation-20261019/dlc-job.json` | [资源准备](ROBOTWIN2_PREPARATION.md)、[DLC 说明](ROBOTWIN2_DLC.md)；短步数 smoke 只验证链路 |
| RoboTwin 全 50 任务 / 随机重规划对照 | 上述 runner + `robotwin_scale.py`；`scripts/dlc_robotwin_scale.py` | `benchmarks/robotwin2-full50.json`；历史配置 `docs/results/robotwin2-full50-preparation-20261021/dlc-job.json` | [全 50 任务说明](ROBOTWIN2_FULL50_DLC.md)；子集、clean/randomized、单卡/多卡结果必须保留各自范围 |
| RoboTwin 冻结 JEV 检查时刻的直接重规划消融 | `robotwin_checkpoint.py`；`robotwin_compare` 的 `pi05-checkpoint-replan` 模式；`scripts/export_robotwin_checkpoints.py`、`scripts/package_robotwin_checkpoint.py` | 全 50 清单 + 另行提供的冻结 `checkpoints.json` / 参考 `report.json`；必须验证哈希和初态 | [检查点对照说明](ROBOTWIN2_CHECKPOINT_REPLAN_DLC.md)；冻结时刻回放不是新的在线策略，也不是同状态反事实分支 |
| RoboTwin hard8：平坦三决策机制 | `robotwin_mechanism.py`、`robotwin_mechanism_compare.py`；`python -m embodied_jev.robotwin_mechanism_compare`；`scripts/dlc_robotwin_mechanism.py` | `benchmarks/robotwin2-mechanism-hard8.json`；`docs/results/robotwin2-mechanism-preparation-20261107/task-selection.json` | [机制实验说明](ROBOTWIN2_MECHANISM_DLC.md)；困难任务开发子集，不代表全 50 任务或未见任务泛化 |
| RoboTwin：分层决策与结果监督数据采集 | `robotwin_hierarchical.py` / `robotwin_hierarchical_compare.py`；`robotwin_counterfactual.py` / `robotwin_counterfactual_compare.py`；`scripts/dlc_robotwin_research.py`、`export_counterfactual_labels.py` | `benchmarks/robotwin2-research.json`；launcher 的 `--stage collect` / `evaluate` / `all` 与 `--profile pilot` / `full` | [研究实验说明](ROBOTWIN2_RESEARCH_DLC.md)；已实现冻结权重评测与回放审核采集，不据此宣称新模型已训练或有效 |

表中未带目录的 Python 模块均位于 `src/embodied_jev/`。RoboTwin 分层评测与采集的直接模块入口分别为：

```text
python -m embodied_jev.robotwin_hierarchical_compare
python -m embodied_jev.robotwin_counterfactual_compare
```

这些入口需要显式的 worker、模型服务和输出参数，不是开箱即用的本地演示。正式研究应通过冻结清单与 launcher 配置：研究清单的采集 seed 从 3000、评测 seed 从 4000 开始，anchor 从第 40 控制步开始；直接模块的默认参数不等于这套研究协议。`collect` 不支持将截断 smoke 当作终局标签。

## 补充实验源码

以下目录集中保存从历史工作目录归档的独立实验代码。它们不是主 CLI 的新子命令，也不自动构成完整训练、有效标签或在线效果的证据。输入格式、依赖、运行边界以各目录 README 为准。

| 目录 | 用途与入口说明 |
| --- | --- |
| [experiments/decider_replan](../experiments/decider_replan/README.md) | Decider 重规划相关训练与数据脚本；训练入口 `train.py`，先核对目录说明中的数据要求 |
| [experiments/robotwin_offline_eval](../experiments/robotwin_offline_eval/README.md) | RoboTwin 离线评估工具；离线指标不替代闭环仿真成功率 |
| [experiments/annotation_pilot](../experiments/annotation_pilot/README.md) | 标注 pilot 相关脚本；标注来源、质量与有效性需单独审核 |
| [experiments/mechanism_audit](../experiments/mechanism_audit/README.md) | 机制审计与历史结果分析工具；分析不能补足缺失的原始实验 |

论文设想中的 **FlowMatching 方法尚未实现为完整实验链路**。现有 π0.5 的 flow 求解轮数控制、Decider 训练脚本和分层机制代码，不应被重新命名为该论文方法的实现或复现结果。方法实现、训练、冻结协议与独立评测仍需分别完成和验证。

## 结果与准备记录

已归档的一至三阶段报告：

- [一阶段配对复现](results/reproduction-fixed-2026-09-24/RESULTS.md)。
- [二阶段早期 Qwen 对照](results/phase2-qwen35-2026-10-04/RESULTS.md)、[连续动作接口](results/phase2-action-chunks-2026-10-05/RESULTS.md)。
- [二阶段参考外观抓放](results/phase2-reference-grounded-2026-10-06/RESULTS.md)、[任务类型泛化](results/phase2-generalization-2026-10-07/RESULTS.md)、[最小假设抓放](results/phase2-minimal-assumption-2026-10-07/RESULTS.md)。
- [三阶段统一 JEV-VL](results/phase3-jev27vl-2026-10-09/RESULTS.md)。

`docs/results/*preparation*` 主要保存部署、资源校验、配置和选择依据；不能仅凭目录存在就认定正式实验完成。历史文档里的“当前状态”“下一次提交”以该文档日期为准，不代表本仓库最新运行状态。云端路径只是定位线索；报告中没有随仓库保存的外部产物，应先取得并校验再作结论。

本次归档保留既有结果与历史目录，不重新计算或改写历史指标。新增运行默认写入忽略的 `runs/<实验名>-<时间>/`；完成审计后，再有选择地提交脱敏协议、汇总与必要证据。

## 本地检查

在已安装项目及测试所需依赖的环境中，从仓库根目录执行：

```bash
python -m embodied_jev.cli --help
python -m unittest discover -s tests
npm run build
```

本地单元测试、模拟服务测试与前端构建不能替代真实 GPU、模型、环境回放和完整实验验证。检查通过也不代表云端 release 已发布或 DLC 任务已提交。
