# 实验代码

完整实验路线、实现位置和运行入口见 [实验索引](../docs/EXPERIMENTS.md)，目录约定见 [仓库指南](../docs/REPOSITORY_GUIDE.md)。

| 目录 | 内容 | 运行边界 |
|---|---|---|
| [decider_replan](decider_replan/README.md) | ViFailback 10k 数据整理、视觉 Decider 二分类训练 | `train.py` 为可配置训练入口；数据准备和旧服务器启动脚本保留在 `historical/` |
| [robotwin_offline_eval](robotwin_offline_eval/README.md) | 历史 RoboTwin 轨迹抽帧、代理标注与离线评估 | 历史复现脚本；不是闭环任务成功率评估 |
| [annotation_pilot](annotation_pilot/README.md) | 40 条 API 标注试验、提示词与费用统计代码 | 历史试验；不会自动调用付费 API，不包含账单及凭据 |
| [mechanism_audit](mechanism_audit/README.md) | 三决策机制实验的事件和动作一致性审计 | 读取既有结果，不启动仿真或模型服务 |

一至三阶段、LIBERO 自适应控制和 RoboTwin 闭环实现继续保留在 `src/embodied_jev/`；DLC 启动和打包脚本继续保留在 `scripts/`，避免旧任务入口失效。`catalog.json` 是可机器校验的路径索引，不是自动执行队列。

```bash
python scripts/check_repository.py
PYTHONPATH=src python -m unittest discover -s tests
```

数据、视频帧、模型权重、运行环境和新实验日志放在外部数据目录或被忽略的 `runs/` 下。`evidence/` 只保留经筛选的小型配置、摘要及来源信息；既有 `docs/results/` 的报告、GIF 和构建输入仍保留原路径。

`historical/` 下的脚本可能包含当时的绝对路径及顶层执行逻辑。不要 import 或直接运行它们来做发现检查；先阅读同目录说明，在独立工作目录准备匹配的数据和环境。目录整理不会把历史试验改写成新结果。
