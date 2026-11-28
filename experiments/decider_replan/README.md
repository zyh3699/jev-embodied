# Decider 视觉重规划判断训练

本目录归档 2026-11-23 完成的首轮训练实现。模型读取当前 RGB 图像、任务和固定选项，输出“继续执行 / 请求重新规划”的分数。输入不含机器人本体状态、动作数组或历史帧；标签是可见干预问题的弱监督代理，不是重新规划的反事实成功收益。

## 文件

| 文件 | 用途 |
|---|---|
| `train.py` | 原训练入口，逐字保留；支持显式 `--data --model --out --archive`，通过 torchrun 启动 |
| `validate_data.py` | 无 GPU、无网络的数据清单校验；可选验证图片 SHA-256 |
| `protocol.json` | 本轮固定训练设置，供人工核对；不是训练程序自动读取的配置文件 |
| `evidence/data-report.json` | 10k 数据集划分和弱标签来源说明 |
| `evidence/dataset.sha256` | 历史数据归档的校验值；归档本体不进仓库 |
| `evidence/training-summary.json` | 已核验训练摘要与完整离线混淆矩阵 |
| `SOURCE.json` | 导入来源、文件哈希和保留策略 |
| `historical/` | 原始数据准备、重划分、打包、DDP smoke 与旧服务器启动脚本 |

历史数据流水线为 `prepare.py → resplit.py → package.py → train.py`。`prepare.py` 依赖预先获取的 ViFailback `annotations.jsonl`、`benchmark.json`，并下载图片；`resplit.py` 将同指令和 `_epN` 任务家族合并后重新划分；`package.py` 打包数据。三者当时都以脚本所在目录为数据目录，因此不能直接在仓库 `historical/` 中运行。

## 已整理数据的训练入口

需要匹配的 Linux CUDA / PyTorch / NCCL 环境、Pillow，以及外部 Decider Python 包。首次安装和版本锁定参考 [模型锁](../../deployment/adaptive/model-lock.json) 与 [环境说明](../../docs/ADAPTIVE_DLC.md)；基础项目安装不会自动安装训练用 CUDA 环境。所有命令都从仓库根目录执行。

数据目录应包含 `train.jsonl`、`validation.jsonl`、`test.jsonl` 和 `images/`，数量固定为 8,000 / 1,000 / 1,000。先将数据归档解压到任务的临时盘，在那里做批量图片校验；避免在 OSS 上进行大量小文件操作。

```bash
# 只检查清单、标签、重复和任务隔离；不读图片、不调用 API。
python experiments/decider_replan/validate_data.py --data /path/to/extracted-data

# 可选：逐张核验图片。请在本地盘/任务临时盘执行。
python experiments/decider_replan/validate_data.py --data /path/to/extracted-data --verify-images

# 以下是实际训练命令，只有准备好 GPU 与独立输出目录后才运行。
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  experiments/decider_replan/train.py \
  --data /path/to/extracted-data \
  --model /path/to/Mapika/decider-2b-vision \
  --out /path/to/new-local-run \
  --archive /path/to/your-personal-archive \
  --epochs 3 --batch 2 --accum 4 --lr 5e-6
```

`--batch` 是每卡微批量；上述有效批量为 `2 卡 × 2 × 4 = 16`，3 轮共 1,500 次参数更新。冻结名字含 `visual` / `vision` 的参数，其他可训练参数直接优化；不是 LoRA。训练使用加权交叉熵与随机选项顺序。权重快照不含完整优化器状态，不宣称可精确断点续训。

`--out` 和 `--archive` 必须由操作者选择未使用的运行目录；历史脚本并非幂等任务管理器，不要复用已有实验输出。不要直接运行 `historical/launch_remote.py`：它固定了旧服务器路径、两卡条件和启动环境，仅用于追溯当次训练。

## 数据与结果边界

本轮只使用 ViFailback；未把 RecoverBench 或 RoboTwin 离线评估样本混入训练。成功轨迹中间帧为弱“继续”标签；人类纠正/避免关键帧为弱“重规划”标签。现有图片清单未包含可用于 state 条件训练的同步机器人状态。

训练前后的测试准确率为 53.0% / 60.5%；重规划标签召回率为 16.8% / 70.0%，继续标签误报率为 10.8% / 49.0%。这是固定弱标签下的离线分类结果，不是闭环任务成功率。完整数字保存在 `evidence/`，不会因汇报页面的展示取舍而删改。
