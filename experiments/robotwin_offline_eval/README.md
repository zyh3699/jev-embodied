# RoboTwin 历史轨迹离线评测（2026-11-23）

本目录保留原始历史脚本和当时的评测协议、指标及说明。它比较训练前 Decider 与 ViFailback 弱监督微调后的固定 checkpoint-01500，不重新训练或启动仿真。脚本原样保存在 historical/，不是即插即用入口，也不会被项目自动执行。

## 文件与流程

| 文件 | 作用与所需输入 | 历史输出 |
| --- | --- | --- |
| historical/prepare.py | 顺序读取历史 full50 报告与 lane-00 结果归档，选取 24 条轨迹并从压缩 MP4 提取过去/当前画面 | episodes/、images/、samples-unlabeled.jsonl、protocol.json、审阅拼图和 review.tar.gz |
| historical/annotate.py | 将当时预先固定的助手视觉判断应用于特定 rw-001 至 rw-072 样本编号，并去除重复 | samples.jsonl 和更新后的 protocol.json |
| historical/evaluate.py | 使用原始与微调后的两个模型，对头部相机/三相机拼图、标准/反向选项顺序逐项推理 | predictions.jsonl、summary.json，并向历史个人归档目录复制结果 |
| historical/archive.py | 将已完成评测的输入、轨迹、图片、结果及日志打包并计算校验 | evaluation-bundle.tar.gz 和归档端 bundle-checksum.json |
| reference/protocol.json | 原样保存的抽样与标注协议 | 仅作历史证据 |
| reference/summary.json | 原样保存的全部聚合指标与按任务指标 | 仅作历史证据 |
| reference/结果说明.txt | 原始中文结论和局限说明 | 仅作历史证据 |
| SOURCE.json | 相对来源、字节数、SHA-256 和导入边界 | 不包含凭据 |

## 运行边界与依赖

这些脚本在导入时即执行读写操作，不能作为普通模块导入进行探测或测试。prepare.py、evaluate.py、archive.py 写死了服务器历史路径、临时目录或模型路径；annotate.py 则使用自身所在目录。复现时必须先人工核对并准备隔离的临时工作区，把原脚本与所需输入按历史布局放置在一起，不能直接在本目录运行，也不能默认覆盖已有结果。

- 数据源是 robotwin2-full50-v1/full-clean-20261024T132502-8737a7 的 report.json 和 lane-00/results.tar.gz。归档中的 rollout.mp4 和 result.json 必须齐全；不需要重新运行仿真。
- 视频准备依赖 imageio_ffmpeg 与 Pillow。推理依赖 PyTorch/CUDA、Pillow，以及仓库外的 Decider Python 包（decider.vision.model、decider.infer）。
- 两个模型权重均未随代码导入：原始 Mapika/decider-2b-vision 和此次训练的 checkpoint-01500。原脚本使用固定服务器位置，需要在执行前核验。
- annotate.py 是针对该次样本编号的历史标注记录，不是能给新数据自动产生可靠标签的通用标注器。不得直接应用于另一组同名编号。
- evaluate.py 追加写入 predictions.jsonl，重复运行可能造成重复记录，并且会写入历史个人归档位置。archive.py 还要求 eval.log、launch.json、图像和轨迹等本仓库未保存的文件。
- reference/ 只保存历史证据，脚本不会自动从这里读取、复制或修改这些文件。不要把代码导入误认为已具备完整复现实验资产。

## 结果与解释边界

样本来自 12 个任务、24 条按成功/失败分层选取的轨迹；72 个检查点去重后为 71 个。参考标签由助手在模型预测前查看任务和过去/当前画面确定：38 条继续、8 条需纠正、25 条不确定；只有 46 条参与打分。审阅知道抽样的结果分组，标签不是独立人工专家真值，也不是同状态分支实验得到的重规划收益真值。

主设置是当前头部相机、标准选项顺序。训练前后与参考标签一致分别为 39/46 和 30/46，平衡准确率约 66.1% 和 59.2%；微调后的异常识别略增，但误报增加，未显示总体优势。始终继续基线为 38/46。完整指标及其他设置均原样保留，没有择优替换主结果。

这是小规模、相关帧、结果分层抽样的探索性离线检查，不是闭环成功率或标准 benchmark。8 个异常样本只覆盖 3 个任务；标注者利用过去画面而主模型仅看到当前画面，也构成信息差。请同时引用协议与局限，不能将一致率改称已验证的重规划正确率。

## 导入边界

仅导入四个原始脚本和三份聚合证据文件。未导入任何图像、逐条样本/预测 JSONL、原始视频、归档、模型、日志、虚拟环境或缓存。参考文件和历史脚本中的服务器路径原样保留以记录来源，不表示这些位置在当前机器存在或可访问。

SOURCE.json 的相对来源以导入时外部工作区为基准，仅作来源追溯。两份 JSON 证据文件仅补齐文件末尾换行，字段、数值和文本均未改变；清单分别记录原始与导入后的哈希。
