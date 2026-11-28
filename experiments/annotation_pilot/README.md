# 历史 API 标注试点（2026-11-12）

本目录保留当时的 40 条 RoboTwin 决策样本准备、API 标注和成本分析代码，用于来源追溯与历史复现，不是可直接运行的通用训练流水线。脚本内容原样保存于 historical/，未进行行为重构，也不会被项目自动执行。

## 文件与职责

| 文件 | 职责与输入 | 历史输出 |
| --- | --- | --- |
| historical/prepare_samples.py | 从历史 mechanism 运行报告及两条 lane 的结果归档中选取 40 个检查点，校验状态，解码参考/当前视频画面；支持 inspect、prepare | samples.jsonl（含编码图像）和 manifest.json |
| historical/api_pilot.py | 读取已准备的样本，调用固定服务与模型，解析标注；支持 billing、run | labels.jsonl、prompt-v1.txt、账单快照及调用记录 |
| historical/report_pilot.py | 汇总本地样本清单、标注与账单；默认不覆盖已存在报告 | summary.json 和中文费用报告.txt |
| historical/prompt-v1.txt | 当时实际使用的完整提示词 | 仅作版本证据 |
| SOURCE.json | 原始相对来源、字节数、SHA-256 及导入政策 | 不包含凭据 |

## 复现前提与限制

- 准备阶段需要原始报告、事件状态和压缩 MP4 所在的历史结果归档；这些数据不在仓库中。历史默认运行标识为 robotwin2-mechanism-v1/full-20261109T030009-3ddceb，模式为 jev-check10-k10。
- prepare_samples.py 需要 Linux 的 memfd_create 和 /proc/self/fd、OpenCV（cv2）及 Pillow；视频解码没有 macOS 或落盘后备路径。先在隔离工作区核对 inspect 输出，再决定是否准备样本。
- 原脚本限制读写位于指定个人 OSS 根目录，根目录与历史路径写死在代码里。将文件复制进仓库不会改变这些限制；运行前必须人工核对服务器路径和独立输出目录，不能默认指向现有归档。
- api_pilot.py 会联网并可能产生费用，服务地址、模型及预算规则是历史设置，不代表当前可用性或报价。密钥只从标准输入读取，不应保存到代码、仓库、命令历史或日志中。导入本目录不授权 API 调用或费用支出。
- report_pilot.py 的历史成本公式与账户快照有关，不能直接当成现行价格；它需要的账单和完整 API 记录应由拥有者在仓库外单独提供。
- 这是历史 API 标注试点，并非独立人工真值；取样使用历史轨迹信息，不能据此宣称部署无偏评测或因果重规划收益。

## 导入边界

仅导入三个原始 Python 脚本和提示词。未导入 samples.jsonl、labels.jsonl、图像、归档、虚拟环境、缓存、billing-before.json、billing-after.json、connectivity 记录、完整 manifest.json、完整 summary.json 或中文费用报告。后两类报告可能包含账户派生的费用信息，复现时应保留在私有工作区。

SOURCE.json 中的来源路径相对于导入时的外部工作区根目录，只用于追溯，不是运行时数据定位约定。原始文件中的历史服务器路径和服务配置保留是为了准确记录，不表示建议继续使用。
