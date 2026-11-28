# RoboTwin 重规划实验结果

本页汇集已完成的开发实验、50 任务完整评测与同检查点重规划消融。数值来自此前保存的结果摘要；媒体从原有演示文件中恢复，没有重新运行模型或仿真。

## 1. 开发实验

6 个任务、每任务 5 个场景、4 条路线，共 120 次执行。使用冻结的 RoboTwin π0.5 checkpoint 29999 与原始 Mapika/decider-2b-vision。各路线初始图像和状态配对。

| 路线 | 成功 / 30 | VLA 调用 | JEV 调用 |
| --- | ---: | ---: | ---: |
| 原生 π0.5 | 25 | 298 | 0 |
| 每 10 步重新规划 | 21 | 1,749 | 0 |
| JEV + VLA，每个检查机会判断 | 26 | 398 | 1,141 |
| JEV + VLA，每 8 个检查机会判断 | 27 | 294 | 145 |

低频路线新增 `handover_block-11`、`put_bottles_dustbin-9` 两个成功，无反向变化。在双方成功的 25 个场景中，平均 rollout 时间为 156.1335 s 与 159.6192 s，增加约 2.23%。此处 rollout 包含模型请求、仿真和记录，不是单次推理耗时。

数据来源：[开发实验 evidence.json](../robotwin2-development-20261020/evidence.json)。作业 `development-20261019T082022-1727da`，结果归档 SHA-256：`e10b2885df262fcde4d72875f5af2e958bdb299497ee0319bfc91e9983c551de`。

## 2. 完整评测与补充消融

50 个任务、每任务 10 个场景；使用相同冻结 π0.5 权重、50 步动作块和 14 维动作。第一轮为三个策略共 1,500 次执行；第二轮为同检查点直接重规划 500 次。摘要记录全部初态指纹匹配。

| 路线 | 成功 / 500 | 成功率 | VLA 调用 | JEV 调用 |
| --- | ---: | ---: | ---: | ---: |
| 原生 π0.5 | 355 | 71.0% | 3,387 | 0 |
| 随机重规划 | 361 | 72.2% | 3,659 | 0 |
| JEV + VLA | 377 | 75.4% | 3,550 | 1,760 |
| 同检查点直接重规划 | 381 | 76.2% | 3,704 | 0 |

随机对照的重规划概率为开发组统计得到的 41/145，检查机制与低频 JEV 组一致；它不读取图像来决定是否重规划。

补充消融使用第一轮 JEV 的 1,760 个实际判断时刻，遇到这些时刻直接重新预测。它是冻结参考检查点回放，不是可部署的在线周期策略。轨迹提前成功或到达预算后结束，因此实际到达的检查点与 VLA 调用数可以不同。

| 配对比较 | 原失败→新成功 | 原成功→新失败 | 净增成功 |
| --- | ---: | ---: | ---: |
| 原生 → JEV + VLA | 44 | 22 | 22 |
| 原生 → 同检查点直接重规划 | 48 | 22 | 26 |
| JEV + VLA → 同检查点直接重规划 | 39 | 35 | 4 |

完整评测中重规划路线成功数更高，但当前 JEV 的选择没有优于同检查点直接重规划。两组各有改善与退步，不能用单个成功视频代替配对统计。

### 调用与时间记录

以下均为每组 500 场景累计值；不同组执行步数与成功/失败组成不同，且补充消融运行日期不同。它们是运行记录，不构成纯推理加速的因果比较。

rollout 包含模型请求、仿真、采图和执行日志，排除 reset、预热与末尾视频编码；请求耗时也包含输入准备或 HTTP 开销，不等于 GPU 核心计算时间。

| 路线 | rollout 累计 / s | VLA 请求累计 / s | JEV 请求累计 / s |
| --- | ---: | ---: | ---: |
| 原生 π0.5 | 68,223.88 | 324.24 | 0 |
| 随机重规划 | 67,046.68 | 349.54 | 0 |
| JEV + VLA | 65,800.41 | 339.06 | 538.33 |
| 同检查点直接重规划 | 63,873.12 | 348.94 | 0 |

完整字段、逐案例结果、原报告与视频校验值见 [research-evidence.json](research-evidence.json)。两份原始报告在该历史摘要中的 SHA-256 为：

- `full-clean-20261024T132502-8737a7`：`d583f8957ec37ba2116042657b0ae032d22259f15f56f26c0ef9caa4102de2a2`。
- `full-clean-20261031T145823-9256e3`：`f67f5e91cef3fdb143e59d1393697cf3f296c4a9337763b71ed7a47ca2b375a8`。

该 JSON 原先内嵌于已归档的[研究演示](../../jev-vla-research-proposal.html)中，历史核验日期为 2026-11-03。本次仅提取同一摘要，不表示再次读取或校验了服务器原始压缩包。

## 3. 案例与媒体

| 实验与场景 | 路线、结果 | 已归档媒体 |
| --- | --- | --- |
| 开发，handover_block-11 | 原生：失败，800 步 | [GIF](media/robotwin-development/handover_block-11--pi05-native.gif) |
| 开发，handover_block-11 | JEV + VLA：成功，267 步 | [GIF](media/robotwin-development/handover_block-11--pi05-decider-sparse.gif) |
| 完整评测，handover_block-1004 | 原生：失败，800 步 | [GIF](media/robotwin-full50/handover_block-1004--pi05-native.gif) · [原 MP4](media/robotwin-full50/handover_block-1004--pi05-native.mp4) |
| 完整评测，handover_block-1004 | JEV + VLA：成功，362 步 | [GIF](media/robotwin-full50/handover_block-1004--pi05-decider-sparse.gif) · [原 MP4](media/robotwin-full50/handover_block-1004--pi05-decider-sparse.mp4) |
| 完整评测，place_object_scale-1000 | JEV + VLA：成功，145 步 | [GIF](media/robotwin-full50/place_object_scale-1000--pi05-decider-sparse.gif) · [原 MP4](media/robotwin-full50/place_object_scale-1000--pi05-decider-sparse.mp4) |
| 补充消融，place_object_scale-1000 | 直接重规划：失败，400 步 | [GIF](media/robotwin-full50/place_object_scale-1000--pi05-checkpoint-replan.gif) · [原 MP4](media/robotwin-full50/place_object_scale-1000--pi05-checkpoint-replan.mp4) |

开发 GIF 为原始字节提取；完整评测的 MP4 也是原始字节提取，SHA 与内嵌结果记录一致。由 MP4 转换的 GIF 保留原始完整帧序列，未缩放、裁剪或调整播放倍速。录像约每 10 个控制步记录一帧、以约 3 fps 播放，不能用于测量真实任务耗时。来源与转换校验记录见 [media/SOURCE.json](media/SOURCE.json)。

## 4. 后续实验记录

- [困难任务三决策实验](../../../experiments/mechanism_audit/reference/结果汇总.txt)：8×5×8 次执行，与此处 500 场景分开分析。
- [Decider 微调](../../../experiments/decider_replan/README.md)：ViFailback 10k 数据上的离线训练，不是本页闭环策略使用的模型。
- [RoboTwin 离线迁移检查](../../../experiments/robotwin_offline_eval/README.md)：旧轨迹画面分类，不是新闭环 rollout。
