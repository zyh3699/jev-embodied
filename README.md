# jev-embodied

`jev-embodied` 是一个具身智能对比实验项目，研究 Jev 适合在机器人系统中承担什么角色，以及它与通用大模型、视觉语言模型和端到端 VLA 的关系。

实验从结构化候选决策、连续动作对比和统一视觉模型，推进到 JEV + VLA 重规划、数据采集与 Decider 微调。完整入口见[实验导航](docs/EXPERIMENTS.md)，目录约定见[仓库指南](docs/REPOSITORY_GUIDE.md)。

## 快速导航

| 内容 | 入口 |
| --- | --- |
| 全部实验代码、配置与复现说明 | [实验导航](docs/EXPERIMENTS.md) · [机器可读索引](experiments/catalog.json) |
| RoboTwin 全任务与重规划消融 | [全 50 任务](docs/ROBOTWIN2_FULL50_DLC.md) · [同检查时刻对照](docs/ROBOTWIN2_CHECKPOINT_REPLAN_DLC.md) |
| 三决策、分层机制与分支采集 | [机制实验](docs/ROBOTWIN2_MECHANISM_DLC.md) · [分层与采集](docs/ROBOTWIN2_RESEARCH_DLC.md) |
| Decider 数据准备与微调 | [训练说明](experiments/decider_replan/README.md) · [训练入口](experiments/decider_replan/train.py) |
| 标注、离线评估与结果审计 | [独立实验目录](experiments/README.md) |

## 实验进展

| 实验 | 范围 | 主要结果 |
| --- | --- | --- |
| [RoboTwin 开发实验](#robotwin-development) | 6 任务 × 5 场景 | 原生 π0.5 **25/30**；JEV + VLA **27/30** |
| [RoboTwin 完整评测与补充对照](#robotwin-full50) | 50 任务 × 10 场景 | 原生 **355/500**；JEV + VLA **377/500**；同检查点直接重规划 **381/500** |
| [三决策机制实验](#mechanism) | 8 任务 × 5 新场景 × 8 方案 | 原生 **20/40**；联合决策 **17/40**；固定 5 轮求解与 JEV 预算组均为 **23/40** |
| [Decider 微调](#decider-training) | ViFailback 10,000 样本 | 1,000 条测试集分类准确率 **53.0% → 60.5%** |

闭环评测表明重规划可以改变任务结果；同检查点直接重规划对照尚未显示 JEV 判断的独立优势。微调结果是离线分类指标，与闭环任务成功率分开记录。

研究过程按以下顺序展开：

| 阶段 | 研究问题 | 决策接口 | 主要环境 |
|---|---|---|---|
| 一阶段 | 面对结构化候选动作，Jev 与 GPT-6 Astra 的效率和成功率有何差异？ | 离散技能或分层子目标 | MuJoCo Panda、Meta-World、LIBERO |
| 二阶段 | 当所有路线最终都输出连续机器人动作时，VLM+Jev 与端到端 VLA 的差距在哪里？ | 连续 `H×7` 动作块 | LIBERO、Franka Panda |
| 三阶段 | 同一个本地多模态 JEV checkpoint 能否同时承担视觉规划与动作候选裁决？ | System 2 视觉关键点 + System 1 候选概率 | LIBERO、Franka Panda |
| 动作复用与重规划 | 由 VLA 生成动作、JEV 决定是否提前更新，能否改善执行？ | 继续旧动作 / 重新调用 VLA | LIBERO、RoboTwin 2 |
| 三决策机制 | 是否重规划、何时检查、求解几轮，分别有什么作用？ | 三组离散选择 | RoboTwin 2 困难任务 |
| 模型训练与离线评估 | 具身数据微调能否改善视觉判断？ | 当前图像与任务 → 继续 / 请求重规划 | ViFailback、历史 RoboTwin 轨迹 |

以下闭环任务成功率来自仿真环境的任务判定，不使用模型自评。GIF 和视频来自实际实验记录；早期墙钟对照保留等待时间，后续 RoboTwin 回放采用固定帧率，播放速度不代表运行耗时。

## 总体框架

### 一阶段：结构化决策

```text
任务与环境状态
      ↓
证据、阶段状态和候选技能
      ↓
┌──────────────┬──────────────┐
│     Jev      │ GPT-6 Astra  │
└──────────────┴──────────────┘
      ↓
确定性技能控制器
      ↓
机器人连续运动
```

这一阶段不要求模型直接输出关节或末端动作。模型只选择 `approach`、`grasp`、`transport`、`release` 等候选，连续控制由同一个代码控制器完成。

### 二阶段：连续动作对比

```text
π0.5 路线
双相机图像 + 任务 + 本体状态
               ↓
             π0.5
               ↓
          连续 H×7 动作块

VLM + Jev 路线
双相机图像 + 任务 + 本体状态
               ↓
      Qwen3.5 语义关键帧
               ↓
       RGB-D 几何与候选生成
               ↓
      Jev 选择一个 H×7 动作块
               ↓
             执行
```

无 Jev 消融路线使用相同的 VLM 和 RGB-D 候选，但固定执行 `nominal` 动作块。它用于区分“候选生成能力”和“Jev 候选裁决能力”。

### 三阶段：统一多模态 JEV

```text
双相机图像 + 任务 + 本体状态
               ↓
 JEV-27B-VL System 2 语义关键帧
               ↓
       RGB-D 几何与候选生成
               ↓
 JEV-27B-VL System 1 读取当前图像
       并选择一个 H×7 动作块
               ↓
             执行
```

三阶段使用同一个 `autotrust/JEV-27B-VL` 服务提供 `/v1/chat/completions` 和 `/v1/decide`。它省去了“Qwen VLM + 远端 Jev”两套模型，但仍保留外部 RGB-D 几何与动作候选层，因此不是端到端 VLA。

## 实验口径

- **配对原则**：同组路线共享任务、seed、初始状态、相机和资源上限。
- **成功判定**：闭环实验采用 MuJoCo、Meta-World、LIBERO 或 RoboTwin 的环境任务判据。
- **端到端时间**：包含模型推理、网络请求、仿真和机器人执行。
- **动作接口**：二阶段所有路线最终都执行有限、连续的 7 维动作序列。
- **失败记录**：步数耗尽、超时、模型格式错误和接口错误都保留在原始报告中。
- **费用口径**：依据 API token 用量和统一单价估算，仅用于项目内部比较。

# 一阶段：Jev 与 GPT 的结构化决策对比

## 实验设置

| 环境 | 任务 | 模型看到的输入 | 模型输出 |
|---|---|---|---|
| MuJoCo Panda | `transfer` | 任务目标、物体状态、可用技能 | 下一项技能 |
| Meta-World | reach、push、pick-place、drawer、door | 阶段状态、目标关系、候选子目标 | 子目标或技能 |
| LIBERO | 关闭抽屉 | GPT 视觉规划生成的候选和双相机证据 | 候选动作及速度 |

Jev 与 GPT-6 Astra 使用相同候选集合和确定性控制器。实验重点是局部结构化决策的成功率、墙钟时间和估算费用。

## 汇总结果

| 环境与范围 | Jev 路线 | GPT 路线 | 观察 |
|---|---:|---:|---|
| Panda `transfer`，seed 0 | 1/1；7.39 s；$0.000538 | 1/1；47.55 s；$0.5941 | 成功相同；Jev 快 6.4× |
| Meta-World 3 任务 × 2 seeds | 5/6；126.36 s；$0.0183 | 5/6；1075.66 s；$15.9184 | 成功相同；Jev 快 8.5× |
| Meta-World drawer/door × 2 seeds | 4/4；115.64 s；≥$0.0143 | 3/4；1403.73 s；≥$10.4788 | Jev 快 12.1× |
| LIBERO 关闭抽屉，init 0 | GPT 候选 + Jev：0/1；505 步 | GPT 候选 + GPT：0/1；310 步 | 两条路线均未完成任务 |

样本规模较小。这些结果支持“Jev 适合高频、结构化、候选有限的局部选择”，但不能推导出它对所有具身任务都有更高成功率。

完整数据见[一阶段实验报告](docs/results/reproduction-fixed-2026-09-24/RESULTS.md)。

## Panda：技能选择

两条路线在同一个 Panda 场景中完成相同 transfer 任务。墙钟 GIF 包含 API 等待时间。

![Panda Jev 与 GPT 墙钟对照](docs/results/reproduction-fixed-2026-09-24/panda/wallclock-comparison.gif)

[完整 MP4](docs/results/reproduction-fixed-2026-09-24/panda/wallclock-comparison.mp4) · [Jev 轨迹](docs/results/reproduction-fixed-2026-09-24/panda/jev-transfer.mp4) · [GPT 轨迹](docs/results/reproduction-fixed-2026-09-24/panda/gpt-transfer.mp4)

## Meta-World：分层子目标

`reach-v3`、`push-v3` 和 `pick-place-v3` 各使用两个相同 seeds。两条路线都在 `push-v3` seed 0 达到步数上限，其余五局成功。

![Meta-World 六组配对实验](docs/results/reproduction-fixed-2026-09-24/metaworld/paired-wallclock.gif)

抽屉和门实验为控制器提供通用阶段状态与候选接触动作，成功仍由 Meta-World 官方判定。

![Meta-World 抽屉和门任务](docs/results/reproduction-fixed-2026-09-24/metaworld-fixtures/paired-wallclock.gif)

[统计图](docs/results/reproduction-fixed-2026-09-24/metaworld/comparison/comparison.png) · [fixture 统计](docs/results/reproduction-fixed-2026-09-24/metaworld-fixtures/summary.json)

## LIBERO：视觉候选选择

两条路线共享 GPT 双相机视觉规划器，区别仅在于由 GPT 或 Jev 选择候选动作。两组都未通过关闭抽屉的官方判定，说明候选本身缺少可靠接触轨迹时，替换选择器并不能解决任务。

![一阶段 LIBERO 配对回放](docs/results/reproduction-fixed-2026-09-24/libero/drawer-supervisor-v2/comparison.gif)

# 二阶段：π0.5 与 VLM+Jev 连续动作实验

## 实验设置

| 项目 | 设置 |
|---|---|
| 仿真环境 | LIBERO / robosuite 1.4.1，OSC_POSE，20 Hz |
| 机器人 | Franka Panda |
| VLA | 官方 `pi05_libero` checkpoint |
| 本地 VLM | `Qwen/Qwen3.5-27B`，BF16，关闭 thinking |
| Jev | 远端 Jev API；二阶段不调用远端 GPT |
| 服务器 | 2 × NVIDIA H20 |
| 观测 | external + wrist RGB/RGB-D、任务文本、本体状态 |
| 执行 | 每次决策最多执行 5 个环境步，默认每局最多 400 步 |

## 对照路线

| 路线 | 规划 | 动作选择 | 输出 |
|---|---|---|---|
| `pi05` | π0.5 端到端完成 | π0.5 | 连续 `H×7` |
| `vlm-jev-triggered` | Qwen 只在首次、停滞、阶段切换或低置信时规划 | Jev 每轮选择候选 | 连续 `H×7` |
| `vlm-jev-dense` | Qwen 每轮重新规划 | Jev 每轮选择候选 | 连续 `H×7` |
| `vlm-chunk-no-jev` | Qwen 按需规划 | 固定选择 nominal 候选 | 连续 `H×7` |

## 实验序列

### 实验 A：连续动作接口与机械装置任务

任务为关闭抽屉和关闭微波炉，每个任务使用一个固定初态，四条路线共享 400 步上限。Qwen 输出视觉关键帧，通用生成器将其转换为连续候选动作块。

| 路线 | 成功 | 平均步数 | 平均墙钟时间 | VLM / Jev 请求 |
|---|---:|---:|---:|---:|
| π0.5 | 1/2 | 323.5 | 68.07 s | 0 / 0 |
| Triggered VLM + Jev | 0/2 | 400 | 502.06 s | 129 / 219 |
| Dense VLM + Jev | 0/2 | 400 | 589.99 s | 160 / 160 |
| Triggered VLM, no Jev | 0/2 | 400 | 189.93 s | 40 / 0 |

关闭抽屉：

![连续动作关闭抽屉](docs/results/phase2-action-chunks-2026-10-05/media/drawer-init0/comparison.gif)

关闭微波炉：

![连续动作关闭微波炉](docs/results/phase2-action-chunks-2026-10-05/media/microwave-init0/comparison.gif)

[完整实验 A 报告](docs/results/phase2-action-chunks-2026-10-05/RESULTS.md)

### 实验 B：受控桌面抓放任务

这一实验将任务范围固定为“识别指定包装物体，顶部抓取并放入开放篮子”。公开静态纹理只用于外观匹配，不提供当前场景位姿、分割或成功标签。两个任务均采用固定初态。

| 路线 | 成功 | 平均步数 | 平均墙钟时间 | VLM / Jev 请求 |
|---|---:|---:|---:|---:|
| π0.5 | 2/2 | 129.5 | 34.36 s | 0 / 0 |
| VLM, no Jev | 2/2 | 370.5 | 85.51 s | 22 / 0 |
| Triggered VLM + Jev | 2/2 | 485.5 | 154.43 s | 35 / 196 |
| Dense VLM + Jev | 2/2 | 483.0 | 372.37 s | 96 / 194 |

Alphabet soup：

![Alphabet soup 四路线成功对照](docs/results/phase2-reference-grounded-2026-10-06/media/alphabet-soup-init0/comparison.gif)

Cream cheese：

![Cream cheese 四路线成功对照](docs/results/phase2-reference-grounded-2026-10-06/media/cream-cheese-init0/comparison.gif)

四条路线共 8 局均通过官方成功判定。π0.5 用时和步数最少；Jev 路线能够完成任务，但倾向谨慎候选，且每轮远端请求增加了墙钟时间。

[完整实验 B 报告](docs/results/phase2-reference-grounded-2026-10-06/RESULTS.md)

### 实验 C：任务类型泛化

开发集和预先冻结的 holdout 各包含五类关系与操作：抓取放置、空间指代、打开抽屉、推动物体和操作炉灶。混合路线不使用静态纹理、候选区域编号或任务命名宏技能。

| 数据集 | 路线 | 官方成功 | 平均步数 | 平均墙钟时间 |
|---|---|---:|---:|---:|
| 开发 5 任务 | π0.5 | 5/5 | 106.4 | 37.75 s |
| 开发 5 任务 | VLM, no Jev | 0/5 | 320.0 | 81.39 s |
| 开发 5 任务 | Triggered VLM + Jev | 0/5 | 233.0 | 113.83 s |
| Holdout 5 任务 | π0.5 | 5/5 | 103.4 | 46.21 s |
| Holdout 5 任务 | Triggered VLM + Jev | 0/5 | 37.0 | 75.21 s |

推盘任务：

![推盘三路线实验](docs/results/phase2-generalization-2026-10-07/media/push-three-way.gif)

空间指代任务：

![空间关系三路线实验](docs/results/phase2-generalization-2026-10-07/media/spatial-three-way.gif)

打开抽屉：

![打开抽屉三路线实验](docs/results/phase2-generalization-2026-10-07/media/drawer-three-way.gif)

π0.5 在十个任务上全部成功。通用 VLM+Jev 的主要限制是缺少学习式 6D 末端姿态、接触状态下的短时闭环控制，以及遮挡后的稳定目标追踪。Jev 只能在已有候选中选择，不能创造候选集合中不存在的动作轨迹。

[完整实验 C 报告与五组 GIF](docs/results/phase2-generalization-2026-10-07/RESULTS.md)

### 实验 D：最小假设下的桌面抓放

这一实验使用同一套代码处理四个不同包装物体，并显式声明以下范围：

- 源物体可与公开 LIBERO 静态纹理做外观匹配；
- LIBERO 桌面候选采用世界坐标 `z=0` 支撑面；
- 采用顶部抓取；
- 目的地是开放容器，内部点由 RGB-D 容器几何估计；
- 不使用任务专用坐标、物体真值位姿或成功信号。

| 实验 | alphabet soup | cream cheese | salad dressing | milk | 合计 |
|---|---:|---:|---:|---:|---:|
| 独立 smoke | 成功，353 步 | — | — | — | 1/1 |
| 冻结重复 1 | 成功，473 步 | 运行时中止 | 运行时中止 | 成功，364 步 | 2/4 |
| 冻结重复 2 | 成功，468 步 | 运行时中止 | 运行时中止 | 运行时中止 | 1/4 |

成功轨迹：

![最小假设 alphabet soup 成功](docs/results/phase2-minimal-assumption-2026-10-07/media/alphabet-soup-success.gif)

![最小假设 milk 成功](docs/results/phase2-minimal-assumption-2026-10-07/media/milk-success.gif)

运行时中止轨迹：

![Cream cheese 中止轨迹](docs/results/phase2-minimal-assumption-2026-10-07/media/cream-cheese-failure.gif)

![Salad dressing 中止轨迹](docs/results/phase2-minimal-assumption-2026-10-07/media/salad-dressing-failure.gif)

运行时中止来自本地 Qwen 返回不完整 JSON，不能算成功，也不是完整控制预算下的物理失败。该实验说明加入明确、有限的桌面假设后，VLM+Jev 可以完成部分抓放任务；它不代表开放任务泛化已经解决。

[完整实验 D 报告与原始记录](docs/results/phase2-minimal-assumption-2026-10-07/RESULTS.md)

## 二阶段结果总览

| 实验范围 | π0.5 | VLM, no Jev | VLM + Jev | 可以支持的结论 |
|---|---:|---:|---:|---|
| 机械装置开发任务 | 1/2 | 0/2 | 0/2 | 连续接口一致不等于控制能力一致 |
| 两个受控抓放任务 | 2/2 | 2/2 | 4/4（两种 Jev 调度） | 候选充分时，Jev 可以完成局部动作选择 |
| 十个多类型泛化任务 | 10/10 | 开发集 0/5 | 开发集与 holdout 均 0/5 | 当前通用候选缺少 VLA 的 6D 接触策略 |
| 四物体最小假设抓放 | 未重复运行 π0.5 | 未运行 | 最好一次 2/4 | 有限几何与外观假设可恢复部分成功 |

## 如何理解 Jev 的作用

Jev 的优势是从少量、明确、可执行的候选中进行高频局部裁决。它不负责从图像恢复完整机器人动力学，也不能弥补候选集合中缺失的正确 6D 动作。

无 Jev 路线有时墙钟时间更短并不矛盾：无 Jev 直接调用本地 `nominal_chunk()`，选择几乎没有成本；有 Jev 路线每轮都包含远端推理和网络等待，并可能选择更谨慎的动作。实验 B 中无 Jev 为 85.51 秒，Triggered Jev 为 154.43 秒，但两者都成功。因此应同时观察成功率、环境步数、模型调用时间和端到端时间，而不能把“Jev 单次判断比 VLM 规划轻量”解释为“Jev 一定比本地固定规则快”。

# 三阶段：JEV-27B-VL 统一视觉决策

## 实验设置

| 项目 | 设置 |
|---|---|
| 模型 | `autotrust/JEV-27B-VL`，revision `ba3f0d5`，BF16 |
| 部署 | 单张 NVIDIA H20，vLLM 0.30.0，16K 上下文 |
| System 2 | 关闭 thinking，贪心 JSON 解码，生成语义视觉关键点 |
| System 1 | 官方 `/v1/decide`，读取当前 external + wrist 图像并输出候选概率 |
| 对照 | π0.5；同一 JEV-27B-VL System 2 + 固定 nominal 候选 |
| 判定 | LIBERO 官方成功谓词；每条 JEV 路线最多 400 或 500 步 |

## 路线与结果

| 任务与输入口径 | π0.5 | JEV-27B-VL unified | System2-only |
|---|---:|---:|---:|
| cream cheese → basket，direct | 成功，177 步 | 失败，0 步安全中止 | 失败，0 步安全中止 |
| cream cheese → basket，外观参考辅助 | 成功，126 步 | 失败，500 步 | 失败，500 步 |
| alphabet soup → basket，direct | 成功，155 步 | 失败，230 步安全中止 | 失败，500 步 |

Cream cheese direct：

![JEV-27B-VL cream cheese direct](docs/results/phase3-jev27vl-2026-10-09/media/cream-direct/comparison.gif)

Cream cheese assisted：

![JEV-27B-VL cream cheese assisted](docs/results/phase3-jev27vl-2026-10-09/media/cream-assisted/comparison.gif)

Alphabet soup direct：

![JEV-27B-VL alphabet soup direct](docs/results/phase3-jev27vl-2026-10-09/media/alphabet-direct/comparison.gif)

两个本地接口均已验证可用，System 1 在闭环中的中位延迟约 1.51–1.68 秒。当前任务成功率仍为 π0.5 3/3、unified 0/3、System2-only 0/3。主要失败来自精确抓取像素、抓取恢复时的对象重识别漂移、接触阶段不稳定和投放闭环，而不是接口无法运行。结果说明 JEV-27B-VL 能统一视觉规划与候选裁决，但不会因此自动获得 VLA 的连续动作能力。

[完整三阶段报告、结构化指标与 MP4](docs/results/phase3-jev27vl-2026-10-09/RESULTS.md)

# 后续实验：JEV + VLA 重规划

这一组实验将动作生成交给冻结的 VLA。JEV 不再选择手写控制器生成的动作，而是在执行过程中判断：继续已有动作，还是重新调用 VLA。

这里的 JEV 使用本地 `Mapika/decider-2b-vision`，与三阶段的 `JEV-27B-VL` 是不同模型。以下闭环结果均使用开源 Decider 原始权重，后文的微调模型尚未用于这些闭环评测。

```text
图像 + 任务 + 机器人状态 → π0.5 → 动作队列
                                        ↓
                                  执行一段动作
                                        ↓
                   检查时刻：JEV 读取前后图像、状态与剩余动作
                                ↙                  ↘
                         继续已有动作           重新调用 π0.5

动作队列耗尽时，自动调用 π0.5 生成下一段。
```

## LIBERO：动作复用与调用成本

6 个任务、每任务 2 个初态、4 条路线，共 48 次执行。各路线使用相同初态和冻结的 `pi05_libero`。本轮模型实际返回 10 步动作；长动作块路线执行完队列再预测，固定路线每 5 步重新预测。

| 路线 | 成功 | VLA 调用总数 | JEV 调用总数 | 每局平均墙钟时间 |
| --- | ---: | ---: | ---: | ---: |
| 每 5 步重新预测 | 12/12 | 297 | 0 | 48.88 s |
| 执行完整动作队列 | 12/12 | 143 | 0 | 44.39 s |
| 图像变化阈值 | 12/12 | 234 | 0 | 44.58 s |
| JEV 视觉判断 | 12/12 | 286 | 274 | 53.95 s |

墙钟时间含环境初始化。本轮 JEV 的两个阈值均为 0.8，274 次判断全部触发回退，没有实现旧动作复用；其请求平均耗时为 355.9 ms，VLA 为 87.8 ms。因此这一轮验证了执行链路，但没有获得门控加速收益。

[原始 development 结果与成本分析](docs/ADAPTIVE_EFFICIENCY_V2.md#已完成的-dlc-development) · [部署说明](docs/ADAPTIVE_DLC.md)

<a id="robotwin-development"></a>

## RoboTwin：6 任务开发实验

使用 RoboTwin 共同训练的 π0.5 checkpoint `29999`，三相机 RGB、任务文本和 14 维本体状态作为输入，输出 50 步双臂关节与夹爪动作。6 个任务各取 5 个专家可解场景，四路线共享初态，共 120 次执行。

每执行 10 步、且队列还有动作时，形成一次检查机会。密集 JEV 路线逐次检查；低频 JEV 路线在第 1、9、17……个检查机会调用，计数跨动作块累计。**这是间隔 8 个检查机会，不是每 8 个控制步。** 继续分数 ≥ 0.55 且证据充分分数 ≥ 0.65 时继续，否则重新预测。

| 路线 | 成功 | 成功率 | VLA 调用总数 | JEV 调用总数 |
| --- | ---: | ---: | ---: | ---: |
| 原生 π0.5：执行完整 50 步动作块 | 25/30 | 83.3% | 298 | 0 |
| 每 10 步重新规划 | 21/30 | 70.0% | 1,749 | 0 |
| JEV + VLA：每个机会检查 | 26/30 | 86.7% | 398 | 1,141 |
| JEV + VLA：低频检查 | **27/30** | **90.0%** | 294 | 145 |

低频组保留了原生策略的全部 25 个成功场景，新增双臂交接、瓶子投放各 1 个成功。在双方均成功的 25 个场景中，执行耗时平均为 156.13 → 159.62 s，增加约 2.2%。这是小规模共同训练任务上的观察，后续扩大评测并加入直接重规划对照。

双臂交接，`handover_block` / seed 11：

| 原生 π0.5：800 步达到预算 | JEV + VLA：267 步成功 |
| --- | --- |
| ![开发实验原生交接轨迹](docs/results/replanning-summary-20261128/media/robotwin-development/handover_block-11--pi05-native.gif) | ![开发实验 JEV 交接轨迹](docs/results/replanning-summary-20261128/media/robotwin-development/handover_block-11--pi05-decider-sparse.gif) |

JEV 组在第 10 步触发重规划。回放每 10 个控制步采样，按固定帧率播放，仅展示动作过程。

[完整开发结果与逐任务成功数](docs/results/robotwin2-development-20261020/evidence.json) · [RoboTwin 部署说明](docs/ROBOTWIN2_DLC.md)

<a id="robotwin-full50"></a>

## RoboTwin：50 任务完整评测与同检查点对照

将评测扩大到 **50 任务 × 10 场景 = 500 个配对场景**，保持相同冻结权重、14 维动作接口、50 步动作块及官方任务预算。第一轮比较原生、随机重规划和低频 JEV + VLA，共 1,500 次执行；第二轮补跑同检查点直接重规划，共计 2,000 次执行。

随机对照在相同低频检查机制下，以 41/145 ≈ 28.3% 的固定概率重规划；该概率取自开发组，并非在完整评测上调参，也不强求最终调用总数相同。

补充对照读取第一轮 JEV 的 **1,760 个实际判断时刻**：无论当时 JEV 选继续还是重规划，对照均重新调用 VLA。它回放的是已冻结的场景检查时刻，不是新设定的固定周期在线策略；双方可能因提前成功而到达不同数量的检查点。

| 路线 | 成功 / 500 | 成功率 | 相对原生 | VLA 调用总数 | JEV 调用总数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原生 π0.5 | 355 | 71.0% | — | 3,387 | 0 |
| 随机重规划 | 361 | 72.2% | +1.2 个百分点 | 3,659 | 0 |
| JEV + VLA | 377 | 75.4% | +4.4 个百分点 | 3,550 | 1,760 |
| 同检查点直接重规划 | **381** | **76.2%** | +5.2 个百分点 | 3,704 | 0 |

相对原生，JEV 组有 44 个场景由失败变成功、22 个反向变化，净增 22 次成功。同检查点直接重规划相对 JEV 组有 39 个改善、35 个退步，净增 4 次成功。结果支持研究重规划的作用，但尚未证明当前 JEV 选择优于同检查点直接重规划，也不能据此声称推理加速。

方块交接，`handover_block` / seed 1004：

| 原生 π0.5：800 步失败 | JEV + VLA：362 步成功 |
| --- | --- |
| ![完整评测原生交接轨迹](docs/results/replanning-summary-20261128/media/robotwin-full50/handover_block-1004--pi05-native.gif) | ![完整评测 JEV 交接轨迹](docs/results/replanning-summary-20261128/media/robotwin-full50/handover_block-1004--pi05-decider-sparse.gif) |

同检查点直接重规划在该场景也成功，用时 363 个控制步；该案例展示重规划的潜在作用。

物体放秤，`place_object_scale` / seed 1000：

| JEV + VLA：145 步成功 | 同检查点直接重规划：400 步失败 |
| --- | --- |
| ![完整评测 JEV 放秤轨迹](docs/results/replanning-summary-20261128/media/robotwin-full50/place_object_scale-1000--pi05-decider-sparse.gif) | ![完整评测直接重规划放秤轨迹](docs/results/replanning-summary-20261128/media/robotwin-full50/place_object_scale-1000--pi05-checkpoint-replan.gif) |

两种重规划方式各有胜负：例如 `click_alarmclock` / seed 1008，JEV 组失败，直接重规划组成功。上述案例用于说明执行差异，整体结果以上方全部 500 场景为准。GIF 由已归档的原始视频转换，固定帧率不代表真实运行速度。

[结果摘要与案例原视频](docs/results/replanning-summary-20261128/RESULTS.md) · [全任务配置](docs/ROBOTWIN2_FULL50_DLC.md) · [同检查点对照协议](docs/ROBOTWIN2_CHECKPOINT_REPLAN_DLC.md)

<a id="mechanism"></a>

# 机制实验：三个决策

在 8 个历史较难任务上选取 5 个新场景，共 40 个配对场景，比较 8 种方案、完成 320 次执行。JEV 使用冻结开源权重，本轮不进行训练。

三个决策分别是：是否重规划、执行 10/40 步后何时再检查、下次 VLA 生成动作使用 5/10 轮 flow 求解。**求解轮数改变生成动作时的计算量，动作块仍为 50 步。**

| 方案 | 成功 / 40 | 成功率 | VLA 调用总数 | JEV 调用总数 |
| --- | ---: | ---: | ---: | ---: |
| 原生 π0.5，求解 10 轮 | 20 | 50.0% | 391 | 0 |
| 每 40 步直接重规划，求解 10 轮 | 17 | 42.5% | 535 | 0 |
| 每 40 步 JEV 判断，求解 10 轮 | 20 | 50.0% | 391 | 484 |
| 每 10 步 JEV 判断，求解 10 轮 | 20 | 50.0% | 391 | 1,907 |
| JEV 判断重规划及下次检查时间 | 20 | 50.0% | 391 | 484 |
| 每 40 步直接重规划，求解 5 轮 | **23** | **57.5%** | 495 | 0 |
| 每 40 步直接重规划，JEV 选择求解轮数 | **23** | **57.5%** | 495 | 495 |
| JEV 同时决定三项 | 17 | 42.5% | 400 | 498 |

本轮最终选择集中为继续执行、40 步后检查、5 轮求解；预算组的动作预测与固定 5 轮对照完全一致，最高成功率不能归因于自适应预算判断。提示词和阈值可能影响这种偏好，需要在相同输入下单独对照。该轮提供了后续训练与校准的依据，而非三决策联合收益的验证。

[完整结果、耗时与逐任务分析](experiments/mechanism_audit/reference/结果汇总.txt) · [事件审计](experiments/mechanism_audit/reference/event-audit-summary.json) · [实验代码与 DLC 配置](docs/ROBOTWIN2_MECHANISM_DLC.md)

<a id="decider-training"></a>

# 模型训练：Decider 重规划判断

## 数据与训练设置

这轮先训练一个视觉二分类决策器：**当前 RGB 图像 + 任务文本 + 两个选项 → 继续执行 / 请求重规划**。没有输入机器人 state、剩余动作或历史画面；它与前述闭环门控的完整输入不同。

数据流程：ViFailback 轨迹与干预标注 → 提取成功轨迹中间帧、纠正/避险关键帧 → 图像去重 → 按任务族与指令分组划分 → 监督微调。

| 项目 | 设置 |
| --- | --- |
| 基础模型 | `Mapika/decider-2b-vision` |
| 数据规模 | 10,000 条；训练 8,000 / 验证 1,000 / 测试 1,000 |
| 继续标签 | 成功轨迹的中间画面 |
| 重规划标签 | 人工纠正或避险标注的关键帧 |
| 训练方式 | 冻结视觉模块，直接微调语言侧参数；非 LoRA |
| 优化 | 加权交叉熵，训练时随机交换选项顺序 |
| 配置 | 3 轮、1,500 个优化步；有效批量 16；学习率 5×10⁻⁶ |

这些标签表示画面中是否存在干预需求，是弱监督代理；没有通过“继续/重规划”两条同状态分支验证重规划收益。本轮没有混入 RecoverBench 或 RoboTwin 评估样本。

## ViFailback 测试集结果

固定 1,000 条测试样本，两类各 500 条，比较原模型和训练结束的模型：

| 指标 | 训练前 | 训练后 |
| --- | ---: | ---: |
| 分类准确率 | 53.0% | **60.5%** |
| 重规划标签召回率 | 16.8%（84/500） | **70.0%（350/500）** |
| 继续标签样本误报为重规划 | 10.8%（54/500） | 49.0%（245/500） |

模型对干预类样本更敏感，同时增加了继续标签样本的误报。这里的 60.5% 是测试集分类准确率，不是机器人闭环任务成功率。

[数据与训练说明](experiments/decider_replan/README.md) · [训练脚本](experiments/decider_replan/train.py) · [测试结果与混淆矩阵](experiments/decider_replan/evidence/training-summary.json)

## RoboTwin 历史轨迹离线检查

从已有 12 个任务、24 条成功/失败轨迹中提取 71 个去重检查点。助手根据过去与当前画面给出 38 条继续、8 条需纠正、25 条不确定的参考标签；仅 46 条明确标签参与评分。主设置为当前头部相机和固定选项顺序。

| 指标 | 原模型 | 微调模型 |
| --- | ---: | ---: |
| 与参考标签一致 | 39/46（84.8%） | 30/46（65.2%） |
| 识别需纠正样本 | 3/8 | 4/8 |
| 将继续样本误报为重规划 | 2/38 | 12/38 |

这是小规模迁移检查：参考标签由助手审阅画面给出，不是独立专家真值，也不是同状态分支结果。异常召回略升，但总体一致率下降，尚未显示跨数据来源的整体优势。

[离线评估协议与结果](experiments/robotwin_offline_eval/README.md)

## 数据工具与方法实现

已有代码包括 [40 条 API 标注 pilot](experiments/annotation_pilot/README.md)、[分层机制与同状态分支采集](docs/ROBOTWIN2_RESEARCH_DLC.md)、[训练数据校验](experiments/decider_replan/validate_data.py)。API 辅助标注、仿真分支监督和本轮 ViFailback 弱监督训练是不同数据流程；现有论文中的 VLA 内部信号检查方案尚无已完成的闭环结果，未计入上述实验统计。

# 运行项目

## 基础安装

主平台使用 Python 3.12；Meta-World 和 LIBERO 建议使用独立 Python 3.11 环境。

```bash
git clone https://github.com/zyh3699/jev-embodied.git
cd jev-embodied

conda create -n jev-embodied python=3.12 -y
conda activate jev-embodied
python -m pip install -e '.[video,plots]'

npm ci
npm run build
jev-embodied serve --port 8090
```

浏览器打开 <http://127.0.0.1:8090>。模型凭据保存在本机连接存储中，不写入实验报告或仓库。

## 一阶段复现

Panda：

```bash
jev-embodied evaluate \
  --manifest benchmarks/builtin-smoke.json \
  --output runs/panda-jev \
  --policy jev --connection-source saved \
  --control-mode skills --observation-mode privileged \
  --max-steps 30 --max-calls 60 --timeout 600 \
  --validation-retries 1 --request-retries 1 --continue-on-error
```

Meta-World：

```bash
python scripts/run_metaworld_hierarchical_comparison.py \
  --output runs/metaworld-paired \
  --worker-python .venv-metaworld/bin/python \
  --plot-python "$(which python)" \
  --validation-retries 1 --request-retries 1
```

## 二阶段复现

双 H20 部署步骤见[服务器实验手册](docs/PHASE2_SERVER.md)。四路线运行示例：

```bash
jev-embodied phase2-compare \
  --manifest benchmarks/libero-phase2-supported-smoke.json \
  --output runs/phase2-smoke \
  --worker-python .venv-libero/bin/python \
  --modes pi05 vlm-jev-triggered vlm-jev-dense vlm-chunk-no-jev \
  --pi05-host 127.0.0.1 --pi05-port 8000 \
  --vlm-base-url http://127.0.0.1:8001/v1 \
  --vlm-model Qwen/Qwen3.5-27B \
  --continue-on-error
```

最小假设抓放实验使用：

```bash
jev-embodied phase2-compare \
  --manifest benchmarks/libero-phase2-assisted-final.json \
  --output runs/phase2-assisted \
  --worker-python .venv-libero/bin/python \
  --modes vlm-jev-triggered \
  --source-grounding appearance-reference \
  --vlm-base-url http://127.0.0.1:8001/v1 \
  --vlm-model Qwen/Qwen3.5-27B \
  --max-steps 550 --request-retries 2 --continue-on-error
```

实验输出目录必须不存在。正式实验前建议先运行单任务 smoke 清单，确认模型服务、仿真 worker、初始状态配对和媒体记录链路正常。

## 三阶段复现

先按模型仓库的 `serve_decide.py` 在单张 80GB 以上 GPU 启动 JEV-27B-VL，同时开放 System 2 与 System 1；实验端运行：

```bash
jev-embodied phase3-compare \
  --manifest benchmarks/libero-phase2-supported-smoke.json \
  --output runs/phase3-jev27vl \
  --worker-python .venv-libero/bin/python \
  --modes pi05 jev27vl-unified jev27vl-system2-only \
  --pi05-host 127.0.0.1 --pi05-port 8000 \
  --vlm-base-url http://127.0.0.1:8002/v1 \
  --vlm-model autotrust/JEV-27B-VL \
  --vlm-revision ba3f0d584994b37998f235c0a3f6f1beff32ba1e \
  --source-grounding direct \
  --max-steps 500 --continue-on-error
```

服务端必须避免让 System 2 继承会触发额外采样核的默认 `top_k/top_p`；客户端已固定 `temperature=0, top_k=0, top_p=1.0`。完整部署参数和本轮环境问题记录见[三阶段实验报告](docs/results/phase3-jev27vl-2026-10-09/RESULTS.md)。

## 仓库结构

```text
frontend/       实验配置与运行界面
src/            Python 服务、策略、动作块生成与评测逻辑
benchmarks/     Panda、Meta-World、LIBERO、RoboTwin 冻结任务清单
deployment/     模型与资源锁文件、DLC 环境和启动配置
scripts/        实验运行、回放、绘图和结果校验脚本
experiments/    Decider 训练、标注、离线评估与机制审计源码
tests/          CPU 单元测试、协议与模拟服务测试
docs/           实验导航、仓库指南与部署说明
docs/results/   协议、原始报告、结构化指标、GIF 和视频
```

## 验证

```bash
npm run build
python scripts/check_repository.py
python -m embodied_jev.cli --help
python -m unittest discover -s tests
```

项目采用 [MIT License](LICENSE)。
