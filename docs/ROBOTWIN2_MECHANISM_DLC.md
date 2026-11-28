# RoboTwin 三决策机制 DLC 实验

## 实验范围

固定现有 π0.5 和第三方 Mapika Decider 权重，不进行微调。一次运行
8 个困难任务 × 每任务 5 个新有效场景 × 8 个实验臂，共 320 个 episode。
该子集用于机制探索，不能据此声称全50任务提升或新机制已具备新颖性。

任务只依据历史 `pi05-native` 成功率升序选择，同率按任务名排序，未按
JEV收益筛选：`hanging_mug`、`move_pillbottle_pad`、`move_stapler_pad`、
`click_bell`、`stamp_seal`、`stack_blocks_three`、`blocks_ranking_size`、
`handover_block`。历史该子集为20/80成功；全50排名、来源SHA256和选择规则
保存在 `docs/results/robotwin2-mechanism-preparation-20261107/task-selection.json`。

每任务从2000–2099递增尝试seed，预先用官方专家执行
`play_once()`，仅当 `plan_success and check_success()` 时接受，取首5个。
历史native场景seed为1000–1073，与新候选区间无重叠。实际有效seed由DLC
准备阶段确认；每次尝试及失败原因均保留，不按模型成功与否补换场景。
各臂重新reset并共享场景、prompt和初始观测fingerprint。

## 八个实验臂

| 模式 | 改变的决策 |
| --- | --- |
| `pi05-native` | 原生完整50步动作队列，k=10 |
| `replan40-k10` | 固定每40控制步重规划，k=10 |
| `jev-check40-k10` | JEV判断是否重规划；固定40步检查，k=10 |
| `jev-check10-k10` | JEV判断是否重规划；固定10步检查，k=10 |
| `jev-adaptive-check-k10` | JEV判断重规划及下次10/40步检查，k=10 |
| `replan40-k5` | 固定40步重规划，k=5 |
| `jev-budget-check40` | 固定40步重规划；JEV选择k=5/10 |
| `jev-joint` | JEV联合选择重规划、检查间隔和k=5/10 |

模式以 `robotwin_mechanism.MODE_SPECS` 为准。检查使用绝对控制步时钟，
队列耗尽会强制调用VLA，但不会额外强制JEV检查。k是flow内部求解轮数，
动作预测长度仍为50，不修改官方动作、物理过程、成功判据或完整步数预算。
报告使用 `CONTRASTS` 分别比较三个决策；整条策略的paired结果并非同一物理
状态的反事实干预，不能把联合模式的收益全部归于某一个槽位。

## 一条命令启动

建议：**1 Worker、4张H20**（也支持8卡）、32 CPU、128 GiB内存、
16 GiB共享内存；任务本地 `/tmp` 空闲至少120 GiB，8卡至少160 GiB。
沿用已成功任务的同一镜像和挂载：OSS挂载到 `/mnt/oss`，只读检查点所在
CPFS挂载到 `/mnt/data`。每lane至少4 CPU，GPU必须由调度器暴露且为sm_90。
使用新container；项目沿用 `/tmp/robotwin2-full50-project`，不同源码标记
的已有目录会报错，不会覆盖。

```sh
python /mnt/oss/users/zyh/releases/jev-robotwin2-mechanism-20261107-v1/dlc_robotwin_mechanism.py --config /mnt/oss/users/zyh/releases/jev-robotwin2-mechanism-20261107-v1/job.json --profile full --gpus 4
```

运行自带GPU/render自检、双求解预算及四槽预热，无需先另交smoke任务。
`--profile smoke` 仅供可选接口排障：每lane一个不同任务、一个有效seed、
全部8臂、最多60步；4卡共32个episode，不用于成功率结论。`--tasks` 可选
明确子集，报告会标注subset；lane数不得超过任务数。`--plan` 只读、纯标准库，
不解包、不枚举GPU。

父进程只恢复一次共享runtime及资源；子进程调用原单lane启动器的
`--prepared`路径。每lane独立GPU UUID、CPU亲和、端口、缓存和renderer
PCI核对，绝不扩大调度器GPU掩码。恢复阶段与运行阶段每30秒打印状态。

## 打包与结果

本地候选使用 `scripts/package_robotwin_mechanism.py --prepare <新临时目录>`；
显式发布使用 `--publish <候选目录>`。路径为
`/mnt/oss/users/zyh/releases/jev-robotwin2-mechanism-20261107-v1`，
已有release绝不覆盖。仅上传4个对象：`project.tar.gz`、`job.json`、
`dlc_robotwin.py`、`dlc_robotwin_mechanism.py`。校验源码、bootstrap和选择元数据
哈希；包中只收录本说明与选择元数据，不打包整个docs媒体树。不重复上传
runtime或模型，不在OSS上解压。

输出根目录：`/mnt/oss/users/zyh/experiments/robotwin2-mechanism-v1/`。
每个paired场景完成8臂后，lane的 `checkpoints/` 上传一个包含该场景完整审计、
当前报告及case准备证据的tar对象；最后另存lane完整archive和launcher日志。
父级保留 `run.json`、`report.json`、`status.json`；缺失、模型错误、聚合失败、
日志或报告保存失败都会标error并非零退出，保存异常不掩盖原始执行异常。
父级聚合调用已恢复phase2 Python中的新runner，不依赖系统Python安装httpx。

实施状态：本地单元测试与打包检查；真实GPU兼容性及效果由DLC确认。
