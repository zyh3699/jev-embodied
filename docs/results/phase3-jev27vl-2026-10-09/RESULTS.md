# 三阶段：JEV-27B-VL 统一视觉决策实验

实验日期为 2026-10-09。实验在双卡 NVIDIA H20 服务器上运行：GPU0 部署官方 `pi05_libero` checkpoint，GPU1 以 BF16 部署 `autotrust/JEV-27B-VL` revision `ba3f0d5`。成功只采用 LIBERO 官方 `check_success()`，模型自评不参与结果。

## 路线

| 路线 | 视觉规划 | 动作选择 | 连续动作来源 |
|---|---|---|---|
| `pi05` | π0.5 | π0.5 | π0.5 直接输出 `H×7` |
| `jev27vl-unified` | JEV-27B-VL System 2 | 同一模型的 System 1 `/v1/decide`，同时读取当前双相机图像 | 通用 RGB-D 层生成候选 `H×7` |
| `jev27vl-system2-only` | JEV-27B-VL System 2 | 固定选择 nominal 候选 | 与 unified 相同的通用 RGB-D 层 |

这不是把 JEV-27B-VL 当作端到端 VLA。模型不直接回归 7 维机器人动作；System 2 产生语义视觉关键点，RGB-D 层生成可执行候选，System 1 在候选中输出概率。

## 模型服务

权重保存在用户目录，不修改系统 Python。官方 `serve_decide.py` 同时提供两个接口：

```bash
CUDA_VISIBLE_DEVICES=1 \
VLLM_CACHE_ROOT=/tmp/vllm-cache \
TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor-cache \
python JEV-27B-VL/serve_decide.py \
  --model JEV-27B-VL \
  --served-model-name autotrust/JEV-27B-VL \
  --enable-lora --max-lora-rank 32 \
  --lora-modules jev-decision=JEV-27B-VL/adapter_vllm \
  --logprobs-mode processed_logprobs \
  --max-model-len 16384 --enable-prefix-caching \
  --mamba-cache-mode align --limit-mm-per-prompt '{"image": 8}' \
  --max-num-seqs 8 --trust-request-chat-template \
  --generation-config vllm --host 127.0.0.1 --port 8002
```

本机 vLLM 0.30.0 在启用 `top_k` 或截断 `top_p` 时会尝试 JIT 编译 FlashInfer 采样核，而服务器只有 CUDA runtime、没有全局 nvcc。实验请求因此固定 `temperature=0, top_k=0, top_p=1.0`，避免安装或修改全局 CUDA。容器同时缺少 GLVND vendor JSON；LIBERO worker 通过 `/tmp` 中的最小 NVIDIA EGL vendor 描述恢复离屏渲染，没有修改 `/usr`。

## 结果

| 任务与输入口径 | π0.5 | JEV-27B-VL unified | JEV-27B-VL System2-only |
|---|---:|---:|---:|
| cream cheese → basket，direct | 成功，177 步 | 失败，0 步安全中止 | 失败，0 步安全中止 |
| cream cheese → basket，外观参考辅助 | 成功，126 步 | 失败，500 步 | 失败，500 步 |
| alphabet soup → basket，direct | 成功，155 步 | 失败，230 步安全中止 | 失败，500 步 |

当前三组中，π0.5 为 3/3，JEV-27B-VL unified 为 0/3，System2-only 为 0/3。样本很小，不能当作模型通用能力排行榜；它只描述当前控制协议、任务和冻结初态下的结果。

## 主要观察

1. JEV-27B-VL 的两个能力接口都可在一张 H20 上运行。独立图像冒烟中，System 1 正确识别机器人抽屉场景；进入闭环后，System 1 的中位延迟为 1.51–1.68 秒，System 2 中位延迟为 1.77–3.28 秒。
2. direct cream cheese 在动作前失败。模型连续六次给出的抓取像素都没有落到 RGB-D 识别出的物体中心，安全校验拒绝执行。
3. direct alphabet soup 能进入完整闭环。unified 执行 230 步后，在抓取恢复时把篮子白色内衬误认为目标罐；三次独立目标裁判都拒绝该点，因此安全中止。
4. 外观参考解决了 cream cheese 的初始语义落点，但没有解决接触控制。unified 在 500 步中发生 14 次 `failed_grasp_reopen`，System2-only 发生 17 次，均未稳定完成抓取。
5. System 1 增加了真实的本地图像候选决策，但本轮没有转化为任务成功。cream assisted 中 unified 比 no-head 多 100 次 System 1 调用，墙钟时间增加约 127 秒。
6. alphabet System2-only 曾进入抓取后抬升与释放运输阶段，但 500 步内未通过官方投放判定。这说明候选执行器具备部分任务链条，最终落点与闭环稳定性仍不足。

## 回放

Cream cheese，direct：

![Cream cheese direct](media/cream-direct/comparison.gif)

Cream cheese，外观参考辅助：

![Cream cheese assisted](media/cream-assisted/comparison.gif)

Alphabet soup，direct：

![Alphabet soup direct](media/alphabet-direct/comparison.gif)

每组目录同时包含 MP4、首帧、末帧和媒体校验信息。结构化数据见 [`metrics.json`](metrics.json)，冻结协议见 [`raw/`](raw/)。完整逐步 episode 与相机帧保留在服务器 `/mnt/oss/users/zyh/experiments/`，避免把数百 MB 中间帧全部提交到 Git。

## 结论

JEV-27B-VL 确实把 VLM 和候选概率决策放进了同一个本地 checkpoint，因而可以替代“Qwen VLM + 远端 Jev”两套服务。但它仍不是 π0.5 类型的 VLA：视觉语义关键点、动作候选和低层执行仍需外部模块。本轮表明，换成带视觉的 JEV 可以简化系统并让 System 1 直接看图裁决，却没有自动解决精确抓取、遮挡后的对象持续跟踪、接触阶段稳定性和投放闭环。
