# MiniMax H3 · TP=2 · NVFP4 E5M3

在 RTX PRO 5000 72GB Blackwell 上，用 6 种 Attention 跑完 54 条有声视频。另用 033 的 10 秒和 15 秒视频各做两次去掉 QK Hadamard 的对照。新增 033 的 10 秒 P Group 512 Dynamic Max 复现，共 59 条，逐条记录见 [runs.csv](runs.csv)。

[实验版本记录](VERSIONS.md) 按 A–F 列出实际运行代码、归档文件摘要、复现提交和验证范围。

## F · NVFP4 E5M3 + BF16 三项 + V + Disable Q Smooth

`v-only-no-q` 使用 NVFP4 E5M3、BF16 Exp、BF16 Row Sum、BF16 K64 模拟累加和全局 +V。关闭 +P、Q Smooth 和 QK HMT。Q、K、V、P 均保持每 16 个值一个动态 scale。关闭 +P 只改变归一化分母，PV 仍使用量化再反量化的 P。

记 P 为未量化的 BF16 指数值，P̂ 为反量化后的权重，μ 为 V 每个 head 每个通道沿有效 token 的均值。F 的计算为

```text
D = RowSum(P)
W = RowSum(P̂)
O = (P̂ @ QDQ(V − μ)) / D + (W / D) × μ
```

两路行和遵循相同的 online softmax 重缩放和 BF16 分组求和顺序。直接加回 μ 会漏掉 W/D 对均值项的影响。

完成下方环境配置后，可查看计划、测试以及执行单条或全部九条。F 与已归档的 59 条分开管理，`bash launch.sh all` 仍复现历史清单。

```bash
python run.py --backend v-only-no-q
PYTHONPATH="$H3_NATIVE" python check_v_only.py
bash launch.sh v-only-no-q 033 243
bash launch.sh v-only-no-q
python verify.py "$H3_OUTPUT" --backend v-only-no-q > f-runs.csv
```

## 设计与结果

固定 seed 1101、TP=2、50 步、1248×768、24 FPS。031 是电车进站，033 是红色公交车转弯，050 是舞者横移。每条使用对应原始提示词，音频为 32 kHz AAC 双声道。5、10、15 秒是名义长度，实际分别为 124、243、362 帧。不同 TP 下固定 seed 也可能产生不同画面，本表只比较 TP=2。

下表为 DiT 耗时，单位为分钟。前六行取三个场景的中位数，最后三行是 033 单个样本的实测值。每个条件只跑一次，不包含独立预热。多组 GPU 并行时会共享主机资源。

|CLI 名称|Attention|5 秒|10 秒|15 秒|数量|
|---|---|---:|---:|---:|---:|
|bf16|BF16 cuDNN SDPA|8.37|22.59|43.52|9|
|native|Native SageV3|7.53|16.61|30.10|9|
|native-bf16|Native SageV3 + BF16 三项|10.38|30.54|61.20|9|
|e5m3|NVFP4 E5M3 + BF16 三项|34.27|119.97|262.66|9|
|hmt-pv|NVFP4 E5M3 + BF16 三项 + HMT + P + V|30.01|100.51|212.42|9|
|hmt-pv-no-q|NVFP4 E5M3 + BF16 三项 + HMT + P + V + Disable Q Smooth|28.39|98.60|209.10|9|
|pv|NVFP4 E5M3 + BF16 三项 + P + V|—|98.59|210.68|2|
|pv-no-q|NVFP4 E5M3 + BF16 三项 + P + V + Disable Q Smooth|—|98.35|208.88|2|
|pv-p512|NVFP4 E5M3 + BF16 三项 + P + V，P Group 512 Dynamic Max|—|53.61|—|1|

在三个时长下，Native SageV3 默认配置的 DiT 耗时中位数最低。以 033 的 10 秒视频为例，Q Smooth 开启时，有 HMT 及无 HMT 分别耗时 6017.025 秒和 5915.498 秒。关闭 Q Smooth 后，两者分别为 5915.725 秒和 5901.273 秒。样本量不足以据此判断 HMT 对速度或白闪的普遍影响。

对比白闪时固定场景、帧数和 Q Smooth 状态，分别比较 `hmt-pv` 与 `pv`、`hmt-pv-no-q` 与 `pv-no-q`。检查车身面板和背景的连续帧，分开看移动边缘与持续区域。结果表只记录运行数据，没有对 59 条视频做统一画质排名。

## P Group 512 Dynamic Max

复现 033 红色公交车，seed 1101、TP=2、243 帧。配置好下方环境变量后可直接运行以下命令。

```bash
bash launch.sh pv-p512 033 243
```

输出为 `$H3_OUTPUT/1101/033/243/pv-p512/bench_033.mp4`。原有 `pv` 保持 P Group 16。两个配置都启用 Q Smooth、+P、全局 +V 和 BF16 三项，关闭 QK HMT。**只有 P 使用 512 列分组，Q、K、V 仍按 16 个元素量化。**

[融合内核](e5m3.py) 每次处理 32 个 query，保留四个 128 列 QK 分数块。每行先求窗口内有效 logits 的最大值 `gmax`，更新在线最大值 `new_max`。四个块共享动态上限 `exp(gmax - new_max)`，然后按原逆序做 P 量化、行和与 PV。这样每个有效 QK 块只计算一次，省去独立的最大值预计算和全局缓冲。使用 4 个 warp、`num_stages=1`，行和使用 `add.rn.bf16`，保留原 K64 舍入位置。尾部遮罩和乘加舍入针对本次 SM120 环境验证，切换编译器或序列长度时应复核。

|033 同配置对照|DiT 耗时（秒）|较慢 rank 推理耗时（秒）|
|---|---:|---:|
|双遍 Group 512 Dynamic Max|6963.884|7009.678|
|融合 Group 512 Dynamic Max|3216.760|3268.648|
|融合 Group 512 Fixed Max 1.0|3170.021|3221.916|

融合动态版相对双遍动态版推理加速 **2.14 倍**，最终视频 latent 逐元素相等，解码后的 MP4 像素有差异。固定版也每 512 列更新 softmax 最大值，只把 P 的量化上限固定为 1.0。它在这次测试中少用 47 秒，车身与背景出现更多可见亮斑。两条融合视频使用不同卡组，各跑一次。双遍和固定版仅作对照，不在 59 条复现计划中。

### Attention 数值对照

[逐次数据](p512-metrics.csv) 取同一用例首个去噪步 rank 0 的第 13、26、52 次调用，4 个头、前 4096 个 query、全部 68274 个 key。每次计算 `100 × ‖输出 − BF16 SDPA‖₂ / ‖BF16 SDPA‖₂`。P 零值比例统计反量化后为零的有效元素，排除 padding。统计用的参考内核与相应实跑内核在这些输入上的输出逐元素一致。下表先对 3 次调用和 Q Smooth 开关共 6 组等权取平均，再用未舍入的均值计算相对变化。

|P 量化上限|Relative L2|相对 Group 16 增幅|P 零值比例|比 Group 16 增加|
|---|---:|---:|---:|---:|
|Group 16 动态|9.45%|基准|59.38%|基准|
|Group 512 动态|10.94%|15.7%|89.18%|29.8 个百分点|
|Group 512 固定 1.0|16.70%|76.7%|96.19%|36.8 个百分点|

只取视频使用的 Q Smooth 开启条件，Group 16、Group 512 动态、Group 512 固定的 Relative L2 分别为 7.38%、8.94%、14.96%，P 零值比例分别为 59.32%、89.15%、96.13%。这些指标衡量采样 Attention 输出与权重稀疏程度，不能直接用作视频画质评分。

## 精度与量化

- BF16 三项是 BF16 Exp、BF16 Row Sum、BF16 模拟 K64 累加。每个 128 列 tile 按四路顺序求和，每 16 个 tile 合并。QK 和 PV 每 64 项将累加值舍入到 BF16，跨 tile 的输出合并保持 FP32。
- Native SageV3 用硬件 FP4 MMA。NVFP4 E5M3 用 Triton 模拟 E2M1 数据与 UE5M3 scale，默认每 16 个元素共享一个 scale，pv-p512 的 P 除外，反量化后做 BF16 MMA。两者在 P 缩放、Q 修正项加入位置和尾部处理上也有差别，不能将差异单独归因于 scale 格式。
- HMT 对 Q、K 做同一组带符号正交 Hadamard 变换。K 对每个 batch 和 head 沿有效 token 求每通道均值并减去。Q Smooth 对补齐后的 Q 每 128 个 token 求每通道均值，正式 Triton 路径在 QK 两段 K64 之后加入修正项。Disable Q Smooth 只关闭 Q 的中心化和修正。
- +P 使用量化再反量化的 P 同时计算分子和分母。普通分母用量化前的指数值。+V 沿有效 token 用 FP32 计算 V 的全序列每通道均值，中心化后量化，输出归一化后加回均值。V 的均值与 K 各自独立。
- [Triton 实现](e5m3.py) 与 [配置](presets.py) 仅用于本实验。HMT 复用 [已有实现](../sc-rtx6000/src/hadamard.py)。pv-p512 在序列长度超过 1000 时每批计算 7 个头。其余长序列需要避免 Q 修正项索引溢出时按 14 个头拆分。

## 复现

需要本地可用的 MiniMax H3 FL2AV 模型、支持 T2AV 的 LightX2V 运行环境、对应的 block-offload JSON 配置、原始 JSONL 提示词和预先生成的 50 步 AdaLN 缓存。输入由运行者提供，仓库不包含模型、提示词、缓存或视频。每条 JSONL 记录包含整数 id 和完整的 prompt 字符串。代码依赖 LightX2V 的 build_runner、run_text_encoder、run_vae_decoder 和 sageattn3_blackwell 接口。

实测环境为 Linux、Python 3.12、torch 2.14.0+cu130、Triton 3.8.0、transformers 4.57.6、diffusers 0.39.0、accelerate 1.16.0、peft 0.18.1。安装 FFmpeg 和 ffprobe。两个 Native 构建放在不同的 Python 目标目录，每条视频使用独立进程加载所需版本。

1. 原生基线来自 [SageAttention d1a57a5](https://github.com/thu-ml/SageAttention/tree/d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5/sageattention3_blackwell)，使用 CUTLASS `12e371ab1dbb8eed2f7878b212a2c347c63cc9cc`。构建时将 setup.py 的 C++ 标准改为 C++20，目标设为 SM120a，NVCC threads 为 2。通过 pip 的 --target 选项安装到 H3_NATIVE。
2. BF16 三项使用 [SageAttention 的 SM120 构建说明和检查器](https://github.com/changwangss/SageAttention/tree/d223e0dc9ef2b16fe5c7f2dddc11d05cc703ee4a/sageattention3_blackwell#sm120-grouped-bf16-preset)。该提交基于原始 CUDA 实验提交 `066c7a99`，只增加检查器和文档。将目标目录设为 H3_ACC。该预设显式传入精度参数并检查实际加载的扩展。
3. 在此目录下设置绝对路径。缓存目录下应已有 `minimax_h3/fl2av_50steps_shift_12.0_3.0/adaln_cache.safetensors`。缓存应来自同一模型和相同的步数、shift 参数。基础配置保留文本编码器及 VAE CPU offload，DiT 关闭 CPU offload。

```bash
export CUDA_VISIBLE_DEVICES=0,1
export H3_LIGHT=/path/to/lightx2v-checkout
export H3_BASE=/path/to/minimax_h3_block_offload.json
export H3_CACHE=/path/to/adaln-cache
export H3_MODEL=/path/to/model
export H3_PROMPTS=/path/to/cases.jsonl
export H3_OUTPUT=/path/to/results
export SAGE_REPO=/path/to/SageAttention
export H3_NATIVE=/path/to/native-runtime
export H3_ACC=/path/to/bf16-runtime

python test_plan.py
python run.py
PYTHONPATH="$H3_NATIVE" python check_precision.py
python run.py --backend pv --case 033 --frames 243 --base "$H3_BASE" --prompts "$H3_PROMPTS" --cache "$H3_CACHE"
bash launch.sh pv 033 243
bash launch.sh pv-p512 033 243
bash launch.sh all
python verify.py "$H3_OUTPUT" > replay.csv
```

不带 --run 的 Python 命令只检查计划或打印配置。launch.sh 用两张卡逐条运行，跳过带 complete 标记的已完成视频。中断后先检查并移走未完成的输出目录，再重新运行对应行。输出按 `1101/033/243/pv/bench_033.mp4` 组织，另有各 rank 参数、运行日志和 latent 文件。原实验分多组卡调度，单组按顺序复现无需原调度器。

[runs.csv](runs.csv) 的 dit_s 取 DiT 日志，max_rank_s 取两张卡中较长的推理调用耗时，max_rank_peak_gib 为两张卡中较大的 PyTorch 峰值分配量。mp4_sha256 用于标识归档文件。不同运行的哈希可能不同。[verify.py](verify.py) 检查两个 rank 的参数、每 rank 2600 次调用、帧数、尺寸、帧率和音轨。原有 58 条存档和新增的动态版均已检查配置和媒体信息。新增路径在 5 份真实 QKV 上与归档融合内核和双遍参考实现逐元素相等。整理后未重新生成全部视频。
