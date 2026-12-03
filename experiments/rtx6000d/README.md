# Wan2.2 T2V 的 SAGE3 Self-Attention 实验报告 · RTX 6000D

用同一套四卡配置和 seed 42 生成拳击猫视频，对比 BF16 cuDNN、原生 SAGE3 NVFP4（UE4M3）和 Triton SAGE3（E2M1 / UE5M3）三种 self-attention 路径。**原生 SAGE3 比 BF16 缩短 30.4% 的生成时间，Triton UE5M3 比 BF16 多耗时 4.5%。** 三组视频都呈现两只猫靠近、交手、分开的过程，服装细节、面部花纹和出拳时机有所变化。画质观察限于这一个 prompt 和 seed。

## 原生 SAGE3 如何计算 Attention

vLLM-Omni 按角色选择 attention backend，把 Wan 的 self-attention 交给外部 `sageattn3` 的 Blackwell kernel。这里量化的是运行时 attention 张量。计算顺序是 $QK^\top$、online softmax、$PV$，其中 $P$ 指 tile 内尚未除以完整 softmax 分母的指数值。

1. **Q/K 平滑。** 每个 head 的 K 沿序列减去均值。对同一个 query，这在所有 key logits 上引入同一个偏移，softmax 对这个偏移不敏感。Q 则按连续 128 个 query token 减去块均值。主 kernel 在量化后的 $QK^\top$ 上加回 Q 均值与中心化 K 的乘积，再应用 $1/\sqrt{d}$。
2. **Q/K/V 动态 NVFP4 量化。** 每次 attention 调用，在主 kernel 前以 16 个值为一组，计算 `absmax / 6` 并舍入成 E4M3 block scale，将数据编码为 E2M1。Q、K 沿 head dimension 分组，V 转置后沿序列分组，以匹配 $PV$ 的归约轴。这条 Q/K/V 路径只需要分块 scale。
3. **P 两级缩放与 FP4 矩阵乘法。** $QK^\top$ 和 $PV$ 都走 Blackwell 原生 FP4 Tensor Core。每算出一个 KV tile 的 logits，online softmax 就更新每个 query 行的运行最大值，并生成相对这个最大值的指数 $P$。实现把 $P$ 的量化范围放大 $448\times6$，再沿 KV 方向每 16 个值计算 E4M3 scale，用 $1/(448\times6)$ 恢复外层尺度。这样能让小的 P block scale 更充分使用 E4M3 的表示范围。量化后的 tile 当场参与 $PV$，完整的 $P$ 矩阵无需写入显存。

标准的整张量 NVFP4 也可以用两层 scale，其外层反量化系数是 `tensor_absmax / (448 * 6)`。上面这条 Sage3 路径的 Q/K/V 使用局部 absmax，P 的动态幅度来自 online softmax 的行最大值和当前 tile 内的分块最大值。 [SageAttention3 论文 §3](https://arxiv.org/abs/2505.11594) · [NVIDIA NVFP4 scaling](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html) · [原生实现](https://github.com/thu-ml/SageAttention/tree/d1a57a5/sageattention3_blackwell)

## Triton SAGE3（E2M1 / UE5M3）如何实现

实验 launcher 替换 Omni 调用的 Sage3 入口，保留 Q/K 平滑和均值修正。UE5M3 用作无符号 block scale，有限最大值为 `114688`。Q/K/V 和 P 仍使用 E2M1 量化值。

| 阶段 | Triton 实现 |
|---|---|
| Q/K/V | 每 16 个值动态计算 `UE5M3_round(absmax / 6)`，做 E2M1 量化和反量化，以 BF16 保存 QDQ 结果。 |
| $QK^\top$ | 用 BF16 Tensor Core 做乘法、FP32 累加，并加回 Q 均值修正项。 |
| P | 在 online softmax 内，取每一行当前 KV tile 中每 16 个指数值的最大值 $a$。数据用 `E2M1_round(P * 6 / a)`，恢复时乘 `UE5M3_round(a * 114688) / (114688 * 6)`。外层系数 `1 / (114688 * 6)` 固定，行最大值和 block scale 实时更新。 |
| $PV$ | 将反量化后的 P 转为 BF16，与 QDQ 后的 V 做 BF16 Tensor Core 乘法、FP32 累加。输出使用量化前的 online softmax 分母归一化。 |

这组视频和耗时比较的是两条完整实现，原生路径使用 **E2M1 / UE4M3 + FP4 MMA**，实验路径使用 **E2M1 / UE5M3 QDQ + BF16 MMA**。 [Triton kernel 源码](../../src/sage3_e5m3.py) · [量化验证与 kernel 耗时](e5m3.md)

## 视频对照

从左到右依次为 **BF16 cuDNN · 原生 SAGE3 NVFP4（UE4M3） · Triton SAGE3（UE5M3）**。每列顶部标有组别。下方是三路同步循环预览，点击可以打开完整 MP4。

[![拳击猫三路动态对照。从左到右为 BF16、SAGE3 UE4M3、Triton SAGE3 UE5M3。](media/three-way-preview.gif)](media/three-way.mp4)

[三路同步 MP4](media/three-way.mp4) · [第 1、41、81 帧截图](media/frames-three-way.jpg) · [BF16 原片](media/bf16.mp4) · [SAGE3 UE4M3 原片](media/sage3.mp4) · [Triton UE5M3 原片](media/boxing-cats-sage3-e5m3-tuned-seed-42-B.mp4)

比较时先看两只猫靠近、交手后分开的过程，再看遮挡前后的角色一致性、红蓝拳套和毛发是否闪烁。GIF 用于预览动作。检查毛发、颜色和纹理时请打开完整 MP4。

## 生成结果

| 指标 | BF16 基线 | 原生 SAGE3 NVFP4（UE4M3） | Triton SAGE3（UE5M3） |
|---|---:|---:|---:|
| Self-attention | BF16 cuDNN | E2M1 / UE4M3 | E2M1 / UE5M3 |
| Self-attention 矩阵乘法 | BF16 | SM120 原生 FP4 | BF16 Tensor Core，FP32 累加 |
| Cross-attention | BF16 cuDNN | BF16 cuDNN | BF16 cuDNN |
| 单次生成耗时 | 1014.17 s | 705.64 s | 1059.37 s |
| 相对 BF16 耗时变化 | 基准 | −30.4% | +4.5% |
| 日志报告的 worker 峰值保留显存 | 79.71 GiB | 79.71 GiB | 79.71 GiB |

生成耗时来自 runner 的 `Total generation time`，计时范围为模型初始化之后的视频生成流程。每个条件运行一次。峰值显存是 worker 日志的 CUDA allocator 保留量。两种 SAGE3 路径的 scale 格式和矩阵乘法实现均有差异，表中耗时比较的是完整的 self-attention 实现。 [Triton 量化验证和 kernel 耗时](e5m3.md)

## 实验环境和固定配置

| 项目 | 设置 |
|---|---|
| Checkpoint | `Wan-AI/Wan2.2-T2V-A14B-Diffusers`，三组共用同一份本地文件 |
| 采样 | 1280×720，81 帧，16 fps，40 步，seed 42 |
| Scheduler | `flow_shift=5.0`，`boundary_ratio=0.875` |
| CFG | 高噪声 expert 4.0，低噪声 expert 3.0 |
| 并行 | 4 × RTX 6000D，Ulysses 4，TP 1，ring 1 |
| VAE | Omni 默认 BF16，tiling 和 slicing 均关闭 |
| 执行 | Eager，关闭 Cache-DiT，关闭 CPU offload |
| 软件 | vLLM-Omni `43bb649b6`，vLLM 0.34.0，PyTorch 2.14.0+cu130，cuDNN 9.25.1，SageAttention3 `d1a57a5` |

这套基线采用 vLLM-Omni 的 Wan 默认采样 shift 和 VAE 配置。正负 prompt 与官方拳击猫示例对齐。三组以同一 seed 生成初始噪声。 [Wan model card](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) · [Omni 源码版本](https://github.com/vllm-project/vllm-omni/tree/43bb649b6b1f51e10118d15d9cdfe21375efe095)

## VBench T2V 前五个样本

沿用原实验的 720p、81 帧、40 步和 seed 42，按同一组 prompt 查看三种 self-attention。BF16 使用 GPU 0–3，原生 SAGE3 使用 GPU 4–7，Triton UE5M3 使用 GPU 0–3。此处记录视频生成，VBench 评分未运行。

| 编号 | Prompt | BF16 | 原生 SAGE3 | Triton UE5M3 |
|---|---|---|---|---|
| 0000 | a person swimming in ocean | [视频](media/vbench/bf16/0000.mp4) | [视频](media/vbench/sage3/0000.mp4) | 待归档 |
| 0001 | a person giving a presentation to a room full of colleagues | [视频](media/vbench/bf16/0001.mp4) | [视频](media/vbench/sage3/0001.mp4) | 待归档 |
| 0002 | a person washing the dishes | [视频](media/vbench/bf16/0002.mp4) | [视频](media/vbench/sage3/0002.mp4) | 待归档 |
| 0003 | a person eating a burger | [视频](media/vbench/bf16/0003.mp4) | [视频](media/vbench/sage3/0003.mp4) | 待归档 |
| 0004 | a person walking in the snowstorm | [视频](media/vbench/bf16/0004.mp4) | [视频](media/vbench/sage3/0004.mp4) | 待归档 |

[样本记录、生成耗时与视频校验值](data/vbench-0000-0004.json)

[复现命令与原始指标摘录](reproduce.md)

[拳击猫生成指标 CSV](data/boxing-cats.csv) · [Attention kernel 耗时 CSV](data/attention-kernel.csv)
