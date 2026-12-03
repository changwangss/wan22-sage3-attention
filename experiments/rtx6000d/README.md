# Wan2.2 T2V 的 SAGE3 Self-Attention 实验报告 · RTX 6000D

[English report](README.en.md) · [SageAttention3 入门图解](../../guides/sageattention3/README.md)

用 Wan2.2 A14B、四卡 Ulysses 和 seed 42 比较三种 Sage3 self-attention 实现，另保留 BF16 cuDNN 作为参照。这里把 **NVFP4+** 用作 **E2M1 数据 + UE5M3 scale** 的实验简称。两个 Triton 版本都通过 QDQ 模拟低精度，矩阵乘法使用 BF16 Tensor Core。 [Intel NVFP4+ 规格示例](https://huggingface.co/intel-ai/Qwen3.5-397B-A17B-NVFP4-E5M3-AutoRound)

## NVFP4 与 NVFP4+ 实现对比

| 对比项 | 原生 SAGE3 NVFP4 | Triton SAGE3 NVFP4+ · Block 16 | Triton SAGE3 NVFP4+ · Block 32 |
|---|---|---|---|
| Q/K/P/V 数据格式 | E2M1 | E2M1 | E2M1 |
| Block scale | UE4M3，最大有限值 448 | UE5M3，最大有限值 114688 | UE5M3，最大有限值 114688 |
| 每个 scale 覆盖的值 | 16 | 16 | 32 |
| 整张量 FP32 global scale | 无 | 无 | 无 |
| P 的外层反量化系数 | 固定 `1 / (448 × 6)` | 固定 `1 / (114688 × 6)` | 固定 `1 / (114688 × 6)` |
| HMT（Hadamard 矩阵变换） | 无 | 无 | 无 |
| Q/K smoothing | K 按 head 沿序列中心化，Q 每 128 个 token 中心化，logits 加回 Q 均值补偿 | 同原生 | 同 Block 16 |
| V smoothing | 无，V 转置后沿序列分组 | 同原生 | 同 Block 16 |
| Q/K/V 何时量化 | 主 kernel 前，每组实时算 `absmax / 6`，存 packed FP4 和 scale | 同样逐组算 scale，反量化存 BF16 | 同 Block 16，分组大小为 32 |
| P 何时量化 | Online softmax 内实时更新行最大值，逐 KV tile 做两级缩放并编码 FP4 | 同样逐 tile 更新，P 量化后在 tile 内反量化 | 同 Block 16，P 分组大小为 32 |
| $QK^\top$ 和 $PV$ | SM120 原生 FP4 MMA | BF16 MMA，FP32 累加 | 同 Block 16 |

标准 NVFP4 recipe 的整张量 FP32 global scale 是 `tensor_absmax / (448 × 6)`。上表的「无」指本次 attention 实现没有这个额外的张量级系数。P 的固定外层系数、在线更新的行最大值和每组 scale 分别处理不同的尺度。HMT 一栏记录本次三条实现，NVIDIA Transformer Engine 的训练 recipe 可另配随机 Hadamard 变换。 [NVIDIA NVFP4 文档](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html) · [SageAttention3 论文](https://arxiv.org/abs/2505.11594) · [Block 16 源码](../../src/sage3_e5m3.py) · [Block 32 分支](https://github.com/changwangss/vllm-omni/tree/triton-sage3-e5m3-block32)

## 视频对照

已归档预览从左到右为 **BF16 cuDNN · 原生 SAGE3 NVFP4 · Triton SAGE3 NVFP4+ Block 16**。每列顶部标有组别。下方是三路同步循环预览，点击可以打开完整 MP4。

[![拳击猫三路动态对照。从左到右为 BF16、SAGE3 UE4M3、Triton SAGE3 UE5M3。](media/three-way-preview.gif)](media/three-way.mp4)

[三路同步 MP4](media/three-way.mp4) · [第 1、41、81 帧截图](media/frames-three-way.jpg) · [BF16 原片](media/bf16.mp4) · [SAGE3 UE4M3 原片](media/sage3.mp4) · [Triton UE5M3 原片](media/boxing-cats-sage3-e5m3-tuned-seed-42-B.mp4)

比较时先看两只猫靠近、交手后分开的过程，再看遮挡前后的角色一致性、红蓝拳套和毛发是否闪烁。GIF 用于预览动作。检查毛发、颜色和纹理时请打开完整 MP4。

Block 32 复用同一 prompt 和采样配置，在 GPU 4–7 推进到 12/40 步后，diffusion worker 退出，runner 报告 `Executor shut down`。本次没有得到完整视频或生成指标。Block 32 已在 head dimension 64 和 128、Q 长度 129、KV 长度 193 的小张量上通过 GPU 运行检查。

## 生成结果

| 指标 | BF16 基线 | 原生 SAGE3 NVFP4（UE4M3） | NVFP4+ Block 16 | NVFP4+ Block 32 |
|---|---:|---:|---:|---:|
| Self-attention | BF16 cuDNN | E2M1 / UE4M3 | E2M1 / UE5M3 | E2M1 / UE5M3 |
| Self-attention 矩阵乘法 | BF16 | SM120 原生 FP4 | BF16 Tensor Core，FP32 累加 | BF16 Tensor Core，FP32 累加 |
| Cross-attention | BF16 cuDNN | BF16 cuDNN | BF16 cuDNN | BF16 cuDNN |
| 单次生成耗时 | 1014.17 s | 705.64 s | 1059.37 s | 待归档 |
| 相对 BF16 耗时变化 | 基准 | −30.4% | +4.5% | 待归档 |
| 日志报告的 worker 峰值保留显存 | 79.71 GiB | 79.71 GiB | 79.71 GiB | 待归档 |

生成耗时来自 runner 的 `Total generation time`，计时范围为模型初始化之后的视频生成流程。每个条件运行一次。峰值显存是 worker 日志的 CUDA allocator 保留量。原生 SAGE3 与 Triton 的 scale 格式和矩阵乘法精度均有差异。两个 Triton 版本使用相同的量化公式和乘法精度，可以单独对比每个 scale 覆盖多少值。 [Triton 量化验证和 kernel 耗时](e5m3.md)

## 实验环境和固定配置

| 项目 | 设置 |
|---|---|
| Checkpoint | `Wan-AI/Wan2.2-T2V-A14B-Diffusers`，各组共用同一份本地文件 |
| 采样 | 1280×720，81 帧，16 fps，40 步，seed 42 |
| Scheduler | `flow_shift=5.0`，`boundary_ratio=0.875` |
| CFG | 高噪声 expert 4.0，低噪声 expert 3.0 |
| 并行 | 4 × RTX 6000D，Ulysses 4，TP 1，ring 1 |
| VAE | Omni 默认 BF16，tiling 和 slicing 均关闭 |
| 执行 | Eager，关闭 Cache-DiT，关闭 CPU offload |
| 软件 | vLLM-Omni `43bb649b6`，vLLM 0.34.0，PyTorch 2.14.0+cu130，cuDNN 9.25.1，SageAttention3 `d1a57a5` |

这套基线采用 vLLM-Omni 的 Wan 默认采样 shift 和 VAE 配置。正负 prompt 与官方拳击猫示例对齐。各组以同一 seed 生成初始噪声。 [Wan model card](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) · [Omni 源码版本](https://github.com/vllm-project/vllm-omni/tree/43bb649b6b1f51e10118d15d9cdfe21375efe095)

## VBench T2V 前五个样本

沿用原实验的 720p、81 帧、40 步和 seed 42，按同一组 prompt 查看三种 self-attention。BF16 使用 GPU 0–3，原生 SAGE3 使用 GPU 4–7，Triton UE5M3 使用 GPU 0–3。此处记录视频生成，VBench 评分未运行。

| 编号 | Prompt | BF16 | 原生 SAGE3 | Triton UE5M3 Block 16 |
|---|---|---|---|---|
| 0000 | a person swimming in ocean | [视频](media/vbench/bf16/0000.mp4) | [视频](media/vbench/sage3/0000.mp4) | 待归档 |
| 0001 | a person giving a presentation to a room full of colleagues | [视频](media/vbench/bf16/0001.mp4) | [视频](media/vbench/sage3/0001.mp4) | 待归档 |
| 0002 | a person washing the dishes | [视频](media/vbench/bf16/0002.mp4) | [视频](media/vbench/sage3/0002.mp4) | 待归档 |
| 0003 | a person eating a burger | [视频](media/vbench/bf16/0003.mp4) | [视频](media/vbench/sage3/0003.mp4) | 待归档 |
| 0004 | a person walking in the snowstorm | [视频](media/vbench/bf16/0004.mp4) | [视频](media/vbench/sage3/0004.mp4) | 待归档 |

[样本记录、生成耗时与视频校验值](data/vbench-0000-0004.json)

[复现命令与原始指标摘录](reproduce.md)

[拳击猫生成指标 CSV](data/boxing-cats.csv) · [Attention kernel 耗时 CSV](data/attention-kernel.csv)
