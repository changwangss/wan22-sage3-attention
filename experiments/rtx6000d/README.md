# Wan2.2 T2V 的 SAGE3 Self-Attention 实验报告 · RTX 6000D

用同一套四卡配置和 seed 42 生成拳击猫视频，对比 BF16 cuDNN、原生 SAGE3 NVFP4（UE4M3）和 Triton SAGE3（E2M1 / UE5M3）三种 self-attention 路径。**原生 SAGE3 比 BF16 缩短 30.4% 的生成时间，Triton UE5M3 比 BF16 多耗时 4.5%。** 三组视频都呈现两只猫靠近、交手、分开的过程，服装细节、面部花纹和出拳时机有所变化。画质观察限于这一个 prompt 和 seed。

## 视频对照

从左到右依次为 **BF16 cuDNN · 原生 SAGE3 NVFP4（UE4M3） · Triton SAGE3（UE5M3）**。下方是三路同步循环预览，点击可以打开完整 MP4。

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

## 现场讲解顺序

1. 播放三路同步视频，按从左到右的顺序介绍三组，留意交手时机和遮挡前后的角色一致性。
2. 说明三组共用 checkpoint、初始噪声、采样、并行和 VAE 配置，变化集中在 self-attention。
3. 展示生成耗时和峰值保留显存，指出原生 SAGE3 使用 FP4 矩阵乘法，Triton UE5M3 使用 BF16 Tensor Core。
4. 回到首中末帧，指出服装和动作的变化，并把画质观察限定在这组拳击猫样本。

[复现命令与原始指标摘录](reproduce.md)

[拳击猫生成指标 CSV](data/boxing-cats.csv) · [Attention kernel 耗时 CSV](data/attention-kernel.csv)
