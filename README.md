# Wan2.2 T2V 的 SAGE3 Self-Attention 基线

在 Wan2.2 A14B 文生视频中，只将 self-attention 从 BF16 cuDNN 切到 SAGE3 NVFP4。本次拳击猫配对样本的**生成耗时从 16 分 54 秒降到 11 分 46 秒，缩短 30.4%**。抽看的三个对应帧保留了相近的构图和动作阶段，能看出服装、面部花纹和出拳姿势的变化。是否存在稳定的画质差异，还需要跨场景和 seed 验证。

## Triton UE5M3 实验

同一套四卡配置和 seed 42 下，Triton UE5M3 单次生成耗时 **1059.37 秒**，BF16 为 **1014.17 秒**，原生 Sage3 UE4M3 为 **705.64 秒**。Triton 路径对 Q、K、P、V 使用 E2M1 / UE5M3 量化，矩阵乘法使用 BF16 Tensor Core。视频可用于观察这一组样本的构图、角色和动作差异。

[BF16 与 UE5M3 同步视频](media/boxing-cats-bf16-vs-sage3-e5m3-seed-42.mp4) · [UE4M3 与 UE5M3 同步视频](media/boxing-cats-sage3-e4m3-vs-e5m3-seed-42.mp4) · [结果与正确性验证](e5m3.md)

## 基线视频对照

**左：BF16 cuDNN · 右：SAGE3 self-only。** 下图从上到下是第 1、41、81 帧。点击图片观看同步视频。

[![拳击猫首、中、末帧对照。左侧 BF16，右侧 SAGE3。](media/frames.jpg)](media/side-by-side.mp4)

[同步视频](media/side-by-side.mp4) · [BF16 原片](media/bf16.mp4) · [SAGE3 原片](media/sage3.mp4)

比较时先看两只猫靠近、交手后分开的过程，再看遮挡前后的角色一致性、红蓝拳套和毛发是否闪烁。抽帧适合定位差异，动作连贯性应在同步视频里判断。

## 生成结果

| 指标 | BF16 基线 | SAGE3 self-only |
|---|---:|---:|
| Self-attention | BF16 cuDNN | SAGE3 NVFP4 |
| Cross-attention | BF16 cuDNN | BF16 cuDNN |
| 单次生成耗时 | 1014.17 s | 705.64 s |
| 日志报告的 worker 峰值保留显存 | 79.71 GiB | 79.71 GiB |

生成阶段耗时来自 runner 的 `Total generation time`，不含模型初始化和左右视频合成。本次在同一批四张 RTX 6000D 上串行各运行一次，实测减少 308.53 秒，对应 1.44× 生成速度。峰值是 worker 日志的 CUDA allocator 保留量。

## 固定实验配置

| 项目 | 设置 |
|---|---|
| Checkpoint | `Wan-AI/Wan2.2-T2V-A14B-Diffusers`，两组共用同一份本地文件 |
| 采样 | 1280×720，81 帧，16 fps，40 步，seed 42 |
| Scheduler | `flow_shift=5.0`，`boundary_ratio=0.875` |
| CFG | 高噪声 expert 4.0，低噪声 expert 3.0 |
| 并行 | 4 × RTX 6000D，Ulysses 4，TP 1，ring 1 |
| VAE | Omni 默认 BF16，tiling 和 slicing 均关闭 |
| 执行 | Eager，关闭 Cache-DiT，关闭 CPU offload |
| 软件 | vLLM-Omni `43bb649b6`，vLLM 0.34.0，PyTorch 2.14.0+cu130，cuDNN 9.25.1，SageAttention3 `d1a57a5` |

这套基线采用 vLLM-Omni 的 Wan 默认采样 shift 和 VAE 配置。正负 prompt 与官方拳击猫示例对齐。两组以同一 seed 生成初始噪声。 [Wan model card](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) · [Omni 源码版本](https://github.com/vllm-project/vllm-omni/tree/43bb649b6b1f51e10118d15d9cdfe21375efe095)

## 现场讲解顺序

1. 播放同步视频，说明左侧是同一运行环境下的 BF16 基线。
2. 指出本轮唯一实验变量是 self-attention backend，说明两组都使用同一个 T2V checkpoint。
3. 展示耗时与峰值显存，说明本次测试的收益主要体现在生成时间。
4. 回到视频看动作与角色一致性。下一轮累计多个场景和 seed，再对画质做成对盲评。

[复现命令与原始指标摘录](reproduce.md)
