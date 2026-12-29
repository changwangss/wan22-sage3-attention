# Wan2.2 T2V 的 SAGE3 Self-Attention 实验

对比 BF16 cuDNN、原生 SAGE3 NVFP4（UE4M3）和 Triton SAGE3 NVFP4+（UE5M3 Block 16、32）的 self-attention。

[SageAttention3 入门图解](guides/sageattention3/README.md)

| 实验平台 | 报告 |
|---|---|
| RTX 6000D | [四路视频、生成耗时、环境和 VBench 样本](experiments/rtx6000d/README.md) · [English](experiments/rtx6000d/README.en.md) |
| RTX PRO 6000 Blackwell | [EXI recipe 源码和逐步复现](experiments/sc-rtx6000/README.md) |
| RTX PRO 5000 72GB Blackwell | [MiniMax H3 · TP=2 · 59 条有声视频与 P Group 512 Dynamic Max](experiments/minimax-h3/README.md) |

## 实验路线

主问题是 **UE5M3 的量化分组从 16 改成 32 后，生成画质和耗时如何变化**。最直接的对照是两个 Triton 版本。原生 Sage3 和 BF16 提供另外两条参照。

| 对照 | 变化 | 能回答的问题 |
|---|---|---|
| BF16 cuDNN ↔ 原生 SAGE3 NVFP4 | 更换 self-attention backend | 原生 Sage3 的端到端速度和画面差异 |
| 原生 SAGE3 ↔ Triton NVFP4+ Block 16 | 维持 16 值分组，scale 格式和矩阵乘法精度随实现变化 | 两条实现的总体差异 |
| Triton NVFP4+ Block 16 ↔ Block 32 | 只改 Q/K/P/V 的量化分组，沿用 UE5M3 QDQ、平滑与 BF16 MMA | 分组大小对画面、数值误差和耗时的影响 |

各组使用同一本地 Wan2.2 checkpoint、prompt、seed、采样、Omni 默认 BF16 VAE 和 BF16 cuDNN cross-attention。拳击猫沿用四卡 Ulysses 4、TP 1 和 ring 1。比较耗时尽量使用同一组物理 GPU，记录实际 GPU 编号和运行次序。

1. **Block 32 拳击猫已完成。** seed 42 原片已验证为 1280×720、81 帧、16 fps。报告收录 Block 16 ↔ 32 同步视频、三种 Sage3 的对照和生成指标。
2. **再做小样本比较。** 对齐 VBench T2V 的 0000–0004，沿用同一份 prompt 清单。收齐视频后记录动作连贯性、角色一致性和纹理变化。本轮只对比这五个生成样本，暂不安排 VBench 正式评分。
3. **按需做归因。** 对同一批 Q/K/V 分别跑 Block 16 和 Block 32，记录相对 L2 误差和 kernel 耗时。如果要汇报稳定的速度差异，使用同一组卡重复运行，记录次数和波动。单次数据保留在结果表中。

[固定配置和当前进度](experiments/rtx6000d/README.md) · [复现命令](experiments/rtx6000d/reproduce.md)

## 数据如何归档

| 位置 | 内容 |
|---|---|
| `experiments/<平台>/README.md`、`README.en.md` | 中英文结论、实现对照、实验环境和视频入口 |
| `experiments/<平台>/reproduce.md` | 软件版本、代码提交、环境变量和生成命令 |
| `experiments/<平台>/data/` | 分开记录端到端生成指标、kernel 耗时和视频元数据，使用 CSV 或 JSON |
| `experiments/<平台>/media/` | 单组原片、同步 MP4、GIF 和首中末帧。VBench 按实现和样本编号放到 `media/vbench/<variant>/0000.mp4` |
| `guides/`、`src/` | 原理图解和可复用的实验 kernel 与 launcher |

新结果以平台、样本编号或名称、seed 和实现标识对应起来。新运行记录 kernel 提交、GPU 编号、运行状态、输出格式和测量值。VBench JSON 保留原 prompt、视频哈希和生成记录。暂停的运行只写状态和进度，完整指标留空，等对应视频通过校验后归档。模型权重和完整运行日志留在实验工作目录。

## 结果如何展示

- **实现表回答区别。** 横向列出原生 NVFP4、NVFP4+ Block 16 和 Block 32。纵向固定比较 block size、scale 格式、整张量 global scale、P 外层系数、HMT、Q/K/V smoothing 和两次 MMA 的精度。
- **同步视频展示画面。** 主报告用四宫格同步展示 BF16 和三种 Sage3 实现，另给 Block 16 ↔ Block 32 的两路直对比。每组打标签，首、中、末三帧按同一帧号横排。GIF 用来预览动作，MP4 用来查看毛发、服装纹理和遮挡前后的角色一致性。
- **数值表展示性能。** 端到端耗时和显存放主表，kernel 耗时和数值误差放详细数据。VBench 样本按编号逐行链接。单个 prompt 和 seed 的观察描述这段视频，跨样本结论留给成对样本集。
