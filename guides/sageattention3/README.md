# 一步一步读懂 SageAttention3

读完这份图解，你应该能顺着一个 query token，找出两次矩阵乘法、四处 FP4 量化，以及两种 scale 各在哪里计算。 [RTX 6000D 中英文实验报告](../../experiments/rtx6000d/README.md)

## 1. 先看一个 query 怎么选信息

把 Q 想成「我在找什么」，K 是「这条信息的索引」，V 是「这条信息的内容」。对每个 query，先跟每个 key 打分，再把分数变成权重 P，最后用 P 加权混合 V。

```mermaid
flowchart LR
    Q["Q 想找什么"] --> S["QKᵀ / √d<br/>为每个 key 打分"]
    K["K 信息索引"] --> S
    S --> P["Softmax<br/>将分数变成权重 P"]
    P --> O["PV<br/>把内容按权重相加"]
    V["V 信息内容"] --> O
```

例如一行的注意力权重是 `[0.75, 0.25]`，两条 V 的某个分量是 `[8, 4]`，输出就是 `0.75 × 8 + 0.25 × 4 = 7`。Sage3 加速的是图中两次乘法，并且要控制量化带来的分数和权重误差。

## 2. 为什么 16 个值要共用一个 scale

E2M1 只有一个符号位、两个指数位和一个尾数位。它能表示的非负大小是 `0, 0.5, 1, 1.5, 2, 3, 4, 6`。一个 block 可以先找最大绝对值，再除以 6，得到这个 block 的缩放步幅。实际实现会先把 scale 舍入到指定的 FP8 格式。

拿一小组数字 `[-12, -6, 2, 0]` 演示。最大绝对值是 12，scale 是 2。除以 2 得到 `[-6, -3, 1, 0]`，这些值都能精确编码成 E2M1。恢复时乘回 2。如果其中有一个 `5`，除以 2 后是 `2.5`，它位于两个可表示值之间，需要舍入。把两组 16 个值合成一组 32 个值时，两组共用一个最大值，较小的值可能因此被舍入成更粗的近似。这个例子说明了 block 32 与 block 16 值得单独比较的原因。

```mermaid
flowchart LR
    A["一组 Q/K/V<br/>16 或 32 个值"] --> B["找最大绝对值<br/>除以 6"]
    B --> C["把 scale 舍入成<br/>UE4M3 或 UE5M3"]
    A --> D["除以共享 scale<br/>舍入成 E2M1"]
    C --> D
    D --> E["E2M1 × scale<br/>恢复近似数值"]
    C --> E
```

## 3. 原生 Sage3 为什么先处理 Q、K

在同一行 logits 上统一加或减一个常数，softmax 得到的权重相同。因为指数分子和分母会乘上同一个因子。

- **K 平滑。** 每个 head 沿时间或序列维度做均值，令 `K′ = K − mean(K)`。对固定的 query，减去的分数 `Q · mean(K)` 对每个 key 都相同，所以 softmax 会消掉这个偏移。
- **Q 平滑。** 每 128 个 query token 求一个均值 `μQ`，令 `Q′ = Q − μQ`。时刻记着要补回 `μQ · K′ᵀ`，因为 K′ 的每个 token 都不同，补偿也各不相同。
- **V。** 转置用于分组和 $PV$ 的布局。V 的值没有做中心化，也没有做 Hadamard 变换。

平滑减少某些共同偏移对低比特表示的影响。主 kernel 用 FP4 做 `Q′ · K′ᵀ`，然后加上均值补偿并乘 `1 / √d`。这里的 **128 是 Q 平滑的 token 数**，和 16 或 32 个值的量化 block 是两个参数。 [SageAttention3 论文](https://arxiv.org/abs/2505.11594) · [原生 QKV 预处理](https://github.com/thu-ml/SageAttention/blob/d1a57a5/sageattention3_blackwell/sageattn3/api.py)

## 4. P 从哪里来，为什么要多缩放一次

一次把所有 Q 和 K 的组合写成大矩阵，显存开销很大。Online softmax 在 kernel 里逐个处理 KV tile。每个 query 行跟踪目前的最大 logit `m`、指数和以及已累加的输出。当新 tile 把最大值推高时，先把旧分母和旧输出按 `exp(m_old − m_new)` 缩小，再把新 tile 的贡献加进来。遍历结束，只用最终的分母除一次。

```mermaid
flowchart TD
    A["拿到一个 KV tile 的 logits"] --> B["更新该 query 行的最大值 m"]
    B --> C["算当前 tile 的 exp(logit − m)"]
    C --> D["累加未量化的 softmax 分母"]
    C --> E["动态算 P block scale，再舍入为 E2M1"]
    E --> F["用量化后的 P 乘 V"]
    B --> F
    F --> G["最后用累计分母归一化输出"]
    D --> G
```

此时 P 中间值在 0 到 1 之间，很多值会远小于 1。如果直接把 `block_max / 6` 存成 E4M3，scale 可能落进很小的数值区间，舍入误差会更大。原生 Sage3 先把相对于运行最大 logit 的指数值放大 `448 × 6`，再做 E2M1 分组量化，乘 V 时把这个放大倍数折回去。这样可以让这些小 scale 更充分使用 E4M3 的范围。P 在 tile 内产生，也在 tile 内量化并参与乘法。 [SageAttention3 论文 §3.2](https://arxiv.org/abs/2505.11594) · [原生 online softmax](https://github.com/thu-ml/SageAttention/blob/d1a57a5/sageattention3_blackwell/sageattn3/blackwell/softmax_fused.h)

## 5. 两种容易混叫的 scale

| 名称 | 问的是哪一层？ |
|---|---|
| 整张量 FP32 global scale | NVIDIA 标准 NVFP4 recipe 先取整个张量的绝对值最大值，反量化系数是 `tensor_absmax / (448 × 6)`。 |
| Q/K/V block scale | 本实验的原生 Sage3 和两种 Triton 路径都逐组从当前张量取最大值。这里没有单独的整张量 FP32 scale。 |
| P 外层系数 | 原生实现的 `1 / (448 × 6)` 或 Triton 的 `1 / (114688 × 6)`。它配合 online softmax，在使用相对运行最大值的指数表示时是固定常数。每行运行最大值和每组 scale 仍实时计算。 |

[NVIDIA Transformer Engine 的 NVFP4 scaling](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)

## 6. Triton UE5M3 改在哪里

UE5M3 是无符号的 scale 格式，最大有限值是 `114688`。Q、K、P、V 仍舍入到 E2M1。它们随后反量化成 BF16，再送进 BF16 Tensor Core，两次乘法都用 FP32 累加。这种「先量化，再反量化」叫 QDQ。

设当前 P block 最大值为 `a`。代码把 `P × 6 / a` 舍入到 E2M1，再乘以 `UE5M3_round(a × 114688) / (114688 × 6)`。E2M1 的舍入使用舍入前的 `a`，还原使用舍入后的 UE5M3 scale。block 16 与 block 32 沿用同一公式，变化的是一起求 `a` 的值有多少个。Q/K/V 的分组数也同步从 16 改为 32。当前两个 Triton 版本都没有加入 Hadamard 变换。 [Block 16 源码](../../src/sage3_e5m3.py) · [Block 32 分支](https://github.com/changwangss/vllm-omni/tree/triton-sage3-e5m3-block32)

回到报告时，可以先沿表格横着看「scale 格式、block 大小、global scale、HMT、smoothing」，再看两次 MMA 的精度和生成视频。 [中文报告](../../experiments/rtx6000d/README.md) · [English report](../../experiments/rtx6000d/README.en.md)
