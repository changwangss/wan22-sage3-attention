# Wan2.2 T2V self-attention experiments on RTX 6000D

[中文报告](README.md) · [Illustrated SageAttention3 walkthrough (Chinese)](../../guides/sageattention3/README.md)

We compare three Sage3 self-attention implementations with the same Wan2.2 A14B checkpoint, four-GPU Ulysses configuration, and seed 42. BF16 cuDNN serves as the reference. **NVFP4+** denotes E2M1 values with UE5M3 block scales in this report. Both Triton prototypes emulate low precision through quantize-dequantize (QDQ) and use BF16 Tensor Cores for the matrix multiplications. [Intel NVFP4+ format example](https://huggingface.co/intel-ai/Qwen3.5-397B-A17B-NVFP4-E5M3-AutoRound)

## NVFP4 vs. NVFP4+

| Question | Native SAGE3 NVFP4 | Triton SAGE3 NVFP4+ · Block 16 | Triton SAGE3 NVFP4+ · Block 32 |
|---|---|---|---|
| Q/K/P/V value format | E2M1 | E2M1 | E2M1 |
| Block scale | UE4M3, maximum finite value 448 | UE5M3, maximum finite value 114688 | UE5M3, maximum finite value 114688 |
| Values sharing one scale | 16 | 16 | 32 |
| Tensor-wise FP32 global scale | None | None | None |
| Outer P dequantization factor | Fixed at `1 / (448 × 6)` | Fixed at `1 / (114688 × 6)` | Fixed at `1 / (114688 × 6)` |
| HMT (Hadamard matrix transform) | None | None | None |
| Q/K smoothing | Center K along the sequence per head. Center Q in groups of 128 tokens and add the Q mean correction to the logits. | Same as native | Same as Block 16 |
| V smoothing | None. Transpose V and group along the sequence. | Same as native | Same as Block 16 |
| Q/K/V quantization | Compute `absmax / 6` per group before the main kernel. Store packed FP4 and its scale. | Compute the per-group scale and store the dequantized BF16 values. | Same as Block 16, with 32 values per group. |
| P quantization | Update the running row maximum during online softmax, then apply two-level scaling and FP4 encoding within each KV tile. | Update the row maximum within each tile and immediately dequantize P after quantizing it. | Same as Block 16, with 32 values per group. |
| $QK^\top$ and $PV$ | Native SM120 FP4 MMA | BF16 MMA with FP32 accumulation | Same as Block 16 |

The standard NVFP4 recipe computes a tensor-wise FP32 dequantization scale as `tensor_absmax / (448 × 6)`. The table describes the Sage3 attention implementations in this experiment, which use no such tensor-wise scale. The fixed outer factor for P, the online softmax row maximum, and the per-block scales serve separate purposes. NVIDIA Transformer Engine can use randomized Hadamard transforms in its training recipe. [NVIDIA NVFP4 documentation](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html) · [SageAttention3 paper](https://arxiv.org/abs/2505.11594) · [Block 16 source](../../src/sage3_e5m3.py) · [Block 32 branch](https://github.com/changwangss/vllm-omni/tree/triton-sage3-e5m3-block32)

## Boxing cats video comparison

The 2×2 view shows all four runs in sync. The top row is **BF16 cuDNN and native SAGE3 NVFP4 (UE4M3)**. The bottom row is **Triton UE5M3 Block 16 and Block 32**. Click the preview for the full 16 fps MP4.

[![Four synchronized runs, BF16 and native Sage3 on top, Triton Block 16 and Block 32 on the bottom](media/four-way-preview.gif)](media/four-way.mp4)

The stills show **frames 1, 41, and 81** from top to bottom. Each row orders the variants **BF16, native SAGE3, Block 16, and Block 32** from left to right.

[![Four columns compare BF16, native Sage3, Block 16 and Block 32 for three matching frames](media/frames-four-way.jpg)](media/frames-four-way.jpg)

[Full four-way MP4](media/four-way.mp4) · [Three Sage3 variants](media/sage3-three-way.mp4) · [Block 32 original video](media/boxing-cats-ue5m3-block32.mp4)

In the direct Block 16 vs. Block 32 comparison, the three corresponding frames show similar stage framing and phases of the fight. The blue-gloved cat wears red shorts in Block 16 and white shorts with red trim in Block 32. The position of the red glove also differs in the last frame. These observations apply to one prompt and seed.

[Block 16 vs. Block 32 MP4](media/ue5m3-block16-vs-block32.mp4) · [Side-by-side frames](media/frames-ue5m3-block16-vs-block32.jpg)

| Metric | BF16 cuDNN | Native SAGE3 NVFP4 | NVFP4+ Block 16 | NVFP4+ Block 32 |
|---|---:|---:|---:|---:|
| Generation time | 1014.17 s | 705.64 s | 1059.37 s | 1057.72 s |
| Time change vs. BF16 | Reference | −30.4% | +4.5% | +4.3% |
| Worker peak reserved memory | 79.71 GiB | 79.71 GiB | 79.71 GiB | 79.71 GiB |

The runner measures generation after model initialization. The timing includes one run per configuration. Native Sage3 and Triton differ in both scale format and MMA precision. Comparing the two Triton implementations holds those choices fixed and changes how many values share one scale. For visual comparison, look at punch timing, glove and fur consistency through occlusion, and clothing details. Observations here are specific to one prompt and seed. [Raw metrics](data/boxing-cats.csv) · [QDQ checks and kernel timings](e5m3.md)

Block 32 took **1.65 seconds (0.16%) less** than Block 16 and had the same peak reserved memory. One run per configuration cannot establish a repeatable speed difference. The completed Block 32 result came from the seed 42 rerun on GPUs 4–7.

## Fixed experimental configuration

| Setting | Value |
|---|---|
| Checkpoint | Wan-AI/Wan2.2-T2V-A14B-Diffusers, same local copy |
| Sampling | 1280 × 720, 81 frames, 16 fps, 40 steps, seed 42 |
| Scheduler | Flow shift 5.0, boundary ratio 0.875 |
| CFG | 4.0 for the high-noise expert, 3.0 for the low-noise expert |
| Parallelism | 4 × RTX 6000D, Ulysses 4, TP 1, ring 1 |
| Cross-attention | BF16 cuDNN in all runs |
| VAE | Omni default BF16, tiling and slicing disabled |
| Execution | Eager, Cache-DiT and CPU offload disabled |
| Software | vLLM-Omni `43bb649b6`, vLLM 0.34.0, PyTorch 2.14.0+cu130, cuDNN 9.25.1, SageAttention3 `d1a57a5` |

[Reproduction commands](reproduce.md) · [VBench samples 0000–0004 and archive status](README.md#vbench-t2v-前五个样本) · [VBench run metadata](data/vbench-0000-0004.json)
