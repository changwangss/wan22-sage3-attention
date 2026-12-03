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

The archived preview shows **BF16 cuDNN, native SAGE3 NVFP4, and Triton SAGE3 NVFP4+ Block 16** from left to right. Click it for the full MP4.

[![Synchronized comparison of BF16, native SAGE3, and Triton Block 16](media/three-way-preview.gif)](media/three-way.mp4)

[Full MP4](media/three-way.mp4) · [Frames 1, 41, and 81](media/frames-three-way.jpg)

The Block 32 run used the same prompt and sampling settings on GPUs 4–7. The run was deliberately stopped after step 12 of 40 to free the GPUs for another user. The completed video and end-to-end metrics are pending a rerun. A GPU smoke test ran at head dimensions 64 and 128 with 129 query tokens and 193 KV tokens.

| Metric | BF16 cuDNN | Native SAGE3 NVFP4 | NVFP4+ Block 16 | NVFP4+ Block 32 |
|---|---:|---:|---:|---:|
| Generation time | 1014.17 s | 705.64 s | 1059.37 s | Pending |
| Time change vs. BF16 | Reference | −30.4% | +4.5% | Pending |
| Worker peak reserved memory | 79.71 GiB | 79.71 GiB | 79.71 GiB | Pending |

The runner measures generation after model initialization. The timing includes one run per configuration. Native Sage3 and Triton differ in both scale format and MMA precision. Comparing the two Triton implementations holds those choices fixed and changes how many values share one scale. For visual comparison, look at punch timing, glove and fur consistency through occlusion, and clothing details. Observations here are specific to one prompt and seed. [Raw metrics](data/boxing-cats.csv) · [QDQ checks and kernel timings](e5m3.md)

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
