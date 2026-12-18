# Native Sage3 low-precision softmax row sum

## Why the accumulation order matters

The initial BF16 and TF32 experiments applied reduced-precision rounding after each probability was added to the persistent row sum. The original Native Sage3 kernel processes 128-token K tiles and uses four threads per row. Each thread can accumulate about 18,900 values for a 75,600-token Wan2.2 sequence. TF32 has an 8-bit exponent and 10-bit fraction. For instance, round-to-nearest-even turns `2048 + 1` into `2048`, so a long sum can stop increasing even far below the maximum finite value. BF16 has an even shorter fraction (7 bits).

The tile variant first computes a local sum of each thread's P values in a 128-token tile, then updates the persistent row sum once per tile. Both local and persistent sums use the selected BF16 or TF32 arithmetic. Online row-sum rescaling and the final inter-thread reduction retain the configured precision. This change preserves the original pre-quantization P denominator's mathematical definition while changing the reduction order. TF32 exp is emulated by explicit TF32 rounding of the input and output of FP32 `exp2`.

## Attention output error

Relative L2 (%) against the same-exp FP32-row-sum Native Sage3 output. Random BF16 Q/K/V, seed 42, B=1, H=2, D=128, Q length 256, varying K/V length. `+P`, `+V`, and Q/K Hadamard disabled. The original sequential implementation and the new tile implementation use the same precision.

| K/V tokens | BF16 sequential | BF16 tile | TF32 sequential | TF32 tile |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.44 | 0.44 | 0.15 | 0.15 |
| 4,096 | 36.35 | 0.44 | 0.69 | 0.15 |
| 16,384 | 148.86 | 1.07 | 14.00 | 0.18 |
| 32,768 | 263.07 | 5.37 | 36.19 | 0.22 |
| 65,536 | 445.90 | 22.06 | 78.11 | 0.25 |
| 75,600 | 496.94 | 34.39 | 89.57 | 0.27 |

For flat logits at 75,600 tokens, BF16 error falls from 4,487.59% to 43.37% and TF32 error from 480.28% to 4.74%. The FP32-row-sum reference is shared within each exp mode. The numerical results support evaluating the revised reduction, especially TF32, in generated video.

[Full paired numerical results (CSV)](data/native-row-sum-tile-ab.csv)

## Reproduction

Use the environment and build steps in [reproduce.md](reproduce.md), with the following Native Sage3 fork commit in place of the NVFP4+ recipe's SageAttention checkout:

[Native softmax precision and tile row sum](https://github.com/changwangss/SageAttention/commit/ff39c74ea1d2ea9fcb6cb766235350f21ec11532).

Build the isolated SageAttention wheel with SM120, then point `SAGE3_QUALITY_RUNTIME` at that install. Use the same Wan model and vLLM-Omni environment. The `original` recipe selects the Native Sage3 self-attention backend with BF16 cuDNN cross-attention.

```bash
export RECIPE_DIR="$PWD/experiments/sc-rtx6000"
# Same boxing-cat prompt, seed, BF16 Linear and generation settings.
SAV3_NATIVE_EXP_MODE=bf16 SAV3_ROW_SUM_DTYPE=bf16 \
  SAV3_ROW_SUM_REDUCTION=tile128 bash "$RECIPE_DIR/run.sh" original 17 native-bf16-tile.mp4
SAV3_NATIVE_EXP_MODE=tf32-rounded SAV3_ROW_SUM_DTYPE=tf32 \
  SAV3_ROW_SUM_REDUCTION=tile128 bash "$RECIPE_DIR/run.sh" original 17 native-tf32-tile.mp4
# Compare the same exp to the previous sequential or FP32-row-sum scheme.
SAV3_NATIVE_EXP_MODE=tf32-rounded SAV3_ROW_SUM_DTYPE=tf32 \
  SAV3_ROW_SUM_REDUCTION=sequential bash "$RECIPE_DIR/run.sh" original 17 native-tf32-sequential.mp4
SAV3_NATIVE_EXP_MODE=tf32-rounded SAV3_ROW_SUM_DTYPE=fp32 \
  bash "$RECIPE_DIR/run.sh" original 17 native-tf32-fp32sum.mp4
# Numerical sweep on one idle RTX PRO 6000 Blackwell GPU.
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$SAGE3_QUALITY_RUNTIME${PYTHONPATH:+:$PYTHONPATH}" \
  python "$RECIPE_DIR/src/verify_native_row_sum.py" > native-row-sum.csv
```

The default for `SAV3_ROW_SUM_REDUCTION` is `sequential` for backward compatibility. Set `tile128` explicitly for the revised low-precision recipe. When these native precision variables are unset, the launcher uses the existing Native Sage3 wheel's default behavior. These switches are for the Native CUDA backend; `SAV3_EXP_MODE` controls the NVFP4+ Triton exp experiment.
