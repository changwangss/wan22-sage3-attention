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

## BF16 row sum with 512 P values per thread

The grouped kernel accumulates each thread's 32 P values inside a 128-token K tile, then combines 16 consecutive tile sums before updating the persistent row sum. Both the tile and group additions and the persistent row sum use BF16 arithmetic. When the online maximum changes, both accumulators are rescaled. The final partial group is flushed before the four-thread reduction. The original pre-quantization P normalization, FP4 MMA, and Q/K centering are retained.

The first five VBench Imaging Quality samples with BF16 exp have the following results. The complete 93-prompt 512-P evaluation scored 69.0957, with mean SSIM 0.7643 against the BF16-exp FP32-row-sum reference.

| Row sum | Mean Imaging Quality (0–100) | Mean SSIM vs. FP32 row sum |
| --- | ---: | ---: |
| FP32 | 73.5524 | 1.0000 |
| BF16, 32 P/thread | 70.9849 | 0.6028 |
| BF16, 512 P/thread | 72.7701 | 0.8126 |

At 75,600 K/V tokens, the 512-P group reduces relative L2 error against the same-exp FP32 denominator to 0.49% (random), 0.60% (flat logits), and 0.47% (peaked logits).

### Build the grouped Native Sage3 runtime

Follow [the vLLM-Omni installation](reproduce.md#1-get-the-code-and-install-vllm-omni) and use this SageAttention checkout for the native grouped-row-sum experiment. Build into a separate runtime directory. The CUDA source is pinned to [04dcff64](https://github.com/changwangss/SageAttention/commit/04dcff64b4f2998a353973c942c59e6015b02077).

```bash
export SAGE3_NATIVE_SOURCE="$PWD/SageAttention-grouped"
export SAGE3_QUALITY_RUNTIME="$PWD/sage3-native-grouped-runtime"
export CUDA_HOME=/path/to/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"

git clone --branch native-sage3-bf16-row-sum https://github.com/changwangss/SageAttention.git "$SAGE3_NATIVE_SOURCE"
git -C "$SAGE3_NATIVE_SOURCE" checkout 04dcff64b4f2998a353973c942c59e6015b02077
git clone https://github.com/NVIDIA/cutlass.git "$SAGE3_NATIVE_SOURCE/sageattention3_blackwell/csrc/cutlass"
git -C "$SAGE3_NATIVE_SOURCE/sageattention3_blackwell/csrc/cutlass" checkout 4faf1a1568cf1e4ad8ff71846a13e16f2a6a6f6b

uv pip install setuptools wheel packaging ninja
(
    cd "$SAGE3_NATIVE_SOURCE/sageattention3_blackwell"
    SAGEATTN3_SM=120 MAX_JOBS=4 uv build --wheel --no-build-isolation --out-dir dist
    uv pip install --no-deps --target "$SAGE3_QUALITY_RUNTIME" dist/sageattn3-*.whl
)
```

### Run the grouped configuration

Select four idle GPUs. The only new control is `SAV3_ROW_SUM_GROUP_TILES=16`. Each thread handles 32 P values per tile, so 16 tiles combine 512 P values per thread. Leave the variable unset for compatibility with previous runtimes, or use `1` on the grouped runtime for the original tile-local reduction. Grouped reduction requires `tile128`, BF16 or TF32 row sum, original P normalization and non-causal attention.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4,5,6,7
export MODEL=/path/to/Wan2.2-T2V-A14B-Diffusers
export SAV3_NATIVE_EXP_MODE=bf16
export SAV3_ROW_SUM_DTYPE=bf16
export SAV3_ROW_SUM_REDUCTION=tile128
export SAV3_ROW_SUM_GROUP_TILES=16
export SAV3_INIT_TIMEOUT=3600 SAV3_STAGE_INIT_TIMEOUT=3600
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=2400

bash "$RECIPE_DIR/run.sh" original 17 native-bf16-group512-seed17.mp4
```

### VBench 93 prompts

Use the same BF16 Linear, Native SAV3 self-attention, BF16 cuDNN cross-attention, seed 42, 1280 × 720, 81 frames, 16 fps and 40 denoising steps. The [prompt manifest](vbench-dense93/prompts.json) preserves the original 001–093 ordering from the benchmark issue.

```bash
git clone https://github.com/intel/neural-compressor.git "$PWD/neural-compressor-vbench"
export DENSE93_INC="$PWD/neural-compressor-vbench"
git -C "$DENSE93_INC" checkout 05de096d57652cc466dfaba0af9e7cd855435f50

export SAGE3_QUALITY_VARIANT=original
export HF_HUB_OFFLINE=1 VLLM_QDQ=0
export PYTHONPATH="$SAGE3_QUALITY_RUNTIME:$VLLM_OMNI_DIR${PYTHONPATH:+:$PYTHONPATH}"
export DENSE93_OUTPUT="$PWD/dense93-native-bf16-group512"

python "$RECIPE_DIR/vbench-dense93/campaign.py" check
python -u "$RECIPE_DIR/src/run_wan.py" "$RECIPE_DIR/vbench-dense93/campaign.py" \
    generate --case original --output "$DENSE93_OUTPUT"
```

For a five-video smoke run, add `--limit 5` to generate. Subsequently omit the limit to resume the same manifest, retaining existing valid videos. The generator verifies the recorded configuration and each video's decoded frame count, resolution and frame rate before skipping it.

After generation, install the VBench evaluation dependencies using the neural-compressor benchmark's instructions. Use one idle GPU for MUSIQ-SPAQ (Imaging Quality, preprocessing mode `longer`).

```bash
CUDA_VISIBLE_DEVICES=4 python "$RECIPE_DIR/vbench-dense93/campaign.py" \
    evaluate --output "$DENSE93_OUTPUT"
```

The result directory contains the original clips, generation manifest, per-clip score CSV and aggregate summary.

## BF16 exp + BF16 row sum + BF16 MMA accumulator

This experiment fixes 512 P/thread and changes both the QK and PV MMA accumulator at the K=64 instruction boundary. The implementation is in [SageAttention commit 066c7a9](https://github.com/changwangss/SageAttention/commit/066c7a99ed1375de80b5d1f0b7169aeee03d14af) on branch [sm120-bf16-mma-accumulator](https://github.com/changwangss/SageAttention/tree/sm120-bf16-mma-accumulator), based on the 04dcff64 grouped-row-sum commit. See the [three-file diff](https://github.com/changwangss/SageAttention/compare/04dcff64b4f2998a353973c942c59e6015b02077...066c7a99ed1375de80b5d1f0b7169aeee03d14af).

SM120 NVFP4 E2M1/UE4M3 MMA uses FP32 C/D registers. The BF16 emulation rounds each K=64 MMA output to BF16 (round-to-nearest-even), then widens it to FP32 for the next instruction. QK and PV share this atom. For head dimension 128, QK performs two K=64 updates before the softmax. The PV tile also rounds each K=64 update. Online PV rescaling and cross-tile output merging stay FP32. This is a numerical simulation of MMA-boundary rounding.

At 75,600 tokens with random V, relative L2 against the FP32 MMA control was 4.31% (random logits), 0.48% (flat) and 2.66% (peaked). The first five videos scored 72.33 for BF16 MMA and 72.77 for FP32 MMA, with mean SSIM of 0.8193.

### 1. Install vLLM-Omni and compile the two runtimes

Use [the environment installation steps](reproduce.md#1-get-the-code-and-install-vllm-omni) through the cuDNN version check. The experiment uses Python 3.12, CUDA 13.0, vLLM 0.34.0, vLLM-Omni commit 43bb649b6b1f51e10118d15d9cdfe21375efe095, cuDNN 9.25.1 and four SM120 RTX PRO 6000 Blackwell GPUs per generation. Run the following from the experiment repository root after activating the environment. Set `CUDA_HOME` and the local Wan2.2 model path for your machine.

```bash
export RECIPE_DIR="$PWD/experiments/sc-rtx6000"
export VLLM_OMNI_DIR="$PWD/vllm-omni"
export CUDA_HOME=/path/to/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export MODEL=/path/to/Wan2.2-T2V-A14B-Diffusers
export MMA_ROOT="$PWD/native-mma-accumulator"
mkdir -p "$MMA_ROOT"
uv pip install setuptools wheel packaging ninja

for mode in fp32 bf16; do
    source_dir="$MMA_ROOT/SageAttention-$mode"
    git clone --branch sm120-bf16-mma-accumulator \
        https://github.com/changwangss/SageAttention.git "$source_dir"
    git -C "$source_dir" checkout 066c7a99ed1375de80b5d1f0b7169aeee03d14af
    git clone https://github.com/NVIDIA/cutlass.git \
        "$source_dir/sageattention3_blackwell/csrc/cutlass"
    git -C "$source_dir/sageattention3_blackwell/csrc/cutlass" \
        checkout 4faf1a1568cf1e4ad8ff71846a13e16f2a6a6f6b
    (
        cd "$source_dir/sageattention3_blackwell"
        mkdir -p "$MMA_ROOT/build-tmp-$mode"
        TMPDIR="$MMA_ROOT/build-tmp-$mode" SAGEATTN3_SM=120 \
            SAGEATTN3_MMA_ACCUMULATOR="$mode" MAX_JOBS=4 \
            uv build --wheel --no-build-isolation --out-dir dist
        uv pip install --no-deps --target "$MMA_ROOT/runtime-$mode" \
            dist/sageattn3-*.whl
    )
done
```

Both wheels come from the same commit so their only kernel difference is the build flag. Use clean source and runtime directories for a fresh build. The FP32 build is the same accumulator behavior as the original grouped-row-sum baseline.

### 2. Verify the attention kernel on one GPU

The script uses B=1, H=2, D=128 and 256 query tokens. It sweeps seven K/V lengths (128–75,600), three logit distributions and random/constant V. The FP32-MMA run saves its attention outputs. The BF16-MMA run computes Relative L2 in percent against those outputs. Both runs use BF16 exp, BF16 row sum and 512 P/thread.

```bash
for mode in fp32 bf16; do
    SAGE3_QUALITY_RUNTIME="$MMA_ROOT/runtime-$mode" \
    PYTHONPATH="$MMA_ROOT/runtime-$mode:$VLLM_OMNI_DIR" CUDA_VISIBLE_DEVICES=0 \
        python "$RECIPE_DIR/src/verify_native_mma_accumulator.py" \
        "$mode" --output "$MMA_ROOT/kernel-test"
done
```

The CSV is `$MMA_ROOT/kernel-test/attention-relative-l2.csv`.

### 3. Generate the five VBench clips (or all 93)

Use the original numbered [Dense93 prompts](vbench-dense93/prompts.json). Install the pinned prompt/benchmark helper first.

```bash
git clone https://github.com/intel/neural-compressor.git "$MMA_ROOT/neural-compressor-vbench"
export DENSE93_INC="$MMA_ROOT/neural-compressor-vbench"
git -C "$DENSE93_INC" checkout 05de096d57652cc466dfaba0af9e7cd855435f50

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3
export SAGE3_QUALITY_VARIANT=original
export SAV3_NATIVE_EXP_MODE=bf16
export SAV3_ROW_SUM_DTYPE=bf16
export SAV3_ROW_SUM_REDUCTION=tile128
export SAV3_ROW_SUM_GROUP_TILES=16
export SAV3_INIT_TIMEOUT=3600 SAV3_STAGE_INIT_TIMEOUT=3600
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=2400
export HF_HUB_OFFLINE=1 VLLM_QDQ=0
unset SAV3_EXP_MODE SAV3_Q_SMOOTH SAV3_Q_MEAN_SCOPE DENSE93_LINEAR_BACKEND WAN22_HMT_OMNI

for mode in fp32 bf16; do
    export SAGE3_NATIVE_SOURCE="$MMA_ROOT/SageAttention-$mode"
    export SAGE3_QUALITY_RUNTIME="$MMA_ROOT/runtime-$mode"
    export PYTHONPATH="$SAGE3_QUALITY_RUNTIME:$VLLM_OMNI_DIR"
    export TMPDIR="$HOME/.sav3-mma-$mode"
    mkdir -p "$TMPDIR"
    if [[ "$mode" == fp32 ]]; then
        export SAV3_EXPECT_MMA_ACCUMULATOR=fp32
    else
        export SAV3_EXPECT_MMA_ACCUMULATOR=bf16-emulated-k64
    fi
    python -c 'import torch, fp4attn_cuda; print(fp4attn_cuda.__file__, fp4attn_cuda.mma_accumulator)'

    python -u "$RECIPE_DIR/src/run_wan.py" "$RECIPE_DIR/vbench-dense93/campaign.py" \
        generate --case original --limit 5 --output "$MMA_ROOT/$mode"
done
```

The five prompts run with seed 42, 1280×720, 81 frames, 16 fps, 40 inference steps, guidance 4/3, flow shift 5.0, boundary ratio 0.875, Ulysses=4, TP=1, Ring=1, BF16 Linear and BF16 cuDNN cross-attention. Q/K Smooth are enabled. P normalization, V smoothing and Q/K Hadamard are disabled. The selected Native Sage3 self-attention backend uses NVFP4 E2M1/UE4M3 Block 16.

For all 93 prompts remove `--limit 5` from the generation command. Rerunning in the same output directory verifies the manifest and skips valid completed MP4s. Keep separate output directories for the two precision modes. The manifest includes the detected MMA mode, extension hash, source commit and shared generation settings. The short home-directory `TMPDIR` avoids the Unix IPC socket path length limit.

| Parameter | Meaning |
| --- | --- |
| `SAGEATTN3_MMA_ACCUMULATOR=fp32` | Build with the original FP32 MMA accumulator. |
| `SAGEATTN3_MMA_ACCUMULATOR=bf16` | Compile K=64-boundary rounding for both QK and PV. Set during build. |
| `SAV3_EXPECT_MMA_ACCUMULATOR` | Runtime manifest check of the compiled extension, either `fp32` or `bf16-emulated-k64`. |
| `SAV3_NATIVE_EXP_MODE=bf16` | BF16 exp in the Native CUDA path. |
| `SAV3_ROW_SUM_DTYPE=bf16` | BF16 row-sum arithmetic. |
| `SAV3_ROW_SUM_REDUCTION=tile128` | Tile-local reduction for each thread. |
| `SAV3_ROW_SUM_GROUP_TILES=16` | Group 16 adjacent tiles, giving 512 P/thread. |

### 4. Evaluate and compare

Install FFmpeg and the VBench evaluation dependencies (see the [neural-compressor VBench benchmark](https://github.com/intel/neural-compressor/tree/main/benchmark/vbench)). Use VBench 0.1.5, pyiqa 0.1.16 and the same MUSIQ-SPAQ checkpoint for both runs with `longer` preprocessing. Allow access to the model cache when installing the evaluation weights.

```bash
for mode in fp32 bf16; do
    CUDA_VISIBLE_DEVICES=0 python "$RECIPE_DIR/vbench-dense93/campaign.py" \
        evaluate --limit 5 --output "$MMA_ROOT/$mode"
done
python "$RECIPE_DIR/vbench-dense93/compare-accumulators.py" \
    --fp32 "$MMA_ROOT/fp32" --bf16 "$MMA_ROOT/bf16" --limit 5 \
    --output "$MMA_ROOT/comparison-first5"
```

For all 93 prompts, omit `--limit 5` from scoring and comparison. The paired CSV records the two Imaging Quality scores, their difference and frame-aligned SSIM against the FP32 MMA baseline.
