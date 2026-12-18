# Reproduce SAV3 NVFP4+ Block 16 +P +V +QK Hadamard

**SAV3 NVFP4+ Block 16 +P +V +QK Hadamard with Q Smooth off** emulates E2M1 quantization of Q, K, P, and V with one UE5M3 scale per 16 values. Triton performs QK and PV with BF16 operands after dequantization. Cross-attention uses BF16 cuDNN.

| Switch | Behavior |
| --- | --- |
| +P | Use the sum of the dequantized P values consumed by PV as the softmax denominator. |
| +V | Keep the original token order. Compute one FP32 mean per batch, head, and channel across the full V sequence. Subtract it before V quantization and restore it once after PV normalization. |
| +QK Hadamard | Apply the same signed, normalized Hadamard rotation to Q and K after RoPE and before quantization. The rotation preserves exact QK dot products before rounding. |
| Q Smooth off (`SAV3_Q_SMOOTH=0`) | Skip the 128-token Q centering and Q-mean logit correction used by Native Sage3. After Hadamard, Q goes directly to quantization. K still subtracts one mean per batch, head, and channel across the full K sequence. |

The recommended recipe explicitly sets `SAV3_Q_SMOOTH=0`. The NVFP4+ launcher defaults to `1` when the variable is unset. Q/K/V use per-group scales with global scaling effectively ×1. P uses the running online-softmax row maximum, a per-group scale, and the fixed dequantization factor `1 / (114688 × 6)`.

Global V centering requires `+P`. The PV numerator and denominator use the same dequantized P weights, so their weight sum cancels in the mean correction. V and the quantization input remain BF16 in device memory, and just the compact `[batch, heads, head_dim]` mean is stored in FP32. The V mean is a centering offset independent of quantization scales.

## 1. Get the code and install vLLM-Omni

The experiment used four NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs (SM120), Linux x86-64, Python 3.12, CUDA 13.0, PyTorch 2.14.0+cu130, vLLM 0.34.0, and cuDNN 9.25.1. Use the CUDA 13.0 toolkit and a compiler with C++20 support to build SageAttention.

```bash
git clone --branch main https://github.com/changwangss/wan22-sage3-attention.git
cd wan22-sage3-attention
export RECIPE_DIR="$PWD/experiments/sc-rtx6000"

uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install vllm==0.34.0 --torch-backend=cu130

git clone https://github.com/vllm-project/vllm-omni.git "$PWD/vllm-omni"
export VLLM_OMNI_DIR="$PWD/vllm-omni"
git -C "$VLLM_OMNI_DIR" checkout 43bb649b6b1f51e10118d15d9cdfe21375efe095
uv pip install -e "$VLLM_OMNI_DIR"

CUDNN_RUNTIME="$VIRTUAL_ENV/omni-cudnn-runtime"
uv pip install --target "$CUDNN_RUNTIME" --no-deps --only-binary=:all: \
    --require-hashes -r "$VLLM_OMNI_DIR/requirements/cudnn-runtime.txt"
export LD_PRELOAD="$CUDNN_RUNTIME/nvidia/cudnn/lib/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="$CUDNN_RUNTIME/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'import torch; assert torch.backends.cudnn.version() == 92501'
```

## 2. Build the SageAttention experiment branch

Set `CUDA_HOME` to your CUDA 13.0 toolkit. The `sc-rtx6000` fork branch contains the experiment changes on top of SageAttention `d1a57a5`. Use a separate installation target so the launcher can select this build explicitly. [SageAttention experiment branch](https://github.com/changwangss/SageAttention/tree/sc-rtx6000)

```bash
export CUDA_HOME=/path/to/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export SAGE3_QUALITY_RUNTIME="$PWD/sage3-quality-runtime"

git clone --branch sc-rtx6000 https://github.com/changwangss/SageAttention.git "$PWD/SageAttention"
git -C SageAttention checkout 682a77530ffb4d86a1ddfccd8603ef521eeddfd1
git clone https://github.com/NVIDIA/cutlass.git SageAttention/sageattention3_blackwell/csrc/cutlass
git -C SageAttention/sageattention3_blackwell/csrc/cutlass checkout 4faf1a1568cf1e4ad8ff71846a13e16f2a6a6f6b

uv pip install setuptools wheel packaging ninja
(
    cd SageAttention/sageattention3_blackwell
    SAGEATTN3_SM=120 uv build --wheel --no-build-isolation --out-dir dist
    uv pip install --no-deps --target "$SAGE3_QUALITY_RUNTIME" dist/sageattn3-*.whl
)
```

## 3. Run the recipe and its BF16 reference

Download `Wan-AI/Wan2.2-T2V-A14B-Diffusers` to a local directory. Select four idle GPUs for Ulysses parallelism. Both commands use the same boxing-cat prompt, seed, 1280×720 resolution, 81 frames, 16 fps, and 40 denoising steps.

```bash
export MODEL=/path/to/Wan2.2-T2V-A14B-Diffusers
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3

SAV3_Q_SMOOTH=0 bash "$RECIPE_DIR/run.sh" block16-v-center-global-qk-hadamard 17 exi-block16-global-v-seed17.mp4
bash "$RECIPE_DIR/run.sh" bf16 17 bf16-seed17.mp4
```

To compare P Block 32 with the selected recipe, keep Q/K/V at Block 16 and change only the P block size.

```bash
SAV3_Q_SMOOTH=0 SAV3_P_BLOCK_SIZE=32 bash "$RECIPE_DIR/run.sh" \
    block16-v-center-global-qk-hadamard 17 exi-qkv16-p32-seed17.mp4
```

To check the kernels independently on one idle SM120 GPU, run the included numerical checks.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$SAGE3_QUALITY_RUNTIME${PYTHONPATH:+:$PYTHONPATH}" \
    python "$RECIPE_DIR/src/verify_e5m3.py"
CUDA_VISIBLE_DEVICES=0 python "$RECIPE_DIR/src/verify_hadamard.py"
```

## 4. Read the run parameters

| Parameter | Experiment setting | Meaning |
| --- | --- | --- |
| `MODEL` / `--model` | Local `Wan2.2-T2V-A14B-Diffusers` | Load the original Wan checkpoint with its high- and low-noise DiT experts. The launcher runs offline. |
| `--prompt`, `--negative-prompt` | Fixed boxing-cat prompt and fixed negative prompt | Both runs use identical text conditioning. The exact strings are in the launcher. |
| `--seed` | `17` | Initializes the random generator. Use the same seed for the recipe and BF16 reference. Follow-up seeds are `23` and `99`. |
| `--width`, `--height`, `--num-frames`, `--fps` | `1280`, `720`, `81`, `16` | Set the video dimensions, frame count, and playback frame rate. |
| `--num-inference-steps` | `40` | Number of denoising steps. |
| `--flow-shift` | `5.0` | Shifts the scheduler’s timestep schedule for this 720p experiment. |
| `--boundary-ratio` | `0.875` | Sets the expert switch at `0.875 × num_train_timesteps`. Above or at the boundary Wan uses the high-noise expert, and below it Wan uses the low-noise expert. |
| `--guidance-scale`, `--guidance-scale-high` | `4.0`, `3.0` | Classifier-free guidance strength for the low-noise and high-noise stages, respectively. |
| `--ulysses-degree`, `--tensor-parallel-size`, `--ring-degree` | `4`, `1`, `1` | Shard the attention sequence across four GPUs with Ulysses, with tensor parallelism and ring sequence parallelism disabled. |
| `--enforce-eager` | Enabled | Runs the model in eager mode with `torch.compile` disabled. |
| `--diffusion-attention-config` | Recipe self-attention on `SAGE_ATTN_3`, default `CUDNN_ATTN` | The wrapper routes `SAGE_ATTN_3` to the patched Triton recipe. The BF16 reference uses `CUDNN_ATTN` for both attention roles. |
| `SAV3_Q_SMOOTH` | `1` by default. Set `0` for the selected recipe. | A value of `0` skips 128-token Q centering and the Q-mean logit correction. K uses its full-sequence mean in both modes. The recipe variant controls Q/K Hadamard. |
| `SAV3_P_BLOCK_SIZE` | Defaults to the Q/K/V block size. | Set `32` to quantize each group of 32 P weights along the key sequence with one UE5M3 scale. The Q/K/V block size follows the recipe variant. |
| `--init-timeout`, `--stage-init-timeout` | `2400` seconds each | Set the orchestration and stage startup time limits. For slow model storage, override them with `SAV3_INIT_TIMEOUT` and `SAV3_STAGE_INIT_TIMEOUT`. |
| `--output` | Third argument to `run.sh` | Sets the output MP4 path. It defaults to `<variant>-seed<seed>.mp4`. |

The recipe run logs `SAGE_ATTN_3 quality variant: block16-v-center-global-qk-hadamard` and `SAV3_Q_SMOOTH=0` for the selected configuration above. The launcher defaults to `SAV3_Q_SMOOTH=1` when the variable is unset. Use the resolved attention backend messages to confirm the self- and cross-attention routes. Run `ffprobe` on both MP4s to confirm 1280×720, 81 frames, and 16 fps before comparing frames 1, 41, and 81.

## Softmax exp precision comparison

Use the original BF16 Linear weights and the same four GPUs and generation settings for all four variants. The switch changes both exponentials in the online softmax. Logits, the online denominator, and PV accumulation still use FP32. P and V still enter PV as BF16 after quantization and dequantization.

Run the following commands from the repository root after completing the setup above.

```bash
for mode in fp32 bf16 fp16 tf32-rounded; do
    SAV3_Q_SMOOTH=1 SAV3_EXP_MODE="$mode" bash "$RECIPE_DIR/run.sh" \
        block16-v-center-global-qk-hadamard 17 "seed17-exp-$mode.mp4"
done
```

| `SAV3_EXP_MODE` | Exponential |
| --- | --- |
| `fp32` (default) | Triton `tl.exp` with FP32 input and output |
| `bf16` | Convert the base-2 exponent to BF16 and use `ex2.approx.ftz.bf16` |
| `fp16` | Convert the base-2 exponent to FP16 and use `ex2.approx.f16` |
| `tf32-rounded` | Round the base-2 exponent and FP32 `exp2` result to TF32 precision |

The launcher logs `SAV3_SOFTMAX_EXP` for each worker. The low-precision results return to FP32 before the rest of the online-softmax calculations.

## Source map

- [Launcher and inference parameters](run.sh)
- [Recipe dispatch and vLLM-Omni integration](src/run_wan.py)
- [Triton QDQ, P normalization, and V mean restoration](src/sage3_e5m3_quality.py)
- [Q/K Hadamard rotation](src/hadamard.py)
- [Pinned SageAttention experiment commit](https://github.com/changwangss/SageAttention/commit/682a77530ffb4d86a1ddfccd8603ef521eeddfd1)
