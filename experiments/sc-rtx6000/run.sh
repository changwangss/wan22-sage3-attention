#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! "$2" =~ ^[0-9]+$ ]]; then
    echo 'Usage: bash run.sh {block16-v-center-global-qk-hadamard|block16-v-smooth-qk-hadamard|original|bf16} SEED [OUTPUT.mp4]' >&2
    exit 2
fi

variant="$1"
seed="$2"
output="$(realpath -m -- "${3:-$variant-seed$seed.mp4}")"
directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

case "$variant" in
    block16-v-center-global-qk-hadamard|block16-v-smooth-qk-hadamard|original|bf16) ;;
    *) printf 'Unknown recipe: %s\n' "$variant" >&2; exit 2 ;;
esac

: "${VLLM_OMNI_DIR:?Set VLLM_OMNI_DIR to the vLLM-Omni checkout}"
: "${MODEL:?Set MODEL to the local Wan2.2-T2V-A14B-Diffusers directory}"
: "${CUDA_VISIBLE_DEVICES:?Select four idle GPUs through CUDA_VISIBLE_DEVICES}"
IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
if [[ ${#gpus[@]} -ne 4 || $(printf '%s\n' "${gpus[@]}" | sort -u | wc -l) -ne 4 ]]; then
    echo 'The recipe uses four distinct GPUs for Ulysses parallelism.' >&2
    exit 2
fi

model="$(realpath -e -- "$MODEL")"
if [[ "$variant" != bf16 ]]; then
    : "${SAGE3_QUALITY_RUNTIME:?Set SAGE3_QUALITY_RUNTIME to the SageAttention experiment runtime}"
    SAGE3_QUALITY_RUNTIME="$(realpath -e -- "$SAGE3_QUALITY_RUNTIME")"
fi
cd -- "$VLLM_OMNI_DIR"
example=examples/offline_inference/text_to_video/text_to_video.py
export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
prompt='Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.'
negative_prompt='色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走'
common=(
    --model "$model" --prompt "$prompt" --negative-prompt "$negative_prompt"
    --height 720 --width 1280 --num-frames 81 --fps 16
    --num-inference-steps 40 --flow-shift 5.0 --boundary-ratio 0.875
    --guidance-scale 4 --guidance-scale-high 3 --seed "$seed"
    --init-timeout "${SAV3_INIT_TIMEOUT:-2400}" --stage-init-timeout "${SAV3_STAGE_INIT_TIMEOUT:-2400}"
    --ulysses-degree 4 --tensor-parallel-size 1 --ring-degree 1 --enforce-eager
    --output "$output"
)

if [[ "$variant" == bf16 ]]; then
    attention='{"default":{"backend":"CUDNN_ATTN"}}'
    exec python -u "$example" "${common[@]}" --diffusion-attention-config "$attention"
fi

export SAGE3_QUALITY_RUNTIME
export SAGE3_QUALITY_VARIANT="$variant"
export PYTHONPATH="$SAGE3_QUALITY_RUNTIME${PYTHONPATH:+:$PYTHONPATH}"
attention='{"default":{"backend":"CUDNN_ATTN"},"per_role":{"self":{"backend":"SAGE_ATTN_3"}}}'
exec python -u "$directory/src/run_wan.py" "$example" "${common[@]}" --diffusion-attention-config "$attention"
