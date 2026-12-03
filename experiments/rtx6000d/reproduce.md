# 复现基线与 Triton UE5M3 实验

在独立的 uv 环境中使用 vLLM-Omni `43bb649b6`，安装 vLLM 0.34.0、PyTorch 2.14.0+cu130 和 SM120 SageAttention3。配置 Omni 文档中的 cuDNN 9.25.1 运行时。SageAttention3 使用源码提交 `d1a57a5`，本次构建把编译标准改为 C++20 以适配 PyTorch 2.14。以下命令使用新版官方 CLI 的按角色 attention 配置，等效于实验 launcher 注入的配置。

从 vLLM-Omni 源码根目录运行。将 `MODEL` 和 GPU 编号改为本机的真实路径和空闲卡。三组运行使用相同 GPU 组。

```bash
MODEL=/path/to/Wan2.2-T2V-A14B-Diffusers
REPORT=/path/to/wan22-sage3-attention
export CUDA_VISIBLE_DEVICES=0,1,2,3
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800
cudnn_lib="$PWD/.venv/omni-cudnn-runtime/nvidia/cudnn/lib"
export LD_PRELOAD="$cudnn_lib/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="$cudnn_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

example=examples/offline_inference/text_to_video/text_to_video.py

run() {
  local output="$1"
  shift
  uv run --no-sync python "$@" \
    --model "$MODEL" \
    --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage." \
    --negative-prompt "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走" \
    --height 720 --width 1280 --num-frames 81 --fps 16 \
    --num-inference-steps 40 --flow-shift 5.0 --boundary-ratio 0.875 \
    --guidance-scale 4 --guidance-scale-high 3 --seed 42 \
    --ulysses-degree 4 --tensor-parallel-size 1 --ring-degree 1 --enforce-eager \
    --output "$output"
}

run bf16.mp4 "$example" --diffusion-attention-config '{"default":{"backend":"CUDNN_ATTN"}}'
run sage3.mp4 "$example" --diffusion-attention-config '{"default":{"backend":"CUDNN_ATTN"},"per_role":{"self":{"backend":"SAGE_ATTN_3"}}}'
run sage3-e5m3.mp4 "$REPORT/src/run_sage3_e5m3.py" "$example"

ffmpeg -i bf16.mp4 -i sage3.mp4 -i sage3-e5m3.mp4 \
  -filter_complex '[0:v][1:v][2:v]hstack=inputs=3:shortest=1[v]' \
  -map '[v]' -an -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart three-way.mp4
```

要运行 Block 32，先取实验分支 `triton-sage3-e5m3-block32`（内核提交 `a9da4af`），并将 `BLOCK32` 设为该 checkout 的绝对路径。在已有 Omni uv 环境和同一个 `run` 函数下执行以下命令。

```bash
BLOCK32=/path/to/vllm-omni-e5m3-block32
run sage3-e5m3-block32.mp4 "$BLOCK32/benchmarks/diffusion/triton_sage3_e5m3/run_sage3_e5m3.py" "$example"
```

[Block 32 实验分支](https://github.com/changwangss/vllm-omni/tree/triton-sage3-e5m3-block32)

UE5M3 launcher 会在每个 Omni worker 中将 self-attention 使用的 Sage3 入口替换为 Triton 实现。启动日志应显示 `SAGE_ATTN_3 override: Triton E2M1/UE5M3 with BF16 matmuls`。

## 运行日志指标摘录

| 实验 | Self backend | Cross backend | Total generation time (s) | Worker peak GPU memory, reserved (MiB) |
|---|---|---|---:|---:|
| BF16 | CUDNN_ATTN | CUDNN_ATTN | 1014.1703 | 81624.00 |
| SAGE3 | SAGE_ATTN_3 | CUDNN_ATTN | 705.6359 | 81624.00 |
| Triton UE5M3 Block 16 | SAGE_ATTN_3（Triton override） | CUDNN_ATTN | 1059.3737 | 81624.00 |
| Triton UE5M3 Block 32 | SAGE_ATTN_3（Triton override） | CUDNN_ATTN | 1057.7208 | 81624.00 |
