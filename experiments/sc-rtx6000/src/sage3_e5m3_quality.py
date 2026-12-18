"""Triton UE5M3 attention with quantized-P normalization and optional V-Smooth."""
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


SOFTMAX_EXP_MODES = ("fp32", "bf16", "fp16", "tf32-rounded")


@tr.jit
def _softmax_exp(x, mode: tl.constexpr):
    exponent = x * 1.4426950408889634  # log2(e)
    if mode == "fp32":
        result = tl.exp(x)
    elif mode == "tf32-rounded":
        exponent = tl.inline_asm_elementwise(
            "cvt.rn.tf32.f32 $0, $1;", "=r,f", [exponent], dtype=tl.float32, is_pure=True, pack=1,
        )
        result = tl.exp2(exponent)
        result = tl.inline_asm_elementwise(
            "cvt.rn.tf32.f32 $0, $1;", "=r,f", [result], dtype=tl.float32, is_pure=True, pack=1,
        )
    elif mode == "bf16":
        result = tl.inline_asm_elementwise(
            "ex2.approx.ftz.bf16 $0, $1;", "=h,h", [exponent.to(tl.bfloat16)],
            dtype=tl.bfloat16, is_pure=True, pack=1,
        )
    else:
        tl.static_assert(mode == "fp16", "Expected fp16")
        result = tl.inline_asm_elementwise(
            "ex2.approx.f16 $0, $1;", "=h,h", [exponent.to(tl.float16)],
            dtype=tl.float16, is_pure=True, pack=1,
        )
    return result.to(tl.float32)


@tr.jit
def ue5m3_round(scale):
    # UE5M3 reserves 0xff for NaN, with bias 15 and subnormal step 2^-17.
    scale = tl.minimum(scale, 114688.0)
    bits = scale.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) - 127
    quantum = tl.exp2(tl.maximum(exponent - 3, -17).to(tl.float32))
    return libdevice.rint(scale / quantum) * quantum


@tr.jit
def e2m1_round(value):
    magnitude = tl.abs(value)
    # Midpoints go to the even E2M1 encoding.
    rounded = tl.where(magnitude > 0.25, 0.5, 0.0)
    rounded = tl.where(magnitude >= 0.75, 1.0, rounded)
    rounded = tl.where(magnitude > 1.25, 1.5, rounded)
    rounded = tl.where(magnitude >= 1.75, 2.0, rounded)
    rounded = tl.where(magnitude > 2.5, 3.0, rounded)
    rounded = tl.where(magnitude >= 3.5, 4.0, rounded)
    rounded = tl.where(magnitude > 5.0, 6.0, rounded)
    return tl.where(value < 0, -rounded, rounded)


@tr.jit
def qdq_groups(values):
    scale = ue5m3_round(tl.max(tl.abs(values), axis=-1) * (1.0 / 6))
    divisor = tl.where(scale > 0, scale, 1.0)
    return e2m1_round(tl.div_rn(values, tl.expand_dims(divisor, -1))) * tl.expand_dims(scale, -1)


@tr.jit
def _qdq_rows(inputs, outputs, elements: tl.constexpr, BLOCK: tl.constexpr, GROUP: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(inputs + index, index < elements, 0).to(tl.float32)
    result = qdq_groups(values.reshape(BLOCK // GROUP, GROUP))
    tl.store(outputs + index, result.reshape(BLOCK), index < elements)


@tr.jit
def _subtract_global_v_mean(
    V, Residuals, Means,
    H: tl.constexpr, K_LEN: tl.constexpr, K_PAD: tl.constexpr, D: tl.constexpr,
    STRIDE_B: tl.constexpr, STRIDE_H: tl.constexpr, STRIDE_K: tl.constexpr, STRIDE_D: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    rows = tile * TILE + tl.arange(0, TILE)
    dim = tl.arange(0, D)
    head_offset = head // H * STRIDE_B + head % H * STRIDE_H
    offsets = head_offset + rows[:, None] * STRIDE_K + dim[None, :] * STRIDE_D
    valid = rows[:, None] < K_LEN
    values = tl.load(V + offsets, valid, other=0).to(tl.float32)
    means = tl.load(Means + head * D + dim)
    residuals = tl.where(valid, values - means[None, :], 0.0)
    # Write BF16 residuals in the padded layout consumed by V QDQ.
    out_offsets = head * D * K_PAD + dim[None, :] * K_PAD + rows[:, None]
    tl.store(Residuals + out_offsets, residuals)


def center_v_global(value):
    batches, heads, tokens, features = value.shape
    tiles = tr.cdiv(tokens, 128)
    padded_tokens = tiles * 128
    residuals = value.new_empty((batches, heads, features, padded_tokens))
    means = value.mean(dim=-2, dtype=torch.float32).contiguous()
    _subtract_global_v_mean[(tiles, batches * heads)](
        value, residuals, means, heads, tokens, padded_tokens, features, *value.stride(), 128,
        num_warps=4,
    )
    return residuals, means


@tr.jit
def _attention(
    Q, K, V, Delta, Out, ValueMeans,
    Q_LEN: tl.constexpr, K_LEN: tl.constexpr, Q_PAD: tl.constexpr, K_PAD: tl.constexpr,
    D: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
    P_GROUP: tl.constexpr, P_NORMALIZATION: tl.constexpr, VALUE_SMOOTH: tl.constexpr,
    VALUE_GLOBAL_MEAN: tl.constexpr,
    EXP_MODE: tl.constexpr, Q_SMOOTH: tl.constexpr,
):
    block = tl.program_id(0)
    head = tl.program_id(1)
    rows = block * M + tl.arange(0, M)
    cols = tl.arange(0, N)
    dim = tl.arange(0, D)
    q_offset = head * Q_PAD * D + rows[:, None] * D + dim[None, :]
    q = tl.load(Q + q_offset)
    k_ptr = K + head * K_PAD * D + cols[None, :] * D + dim[:, None]
    v_ptr = V + head * K_PAD * D + cols[:, None] + dim[None, :] * K_PAD
    if Q_SMOOTH:
        delta_ptr = Delta + (head * (Q_PAD // 128) + block * M // 128) * K_PAD + cols
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denominator = tl.full((M,), 0, tl.float32)
    output = tl.full((M, D), 0, tl.float32)

    # Traverse the same direction as Sage3's online softmax.
    for tile in range(tl.cdiv(K_LEN, N) - 1, -1, -1):
        offset = tile * N
        k = tl.load(k_ptr + offset * D)
        v = tl.load(v_ptr + offset)
        logits = tl.dot(q, k)
        if Q_SMOOTH:
            correction = tl.load(delta_ptr + offset).to(tl.float32)
            logits += correction[None, :]
        logits *= D ** -0.5
        logits = tl.where(cols[None, :] + offset < K_LEN, logits, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(logits, 1))
        previous = _softmax_exp(maximum - new_max, EXP_MODE)
        probabilities = _softmax_exp(logits - new_max[:, None], EXP_MODE)

        # Use the same dequantized BF16 probabilities in the dot and denominator.
        p = probabilities.reshape(M, N // P_GROUP, P_GROUP)
        p_scale = tl.max(p, axis=2)
        p_multiplier = tl.where(p_scale > 0, 6.0 / p_scale, 0.0)
        rounded_scale = ue5m3_round(p_scale * 114688.0)
        p = e2m1_round(p * p_multiplier[:, :, None]) * (rounded_scale[:, :, None] * (1.0 / (114688.0 * 6.0)))
        p_bf16 = p.reshape(M, N).to(tl.bfloat16)
        if P_NORMALIZATION or VALUE_SMOOTH:
            mass = tl.sum(p_bf16.to(tl.float32), axis=1)
        if P_NORMALIZATION:
            denominator = denominator * previous + mass
        else:
            denominator = denominator * previous + tl.sum(probabilities, axis=1)
        output = tl.dot(p_bf16, v, output * previous[:, None])
        if VALUE_SMOOTH and not VALUE_GLOBAL_MEAN:
            mean = tl.load(ValueMeans + (head * (K_PAD // N) + tile) * D + dim)
            output += mass[:, None] * mean[None, :]
        maximum = new_max

    out_offset = head * Q_LEN * D + rows[:, None] * D + dim[None, :]
    output = output / denominator[:, None]
    if VALUE_GLOBAL_MEAN:
        # The numerator and denominator use the same quantized P mass.
        output += tl.load(ValueMeans + head * D + dim)[None, :]
    tl.store(Out + out_offset, output, rows[:, None] < Q_LEN)


def quantize_rows(tensor, group_size):
    if not tensor.is_contiguous() or tensor.shape[-1] % group_size:
        raise ValueError(f"Expected contiguous tensor with a multiple of {group_size} features")
    _qdq_rows[(tr.cdiv(tensor.numel(), 1024),)](
        tensor, tensor, tensor.numel(), 1024, group_size, num_warps=4,
    )
    return tensor


def sageattn3_e5m3(
    q, k, v, *, group_size, p_normalization=True, value_smoothing=False,
    value_smoothing_global=False, is_causal=False, exp_mode="fp32", q_smooth=True,
    p_group_size=None,
):
    """Dense BF16 B,H,S,D input, using E2M1/UE5M3 rounding with optional separate P groups."""
    if group_size not in (16, 32):
        raise ValueError("Expected group_size 16 or 32")
    if p_group_size is None:
        p_group_size = group_size
    if p_group_size not in (16, 32):
        raise ValueError("Expected p_group_size 16 or 32")
    if exp_mode not in SOFTMAX_EXP_MODES:
        raise ValueError(f"Unknown softmax exp mode {exp_mode!r}. Expected one of {SOFTMAX_EXP_MODES}.")
    if is_causal or q.ndim != 4 or q.shape[-1] not in (64, 128):
        raise ValueError("Expected noncausal rank-4 attention with head dimension 64 or 128")
    if k.shape != v.shape or q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Expected matching Q/K/V batch, head and feature dimensions")
    if not all(t.is_cuda and t.device == q.device and t.dtype == torch.bfloat16 for t in (q, k, v)):
        raise ValueError("Expected BF16 CUDA tensors on one device")
    if q.shape[-2] == 0 or k.shape[-2] == 0:
        raise ValueError("Expected nonempty Q/K/V sequences")
    if value_smoothing_global and (not value_smoothing or not p_normalization):
        raise ValueError("Global V centering requires V-Smooth and P normalization")

    import torch.nn.functional as F
    from sageattn3.api import triton_group_mean
    from sageattn3.value_smoothing import smooth_values

    q_len, k_len, dim = q.shape[-2], k.shape[-2], q.shape[-1]
    q_pad, k_pad = tr.cdiv(q_len, 128) * 128, tr.cdiv(k_len, 128) * 128
    value_means = None
    if value_smoothing and not value_smoothing_global:
        k, v, value_means = smooth_values(k, v)
    q_input = F.pad(q, (0, 0, 0, q_pad - q_len)).contiguous()
    if q_smooth:
        q_input, mean_q = triton_group_mean(q_input)
    centered_k = F.pad(k - k.mean(dim=-2, keepdim=True), (0, 0, 0, k_pad - k_len)).contiguous()
    if value_smoothing_global:
        value, value_means = center_v_global(v)
    else:
        value = F.pad(v.transpose(-2, -1), (0, k_pad - k_len)).contiguous()
    delta = (mean_q @ centered_k.transpose(-2, -1)).contiguous() if q_smooth else None
    result = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    # Keep the query tile within a single Sage3 mean group.
    m, warps = (128, 8) if dim == 128 else (64, 4)
    n = 128
    _attention[(tr.cdiv(q_len, m), q.shape[0] * q.shape[1])](
        quantize_rows(q_input, group_size), quantize_rows(centered_k, group_size),
        quantize_rows(value, group_size), delta, result,
        value_means if value_smoothing else result,
        q_len, k_len, q_pad, k_pad, dim, m, n, p_group_size, p_normalization, value_smoothing,
        value_smoothing_global, exp_mode, q_smooth,
        num_warps=warps, num_stages=2,
    )
    return result
