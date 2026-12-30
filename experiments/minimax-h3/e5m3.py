"""SM120 NVFP4 E5M3 with grouped BF16 sums and BF16-emulated K64."""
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
def _rn(x):
    return x.to(tl.bfloat16).to(tl.float32)


@tr.jit
def _dot_k64(a, b, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    # Hardware BF16 x BF16 -> FP32. Carry rounded C into the next K64.
    if K == 64:
        result = _rn(tl.dot(a, b))
    else:
        tl.static_assert(K == 128)
        a0, a1 = tl.split(a.reshape(M, 2, 64).permute(0, 2, 1))
        b0, b1 = tl.split(b.reshape(2, 64, N).permute(1, 2, 0))
        c = _rn(tl.dot(a0, b0))
        result = _rn(tl.dot(a1, b1, c))
    return result


@tr.jit
def _serial_sum(x, acc, M: tl.constexpr, L: tl.constexpr):
    # Statically split the 32 columns of each logical lane in order.
    if L == 1:
        result = _rn(acc + x.reshape(M, 4).to(tl.float32))
    else:
        lo, hi = tl.split(x.reshape(M, 4, 2, L // 2).permute(0, 1, 3, 2))
        part = _serial_sum(lo, acc, M, L // 2)
        result = _serial_sum(hi, part, M, L // 2)
    return result


@tr.jit
def _tile_mass(p, M: tl.constexpr):
    # Four logical lanes, each taking eight values per 32-column strip.
    lanes = p.reshape(M, 4, 4, 8).permute(0, 2, 1, 3).reshape(M, 4, 32)
    return _serial_sum(lanes, tl.full((M, 4), 0., tl.float32), M, 32)


@tr.jit
def _finish_mass(total, M: tl.constexpr):
    even, odd = tl.split(total.reshape(M, 2, 2))
    left, right = tl.split(_rn(even + odd))
    return _rn(left + right)


@tr.jit
def _attention(
    Q, K, V, Delta, Out, ValueMeans,
    Q_LEN: tl.constexpr, K_LEN: tl.constexpr, Q_PAD: tl.constexpr, K_PAD: tl.constexpr,
    D: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
    GROUP: tl.constexpr, P_NORMALIZATION: tl.constexpr, VALUE_SMOOTH: tl.constexpr,
    VALUE_GLOBAL_MEAN: tl.constexpr,
    EXP_MODE: tl.constexpr, Q_SMOOTH: tl.constexpr,
):
    block = tl.program_id(0)
    head = tl.program_id(1)
    rows = block * M + tl.arange(0, M)
    cols = tl.arange(0, N)
    dim = tl.arange(0, D)
    # C and F only. Load the two contiguous K64 operands directly for QK and PV.
    fast_k64: tl.constexpr = D == 128 and not P_NORMALIZATION and (VALUE_GLOBAL_MEAN != Q_SMOOTH)
    if fast_k64:
        half = tl.arange(0, 64)
        qp = Q + head * Q_PAD * D + rows[:, None] * D + half[None, :]
        q0 = tl.load(qp)
        q1 = tl.load(qp + 64)
        kp = K + head * K_PAD * D + cols[None, :] * D + half[:, None]
        vp = V + head * K_PAD * D + half[:, None] + dim[None, :] * K_PAD
    else:
        q_offset = head * Q_PAD * D + rows[:, None] * D + dim[None, :]
        q = tl.load(Q + q_offset)
        k_ptr = K + head * K_PAD * D + cols[None, :] * D + dim[:, None]
        v_ptr = V + head * K_PAD * D + cols[:, None] + dim[None, :] * K_PAD
    if Q_SMOOTH:
        delta_ptr = Delta + (head * (Q_PAD // 128) + block * M // 128) * K_PAD + cols
    maximum = tl.full((M,), -float("inf"), tl.float32)
    total = tl.full((M, 4), 0., tl.float32)
    group = tl.full((M, 4), 0., tl.float32)
    tl.static_assert(N == 128 and VALUE_SMOOTH == VALUE_GLOBAL_MEAN)
    if VALUE_GLOBAL_MEAN and not P_NORMALIZATION:
        # V-only needs the mass of the reconstructed weights to undo centering.
        quant_total = tl.full((M, 4), 0., tl.float32)
        quant_group = tl.full((M, 4), 0., tl.float32)
    output = tl.full((M, D), 0, tl.float32)

    # Traverse the same direction as Sage3's online softmax.
    for tile in range(tl.cdiv(K_LEN, N) - 1, -1, -1):
        offset = tile * N
        if fast_k64:
            k0 = tl.load(kp + offset * D)
            k1 = tl.load(kp + offset * D + 64)
            v0 = tl.load(vp + offset)
            v1 = tl.load(vp + offset + 64)
            logits = _rn(tl.dot(q1, k1, _rn(tl.dot(q0, k0))))
        else:
            k = tl.load(k_ptr + offset * D)
            v = tl.load(v_ptr + offset)
            logits = _dot_k64(q, k, M, D, N)
        if Q_SMOOTH:
            correction = tl.load(delta_ptr + offset).to(tl.float32)
            logits += correction[None, :]
        logits *= D ** -0.5
        logits = tl.where(cols[None, :] + offset < K_LEN, logits, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(logits, 1))
        previous = _softmax_exp(maximum - new_max, EXP_MODE)
        probabilities = _softmax_exp(logits - new_max[:, None], EXP_MODE)

        # Reconstruct E2M1 probabilities for the PV product.
        p = probabilities.reshape(M, N // GROUP, GROUP)
        p_scale = tl.max(p, axis=2)
        p_multiplier = tl.where(p_scale > 0, 6.0 / p_scale, 0.0)
        rounded_scale = ue5m3_round(p_scale * 114688.0)
        p = e2m1_round(p * p_multiplier[:, :, None]) * (rounded_scale[:, :, None] * (1.0 / (114688.0 * 6.0)))
        p_bf16 = p.reshape(M, N).to(tl.bfloat16)
        if P_NORMALIZATION:
            mass = _tile_mass(p_bf16, M)
        else:
            if fast_k64:
                mass = _tile_mass_bf16(probabilities, M)
            else:
                mass = _tile_mass(probabilities, M)
            if VALUE_GLOBAL_MEAN:
                if fast_k64:
                    reconstructed = _tile_mass_bf16(p_bf16, M)
                else:
                    reconstructed = _tile_mass(p_bf16, M)
                quant_total = _rn(quant_total * previous[:, None])
                quant_group = _rn(_rn(quant_group * previous[:, None]) + reconstructed)
                if (tl.cdiv(K_LEN, N) - tile) % 16 == 0:
                    quant_total = _rn(quant_total + quant_group)
                    quant_group = tl.full((M, 4), 0., tl.float32)
        total = _rn(total * previous[:, None])
        group = _rn(_rn(group * previous[:, None]) + mass)
        if (tl.cdiv(K_LEN, N) - tile) % 16 == 0:
            total = _rn(total + group)
            group = tl.full((M, 4), 0., tl.float32)
        # Only the inner PV dot is K64 rounded. Online tile merge stays FP32.
        if fast_k64:
            p0, p1 = tl.split(p_bf16.reshape(M, 2, 64).permute(0, 2, 1))
            update = _rn(tl.dot(p1, v1, _rn(tl.dot(p0, v0))))
        else:
            update = _dot_k64(p_bf16, v, M, N, D)
        output = output * previous[:, None] + update
        maximum = new_max

    out_offset = head * Q_LEN * D + rows[:, None] * D + dim[None, :]
    denominator = _finish_mass(_rn(total + group), M)
    output = output / denominator[:, None]
    if VALUE_GLOBAL_MEAN:
        mu = tl.load(ValueMeans + head * D + dim)
        if P_NORMALIZATION:
            output += mu[None, :]
        else:
            quant_mass = _finish_mass(_rn(quant_total + quant_group), M)
            output += (quant_mass / denominator)[:, None] * mu[None, :]
    tl.store(Out + out_offset, output, rows[:, None] < Q_LEN)


@tr.jit
def _serial_sum_bf16(x, acc, M: tl.constexpr, L: tl.constexpr):
    # Statically split the 32 columns of each logical lane in order.
    if L == 1:
        result = tl.inline_asm_elementwise(
            "add.rn.bf16 $0, $1, $2;", "=h,h,h",
            [acc, x.reshape(M, 4)], dtype=tl.bfloat16, is_pure=True, pack=1)
    else:
        lo, hi = tl.split(x.reshape(M, 4, 2, L // 2).permute(0, 1, 3, 2))
        part = _serial_sum_bf16(lo, acc, M, L // 2)
        result = _serial_sum_bf16(hi, part, M, L // 2)
    return result


@tr.jit
def _tile_mass_bf16(p, M: tl.constexpr):
    # Four logical lanes, each taking eight values per 32-column strip.
    lanes = p.to(tl.bfloat16).reshape(M, 4, 4, 8).permute(0, 2, 1, 3).reshape(M, 4, 32)
    return _serial_sum_bf16(lanes, tl.full((M, 4), 0., tl.bfloat16), M, 32).to(tl.float32)


@tr.jit
def _attention_p512(
    Q, K, V, Delta, Out, ValueMeans,
    Q_LEN: tl.constexpr, K_LEN: tl.constexpr, Q_PAD: tl.constexpr, K_PAD: tl.constexpr,
    D: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
    GROUP: tl.constexpr, P_NORMALIZATION: tl.constexpr, VALUE_SMOOTH: tl.constexpr,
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
    total = tl.full((M, 4), 0., tl.float32)
    group = tl.full((M, 4), 0., tl.float32)
    tl.static_assert(M == 32 and N == 128 and GROUP == 16)
    tl.static_assert(P_NORMALIZATION and VALUE_SMOOTH and VALUE_GLOBAL_MEAN)
    output = tl.full((M, D), 0, tl.float32)

    # Retain four score tiles and consume in original reverse order.
    nt = tl.cdiv(K_LEN, N)
    for window in range(tl.cdiv(K_LEN, 512) - 1, -1, -1):
        scores = ()
        gmax = tl.full((M,), -float("inf"), tl.float32)
        for i in tl.static_range(4):
            tile = 4 * window + (3 - i)
            # A padded tile loads only in-bounds data and has zero probability.
            offset = tl.minimum(tile, nt - 1) * N
            k = tl.load(k_ptr + offset * D)
            logits = _dot_k64(q, k, M, D, N)
            if Q_SMOOTH:
                correction = tl.load(delta_ptr + offset).to(tl.float32)
                logits += correction[None, :]
            scores += (logits,)
            logits *= D ** -0.5
            logits = tl.where(cols[None, :] + tile * N < K_LEN, logits, -float("inf"))
            gmax = tl.maximum(gmax, tl.max(logits, 1))
        new_max = tl.maximum(maximum, gmax)
        previous = _softmax_exp(maximum - new_max, EXP_MODE)
        p_scale = _softmax_exp(gmax - new_max, EXP_MODE)[:, None]
        p_multiplier = tl.where(p_scale > 0, 6.0 / p_scale, 0.0)
        rounded_scale = ue5m3_round(p_scale * 114688.0)
        for i in tl.static_range(4):
            tile = 4 * window + (3 - i)
            offset = tl.minimum(tile, nt - 1) * N
            v = tl.load(v_ptr + offset)
            # Mirror the SM120 reference PTX. Lanes covering complete
            # 8-column MMA fragments in the shortest tile use FMA.
            raw = scores[i]
            factor = tl.full((M, N), D ** -0.5, tl.float32)
            bias = tl.broadcast_to(-new_max[:, None], (M, N))
            mul = tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $2;", "=f,f,f", [raw, factor],
                dtype=tl.float32, is_pure=True, pack=1,
            )
            fused = tl.fma(raw, factor, bias)
            full_cols = ((K_LEN - 1) % N + 1) // 8 * 8
            logits = tl.where(cols[None, :] < full_cols, fused, mul + bias)
            logits = tl.where(cols[None, :] + tile * N < K_LEN, logits, -float("inf"))
            p = _softmax_exp(logits, EXP_MODE).reshape(M, 1, N)
            p = e2m1_round(p * p_multiplier[:, :, None]) * (rounded_scale[:, :, None] * (1.0 / (114688.0 * 6.0)))
            p_bf16 = p.reshape(M, N).to(tl.bfloat16)
            mass = _tile_mass_bf16(p_bf16, M)
            if i == 0:
                total = _rn(total * previous[:, None])
                group = _rn(_rn(group * previous[:, None]) + mass)
                output = output * previous[:, None] + _dot_k64(p_bf16, v, M, N, D)
            else:
                group = _rn(group + mass)
                output = output + _dot_k64(p_bf16, v, M, N, D)
            if (nt - tile) % 16 == 0:
                total = _rn(total + group)
                group = tl.full((M, 4), 0., tl.float32)
        maximum = new_max

    out_offset = head * Q_LEN * D + rows[:, None] * D + dim[None, :]
    denominator = _finish_mass(_rn(total + group), M)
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
    q, k, v, *, group_size, p_normalization=False, value_smoothing=False,
    value_smoothing_global=False, is_causal=False, exp_mode="bf16", q_smooth=True,
    row_sum_dtype="bf16", row_sum_reduction="tile128", row_sum_group_tiles=16,
    mma_accumulator="bf16-emulated-k64", pg=16,
):
    """Dense BF16 B,H,S,D input, using E2M1/UE5M3 rounding for Q/K/P/V."""
    if (exp_mode, row_sum_dtype, row_sum_reduction, row_sum_group_tiles, mma_accumulator) != (
            "bf16", "bf16", "tile128", 16, "bf16-emulated-k64"):
        raise ValueError("This experimental kernel only supports BF16 exp, grouped BF16 sums and BF16 K64")
    if value_smoothing != value_smoothing_global or (p_normalization and not value_smoothing):
        raise ValueError("Use plain attention, global +V, or +P with global +V")
    if group_size != 16:
        raise ValueError("Expected group_size 16")
    if pg not in (16, 512) or (pg == 512 and not p_normalization):
        raise ValueError("P groups must be 16 or 512. P512 requires +P and global +V")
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
    import torch.nn.functional as F
    from sageattn3.api import triton_group_mean

    q_len, k_len, dim = q.shape[-2], k.shape[-2], q.shape[-1]
    q_pad, k_pad = tr.cdiv(q_len, 128) * 128, tr.cdiv(k_len, 128) * 128
    value_means = None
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
    kernel, stages = _attention, 2
    if pg == 512:
        kernel, m, warps, stages = _attention_p512, 32, 4, 1
    elif dim == 128 and not p_normalization and (value_smoothing_global != q_smooth):
        stages = 1
    kernel[(tr.cdiv(q_len, m), q.shape[0] * q.shape[1])](
        quantize_rows(q_input, group_size), quantize_rows(centered_k, group_size),
        quantize_rows(value, group_size), delta, result,
        value_means if value_smoothing else result,
        q_len, k_len, q_pad, k_pad, dim, m, n, group_size, p_normalization, value_smoothing,
        value_smoothing_global, exp_mode, q_smooth,
        num_warps=warps, num_stages=stages,
    )
    return result
