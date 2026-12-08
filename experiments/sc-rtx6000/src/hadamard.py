"""Apply a reproducible, orthonormal Walsh–Hadamard rotation to Q and K."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(Input, Output, ROWS: tl.constexpr, D: tl.constexpr, STAGES: tl.constexpr, TILE: tl.constexpr):
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    features = tl.arange(0, D)
    address = rows[:, None] * D + features[None, :]
    # The same feature signs are shared by both operands and every token.
    signs = tl.where((tl.randint(0x53414745, features) & 1) == 0, 1.0, -1.0)
    values = tl.load(Input + address, rows[:, None] < ROWS, 0).to(tl.float32) * signs[None, :]
    for stage in tl.static_range(STAGES):
        bit = 1 << stage
        peer_index = tl.broadcast_to((features ^ bit)[None, :], (TILE, D))
        peer = tl.gather(values, peer_index, axis=1)
        values = tl.where((features[None, :] & bit) == 0, values + peer, peer - values)
    tl.store(Output + address, values * (D ** -0.5), rows[:, None] < ROWS)


def rotate_qk_features(tensor):
    """Rotate the final feature dimension and keep the input dtype."""
    features = tensor.shape[-1]
    if features not in (64, 128):
        raise ValueError("Expected Wan attention head dimension 64 or 128")
    tensor = tensor.contiguous()
    result = torch.empty_like(tensor)
    rows = tensor.numel() // features
    if rows:
        _rotate[(triton.cdiv(rows, 16),)](
            tensor, result, rows, features, features.bit_length() - 1, 16, num_warps=4,
        )
    return result


def sage3_with_hadamard(attention, query, key, value, **kwargs):
    return attention(rotate_qk_features(query), rotate_qk_features(key), value, **kwargs)
