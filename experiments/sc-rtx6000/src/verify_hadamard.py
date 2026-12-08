"""Check preservation of QK scores under the feature rotation."""

import os

import torch

from hadamard import rotate_qk_features


device = os.environ.get("HADAMARD_TEST_DEVICE", "cuda")
rng = torch.Generator(device=device).manual_seed(17)
for features in (64, 128):
    q = torch.randn(2, 19, features, device=device, generator=rng)
    k = torch.randn(2, 23, features, device=device, generator=rng)
    original = q @ k.transpose(-1, -2)
    rotated = rotate_qk_features(q) @ rotate_qk_features(k).transpose(-1, -2)
    torch.testing.assert_close(rotated, original, atol=5e-5, rtol=3e-5)
    q_bf16, k_bf16 = q.bfloat16(), k.bfloat16()
    rotated_bf16 = (rotate_qk_features(q_bf16).float() @ rotate_qk_features(k_bf16).float().transpose(-1, -2))
    original_bf16 = q_bf16.float() @ k_bf16.float().transpose(-1, -2)
    torch.testing.assert_close(rotated_bf16, original_bf16, atol=0.25, rtol=0.01)
    print(f"{device} QK scores, D={features}: passed", flush=True)
