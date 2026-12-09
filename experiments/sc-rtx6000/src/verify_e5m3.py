"""GPU checks for UE5M3 P normalization and value-mean restoration."""

import os
from pathlib import Path

import torch
import sageattn3
from sage3_e5m3_quality import sageattn3_e5m3


assert Path(os.environ["SAGE3_QUALITY_RUNTIME"]).resolve() in Path(sageattn3.__file__).resolve().parents
assert torch.cuda.get_device_capability() == (12, 0)
generator = torch.Generator(device="cuda").manual_seed(17)

for group_size in (16, 32):
    for features in (64, 128):
        for q_tokens, kv_tokens in ((128, 128), (257, 513)):
            query = torch.randn(2, 3, q_tokens, features, generator=generator, device="cuda", dtype=torch.bfloat16)
            key = torch.randn(2, 3, kv_tokens, features, generator=generator, device="cuda", dtype=torch.bfloat16)
            # This is exactly representable as E2M1 6 and UE5M3 1, including a padded tail.
            value = torch.full_like(key, 6.0)
            result = sageattn3_e5m3(query, key, value, group_size=group_size)
            torch.testing.assert_close(result, torch.full_like(query, 6.0), atol=0.03125, rtol=0)

            shifted = torch.full_like(key, 6.0)
            shifted[..., 0, :] = 0
            shifted[..., 1, :] = 12
            global_centered = sageattn3_e5m3(
                query, key, shifted, group_size=group_size, p_normalization=True,
                value_smoothing=True, value_smoothing_global=True,
            )
            residual_only = sageattn3_e5m3(query, key, shifted - 6, group_size=group_size)
            torch.testing.assert_close(global_centered.float(), residual_only.float() + 6, atol=0.04, rtol=0)

            # Distinct means verify the batch, head, key tile and output channel indexing.
            tiles = (kv_tokens + 127) // 128
            means = torch.randn(2, 3, tiles, features, generator=generator, device="cuda",
                                dtype=torch.bfloat16)
            value = means.repeat_interleave(128, dim=-2)[:, :, :kv_tokens].contiguous()
            # The grouping helper keeps sequence order when fewer than 1024 keys are present.
            query.zero_()
            key.zero_()
            result = sageattn3_e5m3(query, key, value, group_size=group_size, value_smoothing=True)
            expected = value.float().mean(dim=-2, keepdim=True).to(value.dtype).expand_as(result)
            torch.testing.assert_close(result, expected, atol=0.008, rtol=0.008)
            print(f"group_size={group_size}, head_dim={features}, Q={q_tokens}, KV={kv_tokens}: all invariants passed", flush=True)
