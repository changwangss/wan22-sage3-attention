"""Reproduce the Native Sage3 low-precision row-sum length sweep on SM120."""
import csv
import sys

import torch
from sageattn3 import sageattn3_blackwell


def attention(q, k, v, mode, low, tile):
    return sageattn3_blackwell(q, k.clone(), v, p_normalization=False, value_smoothing=False,
                              tf32_exp=mode == "tf32", bf16_row_sum=low and mode == "bf16",
                              tf32_row_sum=low and mode == "tf32", tile_row_sum=tile)


def relative_l2(output, reference):
    return ((output.float() - reference.float()).norm() / reference.float().norm()).item()


@torch.no_grad()
def main():
    assert torch.cuda.get_device_capability() == (12, 0)
    writer = csv.writer(sys.stdout)
    writer.writerow(("distribution", "k_tokens", "values", "exp", "sequential_relative_l2", "tile_relative_l2"))
    for distribution, scale in (("random", 1.0), ("flat_logits", 0.1), ("peaked_logits", 3.0)):
        for n in (128, 512, 1024, 4096, 16384, 32768, 65536, 75600):
            generator = torch.Generator(device="cuda").manual_seed(42)
            q = torch.randn((1, 2, 256, 128), device="cuda", dtype=torch.bfloat16, generator=generator) * scale
            k = torch.randn((1, 2, n, 128), device="cuda", dtype=torch.bfloat16, generator=generator) * scale
            vg = torch.Generator(device="cuda").manual_seed(43)
            v = torch.randn(k.shape, device="cuda", dtype=torch.bfloat16, generator=vg)
            for label, values in (("random_v", v), ("constant_v", torch.ones_like(v))):
                for mode in ("bf16", "tf32"):
                    reference = attention(q, k, values, mode, False, False)
                    sequential = attention(q, k, values, mode, True, False)
                    tile = attention(q, k, values, mode, True, True)
                    writer.writerow((distribution, n, label, mode, relative_l2(sequential, reference),
                                     relative_l2(tile, reference)))


if __name__ == "__main__":
    main()
