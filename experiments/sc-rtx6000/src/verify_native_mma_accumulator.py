"""Compare K=64 BF16 MMA rounding to FP32 MMA with identical grouped BF16 softmax."""
import argparse
import csv
import os
from pathlib import Path

import torch
import fp4attn_cuda
import sageattn3

LENGTHS = (128, 513, 4096, 16384, 32768, 65536, 75600)

@torch.inference_mode()
def main(mode, output_dir):
    runtime = Path(os.environ["SAGE3_QUALITY_RUNTIME"]).resolve()
    for module in (fp4attn_cuda, sageattn3):
        assert runtime in Path(module.__file__).resolve().parents, module.__file__
    expected = "bf16-emulated-k64" if mode == "bf16" else "fp32"
    assert fp4attn_cuda.mma_accumulator == expected
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "kernel-control.pt"
    controls = torch.load(path, weights_only=True) if mode == "bf16" else {}
    rows = []
    for distribution, scale in (("random", 1.), ("flat_logits", .1), ("peaked_logits", 3.)):
        for length in LENGTHS:
            kwargs = dict(device="cuda", dtype=torch.bfloat16)
            qk_rng = torch.Generator(device="cuda").manual_seed(42)
            v_rng = torch.Generator(device="cuda").manual_seed(43)
            q = torch.randn((1, 2, 256, 128), generator=qk_rng, **kwargs) * scale
            k = torch.randn((1, 2, length, 128), generator=qk_rng, **kwargs) * scale
            v = torch.randn(k.shape, generator=v_rng, **kwargs)
            for label, values in (("random_v", v), ("constant_v", torch.ones_like(v))):
                key = (distribution, length, label)
                result = sageattn3.sageattn3_blackwell(
                    q, k.clone(), values, p_normalization=False, value_smoothing=False,
                    bf16_row_sum=True, tile_row_sum=True, row_sum_group_tiles=16,
                ).float().cpu()
                if mode == "fp32":
                    assert result.isfinite().all()
                    controls[key] = result
                    continue

                reference = controls[key]
                error = result - reference
                rows.append(dict(
                    distribution=distribution, k_tokens=length, values=label,
                    relative_l2_pct=100 * (error.norm() / reference.norm().clamp_min(1e-20)).item(),
                    max_abs_error=error.abs().amax().item(),
                    nonfinite_output_values=int((~result.isfinite()).sum()),
                ))
                print(rows[-1], flush=True)
    if mode == "fp32":
        torch.save(controls, path)
    else:
        with (output_dir / "attention-relative-l2.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fp32", "bf16"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.mode, args.output)
