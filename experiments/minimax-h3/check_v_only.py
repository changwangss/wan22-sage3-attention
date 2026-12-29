"""SM120 checks for F. Exercise the public preset and both grouped BF16 sums."""
import torch

from presets import V_ONLY, build


@torch.inference_mode()
def main():
    kernel, cfg = build(V_ONLY)
    assert cfg["value_smoothing_global"] and not cfg["q_smooth"]
    assert cfg["pg"] == 16 and not cfg["p_normalization"]
    # One group with two valid keys. Centered K = [+8, -8] in feature 0.
    # K QDQ uses the E5M3 scale for 8/6. A zero V residual isolates mean restoration.
    from e5m3 import quantize_rows
    for n in (2, 513, 2049):
        q = torch.zeros(1, 2, 3, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.zeros(1, 2, n, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.ones_like(k)
        v[:, 1] = -2
        if n == 2:
            q[..., 0] = 1
            k[:, :, 0, 0] = 8
            k[:, :, 1, 0] = -8
        out = kernel(q, k, v)
        assert torch.isfinite(out).all()
        if n == 2:
            # The max weight is 1. Its companion rounds to 1.5 / 6 in E2M1.
            qd = quantize_rows(q.clone(), 16).float()
            kd = quantize_rows(k.clone(), 16).float()
            logits = (qd @ kd.transpose(-2, -1)) / (128 ** 0.5)
            scaled = ((logits - logits.amax(-1, keepdim=True)) * 1.4426950408889634).bfloat16()
            prob = torch.exp2(scaled.float()).bfloat16()
            assert ((prob[..., 1] > 1.25 / 6) & (prob[..., 1] < 1.75 / 6)).all()
            ratio = 1.25 / prob.sum(-1, keepdim=True, dtype=torch.bfloat16).float()
            expected = (ratio * v[:, :, :1].float()).bfloat16().expand_as(out)
            assert not torch.equal(expected, v[:, :, :1].expand_as(out))
        else:
            # Flat logits. Padded keys must not contribute, including across 16 tiles.
            expected = v[:, :, :1].expand_as(out)
        assert torch.equal(out, expected), (n, out[0, 0, 0, 0], expected[0, 0, 0, 0])
        print("PASS V-only mean correction", n)


if __name__ == "__main__":
    main()
