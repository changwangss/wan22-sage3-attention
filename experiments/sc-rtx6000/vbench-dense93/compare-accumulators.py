"""Pair the same-prompt FP32 and BF16 accumulator outputs."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import fmean
import subprocess

def read_scores(root, count):
    prefix = "" if count == 93 else "smoke-" if count == 1 else f"first{count}-"
    with (root / f"{prefix}scores.csv").open() as file:
        return {row["id"]: row for row in csv.DictReader(file)}

def ssim(reference, candidate):
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-threads", "2", "-i", str(reference), "-threads", "2",
         "-i", str(candidate), "-filter_complex_threads", "1", "-lavfi", "ssim", "-an", "-f", "null", "-"],
        check=True, capture_output=True, text=True,
    )
    return float(re.search(r"SSIM .*? All:([\d.]+)", result.stderr)[1])

def main(args):
    roots = (args.fp32, args.bf16)
    manifests = [json.loads((root / "original/generation.json").read_text()) for root in roots]
    for manifest, mode in zip(manifests, ("fp32", "bf16-emulated-k64")):
        assert manifest["mma_accumulator"] == {"qk": mode, "pv": mode, "pv_cross_tile": "fp32"}
        assert manifest["softmax_exp_mode"] == manifest["row_sum_dtype"] == "bf16"
        assert manifest["row_sum_group_tiles"] == 16
    excluded = {"mma_accumulator", "native_attention_binary_sha256"}
    assert {k: v for k, v in manifests[0].items() if k not in excluded} == {
        k: v for k, v in manifests[1].items() if k not in excluded}

    scores = [read_scores(root, args.limit) for root in roots]
    ids = [f"{i:03}" for i in range(1, args.limit + 1)]
    assert all(set(score) == set(ids) for score in scores)
    rows = []
    for sample in ids:
        reference, candidate = (score[sample] for score in scores)
        assert reference["prompt"] == candidate["prompt"]
        a, b = (float(row["imaging_quality"]) for row in (reference, candidate))
        videos = [root / "original/videos" / f"{sample}.mp4" for root in roots]
        rows.append(dict(id=sample, prompt=reference["prompt"], fp32_mma_iq=a, bf16_mma_iq=b,
                         iq_delta=b-a, ssim_vs_fp32_mma=ssim(*videos)))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "paired.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {key: fmean(row[key] for row in rows) for key in list(rows[0])[2:]}
    (args.output / "summary.json").write_text(json.dumps(dict(n=len(rows), mean=summary), indent=2) + "\n")
    print(summary)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32", type=Path, required=True)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--limit", type=int, choices=range(1, 94), default=93)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
