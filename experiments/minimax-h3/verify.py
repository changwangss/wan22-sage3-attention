"""Verify the replay outputs and collect a portable CSV. No video contents are exported."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from provenance import verified_source
from presets import p512_plan, P512_OFF, p512_off_plan, E5M3, P512, V_ONLY, matrix, options, v_only_plan


def verify(path, backend, case, frames, recorded_name=None, *, seed=1101):
    source = verified_source(path, required=backend == V_ONLY)
    for rank in range(2):
        data = json.loads((path / f"rank{rank}.json").read_text())
        if any(data.get(k) != source[k] for k in ("commit", "dirty")):
            raise ValueError(f"Rank source mismatch: {path} rank {rank}")
        expected = dict(case=case, seed=seed, frames=frames, backend=recorded_name or backend,
                        rank=rank, tp=2, calls=2600)
        if any(data[k] != v for k, v in expected.items()):
            raise ValueError(f"Rank mismatch: {path} rank {rank}")
        cfg = json.loads((path / f"config-{rank}.json").read_text())
        if cfg["parallel"]["tensor_p_size"] != 2 or cfg["infer_steps"] != 50:
            raise ValueError(f"Configuration mismatch: {path}")
        if backend in E5M3 or backend in (P512, P512_OFF, V_ONLY):
            recipe = json.loads((path / f"recipe-{rank}.json").read_text())
            if any(recipe[k] != v for k, v in options(backend).items()):
                raise ValueError(f"Recipe mismatch: {path}")
        if backend == "native-bf16":
            prefix = "kernel" if recorded_name else "recipe"
            meta = json.loads((path / f"{prefix}-{rank}.json").read_text())
            if meta["mma_accumulator"] != "bf16-emulated-k64":
                raise ValueError(f"Incorrect compiled mode: {path}")
    clip = path / f"bench_{case:03d}.mp4"
    info = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                                    "-of", "json", str(clip)])
    streams = json.loads(info)["streams"]
    video, = [s for s in streams if s["codec_type"] == "video"]
    audio, = [s for s in streams if s["codec_type"] == "audio"]
    if (video["width"], video["height"], video["avg_frame_rate"],
            int(video["nb_frames"])) != (1248, 768, "24/1", frames):
        raise ValueError(f"Video mismatch: {path}")
    if (audio["codec_name"], audio["channels"], int(audio["sample_rate"])) != ("aac", 2, 32000):
        raise ValueError(f"Audio mismatch: {path}")
    if abs(float(audio["duration"]) - float(video["duration"])) >= 0.15:
        raise ValueError(f"Duration mismatch: {path}")
    return hashlib.sha256(clip.read_bytes()).hexdigest()


def collect(root, plan=matrix):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["backend", "case", "frames", "sha256", "commit", "dirty"])
    for name, case, frames in plan():
        path = root / "1101" / f"{case:03d}" / str(frames) / name
        sha = verify(path, name, case, frames)
        source = verified_source(path)
        writer.writerow([name, f"{case:03d}", frames, sha, source["commit"], source["dirty"]])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--backend", choices=[P512, V_ONLY, P512_OFF])
    args = parser.parse_args()
    collect(args.root, {P512: p512_plan, V_ONLY: v_only_plan, P512_OFF: p512_off_plan}.get(args.backend, matrix))
