"""Plan the clips or execute one with torchrun. Inputs stay on the host."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from provenance import snapshot
from presets import p512_plan, P512_OFF, p512_off_plan, MAIN, EXTRA, P512, V_ONLY, build, matrix, v_only_plan


def config(base, frames, cache):
    cfg = json.loads(base.read_text())
    cfg.update(size=[768, 1248], num_frames=frames, fps=24, infer_steps=50,
               use_adaln_cache=True, adaln_cache_dir=str(cache.resolve()),
               attn_type="sage_attn3", rms_type="torch_native", cpu_offload=False,
               offload_granularity="model", parallel={"tensor_p_size": 2},
               text_encoder_tensor_parallel=True, text_encoder_host_pinned=False,
               vae_decode_parallel=True)
    return cfg


def generate(args, prompt, cfg, out, *, seed=1101):
    import torch

    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or torch.cuda.device_count() != 2:
        raise RuntimeError("Run two ranks with exactly two visible GPUs")
    torch.cuda.set_device(rank)
    if torch.cuda.get_device_capability(rank) != (12, 0):
        raise RuntimeError("This experiment targets SM120")
    os.environ.update(PLATFORM="cuda", DTYPE="BF16", SENSITIVE_LAYER_DTYPE="BF16")
    kernel, settings = build(args.backend, args.sage_repo, args.runtime)
    print("Loaded recipe", rank, settings, flush=True)
    import lightx2v.infer as cli
    import importlib
    attention = importlib.import_module("lightx2v.common.ops.attn.sage_attn")

    calls = 0

    def measured(q, k, v, **kwargs):
        nonlocal calls
        if q.shape[1] != 28 or q.shape[-1] != 128 or q.dtype != torch.bfloat16:
            raise RuntimeError(f"Unexpected TP layout: {q.shape}, {q.dtype}")
        calls += 1
        # Bound int32 offsets into the Q-mean correction buffer on long clips.
        # Match the seven-head batches used for the P512 replay.
        if args.backend in (P512, P512_OFF) and q.shape[2] > 1000:
            heads = 7
        elif args.backend != "bf16" and ((q.shape[2]+127)//128)**2 * 128 * 28 >= 2**31:
            heads = 14
        else:
            return kernel(q, k, v, **kwargs)
        chunks = zip(*(x.split(heads, dim=1) for x in (q, k, v)))
        return torch.cat([kernel(*part, **kwargs) for part in chunks], dim=1)

    original = cli.build_runner

    def build_runner(runner_config):
        runner = original(runner_config)
        encode = runner.run_text_encoder

        def encode_and_release(*a, **kw):
            result = encode(*a, **kw)
            encoder = runner.text_encoders[0]
            encoder.unload_text_encoder()
            encoder.unload_vision_encoder()
            return result

        runner.run_text_encoder = encode_and_release
        decode = runner.run_vae_decoder

        def save_and_decode(video, audio):
            if rank == 0:
                torch.save((video.cpu(), audio.cpu()), out / "latents.pt")
            return decode(video, audio)

        runner.run_vae_decoder = save_and_decode
        return runner

    attention.sageattn3_blackwell = measured
    cli.build_runner = build_runner
    video = out / f"bench_{args.case:03d}.mp4"
    out.mkdir(parents=True, exist_ok=True)
    if video.exists() or (out / f"rank{rank}.json").exists():
        raise FileExistsError(f"Use a fresh output directory: {out}")
    source = snapshot()
    print("Source", rank, source, flush=True)
    (out / f"source-{rank}.json").write_text(json.dumps(source, indent=2))
    path = out / f"config-{rank}.json"
    path.write_text(json.dumps(cfg, indent=2))
    (out / f"recipe-{rank}.json").write_text(json.dumps(settings, indent=2))
    sys.argv = ["lightx2v.infer", "--model_cls", "minimax_h3", "--model-variant", "fl2av",
                "--task", "t2av", "--model_path", str(args.model), "--config_json", str(path),
                "--prompt", prompt, "--seed", str(seed), "--save_result_path", str(video)]
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    cli.main()
    torch.cuda.synchronize()
    stats = dict(case=args.case, seed=seed, frames=args.frames, backend=args.backend,
                 rank=rank, tp=2, calls=calls, seconds=time.monotonic()-start,
                 peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    if calls != 2600 or (rank == 0 and not video.is_file()):
        raise RuntimeError(f"Check output and attention dispatch: {stats}")
    stats["commit"] = source["commit"]
    stats["dirty"] = source["dirty"]
    (out / f"rank{rank}.json").write_text(json.dumps(stats, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=MAIN + EXTRA + (V_ONLY, P512_OFF,))
    p.add_argument("--case", type=int)
    p.add_argument("--frames", type=int)
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--base", type=Path)
    p.add_argument("--prompts", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--sage-repo", type=Path)
    p.add_argument("--runtime", type=Path)
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    plan = {P512: p512_plan, V_ONLY: v_only_plan, P512_OFF: p512_off_plan}.get(args.backend, matrix)
    if not args.run and args.case is None and args.frames is None:
        for name, case, frames in plan():
            if args.backend and args.backend != name:
                continue
            print(name, f"{case:03d}", frames)
        return
    if (args.backend, args.case, args.frames) not in plan():
        p.error("Select a row from the plan printed by run.py")
    if not all((args.base, args.prompts, args.cache)):
        p.error("Supply --base, --prompts and --cache")
    records = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    prompt, = [r["prompt"] for r in records if r["id"] == args.case]
    cfg = config(args.base, args.frames, args.cache)
    out = args.out / "1101" / f"{args.case:03d}" / str(args.frames) / args.backend
    if not args.run:
        print(json.dumps(cfg, indent=2))
        print(out)
        return
    if not args.model or not args.model.is_dir():
        p.error("Supply --model with local weights")
    shifts = f"fl2av_50steps_shift_{cfg['video_flow_shift']}_{cfg['audio_flow_shift']}"
    if not (args.cache / "minimax_h3" / shifts / "adaln_cache.safetensors").exists():
        p.error("Prepare the 50-step AdaLN cache before launching both ranks")
    generate(args, prompt, cfg, out)


if __name__ == "__main__":
    main()
