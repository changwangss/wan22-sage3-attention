"""Run the Native Sage3 grouped-row-sum Wan2.2 dense93 benchmark."""
import argparse
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
INC = Path(os.environ.get("DENSE93_INC", Path.home() / "neural-compressor-vbench"))
sys.path.insert(0, str(INC / "benchmark/vbench"))
from benchmark import NEGATIVE_PROMPT, atomic_json, normalize_output, sha256

CASES = ("original",)
PROMPTS = HERE / "prompts.json"
SELECTED10 = ("017", "018", "032", "033", "034", "036", "040", "079", "089", "090")
SEED = 42
WIDTH, HEIGHT, FRAMES, FPS = 1280, 720, 81, 16
METRIC = "imaging_quality"


def jobs():
    data = json.loads(PROMPTS.read_text())
    rows = data["prompts"]
    if [r["id"] for r in rows] != [f"{i:03d}" for i in range(1, 94)]:
        raise ValueError("Expected all 93 prompts in issue-comment order")
    if len({r["prompt"] for r in rows}) != 93:
        raise ValueError("Expected 93 distinct exact prompt strings")
    return rows


def attention_config(case):
    options = {"default": {"backend": "CUDNN_ATTN"}}
    if case != "bf16":
        options["per_role"] = {"self": {"backend": "SAGE_ATTN_3"}}
    return options


def video_ok(path):
    if not path.is_file():
        return False
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-xerror", "-threads", "2", "-i", str(path),
         "-map", "0:v:0", "-an", "-f", "null", "-", "-progress", "pipe:1"],
        capture_output=True, text=True, timeout=120,
    )
    stream = next((line for line in result.stderr.splitlines() if "Video:" in line), "")
    frames = re.findall(r"^frame=(\d+)$", result.stdout, re.M)
    return (
        result.returncode == 0 and result.stdout.rstrip().endswith("progress=end")
        and bool(frames) and int(frames[-1]) == FRAMES
        and bool(re.search(rf"\b{WIDTH}x{HEIGHT}\b", stream))
        and bool(re.search(rf"\b{FPS}(?:\.0+)? fps\b", stream))
    )


def generation_protocol(case, model, negative):
    launcher = HERE.parent / "src"
    native = case == "original"
    row_sum_dtype = os.environ.get("SAV3_ROW_SUM_DTYPE")
    if not native or row_sum_dtype not in {"bf16", "tf32"}:
        raise RuntimeError("This campaign requires Native Sage3 with low precision tile row sum.")
    if os.environ.get("SAV3_ROW_SUM_REDUCTION") != "tile128":
        raise RuntimeError("Set SAV3_ROW_SUM_REDUCTION=tile128")
    native_exp = os.environ.get("SAV3_NATIVE_EXP_MODE", "bf16")
    if native_exp != ("tf32-rounded" if row_sum_dtype == "tf32" else "bf16"):
        raise RuntimeError("Use the same precision for exp and row sum in this experiment")
    source = Path(os.environ["SAGE3_NATIVE_SOURCE"])
    protocol = dict(
        case=case, model=str(model.resolve()), prompts_sha256=sha256(PROMPTS),
        vllm_omni=importlib.metadata.version("vllm-omni"), vllm=importlib.metadata.version("vllm"),
        seed=SEED, width=WIDTH, height=HEIGHT, frames=FRAMES, fps=FPS, steps=40,
        guidance_scale=4.0, guidance_scale_2=3.0, flow_shift=5.0, boundary_ratio=0.875,
        negative_prompt=negative, ulysses_degree=4, tensor_parallel_size=1, ring_degree=1,
        enforce_eager=True, cache_backend=None, attention=attention_config(case),
        block_size=16, linear_dtype="bf16", softmax_exp_mode="tf32-rounded" if row_sum_dtype == "tf32" else "bf16",
        row_sum_dtype=row_sum_dtype, row_sum_reduction="tile128-grouped",
        row_sum_group_tiles=int(os.environ["SAV3_ROW_SUM_GROUP_TILES"]),
        native_softmax_source_sha256=sha256(source / "sageattention3_blackwell/sageattn3/blackwell/softmax_fused.h"),
        self_attention="native_sage3_fp4" if native else "nvfp4plus_ue5m3_triton",
        p_normalization=False, v_smooth=False, kv_reorder=False, qk_hadamard=False,
        launcher_hashes={name: sha256(launcher / name)
                         for name in ("run_wan.py", "hadamard.py", "sage3_e5m3_quality.py")},
    )
    if linear_backend := os.environ.get("DENSE93_LINEAR_BACKEND"):
        protocol["linear_backend"] = linear_backend
    if expected_mode := os.environ.get("SAV3_EXPECT_MMA_ACCUMULATOR"):
        import fp4attn_cuda

        actual = fp4attn_cuda.mma_accumulator
        if expected_mode not in {"fp32", "bf16-emulated-k64"} or actual != expected_mode:
            raise RuntimeError(f"Expected MMA accumulator {expected_mode!r}, got {actual!r}")
        binary = Path(fp4attn_cuda.__file__).resolve()
        if Path(os.environ["SAGE3_QUALITY_RUNTIME"]).resolve() not in binary.parents:
            raise RuntimeError(f"Unexpected attention binary: {binary}")
        protocol["mma_accumulator"] = {"qk": actual, "pv": actual, "pv_cross_tile": "fp32"}
        protocol["native_attention_binary_sha256"] = sha256(binary)
        protocol["sageattention_commit"] = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    return protocol


def generate(args, rows):
    from diffusers.utils import export_to_video
    import torch
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    if torch.cuda.device_count() != 4:
        raise RuntimeError("Generation requires exactly four visible CUDA devices")
    case = args.case
    if case != "bf16" and os.environ.get("SAGE3_QUALITY_VARIANT") != case:
        raise RuntimeError("Launch the attention variant via run.sh and run_wan.py")
    model = Path(os.environ["MODEL"])
    negative = NEGATIVE_PROMPT
    protocol = generation_protocol(case, model, negative)
    root = args.output / case
    videos = root / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    record = root / "generation.json"
    if record.exists():
        if json.loads(record.read_text()) != protocol:
            raise RuntimeError(f"Generation settings differ from {record}. Use a fresh output directory.")
    else:
        if any(videos.glob("*.mp4")):
            raise RuntimeError(f"Missing generation settings for existing videos in {videos}")
        atomic_json(record, protocol)
    pending = [row for row in rows if not video_ok(videos / f"{row['id']}.mp4")]
    if not pending:
        print(f"{case}: all selected videos are already valid", flush=True)
        return
    engine_options = {}
    if "linear_backend" in protocol:
        engine_options["linear_backend"] = protocol["linear_backend"]
    engine = Omni(
        model=str(model), boundary_ratio=0.875, flow_shift=5.0, enforce_eager=True,
        ulysses_degree=4, tensor_parallel_size=1, ring_degree=1,
        cache_backend=None, diffusion_attention_config=attention_config(case),
        init_timeout=int(os.environ.get("SAV3_INIT_TIMEOUT", 2400)),
        stage_init_timeout=int(os.environ.get("SAV3_STAGE_INIT_TIMEOUT", 2400)),
        **engine_options,
    )
    try:
        for row in pending:
            start = time.perf_counter()
            output = videos / f"{row['id']}.mp4"
            staged = videos / f".{row['id']}.partial.mp4"
            print(f"{case} START {row['id']}", flush=True)
            result = engine.generate(
                {"prompt": row["prompt"], "negative_prompt": negative, "modalities": ["video"]},
                OmniDiffusionSamplingParams(
                    width=WIDTH, height=HEIGHT, num_frames=FRAMES, fps=FPS, frame_rate=FPS,
                    num_inference_steps=40, guidance_scale=4.0, guidance_scale_2=3.0,
                    generator=torch.Generator(device="cuda").manual_seed(SEED),
                ),
            )
            export_to_video(normalize_output(result), str(staged), fps=FPS)
            del result
            if not video_ok(staged):
                raise RuntimeError(f"Invalid output for {case} prompt {row['id']}")
            staged.replace(output)
            print(f"{case} DONE {row['id']} {time.perf_counter()-start:.1f}s", flush=True)
    finally:
        engine.close()


def scores(raw, rows):
    _, details = raw[METRIC]
    result = {Path(row["video_path"]).name: float(row["video_results"]) for row in details}
    if (len(details) != len(rows) or set(result) != {f"{r['id']}.mp4" for r in rows}
            or not all(math.isfinite(value) for value in result.values())):
        raise RuntimeError("Expected one finite imaging_quality score for each video")
    return result


def evaluate(args, rows):
    from collections import OrderedDict
    extras = os.environ.get("DENSE93_EVAL_EXTRAS")
    if extras:
        sys.path.append(extras)
    import torch
    import vbench
    from vbench import VBench

    aggregate = {}
    suffix = "-selected10" if args.subset else "-smoke" if args.limit == 1 else (
        f"-first{args.limit}" if args.limit not in (None, 93) else "")
    for case in CASES:
        root = args.output / case
        folder = root / "videos"
        expected = {f"{r['id']}.mp4": r["prompt"] for r in rows}
        available = {p.name for p in folder.iterdir()}
        if not (root / "generation.json").is_file() or not expected.keys() <= available:
            raise RuntimeError(f"Expected all {len(rows)} selected videos in {folder}")
        if not suffix and set(expected) != available:
            raise RuntimeError(f"Expected only the {len(rows)} dense93 videos in {folder}")
        if not all(video_ok(folder / file) for file in expected):
            raise RuntimeError(f"Invalid video format in {folder}")
        out = root / f"evaluation{suffix}"
        out.mkdir(exist_ok=True)
        if suffix:
            view = out / "videos"
            view.mkdir(exist_ok=True)
            for file in expected:
                link = view / file
                if not link.is_symlink():
                    link.symlink_to(folder / file)
                if link.resolve() != (folder / file).resolve():
                    raise RuntimeError(f"Unexpected evaluation link: {link}")
            if {p.name for p in view.iterdir()} != set(expected):
                raise RuntimeError(f"Unexpected files in evaluation view {view}")
            folder = view
        scorer = VBench(
            torch.device("cuda"), str(Path(vbench.__file__).parent / "VBench_full_info.json"), str(out),
        )
        with torch.no_grad(), torch.serialization.safe_globals([(OrderedDict, "typing.OrderedDict")]):
            scorer.evaluate(
                videos_path=str(folder), name=METRIC, prompt_list=expected, dimension_list=[METRIC],
                mode="custom_input", local=True, read_frame=False, imaging_quality_preprocessing_mode="longer",
            )
        raw = json.loads((out / f"{METRIC}_eval_results.json").read_text())
        aggregate[case] = scores(raw, rows)
        if not math.isclose(raw[METRIC][0] * 100, fmean(aggregate[case].values()), abs_tol=1e-6):
            raise RuntimeError(f"VBench overall score differs from the prompt mean for {case}")
    prefix = suffix.lstrip("-") + "-" if suffix else ""
    with (args.output / f"{prefix}scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "prompt", "imaging_quality"))
        for row in rows:
            writer.writerow((row["id"], row["prompt"], f"{aggregate['original'][row['id'] + '.mp4']:.8f}"))
    atomic_json(args.output / f"{prefix}summary.json", dict(
        metric=METRIC, preprocessing="longer", scale="0–100", prompts=len(rows), seed=SEED,
        vbench=importlib.metadata.version("vbench"), pyiqa=importlib.metadata.version("pyiqa"),
        mean=fmean(aggregate["original"].values()),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "generate", "evaluate"))
    parser.add_argument("--case", choices=CASES)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, choices=range(1, 94), metavar="1–93")
    selection.add_argument("--subset", choices=("selected10",))
    default_output = Path(os.environ.get("DENSE93_SAGE_ROOT", Path.home() / "sage3-research"))
    parser.add_argument("--output", type=Path, default=default_output / "sage3-quality/vbench-dense93")
    args = parser.parse_args()
    args.output = args.output.resolve()
    rows = jobs()
    if args.subset:
        by_id = {row["id"]: row for row in rows}
        rows = [by_id[id_] for id_ in SELECTED10]
    if args.action == "check":
        print(f"{len(rows)} exact prompts, Native Sage3, seed {SEED}")
        if args.subset:
            for row in rows:
                print(row["id"], row["prompt"])
        return
    if args.action == "generate":
        if args.case is None:
            parser.error("--case is required for generate")
        generate(args, rows[:args.limit])
    else:
        if args.case is not None:
            parser.error("Evaluation uses the original Native Sage3 backend")
        evaluate(args, rows[:args.limit])


if __name__ == "__main__":
    main()
