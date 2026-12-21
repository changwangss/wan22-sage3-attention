"""Run the Omni example with the isolated Sage3 fidelity experiments."""

import importlib.util
import os
from pathlib import Path
import sys
from functools import partial

import sageattn3


runtime = Path(os.environ["SAGE3_QUALITY_RUNTIME"]).resolve()
if runtime not in Path(sageattn3.__file__).resolve().parents:
    raise RuntimeError(f"Expected the experimental Sage3 build in {runtime}")

variant = os.environ["SAGE3_QUALITY_VARIANT"]
block = None
method = variant
if variant.startswith(("block16-", "block32-")):
    block, method = variant.split("-", 1)

rotate_qk = method == "qk-hadamard" or method.endswith("-qk-hadamard")
if method == "qk-hadamard":
    method = "original"
elif rotate_qk:
    method = method.removesuffix("-qk-hadamard")
settings = {
    "original": (False, False),
    "p-normalized": (True, False),
    "v-only": (False, True),
    "v-smooth": (True, True),
    "v-center-only": (True, True),
    "v-center-global": (True, True),
}
if (method not in settings or (method == "v-center-only" and block is not None)
        or (method == "v-center-global" and block is None)):
    raise ValueError(f"Unknown Sage3 quality variant: {variant}")

p_normalization, value_smoothing = settings[method]
exp_mode = os.environ.get("SAV3_EXP_MODE", "fp32")
if block is not None:
    from sage3_e5m3_quality import SOFTMAX_EXP_MODES, sageattn3_e5m3

    if exp_mode not in SOFTMAX_EXP_MODES:
        raise ValueError(f"Unknown SAV3_EXP_MODE {exp_mode!r}. Expected one of {SOFTMAX_EXP_MODES}.")

    q_smooth = os.environ.get("SAV3_Q_SMOOTH", "1")
    if q_smooth not in {"0", "1"}:
        raise ValueError(f"Invalid SAV3_Q_SMOOTH {q_smooth!r}. Expected 0 or 1.")
    attention = partial(
        sageattn3_e5m3,
        group_size=int(block.removeprefix("block")),
        p_normalization=p_normalization,
        value_smoothing=value_smoothing,
        value_smoothing_global=method == "v-center-global",
        exp_mode=exp_mode,
        q_smooth=q_smooth == "1",
    )
    print(f"SAV3_SOFTMAX_EXP={exp_mode}", flush=True)
    print(f"SAV3_Q_SMOOTH={q_smooth}", flush=True)
else:
    if exp_mode != "fp32":
        raise ValueError("SAV3_EXP_MODE selects the exponent in the NVFP4+ Triton backend.")
    # Native quality wheels built before the switch use the same normalized default.
    options = {"value_smoothing": value_smoothing}
    native_precision_keys = ("SAV3_NATIVE_EXP_MODE", "SAV3_ROW_SUM_DTYPE", "SAV3_ROW_SUM_REDUCTION",
                             "SAV3_ROW_SUM_GROUP_TILES")
    if any(key in os.environ for key in native_precision_keys):
        native_exp = os.environ.get("SAV3_NATIVE_EXP_MODE", "bf16")
        row_sum_dtype = os.environ.get("SAV3_ROW_SUM_DTYPE", "fp32")
        reduction = os.environ.get("SAV3_ROW_SUM_REDUCTION", "sequential")
        if native_exp not in {"bf16", "tf32-rounded"}:
            raise ValueError("SAV3_NATIVE_EXP_MODE must be bf16 or tf32-rounded")
        if row_sum_dtype not in {"fp32", "bf16", "tf32"}:
            raise ValueError("SAV3_ROW_SUM_DTYPE must be fp32, bf16, or tf32")
        if reduction not in {"sequential", "tile128"}:
            raise ValueError("SAV3_ROW_SUM_REDUCTION must be sequential or tile128")
        options.update(
            tf32_exp=native_exp == "tf32-rounded",
            bf16_row_sum=row_sum_dtype == "bf16",
            tf32_row_sum=row_sum_dtype == "tf32",
            tile_row_sum=reduction == "tile128",
        )
        group_tiles = os.environ.get("SAV3_ROW_SUM_GROUP_TILES")
        if group_tiles is not None:
            group_size = int(group_tiles)
            if group_size < 1:
                raise ValueError("SAV3_ROW_SUM_GROUP_TILES must be positive")
            if group_size > 1 and (reduction != "tile128" or row_sum_dtype == "fp32" or p_normalization):
                raise ValueError("Grouped row sum requires tile128, BF16/TF32 row sum and original P normalization")
            options["row_sum_group_tiles"] = group_size
            print(f"SAV3_ROW_SUM_GROUP_TILES={group_size}", flush=True)
        print(f"SAV3_NATIVE_EXP_MODE={native_exp}", flush=True)
        print(f"SAV3_ROW_SUM_DTYPE={row_sum_dtype}", flush=True)
        print(f"SAV3_ROW_SUM_REDUCTION={reduction}", flush=True)
    if not p_normalization:
        options["p_normalization"] = False
    if method == "v-center-only":
        options["value_smoothing_reorder"] = False
    attention = partial(sageattn3.sageattn3_blackwell, **options)

if rotate_qk:
    from hadamard import sage3_with_hadamard

    attention = partial(sage3_with_hadamard, attention)
sageattn3.sageattn3_blackwell = attention

# The worker imports this file again when multiprocessing uses spawn.
print(f"SAGE_ATTN_3 quality variant: {variant}", flush=True)


def main():
    example_path = Path(sys.argv[1]).resolve()
    spec = importlib.util.spec_from_file_location("wan_t2v_example", example_path)
    example = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = example
    spec.loader.exec_module(example)
    sys.argv = [str(example_path), *sys.argv[2:]]
    example.main()


if __name__ == "__main__":
    main()
