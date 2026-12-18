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
    group_size = int(block.removeprefix("block"))
    p_block_size = os.environ.get("SAV3_P_BLOCK_SIZE", str(group_size))
    if p_block_size not in {"16", "32"}:
        raise ValueError(f"Invalid SAV3_P_BLOCK_SIZE {p_block_size!r}. Expected 16 or 32.")
    attention = partial(
        sageattn3_e5m3,
        group_size=group_size,
        p_group_size=int(p_block_size),
        p_normalization=p_normalization,
        value_smoothing=value_smoothing,
        value_smoothing_global=method == "v-center-global",
        exp_mode=exp_mode,
        q_smooth=q_smooth == "1",
    )
    print(f"SAV3_SOFTMAX_EXP={exp_mode}", flush=True)
    print(f"SAV3_Q_SMOOTH={q_smooth}", flush=True)
    print(f"SAV3_P_BLOCK_SIZE={p_block_size}", flush=True)
else:
    if exp_mode != "fp32":
        raise ValueError("SAV3_EXP_MODE selects the exponent in the NVFP4+ Triton backend.")
    # Native quality wheels built before the switch use the same normalized default.
    options = {"value_smoothing": value_smoothing}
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
