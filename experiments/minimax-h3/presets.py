"""MiniMax-H3 attention settings. Model weights and prompt inputs are external."""
from functools import partial
from pathlib import Path
import sys

# These names are stable identifiers for the CSV and CLI.
# E5M3 flags are HMT, P + global V, Q smoothing.
E5M3 = {
    "e5m3": (False, False, True),
    "hmt-pv": (True, True, True),
    "hmt-pv-no-q": (True, True, False),
    "pv": (False, True, True),
    "pv-no-q": (False, True, False),
}
MAIN = ("bf16", "native", "native-bf16", "e5m3", "hmt-pv", "hmt-pv-no-q")
V_ONLY = "v-only-no-q"
P512 = "pv-p512"
P512_OFF = "pv-p512-no-q"
EXTRA = ("pv", "pv-no-q", P512)


def v_only_plan():
    for case in (31, 33, 50):
        for frames in (124, 243, 362):
            yield V_ONLY, case, frames


def p512_plan():
    for _, case, frames in v_only_plan():
        yield P512, case, frames


def p512_off_plan():
    for _, case, frames in v_only_plan():
        yield P512_OFF, case, frames


def matrix():
    """Published video inventory. Keep planned runs separate."""
    for backend in MAIN + EXTRA:
        if backend == P512:
            yield backend, 33, 243
            continue
        for case in (31, 33, 50):
            for frames in (124, 243, 362):
                if backend in MAIN or (case == 33 and frames != 124):
                    yield backend, case, frames


def options(name):
    if name == P512_OFF:
        return dict(options(P512), q_smooth=False)
    if name == V_ONLY:
        return dict(options("pv-no-q"), p_normalization=False, pg=16)
    if name == P512:
        return dict(options("pv"), pg=512, sync=True, fixed_max_p=None,
                    fused=True, rowbf=True, num_stages=1)
    hmt, pv, smooth = E5M3[name]
    return dict(
        group_size=16, qk_hadamard=hmt, q_smooth=smooth,
        p_normalization=pv, value_smoothing=pv, value_smoothing_global=pv,
        exp_mode="bf16", row_sum_dtype="bf16", row_sum_reduction="tile128",
        row_sum_group_tiles=16, mma_accumulator="bf16-emulated-k64",
    )


def build(name, sage_repo=None, runtime=None):
    if name == "bf16":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.nn.functional import scaled_dot_product_attention

        def cudnn(q, k, v):
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                return scaled_dot_product_attention(q, k, v)

        return cudnn, {"sdpa": "CUDNN_ATTENTION"}
    if name == "native-bf16":
        if not sage_repo or not runtime:
            raise ValueError("Supply the SageAttention checkout and BF16 build target")
        sys.path.insert(0, str(Path(sage_repo) / "sageattention3_blackwell/examples"))
        from native_bf16_k64 import load_native
        return load_native(runtime)
    if name == "native":
        import fp4attn_cuda
        from sageattn3 import sageattn3_blackwell
        if hasattr(fp4attn_cuda, "mma_accumulator"):
            raise RuntimeError("Use the original Native build for the native baseline")
        return sageattn3_blackwell, {"native_defaults": True}

    from e5m3 import sageattn3_e5m3
    base = {P512: "pv", P512_OFF: "pv-no-q"}.get(name, name)
    settings = options(base)
    if name in (P512, P512_OFF):
        settings["pg"] = 512
    hmt = settings.pop("qk_hadamard")
    fn = partial(sageattn3_e5m3, **settings)
    if hmt:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sc-rtx6000/src"))
        from hadamard import sage3_with_hadamard
        fn = partial(sage3_with_hadamard, fn)
    return fn, options(name)
