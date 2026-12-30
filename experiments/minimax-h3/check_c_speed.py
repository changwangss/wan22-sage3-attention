"""Compare the C preset with its pre-optimization implementation on one CUDA GPU."""
import argparse
import importlib.util
import statistics
import subprocess
import tempfile
from pathlib import Path

import torch
from presets import build, options

BASE = '3604ffca051177cba9fc27d08e3541102da3c0d1'


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('captures', type=Path, help='Directory with H3 qkv{1,2,13,26,52}.pt files')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'before_c.py'
        path.write_bytes(subprocess.check_output(['git', 'show', BASE + ':experiments/minimax-h3/e5m3.py']))
        spec = importlib.util.spec_from_file_location('before_c', path)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        kw = options('e5m3')
        del kw['qk_hadamard']
        new, _ = build('e5m3')
        funcs = [lambda *a: old.sageattn3_e5m3(*a, **kw), new]
        print('capture,heads,length,old_ms,new_ms,speedup,mismatches')
        for idx, length in [(i, 0) for i in [1, 2, 13, 26, 52]] + [(26, s) for s in [35118, 68274, 101430]]:
            tensors = torch.load(args.captures / f'qkv{idx}.pt', map_location='cuda', weights_only=True)
            heads = 14 if length == 101430 else 28
            if length:
                tensors = [x.repeat(1, (heads + x.shape[1] - 1) // x.shape[1], (length+x.size(2)-1)//x.size(2), 1)
                           [:, :heads, :length].contiguous() for x in tensors]
            def run(fn):
                if length == 101430:
                    return torch.cat([fn(*xs) for xs in zip(*(x.split(14, 1) for x in tensors))], 1)
                return fn(*tensors)
            ref, out = map(run, funcs)
            diff = (ref != out).sum().item()
            assert not diff and torch.isfinite(out).all(), (idx, length, diff)
            times = [[], []]
            for j in range(5):
                for i in ([0, 1] if j % 2 == 0 else [1, 0]):
                    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    start.record()
                    result = run(funcs[i])
                    end.record()
                    end.synchronize()
                    times[i].append(start.elapsed_time(end))
            a, b = map(statistics.median, times)
            print(idx, tensors[0].size(1), tensors[0].size(2), a, b, a/b, diff, sep=',', flush=True)


if __name__ == '__main__':
    main()
