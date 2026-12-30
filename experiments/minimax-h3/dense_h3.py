"""Generate or verify one matched H3 clip from the Dense93 subset."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from presets import V_ONLY
from run import config, generate
from verify import verify

SOURCE = Path(__file__).resolve().parents[1] / 'sc-rtx6000/vbench-dense93/prompts.json'
BACKENDS = {'A': 'native', 'F': V_ONLY}
SKIPPED = {3, 48, 61, 62, 63, 65, 92}


def manifest():
    buf = SOURCE.read_bytes()
    if hashlib.sha256(buf).hexdigest() != '76d088c4e65b569a7b4132aa162e83cd6ffdc3bb564939f388d986102c2db98c':
        raise ValueError('Dense93 source changed')
    rows = json.loads(buf)['prompts']
    assert [r['id'] for r in rows] == [f'{i:03d}' for i in range(1, 94)]
    return {i: dict(id=i, prompt=r['prompt']) for i, r in enumerate(rows, 1) if i not in SKIPPED}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=BACKENDS)
    parser.add_argument('case', type=int, choices=manifest())
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    args.backend = BACKENDS[args.panel]
    args.frames = 124
    record = manifest()[args.case]
    out = Path(os.environ['H3_OUTPUT']) / args.panel / f'{args.case:03d}'
    meta = out / 'case.json'
    if args.verify:
        if record != json.loads(meta.read_text()):
            raise ValueError('Prompt mismatch')
        print(verify(out, args.backend, args.case, args.frames, seed=42))
        return
    args.sage_repo = Path(os.environ['SAGE_REPO'])
    args.runtime = Path(os.environ['H3_NATIVE'])
    args.model = Path(os.environ['H3_MODEL'])
    cfg = config(Path(os.environ['H3_BASE']), args.frames, Path(os.environ['H3_CACHE']))
    if int(os.environ['LOCAL_RANK']) == 0:
        meta.write_text(json.dumps(record, indent=2))
    generate(args, record['prompt'], cfg, out, seed=42)


if __name__ == '__main__':
    main()
