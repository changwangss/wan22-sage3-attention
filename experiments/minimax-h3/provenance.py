"""Record the actual checkout at launch, independently of the replay guide."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def revision(folder):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(folder), *args], text=True, stderr=subprocess.DEVNULL,
        ).strip()

    try:
        commit = git("rev-parse", "--verify", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def snapshot():
    root = Path(__file__).resolve().parent
    files = ("run.py", "launch.sh", "presets.py", "provenance.py")
    hashes = {name: digest(root / name) for name in files}
    for name in ("e5m3", "hadamard", "native_bf16_k64", "fp4attn_cuda", "sageattn3.api"):
        path = getattr(sys.modules.get(name), "__file__", None)
        if path:
            hashes[name] = digest(path)
    return {**revision(root), "sha256": hashes}


def verified_source(path, required=False):
    ranks = [path / f"source-{i}.json" for i in range(2)]
    if not required and not any(p.exists() for p in ranks):
        return {"commit": None, "dirty": None}
    a, b = [json.loads(p.read_text()) for p in ranks]
    if required and not a.get("sha256", {}).get("e5m3"):
        raise ValueError(f"V-only run missing the Triton kernel digest: {path}")
    if a != b or not a.get("sha256"):
        raise ValueError(f"Inconsistent source metadata in {path}")
    return a
