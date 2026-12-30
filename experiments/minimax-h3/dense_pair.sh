#!/usr/bin/env bash
# H3_OUTPUT is a fresh, absolute path. H3_NATIVE points at the selected runtime.
set -euo pipefail
cd "$(dirname "$0")"
panel=$1
case "$panel" in
 A) cards=0,1; port=29860;;
 F) cards=2,3; port=29862;;
 *) exit 2;;
esac
export PYTHONPATH="$H3_NATIVE:$H3_LIGHT" PYTORCH_ALLOC_CONF=expandable_segments:True
rev=$(git rev-parse HEAD)
test -z "$(git status --porcelain --untracked-files=no)"
ids=$(python -c 'from dense_h3 import manifest; print(*manifest())')
for i in $ids; do
    printf -v id '%03d' "$i"
    out="$H3_OUTPUT/$panel/$id"
    if [[ -f "$out/complete" ]]; then continue; fi
    test ! -e "$out/run.log"
    until [[ -z "$(nvidia-smi -i "$cards" --query-compute-apps=pid --format=csv,noheader)" ]] &&
        [[ "$(nvidia-smi -i "$cards" --query-gpu=memory.free --format=csv,noheader,nounits | awk '$1>72000' | wc -l)" == 2 ]]; do
        sleep 30
    done
    test "$(git rev-parse HEAD)" = "$rev"
    test -z "$(git status --porcelain --untracked-files=no)"
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$cards" --query-gpu=uuid --format=csv,noheader | paste -sd,)
    export CUDA_VISIBLE_DEVICES
    mkdir -p "$out"
    echo START "$panel" "$id" "$rev" "$CUDA_VISIBLE_DEVICES" "$(date -u)"
    nice -n 8 torchrun --master-addr=127.0.0.1 --master-port="$port" --local-addr=127.0.0.1 --nproc_per_node=2 -- dense_h3.py "$panel" "$id" >"$out/run.log" 2>&1
    python dense_h3.py "$panel" "$id" --verify > "$out/hash.txt"
    ffmpeg -v error -xerror -nostdin -threads 2 -i "$out/bench_$id.mp4" -map 0 -f null -
    touch "$out/complete"
    echo VERIFIED "$panel" "$id" "$(date -u)"
done
