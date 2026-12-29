#!/usr/bin/env bash
# Launch one plan row per fresh torchrun to keep the two native modules isolated.
set -euo pipefail
cd "$(dirname "$0")"
: "${CUDA_VISIBLE_DEVICES:?select two GPUs}" "${H3_MODEL:?}" "${H3_BASE:?}" "${H3_CACHE:?}"
: "${H3_PROMPTS:?}" "${H3_OUTPUT:?}" "${H3_LIGHT:?}" "${H3_NATIVE:?}" "${H3_ACC:?}" "${SAGE_REPO:?}"
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=2
run_row(){
    local backend=$1 case_id=$2 frames=$3 runtime=$H3_NATIVE
    if [[ $backend == native-bf16 ]]; then runtime=$H3_ACC; fi
    local out=$H3_OUTPUT/1101/$case_id/$frames/$backend
    mkdir -p "$out"
    if [[ -f "$out/complete" && -s "$out/bench_$case_id.mp4" ]]; then return 0; fi
    if [[ -e "$out/run.log" ]]; then echo "Inspect previous attempt in $out" >&2; return 1; fi
    PYTHONPATH="$runtime:$H3_LIGHT" torchrun --standalone --nproc-per-node=2 run.py \
        --backend "$backend" --case "$case_id" --frames "$frames" --run \
        --prompts "$H3_PROMPTS" --model "$H3_MODEL" --base "$H3_BASE" --cache "$H3_CACHE" \
        --sage-repo "$SAGE_REPO" --runtime "$runtime" --out "$H3_OUTPUT" \
        2>&1 | tee "$out/run.log"
    python -c 'from verify import verify, Path; import sys; print(verify(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])))' \
        "$out" "$backend" "$case_id" "$frames" > "$out/hash.txt"
    touch "$out/complete"
}
if [[ $# == 1 && $1 == all ]]; then
    while read -r name id n <&3; do run_row "$name" "$id" "$n"; done 3< <(python run.py)
elif [[ $# == 1 && $1 == v-only-no-q ]]; then
    while read -r name id n <&3; do run_row "$name" "$id" "$n"; done 3< <(python run.py --backend "$1")
elif [[ $# == 3 && $2 =~ ^0(31|33|50)$ ]]; then
    run_row "$@"
else
    echo "Usage: bash launch.sh e5m3 033 243 | bash launch.sh v-only-no-q | bash launch.sh all" >&2
    exit 2
fi
