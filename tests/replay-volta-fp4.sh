#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92
root=${FP4_ROOT:-$HOME/volta-fp4/fp8-backport}
newest() {
    local dirs=()
    mapfile -t dirs < <(ls -dt "$root/$1".*/)
    echo "${dirs[0]}"
}
r2p=$(newest r2p_specialized)
pad=$(newest padded_aligned)
split=$(newest split_prefetch)
tile=$(newest tile_occupancy)
warp=$(newest warp8_prefold)
printf '%s\n' "$r2p" "$pad" "$split" "$tile" "$warp"
for bench in "${warp}prefold" "${split}0-2/aligned" "${split}0-2/r2p" "${tile}A"; do
    echo "$bench"
    "$bench/bench" 2048 4096 4096 30
done
for file in "$r2p"??/test_*.log; do
    name=${file##*/test_}
    IFS=_ read -r m n k <<<"${name%.log}"
    "${file%/*}/bench" "$m" "$n" "$k" 2 | grep 'Correctness: PASS'
done
for shape in '129 132' '255 260' '256 256' '129 256' '256 132' '257 388'; do
    read -r m n <<<"$shape"
    for k in 64 128 384 4096; do
        "${pad}bench" "$m" "$n" "$k" 2 | grep 'Correctness: PASS'
    done
done
for shape in '513 4096' '1025 4096' '1537 4096' '2049 4096' '2049 4100' '3073 4096' '4095 4092'; do
    read -r m n <<<"$shape"
    for mode in auto r2p; do
        echo "$mode $m $n"
        GGML_CUDA_VOLTA_FP4=$mode "${BUILD:-build-volta-fp8}/bin/test-volta-nvfp4" --bench-backend "$m" "$n" 4096
    done
done
