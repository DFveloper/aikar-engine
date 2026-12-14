#!/usr/bin/env bash
# Run from the repository root with NVIDIA performance counter access.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92
export GGML_CUDA_DISABLE_GRAPHS=1
build="${1:-build-volta-fp8}"
out="$(mktemp -d "$build/volta-ncu.XXXXXX")"
echo "$out"
for mode in w8a8 w8a16; do
    export GGML_CUDA_VOLTA_FP8="$mode"
    launches=5
    if [[ "$mode" == w8a16 ]]; then
        launches=3
    fi
    for channels in 0 1; do
        ncu --clock-control none --cache-control none --launch-skip "$((6*launches))" --launch-count "$launches" \
            --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__shared_mem_per_block \
            --csv --page raw --log-file "$out/$mode-$channels.csv" \
            "$build/bin/test-volta-fp8" 2048 4096 4096 1 "$channels" 0 1
    done
done
