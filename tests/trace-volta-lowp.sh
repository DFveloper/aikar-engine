#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92
build=${BUILD:-build-volta-fp8}
out=$(mktemp -d "$build/volta-trace.XXXXXX")
echo "$out"
# A fixed weight layout must survive changes in prompt length.
unset GGML_CUDA_VOLTA_FP4 GGML_CUDA_NVFP4_ACTIVATION
for n in 4096 4100; do
    GGML_CUDA_NVFP4_VOLTA=1 nvprof --print-gpu-trace --csv --log-file "$out/once-$n.csv" \
        "$build/bin/test-volta-nvfp4" --bench-backend 2049 "$n" 4096
    [[ $(grep -c 'repack_weights' "$out/once-$n.csv") == 1 ]]
    [[ $(grep -c 'cutlass::Kernel' "$out/once-$n.csv") == 36 ]]
done
for n in 4096 4100; do
    GGML_CUDA_NVFP4_VOLTA=1 nvprof --print-gpu-trace --csv --log-file "$out/gemv-$n.csv" \
        "$build/bin/test-volta-nvfp4" --bench-gemv 1 "$n" 4096
    [[ $(grep -c 'repack_weights' "$out/gemv-$n.csv") == 1 ]]
    [[ $(grep -c 'volta_fp4::gemv' "$out/gemv-$n.csv") == 36 ]]
    ! grep -q 'restore_weights' "$out/gemv-$n.csv" || exit 1
done
for i in 1 2 3 4 5; do
    for mode in w8a8 w8a16; do
        GGML_CUDA_VOLTA_FP8=$mode nvprof --print-gpu-trace --csv --log-file "$out/$mode-$i.csv" \
            "$build/bin/test-volta-fp8" 2048 4096 4096 1 0 0 10
    done
    for mode in cache auto r2p; do
        m=2049
        if [[ $mode == cache ]]; then m=2048; fi
        GGML_CUDA_VOLTA_FP4=$mode nvprof --print-gpu-trace --csv --log-file "$out/$mode-$i.csv" \
            "$build/bin/test-volta-nvfp4" --bench-backend "$m" 4096 4096
    done
done
python3 - "$out" <<'PY'
import csv
from pathlib import Path
from statistics import median
import sys

for mode in ('w8a8', 'w8a16', 'cache', 'auto', 'r2p'):
    m = 2049 if mode in ('auto', 'r2p') else 2048
    reps = 50 if mode.startswith('w') else 30
    results = []
    for path in sorted(Path(sys.argv[1]).glob(mode + '-*.csv')):
        with path.open() as src:
            rows = csv.reader(src)
            header = next(r for r in rows if r[:2] == ['Start', 'Duration'])
            scale = {'ms': 1, 'us': 0.001, 'ns': 0.000001}[next(rows)[1]]
            times = [float(r[1])*scale for r in rows if len(r) >= len(header)
                     and ('cooperative<' in r[header.index('Name')] or 'cutlass::Kernel<' in r[header.index('Name')])]
            assert len(times) == reps+6, (path, len(times))
            results.append(2*m*4096*4096 / (median(times[6:])*1e9))
    print(mode, 'GEMM TFLOPS', round(median(results), 3), [round(v, 3) for v in results])
PY
