#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,name,memory.free --format=csv
build=${BUILD:-build-volta-fp8}
bin=$build/bin
if [[ ${SKIP_BUILD:-0} != 1 ]]; then
    cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
        -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DGGML_CUDA_VOLTA_CUTLASS="${CUTLASS:-$HOME/volta-fp8/cutlass-3.5.1}"
    cmake --build "$build" -j "${JOBS:-4}" --target test-volta-nvfp4 test-volta-fp8 test-volta-q4-raw-logits llama-bench
fi
out=$(mktemp -d "$build/volta-validation.XXXXXX")
echo "$out"
exec > >(tee "$out/results.log") 2>&1
unset GGML_CUDA_NVFP4_ACTIVATION
export GGML_CUDA_NVFP4_VOLTA=1
select_fp4_mode() {
    if [[ $1 == default ]]; then
        unset GGML_CUDA_VOLTA_FP4
    else
        export GGML_CUDA_VOLTA_FP4=$1
    fi
}
for mode in 0 default auto cache r2p; do
    select_fp4_mode "$mode"
    echo "FP4 mode $mode"
    "$bin/test-volta-nvfp4" >"$out/$mode.log"
    tail -1 "$out/$mode.log"
    if [[ $mode == 0 || $mode == default ]]; then
        "$bin/test-volta-nvfp4" --bench-gemv 1 12288 1536
        "$bin/test-volta-nvfp4" --bench-gemv 1 1536 6144
        "$bin/test-volta-nvfp4" --bench-gemv 1 4096 4096
        for m in 1 7 32 64 128; do
            "$bin/test-volta-nvfp4" --bench-backend "$m" 4096 4096
        done
    fi
    for shape in '2048 4096 4096' '2049 4096 4096' '2049 4100 4096'; do
        read -r m n k <<<"$shape"
        "$bin/test-volta-nvfp4" --bench-backend "$m" "$n" "$k"
    done
done
for mode in w8a8 w8a16; do
    export GGML_CUDA_VOLTA_FP8=$mode
    EXACT=1 "$bin/test-volta-fp8" 256 256 8 1 0 1 0
    "$bin/test-volta-fp8" 129 260 192 4 0 0 0
    "$bin/test-volta-fp8" 2048 4096 4096 1 0 0 30
done
unset GGML_CUDA_VOLTA_FP8
for mode in default cache r2p; do
    select_fp4_mode "$mode"
    compute-sanitizer --tool memcheck --error-exitcode 1 "$bin/test-volta-nvfp4" >"$out/mem-$mode.log" 2>&1
    tail -1 "$out/mem-$mode.log"
done
GGML_CUDA_VOLTA_FP4=auto compute-sanitizer --tool initcheck --error-exitcode 1 "$bin/test-volta-nvfp4" --bench-backend 2049 4100 4096 >"$out/initcheck.log" 2>&1
tail -1 "$out/initcheck.log"
cuobjdump -sass "$build/ggml/src/ggml-cuda/volta-fp4/CMakeFiles/volta-fp4.dir/kernel.cu.o" >"$out/ggml.sass"
if [[ -n ${MODEL:-} ]]; then
    for mode in 0 default auto cache; do
        select_fp4_mode "$mode"
        "$bin/llama-bench" -m "$MODEL" -ngl 99 -p 512,1024 -n 32 -r 3 -o jsonl >"$out/$mode.jsonl"
    done
    for kind in prefill decode; do
        for mode in 0 default cache; do
            select_fp4_mode "$mode"
            action=compare
            if [[ $mode == 0 ]]; then action=record; fi
            "$bin/test-volta-q4-raw-logits" "$MODEL" README.md "$out/$kind.bin" "$action" "$kind" 1 \
                >"$out/$mode-$kind.log" 2>&1
            if [[ $mode == default ]]; then
                grep -q 'max_logit_diff=0$' "$out/$mode-$kind.log"
                grep -q 'changed_vectors=0$' "$out/$mode-$kind.log"
            fi
            grep -E 'RAW_RESULT|cosine=' "$out/$mode-$kind.log"
        done
    done
fi
if [[ ${NCU:-0} == 1 ]]; then
    GGML_CUDA_VOLTA_FP4=cache ncu --clock-control none --cache-control none -k Kernel -c 1 \
        --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread \
        -o "$out/ggml" "$bin/test-volta-nvfp4" --bench-backend 2048 4096 4096
fi
