#!/usr/bin/env bash
set -euo pipefail

: "${MODEL:?Set MODEL to the mixed NVFP4 expert and Q4_0 dense GGUF}"
: "${CUDA_VISIBLE_DEVICES:?Select one GPU by UUID}"
[[ $CUDA_VISIBLE_DEVICES == GPU-* && $CUDA_VISIBLE_DEVICES != *,* ]] || exit 2
bin=${BUILD:-build-volta-fp8}/bin
out=${OUT:-$(mktemp -d)}
mkdir -p "$out"
echo "$out"
export GGML_VK_VISIBLE_DEVICES=-1
unset GGML_CUDA_NVFP4_ACTIVATION GGML_CUDA_Q4_G16 GGML_CUDA_Q4_G16_MMA GGML_CUDA_Q4_G16_MOE GGML_CUDA_VOLTA_FP4 GGML_CUDA_VOLTA_FP8 GGML_CUDA_DISABLE_GRAPHS
args=(-m "$MODEL" -ngl 99 -b 2048 -ub 1024 -sm none -fa 1)
for mode in 0 1; do
    export GGML_CUDA_NVFP4_VOLTA=$mode
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,uuid,clocks.sm,memory.used,utilization.gpu,power.draw --format=csv -lms 100 >"$out/$mode.gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    "$bin/llama-bench" "${args[@]}" -p 1024,4096 -n 128,512 -r 3 -o jsonl >"$out/$mode.jsonl"
    kill "$monitor"
    trap - EXIT
    nsys profile --trace=cuda --sample=none --cpuctxsw=none -o "$out/$mode" "$bin/llama-bench" "${args[@]}" -p 1024 -n 0 -r 1
    nsys export --type sqlite -o "$out/$mode.sqlite" "$out/$mode.nsys-rep"
    python3 - "$out/$mode.sqlite" >"$out/$mode.summary.csv" <<'PY'
import csv
import sqlite3
import sys

db = sqlite3.connect(sys.argv[1])
writer = csv.writer(sys.stdout)
writer.writerow(["kind", "name", "calls", "total_ms"])
for table, name in [("KERNEL", "shortName"), ("RUNTIME", "nameId")]:
    for row in db.execute(f"""SELECT value, count(*), sum(end-start)/1e6
                              FROM CUPTI_ACTIVITY_KIND_{table} JOIN StringIds ON {name}=id
                              GROUP BY value ORDER BY sum(end-start) DESC"""):
        writer.writerow([table, *row])
PY
done

if grep -q '^KERNEL,gemm_id_dynamic,' "$out/0.summary.csv" || ! grep -q '^KERNEL,gemm_id_dynamic,' "$out/1.summary.csv"; then
    echo "Unexpected grouped NVFP4 dispatch for mixed Gemma 4 on SM70" >&2
    exit 1
fi

if [[ -n ${REFERENCE_BUILD:-} ]]; then
    for kind in prefill decode; do
        ref="$out/$kind.bin"
        "$REFERENCE_BUILD/bin/test-volta-q4-raw-logits" "$MODEL" README.md "$ref" record "$kind" 1 >"$out/record-$kind.log" 2>&1
        "$bin/test-volta-q4-raw-logits" "$MODEL" README.md "$ref" compare "$kind" 1 >"$out/compare-$kind.log" 2>&1
        grep -Fx 'cosine=1 top1_flips=0 changed_vectors=0' "$out/compare-$kind.log"
    done
    GGML_CUDA_NVFP4_VOLTA=0 "$bin/test-volta-q4-raw-logits" "$MODEL" README.md "$out/prefill.bin" compare prefill 1 >"$out/cross-precision.log" 2>&1
fi
