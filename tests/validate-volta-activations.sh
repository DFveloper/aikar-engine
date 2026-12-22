#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:?Set MODEL to the mixed Gemma GGUF}"
: "${LUMEN:?Set LUMEN to the converted NVFP4 fixture}"
: "${CUDA_VISIBLE_DEVICES:?Select one SM70 GPU by UUID}"
[[ $CUDA_VISIBLE_DEVICES == GPU-* && $CUDA_VISIBLE_DEVICES != *,* ]] || exit 2
export GGML_VK_VISIBLE_DEVICES=-1 GGML_CUDA_NVFP4_VOLTA=1
unset GGML_CUDA_VOLTA_FP8 GGML_CUDA_VOLTA_FP4 GGML_CUDA_Q4_G16 GGML_CUDA_Q4_G16_MMA GGML_CUDA_Q4_G16_MOE GGML_CUDA_DISABLE_GRAPHS
bin=${BUILD:-build-volta-fp8}/bin
out=${OUT:-$(mktemp -d)}
mkdir -p "$out"
echo "$out"
benchmark() {
    local name=$1
    shift
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,clocks.sm,memory.used,utilization.gpu,power.draw --format=csv -lms 100 >"$out/$name.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    "$bin/llama-bench" -ngl 99 -o jsonl "$@" >"$out/$name.jsonl"
    kill "$monitor"
    trap - EXIT
}
modes=${MODES:-default f16 e4m3}
if [[ ${PROFILE_ONLY:-0} == 1 ]]; then modes=""; fi
for mode in $modes; do
    case "$mode" in
        default|f16|e4m3) ;;
        *) echo "Unsupported validation mode $mode" >&2; exit 2 ;;
    esac
    export GGML_CUDA_NVFP4_ACTIVATION=$mode
    checks=()
    if [[ $mode != default ]]; then
        checks=(--check-wide)
    fi
    compute-sanitizer --tool memcheck --error-exitcode 1 "$bin/test-volta-nvfp4" "${checks[@]}" >"$out/$mode.mem" 2>&1
    for m in 1 32 2048; do
        test=--bench-backend
        if [[ $m == 1 ]]; then test=--bench-gemv; fi
        "$bin/test-volta-nvfp4" "$test" "$m" 4096 4096 >"$out/$mode-$m.log"
    done
    benchmark "$mode-lumen" -m "$LUMEN" -p 512,1024 -n 64 -r 5
    args=(-m "$MODEL" -b 2048 -ub 1024 -sm none -fa 1)
    benchmark "$mode-gemma" "${args[@]}" -p 1024,4096 -n 128,512 -r 3
    nsys profile --trace=cuda --sample=none --cpuctxsw=none -o "$out/$mode" "$bin/llama-bench" -ngl 99 "${args[@]}" -p 1024 -n 0 -r 1
    nsys export --type sqlite -o "$out/$mode.sqlite" "$out/$mode.nsys-rep"
    for phase in ltrace decode; do
        args=(-p 1024 -n 0)
        if [[ $phase == decode ]]; then args=(-p 0 -n 64); fi
        name=$out/$phase-$mode
        nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none -o "$name" "$bin/llama-bench" -ngl 99 -m "$LUMEN" "${args[@]}" -r 1
        nsys export --type sqlite -o "$name.sqlite" "$name.nsys-rep"
    done
done

if [[ ${QUALITY:-0} == 1 ]]; then
    for mode in $modes; do
        export GGML_CUDA_NVFP4_ACTIVATION=$mode
        "$bin/test-volta-nvfp4" --check-gemma-experts "$MODEL" >"$out/$mode-experts.log" 2>&1
        for kind in prefill decode; do
            for model in gemma lumen; do
                file=$MODEL
                ref=${GEMMA_REF:?Set GEMMA_REF to a raw logits filename prefix}-$kind.bin
                if [[ $model == lumen ]]; then
                    file=$LUMEN
                    ref=${LUMEN_REF:?Set LUMEN_REF to a raw logits filename prefix}-$kind.bin
                fi
                log=$out/$mode-$model-$kind.log
                "$bin/test-volta-q4-raw-logits" "$file" README.md "$ref" compare "$kind" 1 >"$log" 2>&1
                if [[ $mode == default ]]; then
                    grep -Fx 'cosine=1 top1_flips=0 changed_vectors=0' "$log"
                fi
            done
        done
    done
fi

if [[ ${CHECK_POLICIES:-0} == 1 ]]; then
    for mode in nvfp4 f16-prefill e4m3-prefill; do
        export GGML_CUDA_NVFP4_ACTIVATION=$mode
        "$bin/test-volta-nvfp4" --bench-gemv 1 4096 4096 >"$out/$mode-1.log"
        benchmark "$mode-lumen" -m "$LUMEN" -p 512,1024 -n 64 -r 5
    done
fi

if [[ ${PROFILE_GEMM:-0} == 1 || ${PROFILE_ONLY:-0} == 1 ]]; then
    for mode in default f16 e4m3 w8a8 w8a16; do
        export GGML_CUDA_NVFP4_ACTIVATION=default
        unset GGML_CUDA_VOLTA_FP8 GGML_CUDA_VOLTA_FP4
        case "$mode" in
            w8a8|w8a16)
                export GGML_CUDA_VOLTA_FP8=$mode
                "$bin/test-volta-fp8" 129 260 192 4 0 0 0 >"$out/$mode.log"
                cmd=("$bin/test-volta-fp8" 2048 4096 4096 1 0 0 10)
                ;;
            *)
                export GGML_CUDA_VOLTA_FP4=cache GGML_CUDA_NVFP4_ACTIVATION=$mode
                cmd=("$bin/test-volta-nvfp4" --bench-backend 2048 4096 4096)
                ;;
        esac
        for run in {1..5}; do
            name=$out/gemm-$mode-$run
            nvprof --csv --print-gpu-trace --normalized-time-unit ms --log-file "$name.csv" "${cmd[@]}" >"$name.log" 2>&1
        done
    done
fi

python3 - "$out" <<'PY'
import csv
import json
from pathlib import Path
import sqlite3
from statistics import median
import sys

out = Path(sys.argv[1])
for path in sorted(out.glob("*.jsonl")):
    for row in map(json.loads, path.open()):
        test = f"PP{row['n_prompt']}" if row['n_prompt'] else f"TG{row['n_gen']}"
        print(path.stem, test, round(row["avg_ts"], 2), round(row["stddev_ts"], 2))
for path in sorted(out.glob("*.sqlite")):
    with sqlite3.connect(path) as db:
        if path.stem.startswith(("ltrace-", "decode-")):
            events = list(db.execute("""SELECT value, min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL
                                        JOIN StringIds ON shortName=id GROUP BY value"""))
            conversions = {"repack_weights", "restore_weights"}
            first = min(start for name, start, end in events if name not in conversions)
            assert all(end <= first for name, start, end in events if name in conversions), path
        print(path.stem, "kernel, registers, local bytes/thread, calls, ms")
        for row in db.execute("""SELECT value, registersPerThread, localMemoryPerThread, count(*), sum(end-start)/1e6
                                 FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id
                                 GROUP BY 1,2,3 ORDER BY sum(end-start) DESC LIMIT 20"""):
            print(*row)
for mode in ("default", "e4m3", "f16", "w8a8", "w8a16"):
    rates = []
    for path in sorted(out.glob(f"gemm-{mode}-*.csv")):
        with path.open() as src:
            rows = csv.reader(src)
            header = next(r for r in rows if r[:2] == ["Start", "Duration"])
            assert next(rows)[1] == "ms"
            names = header.index("Name")
            times = [float(r[1]) for r in rows if len(r) > names and
                     ("cooperative<" in r[names] or "cutlass::Kernel<" in r[names])]
            assert len(times) == (56 if mode.startswith("w") else 36), (path, len(times))
            rates.append(2*2048*4096*4096 / (median(times[6:])*1e9))
    if rates:
        print(mode, "median kernel TFLOPS", round(median(rates), 3))
PY
