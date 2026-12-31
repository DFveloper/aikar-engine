#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/production.env"
for model in Lumen-3.8-Pulsar-base.gguf Test.gguf; do
    if [[ ! -r "$MODEL_DIR/$model" ]]; then
        echo "Missing model: $MODEL_DIR/$model. Download both GGUF inputs before benchmarking (distill fetch-models --help)." >&2
        exit 1
    fi
done
source "$SCRIPT_DIR/data.sh"
set +a
BENCH_DIR=${BENCH_DIR:-$MODEL_DIR/logit-distillation/benchmark-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir "$BENCH_DIR"
python3 - "$BENCH_DIR/settings.json" <<'PY'
import json
import os
import subprocess
import sys
keys = ('DATA', 'MODEL_DIR', 'CTX', 'EXTRACT_UBATCH', 'TRAIN_UBATCH', 'THREADS', 'GPU_LAYERS', 'STATIC_GRAPH', 'TARGETS', 'TOP_K', 'TEMPERATURE', 'VAL_SPLIT', 'VAL_WINDOWS', 'GRAD_ACCUM')
settings = {key: os.environ[key] for key in keys}
if int(settings['GPU_LAYERS']) > 0:
    settings['GPU'] = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], text=True).strip()
with open(sys.argv[1], 'w') as stream:
    json.dump(settings, stream, indent=2)
PY
BENCH_TEMP_ROOT=${TMPDIR:-$MODEL_DIR/logit-distillation/tmp}
mkdir -p "$BENCH_TEMP_ROOT"
BENCH_TEMP=$(mktemp -d "$BENCH_TEMP_ROOT/qlion-throughput.XXXXXXXX")
trap 'rm -f "$BENCH_TEMP/final.gguf" "$BENCH_TEMP/final.gguf.qat-state.gguf"; rmdir "$BENCH_TEMP"' EXIT
common=(--train-file "$DATA" --teacher-cache "$BENCH_DIR/teacher.dat"
    --max-windows "${BENCH_WINDOWS:-2}" --val-split "$VAL_SPLIT"
    -c "$CTX" -b "$CTX" -np 1 -ngl "$GPU_LAYERS" -t "$THREADS" -tb "$THREADS" -dthr "$THREADS")
/usr/bin/time -o "$BENCH_DIR/extract.time" -f 'wall_s=%e max_rss_kib=%M' \
    "$BIN_DIR/llama-extract-logits" -m "$MODEL_DIR/Test.gguf" \
    --student-model "$MODEL_DIR/Lumen-3.8-Pulsar-base.gguf" \
    --top-k "$TOP_K" --temp "$TEMPERATURE" \
    -ub "$EXTRACT_UBATCH" "${common[@]}" > "$BENCH_DIR/extract.log" 2>&1
/usr/bin/time -o "$BENCH_DIR/train.time" -f 'wall_s=%e max_rss_kib=%M' \
    "$BIN_DIR/llama-kl-distill" -m "$MODEL_DIR/Lumen-3.8-Pulsar-base.gguf" \
    "${common[@]}" -ub "$TRAIN_UBATCH" --optimizer qlion2 --quant-type q4_0,q8_0 \
    --targets "$TARGETS" --freeze-layers 0 --static-graph "$STATIC_GRAPH" \
    --grad-accum "$GRAD_ACCUM" \
    --epochs 1 -lr "$LR" --save-every 0 --eval-every 0 --shuffle-dataset \
    --verbose-loss --output "$BENCH_TEMP/final.gguf" > "$BENCH_DIR/train.log" 2>&1
rg 'distill_throughput' "$BENCH_DIR/extract.log"
rg '(qat_)?throughput:|validation:|(qat_)?memory:' "$BENCH_DIR/train.log"
cat "$BENCH_DIR/extract.time" "$BENCH_DIR/train.time"
echo "Logs: $BENCH_DIR"
