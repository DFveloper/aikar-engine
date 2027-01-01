#!/usr/bin/env bash
set -euo pipefail

bench_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "${bench_dir}/../.." && pwd)
build_dir=${BUILD_DIR:-${repo_dir}/build}
run_dir=${RUN_DIR:-/tmp/aikar-bada-e2e-run}
model=${MODEL:-/mnt/openwebui/AIKAR/nvidia-Gemma-4-26B-A4B-NVFP4/Gemma-4-26B-A4B-NVFP4-dense-Q4_0.gguf}

export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1,2}
mkdir -p "${run_dir}"

exec "${build_dir}/bin/llama-finetune-qat" \
    -m "${model}" --optimizer bada --quant-type q4_0 \
    --targets .attn_q.weight,.attn_k.weight,.attn_v.weight,.attn_output.weight,.ffn_down.weight,.ffn_gate.weight,.ffn_up.weight \
    --train-file "${bench_dir}/train.jsonl" --max-windows 8 --val-split 0 \
    --ctx-size 256 --batch-size 256 --ubatch-size 256 --parallel 1 --grad-accum 1 \
    --epochs 1 --seed 42 --learning-rate 0.000001 --lr-scheduler constant \
    --gpu-layers 99 --split-mode layer --tensor-split 1,1 --fit off \
    --load-mode none --lazy-mode off --flash-attn off --static-graph off \
    --threads 8 --threads-batch 8 --dataset-threads 2 \
    --output "${run_dir}/trained.gguf" --adapter-out '' --save-every 0 "$@"
