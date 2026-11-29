#!/usr/bin/env bash
set -euo pipefail

model_dir="${PULSAR_MODEL_DIR:-/mnt/openwebui/AIKAR/Lumen-3.8-Pulsar}"
mtp_model="${PULSAR_MTP_MODEL-/mnt/openwebui/AIKAR/Lumen-3.1-Pulsar/gemma-4-26b-A4B-it-assistant-Q5_K_M.gguf}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2}"
export GGML_CUDA_ALLREDUCE="${GGML_CUDA_ALLREDUCE:-internal}"
export GGML_CUDA_P2P="${GGML_CUDA_P2P:-1}"
export GGML_CUDA_AR_P2P_DIRECT="${GGML_CUDA_AR_P2P_DIRECT:-1}"
export LLAMA_EXPERT_MIRROR_SHARED_FFN="${LLAMA_EXPERT_MIRROR_SHARED_FFN:-1}"

mtp_args=()
if [[ -n "$mtp_model" ]]; then
    mtp_args=(-np 1 -bs --spec-type draft-mtp --spec-draft-model "$mtp_model" --spec-draft-n-max 3)
fi

exec llama-server -m "${PULSAR_MODEL:-$model_dir/Lumen-3.8-Pulsar-it-AIKAR-BF16-Q8.gguf}" \
    --host 0.0.0.0 --port 11435 -fa on -dev CUDA0,CUDA1 -sm expert -ts 1,1 \
    -c 262144 -ctk f16 -ctv f16 -ngl 99 -fit off -b 4096 -ub 4096 "${mtp_args[@]}" "$@"
