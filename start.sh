#!/usr/bin/env bash
set -euo pipefail

root=$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")
dir=${LUMEN_DIR:-/mnt/openwebui/AIKAR/Lumen-4-Pulsar}
model=${LUMEN_MODEL:-$dir/Lumen-4-MoE-Rocovite-Alpha-long01-GEV.gguf}
primary=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92
secondary=GPU-273978e4-75bc-9522-1b04-2f7314704d05
if [[ -z ${CUDA_VISIBLE_DEVICES+x} ]]; then
    CUDA_VISIBLE_DEVICES=$primary
    if [[ ${LUMEN_FP8_KV:-1} == 1 ]] && nvidia-smi -i "$secondary" --query-gpu=uuid --format=csv,noheader 2>/dev/null | grep -Fxq "$secondary"; then
        CUDA_VISIBLE_DEVICES+=",$secondary"
    fi
fi
export CUDA_VISIBLE_DEVICES
case "$CUDA_VISIBLE_DEVICES" in
    ""|,*|*,|*,*,*) echo "Select one or two GPUs with CUDA_VISIBLE_DEVICES" >&2; exit 1 ;;
    *,*) dual=1 ;;
    *)   dual=0 ;;
esac

# Load only the Volta backend from the separate CUDA build.
cuda="$root/build-volta-fp8/bin/libggml-cuda.so.1"
[[ -r $cuda ]] || { echo "Missing $cuda" >&2; exit 1; }
export LD_LIBRARY_PATH="$root/build-lumen/bin:$root/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$cuda${LD_PRELOAD:+:$LD_PRELOAD}"
export VK_DRIVER_FILES=/dev/null
# The backend greedy sampler can emit suppressed tokens with request logit biases.
case "${LUMEN_FP8_KV:-1}" in
    1) kv_type=f8_e4m3; default_greedy=0 ;;
    0) kv_type=f16;     default_greedy=1 ;;
    *) echo "LUMEN_FP8_KV must be 0 or 1" >&2; exit 1 ;;
esac

# Q4_0 weights stay unchanged. Select the activation path before loading them.
case "${LUMEN_PRECISION:-fp16}" in
    fp16)
        export LLAMA_SERVER_BACKEND_GREEDY=${LLAMA_SERVER_BACKEND_GREEDY:-$default_greedy}
        export GGML_CUDA_VOLTA_Q4_EXACT=0
        export GGML_CUDA_DISABLE_VOLTA_FP16=0
        export GGML_CUDA_VOLTA_Q4_PACKED=1
        export GGML_CUDA_VOLTA_Q4_EXPERT_FP16=${GGML_CUDA_VOLTA_Q4_EXPERT_FP16:-1}
        export GGML_CUDA_VOLTA_Q4_VEC_FP16=${GGML_CUDA_VOLTA_Q4_VEC_FP16:-3}
        export GGML_CUDA_VOLTA_F16_VEC_ROWS=${GGML_CUDA_VOLTA_F16_VEC_ROWS:-1}
        export GGML_CUDA_VOLTA_PAIR_FFN=1
        ;;
    q8_1)
        export GGML_CUDA_VOLTA_Q4_EXACT=1
        export GGML_CUDA_DISABLE_VOLTA_FP16=1
        ;;
    *)
        echo "LUMEN_PRECISION must be fp16 or q8_1" >&2
        exit 1
        ;;
esac
image_max_tokens=${IMAGE_MAX_TOKENS:-1120}
options=(--no-mmproj-offload --image-max-tokens "$image_max_tokens")
default_mmproj=none
default_slots=1
if (( dual )); then
    default_mmproj=CUDA1
    default_slots=16
    if [[ $kv_type == f16 ]]; then
        default_slots=4
    fi
fi
slots=${PARALLEL:-$default_slots}
[[ $slots =~ ^[1-9][0-9]*$ ]] || { echo "PARALLEL must be a positive integer" >&2; exit 1; }
mmproj_device=${MMPROJ_DEVICE:-$default_mmproj}
if [[ $mmproj_device != none ]]; then
    export GGML_CUDA_DISABLE_VOLTA_CPU_MMPROJ=1
    options=(--mmproj-device "$mmproj_device" --image-max-tokens "$image_max_tokens")
fi
if (( dual )); then
    # Keep the recurrent layers 6-23 on CUDA0. Move the first six FFNs and input embedding to CUDA1.
    options+=(-dev CUDA0,CUDA1 -sm layer -ts 24,7 -ot '^token_embd[.]weight$=CUDA1,^blk[.][0-5][.]ffn_.*=CUDA1')
fi
default_batch=2048
if [[ $dual == 1 || ( $mmproj_device == none && ${LUMEN_PRECISION:-fp16} == fp16 && -z ${BATCH_SIZE:-} ) ]] && (( image_max_tokens <= 1152 )); then
    default_batch=1152
fi
ubatch=${UBATCH_SIZE:-$default_batch}
batch=${BATCH_SIZE:-$ubatch}

# Use managed KV on a single V100. Both V100s can hold all experts and KV in device memory.
n_cpu_moe=${N_CPU_MOE:-8}
moe_cache_mib=${MOE_CACHE_MIB:-}
if (( dual )); then
    n_cpu_moe=${N_CPU_MOE:-0}
elif [[ $mmproj_device == none && -z ${N_CPU_MOE:-} && -z $moe_cache_mib ]]; then
    if (( ubatch == 1152 )) && [[ ${LUMEN_PRECISION:-fp16} == fp16 && ${GGML_CUDA_ENABLE_UNIFIED_MEMORY:-1} == 1 ]]; then
        export GGML_CUDA_ENABLE_UNIFIED_MEMORY=1
        # Prefetch the sliding window and keep the larger global KV allocation demand-paged.
        export GGML_CUDA_VOLTA_KV_PREFETCH_MIB=${GGML_CUDA_VOLTA_KV_PREFETCH_MIB:-512}
        n_cpu_moe=0
    elif (( ubatch == 1152 )); then
        n_cpu_moe=2
        moe_cache_mib=384
    else
        n_cpu_moe=6
        moe_cache_mib=1024
    fi
fi
if (( n_cpu_moe > 0 )); then
    if [[ -z $moe_cache_mib ]]; then
        [[ $mmproj_device == none ]] && moe_cache_mib=2500 || moe_cache_mib=1536
    fi
    options+=(-ncmoe "$n_cpu_moe" --moe-cache-mib "$moe_cache_mib")
fi

if (( ubatch < 1152 )); then
    echo "UBATCH_SIZE must be at least 1152" >&2
    exit 1
fi
if (( batch < ubatch )); then
    batch=$ubatch
fi
options+=(-ctk "$kv_type" -ctv "$kv_type" --override-kv "gemma4.recurrent.default_passes=int:${LOOP_PASSES:-4}")

exec "$root/build-lumen/bin/llama-server" -m "$model" --alias Lumen-4-MoE \
    --lora "${AIKAR_DECISION_LORA:-$model}" --mmproj "${MMPROJ:-$dir/mmproj-F16-volta.gguf}" \
    --path "$root/ui/apps/chat/dist" --host "${HOST:-0.0.0.0}" --port "${PORT:-11435}" \
    -ngl "${GPU_LAYERS:-99}" "${options[@]}" -fit off -np "$slots" -c "${CTX_SIZE:-262144}" -kvu \
    -b "$batch" -ub "$ubatch" --ctx-checkpoints "${CTX_CHECKPOINTS:-0}" -fa on --no-warmup --logit-bias 20470-1.5,29202-1.25,68755-1.25,38403-1.25,6481-2.0,17667+0.25,101+1.4375 "$@"
