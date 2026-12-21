#!/usr/bin/env bash
set -euo pipefail

root=$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")
dir=${LUMEN_DIR:-/mnt/openwebui/AIKAR/Lumen-4-Pulsar}
model=${LUMEN_MODEL:-$dir/Lumen-4-MoE-Rocovite-Alpha-long01-GEV.gguf}
primary=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92
secondary=GPU-273978e4-75bc-9522-1b04-2f7314704d05
# Preserve explicit device selection when the profile is unset.
case "${LUMEN_GPUS-}" in
    "") CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-$primary} ;;
    1) CUDA_VISIBLE_DEVICES=$primary ;;
    2) CUDA_VISIBLE_DEVICES=$primary,$secondary ;;
    *) echo "LUMEN_GPUS must be 1 or 2" >&2; exit 1 ;;
esac
export CUDA_VISIBLE_DEVICES
case "$CUDA_VISIBLE_DEVICES" in
    ""|,*|*,|*,*,*) echo "Select one or two GPUs with CUDA_VISIBLE_DEVICES" >&2; exit 1 ;;
    *,*) dual=1 ;;
    *)   dual=0 ;;
esac

bin=${LUMEN_BIN_DIR:-$root/build-paged/bin}
cuda="$bin/libggml-cuda.so.1"
[[ -x $bin/llama-server && -r $cuda ]] || { echo "Missing server or CUDA backend in $bin" >&2; exit 1; }
export LD_LIBRARY_PATH="$bin:$root/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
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
if [[ $kv_type == f8_e4m3 ]]; then
    default_slots=4
fi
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
    # The decision LoRA needs full shared FFN activations on each device.
    export LLAMA_EXPERT_MIRROR_SHARED_FFN=1
    options+=(-dev CUDA0,CUDA1 -sm expert)
fi

loop_passes=${LOOP_PASSES:-4}
case "${model##*/}" in
    [Gg]emma-4-*|[Gg]emma4-*)
        alias_name=Gemma-4
        if [[ -n ${AIKAR_DECISION_LORA:-} ]]; then
            options+=(--lora "$AIKAR_DECISION_LORA")
        fi
        ;;
    *)
        alias_name=Lumen-4-MoE
        options+=(--lora "${AIKAR_DECISION_LORA:-$model}" --override-kv "gemma4.recurrent.default_passes=int:$loop_passes")
        ;;
esac

default_batch=2048
if [[ $dual == 1 || ( $mmproj_device == none && ${LUMEN_PRECISION:-fp16} == fp16 && -z ${BATCH_SIZE:-} ) ]] && (( image_max_tokens <= 1152 )); then
    default_batch=1152
fi
single_gpu_prefill=0
if (( ! dual )) && [[ $mmproj_device == none &&
        ${LUMEN_PRECISION:-fp16} == fp16 && ${LUMEN_PAGED_KV:-1} == 1 &&
        ${GGML_CUDA_ENABLE_UNIFIED_MEMORY:-1} == 1 && -z ${N_CPU_MOE:-} && -z ${MOE_CACHE_MIB:-} ]]; then
    single_gpu_prefill=1
    if [[ -z ${BATCH_SIZE:-} ]]; then
        default_batch=2048
    fi
fi
ubatch=${UBATCH_SIZE:-$default_batch}
batch=${BATCH_SIZE:-$ubatch}

# Expert parallelism mirrors KV on both V100s. Keep long contexts demand-paged.
n_cpu_moe=${N_CPU_MOE:-8}
moe_cache_mib=${MOE_CACHE_MIB:-}
if (( dual )); then
    n_cpu_moe=${N_CPU_MOE:-0}
elif [[ $mmproj_device == none && -z ${N_CPU_MOE:-} && -z $moe_cache_mib ]]; then
    if (( ubatch == 1152 || (single_gpu_prefill && ubatch == 2048) )) &&
            [[ ${LUMEN_PRECISION:-fp16} == fp16 && ${GGML_CUDA_ENABLE_UNIFIED_MEMORY:-1} == 1 ]]; then
        export GGML_CUDA_ENABLE_UNIFIED_MEMORY=1
        # Keep the global KV pools demand-paged on a single V100.
        prefetch_mib=512
        if [[ ${LUMEN_PAGED_KV:-1} == 1 ]]; then prefetch_mib=32; fi
        export GGML_CUDA_VOLTA_KV_PREFETCH_MIB=${GGML_CUDA_VOLTA_KV_PREFETCH_MIB:-$prefetch_mib}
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
options+=(-ctk "$kv_type" -ctv "$kv_type")

case "${LUMEN_PAGED_KV:-1}" in
    1) options+=(--kv-paged) ;;
    0) options+=(--no-kv-paged) ;;
    *) echo "LUMEN_PAGED_KV must be 0 or 1" >&2; exit 1 ;;
esac

exec "$bin/llama-server" -m "$model" --alias "$alias_name" \
    --mmproj "${MMPROJ:-$dir/mmproj-F16-volta.gguf}" \
    --path "$root/ui/apps/chat/dist" --host "${HOST:-0.0.0.0}" --port "${PORT:-11435}" \
    -ngl "${GPU_LAYERS:-99}" "${options[@]}" -fit off -np "$slots" -c "${CTX_SIZE:-262144}" -kvu \
    -b "$batch" -ub "$ubatch" --ctx-checkpoints "${CTX_CHECKPOINTS:-0}" -fa on --no-warmup --logit-bias 20470-1.5,29202-1.25,68755-1.25,38403-1.25,6481-2.0,17667+0.25,101+1.4375 "$@"
