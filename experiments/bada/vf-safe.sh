#!/usr/bin/env bash
set -euo pipefail
vf_root="${BADA_VF_ROOT:-$HOME/volta-forever}"
variants="$vf_root/dist/forward/bf16tc"
cuda_lib="${BADA_VF_CUDA_LIB:-$vf_root/toolkits/cuda-12.9.2/lib}"
if (( $# == 0 )); then
    echo "usage: experiments/bada/vf-safe.sh COMMAND [ARG...]" >&2
    exit 2
fi
for library in "$variants/libcublas.so.13" "$variants/libcublasLt.so.13" "$variants/libvf_cublas_bf16.so" "$cuda_lib/libcublas.so.12" "$cuda_lib/libcublasLt.so.12"; do
    if [[ ! -f "$library" ]]; then
        echo "missing VF BF16 library: $library" >&2
        exit 1
    fi
done
case "${BADA_VF_BF16_MODE:-exact}" in
    exact)
        export VF_SAFE=1 VF_CUBLAS_BF16_TC=0 VF_CUBLAS_BF16_ACCURATE=0 ;;
    accurate)
        if ! LC_ALL=C grep -aq 'VF_CUBLAS_BF16_ACCURATE=1' "$variants/libvf_cublas_bf16.so"; then
            echo "rebuild VF BF16 forwarders for accuracy mode" >&2
            exit 1
        fi
        export VF_SAFE=0 VF_CUBLAS_BF16_TC=1 VF_CUBLAS_BF16_ACCURATE=1 ;;
    *)
        echo "BADA_VF_BF16_MODE must be exact or accurate" >&2
        exit 2 ;;
esac
export VF_CUBLAS_BF16_SKINNY=1
export VF_FWD_CUBLAS="$cuda_lib/libcublas.so.12"
export VF_FWD_CUBLASLT="$cuda_lib/libcublasLt.so.12"
export LD_LIBRARY_PATH="$variants:$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$@"
