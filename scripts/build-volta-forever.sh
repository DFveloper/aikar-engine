#!/usr/bin/env bash

set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
vf_dir="$root/vendor/volta-forever"
cuda12="$vf_dir/toolkits/cuda-12.9.2"
cuda13="$vf_dir/toolkits/cuda-13.5.0"
build_dir="${VF_BUILD_DIR:-$root/build-volta-forever}"

if (( $# > 1 )) || [[ ${1:-} != "" && ${1:-} != --fetch ]]; then
    echo "Usage: $0 [--fetch]" >&2
    exit 2
fi

if [[ ! -x "$vf_dir/scripts/vf" ]]; then
    echo "Initialize the submodule: git submodule update --init -- vendor/volta-forever" >&2
    exit 1
fi

if [[ ${1:-} == --fetch ]]; then
    redist=https://developer.download.nvidia.com/compute/cuda/redist
    python3 -I "$vf_dir/scripts/fetch-redist.py" "$redist" "$redist/redistrib_12.9.2.json" \
        "$vf_dir/dl/cuda-12.9.2" "$cuda12" --only '^(cuda_cudart|cuda_nvcc|libcublas|libnvjitlink)$' --discard
    python3 -I "$vf_dir/scripts/fetch-redist.py" "$redist" "$redist/redistrib_13.5.0.json" \
        "$vf_dir/dl/cuda-13.5.0" "$cuda13" --only '^(cccl|cuda_crt|cuda_cudart|cuda_culibos|cuda_nvcc|cuda_nvtx|libcublas|libnvvm)$' --discard
    ln -sfnT lib "$cuda13/lib64"
fi

if [[ ! -f "$cuda12/lib/libcublas.so.12" || ! -x "$cuda12/bin/ptxas" || ! -x "$cuda13/bin/nvcc" ]]; then
    echo "Fetch the CUDA components: $0 --fetch" >&2
    exit 1
fi

"$vf_dir/scripts/build.sh"
"$vf_dir/scripts/build-forwarders.sh" "$vf_dir/dist/forward" cublas,cublasLt

mkdir -p "$build_dir"
build_dir=$(cd "$build_dir" && pwd)
cuda_build="$build_dir/cuda"
cuda_tool="$root/scripts/volta-forever-cuda-tool.py"

# Keep the downloaded toolkit intact and use the offline assembler only for CUDA object builds.
mkdir -p "$cuda_build/bin"
for path in "$cuda13"/*; do
    [[ ${path##*/} == bin ]] || ln -sfnT "$path" "$cuda_build/${path##*/}"
done
for path in "$cuda13"/bin/*; do
    tool_name=${path##*/}
    case $tool_name in
        ptxas|fatbinary) path="$cuda_tool" ;;
    esac
    ln -sfnT "$path" "$cuda_build/bin/$tool_name"
done

cmake -S "$root" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$cuda13/bin/nvcc" \
    -DCMAKE_CUDA_ARCHITECTURES=75-real \
    -DCMAKE_CUDA_COMPILER_LAUNCHER="$cuda_tool;$cuda_build;$vf_dir/dist/bin/vf-ptxas;$cuda12/bin/ptxas" \
    -DCUDAToolkit_ROOT="$cuda13" \
    -DCMAKE_BUILD_RPATH="$cuda13/lib" \
    -DGGML_CUDA=ON \
    -DGGML_CCACHE=OFF \
    -DGGML_CUDA_NCCL=OFF \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_UI=OFF

cmake --build "$build_dir" --target llama-server --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
