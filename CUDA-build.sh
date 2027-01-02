#!/usr/bin/env bash

set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
build_dir="${root}/build"

# Keep nvcc and its helper tools from the same toolkit.
cuda_compiler=
if [[ -f "${build_dir}/CMakeCache.txt" ]]; then
    cuda_compiler=$(sed -n 's/^CMAKE_CUDA_COMPILER:[^=]*=//p' "${build_dir}/CMakeCache.txt")
fi
cuda_compiler="${cuda_compiler:-$(command -v "${CUDACXX:-nvcc}")}"
export PATH="$(dirname "${cuda_compiler}"):${PATH}"

cmake -S "${root}" -B "${build_dir}" \
    -DGGML_CUDA=ON \
    -DGGML_NATIVE=ON \
    -DGGML_VULKAN=ON \
    -DGGML_CUDA_NCCL=ON
cmake --build "${build_dir}" --config Release -j32
