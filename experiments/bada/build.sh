#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
build_root="${BADA_BUILD_ROOT:-/mnt/openwebui/AIKAR/From-scratch}"
toolkit="${BADA_CUDA_HOME:-/home/user/aikar-engine/vendor/volta-forever/toolkits/cuda-12.9.2}"
host_helper="${BADA_NVCC_HOST:-/home/user/volta-forever/scripts/nvcc-host.sh}"
mkdir -p experiments/bada/results
"$host_helper" "$toolkit/bin/nvcc" -O3 -std=c++17 -arch=sm_70 -fmad=false -Iggml/include -Iggml/src --shared -Xcompiler -fPIC experiments/bada/cuda-replay.cu -o "$build_root/libbada-replay.so"
cmake -S . -B "$build_root/build-bada-cpu" -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF
cmake --build "$build_root/build-bada-cpu" --target test-opt-lowbit test-arg-parser -j 4
ctest --test-dir "$build_root/build-bada-cpu" -R '^(test-opt-lowbit|test-arg-parser)$' --output-on-failure
c++ -O3 -ffp-contract=off -std=c++17 -shared -fPIC experiments/bada/reference.cpp -Iggml/include -Iggml/src -L"$build_root/build-bada-cpu/bin" -lggml-base -Wl,-rpath,"$build_root/build-bada-cpu/bin" -o "$build_root/libbada-reference.so"
