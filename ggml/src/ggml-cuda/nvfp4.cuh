#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "common-float.cuh"

void ggml_cuda_cpy_nvfp4(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);
void ggml_cuda_set_rows_nvfp4(ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_tensor * rows, ggml_tensor * dst);
