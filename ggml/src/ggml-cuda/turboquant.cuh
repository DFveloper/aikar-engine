#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "common-float.cuh"

void ggml_cuda_op_turboquant_pack(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_turboquant_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
