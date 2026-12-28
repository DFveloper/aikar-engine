#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "common-float.cuh"
#include "common.cuh"

void ggml_cuda_op_kvbits_write(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_kvbits_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_kvbits_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_kvbits_pack(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
