#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "common-float.cuh"

bool ggml_cuda_volta_q4_g16_supported(const ggml_tensor * dst, int cc);

// Both destinations must pass the support check and share src[1] and src[2] when second is provided.
void ggml_cuda_mul_mat_volta_q4_g16(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * second = nullptr);
