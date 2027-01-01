#pragma once

#include "common-context.cuh"

bool ggml_cuda_mul_mat_fp8(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * weight_scale = nullptr);

#ifdef GGML_CUDA_VOLTA_FP8
bool ggml_cuda_volta_fp8_shape(const ggml_tensor * dst, int64_t m, int64_t n, int64_t k, bool raw);
bool ggml_cuda_volta_fp8(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                         ggml_tensor * dst, const ggml_tensor * ws, const ggml_tensor * xs);
bool ggml_cuda_mxfp8_ffn(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        ggml_tensor * down, float beta, float limit);
#endif
