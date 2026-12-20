#include "moe-weighted-reduction.cuh"

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Use the flat output grid from vllm.cpp MoeCombineKernel. Keep ggml's first product and ordered FMAs.
template<bool scaled>
static __global__ void moe_combine_2816(const float * __restrict__ experts,
                                       const float * __restrict__ expert_scale,
                                       const float * __restrict__ weights,
                                       float * __restrict__ dst) {
    constexpr int width = 2816;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = idx / width;
    const int base = idx + token * 7 * width;
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row = token * 8 + j;
        const float x = experts[base + j * width] * (scaled ? expert_scale[row] : 1.0f);
        sum = j == 0 ? __fmul_rn(x, weights[row]) : __fmaf_rn(x, weights[row], sum);
    }
    dst[idx] = sum;
}
#endif

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          ggml_backend_cuda_context & ctx) {
    cudaStream_t stream = ctx.stream();
    constexpr int threads = 256;
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (n_embd == 2816 && n_expert_used == 8 && n_tokens > 0 && n_tokens <= INT32_MAX / (2816 * 8) &&
            ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA) {
        const int blocks = int(n_tokens) * (2816 / threads);
        auto kernel = expert_scale ? moe_combine_2816<true> : moe_combine_2816<false>;
        kernel<<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst);
        return;
    }
#endif
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, ctx);
    CUDA_CHECK(cudaGetLastError());
}
