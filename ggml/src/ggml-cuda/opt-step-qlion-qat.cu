#include "ggml-impl.h"
#include "opt-step-qlion-qat.cuh"
#include "moe-route.cuh"
#include "out-prod.cuh"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <type_traits>

static int qlion_qat_momentum_kind(const ggml_tensor * t) {
    GGML_ASSERT(t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_IQ4_NL || t->type == GGML_TYPE_BF16);
    return t->type == GGML_TYPE_BF16 ? 2 : t->type == GGML_TYPE_IQ4_NL ? 1 : 0;
}

static int qlion_qat_residual_kind(const ggml_tensor * t) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_F32 ||
        t->type == GGML_TYPE_IQ4_NL || t->type == GGML_TYPE_Q8_0);
    return t->type == GGML_TYPE_F32 ? 1 : t->type == GGML_TYPE_IQ4_NL ? 2 : t->type == GGML_TYPE_Q8_0 ? 3 : 0;
}

static inline int64_t qlion_qat_scale_blocks_host(int64_t npar) {
    return npar > 10 ? npar - 10 : npar == 10 ? -2 : npar >= 8 ? -1 : 0;
}

static inline int qlion_qat_explicit_beta2_host(int64_t npar) {
    return npar >= 9 ? 1 : 0;
}

static __device__ __forceinline__ float qlion_load_bf16(const void * data, int64_t i) {
    return __uint_as_float(uint32_t(((const ggml_bf16_t *) data)[i].bits) << 16);
}

static __device__ __forceinline__ void qlion_store_bf16(void * data, int64_t i, float value) {
    const uint32_t bits = __float_as_uint(value);
    ((ggml_bf16_t *) data)[i].bits = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

static __device__ __forceinline__ float qlion_qat_momentum_value(const void * m, int kind, int64_t ib, int lane) {
    if (kind == 0) {
        const block_q8_0 & block = ((const block_q8_0 *) m)[ib];
        const float d = __half2float(block.d);
        return isfinite(d) ? d * (float) block.qs[lane] : 0.0f;
    }
    if (kind == 2) {
        const float v = qlion_load_bf16(m, ib * 32 + lane);
        return isfinite(v) ? v : 0.0f;
    }
    const block_iq4_nl & block = ((const block_iq4_nl *) m)[ib];
    const float d = __half2float(block.d);
    const int q = lane < 16 ? block.qs[lane] & 0x0f : block.qs[lane & 15] >> 4;
    return isfinite(d) ? d * (float) kvalues_iq4nl[q] : 0.0f;
}

static __global__ void qlion_qat_stats_blocks(const void * m, int kind, float * out, int64_t nb) {
    const int64_t ib = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (ib >= nb) {
        return;
    }
    const float v = qlion_qat_momentum_value(m, kind, ib, lane);
    float sum = v * v;
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, mask, 32);
    }
    if (lane == 0) {
        out[10 + ib] = sum / 32;
    }
}

template <bool compact>
static __global__ void qlion_qat_stats_finish(const void * m, int kind, float * out, float * state, const float * p, int64_t nb, bool threshold_only, bool legacy_params) {
    if constexpr (compact) {
        if (threshold_only && p[5] == -32 && (p[7] == 0 || state[1] >= p[7])) {
            if (threadIdx.x == 0) {
                for (int i = 0; i < 9; ++i) {
                    out[i] = p[i];
                }
                if (legacy_params) {
                    out[8] = p[1];
                }
                out[6] = p[7] > 0 ? fmaxf(state[0], 1e-30f) : p[6];
                out[9] = 0;
            }
            return;
        }
    }
    float sum = 0;
    for (int64_t ib = threadIdx.x; ib < nb; ib += blockDim.x) {
        if constexpr (compact) {
            float group_sum = 0;
            for (int j = 0; j < 32; ++j) {
                const float v = qlion_qat_momentum_value(m, kind, ib, j);
                group_sum += v * v;
            }
            sum += group_sum / (32 * nb);
        } else {
            sum += out[10 + ib] / nb;
        }
    }
    __shared__ float sums[256];
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float rms = sqrtf(sums[0]);
        for (int i = 0; i < 9; ++i) {
            out[i] = p[i];
        }
        if (legacy_params) {
            out[8] = p[1];
        }
        out[9] = rms;
        if (p[7] > 0) {
            if (state[1] < p[7]) {
                state[1] += 1;
                state[0] += (rms - state[0]) / state[1];
                out[6] = -1;
            } else {
                out[6] = fmaxf(state[0], 1e-30f);
            }
        }
    }
}

void ggml_cuda_qlion_qat_stats(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t nb = ggml_nelements(dst->src[0]) / 32;
    const void * m = dst->src[0]->data;
    const int kind = qlion_qat_momentum_kind(dst->src[0]);
    const bool legacy_params = ggml_nelements(dst->src[2]) == 8;
    if (ggml_nelements(dst) == 10) {
        qlion_qat_stats_finish<true><<<1, 256, 0, ctx.stream()>>>(m, kind,
            (float *) dst->data, (float *) dst->src[1]->data, (const float *) dst->src[2]->data, nb, ggml_get_op_params_i32(dst, 0) != 0, legacy_params);
    } else {
        qlion_qat_stats_blocks<<<(nb + 7) / 8, 256, 0, ctx.stream()>>>(m, kind, (float *) dst->data, nb);
        CUDA_CHECK(cudaGetLastError());
        qlion_qat_stats_finish<false><<<1, 256, 0, ctx.stream()>>>(m, kind,
            (float *) dst->data, (float *) dst->src[1]->data, (const float *) dst->src[2]->data, nb, false, legacy_params);
    }
    CUDA_CHECK(cudaGetLastError());
}

static __device__ float qlion_qat_alpha(const float * p, int64_t nb, int64_t ib) {
    if (nb == -1 || p[5] == 0.0f || p[5] == -32 || p[5] == -1 || p[5] == -2 || p[6] < 0.0f) {
        return p[0];
    }
    float rms = p[9];
    if (nb > 0 && p[5] == 32.0f) {
        rms = sqrtf(p[10 + ib]);
    } else if (nb > 0 && p[5] == 256.0f) {
        const int64_t begin = ib / 8 * 8;
        const int64_t end = min(begin + 8, nb);
        float sum = 0;
        for (int64_t j = begin; j < end; ++j) {
            sum += p[10 + j];
        }
        rms = sqrtf(sum / (end - begin));
    }
    const float scale = isfinite(rms) && rms > 0 ? 1.0f / (1.0f + p[6] / rms) : 0.0f;
    return p[0] * scale;
}

static constexpr int QLION_QAT_ID_DIRECT_ROUTES = 4;
static constexpr int QLION_QAT_ID_GEMM_CAP   = 256;
static constexpr int QLION_QAT_ID_GEMM_BATCH = 8;

static constexpr int QLION_QAT_WARPS_PER_BLOCK = 4;

static constexpr int QLION_QAT_THREADS = QLION_QAT_WARPS_PER_BLOCK * 32;

static constexpr int64_t QLION_QAT_TIED_TILE_ROWS = 4096;

static inline void qlion_qat_id_gemm_batched(
        cublasHandle_t handle,
        int m,
        int n,
        int k,
        const float * a,
        int lda,
        long long stride_a,
        const float * b,
        int ldb,
        long long stride_b,
        float * c,
        int ldc,
        long long stride_c,
        int batch_count) {

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    CUBLAS_CHECK(
        cublasSgemmStridedBatched(
            handle,

            CUBLAS_OP_N,
            CUBLAS_OP_T,

            m,
            n,
            k,

            &alpha,

            a,
            lda,
            stride_a,

            b,
            ldb,
            stride_b,

            &beta,

            c,
            ldc,
            stride_c,

            batch_count
        )
    );
}

static __device__ __forceinline__ float q4_0_value(const block_q4_0 & block, int lane) {
    const uint8_t packed = block.qs[lane & 15];
    const int q = lane < 16 ? packed & 0x0f : packed >> 4;
    return __half2float(block.d) * (q - 8);
}

static __device__ __forceinline__ float mxfp4_value(const block_mxfp4 & block, int lane) {
    const uint8_t packed = block.qs[lane & 15];
    const int q = lane < 16 ? packed & 0x0f : packed >> 4;
    return ggml_cuda_e8m0_to_fp32(block.e) * 0.5f * kvalues_mxfp4[q];
}

static __device__ __forceinline__ float warp_signed_absmax(
        float value) {

    const float av =
        fabsf(value);

    const float amax =
        warp_reduce_max(av);

    const unsigned mask =
        __ballot_sync(
            0xffffffff,
            av == amax
        );

    return __shfl_sync(
        0xffffffff,
        value,
        __ffs(mask) - 1
    );
}

static __device__ __forceinline__ void qlion_qat_store_q8(block_q8_0 * block, float value, int lane) {
    const float signed_max = warp_signed_absmax(value);
    const float scale = (signed_max == 0.0f ? 0.0f : signed_max) / -128.0f;
    const float inverse = scale != 0.0f ? 1.0f / scale : 0.0f;
    if (lane == 0) {
        block->d = __float2half(scale);
    }
    block->qs[lane] = (int8_t) max(-128, min(127, (int) roundf(value * inverse)));
}

static __device__ __forceinline__ float q8_0_value(const block_q8_0 & block, int lane) {
    return __half2float(block.d) * (float) block.qs[lane];
}

static __device__ __forceinline__ float iq4_nl_value(const block_iq4_nl & block, int lane) {
    const uint8_t packed = block.qs[lane & 15];
    const int q = lane < 16 ? packed & 0x0f : packed >> 4;
    return __half2float(block.d) * (float) kvalues_iq4nl[q];
}

static __device__ __forceinline__ float q2_0_value(const block_q2_0 & block, int j) {
    const int q = (block.qs[j >> 2] >> ((j & 3) * 2)) & 3;
    return __half2float(block.d) * (float) (q - 1);
}

static __device__ __forceinline__ void qlion_qat_store_q4_0(
        block_q4_0 * block, float value, int lane, bool fast_reuse, float old_scale) {
    float d = 0.0f;
    int q = 8;
    bool reused = false;
    if (fast_reuse && isfinite(old_scale) && old_scale != 0.0f) {
        const float qf = value * (1.0f / old_scale) + 8.5f;
        reused = __all_sync(0xffffffff, isfinite(qf) && qf >= 0.0f && qf < 16.0f);
        if (reused) {
            d = old_scale;
            q = (int) qf;
        }
    }
    if (!reused) {
        float v = value;
        float signed_max = warp_signed_absmax(v);
        const float absmax = fabsf(signed_max);
        if (absmax > 0.0f && absmax < 8.0f * 0x1p-24f) {
            v = 0.0f;
            signed_max = 0.0f;
        }
        d = signed_max / -8.0f;
        const float inverse = d != 0.0f ? 1.0f / d : 0.0f;
        q = min(15, (int) (v * inverse + 8.5f));
    }
    if (lane == 0) {
        block->d = __float2half(d);
    }
    const int q_hi = __shfl_sync(0xffffffff, q, (lane + 16) & 31);
    if (lane < 16) {
        block->qs[lane] = (uint8_t) (q | (q_hi << 4));
    }
}


// nearest IQ4_NL code index via kvalues_iq4nl midpoints
static __device__ __forceinline__ int qlion_qat_best_index_iq4nl(float x) {
    static const float mid[15] = {
        -115.5f, -93.5f, -74.0f, -57.0f, -42.0f, -28.5f, -16.0f, -4.5f,
        7.0f, 19.0f, 31.5f, 45.5f, 61.0f, 79.0f, 101.0f,
    };
    int l = 15;
    #pragma unroll
    for (int k = 0; k < 15; ++k) {
        l -= x < mid[k];
    }
    return l;
}

// warp IQ4_NL quantization matching quantize_row_iq4_nl_ref (ntry = -1):
// signed-absmax initial scale, codes from it, then least-squares scale refit
// with x^2 weights; ref keeps the initial codes (re-scan only for ntry > 0)
static __device__ __forceinline__ void qlion_qat_store_iq4(
        block_iq4_nl * block, float value, int lane, bool fast_reuse, float old_scale) {
    int q;
    float d;
    const float amax = warp_reduce_max(fabsf(value));
    if (fast_reuse && isfinite(old_scale) && old_scale != 0.0f) {
        d = old_scale;
        q = qlion_qat_best_index_iq4nl(value * (1.0f / old_scale));
    } else if (amax < 1e-15f) {
        d = 0.0f;
        q = 0;
    } else {
        const float d0 = -warp_signed_absmax(value) / 127.0f;
        q = qlion_qat_best_index_iq4nl(value * (1.0f / d0));
        // LS fit with x^2 weights, matching quantize_row_iq4_nl_impl (ntry = -1)
        const float qv = (float) kvalues_iq4nl[q];
        const float sqx = warp_reduce_sum<32>(value * value * value * qv);
        const float sq2 = warp_reduce_sum<32>(value * value * qv * qv);
        d = sq2 > 0.0f ? sqx / sq2 : 0.0f;
    }
    if (lane == 0) {
        block->d = __float2half(d);
    }
    const int q_hi = __shfl_sync(0xffffffff, q, (lane + 16) & 31);
    if (lane < 16) {
        block->qs[lane] = (uint8_t) (q | (q_hi << 4));
    }
}

static __device__ __forceinline__ void qlion_qat_store_q8_reuse(
        block_q8_0 * block, float value, int lane, bool fast_reuse, float old_scale) {
    float d = 0.0f;
    int q = 0;
    bool reused = false;
    if (fast_reuse && isfinite(old_scale) && old_scale != 0.0f) {
        const float qf = roundf(value * (1.0f / old_scale));
        reused = __all_sync(0xffffffff, isfinite(qf) && qf >= -128.0f && qf <= 127.0f);
        if (reused) {
            d = old_scale;
            q = (int) qf;
        }
    }
    if (!reused) {
        d = warp_signed_absmax(value) / -128.0f;
        const float inverse = d != 0.0f ? 1.0f / d : 0.0f;
        q = max(-128, min(127, (int) roundf(value * inverse)));
    }
    if (lane == 0) {
        block->d = __float2half(d);
    }
    block->qs[lane] = (int8_t) q;
}

static __device__ __forceinline__ int mxfp4_best_index(
        float value,
        float inv_scale) {

    if (!(inv_scale > 0.0f) || !isfinite(value)) {
        return 0;
    }

    //
    // Normalize once.
    //
    // MXFP4 magnitudes:
    //   0, 1, 2, 3, 4, 6, 8, 12
    //
    const float x =
        fabsf(value) * inv_scale;

    int mag;

    if (x <= 3.5f) {
        if (x <= 1.5f) {
            mag = x <= 0.5f ? 0 : 1;
        } else {
            mag = x <= 2.5f ? 2 : 3;
        }
    } else {
        if (x <= 7.0f) {
            mag = x <= 5.0f ? 4 : 5;
        } else {
            mag = x <= 10.0f ? 6 : 7;
        }
    }

    if (mag == 0) {
        return 0;
    }

    return value < 0.0f
        ? mag + 8
        : mag;
}

template<ggml_type weight_type>
static __device__ void opt_step_qlion_qat_apply(
        void * __restrict__ weight_data,
        void * __restrict__ momentum_data,
        const int momentum_kind,
        void * __restrict__ residual_data,
        const int residual_kind,
        const float * __restrict__ pars,
        int64_t scale_blocks,
        int explicit_beta2,
        int64_t ib,
        int lane,
        float g) {

    const bool fp32_residual =
        residual_kind == 1;

    block_q8_0 * momentum =
        (block_q8_0 *) momentum_data;

    block_iq4_nl * momentum_iq4 =
        (block_iq4_nl *) momentum_data;

    block_q4_0 * residual =
        residual_kind == 0 ? (block_q4_0 *) residual_data : nullptr;

    block_iq4_nl * residual_iq4 =
        (block_iq4_nl *) residual_data;

    block_q8_0 * residual_q8 =
        (block_q8_0 *) residual_data;

    float alpha = qlion_qat_alpha(pars, scale_blocks, ib);
    const float beta1 = pars[1];
    const float beta2 = explicit_beta2 ? pars[8] : pars[1];
    const float wd    = pars[2];
    const float gclip = pars[3];

    const bool fast_state_scale =
        pars[4] != 0.0f;

    const float momentum_old_scale =
        momentum_kind == 0 ?
            __half2float(momentum[ib].d) :
            momentum_kind == 1 ? __half2float(momentum_iq4[ib].d) : 1.0f;

    const float momentum_value =
        momentum_kind == 0 ?
            momentum_old_scale * (float) momentum[ib].qs[lane] :
            momentum_kind == 1 ? iq4_nl_value(momentum_iq4[ib], lane) : qlion_load_bf16(momentum_data, ib * 32 + lane);

    if (scale_blocks != 0 && pars[5] == -32 && pars[6] >= 0) {
        const float v = isfinite(momentum_old_scale) ? momentum_value : 0.0f;
        float sum = v * v;
        for (int mask = 16; mask > 0; mask >>= 1) {
            sum += __shfl_xor_sync(0xffffffff, sum, mask, 32);
        }
        const float rms = sqrtf(sum / 32);
        alpha *= isfinite(rms) && rms > 0 ? 1.0f / (1.0f + pars[6] / rms) : 0.0f;
    }

    if (scale_blocks != 0 && pars[5] == -1 && pars[6] >= 0.0f) {
        const float magnitude = fabsf(momentum_value);
        alpha *= isfinite(magnitude) && magnitude > 0 ? magnitude / (magnitude + pars[6]) : 0.0f;
    }

    const float residual_old_scale =
        residual_kind == 1 ? 0.0f :
        residual_kind == 0 ? __half2float(residual[ib].d) :
        residual_kind == 2 ? __half2float(residual_iq4[ib].d) :
                             __half2float(residual_q8[ib].d);

    const float residual_value =
        residual_kind == 1 ? ((float *) residual_data)[ib*32 + lane] :
        residual_kind == 0 ? q4_0_value(residual[ib], lane) :
        residual_kind == 2 ? iq4_nl_value(residual_iq4[ib], lane) :
                             q8_0_value(residual_q8[ib], lane);

    float weight_old;
    if constexpr (weight_type == GGML_TYPE_MXFP4) {
        weight_old = mxfp4_value(((const block_mxfp4 *) weight_data)[ib], lane);
    } else if constexpr (weight_type == GGML_TYPE_Q8_0) {
        const block_q8_0 & block = ((const block_q8_0 *) weight_data)[ib];
        weight_old = __half2float(block.d) * block.qs[lane];
    } else {
        weight_old = q4_0_value(((const block_q4_0 *) weight_data)[ib], lane);
    }
    g = isfinite(g) ? g : 0.0f;
    if (gclip > 0.0f) {
        g = fmaxf(-gclip, fminf(gclip, g));
    }
    float momentum_update = beta1 * momentum_value + (1.0f - beta1) * g;
    momentum_update = isfinite(momentum_update) ? momentum_update : 0.0f;
    momentum_update = fmaxf(-128.0f * 65504.0f, fminf(128.0f * 65504.0f, momentum_update));
    float momentum_new = beta2 * momentum_value + (1.0f - beta2) * g;
    momentum_new = isfinite(momentum_new) ? momentum_new : 0.0f;
    momentum_new = fmaxf(-128.0f * 65504.0f, fminf(128.0f * 65504.0f, momentum_new));
    if (scale_blocks != 0 && pars[5] == -2 && pars[6] >= 0.0f) {
        const float magnitude = fabsf(momentum_update);
        alpha *= isfinite(magnitude) && magnitude > 0 ? magnitude / (magnitude + pars[6]) : 0.0f;
    }
    const float direction = momentum_update > 0.0f ? 1.0f : (momentum_update < 0.0f ? -1.0f : 0.0f);
    float next_residual = fmaf(-alpha, direction + wd * weight_old, residual_value);
    float target = fp32_residual ? weight_old + next_residual : weight_old + residual_value - alpha * (direction + wd * weight_old);
    const float unclipped = target;
    target = isfinite(target) ? target : weight_old;
    if constexpr (weight_type != GGML_TYPE_MXFP4) {
        const float limit = weight_type == GGML_TYPE_Q8_0 ? 128.0f * 65504.0f : 8.0f * 65504.0f;
        target = fmaxf(-limit, fminf(limit, target));
    }

    if (fp32_residual && target != unclipped) next_residual = target - weight_old;

    float weight_new;
    if constexpr (weight_type == GGML_TYPE_MXFP4) {
        const float amax =
            warp_reduce_max(fabsf(target));

        int exponent_i32 = 0;
        float scale = 0.0f;
        float inv_scale = 0.0f;

        if (lane == 0) {
            if (amax > 0.0f) {
                const uint32_t bits =
                    __float_as_uint(amax);

                const int fp32_exponent =
                    (int) ((bits >> 23) & 0xff);

                //
                // For normal FP32:
                //
                // floor(log2(x)) - 2 + 127
                //   == biased_exponent - 2
                //
                // exponent <= 2, including subnormals,
                // clamps to E8M0 exponent 0 anyway.
                //
                exponent_i32 =
                    fp32_exponent > 2
                        ? fp32_exponent - 2
                        : 0;

                if (exponent_i32 > 254) {
                    exponent_i32 = 254;
                }
            } else {
                exponent_i32 = 0;
            }

            scale =
                ggml_cuda_e8m0_to_fp32(
                    (uint8_t) exponent_i32
                ) * 0.5f;

            inv_scale =
                scale != 0.0f
                    ? 1.0f / scale
                    : 0.0f;
        }
        exponent_i32 =
            __shfl_sync(
                0xffffffff,
                exponent_i32,
                0
            );

        scale =
            __shfl_sync(
                0xffffffff,
                scale,
                0
            );

        inv_scale =
            __shfl_sync(
                0xffffffff,
                inv_scale,
                0
            );

        const uint8_t exponent =
            (uint8_t) exponent_i32;
        const int q =
            mxfp4_best_index(
                target,
                inv_scale
            );
        const int q_hi = __shfl_sync(0xffffffff, q, (lane + 16) & 31);
        if (lane == 0) {
            ((block_mxfp4 *) weight_data)[ib].e = exponent;
        }
        if (lane < 16) {
            ((block_mxfp4 *) weight_data)[ib].qs[lane] = q | (q_hi << 4);
        }
        weight_new = scale * kvalues_mxfp4[q];
    } else {
        constexpr bool q8 = weight_type == GGML_TYPE_Q8_0;
        const float old_scale = q8 ? __half2float(((const block_q8_0 *) weight_data)[ib].d) :
                                    __half2float(((const block_q4_0 *) weight_data)[ib].d);
        const float scale = warp_signed_absmax(target) / (q8 ? -128.0f : -8.0f);
        const float inverse = scale != 0.0f ? 1.0f / scale : 0.0f;
        int q = q8 ? max(-128, min(127, (int) roundf(target * inverse))) :
                     max(0, min(15, (int) (target * inverse + 8.5f)));
        const float old_inverse = old_scale != 0.0f ? 1.0f / old_scale : 0.0f;
        const int old_q = q8 ? (int) fmaxf(-128.0f, fminf(127.0f, roundf(target * old_inverse))) :
                              (int) fmaxf(0.0f, fminf(15.0f, target * old_inverse + 8.5f));
        const float candidate = __half2float(__float2half(scale)) * (q8 ? q : q - 8);
        const float old_candidate = old_scale * (q8 ? old_q : old_q - 8);
        const float error = target - candidate;
        const float old_error = target - old_candidate;
        // Keep the existing scale when it gives a closer projection of the update.
        const bool reuse = warp_reduce_sum<32>(old_error * old_error) <= warp_reduce_sum<32>(error * error);
        float stored_scale = reuse ? old_scale : scale;
        q = reuse ? old_q : q;
        weight_new = reuse ? old_candidate : candidate;
        if (fp32_residual) {
            const int original_q = q8 ? ((const block_q8_0 *) weight_data)[ib].qs[lane] :
                (lane < 16 ? ((const block_q4_0 *) weight_data)[ib].qs[lane] & 15 :
                              ((const block_q4_0 *) weight_data)[ib].qs[lane & 15] >> 4);
            const float code = q8 ? original_q : original_q - 8;
            const float norm = warp_reduce_sum<32>(code * code);
            const float fitted = norm > 0 ? warp_reduce_sum<32>(target * code) / norm : old_scale;
            const float fitted_scale = __half2float(__float2half(fmaxf(-65504.0f, fminf(65504.0f, fitted))));
            const float fitted_value = fitted_scale * code;
            const float fitted_error = target - fitted_value;
            const float selected_error = target - weight_new;
            if (warp_reduce_sum<32>(fitted_error * fitted_error) < warp_reduce_sum<32>(selected_error * selected_error)) {
                stored_scale = fitted_scale;
                q = original_q;
                weight_new = fitted_value;
            }
        }
        if (!__all_sync(0xffffffff, target == weight_old)) {
            if constexpr (q8) {
                if (lane == 0) ((block_q8_0 *) weight_data)[ib].d = __float2half(stored_scale);
                ((block_q8_0 *) weight_data)[ib].qs[lane] = (int8_t) q;
            } else {
                const int q_hi = __shfl_sync(0xffffffff, q, (lane + 16) & 31);
                if (lane == 0) ((block_q4_0 *) weight_data)[ib].d = __float2half(stored_scale);
                if (lane < 16) ((block_q4_0 *) weight_data)[ib].qs[lane] = q | (q_hi << 4);
            }
        } else {
            weight_new = weight_old;
        }
    }

    //
    // ============================================================
    // Residual Q4_0 update
    // ============================================================
    //

    if (fp32_residual) {
        const float value = next_residual + (weight_old - weight_new);
        ((float *) residual_data)[ib*32 + lane] = isfinite(value) ? value : 0.0f;
    } else if (residual_kind != 0) {

    float residual_new =
        target - weight_new;
    residual_new = isfinite(residual_new) ? residual_new : 0.0f;
    residual_new = fmaxf(-8.0f * 65504.0f, fminf(8.0f * 65504.0f, residual_new));

    if (residual_kind == 2) {
        qlion_qat_store_iq4(residual_iq4 + ib, residual_new, lane, fast_state_scale, residual_old_scale);
    } else {
        qlion_qat_store_q8_reuse(residual_q8 + ib, residual_new, lane, fast_state_scale, residual_old_scale);
    }
    } else {
    float residual_new =
        target - weight_new;

    residual_new =
        isfinite(residual_new)
            ? residual_new
            : 0.0f;

    residual_new =
        fmaxf(
            -8.0f * 65504.0f,
            fminf(
                8.0f * 65504.0f,
                residual_new
            )
        );


    //
    // 최종적으로 Q4_0에 쓸 값들.
    //
    // residual_scale:
    //   block_q4_0.d 에 저장할 scale
    //
    // residual_inverse:
    //   quantization할 때 사용할 1 / scale
    //
    // residual_q:
    //   현재 lane의 4-bit code
    //
    float residual_scale   = 0.0f;
    float residual_inverse = 0.0f;
    int   residual_q       = 8;


    //
    // fast path가 실제 성공했는지.
    //
    // 이 값은 __all_sync() 결과이기 때문에
    // warp 내 32 lanes 모두 동일한 값을 갖는다.
    //
    bool reused_residual_scale = false;


    //
    // ------------------------------------------------------------
    // Fast path:
    // 이전 step에서 사용한 Q4_0 scale을 그대로 재사용해 본다.
    // ------------------------------------------------------------
    //
    if (fast_state_scale) {

        float old_scale   = 0.0f;
        float old_inverse = 0.0f;

        //
        // scale은 block당 하나뿐이므로
        // lane 0만 half -> float 변환 + reciprocal 수행.
        //
        if (lane == 0) {

            old_scale =
                residual_old_scale;

            if (old_scale != 0.0f &&
                isfinite(old_scale)) {

                old_inverse =
                    1.0f / old_scale;
            }
        }

        //
        // lane 0이 계산한 값을 warp 전체에 broadcast.
        //
        old_scale =
            __shfl_sync(
                0xffffffff,
                old_scale,
                0
            );

        old_inverse =
            __shfl_sync(
                0xffffffff,
                old_inverse,
                0
            );

        //
        // 기존 Q4_0 quantization 공식 그대로.
        //
        // q = int(value / scale + 8.5)
        //
        const float qf =
            residual_new *
            old_inverse +
            8.5f;

        //
        // 중요한 부분.
        //
        // old scale을 그대로 썼을 때
        // 현재 lane의 값이 q=0..15 범위 안에
        // clamp 없이 들어오는가?
        //
        const bool lane_fits =
            old_inverse != 0.0f &&
            isfinite(qf) &&
            qf >= 0.0f &&
            qf < 16.0f;

        //
        // 32개 값 중 단 하나라도 범위를 넘으면
        // 이 block 전체의 scale reuse를 포기한다.
        //
        reused_residual_scale =
            __all_sync(
                0xffffffff,
                lane_fits
            );

        //
        // 32 lanes 모두 representable하면
        // reduction 없이 old scale 재사용.
        //
        if (reused_residual_scale) {

            residual_scale =
                old_scale;

            residual_inverse =
                old_inverse;

            residual_q =
                (int) qf;
        }
    }


    //
    // ------------------------------------------------------------
    // Slow / exact fresh-scale path.
    //
    // --qat-fast-state-scale이 꺼졌거나,
    // scale reuse가 실패했을 때만 실행.
    // ------------------------------------------------------------
    //
    if (!reused_residual_scale) {

        //
        // 이 reduction 하나로
        // absmax + signed max를 동시에 얻는다.
        //
        float residual_signed_max =
            warp_signed_absmax(
                residual_new
            );

        const float residual_absmax =
            fabsf(
                residual_signed_max
            );

        //
        // 기존 subnormal 보호 로직 유지.
    // 너무 작은 residual은 전부 0으로 취급.
    //
        if (residual_absmax > 0.0f &&
            residual_absmax <
                8.0f * 0x1p-24f) {

            residual_new = 0.0f;
            residual_signed_max = 0.0f;
        }

        //
        // 기존 Q4_0 scale 계산.
        //
        residual_scale =
            residual_signed_max /
            -8.0f;

        residual_inverse = residual_scale != 0.0f ? 1.0f / residual_scale : 0.0f;

        //
        // 기존 Q4_0 code 계산.
        //
        residual_q =
            min(
                15,
                (int) (
                    residual_new *
                    residual_inverse +
                    8.5f
                )
            );
    }


    //
    // Q4_0 packing.
    // lane 0..15가 두 개씩 묶어서 byte 하나를 저장.
    //
    const int residual_q_hi =
        __shfl_sync(
            0xffffffff,
            residual_q,
            (lane + 16) & 31
        );


    //
    // scale 저장.
    //
    if (lane == 0) {

        residual[ib].d =
            __float2half(
                residual_scale
            );
    }


    //
    // 32개의 4-bit 값을
    // 16 bytes로 packing.
    //
    if (lane < 16) {

        residual[ib].qs[lane] =
            residual_q |
            (residual_q_hi << 4);
    }


    //
    // ============================================================
    // Momentum Q8_0 update
    // ============================================================
    //

    }

    if (momentum_kind == 2) {
        qlion_store_bf16(momentum_data, ib * 32 + lane, momentum_new);
    } else if (momentum_kind == 1) {

        qlion_qat_store_iq4(momentum_iq4 + ib, momentum_new, lane, fast_state_scale, momentum_old_scale);

    } else {

    float momentum_scale   = 0.0f;
    float momentum_inverse = 0.0f;
    int   momentum_q       = 0;

    bool reused_momentum_scale = false;


    //
    // ------------------------------------------------------------
    // Fast path:
    // 이전 Q8_0 scale 재사용 시도.
    // ------------------------------------------------------------
    //
    if (fast_state_scale) {

        float old_scale   = 0.0f;
        float old_inverse = 0.0f;

        if (lane == 0) {

            old_scale =
                momentum_old_scale;

            if (old_scale != 0.0f &&
                isfinite(old_scale)) {

                old_inverse =
                    1.0f /
                    old_scale;
            }
        }

        //
        // warp broadcast
        //
        old_scale =
            __shfl_sync(
                0xffffffff,
                old_scale,
                0
            );

        old_inverse =
            __shfl_sync(
                0xffffffff,
                old_inverse,
                0
            );

        //
        // 기존 momentum quantization은 roundf().
        //
        // 여기서 round까지 한 결과가
        // 실제 int8 범위 안에 있는지 검사.
        //
        const float qf =
            roundf(
                momentum_new *
                old_inverse
            );

        const bool lane_fits =
            old_inverse != 0.0f &&
            isfinite(qf) &&
            qf >= -128.0f &&
            qf <= 127.0f;

        //
        // 모든 32 lanes가 들어갈 때만
        // old Q8 scale 사용.
        //
        reused_momentum_scale =
            __all_sync(
                0xffffffff,
                lane_fits
            );

        if (reused_momentum_scale) {

            momentum_scale =
                old_scale;

            momentum_inverse =
                old_inverse;

            momentum_q =
                (int) qf;
        }
    }


    //
    // ------------------------------------------------------------
    // Fresh Q8 scale path
    // ------------------------------------------------------------
    //
    if (!reused_momentum_scale) {

        //
        // block 전체 max magnitude 한 번 계산.
        //
        const float momentum_signed_max =
            warp_signed_absmax(
                momentum_new
            );

        //
        // 기존 코드와 동일.
    // signed max를 -128에 대응시킨다.
    //
        momentum_scale =
            momentum_signed_max /
            -128.0f;

        momentum_inverse = momentum_scale != 0.0f ? 1.0f / momentum_scale : 0.0f;

        //
        // 기존 Q8_0 quantization.
        //
        momentum_q =
            max(
                -128,
                min(
                    127,
                    (int) roundf(
                        momentum_new *
                        momentum_inverse
                    )
                )
            );
    }


    //
    // Q8_0 scale 저장.
    //
    if (lane == 0) {

        momentum[ib].d =
            __float2half(
                momentum_scale
            );
    }


    //
    // lane 하나 = int8 하나.
    // packing 필요 없음.
    //
    momentum[ib].qs[lane] =
        momentum_q;

    }
}


static __device__ __forceinline__ void opt_step_qlion_qat_apply_q2_0(
        void * __restrict__ weight_data,
        void * __restrict__ momentum_data,
        const int momentum_kind,
        void * __restrict__ residual_data,
        const int residual_kind,
        const float * __restrict__ pars,
        int64_t scale_blocks,
        int explicit_beta2,
        int64_t ib,
        int lane,
        float g_low,
        float g_high) {

    block_q2_0 * weight = (block_q2_0 *) weight_data + ib;
    block_q8_0 * momentum_q8 = (block_q8_0 *) momentum_data;
    block_iq4_nl * momentum_iq4 = (block_iq4_nl *) momentum_data;
    block_q4_0 * residual_q4 = (block_q4_0 *) residual_data;
    block_q8_0 * residual_q8 = (block_q8_0 *) residual_data;
    block_iq4_nl * residual_iq4 = (block_iq4_nl *) residual_data;

    const int64_t ib0 = 2 * ib;
    const int64_t ib1 = ib0 + 1;

    const float alpha = qlion_qat_alpha(pars, scale_blocks, ib);
    const float beta1 = pars[1];
    const float beta2 = explicit_beta2 ? pars[8] : pars[1];
    const float wd = pars[2];
    const float gclip = pars[3];
    const bool fast_state_scale = pars[4] != 0.0f;
    const bool fused_scale = scale_blocks != 0 && (pars[5] == -32 || pars[5] == -1 || pars[5] == -2);

    float momentum_old_scale[2];
    float momentum_value[2];
    for (int h = 0; h < 2; ++h) {
        const int64_t i = ib0 + h;
        if (momentum_kind == 0) {
            momentum_old_scale[h] = __half2float(momentum_q8[i].d);
            momentum_value[h] = momentum_old_scale[h] * (float) momentum_q8[i].qs[lane];
        } else if (momentum_kind == 1) {
            momentum_old_scale[h] = __half2float(momentum_iq4[i].d);
            momentum_value[h] = iq4_nl_value(momentum_iq4[i], lane);
        } else {
            momentum_old_scale[h] = 1.0f;
            momentum_value[h] = qlion_load_bf16(momentum_data, i * 32 + lane);
        }
    }

    float alpha_group[2] = { alpha, alpha };
    if (fused_scale && pars[5] == -32 && pars[6] >= 0.0f) {
        for (int h = 0; h < 2; ++h) {
            const float v = isfinite(momentum_old_scale[h]) ? momentum_value[h] : 0.0f;
            float sum = v * v;
            for (int mask = 16; mask > 0; mask >>= 1) {
                sum += __shfl_xor_sync(0xffffffff, sum, mask, 32);
            }
            const float rms = sqrtf(sum / 32.0f);
            alpha_group[h] *= isfinite(rms) && rms > 0.0f ? 1.0f / (1.0f + pars[6] / rms) : 0.0f;
        }
    }

    const float residual_old_scale[2] = {
        residual_kind == 1 ? 0.0f : residual_kind == 0 ? __half2float(residual_q4[ib0].d) :
        residual_kind == 2 ? __half2float(residual_iq4[ib0].d) : __half2float(residual_q8[ib0].d),
        residual_kind == 1 ? 0.0f : residual_kind == 0 ? __half2float(residual_q4[ib1].d) :
        residual_kind == 2 ? __half2float(residual_iq4[ib1].d) : __half2float(residual_q8[ib1].d),
    };
    const float residual_value[2] = {
        residual_kind == 1 ? ((const float *) residual_data)[ib0 * 32 + lane] :
        residual_kind == 0 ? q4_0_value(residual_q4[ib0], lane) :
        residual_kind == 2 ? iq4_nl_value(residual_iq4[ib0], lane) : q8_0_value(residual_q8[ib0], lane),
        residual_kind == 1 ? ((const float *) residual_data)[ib1 * 32 + lane] :
        residual_kind == 0 ? q4_0_value(residual_q4[ib1], lane) :
        residual_kind == 2 ? iq4_nl_value(residual_iq4[ib1], lane) : q8_0_value(residual_q8[ib1], lane),
    };
    const float weight_old[2] = { q2_0_value(*weight, lane), q2_0_value(*weight, lane + 32) };

    float momentum_new[2];
    float target[2];
    float next_residual[2];
    const float g_in[2] = { g_low, g_high };
    for (int h = 0; h < 2; ++h) {
        float g = isfinite(g_in[h]) ? g_in[h] : 0.0f;
        if (gclip > 0.0f) {
            g = fmaxf(-gclip, fminf(gclip, g));
        }
        float a = alpha_group[h];
        if (fused_scale && pars[5] == -1 && pars[6] >= 0.0f) {
            const float magnitude = fabsf(momentum_value[h]);
            a = alpha * (isfinite(magnitude) && magnitude > 0.0f ? magnitude / (magnitude + pars[6]) : 0.0f);
        }
        float momentum_update = beta1 * momentum_value[h] + (1.0f - beta1) * g;
        momentum_update = isfinite(momentum_update) ? momentum_update : 0.0f;
        momentum_update = fmaxf(-128.0f * 65504.0f, fminf(128.0f * 65504.0f, momentum_update));
        float m = beta2 * momentum_value[h] + (1.0f - beta2) * g;
        m = isfinite(m) ? m : 0.0f;
        m = fmaxf(-128.0f * 65504.0f, fminf(128.0f * 65504.0f, m));
        momentum_new[h] = m;
        if (fused_scale && pars[5] == -2 && pars[6] >= 0.0f) {
            const float magnitude = fabsf(momentum_update);
            a = alpha * (isfinite(magnitude) && magnitude > 0.0f ? magnitude / (magnitude + pars[6]) : 0.0f);
        }
        const float direction = momentum_update > 0.0f ? 1.0f : (momentum_update < 0.0f ? -1.0f : 0.0f);
        float r = fmaf(-a, direction + wd * weight_old[h], residual_value[h]);
        float t = residual_kind == 1 ? weight_old[h] + r :
                  weight_old[h] + residual_value[h] - a * (direction + wd * weight_old[h]);
        const float unclipped = t;
        t = isfinite(t) ? t : weight_old[h];
        const float limit = 2.0f * 65504.0f;
        t = fmaxf(-limit, fminf(limit, t));
        if (residual_kind == 1 && t != unclipped) {
            r = t - weight_old[h];
        }
        target[h] = t;
        next_residual[h] = r;
    }

    const float amax = warp_reduce_max(fmaxf(fabsf(target[0]), fabsf(target[1])));
    const float d = amax;
    const float inverse = d > 0.0f ? 1.0f / d : 0.0f;
    const int q0 = max(0, min(3, (int) roundf(target[0] * inverse) + 1));
    const int q1 = max(0, min(3, (int) roundf(target[1] * inverse) + 1));
    if (lane == 0) {
        weight->d = __float2half(d);
    }
    const int base = (lane & 7) * 4;
    const bool high = lane >= 8;
    int packed = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int ql = __shfl_sync(0xffffffff, q0, base + k);
        const int qh = __shfl_sync(0xffffffff, q1, base + k);
        packed |= (high ? qh : ql) << (2 * k);
    }
    if (lane < 16) {
        weight->qs[lane] = (uint8_t) packed;
    }
    const float stored_scale = __half2float(__float2half(d));
    const float weight_new[2] = {
        stored_scale * (float) (q0 - 1),
        stored_scale * (float) (q1 - 1),
    };

    for (int h = 0; h < 2; ++h) {
        const int64_t i = ib0 + h;
        float residual_new = target[h] - weight_new[h];
        residual_new = isfinite(residual_new) ? residual_new : 0.0f;
        residual_new = fmaxf(-8.0f * 65504.0f, fminf(8.0f * 65504.0f, residual_new));
        if (residual_kind == 1) {
            const float value = next_residual[h] + (weight_old[h] - weight_new[h]);
            ((float *) residual_data)[i * 32 + lane] = isfinite(value) ? value : 0.0f;
        } else if (residual_kind == 0) {
            qlion_qat_store_q4_0(residual_q4 + i, residual_new, lane, fast_state_scale, residual_old_scale[h]);
        } else if (residual_kind == 2) {
            qlion_qat_store_iq4(residual_iq4 + i, residual_new, lane, fast_state_scale, residual_old_scale[h]);
        } else {
            qlion_qat_store_q8_reuse(residual_q8 + i, residual_new, lane, fast_state_scale, residual_old_scale[h]);
        }
        if (momentum_kind == 0) {
            qlion_qat_store_q8_reuse(momentum_q8 + i, momentum_new[h], lane, fast_state_scale, momentum_old_scale[h]);
        } else if (momentum_kind == 1) {
            qlion_qat_store_iq4(momentum_iq4 + i, momentum_new[h], lane, fast_state_scale, momentum_old_scale[h]);
        } else {
            qlion_store_bf16(momentum_data, i * 32 + lane, momentum_new[h]);
        }
    }
}

template<ggml_type weight_type>
static __global__ void
opt_step_qlion_qat_tied_apply(
        void * __restrict__
            weight_data,

        const float * __restrict__
            tile_grad,

        void * __restrict__
            momentum_data,

        const int
            momentum_kind,

        void * __restrict__
            residual_data,

        const int
            residual_kind,

        const float * __restrict__
            pars,
        int64_t scale_blocks,
        int explicit_beta2,

        int64_t n_blocks_row,

        int64_t row_base,
        int64_t tile_rows) {

    const int warp =
        threadIdx.x >> 5;

    const int lane =
        threadIdx.x & 31;

    const int64_t task =
        (int64_t) blockIdx.x *
            QLION_QAT_WARPS_PER_BLOCK +
        warp;

    const int64_t total_tasks =
        tile_rows *
        n_blocks_row;

    if (task >=
        total_tasks) {

        return;
    }

    const int64_t local_row =
        task /
        n_blocks_row;

    const int64_t block =
        task %
        n_blocks_row;

    const int64_t global_row =
        row_base +
        local_row;

    const int64_t ib =
        global_row *
            n_blocks_row +
        block;

    const int64_t cols =
        n_blocks_row *
        32;

    const float g =
        tile_grad[
            block * 32 +
            lane +
            cols *
                local_row
        ];

    opt_step_qlion_qat_apply<weight_type>(
        weight_data,
        momentum_data,
        momentum_kind,
        residual_data,
        residual_kind,
        pars,
        scale_blocks,
        explicit_beta2,
        ib,
        lane,
        g
    );
}

static __global__ void
qlion_qat_tied_add_sparse(
        const float * __restrict__
            sparse_grad,

        const int32_t * __restrict__
            ids,

        float * __restrict__
            tile_grad,

        int64_t cols,
        int64_t n_indices,

        int64_t row_base,
        int64_t tile_rows) {

    const int64_t index =
        blockIdx.x;

    if (index >=
        n_indices) {

        return;
    }

    const int32_t row =
        ids[index];

    if (row <
            row_base ||
        row >=
            row_base +
            tile_rows) {

        return;
    }

    const int64_t local_row =
        (int64_t) row -
        row_base;

    for (int64_t col =
             threadIdx.x;

         col < cols;

         col +=
             blockDim.x) {

        //
        // Duplicate token ids are possible,
        // therefore atomicAdd is required.
        //
        atomicAdd(
            &tile_grad[
                col +
                cols *
                    local_row
            ],

            sparse_grad[
                col +
                cols *
                    index
            ]
        );
    }
}

template<bool grad_q8, bool quantize_grad = false>
static __global__ void acc_qlion_qat(
        block_q8_0 * __restrict__ accumulator,
        const void * __restrict__ grad,
        int64_t n_blocks,
        bool reset) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = (int64_t) blockIdx.x * QLION_QAT_WARPS_PER_BLOCK + warp;
    if (ib >= n_blocks) {
        return;
    }

    if (reset && grad_q8) {
        if (lane == 0) {
            accumulator[ib].d = ((const block_q8_0 *) grad)[ib].d;
        }
        accumulator[ib].qs[lane] = ((const block_q8_0 *) grad)[ib].qs[lane];
        return;
    }

    const float old = reset ? 0.0f : __half2float(accumulator[ib].d) * (float) accumulator[ib].qs[lane];
    float g = grad_q8
        ? __half2float(((const block_q8_0 *) grad)[ib].d) * ((const block_q8_0 *) grad)[ib].qs[lane]
        : ((const float *) grad)[ib * 32 + lane];
    if constexpr (quantize_grad) {
        const float vmax = warp_signed_absmax(isnan(g) ? 0.0f : g);
        const float scale = (vmax == 0.0f ? 0.0f : vmax) / -128.0f;
        const float inverse = scale != 0.0f ? 1.0f / scale : 0.0f;
        const int8_t q = (int8_t) max(-128, min(127, (int) roundf(g * inverse)));
        const half stored_scale = __float2half(scale);
        if (reset) {
            if (lane == 0) {
                accumulator[ib].d = stored_scale;
            }
            accumulator[ib].qs[lane] = q;
            return;
        }
        // Preserve the intermediate Q8 block's FP16 scale before accumulation.
        g = __half2float(stored_scale) * q;
    }
    const float safe_g = isfinite(g) ? g : 0.0f;
    const float value = old + safe_g;
    qlion_qat_store_q8(accumulator + ib, isfinite(value) ? fmaxf(-128.0f * 65504.0f, fminf(128.0f * 65504.0f, value)) : 0.0f, lane);
}

static __device__ uint32_t qlion_qat_row_hash(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    value ^= value >> 16;
    return value;
}

static __global__ void acc_qlion_qat_rows_index(
        int32_t * __restrict__ state_ids,
        int32_t * __restrict__ state_hash,
        int32_t * __restrict__ state_count,
        int32_t * __restrict__ micro_slots,
        int32_t * __restrict__ micro_next,
        const int32_t * __restrict__ ids,
        int32_t capacity,
        int32_t hash_capacity,
        int32_t n_indices,
        bool rehash) {
    if (rehash) {
        assert(*state_count >= 0 && *state_count <= capacity);
        for (int32_t slot = 0; slot < *state_count; ++slot) {
            const int32_t row = state_ids[slot];
            assert(row >= 0);
            uint32_t bucket = qlion_qat_row_hash((uint32_t) row) & (hash_capacity - 1);
            while (state_hash[bucket] >= 0) {
                bucket = (bucket + 1) & (hash_capacity - 1);
            }
            state_hash[bucket] = slot;
        }
    }
    for (int32_t slot = 0; slot < capacity; ++slot) {
        micro_slots[slot] = -1;
    }
    for (int32_t index = 0; index < n_indices; ++index) {
        micro_next[index] = -1;
        const int32_t row = ids[index];
        assert(row >= 0);
        uint32_t bucket = qlion_qat_row_hash((uint32_t) row) & (hash_capacity - 1);
        while (state_hash[bucket] >= 0 && state_ids[state_hash[bucket]] != row) {
            bucket = (bucket + 1) & (hash_capacity - 1);
        }
        int32_t slot = state_hash[bucket];
        if (slot < 0) {
            slot = (*state_count)++;
            assert(slot < capacity);
            state_ids[slot] = row;
            state_hash[bucket] = slot;
        }
        const int32_t previous = micro_slots[slot];
        micro_slots[capacity + index] = previous < 0 ? -slot - 1 : slot;
        if (previous >= 0) {
            micro_next[previous] = index;
        }
        micro_slots[slot] = index;
    }
}

static __global__ void acc_qlion_qat_rows(
        block_q8_0 * __restrict__ accumulator,
        const int32_t * __restrict__ micro_slots,
        const int32_t * __restrict__ micro_next,
        const float * __restrict__ grad,
        int64_t capacity,
        int64_t n_indices,
        int64_t n_blocks_row) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t task = (int64_t) blockIdx.x * QLION_QAT_WARPS_PER_BLOCK + warp;
    if (task >= n_indices * n_blocks_row) {
        return;
    }
    const int64_t index = task / n_blocks_row;
    const int64_t block = task % n_blocks_row;
    const int32_t encoded = micro_slots[capacity + index];
    if (encoded >= 0) {
        return;
    }
    const int32_t slot = -encoded - 1;
    const int64_t ib = slot * n_blocks_row + block;
    float value = __half2float(accumulator[ib].d) * (float) accumulator[ib].qs[lane];
    for (int32_t occurrence = index; occurrence >= 0; occurrence = micro_next[occurrence]) {
        const float grad_value = grad[(int64_t) occurrence * n_blocks_row * 32 + block * 32 + lane];
        const float g = isfinite(grad_value) ? grad_value : 0.0f;
        const float sum = value + g;
        value = isfinite(sum) ? fmaxf(-128.0f * 65504.0f, fminf(128.0f * 65504.0f, sum)) : 0.0f;
    }
    qlion_qat_store_q8(accumulator + ib, value, lane);
}

static __global__ void acc_qlion_qat_tied(
        block_q8_0 * __restrict__ accumulator,
        const float * __restrict__ dense_a,
        const float * __restrict__ dense_b,
        const float * __restrict__ sparse_grad,
        const int32_t * __restrict__ sparse_ids,
        int64_t n_blocks,
        int64_t n_blocks_row,
        int64_t rows,
        int64_t k,
        int64_t n_indices,
        bool reset) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = (int64_t) blockIdx.x * QLION_QAT_WARPS_PER_BLOCK + warp;
    if (ib >= n_blocks) {
        return;
    }

    const int64_t row = ib / n_blocks_row;
    const int64_t col = (ib % n_blocks_row) * 32 + lane;
    const int64_t cols = n_blocks_row * 32;
    float g = 0.0f;
    for (int64_t i = 0; i < k; ++i) {
        g += dense_a[col + cols * i] * dense_b[row + rows * i];
    }
    for (int64_t i = 0; i < n_indices; ++i) {
        if (sparse_ids[i] == row) {
            g += sparse_grad[col + cols * i];
        }
    }

    const float old = reset ? 0.0f : __half2float(accumulator[ib].d) * (float) accumulator[ib].qs[lane];
    const float value = old + (isfinite(g) ? g : 0.0f);
    qlion_qat_store_q8(accumulator + ib, isfinite(value) ? fmaxf(-128.0f * 65504.0f, fminf(128.0f * 65504.0f, value)) : 0.0f, lane);
}

template<ggml_type weight_type, bool grad_q8>
static __global__ void opt_step_qlion_qat(
        void * __restrict__ weight_data,
        const void * __restrict__ grad,
        void * __restrict__ momentum_data,
        const int momentum_kind,
        void * __restrict__ residual_data,
        const int residual_kind,
        const float * __restrict__ pars,
        int64_t scale_blocks,
        int explicit_beta2,
        int64_t n_blocks) {

    const int warp =
        threadIdx.x >> 5;

    const int lane =
        threadIdx.x & 31;

    const int64_t ib =
        (int64_t) blockIdx.x *
            QLION_QAT_WARPS_PER_BLOCK +
        warp;

    if (ib >= n_blocks) {
        return;
    }

    const float g = grad_q8
        ? __half2float(((const block_q8_0 *) grad)[ib].d) * (float) ((const block_q8_0 *) grad)[ib].qs[lane]
        : ((const float *) grad)[ib * 32 + lane];

    opt_step_qlion_qat_apply<weight_type>(
        weight_data,
        momentum_data,
        momentum_kind,
        residual_data,
        residual_kind,
        pars,
        scale_blocks,
        explicit_beta2,
        ib,
        lane,
        g
    );
}


template <bool grad_q8>
static __global__ void opt_step_qlion_qat_q2_0(
        void * __restrict__ weight_data,
        const void * __restrict__ grad,
        void * __restrict__ momentum_data,
        const int momentum_kind,
        void * __restrict__ residual_data,
        const int residual_kind,
        const float * __restrict__ pars,
        int64_t scale_blocks,
        int explicit_beta2,
        int64_t n_blocks) {

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = (int64_t) blockIdx.x * QLION_QAT_WARPS_PER_BLOCK + warp;
    if (ib >= n_blocks) {
        return;
    }

    float g0;
    float g1;
    if constexpr (grad_q8) {
        const block_q8_0 * g = (const block_q8_0 *) grad + 2 * ib;
        g0 = __half2float(g[0].d) * (float) g[0].qs[lane];
        g1 = __half2float(g[1].d) * (float) g[1].qs[lane];
    } else {
        const float * g = (const float *) grad + ib * 64;
        g0 = g[lane];
        g1 = g[32 + lane];
    }

    opt_step_qlion_qat_apply_q2_0(weight_data, momentum_data, momentum_kind, residual_data,
        residual_kind, pars, scale_blocks, explicit_beta2, ib, lane, g0, g1);
}

static __global__ void qlion_qat_id_gather_expert_batch_padded(
        const float * __restrict__ activations,
        const float * __restrict__ grad,
        const int32_t * __restrict__ expert_offsets,
        const int32_t * __restrict__ routes,
        float * __restrict__ a_gathered,
        float * __restrict__ g_gathered,
        int64_t cols,
        int64_t rows,
        int64_t n_act_used,
        int64_t n_used,
        int64_t expert_base,
        int64_t batch_count,
        int64_t cap) {

    const int64_t per_slot =
        cols + rows;

    const int64_t per_expert =
        cap * per_slot;

    const int64_t total =
        batch_count * per_expert;

    const int64_t i =
        (int64_t) blockIdx.x * blockDim.x +
        threadIdx.x;

    if (i >= total) {
        return;
    }

    const int64_t batch_expert =
        i / per_expert;

    const int64_t local =
        i - batch_expert * per_expert;

    const int64_t slot =
        local / per_slot;

    const int64_t j =
        local - slot * per_slot;

    const int64_t expert =
        expert_base + batch_expert;

    const int32_t begin =
        expert_offsets[expert];

    const int32_t end =
        expert_offsets[expert + 1];

    const int64_t route_pos =
        (int64_t) begin + slot;

    const bool valid =
        route_pos < end;

    int64_t route = 0;

    if (valid) {
        route = routes[route_pos];
    }

    if (j < cols) {
        float value = 0.0f;

        if (valid) {
            const int64_t used =
                route % n_used;

            const int64_t token =
                route / n_used;

            const int64_t act_used =
                used % n_act_used;

            const int64_t act_route =
                act_used +
                n_act_used * token;

            value =
                activations[
                    j +
                    cols * act_route
                ];
        }

        a_gathered[
            batch_expert * cols * cap +
            j +
            cols * slot
        ] = value;

    } else {
        const int64_t row =
            j - cols;

        float value = 0.0f;

        if (valid) {
            value =
                grad[
                    row +
                    rows * route
                ];
        }

        g_gathered[
            batch_expert * rows * cap +
            row +
            rows * slot
        ] = value;
    }
}

template<ggml_type weight_type, bool direct = false>
static __global__ void opt_step_qlion_qat_id_apply_gemm(
        void * __restrict__ weight_data,
        const float * __restrict__ expert_grad,
        const float * __restrict__ activations,
        const float * __restrict__ grad,
        const int32_t * __restrict__ expert_offsets,
        const int32_t * __restrict__ routes,
        void * __restrict__ momentum_data,
        const int momentum_kind,
        void * __restrict__ residual_data,
        const int residual_kind,
        const float * __restrict__ pars,
        int64_t scale_blocks,
        int explicit_beta2,
        int64_t n_blocks_row,
        int64_t n_rows,
        int32_t n_act_used,
        int32_t n_used,
        int64_t expert_base,
        int64_t batch_count,
        int64_t cap) {

    const int warp =
        threadIdx.x >> 5;

    const int lane =
        threadIdx.x & 31;

    // Each grid row owns one expert; no expert-index division is needed.
    const int64_t local_ib = (int64_t) blockIdx.x * QLION_QAT_WARPS_PER_BLOCK + warp;
    const int64_t n_blocks_expert = n_blocks_row * n_rows;
    const int64_t batch_expert = blockIdx.y;
    if (local_ib >= n_blocks_expert || batch_expert >= batch_count) {
        return;
    }

    const int64_t task = batch_expert * n_blocks_expert + local_ib;
    const int64_t expert = expert_base + batch_expert;
    float g = 0.0f;
    if constexpr (!direct) {
        g = expert_grad[task * 32 + lane];
    }

    const int32_t begin =
        expert_offsets[expert];

    const int32_t end =
        expert_offsets[expert + 1];

    const int64_t overflow_begin =
        (int64_t) begin + cap;

    if (overflow_begin < end) {
        const int64_t block = local_ib % n_blocks_row;
        const int64_t row = local_ib / n_blocks_row;
        const int64_t cols = n_blocks_row * 32;
        for (int64_t p = overflow_begin;
             p < end;
             ++p) {

            const int32_t route =
                routes[p];

            const int32_t used =
                route % n_used;

            const int32_t token =
                route / n_used;

            const int32_t act_used =
                used % n_act_used;

            const int64_t act_route =
                act_used +
                (int64_t) n_act_used * token;

            const float a =
                activations[
                    block * 32 +
                    lane +
                    cols * act_route
                ];

            float dg = 0.0f;

            if (lane == 0) {
                dg =
                    grad[
                        row +
                        n_rows * route
                    ];
            }

            dg =
                __shfl_sync(
                    0xffffffff,
                    dg,
                    0
                );

            g =
                fmaf(
                    a,
                    dg,
                    g
                );
        }
    }

    const int64_t global_ib = expert_base * n_blocks_expert + task;

    opt_step_qlion_qat_apply<weight_type>(
        weight_data,
        momentum_data,
        momentum_kind,
        residual_data,
        residual_kind,
        pars,
        scale_blocks,
        explicit_beta2,
        global_ib,
        lane,
        g
    );
}

template<ggml_type weight_type>
static __global__ void opt_step_qlion_qat_rows(
        void * __restrict__ weight_data,
        const float * __restrict__ grad,
        const int32_t * __restrict__ ids,
        void * __restrict__ momentum_data,
        const int momentum_kind,
        void * __restrict__ residual_data,
        const int residual_kind,
        const float * __restrict__ pars,
        int64_t scale_blocks,
        int explicit_beta2,
        int64_t n_blocks_row,
        int64_t n_rows,
        int64_t n_indices) {
    const int warp =
        threadIdx.x >> 5;

    const int lane =
        threadIdx.x & 31;

    const int64_t task =
        (int64_t) blockIdx.x *
            QLION_QAT_WARPS_PER_BLOCK +
        warp;

    const int64_t total_tasks =
        n_indices *
        n_blocks_row;

    if (task >= total_tasks) {
        return;
    }

    const int64_t index =
        task /
        n_blocks_row;

    const int64_t block =
        task %
        n_blocks_row;
    if (index >= n_indices) {
        return;
    }
    const int32_t row = ids[index];
    if (row < 0 || row >= n_rows) {
        return;
    }
    for (int64_t i = 0; i < index; ++i) {
        if (ids[i] == row) {
            return;
        }
    }
    float g = 0.0f;
    for (int64_t i = index; i < n_indices; ++i) {
        if (ids[i] == row) {
            g += grad[i * n_blocks_row * 32 + block * 32 + lane];
        }
    }
    const int64_t ib = row * n_blocks_row + block;
    opt_step_qlion_qat_apply<weight_type>(weight_data, momentum_data, momentum_kind, residual_data, residual_kind, pars, scale_blocks, explicit_beta2, ib, lane, g);
}

template<ggml_type weight_type, bool dense_update = false>
static __global__ void opt_step_qlion_qat_sparse_rows(
        void * __restrict__ weight_data,
        const block_q8_0 * __restrict__ grad,
        const int32_t * __restrict__ ids,
        const int32_t * __restrict__ count,
        void * __restrict__ momentum_data,
        const int momentum_kind,
        void * __restrict__ residual_data,
        const int residual_kind,
        const float * __restrict__ pars,
        int64_t scale_blocks,
        int explicit_beta2,
        int64_t n_blocks_row,
        int64_t n_rows,
        int64_t capacity) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t task = (int64_t) blockIdx.x * QLION_QAT_WARPS_PER_BLOCK + warp;
    if (task >= (dense_update ? n_rows : (int64_t) *count) * n_blocks_row) {
        return;
    }
    const int64_t index = task / n_blocks_row;
    int64_t slot = index;
    if (dense_update) {
        slot = -1;
        for (int32_t i = 0; i < *count; ++i) if (ids[i] == index) { slot = i; break; }
    }
    const int64_t block = task % n_blocks_row;
    assert(*count <= capacity);
    const int32_t row = dense_update ? index : ids[slot];
    assert(row >= 0 && row < n_rows);
    const int64_t ib = (int64_t) row * n_blocks_row + block;
    float g = 0.0f;
    if (slot >= 0) {
        const block_q8_0 q = grad[slot*n_blocks_row + block];
        g = __half2float(q.d) * (float) q.qs[lane];
    }
    opt_step_qlion_qat_apply<weight_type>(weight_data, momentum_data, momentum_kind, residual_data, residual_kind, pars, scale_blocks, explicit_beta2, ib, lane, g);
}

static __global__ void opt_step_qlion_qat_rows_q2_0(
        void * __restrict__ weight_data,
        const float * __restrict__ grad,
        const int32_t * __restrict__ ids,
        void * __restrict__ momentum_data,
        const int momentum_kind,
        void * __restrict__ residual_data,
        const int residual_kind,
        const float * __restrict__ pars,
        int64_t scale_blocks,
        int explicit_beta2,
        int64_t n_blocks_row,
        int64_t n_rows,
        int64_t n_indices) {

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t task = (int64_t) blockIdx.x * QLION_QAT_WARPS_PER_BLOCK + warp;
    if (task >= n_indices * n_blocks_row) {
        return;
    }
    const int64_t index = task / n_blocks_row;
    const int64_t block = task % n_blocks_row;
    if (index >= n_indices) {
        return;
    }
    const int32_t row = ids[index];
    if (row < 0 || row >= n_rows) {
        return;
    }
    for (int64_t i = 0; i < index; ++i) {
        if (ids[i] == row) {
            return;
        }
    }
    float g0 = 0.0f;
    float g1 = 0.0f;
    for (int64_t i = index; i < n_indices; ++i) {
        if (ids[i] != row) {
            continue;
        }
        const float * g = grad + i * n_blocks_row * 64 + block * 64;
        g0 += g[lane];
        g1 += g[32 + lane];
    }
    const int64_t ib = row * n_blocks_row + block;
    opt_step_qlion_qat_apply_q2_0(weight_data, momentum_data, momentum_kind, residual_data,
        residual_kind, pars, scale_blocks, explicit_beta2, ib, lane, g0, g1);
}

template <bool dense_update>
static __global__ void opt_step_qlion_qat_sparse_rows_q2_0(
        void * __restrict__ weight_data,
        const block_q8_0 * __restrict__ grad,
        const int32_t * __restrict__ ids,
        const int32_t * __restrict__ count,
        void * __restrict__ momentum_data,
        const int momentum_kind,
        void * __restrict__ residual_data,
        const int residual_kind,
        const float * __restrict__ pars,
        int64_t scale_blocks,
        int explicit_beta2,
        int64_t n_blocks_row,
        int64_t n_rows,
        int64_t capacity) {

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t task = (int64_t) blockIdx.x * QLION_QAT_WARPS_PER_BLOCK + warp;
    if (task >= (dense_update ? n_rows : (int64_t) *count) * n_blocks_row) {
        return;
    }
    const int64_t index = task / n_blocks_row;
    int64_t slot = index;
    if (dense_update) {
        slot = -1;
        for (int32_t i = 0; i < *count; ++i) {
            if (ids[i] == index) {
                slot = i;
                break;
            }
        }
    }
    const int64_t block = task % n_blocks_row;
    assert(*count <= capacity);
    const int32_t row = dense_update ? index : ids[slot];
    assert(row >= 0 && row < n_rows);
    const int64_t ib = (int64_t) row * n_blocks_row + block;
    float g0 = 0.0f;
    float g1 = 0.0f;
    if (slot >= 0) {
        const block_q8_0 * q = grad + (slot * n_blocks_row + block) * 2;
        g0 = __half2float(q[0].d) * (float) q[0].qs[lane];
        g1 = __half2float(q[1].d) * (float) q[1].qs[lane];
    }
    opt_step_qlion_qat_apply_q2_0(weight_data, momentum_data, momentum_kind, residual_data,
        residual_kind, pars, scale_blocks, explicit_beta2, ib, lane, g0, g1);
}

void ggml_cuda_opt_step_qlion_qat_tied(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {

    ggml_tensor * weight =
        dst->src[0];

    const ggml_tensor * dense_a =
        dst->src[1];

    const ggml_tensor * dense_b =
        dst->src[2];

    const ggml_tensor * sparse_grad =
        dst->src[3];

    const ggml_tensor * sparse_ids =
        dst->src[4];

    ggml_tensor * momentum =
        dst->src[5];

    ggml_tensor * residual =
        dst->src[6];

    const ggml_tensor * pars =
        dst->src[7];


    GGML_ASSERT(
        weight->type ==
            GGML_TYPE_MXFP4 ||
        weight->type ==
            GGML_TYPE_Q4_0 ||
        weight->type == GGML_TYPE_Q8_0
    );

    GGML_ASSERT(
        dense_a->type ==
            GGML_TYPE_F32
    );

    GGML_ASSERT(
        dense_b->type ==
            GGML_TYPE_F32
    );

    GGML_ASSERT(
        sparse_grad->type ==
            GGML_TYPE_F32
    );

    GGML_ASSERT(
        sparse_ids->type ==
            GGML_TYPE_I32
    );

    GGML_ASSERT(
        momentum->type ==
            GGML_TYPE_Q8_0 ||
        momentum->type == GGML_TYPE_IQ4_NL ||
        momentum->type == GGML_TYPE_BF16
    );

    GGML_ASSERT(
        residual->type ==
            GGML_TYPE_Q4_0 ||
        residual->type ==
            GGML_TYPE_IQ4_NL ||
        residual->type ==
            GGML_TYPE_Q8_0
    );

    GGML_ASSERT(
        pars->type ==
            GGML_TYPE_F32 &&
        (ggml_nelements(pars) == 5 || ggml_nelements(pars) == 8 || ggml_nelements(pars) == 9 || ggml_nelements(pars) == 10 || ggml_nelements(pars) == 10 + ggml_nelements(weight) / 32)
    );

    GGML_ASSERT(
        ggml_is_contiguous(weight)
    );

    GGML_ASSERT(
        ggml_is_contiguous(dense_a)
    );

    GGML_ASSERT(
        ggml_is_contiguous(dense_b)
    );

    GGML_ASSERT(
        ggml_is_contiguous(sparse_grad)
    );

    GGML_ASSERT(
        ggml_is_contiguous(sparse_ids)
    );

    GGML_ASSERT(
        ggml_is_contiguous(momentum)
    );

    GGML_ASSERT(
        ggml_is_contiguous(residual)
    );

    GGML_ASSERT(
        ggml_is_contiguous(pars)
    );


    const int64_t cols =
        weight->ne[0];

    const int64_t rows =
        weight->ne[1];

    const int64_t k =
        dense_a->ne[1];

    const int64_t n_indices =
        ggml_nelements(
            sparse_ids
        );


    GGML_ASSERT(
        cols % 32 == 0
    );

    GGML_ASSERT(
        weight->ne[2] == 1 &&
        weight->ne[3] == 1
    );

    GGML_ASSERT(
        dense_a->ne[0] ==
            cols
    );

    GGML_ASSERT(
        dense_b->ne[0] ==
            rows
    );

    GGML_ASSERT(
        dense_b->ne[1] ==
            k
    );

    GGML_ASSERT(
        sparse_grad->ne[0] ==
            cols
    );

    GGML_ASSERT(
        sparse_grad->ne[1] ==
            n_indices
    );


    cudaStream_t stream =
        ctx.stream();

    cublasHandle_t handle =
        ctx.cublas_handle();

    CUBLAS_CHECK(
        cublasSetStream(
            handle,
            stream
        )
    );


    constexpr int64_t tile_capacity =
        QLION_QAT_TIED_TILE_ROWS;


    //
    // Single scratch tile reused across all vocabulary tiles.
    //
    ggml_cuda_pool_alloc<float>
        tile_grad(
            ctx.pool(),
            cols *
                tile_capacity
        );


    const int64_t n_blocks_row =
        cols / 32;


    const float alpha =
        1.0f;

    const float beta =
        0.0f;


    for (int64_t row_base = 0;
         row_base < rows;
         row_base +=
             tile_capacity) {

        const int tile_rows =
            (int) std::min<int64_t>(
                tile_capacity,
                rows -
                    row_base
            );


        // ========================================================
        // Dense LM-head contribution:
        //
        // dense_a [cols, k]
        // dense_b [rows, k]
        //
        // tile =
        //   dense_a @ dense_b[row_base:row_end]^T
        //
        // dense_b is a strided submatrix:
        // pointer += row_base
        // leading dimension remains full `rows`.
        // ========================================================

        CUBLAS_CHECK(
            cublasSgemm(
                handle,

                CUBLAS_OP_N,
                CUBLAS_OP_T,

                (int) cols,
                tile_rows,
                (int) k,

                &alpha,

                (const float *)
                    dense_a->data,

                (int) cols,

                (const float *)
                    dense_b->data +
                    row_base,

                (int) rows,

                &beta,

                tile_grad.ptr,

                (int) cols
            )
        );


        // ========================================================
        // Sparse embedding contribution.
        //
        // tile[row=id] += sparse_grad[:, token]
        // ========================================================

        constexpr int sparse_threads =
            256;

        qlion_qat_tied_add_sparse
            <<<n_indices,
               sparse_threads,
               0,
               stream>>>(
                (const float *)
                    sparse_grad->data,

                (const int32_t *)
                    sparse_ids->data,

                tile_grad.ptr,

                cols,
                n_indices,

                row_base,
                tile_rows
            );

        CUDA_CHECK(
            cudaGetLastError()
        );


        // ========================================================
        // One QLion update using the already-combined gradient.
        // ========================================================

        const int64_t apply_tasks =
            (int64_t)
                tile_rows *
                n_blocks_row;

        const int64_t apply_blocks =
            (
                apply_tasks +
                QLION_QAT_WARPS_PER_BLOCK -
                1
            ) /
            QLION_QAT_WARPS_PER_BLOCK;


        if (weight->type ==
            GGML_TYPE_MXFP4) {

            opt_step_qlion_qat_tied_apply<GGML_TYPE_MXFP4>
                <<<apply_blocks,
                   QLION_QAT_THREADS,
                   0,
                   stream>>>(
                    weight->data,

                    tile_grad.ptr,

                    momentum->data, qlion_qat_momentum_kind(momentum),

                    residual->data, qlion_qat_residual_kind(residual),

                    (const float *)
                        pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),

                    n_blocks_row,

                    row_base,
                    tile_rows
                );

        } else if (weight->type == GGML_TYPE_Q8_0) {
            opt_step_qlion_qat_tied_apply<GGML_TYPE_Q8_0>
                <<<apply_blocks, QLION_QAT_THREADS, 0, stream>>>(
                    weight->data, tile_grad.ptr, momentum->data, qlion_qat_momentum_kind(momentum),
                    residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),
                    n_blocks_row, row_base, tile_rows);
        } else {

            opt_step_qlion_qat_tied_apply<GGML_TYPE_Q4_0>
                <<<apply_blocks,
                   QLION_QAT_THREADS,
                   0,
                   stream>>>(
                    weight->data,

                    tile_grad.ptr,

                    momentum->data, qlion_qat_momentum_kind(momentum),

                    residual->data, qlion_qat_residual_kind(residual),

                    (const float *)
                        pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),

                    n_blocks_row,

                    row_base,
                    tile_rows
                );
        }

        CUDA_CHECK(
            cudaGetLastError()
        );
    }
}

void ggml_cuda_acc_qlion_qat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * accumulator = dst->src[0];
    const bool tied = dst->src[4] != nullptr;
    const ggml_tensor * grad = tied ? nullptr : dst->src[1];
    GGML_ASSERT(accumulator->type == GGML_TYPE_Q8_0);
    const int64_t n_blocks = ggml_nelements(accumulator) / 32;
    const int64_t grid_blocks = (n_blocks + QLION_QAT_WARPS_PER_BLOCK - 1) / QLION_QAT_WARPS_PER_BLOCK;
    const bool reset = ggml_get_op_params_i32(dst, 0) != 0;
    if (tied) {
        const ggml_tensor * dense_a = dst->src[1];
        const ggml_tensor * dense_b = dst->src[2];
        const ggml_tensor * sparse_grad = dst->src[3];
        const ggml_tensor * sparse_ids = dst->src[4];
        if (ggml_get_op_params_i32(dst, 3) && dense_a->ne[1] >= 4096) {
            const int cols = accumulator->ne[0];
            const int rows = accumulator->ne[1];
            const int k = dense_a->ne[1];
            const int indices = ggml_nelements(sparse_ids);
            const int tile_rows = std::min<int64_t>(rows, QLION_QAT_TIED_TILE_ROWS);
            const float one = 1.0f, zero = 0.0f;
            auto stream = ctx.stream();
            auto handle = ctx.cublas_handle();
            CUBLAS_CHECK(cublasSetStream(handle, stream));
            ggml_cuda_pool_alloc<float> tile(ctx.pool(), int64_t(cols) * tile_rows);
            for (int row = 0; row < rows; row += tile_rows) {
                const int count = std::min(tile_rows, rows - row);
                CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, cols, count, k,
                    &one, (const float *) dense_a->data, cols, (const float *) dense_b->data + row, rows,
                    &zero, tile.ptr, cols));
                qlion_qat_tied_add_sparse<<<indices, 256, 0, stream>>>(
                    (const float *) sparse_grad->data, (const int32_t *) sparse_ids->data, tile.ptr,
                    cols, indices, row, count);
                const int64_t blocks = int64_t(count) * cols / 32;
                const int64_t grid = (blocks + QLION_QAT_WARPS_PER_BLOCK - 1) / QLION_QAT_WARPS_PER_BLOCK;
                acc_qlion_qat<false><<<grid, QLION_QAT_THREADS, 0, stream>>>(
                    (block_q8_0 *) accumulator->data + int64_t(row) * cols / 32, tile.ptr, blocks, reset);
            }
            return;
        }
        acc_qlion_qat_tied<<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            (block_q8_0 *) accumulator->data,
            (const float *) dense_a->data, (const float *) dense_b->data,
            (const float *) sparse_grad->data, (const int32_t *) sparse_ids->data,
            n_blocks, accumulator->ne[0] / 32, accumulator->ne[1], dense_a->ne[1],
            ggml_nelements(sparse_ids), reset);
    } else {
        GGML_ASSERT(grad->type == GGML_TYPE_F32 || grad->type == GGML_TYPE_Q8_0);
        if (ggml_get_op_params_i32(dst, 2) != 0) {
            GGML_ASSERT(grad->type == GGML_TYPE_F32);
            acc_qlion_qat<false, true><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
                (block_q8_0 *) accumulator->data, grad->data, n_blocks, reset);
        } else if (grad->type == GGML_TYPE_Q8_0) {
            acc_qlion_qat<true><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
                (block_q8_0 *) accumulator->data, grad->data, n_blocks, reset);
        } else {
            acc_qlion_qat<false><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
                (block_q8_0 *) accumulator->data, grad->data, n_blocks, reset);
        }
    }
}

void ggml_cuda_acc_qlion_qat_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_get_op_params_i32(dst, 2) == 1) {
        ggml_cuda_acc_qlion_qat_experts(ctx, dst);
        return;
    }
    ggml_tensor * accumulator = dst->src[0];
    ggml_tensor * state_ids = dst->src[1];
    ggml_tensor * state_hash = dst->src[2];
    ggml_tensor * state_count = dst->src[3];
    ggml_tensor * micro_slots = dst->src[4];
    ggml_tensor * micro_next = dst->src[5];
    const ggml_tensor * grad = dst->src[6];
    const ggml_tensor * ids = dst->src[7];
    const int64_t capacity = ggml_nrows(accumulator);
    const int64_t n_indices = ggml_nelements(ids);
    const int64_t n_blocks_row = accumulator->ne[0] / 32;
    const bool reset = ggml_get_op_params_i32(dst, 0) != 0;
    const bool rehash = ggml_get_op_params_i32(dst, 1) != 0;
    GGML_ASSERT(capacity <= INT32_MAX && ggml_nelements(state_hash) <= INT32_MAX && n_indices <= INT32_MAX);
    if (reset) {
        CUDA_CHECK(cudaMemsetAsync(accumulator->data, 0, ggml_nbytes(accumulator), ctx.stream()));
        CUDA_CHECK(cudaMemsetAsync(state_ids->data, 0xff, ggml_nbytes(state_ids), ctx.stream()));
        CUDA_CHECK(cudaMemsetAsync(state_hash->data, 0xff, ggml_nbytes(state_hash), ctx.stream()));
        CUDA_CHECK(cudaMemsetAsync(state_count->data, 0, ggml_nbytes(state_count), ctx.stream()));
    } else if (rehash) {
        CUDA_CHECK(cudaMemsetAsync(state_hash->data, 0xff, ggml_nbytes(state_hash), ctx.stream()));
    }
    acc_qlion_qat_rows_index<<<1, 1, 0, ctx.stream()>>>(
        (int32_t *) state_ids->data, (int32_t *) state_hash->data, (int32_t *) state_count->data,
        (int32_t *) micro_slots->data, (int32_t *) micro_next->data, (const int32_t *) ids->data,
        (int32_t) capacity, (int32_t) ggml_nelements(state_hash), (int32_t) n_indices, rehash && !reset);
    CUDA_CHECK(cudaGetLastError());
    const int64_t n_tasks = n_indices * n_blocks_row;
    if (n_tasks > 0) {
        const int64_t grid_blocks = (n_tasks + QLION_QAT_WARPS_PER_BLOCK - 1) / QLION_QAT_WARPS_PER_BLOCK;
        acc_qlion_qat_rows<<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            (block_q8_0 *) accumulator->data, (const int32_t *) micro_slots->data,
            (const int32_t *) micro_next->data, (const float *) grad->data,
            capacity, n_indices, n_blocks_row);
        CUDA_CHECK(cudaGetLastError());
    }
}

template<typename T>
static __global__ void opt_step_qlion_float(T * weight, const void * grad, float * momentum,
        const float * p, int64_t n, bool grad_q8, bool has_scale_params, int explicit_beta2) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    // Round the launch to whole warps so the group reference can reduce safely.
    float old = i < n ? momentum[i] : 0.0f;
    old = isfinite(old) ? old : 0.0f;
    const bool scaled = has_scale_params && p[5] != 0.0f && p[6] >= 0.0f;
    float magnitude = fabsf(old);
    if (scaled && p[5] == -32) {
        float sum = old * old;
        for (int mask = 16; mask; mask >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, mask);
        const int count = int(min(int64_t(32), n - (i / 32) * 32));
        magnitude = sqrtf(sum / max(count, 1));
    }
    if (i >= n) return;
    float g = grad_q8 ? __half2float(((const block_q8_0 *) grad)[i / 32].d) * ((const block_q8_0 *) grad)[i / 32].qs[i % 32] : ((const float *) grad)[i];
    g = isfinite(g) ? g : 0.0f;
    if (p[3] > 0) g = fmaxf(-p[3], fminf(p[3], g));
    const float beta1 = p[1];
    const float beta2 = explicit_beta2 ? p[8] : p[1];
    float momentum_update = beta1 * old + (1.0f - beta1) * g;
    momentum_update = isfinite(momentum_update) ? momentum_update : 0.0f;
    float m = beta2 * old + (1.0f - beta2) * g;
    m = isfinite(m) ? m : 0.0f;
    momentum[i] = m;
    if (scaled && p[5] == -2) {
        magnitude = fabsf(momentum_update);
    }
    const float alpha = p[0] * (scaled ? (magnitude > 0 ? magnitude / (magnitude + p[6]) : 0.0f) : 1.0f);
    const float w = float(weight[i]);
    float next = w - alpha * ((momentum_update > 0) - (momentum_update < 0) + p[2] * w);
    if constexpr (std::is_same<T, half>::value) next = fmaxf(-65504.0f, fminf(65504.0f, next));
    weight[i] = T(isfinite(next) ? next : w);
}

void ggml_cuda_opt_step_qlion_qat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * weight = dst->src[0];
    const ggml_tensor * grad = dst->src[1];
    ggml_tensor * momentum = dst->src[2];
    const bool floating = weight->type == GGML_TYPE_F16 || weight->type == GGML_TYPE_F32;
    ggml_tensor * residual = floating ? nullptr : dst->src[3];
    const ggml_tensor * pars = dst->src[floating ? 3 : 4];
    if (weight->type == GGML_TYPE_F16 || weight->type == GGML_TYPE_F32) {
        GGML_ASSERT(momentum->type == GGML_TYPE_F32 && !residual);
        const int64_t n = ggml_nelements(weight);
        const int64_t npar = ggml_nelements(pars);
        const bool has_scale_params = npar > 5;
        const int explicit_beta2 = npar >= 9 ? 1 : 0;
        const int blocks = (n + 255) / 256;
        if (weight->type == GGML_TYPE_F32) {
            opt_step_qlion_float<<<blocks, 256, 0, ctx.stream()>>>((float *) weight->data, grad->data,
                (float *) momentum->data, (const float *) pars->data, n, grad->type == GGML_TYPE_Q8_0, has_scale_params, explicit_beta2);
        } else {
            opt_step_qlion_float<<<blocks, 256, 0, ctx.stream()>>>((half *) weight->data, grad->data,
                (float *) momentum->data, (const float *) pars->data, n, grad->type == GGML_TYPE_Q8_0, has_scale_params, explicit_beta2);
        }
        return;
    }
    GGML_ASSERT(weight->type == GGML_TYPE_MXFP4 || weight->type == GGML_TYPE_Q2_0 || weight->type == GGML_TYPE_Q4_0 || weight->type == GGML_TYPE_Q8_0);
    GGML_ASSERT((grad->type == GGML_TYPE_F32 || grad->type == GGML_TYPE_Q8_0) &&
        ((momentum->type == GGML_TYPE_Q8_0 || momentum->type == GGML_TYPE_IQ4_NL || momentum->type == GGML_TYPE_BF16) &&
        (residual->type == GGML_TYPE_Q4_0 || residual->type == GGML_TYPE_F32 || residual->type == GGML_TYPE_IQ4_NL || residual->type == GGML_TYPE_Q8_0)));
    GGML_ASSERT(pars->type == GGML_TYPE_F32 && (ggml_nelements(pars) == 5 || ggml_nelements(pars) == 8 || ggml_nelements(pars) == 9 || ggml_nelements(pars) == 10 || ggml_nelements(pars) == 10 + ggml_nelements(weight) / 32));
    GGML_ASSERT(ggml_is_contiguous(weight) && ggml_is_contiguous(grad));
    GGML_ASSERT(ggml_is_contiguous(momentum) && ggml_is_contiguous(residual) && ggml_is_contiguous(pars));
    const int64_t block_size = weight->type == GGML_TYPE_Q2_0 ? 64 : 32;
    GGML_ASSERT(ggml_nelements(weight) % block_size == 0);
    const int64_t n_blocks = ggml_nelements(weight) / block_size;
    const int64_t grid_blocks =
        (
            n_blocks +
            QLION_QAT_WARPS_PER_BLOCK -
            1
        ) /
    QLION_QAT_WARPS_PER_BLOCK;
    if (weight->type == GGML_TYPE_Q2_0 && grad->type == GGML_TYPE_Q8_0) {
        opt_step_qlion_qat_q2_0<true><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            weight->data, grad->data, momentum->data, qlion_qat_momentum_kind(momentum),
            residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)), n_blocks);
    } else if (weight->type == GGML_TYPE_Q2_0) {
        opt_step_qlion_qat_q2_0<false><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            weight->data, grad->data, momentum->data, qlion_qat_momentum_kind(momentum),
            residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)), n_blocks);
    } else if (weight->type == GGML_TYPE_MXFP4 && grad->type == GGML_TYPE_Q8_0) {
        opt_step_qlion_qat<GGML_TYPE_MXFP4, true><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            weight->data, grad->data, momentum->data, qlion_qat_momentum_kind(momentum),
            residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)), n_blocks);
    } else if (weight->type == GGML_TYPE_MXFP4) {
        opt_step_qlion_qat<GGML_TYPE_MXFP4, false><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            weight->data, grad->data, momentum->data, qlion_qat_momentum_kind(momentum),
            residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)), n_blocks);
    } else if (weight->type == GGML_TYPE_Q8_0 && grad->type == GGML_TYPE_Q8_0) {
        opt_step_qlion_qat<GGML_TYPE_Q8_0, true><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            weight->data, grad->data, momentum->data, qlion_qat_momentum_kind(momentum),
            residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)), n_blocks);
    } else if (weight->type == GGML_TYPE_Q8_0) {
        opt_step_qlion_qat<GGML_TYPE_Q8_0, false><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            weight->data, grad->data, momentum->data, qlion_qat_momentum_kind(momentum),
            residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)), n_blocks);
    } else if (grad->type == GGML_TYPE_Q8_0) {
        opt_step_qlion_qat<GGML_TYPE_Q4_0, true><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            weight->data, grad->data, momentum->data, qlion_qat_momentum_kind(momentum),
            residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)), n_blocks);
    } else {
        opt_step_qlion_qat<GGML_TYPE_Q4_0, false><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            weight->data, grad->data, momentum->data, qlion_qat_momentum_kind(momentum),
            residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)), n_blocks);
    }
}

void ggml_cuda_opt_step_qlion_qat_id(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {

    ggml_tensor * weight =
        dst->src[0];

    const ggml_tensor * activations =
        dst->src[1];

    const ggml_tensor * grad =
        dst->src[2];

    const ggml_tensor * ids =
        dst->src[3];

    ggml_tensor * momentum =
        dst->src[4];

    ggml_tensor * residual =
        dst->src[5];

    const ggml_tensor * pars =
        dst->src[6];

    GGML_ASSERT(
        weight->type == GGML_TYPE_MXFP4 ||
        weight->type == GGML_TYPE_Q4_0 ||
        weight->type == GGML_TYPE_Q8_0
    );

    GGML_ASSERT(
        activations->type == GGML_TYPE_F32
    );

    GGML_ASSERT(
        grad->type == GGML_TYPE_F32
    );

    GGML_ASSERT(
        ids->type == GGML_TYPE_I32
    );

    GGML_ASSERT(
        momentum->type == GGML_TYPE_Q8_0 ||
        momentum->type == GGML_TYPE_IQ4_NL ||
        momentum->type == GGML_TYPE_BF16
    );

    GGML_ASSERT(
        residual->type == GGML_TYPE_Q4_0 ||
        residual->type == GGML_TYPE_IQ4_NL ||
        residual->type == GGML_TYPE_Q8_0
    );

    GGML_ASSERT(
        pars->type == GGML_TYPE_F32 &&
        (ggml_nelements(pars) == 5 || ggml_nelements(pars) == 8 || ggml_nelements(pars) == 9 || ggml_nelements(pars) == 10 || ggml_nelements(pars) == 10 + ggml_nelements(weight) / 32)
    );

    //
    // Persistent tensors.
    //
    GGML_ASSERT(
        ggml_is_contiguous(weight)
    );

    GGML_ASSERT(
        ggml_is_contiguous(momentum)
    );

    GGML_ASSERT(
        ggml_is_contiguous(residual)
    );

    GGML_ASSERT(
        ggml_is_contiguous(pars)
    );

    //
    // 현재 backward graph에서는 이 둘이 contiguous인 것이
    // 이미 앞 실행에서 확인됐다.
    //
    GGML_ASSERT(
        ggml_is_contiguous(activations)
    );

    GGML_ASSERT(
        ggml_is_contiguous(grad)
    );

    const int64_t cols =
        weight->ne[0];

    const int64_t rows =
        weight->ne[1];

    const int64_t n_expert =
        weight->ne[2];

    const int64_t n_act_used =
        activations->ne[1];

    const int64_t n_used =
        grad->ne[1];

    const int64_t n_tokens =
        grad->ne[2];

    GGML_ASSERT(
        cols % 32 == 0
    );

    GGML_ASSERT(
        weight->ne[3] == 1
    );

    GGML_ASSERT(
        activations->ne[0] == cols
    );

    GGML_ASSERT(
        grad->ne[0] == rows
    );

    GGML_ASSERT(
        n_act_used > 0
    );

    GGML_ASSERT(
        n_used % n_act_used == 0
    );

    GGML_ASSERT(
        activations->ne[2] == n_tokens
    );

    GGML_ASSERT(
        ids->ne[0] == n_used
    );

    GGML_ASSERT(
        ids->ne[1] == n_tokens
    );

    //
    // ids는 non-contiguous view여도 됨.
    //
    GGML_ASSERT(
        ids->nb[0] % sizeof(int32_t) == 0
    );

    GGML_ASSERT(
        ids->nb[1] % sizeof(int32_t) == 0
    );

    const int64_t ids_s0 =
        ids->nb[0] / sizeof(int32_t);

    const int64_t ids_s1 =
        ids->nb[1] / sizeof(int32_t);

    GGML_ASSERT(n_used > 0 && n_used <= INT32_MAX);
    GGML_ASSERT(n_tokens > 0 && n_tokens <= INT32_MAX / n_used);

    const int64_t total_routes =
        n_used * n_tokens;

    GGML_ASSERT(
        n_expert > 0
    );

    //
    // stream은 이미 CUDA Graph capture 중일 수 있다.
    // 따라서 여기부터 host synchronization 금지.
    //
    cudaStream_t stream =
        ctx.stream();

    //
    // GPU temporary buffers:
    //
    // expert_offsets: [n_expert + 1]
    // cursor:         [n_expert]
    // routes:         [total_routes]
    //
    // 현재 값이면 대략 수십 KB 수준.
    //
    ggml_cuda_pool_alloc<int32_t>
        expert_offsets(
            ctx.pool(),
            n_expert + 1
        );

    ggml_cuda_pool_alloc<int32_t>
        cursor(
            ctx.pool(),
            n_expert
        );

    ggml_cuda_pool_alloc<int32_t>
        routes(
            ctx.pool(),
            total_routes
        );

    //
    // GPU에서 route grouping.
    //
    ggml_cuda_moe_build_routes(
        stream,

        (const int32_t *)
            ids->data,

        expert_offsets.ptr,
        cursor.ptr,
        routes.ptr,

        //
        // QLion path does not need
        // local route rank.
        //
        nullptr,

        n_expert,
        n_used,
        n_tokens,

        ids_s0,
        ids_s1
    );

    const int64_t n_blocks_row =
        cols / 32;

    const int64_t n_blocks_expert =
        n_blocks_row * rows;

    if (ggml_cuda_info().devices[ctx.device].cc == 610 && total_routes <= QLION_QAT_ID_DIRECT_ROUTES) {
        // Short SM61 reductions avoid padded GEMM inputs and the full F32 gradient.
        for (int64_t expert_base = 0; expert_base < n_expert; expert_base += QLION_QAT_ID_GEMM_BATCH) {
            const int batch_count = (int) std::min<int64_t>(QLION_QAT_ID_GEMM_BATCH, n_expert - expert_base);
            const dim3 blocks((n_blocks_expert + QLION_QAT_WARPS_PER_BLOCK - 1) / QLION_QAT_WARPS_PER_BLOCK, batch_count);
            if (weight->type == GGML_TYPE_MXFP4) {
                opt_step_qlion_qat_id_apply_gemm<GGML_TYPE_MXFP4, true><<<blocks, QLION_QAT_THREADS, 0, stream>>>(
                    weight->data, nullptr,
                    (const float *) activations->data, (const float *) grad->data,
                    expert_offsets.ptr, routes.ptr,
                    momentum->data, qlion_qat_momentum_kind(momentum), residual->data, qlion_qat_residual_kind(residual),
                    (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),
                    n_blocks_row, rows, (int32_t) n_act_used, (int32_t) n_used, expert_base, batch_count, 0);
            } else if (weight->type == GGML_TYPE_Q8_0) {
                opt_step_qlion_qat_id_apply_gemm<GGML_TYPE_Q8_0, true><<<blocks, QLION_QAT_THREADS, 0, stream>>>(
                    weight->data, nullptr,
                    (const float *) activations->data, (const float *) grad->data,
                    expert_offsets.ptr, routes.ptr,
                    momentum->data, qlion_qat_momentum_kind(momentum), residual->data, qlion_qat_residual_kind(residual),
                    (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),
                    n_blocks_row, rows, (int32_t) n_act_used, (int32_t) n_used, expert_base, batch_count, 0);
            } else {
                opt_step_qlion_qat_id_apply_gemm<GGML_TYPE_Q4_0, true><<<blocks, QLION_QAT_THREADS, 0, stream>>>(
                    weight->data, nullptr,
                    (const float *) activations->data, (const float *) grad->data,
                    expert_offsets.ptr, routes.ptr,
                    momentum->data, qlion_qat_momentum_kind(momentum), residual->data, qlion_qat_residual_kind(residual),
                    (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),
                    n_blocks_row, rows, (int32_t) n_act_used, (int32_t) n_used, expert_base, batch_count, 0);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }

    //
    // ============================================================
    // GEMM-based expert gradient path
    // ============================================================
    //

    constexpr int64_t cap =
        QLION_QAT_ID_GEMM_CAP;

    //
    // Reused for every expert.
    //
    // Memory cost for 2816 x 1408, cap=256:
    //
    // A scratch   ~ 2.75 MiB
    // G scratch   ~ 1.38 MiB
    // dW scratch  ~ 15.1 MiB
    //
    // Total       ~ 19.3 MiB
    //
    constexpr int64_t expert_batch =
        QLION_QAT_ID_GEMM_BATCH;

    ggml_cuda_pool_alloc<float> a_gathered(
        ctx.pool(),
        expert_batch * cols * cap
    );

    ggml_cuda_pool_alloc<float> g_gathered(
        ctx.pool(),
        expert_batch * rows * cap
    );

    ggml_cuda_pool_alloc<float> expert_grad(
        ctx.pool(),
        expert_batch * cols * rows
    );

    cublasHandle_t handle =
        ctx.cublas_handle();

    CUBLAS_CHECK(
        cublasSetStream(
            handle,
            stream
        )
    );

    constexpr int gather_threads =
        256;

    //
    // Fixed expert loop.
    //
    // This loop happens on CPU while building/capturing the graph,
    // but DOES NOT inspect any GPU data.
    //
    // Therefore CUDA Graph capture remains valid.
    //
    for (int64_t expert_base = 0;
        expert_base < n_expert;
        expert_base += expert_batch) {

        const int batch_count =
            (int) std::min<int64_t>(
                expert_batch,
                n_expert - expert_base
            );

        //
        // --------------------------------------------------------
        // 1. Gather this expert's routed activation/grad columns.
        //
        // Invalid slots are explicitly zero-filled.
        // --------------------------------------------------------
        //

        const int64_t gather_elements =
            (int64_t) batch_count *
            cap *
            (cols + rows);

const int64_t gather_blocks =
    (
        gather_elements +
        gather_threads - 1
    ) /
        gather_threads;

        qlion_qat_id_gather_expert_batch_padded
            <<<gather_blocks,
            gather_threads,
            0,
            stream>>>(
                (const float *) activations->data,
                (const float *) grad->data,

                expert_offsets.ptr,
                routes.ptr,

                a_gathered.ptr,
                g_gathered.ptr,

                cols,
                rows,
                n_act_used,
                n_used,

                expert_base,
                batch_count,
                cap
            );

        CUDA_CHECK(cudaGetLastError());


        //
        // --------------------------------------------------------
        // 2. Compute:
        //
        //       dW = A @ G^T
        //
        // A = [cols, cap]
        // G = [rows, cap]
        // dW = [cols, rows]
        //
        // Column-major cuBLAS layout matches GGML's contiguous
        // [cols, rows] layout directly.
        // --------------------------------------------------------
        //

        qlion_qat_id_gemm_batched(
            handle,

            (int) cols,
            (int) rows,
            (int) cap,

            a_gathered.ptr,
            (int) cols,
            (long long) cols * cap,

            g_gathered.ptr,
            (int) rows,
            (long long) rows * cap,

            expert_grad.ptr,
            (int) cols,
            (long long) cols * rows,

            batch_count
        );

        //
        // --------------------------------------------------------
        // 3. Apply QLion/QAT to this expert.
        //
        // Any routes beyond cap are added via scalar overflow
        // fallback in this kernel.
        // --------------------------------------------------------
        //

        const dim3 apply_blocks(
            (n_blocks_expert + QLION_QAT_WARPS_PER_BLOCK - 1) / QLION_QAT_WARPS_PER_BLOCK,
            batch_count);
        if (
            weight->type ==
            GGML_TYPE_MXFP4
        ) {
            opt_step_qlion_qat_id_apply_gemm<GGML_TYPE_MXFP4>
                <<<apply_blocks, QLION_QAT_THREADS, 0, stream>>>(
                    weight->data,
                    expert_grad.ptr,

                    (const float *) activations->data,
                    (const float *) grad->data,

                    expert_offsets.ptr,
                    routes.ptr,

                    momentum->data, qlion_qat_momentum_kind(momentum),
                    residual->data, qlion_qat_residual_kind(residual),
                    (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),

                    n_blocks_row,
                    rows,
                    (int32_t) n_act_used,
                    (int32_t) n_used,

                    expert_base,
                    batch_count,
                    cap
                );
        } else if (weight->type == GGML_TYPE_Q8_0) {
            opt_step_qlion_qat_id_apply_gemm<GGML_TYPE_Q8_0>
                <<<apply_blocks, QLION_QAT_THREADS, 0, stream>>>(
                    weight->data, expert_grad.ptr,
                    (const float *) activations->data, (const float *) grad->data,
                    expert_offsets.ptr, routes.ptr,
                    momentum->data, qlion_qat_momentum_kind(momentum), residual->data, qlion_qat_residual_kind(residual),
                    (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),
                    n_blocks_row, rows, (int32_t) n_act_used, (int32_t) n_used,
                    expert_base, batch_count, cap);
        } else {
            opt_step_qlion_qat_id_apply_gemm<GGML_TYPE_Q4_0>
                <<<apply_blocks, QLION_QAT_THREADS, 0, stream>>>(
                    weight->data,
                    expert_grad.ptr,

                    (const float *) activations->data,
                    (const float *) grad->data,

                    expert_offsets.ptr,
                    routes.ptr,

                    momentum->data, qlion_qat_momentum_kind(momentum),
                    residual->data, qlion_qat_residual_kind(residual),
                    (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),

                    n_blocks_row,
                    rows,
                    (int32_t) n_act_used,
                    (int32_t) n_used,

                    expert_base,
                    batch_count,
                    cap
                );
        }

        CUDA_CHECK(
            cudaGetLastError()
        );
    }
}
void ggml_cuda_opt_step_qlion_qat_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * weight = dst->src[0];
    const ggml_tensor * grad = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    ggml_tensor * momentum = dst->src[3];
    ggml_tensor * residual = dst->src[4];
    const ggml_tensor * pars = dst->src[5];
    GGML_ASSERT(weight->type == GGML_TYPE_MXFP4 || weight->type == GGML_TYPE_Q2_0 || weight->type == GGML_TYPE_Q4_0 || weight->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(grad->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    GGML_ASSERT((momentum->type == GGML_TYPE_Q8_0 || momentum->type == GGML_TYPE_IQ4_NL || momentum->type == GGML_TYPE_BF16) &&
        (residual->type == GGML_TYPE_Q4_0 || residual->type == GGML_TYPE_IQ4_NL || residual->type == GGML_TYPE_Q8_0) &&
        pars->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(weight) && ggml_is_contiguous(grad) && ggml_is_contiguous(ids));
    GGML_ASSERT(ggml_is_contiguous(momentum) && ggml_is_contiguous(residual));
    const int64_t block_size = weight->type == GGML_TYPE_Q2_0 ? 64 : 32;
    GGML_ASSERT(weight->ne[0] % block_size == 0);
    const int64_t n_blocks_row = weight->ne[0] / block_size;
    const int64_t n_indices = ggml_nelements(ids);
    const int64_t n_blocks = n_indices * n_blocks_row;
    const int64_t grid_blocks =
        (
            n_blocks +
            QLION_QAT_WARPS_PER_BLOCK -
            1
        ) /
        QLION_QAT_WARPS_PER_BLOCK;
    if (weight->type == GGML_TYPE_Q2_0) {
        opt_step_qlion_qat_rows_q2_0<<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            weight->data, (const float *) grad->data, (const int32_t *) ids->data,
            momentum->data, qlion_qat_momentum_kind(momentum), residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),
            n_blocks_row, weight->ne[1], n_indices);
    } else if (weight->type == GGML_TYPE_MXFP4) {
        opt_step_qlion_qat_rows<GGML_TYPE_MXFP4><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            weight->data, (const float *) grad->data, (const int32_t *) ids->data,
            momentum->data, qlion_qat_momentum_kind(momentum), residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),
            n_blocks_row, weight->ne[1], n_indices);
    } else if (weight->type == GGML_TYPE_Q8_0) {
        opt_step_qlion_qat_rows<GGML_TYPE_Q8_0><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            weight->data, (const float *) grad->data, (const int32_t *) ids->data,
            momentum->data, qlion_qat_momentum_kind(momentum), residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),
            n_blocks_row, weight->ne[1], n_indices);
    } else {
        opt_step_qlion_qat_rows<GGML_TYPE_Q4_0><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
            weight->data, (const float *) grad->data, (const int32_t *) ids->data,
            momentum->data, qlion_qat_momentum_kind(momentum), residual->data, qlion_qat_residual_kind(residual), (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)),
            n_blocks_row, weight->ne[1], n_indices);
    }
}

void ggml_cuda_opt_step_qlion_qat_sparse_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * weight = dst->src[0];
    const ggml_tensor * grad = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const ggml_tensor * count = dst->src[3];
    ggml_tensor * momentum = dst->src[4];
    ggml_tensor * residual = dst->src[5];
    const ggml_tensor * pars = dst->src[6];
    const int64_t capacity = ggml_nrows(grad);
    const int64_t block_size = weight->type == GGML_TYPE_Q2_0 ? 64 : 32;
    GGML_ASSERT(weight->ne[0] % block_size == 0);
    const int64_t n_blocks_row = weight->ne[0] / block_size;
    const bool dense_update = ggml_get_op_params_i32(dst, 0) == 1;
    const int64_t n_tasks = (dense_update ? weight->ne[1] : capacity) * n_blocks_row;
    if (n_tasks == 0) {
        return;
    }
    const int64_t grid_blocks = (n_tasks + QLION_QAT_WARPS_PER_BLOCK - 1) / QLION_QAT_WARPS_PER_BLOCK;
    auto launch = [&](auto mode) {
        if (weight->type == GGML_TYPE_Q2_0) {
            opt_step_qlion_qat_sparse_rows_q2_0<decltype(mode)::value><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
                weight->data, (const block_q8_0 *) grad->data, (const int32_t *) ids->data,
                (const int32_t *) count->data, momentum->data, qlion_qat_momentum_kind(momentum), residual->data, qlion_qat_residual_kind(residual),
                (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)), n_blocks_row, weight->ne[1], capacity);
        } else if (weight->type == GGML_TYPE_MXFP4) {
            opt_step_qlion_qat_sparse_rows<GGML_TYPE_MXFP4, decltype(mode)::value><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
                weight->data, (const block_q8_0 *) grad->data, (const int32_t *) ids->data,
                (const int32_t *) count->data, momentum->data, qlion_qat_momentum_kind(momentum), residual->data, qlion_qat_residual_kind(residual),
                (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)), n_blocks_row, weight->ne[1], capacity);
        } else if (weight->type == GGML_TYPE_Q8_0) {
            opt_step_qlion_qat_sparse_rows<GGML_TYPE_Q8_0, decltype(mode)::value><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
                weight->data, (const block_q8_0 *) grad->data, (const int32_t *) ids->data,
                (const int32_t *) count->data, momentum->data, qlion_qat_momentum_kind(momentum), residual->data, qlion_qat_residual_kind(residual),
                (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)), n_blocks_row, weight->ne[1], capacity);
        } else {
            opt_step_qlion_qat_sparse_rows<GGML_TYPE_Q4_0, decltype(mode)::value><<<grid_blocks, QLION_QAT_THREADS, 0, ctx.stream()>>>(
                weight->data, (const block_q8_0 *) grad->data, (const int32_t *) ids->data,
                (const int32_t *) count->data, momentum->data, qlion_qat_momentum_kind(momentum), residual->data, qlion_qat_residual_kind(residual),
                (const float *) pars->data, qlion_qat_scale_blocks_host(ggml_nelements(pars)), qlion_qat_explicit_beta2_host(ggml_nelements(pars)), n_blocks_row, weight->ne[1], capacity);
        }
    };
    if (dense_update) launch(std::true_type{}); else launch(std::false_type{});
    CUDA_CHECK(cudaGetLastError());
}
