#include "common-context.cuh"
#include "common-reduce.cuh"
#include "ggml-impl.h"
#include "opt-step-adamw.cuh"
#include "bada.cuh"

#include <cstdint>
#include <type_traits>

static __global__ void opt_step_adamw_f32(
    float * __restrict__ x, const float * __restrict__ g, float * __restrict__ g_m, float * __restrict__ g_v,
    const float * __restrict__ pars, const int64_t k) {

    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const float alpha  = pars[0];
    const float beta1  = pars[1];
    const float beta2  = pars[2];
    const float eps    = pars[3];
    const float wd     = pars[4];
    const float beta1h = pars[5];
    const float beta2h = pars[6];
    const float gclip  = pars[7]; // element-wise gradient clip (0 = disabled)

    float gi = isfinite(g[i]) ? g[i] : 0.0f;
    if (gclip > 0.0f) {
        gi = fmaxf(-gclip, fminf(gclip, gi));
    }
    const float m_old = isfinite(g_m[i]) ? g_m[i] : 0.0f;
    const float v_old = isfinite(g_v[i]) && g_v[i] >= 0.0f ? g_v[i] : 0.0f;
    const float gmi = m_old*beta1 +    gi*(1.0f - beta1);
    const float gvi = v_old*beta2 + gi*gi*(1.0f - beta2);

    g_m[i] = gmi;
    g_v[i] = gvi;

    const float mh =       gmi*beta1h;
    const float vh = sqrtf(gvi*beta2h) + eps;

    const float update = alpha*mh/vh;
    if (isfinite(x[i]) && isfinite(update)) {
        x[i] = x[i]*(1.0f - alpha*wd) - update;
    }
}

static void opt_step_adamw_f32_cuda(
    float * x, const float * g, float * g_m, float * g_v, const float * pars, const int64_t k, cudaStream_t stream) {

    const dim3 block_dims(CUDA_OPT_STEP_ADAMW_BLOCK_SIZE, 1, 1);
    const dim3 block_nums((k + CUDA_OPT_STEP_ADAMW_BLOCK_SIZE - 1) / CUDA_OPT_STEP_ADAMW_BLOCK_SIZE, 1, 1);
    opt_step_adamw_f32<<<block_nums, block_dims, 0, stream>>>(x, g, g_m, g_v, pars, k);
}

static __global__ void opt_step_adamw_q8_0(
        float * __restrict__ x, const float * __restrict__ g,
        block_q8_0 * __restrict__ g_m, block_q8_0 * __restrict__ g_v,
        const float * __restrict__ pars, const int64_t k) {
    const int ib = blockIdx.x;
    const int iq = threadIdx.x;
    const int64_t i = (int64_t) ib*QK8_0 + iq;

    const float alpha  = pars[0];
    const float beta1  = pars[1];
    const float beta2  = pars[2];
    const float eps    = pars[3];
    const float wd     = pars[4];
    const float beta1h = pars[5];
    const float beta2h = pars[6];
    const float gclip  = pars[7];

    const float m_old = __half2float(g_m[ib].d)*g_m[ib].qs[iq];
    const float v_old = __half2float(g_v[ib].d)*g_v[ib].qs[iq];
    float gi = i < k ? g[i] : 0.0f;
    gi = isfinite(gi) ? gi : 0.0f;
    if (gclip > 0.0f) {
        gi = fmaxf(-gclip, fminf(gclip, gi));
    }

    const float m_new = m_old*beta1 + gi*(1.0f - beta1);
    const float v_new = fmaxf(8.0e-6f, v_old*beta2 + gi*gi*(1.0f - beta2));

    if (i < k) {
        const float update = alpha*(m_new*beta1h)/(sqrtf(v_new*beta2h) + eps);
        if (isfinite(update) && isfinite(x[i])) {
            x[i] = x[i]*(1.0f - alpha*wd) - update;
        }
    }

    const float m_amax = warp_reduce_max(fabsf(m_new));
    const float v_amax = warp_reduce_max(fabsf(v_new));
    const int m_lane = __ffs(__ballot_sync(0xFFFFFFFF, fabsf(m_new) == m_amax)) - 1;
    const int v_lane = __ffs(__ballot_sync(0xFFFFFFFF, fabsf(v_new) == v_amax)) - 1;
    const float m_d = __shfl_sync(0xFFFFFFFF, m_new, m_lane) / -128.0f;
    const float v_d = __shfl_sync(0xFFFFFFFF, v_new, v_lane) / -128.0f;
    g_m[ib].d = __float2half(m_d);
    g_v[ib].d = __float2half(v_d);
    const int m_q = m_d ? (int) roundf(m_new/m_d) : 0;
    const int v_q = v_d ? (int) roundf(v_new/v_d) : 0;
    g_m[ib].qs[iq] = (int8_t) max(-128, min(127, m_q));
    g_v[ib].qs[iq] = (int8_t) max(-128, min(127, v_q));
}

static void opt_step_adamw_q8_0_cuda(
        float * x, const float * g, block_q8_0 * g_m, block_q8_0 * g_v,
        const float * pars, const int64_t k, cudaStream_t stream) {
    const dim3 block_dims(QK8_0, 1, 1);
    const dim3 block_nums((k + QK8_0 - 1)/QK8_0, 1, 1);
    opt_step_adamw_q8_0<<<block_nums, block_dims, 0, stream>>>(x, g, g_m, g_v, pars, k);
}

template<int group_size, bool reconstruct, ggml_type momentum_type>
static __global__ void opt_step_adamw_grouped(
        float * __restrict__ x, const void * __restrict__ grad, void * __restrict__ momentum,
        float * __restrict__ velocity, const float * __restrict__ p, int64_t n, bool q8_grad) {
    constexpr int tile = group_size == 64 ? 64 : 32;
    constexpr int lanes = group_size < 32 ? group_size : 32;
    const int lane = threadIdx.x % 32;
    const int64_t ib = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int64_t begin = ib * tile;
    if (begin >= n) {
        return;
    }

    float m[tile / 32], mh[tile / 32];
    float g2 = 0, m2 = 0;
    #pragma unroll
    for (int j = 0; j < tile / 32; ++j) {
        const int64_t i = begin + j * 32 + lane;
        float g = 0, old = 0;
        if (i < n) {
            if (q8_grad) {
                const auto & block = ((const block_q8_0 *) grad)[i / 32];
                g = __half2float(block.d) * block.qs[lane];
            } else {
                g = ((const float *) grad)[i];
            }
            if constexpr (momentum_type == GGML_TYPE_Q8_0) {
                const auto & block = ((const block_q8_0 *) momentum)[i / 32];
                old = __half2float(block.d) * block.qs[lane];
            } else if constexpr (momentum_type == GGML_TYPE_BF16) {
                old = __uint_as_float(uint32_t(((const ggml_bf16_t *) momentum)[i].bits) << 16);
            } else {
                old = ((const float *) momentum)[i];
            }
        }
        g = isfinite(g) ? g : 0.0f;
        old = isfinite(old) ? old : 0.0f;
        if (p[7] > 0.0f) {
            g = fmaxf(-p[7], fminf(p[7], g));
        }
        m[j] = old * p[1] + g * (1.0f - p[1]);
        mh[j] = m[j] * p[5];
        g2 += g * g;
        if constexpr (reconstruct) {
            m2 += mh[j] * mh[j];
        }
    }
    for (int shift = lanes / 2; shift > 0; shift /= 2) {
        g2 += __shfl_xor_sync(0xffffffff, g2, shift, lanes);
        if constexpr (reconstruct) {
            m2 += __shfl_xor_sync(0xffffffff, m2, shift, lanes);
        }
    }
    const int64_t group = (begin + (lane / lanes) * lanes) / group_size;
    const int count = int(min((int64_t) group_size, n - group * group_size));
    float v = 0;
    if (count > 0) {
        if (lane % lanes == 0) {
            const float old = velocity[group];
            v = (isfinite(old) && old >= 0 ? old : 0.0f) * p[2] + (g2 / count) * (1.0f - p[2]);
            velocity[group] = v;
        }
    }
    v = __shfl_sync(0xffffffff, v, 0, lanes) * p[6];
    const float mean_m2 = m2 / max(count, 1);
    const float a = reconstruct ? fminf(1.0f, v / (mean_m2 + p[3])) : 0.0f;
    const float variance = fmaxf(0.0f, v - a * mean_m2);
    #pragma unroll
    for (int j = 0; j < tile / 32; ++j) {
        const int64_t i = begin + j * 32 + lane;
        if (i < n) {
            const float denom = sqrtf(a * mh[j] * mh[j] + variance) + p[3];
            const float update = p[0] * mh[j] / denom;
            if (isfinite(x[i]) && isfinite(update)) {
                x[i] = x[i] * (1.0f - p[0] * p[4]) - update;
            }
            if constexpr (momentum_type == GGML_TYPE_F32) {
                ((float *) momentum)[i] = m[j];
            } else if constexpr (momentum_type == GGML_TYPE_BF16) {
                const uint32_t bits = __float_as_uint(m[j]);
                ((ggml_bf16_t *) momentum)[i].bits = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
            }
        }
        if constexpr (momentum_type == GGML_TYPE_Q8_0) {
            const float amax = warp_reduce_max(fabsf(m[j]));
            if (begin + j * 32 < n) {
                auto & block = ((block_q8_0 *) momentum)[i / 32];
                const half scale = __float2half(amax / 127.0f);
                const float d = __half2float(scale);
                if (lane == 0) {
                    block.d = scale;
                }
                block.qs[lane] = d > 0 ? max(-127, min(127, (int) roundf(m[j] / d))) : 0;
            }
        }
    }
}

template<int group_size, bool reconstruct>
static void launch_adamw_grouped(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int tile = group_size == 64 ? 64 : 32;
    constexpr int threads = 128;
    const int64_t n = ggml_nelements(dst);
    const int blocks = (n + tile * (threads / 32) - 1) / (tile * (threads / 32));
    const auto launch = [&](auto type) {
        opt_step_adamw_grouped<group_size, reconstruct, decltype(type)::value><<<blocks, threads, 0, ctx.stream()>>>(
            (float *) dst->src[0]->data, dst->src[1]->data, dst->src[2]->data,
            (float *) dst->src[3]->data, (const float *) dst->src[4]->data, n, dst->src[1]->type == GGML_TYPE_Q8_0);
    };
    switch (dst->src[2]->type) {
        case GGML_TYPE_F32:  launch(std::integral_constant<ggml_type, GGML_TYPE_F32>{});  break;
        case GGML_TYPE_BF16: launch(std::integral_constant<ggml_type, GGML_TYPE_BF16>{}); break;
        case GGML_TYPE_Q8_0: launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}); break;
        default: GGML_ABORT("unsupported grouped AdamW momentum");
    }
}

template<bool reconstruct>
static void dispatch_adamw_grouped(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int group) {
    switch (group) {
        case  8: launch_adamw_grouped< 8, reconstruct>(ctx, dst); break;
        case 16: launch_adamw_grouped<16, reconstruct>(ctx, dst); break;
        case 32: launch_adamw_grouped<32, reconstruct>(ctx, dst); break;
        case 64: launch_adamw_grouped<64, reconstruct>(ctx, dst); break;
        default: GGML_ABORT("unsupported AdamW group size");
    }
}


void ggml_cuda_opt_step_adamw(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifdef GGML_CUDA_BADA
    ggml_cuda_optimizer_event_timer timer(ctx.stream(), dst);
#endif
    const int group = ggml_get_op_params_i32(dst, 0);
    if (group != 0) {
        if (ggml_get_op_params_i32(dst, 1)) {
            dispatch_adamw_grouped<true>(ctx, dst, group);
        } else {
            dispatch_adamw_grouped<false>(ctx, dst, group);
        }
        return;
    }

    const ggml_tensor * src0         = dst->src[0];
    const ggml_tensor * src0_grad    = dst->src[1];
    const ggml_tensor * src0_grad_m  = dst->src[2];
    const ggml_tensor * src0_grad_v  = dst->src[3];
    const ggml_tensor * adamw_params = dst->src[4];

    GGML_ASSERT(src0->type         == GGML_TYPE_F32);
    GGML_ASSERT(src0_grad->type    == GGML_TYPE_F32 ||
        (src0_grad->type == GGML_TYPE_Q8_0 && src0_grad_m->type == GGML_TYPE_Q4_0 && src0_grad_v->type == GGML_TYPE_I8));
    GGML_ASSERT(adamw_params->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src0_grad));
    GGML_ASSERT(ggml_is_contiguous(src0_grad_m));
    GGML_ASSERT(ggml_is_contiguous(src0_grad_v));
    GGML_ASSERT(ggml_is_contiguous(adamw_params));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_nelements(adamw_params) == (src0_grad_m->type == GGML_TYPE_Q4_0 ? 10 : 8));

    float       * src0_d         = (float       *) src0->data;
    const float * src0_grad_d    = (const float *) src0_grad->data;
    const float * adamw_params_d = (const float *) adamw_params->data;

    cudaStream_t stream = ctx.stream();

    const int64_t ne = ggml_nelements(src0);

#ifdef GGML_CUDA_BADA
    if (src0_grad_m->type == GGML_TYPE_Q4_0 && src0_grad_v->type == GGML_TYPE_I8) {
        ggml_cuda_bada_step_graph(src0_d, src0_grad_d, (uint8_t *) src0_grad_m->data, (uint8_t *) src0_grad_v->data, ne, adamw_params_d, stream, src0_grad->type);
        return;
    }
#endif

    if (src0_grad_m->type == GGML_TYPE_F32 && src0_grad_v->type == GGML_TYPE_F32) {
        GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_m));
        GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_v));
        opt_step_adamw_f32_cuda(src0_d, src0_grad_d,
            (float *) src0_grad_m->data, (float *) src0_grad_v->data, adamw_params_d, ne, stream);
        return;
    }

    GGML_ASSERT(src0_grad_m->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(src0_grad_v->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(ggml_nelements(src0_grad_m) >= ne);
    GGML_ASSERT(ggml_nelements(src0_grad_v) >= ne);
    opt_step_adamw_q8_0_cuda(src0_d, src0_grad_d,
        (block_q8_0 *) src0_grad_m->data, (block_q8_0 *) src0_grad_v->data, adamw_params_d, ne, stream);
}
