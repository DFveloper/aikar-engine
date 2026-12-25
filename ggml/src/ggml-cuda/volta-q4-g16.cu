#include "volta-q4-g16.cuh"
#include "ggml-impl.h"
#include "mmid.cuh"

#include <climits>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

struct alignas(4) block_q4_g16 {
    half d[2];
    uint32_t qs[4];
};

static_assert(sizeof(block_q4_g16) == 20);
static_assert(offsetof(block_q4_g16, qs) == 4);

__global__ void quantize_q4_g16(const float * __restrict__ src, block_q4_g16 * __restrict__ dst,
        int blocks, int kb, size_t stride, int channels, size_t token_stride, bool transpose = false) {
    const int lane = threadIdx.x % 32;
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= blocks) {
        return;
    }

    const int row = b / kb;
    const int target = transpose ? (b % kb)*(blocks/kb) + row : b;
    const float x = src[size_t(row / channels) * token_stride + size_t(row % channels) * stride + (b % kb) * 32 + lane];
    const float v = isfinite(x) ? x : 0.0f;
    float mx = fabsf(v);
    int idx = lane;

#pragma unroll
    for (int i = 8; i > 0; i >>= 1) {
        const float other = __shfl_xor_sync(0xffffffff, mx, i);
        const int j = __shfl_xor_sync(0xffffffff, idx, i);
        if (other > mx || (other == mx && j < idx)) {
            mx = other;
            idx = j;
        }
    }

    const float vmax = __shfl_sync(0xffffffff, v, idx);
    const float d = vmax / -8.0f;
    const float inv = fabsf(d) >= 0x1p-25f ? 1.0f / d : 0.0f;
    const int q = max(0, min(15, int(__fadd_rn(__fmul_rn(v, inv), 8.5f))));

    if ((lane & 15) == 0) {
        dst[target].d[lane / 16] = __float2half(fminf(65504.0f, fmaxf(-65504.0f, d)));
    }

    const int hi = __shfl_xor_sync(0xffffffff, q, 16);
    if (lane < 16) {
        reinterpret_cast<uint8_t *>(dst[target].qs)[lane] = uint8_t(q | (hi << 4));
    }
}

__device__ __forceinline__ uint32_t load_weight(const uint8_t * p) {
    uint16_t lo, hi;
    asm("ld.global.u16 %0, [%2]; ld.global.u16 %1, [%2+2];"
        : "=h"(lo), "=h"(hi) : "l"(__cvta_generic_to_global(p)));
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

__device__ __forceinline__ int unpack_signed(uint32_t x) {
    return int(__vsub4(x & 0x0f0f0f0fu, 0x08080808u));
}

struct moe_layout {
    const char * ids;
    size_t id_slot_stride;
    size_t id_token_stride;
    size_t expert_stride;
    size_t dst_slot_stride;
    size_t dst_token_stride;
    int channels;
    int experts;
};

#include "volta-q4-g16-mma.cuh"

static int expert_activation_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_Q4_EXPERT_MMA");
        if (!env) {
            return 0;
        }
        if (std::strcmp(env, "g16") == 0) {
            return 1;
        }
        if (std::strcmp(env, "a8") == 0) {
            return 2;
        }
        if (std::strcmp(env, "fp16") == 0) {
            return 3;
        }
        if (std::strcmp(env, "down_fp16") == 0) {
            return 5;
        }
        if (std::strcmp(env, "up_fp16") == 0) {
            return 6;
        }
        if (std::strcmp(env, "selective") == 0) {
            return 4;
        }
        return 0;
    }();
    return mode;
}

static int expert_activation_for(const ggml_tensor * dst) {
    if (dst->op != GGML_OP_MUL_MAT_ID || !dst->src[2]) {
        return 0;
    }
    const int mode = expert_activation_mode();
    if (mode >= 0 && mode <= 3) {
        return mode;
    }
    const auto * w = dst->src[0];
    const auto * a = dst->src[1];
    if (mode == 5 || mode == 6) {
        const bool down = w->ne[0] == 704 && w->ne[1] == 2816;
        const bool up = w->ne[0] == 2816 && w->ne[1] == 1408;
        return (mode == 5 ? down : up) ? 3 : 0;
    }
    return w->ne[0] == 704 && w->ne[1] == 2816 && w->ne[2] == 8 &&
        a->ne[1] == 1 && a->ne[2] == 128 && dst->src[2]->ne[0] == 8 ? 3 : 0;
}

template<int ACT>
__global__ void gather_expert_activation(const float * input, void * staging, const int32_t * source_rows,
        int rows, int kb, int channels, size_t channel_stride, size_t token_stride) {
    const int lane = threadIdx.x & 31;
    const int block = blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
    if (block >= rows*kb) {
        return;
    }
    const int row = block % rows;
    const int kblock = block / rows;
    const int source = source_rows[row];
    const float x = source < 0 ? 0.0f : input[size_t(source/channels)*token_stride +
        size_t(source%channels)*channel_stride + kblock*32 + lane];
    if constexpr (ACT == 2) {
        auto * output = reinterpret_cast<half *>(static_cast<uint4 *>(staging) +
            size_t(kblock*4 + lane/8)*rows + row);
        output[lane%8] = __float2half_rn(x);
    } else {
        float amax = fabsf(x);
        #pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, shift));
        }
        const float d = amax/127.0f;
        const int q = amax == 0.0f ? 0 : int(roundf(x/d));
        auto & output = static_cast<block_q8_1 *>(staging)[size_t(kblock)*rows + row];
        output.qs[lane] = int8_t(q);
        int sum = q;
        #pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1) {
            sum += __shfl_xor_sync(0xffffffff, sum, shift);
        }
        if (lane == 0) {
            output.ds = __floats2half2_rn(d, d*sum);
        }
    }
}

template<int ACT>
static void run_expert_activation(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * second) {
    const auto * a = dst->src[1];
    const auto * ids = dst->src[2];
    const int experts = dst->src[0]->ne[2];
    const int used = ids->ne[0];
    const int tokens = ids->ne[1];
    const int rows = used*tokens;
    const int k = a->ne[0];
    const int average = (rows + experts - 1)/experts;
    const int tile_m = average <= 64 ? 64 : 128;
    const int tiles = (rows + tile_m - 1)/tile_m + experts;
    auto stream = ctx.stream();
    ggml_cuda_pool_alloc<int32_t> source_rows(ctx.pool(), rows);
    ggml_cuda_pool_alloc<int32_t> output_rows(ctx.pool(), rows);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), tiles);
    CUDA_CHECK(cudaMemsetAsync(source_rows.get(), 0xff, size_t(rows)*sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, size_t(tiles)*sizeof(ggml_cuda_mm_id_tile_spec), stream));
    ggml_cuda_launch_mm_ids_helper(static_cast<const int32_t *>(ids->data), source_rows.get(), output_rows.get(),
        tile_spec.get(), experts, tokens, used, a->ne[1], tile_m, ids->nb[1]/sizeof(int32_t), a->ne[1], false,
        static_cast<float *>(dst->data), dst->ne[0], dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float), GGML_TYPE_F32, stream);
    const size_t bytes = ACT == 2 ? size_t(rows)*k*sizeof(half) : size_t(rows)*(k/32)*sizeof(block_q8_1);
    ggml_cuda_pool_alloc<uint8_t> staging(ctx.pool(), bytes);
    gather_expert_activation<ACT><<<(rows*(k/32) + 3)/4, 128, 0, stream>>>(
        static_cast<const float *>(a->data), staging.get(), source_rows.get(), rows, k/32, a->ne[1],
        a->nb[1]/sizeof(float), a->nb[2]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());

    const auto run = [&](ggml_tensor * out) {
        const auto * w = out->src[0];
        const int n = w->ne[1];
        // The routing helper clears skipped rows of the first destination.
        if (out != dst) {
            CUDA_CHECK(cudaMemsetAsync(out->data, 0, ggml_nbytes(out), stream));
        }
        const dim3 grid((n + 63)/64, tiles);
        if (tile_m == 64) {
            mul_mat_q4_g16_mma_id<64, ACT><<<grid, 128, (32/8)*(64 + 64)*sizeof(uint4), stream>>>(
                staging.get(), static_cast<const char *>(w->data), static_cast<float *>(out->data), n, k, rows,
                w->nb[1], w->nb[2], tile_spec.get(), nullptr, output_rows.get(), true);
        } else {
            mul_mat_q4_g16_mma_id<128, ACT><<<grid, 256, (64/8)*(128 + 64)*sizeof(uint4), stream>>>(
                staging.get(), static_cast<const char *>(w->data), static_cast<float *>(out->data), n, k, rows,
                w->nb[1], w->nb[2], tile_spec.get(), nullptr, output_rows.get(), true);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    run(dst);
    if (second) {
        run(second);
    }
}

static int g16_mma_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_Q4_G16_MMA");
        if (!env) {
            return 0;
        }
        if (std::strcmp(env, "1") == 0 || std::strcmp(env, "all") == 0) {
            return 1;
        }
        if (std::strcmp(env, "expert") == 0) {
            return 2;
        }
        if (std::strcmp(env, "dense") == 0) {
            return 3;
        }
        if (std::strcmp(env, "selective") == 0) {
            return 4;
        }
        return 0;
    }();
    return mode;
}

static bool g16_mma_enabled(bool routed) {
    const int mode = g16_mma_mode();
    return mode == 1 || (routed ? mode == 2 || mode == 4 : mode == 3);
}

// B1 and B3 from bench_g16_v3.cu, with P=1 and one token tile per launch.
template<int lanes, int tokens, int warps, bool routed = false>
__global__ void mul_mat_q4_g16(const char * __restrict__ weights, const block_q4_g16 * __restrict__ activation,
        float * __restrict__ dst, int nrows, int kb, size_t weight_stride, size_t dst_stride, moe_layout moe = {}) {
    constexpr bool correction = tokens == 8;
    constexpr int rows_per_block = warps * (32 / lanes);
    const int lane = threadIdx.x % 32;
    const int lid = lane % lanes;
    const int n = blockIdx.x * rows_per_block + (threadIdx.x / 32) * (32 / lanes) + lane / lanes;
    if constexpr (routed) {
        const int slot = blockIdx.y;
        const int token = blockIdx.z;
        const auto * id = reinterpret_cast<const int32_t *>(moe.ids +
            size_t(slot) * moe.id_slot_stride + size_t(token) * moe.id_token_stride);
        const int expert = *id;
        dst += size_t(slot) * moe.dst_slot_stride + size_t(token) * moe.dst_token_stride;
        if (expert < 0 || expert >= moe.experts) {
            if (lid == 0 && n < nrows) {
                dst[n] = 0.0f;
            }
            return;
        }
        weights += size_t(expert) * moe.expert_stride;
        activation += (size_t(token) * moe.channels + slot % moe.channels) * kb;
    }
    float out[tokens] = {};

    if (n < nrows) {
        const auto * w = reinterpret_cast<const block_q4_0 *>(weights + size_t(n) * weight_stride);
        for (int k = lid; k < kb; k += lanes) {
            int sl[tokens] = {};
            int sh[tokens] = {};
            int rl = 0;
            int rh = 0;
            const float dw = __half2float(w[k].d);

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t pw = load_weight(w[k].qs + 4 * j);
                const int wl = unpack_signed(pw);
                const int wh = unpack_signed(pw >> 4);
                if constexpr (correction) {
                    rl = __dp4a(wl, 0x01010101, rl);
                    rh = __dp4a(wh, 0x01010101, rh);
                }

#pragma unroll
                for (int t = 0; t < tokens; ++t) {
                    const uint32_t pa = activation[size_t(t) * kb + k].qs[j];
                    const int al = correction ? int(pa & 0x0f0f0f0fu) : unpack_signed(pa);
                    const int ah = correction ? int((pa >> 4) & 0x0f0f0f0fu) : unpack_signed(pa >> 4);
                    sl[t] = __dp4a(wl, al, sl[t]);
                    sh[t] = __dp4a(wh, ah, sh[t]);
                }
            }

#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                const auto & a = activation[size_t(t) * kb + k];
                const float dl = __half2float(a.d[0]);
                const float dh = __half2float(a.d[1]);
                const float sum = fmaf(float(sl[t] - 8 * rl), dl, float(sh[t] - 8 * rh) * dh);
                out[t] = fmaf(dw, sum, out[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < tokens; ++t) {
#pragma unroll
        for (int d = lanes / 2; d > 0; d >>= 1) {
            out[t] += __shfl_down_sync(0xffffffff, out[t], d, lanes);
        }
        if (lid == 0 && n < nrows) {
            dst[size_t(t) * dst_stride + n] = out[t];
        }
    }
}

} // namespace

bool ggml_cuda_volta_q4_g16_supported(const ggml_tensor * dst, int cc) {
    if (!dst || !dst->src[0] || !dst->src[1] || (dst->op == GGML_OP_MUL_MAT_ID && !dst->src[2])) {
        return false;
    }
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_Q4_G16");
        return env && std::strcmp(env, "1") == 0;
    }();
    const bool expert_prefill = dst->op == GGML_OP_MUL_MAT_ID && dst->src[1]->ne[2] > 8 && expert_activation_for(dst) != 0;
    if ((!enabled && !expert_prefill) || cc != GGML_CUDA_CC_VOLTA || !volta_mma_available(cc) || (dst->op != GGML_OP_MUL_MAT && dst->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }

    const bool routed = dst->op == GGML_OP_MUL_MAT_ID;
    if (routed) {
        static const bool moe_enabled = [] {
            const char * env = getenv("GGML_CUDA_Q4_G16_MOE");
            return env && std::strcmp(env, "1") == 0;
        }();
        if ((!moe_enabled && !expert_prefill && !g16_mma_enabled(true)) || ggml_get_op_params_i32(dst, GGML_MUL_MAT_ID_EXPERT_OFFSET) != 0) {
            return false;
        }
    }

    const auto * w = dst->src[0];
    const auto * a = dst->src[1];
    if (routed && !expert_prefill && g16_mma_mode() == 4) {
        const int64_t tokens = a->ne[2];
        if (tokens <= 8) {
            if (tokens != 1) {
                return false;
            }
        } else {
            // The measured table covers eight selected experts with broadcast input.
            if (w->ne[2] != 8 || dst->src[2]->ne[0] != 8 || a->ne[1] != 1) {
                return false;
            }
            const bool up = w->ne[0] == 2816 && w->ne[1] == 1408;
            const bool down = w->ne[0] == 704 && w->ne[1] == 2816;
            const bool large = tokens == 256 || tokens == 512 || tokens == 1024;
            if (!((up || down) && (tokens == 128 || large))) {
                return false;
            }
        }
    }
    const int64_t rows = a->ne[1] * a->ne[2];
    const bool mma = (expert_prefill || g16_mma_enabled(routed)) && (routed ? a->ne[2] > 8 : a->ne[1] >= 16);
    if (mma && (!ggml_is_contiguous(dst) || (w->flags & GGML_TENSOR_FLAG_PARAM))) {
        return false;
    }
    if (w->type != GGML_TYPE_Q4_0 || a->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            (rows <= 0 || rows > (mma ? 65536 : 512) || (!routed && !mma && rows != 1 && rows != 8)) || w->ne[0] <= 0 || w->ne[0] % QK4_0 ||
            w->ne[0] / QK4_0 > (INT_MAX - 32) / rows || w->ne[1] <= 0 || w->ne[1] > INT_MAX - 4) {
        return false;
    }

    if (routed) {
        const auto * ids = dst->src[2];
        const int64_t staged_rows = ids->ne[0]*ids->ne[1];
        if (expert_prefill && (staged_rows <= 0 || w->ne[0]/32 > (INT_MAX - 4)/staged_rows)) {
            return false;
        }
        if (a->ne[2] > (mma ? 1024 : 8) || ids->ne[0] <= 0 || ids->ne[0] > 64 || w->ne[2] <= 0 || w->ne[2] > INT_MAX ||
                (mma ? ids->nb[0] != sizeof(int32_t) : ids->nb[0] % sizeof(int32_t) != 0) || ids->nb[1] % sizeof(int32_t) ||
                uintptr_t(ids->data) % sizeof(int32_t) || w->nb[2] % 2 ||
                a->nb[2] % sizeof(float) || dst->nb[2] % sizeof(float)) {
            return false;
        }
    } else if (dst->src[2] || w->ne[2] != 1 || a->ne[2] != 1) {
        return false;
    }

    const auto * scale = dst->src[3];
    const bool scaled_expert = expert_prefill && expert_activation_mode() != 4 && scale &&
        scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) && ggml_nelements(scale) == w->ne[2] &&
        uintptr_t(scale->data) % sizeof(float) == 0;
    return w->ne[3] == 1 && a->ne[3] == 1 &&
        w->nb[0] == sizeof(block_q4_0) && w->nb[1] % 2 == 0 &&
        a->nb[0] == sizeof(float) && a->nb[1] % sizeof(float) == 0 &&
        dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0 &&
        uintptr_t(w->data) % 2 == 0 && uintptr_t(a->data) % sizeof(float) == 0 && uintptr_t(dst->data) % sizeof(float) == 0 &&
        ggml_get_op_params_i32(dst, 1) == GGML_HINT_NONE &&
        ggml_prec_get_src(dst, 0) == GGML_PREC_UNDEFINED && ggml_prec_get_src(dst, 1) == GGML_PREC_UNDEFINED &&
        ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED &&
        (!scale || scaled_expert) && !dst->src[4] && !dst->src[5] && !dst->src[6] && !dst->src[7];
}

void ggml_cuda_mul_mat_volta_q4_g16(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * second) {
    if (second && expert_activation_for(dst) != expert_activation_for(second)) {
        ggml_cuda_mul_mat_volta_q4_g16(ctx, dst);
        ggml_cuda_mul_mat_volta_q4_g16(ctx, second);
        return;
    }
    if (dst->op == GGML_OP_MUL_MAT_ID && dst->src[1]->ne[2] > 8) {
        if (expert_activation_for(dst) == 2) {
            run_expert_activation<1>(ctx, dst, second);
            return;
        }
        if (expert_activation_for(dst) == 3) {
            run_expert_activation<2>(ctx, dst, second);
            return;
        }
    }
    const auto * a = dst->src[1];
    const int kb = a->ne[0] / QK4_0;
    const int blocks = kb * a->ne[1] * a->ne[2];
    auto stream = ctx.stream();
    const bool mma = (expert_activation_for(dst) != 0 || g16_mma_enabled(dst->op == GGML_OP_MUL_MAT_ID)) && (dst->src[2] ? a->ne[2] > 8 : a->ne[1] >= 16);
    ggml_cuda_pool_alloc<block_q4_g16> quantized(ctx.pool(), blocks);
    quantize_q4_g16<<<(blocks + 3) / 4, 128, 0, stream>>>(
        static_cast<const float *>(a->data), quantized.get(), blocks, kb, a->nb[1] / sizeof(float), a->ne[1], a->nb[2] / sizeof(float), mma);
    CUDA_CHECK(cudaGetLastError());

    const auto run = [&](ggml_tensor * out) {
        const auto * w = out->src[0];
        const int n = w->ne[1];
        if (mma && out->src[2]) {
            const auto * ids = out->src[2];
            const int experts = w->ne[2];
            const int used = ids->ne[0];
            const int tokens = ids->ne[1];
            const int rows = used*tokens;
            const int average = (rows + experts - 1)/experts;
            static const bool compact_tiles = [] {
                const char * env = getenv("GGML_CUDA_Q4_G16_MMA_TILES");
                return expert_activation_mode() != 0 || g16_mma_mode() == 4 || (env && std::strcmp(env, "1") == 0);
            }();
            const int tile_m = average <= 64 ? 64 : (average <= 128 || compact_tiles) ? 128 : 192;
            const int tiles = (rows + tile_m - 1)/tile_m + experts;
            ggml_cuda_pool_alloc<int32_t> source_rows(ctx.pool(), rows);
            ggml_cuda_pool_alloc<int32_t> output_rows(ctx.pool(), rows);
            ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), tiles);
            CUDA_CHECK(cudaMemsetAsync(source_rows.get(), 0xff, size_t(rows)*sizeof(int32_t), stream));
            CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, size_t(tiles)*sizeof(ggml_cuda_mm_id_tile_spec), stream));
            ggml_cuda_launch_mm_ids_helper(static_cast<const int32_t *>(ids->data), source_rows.get(), output_rows.get(),
                tile_spec.get(), experts, tokens, used, a->ne[1], tile_m, ids->nb[1]/sizeof(int32_t), a->ne[1], false,
                static_cast<float *>(out->data), n, out->nb[1]/sizeof(float), out->nb[2]/sizeof(float), GGML_TYPE_F32, stream);
            const dim3 grid((n + 63)/64, tiles);
            if (tile_m == 64) {
                mul_mat_q4_g16_mma_id<64><<<grid, 128, (32/8)*(64 + 64)*sizeof(uint4), stream>>>(
                    quantized.get(), static_cast<const char *>(w->data), static_cast<float *>(out->data),
                    n, kb*32, blocks/kb, w->nb[1], w->nb[2], tile_spec.get(), source_rows.get(), output_rows.get(), compact_tiles);
            } else if (tile_m == 128) {
                mul_mat_q4_g16_mma_id<128><<<grid, 256, (64/8)*(128 + 64)*sizeof(uint4), stream>>>(
                    quantized.get(), static_cast<const char *>(w->data), static_cast<float *>(out->data),
                    n, kb*32, blocks/kb, w->nb[1], w->nb[2], tile_spec.get(), source_rows.get(), output_rows.get(), compact_tiles);
            } else {
                mul_mat_q4_g16_mma_id<192><<<grid, 384, (64/8)*(192 + 64)*sizeof(uint4), stream>>>(
                    quantized.get(), static_cast<const char *>(w->data), static_cast<float *>(out->data),
                    n, kb*32, blocks/kb, w->nb[1], w->nb[2], tile_spec.get(), source_rows.get(), output_rows.get(), compact_tiles);
            }
        } else if (mma) {
            const int m = a->ne[1];
            if (m <= 64) {
                mul_mat_q4_g16_mma<64, 32, 4><<<dim3((n + 63)/64, (m + 63)/64), 128, 0, stream>>>(
                    quantized.get(), static_cast<const char *>(w->data), static_cast<float *>(out->data), m, n, kb*32, w->nb[1]);
            } else {
                mul_mat_q4_g16_mma<128, 64, 1><<<dim3((n + 63)/64, (m + 127)/128), 256, 0, stream>>>(
                    quantized.get(), static_cast<const char *>(w->data), static_cast<float *>(out->data), m, n, kb*32, w->nb[1]);
            }
        } else if (const auto * ids = out->src[2]) {
            const moe_layout moe{static_cast<const char *>(ids->data), ids->nb[0], ids->nb[1], w->nb[2],
                out->nb[1] / sizeof(float), out->nb[2] / sizeof(float), int(a->ne[1]), int(w->ne[2])};
            const dim3 grid((n + 3) / 4, ids->ne[0], a->ne[2]);
            mul_mat_q4_g16<32, 1, 4, true><<<grid, 128, 0, stream>>>(
                static_cast<const char *>(w->data), quantized.get(), static_cast<float *>(out->data),
                n, kb, w->nb[1], 0, moe);
        } else if (a->ne[1] == 1) {
            mul_mat_q4_g16<32, 1, 4><<<(n + 3) / 4, 128, 0, stream>>>(
                static_cast<const char *>(w->data), quantized.get(), static_cast<float *>(out->data),
                n, kb, w->nb[1], out->nb[1] / sizeof(float));
        } else {
            mul_mat_q4_g16<16, 8, 2><<<(n + 3) / 4, 64, 0, stream>>>(
                static_cast<const char *>(w->data), quantized.get(), static_cast<float *>(out->data),
                n, kb, w->nb[1], out->nb[1] / sizeof(float));
        }
        CUDA_CHECK(cudaGetLastError());
    };
    run(dst);
    if (second) {
        run(second);
    }
}

#else

bool ggml_cuda_volta_q4_g16_supported(const ggml_tensor *, int) {
    return false;
}

void ggml_cuda_mul_mat_volta_q4_g16(ggml_backend_cuda_context &, ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("Volta Q4 G16 requires CUDA");
}

#endif
