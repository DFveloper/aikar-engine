#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct fattn_v_from_k_layout {
    int64_t nbq[4], nbk[4], nbv[4], nbm[4];
    int64_t queries, heads, kv_heads, tokens, mask_heads, mask_streams;
    int prefix, chunks, packed_mask;
    float scale, max_bias, softcap;
};

static __device__ float fattn_fp4_kv_value(const char * row, int d) {
    const auto & block = ((const block_nvfp4 *) row)[d/QK_NVFP4];
    const int sub = d % QK_NVFP4 / QK_NVFP4_SUB;
    const int j = d % QK_NVFP4_SUB;
    const uint8_t packed = block.qs[sub*(QK_NVFP4_SUB/2) + j % (QK_NVFP4_SUB/2)];
    const int code = j < QK_NVFP4_SUB/2 ? packed & 15 : packed >> 4;
    return __fmul_rn(ggml_cuda_ue4m3_to_fp32(block.d[sub]), kvalues_mxfp4[code]);
}

static __global__ void flash_attn_v_from_k(
        const char * q, const char * k, const char * v, const char * mask,
        const float * sinks, const float * scales, float * dst, fattn_v_from_k_layout p) {
    constexpr int dim = 512;
    constexpr int lanes = ggml_cuda_get_physical_warp_size();
    constexpr int values = dim/lanes;
    const int lane = threadIdx.x;
    const int64_t task = blockIdx.x;
    const int64_t head = task % p.heads;
    const int64_t query = task/p.heads % p.queries;
    const int64_t stream = task/(p.heads*p.queries);
    const int64_t kv_head = head/(p.heads/p.kv_heads);
    q += query*p.nbq[1] + head*p.nbq[2] + stream*p.nbq[3];
    k += kv_head*p.nbk[2] + stream*p.nbk[3];
    v += kv_head*p.nbv[2] + stream*p.nbv[3];
    if (mask) mask += query*p.nbm[1] + (head % p.mask_heads)*p.nbm[2] + (stream % p.mask_streams)*p.nbm[3];
    const uint32_t heads_log2 = 1u << uint32_t(floorf(log2f(float(p.heads))));
    const float slope = p.max_bias == 0 ? 1.0f : head < heads_log2 ?
            powf(powf(2.0f, -p.max_bias/heads_log2), head + 1) :
            powf(powf(2.0f, -p.max_bias/(2*heads_log2)), 2*(head - heads_log2) + 1);
    float query_values[values], norm[values], accum[values] = {};
#pragma unroll
    for (int i = 0; i < values; ++i) {
        const int d = lane + i*lanes;
        query_values[i] = __half2float(__float2half_rn(((const float *) q)[d]));
        norm[i] = scales[d];
    }
    float maximum = -INFINITY, sum = 0;
    const int64_t chunk_size = (p.tokens + p.chunks - 1)/p.chunks;
    const int64_t end = min(p.tokens, (blockIdx.y + 1)*chunk_size);
    for (int64_t token = blockIdx.y*chunk_size; token < end; ++token) {
        const float bias = !mask ? 0 : p.packed_mask ?
                ((((const uint32_t *) mask)[token/32] >> (token % 32)) & 1 ? -INFINITY : 0) :
                slope*__half2float(*(const half *) (mask + token*p.nbm[0]));
        if (bias == -INFINITY) continue;
        const char * key = k + token*p.nbk[1];
        const char * value = v + token*p.nbv[1];
        float key_values[values];
        float score = 0;
#pragma unroll
        for (int i = 0; i < values; ++i) {
            key_values[i] = fattn_fp4_kv_value(key, lane + i*lanes);
            score += __half2float(__float2half_rn(key_values[i]))*query_values[i];
        }
        score = warp_reduce_sum(score)*p.scale;
        if (p.softcap != 0) score = p.softcap*tanhf(score/p.softcap);
        score += bias;
        const float next_max = fmaxf(maximum, score);
        const float alpha = expf(maximum - next_max), weight = expf(score - next_max);
#pragma unroll
        for (int i = 0; i < values; ++i) {
            const int d = lane + i*lanes;
            const float reconstructed = d < p.prefix ? fattn_fp4_kv_value(value, d) : __fdiv_rn(key_values[i], norm[i]);
            accum[i] = accum[i]*alpha + weight*__half2float(__float2half_rn(reconstructed));
        }
        sum = sum*alpha + weight;
        maximum = next_max;
    }
    if (sinks && blockIdx.y == 0) {
        const float next_max = fmaxf(maximum, sinks[head]);
        const float alpha = expf(maximum - next_max);
#pragma unroll
        for (int i = 0; i < values; ++i) accum[i] *= alpha;
        sum = sum*alpha + expf(sinks[head] - next_max);
        maximum = next_max;
    }
    float * output = dst + task*(p.chunks == 1 ? dim : p.chunks*(dim + 2)) + blockIdx.y*(dim + 2);
#pragma unroll
    for (int i = 0; i < values; ++i) {
        output[lane + i*lanes] = p.chunks == 1 ? (sum == 0 ? 0 : accum[i]/sum) : accum[i];
    }
    if (p.chunks > 1 && lane == 0) { output[dim] = maximum; output[dim + 1] = sum; }
}

static __global__ void flash_attn_v_from_k_reduce(const float * partials, float * dst, int chunks) {
    constexpr int dim = 512;
    constexpr int lanes = ggml_cuda_get_physical_warp_size();
    const float * input = partials + int64_t(blockIdx.x)*chunks*(dim + 2);
    float maximum = -INFINITY, sum = 0, accum[dim/lanes] = {};
    for (int c = 0; c < chunks; ++c) {
        const float * part = input + c*(dim + 2);
        if (part[dim + 1] == 0) continue;
        const float next_max = fmaxf(maximum, part[dim]);
        const float alpha = expf(maximum - next_max), weight = expf(part[dim] - next_max);
#pragma unroll
        for (int i = 0; i < dim/lanes; ++i) accum[i] = accum[i]*alpha + part[threadIdx.x + i*lanes]*weight;
        sum = sum*alpha + part[dim + 1]*weight;
        maximum = next_max;
    }
#pragma unroll
    for (int i = 0; i < dim/lanes; ++i) dst[int64_t(blockIdx.x)*dim + threadIdx.x + i*lanes] = sum == 0 ? 0 : accum[i]/sum;
}

static void ggml_cuda_flash_attn_v_from_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    fattn_v_from_k_layout p = {};
    for (int i = 0; i < 4; ++i) {
        p.nbq[i] = q->nb[i]; p.nbk[i] = k->nb[i]; p.nbv[i] = v->nb[i];
        if (mask) p.nbm[i] = mask->nb[i];
    }
    p.queries = q->ne[1]; p.heads = q->ne[2]; p.kv_heads = k->ne[2]; p.tokens = k->ne[1];
    p.mask_heads = mask ? mask->ne[2] : 1; p.mask_streams = mask ? mask->ne[3] : 1;
    p.prefix = v->ne[0];
    p.packed_mask = mask && mask->type == GGML_TYPE_I32;
    p.chunks = q->ne[1] == 1 ? std::min<int64_t>(32, (p.tokens + 255)/256) : 1;
    memcpy(&p.scale, dst->op_params, sizeof(float));
    memcpy(&p.max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&p.softcap, (const float *) dst->op_params + 2, sizeof(float));
    const int64_t tasks = q->ne[1]*q->ne[2]*q->ne[3];
    ggml_cuda_pool_alloc<float> partials(ctx.pool());
    if (p.chunks > 1) partials.alloc(tasks*p.chunks*(512 + 2));
    flash_attn_v_from_k<<<dim3(tasks, p.chunks), WARP_SIZE, 0, ctx.stream()>>>(
            (const char *) q->data, (const char *) k->data, (const char *) v->data, mask ? (const char *) mask->data : nullptr,
            dst->src[4] ? (const float *) dst->src[4]->data : nullptr, (const float *) dst->src[8]->data,
            p.chunks > 1 ? partials.get() : (float *) dst->data, p);
    if (p.chunks > 1) flash_attn_v_from_k_reduce<<<tasks, WARP_SIZE, 0, ctx.stream()>>>(partials.get(), (float *) dst->data, p.chunks);
    CUDA_CHECK(cudaGetLastError());
}
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) selected);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + ggml_cuda_popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += ggml_cuda_popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :
                                             flash_attn_mask_to_sparse_indices<8, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

static bool ggml_cuda_flash_attn_ext_mma_f16_should_use_sparse(const int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, dst);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int cc = ggml_cuda_info().devices[device].cc;

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t gqa_ratio = Q->ne[2] / K->ne[2];
    const bool q8_kv = K->type == GGML_TYPE_Q8_KV && V->type == GGML_TYPE_Q8_KV;
    const bool volta_q8_sparse_shape = Q->ne[1] == 1 && Q->ne[0] == 256 && V->ne[0] == 256 &&
        gqa_ratio == 2 && dst->src[4] == nullptr;
    const bool volta_f16_sparse_shape = Q->ne[1] == 1 &&
        ((Q->ne[0] == 512 && V->ne[0] == 512 && gqa_ratio % 8 == 0) ||
         (Q->ne[0] == 576 && V->ne[0] == 512 && gqa_ratio % 16 == 0));
    const bool mma_sparse_available = q8_kv ? cc == GGML_CUDA_CC_VOLTA && volta_q8_sparse_shape :
        Q->ne[0] != 256 && (turing_mma_available(cc) || (volta_mma_available(cc) && volta_f16_sparse_shape));
    const bool volta_q8_single_token = q8_kv && cc == GGML_CUDA_CC_VOLTA &&
        volta_q8_sparse_shape && Q->ne[1] == 1;
    const int64_t sparse_min_kv = volta_q8_single_token ? 16384 : 4096;
    const bool sparse_kv_length = K->ne[1] >= std::max<int64_t>(sparse_min_kv, 2LL*n_kv_max);
    return GGML_CUDA_CC_IS_NVIDIA(cc) && mma_sparse_available &&
        mask != nullptr && mask->type == GGML_TYPE_F16 && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        sparse_kv_length;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    if (cc == GGML_CUDA_CC_VOLTA && ncols1 == 1 && ncols2 == 32) {
        return ggml_cuda_flash_attn_ext_mma_f16_should_use_sparse(ggml_cuda_get_device(), dst);
    }
    if (ncols2 == 32) {
        return false;
    }

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && mask->type == GGML_TYPE_F16 && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (DKQ == 256 && DV == 256 || DKQ == 512 && DV == 512 || DKQ == 576 && DV == 512) {
        if (cc == GGML_CUDA_CC_VOLTA && ggml_cuda_flash_attn_ext_mma_f16_should_use_sparse(ctx.device, dst)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, 32>(ctx, dst);
            return;
        }
    }
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (!volta_mma_available(cc) && Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2>(ctx, dst);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// One warp classifies a 32-key tile for all heads and V slices.
// 0 skips the tile, 1 omits mask loads and 2 applies the original mask.
template<int T>
static __global__ void volta_fa_mask(const char * mask, int64_t stride, int nq, bool packed, uint8_t * flags) {
    const int k = blockIdx.x*4 + threadIdx.y;
    const char * src = mask + blockIdx.y*T*stride;
    bool visible = false;
    bool bias = false;
    if (packed) {
        for (int j = threadIdx.x; j < T; j += 32) {
            if (blockIdx.y*T + j < nq) {
                const uint32_t word = ((const uint32_t *)(src + j*stride))[k];
                visible |= word != 0xffffffffu;
                bias |= word != 0;
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < T; j += 8) {
            if (j + threadIdx.x/4 >= T || blockIdx.y*T + j + threadIdx.x/4 >= nq) {
                break;
            }
            const uint4 x = ((const uint4 *)(src + (j + threadIdx.x/4)*stride))[4*k + threadIdx.x%4];
            visible |= (x.x != 0xfc00fc00u || x.y != 0xfc00fc00u || x.z != 0xfc00fc00u || x.w != 0xfc00fc00u);
            bias |= (x.x | x.y | x.z | x.w) != 0;
        }
    }
    const int any = __any_sync(0xffffffff, visible);
    const int mixed = __any_sync(0xffffffff, bias);
    if (threadIdx.x == 0) {
        flags[blockIdx.y*gridDim.x*4 + k] = any ? 1 + mixed : 0;
    }
}

// Split only the V columns. Both halves use the same QK, softmax and warp reduction order.
struct volta_fa_args {
    const float2 * q;
    const char * k;
    const char * v;
    const half * mask;
    const int * rows;
    float2 * out;
    const uint8_t * flags;
    int q1, q2, k1, k2, v1, v2, m1, nk;
    uint3 nq;
    float scale;
};

template<int D, int G, int S, int NCOLS, bool packed = false, bool paged = false, bool fp8 = false>
static __global__ void __launch_bounds__(NCOLS*(D == 512 ? 4 : 2)) volta_fa_tile(volta_fa_args a) {
#ifdef VOLTA_MMA_AVAILABLE
    if constexpr (packed) {
        a.rows = nullptr;
        a.k1 = a.v1 = D/2;
    }
    constexpr int T = NCOLS/G;
    constexpr int nwarps = NCOLS*(D == 512 ? 4 : 2)/32;
    const int h = (blockIdx.x/(D/S)) % (16/G);
    // Schedule the longest causal tiles first.
    const int j = (gridDim.x - 1 - blockIdx.x) / ((16/G)*(D/S));
    const int v = (blockIdx.x % (D/S))*S;
    flash_attn_ext_f16_process_tile<D, S, T, G, nwarps, false, false, false, false, false, false, D, true, paged, fp8>(
        a.q + h*G*a.q2, a.k + int64_t(h)*a.k2, a.v + int64_t(h)*a.v2 + v*(fp8 ? 1 : 2), a.mask, a.rows, nullptr,
        a.out + (h*G*D + v)/2, nullptr, a.scale, 1.0f, 0.0f, a.nq, 16, G, a.nk,
        a.q1, a.q2, a.k1, a.v1, a.m1, j, 0, 0, a.nk/32, a.nk/32, a.flags + j*(a.nk/32));
#endif
}

static __device__ __forceinline__ int volta_fa_next_tile(const uint8_t * flags, int kb, int nk_tiles) {
    ++kb;
    while (kb < nk_tiles && flags[kb] == 0) { ++kb; }
    return kb;
}

template<int DV, int STRIDE_V, bool packed, bool paged, bool fp8>
static __device__ __forceinline__ void volta_fa_512_consume(
        tile<32, 4, half2> * const VKQ_C,
        const half2 * const V_h2, const int v1, const int * const rows,
        const uint8_t * const flags, const int nk_tiles, const int kb_first,
        half2 * const tile_Vs,
        uint4 * const shared_B, half2 * const shared_scale,
        const int key_part, const int tx, const int v_offset) {
#ifdef VOLTA_MMA_AVAILABLE
    using T_A_VKQ = tile< 8, 4, half2, DATA_LAYOUT_J_MAJOR_MIRRORED>;
    using T_B_VKQ = tile<32, 4, half2, DATA_LAYOUT_I_MAJOR>;
    using T_C_VKQ = tile<32, 4, half2, DATA_LAYOUT_I_MAJOR>;
    constexpr int nbatch_fa = 32;
    constexpr int chunk_u4 = DV/2/4;

    const auto load_v_tile = [&](const int kb) {
        if constexpr (packed) {
            return;
        }
        if (tx < chunk_u4) {
            constexpr int v_unroll = fp8 ? 1 : 8;
#pragma unroll v_unroll
            for (int r = 0; r < 8; ++r) {
                const int row = key_part*8 + r;
                const int token = kb*nbatch_fa + row;
                const int64_t kv_row = paged ? fattn_block_row(rows, token) : rows ? max(rows[token], 0) : token;
                const uint4 val = fattn_load_8<fp8>((const char *) V_h2, kv_row*v1 + v_offset + tx*4);
                *reinterpret_cast<uint4 *>(tile_Vs + row*STRIDE_V + tx*4) = val;
            }
        }
        __syncwarp();
    };

    const auto vkq_tile = [&](const int parity, const int kb) {
        const int b_index = (parity*4 + key_part)*32 + tx;
        const half2 scale = shared_scale[b_index];
#pragma unroll
        for (int i = 0; i < DV/(2*T_C_VKQ::J); ++i) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] *= scale;
            }
        }
        const T_B_VKQ B = *reinterpret_cast<const T_B_VKQ *>(shared_B + b_index);
#pragma unroll
        for (int i = 0; i < DV; i += 8) {
            T_A_VKQ V_A;
            if constexpr (packed) {
                // Each lane reads columns from two rows four tokens apart.
                const int lane = tx%4 + (tx/16)*4;
                const int offset = (kb*4 + key_part)*512 + v_offset*2 + i + lane;
                const uint4 val = __ldg(reinterpret_cast<const uint4 *>(V_h2) + offset);
                memcpy(V_A.x, &val, sizeof(val));
            } else {
                load_ldmatrix_swizzled<STRIDE_V>(V_A, tile_Vs, key_part*8*STRIDE_V + i/2);
            }
            mma(VKQ_C[i/8], B, V_A);
        }
    };

    if constexpr (packed) {
        int kb = kb_first;
        int parity = 0;
        asm volatile("barrier.sync 2, 512;" ::: "memory");
        while (kb < nk_tiles) {
            vkq_tile(parity, kb);
            ++kb;
            while (kb < nk_tiles && flags[kb] == 0) { ++kb; }
            if (kb < nk_tiles) {
                vkq_tile(parity + 1, kb);
                ++kb;
                while (kb < nk_tiles && flags[kb] == 0) { ++kb; }
            }
            asm volatile("barrier.sync 2, 512;" ::: "memory");
            parity ^= 2;
        }
        return;
    }

    if (kb_first < nk_tiles) {
        load_v_tile(kb_first);
    }
    asm volatile("barrier.sync 2, 512;" ::: "memory");

    int kb = kb_first;
    int parity = 0;
    while (kb < nk_tiles) {
        vkq_tile(parity, kb);

        int next = kb + 1;
        while (next < nk_tiles && flags[next] == 0) {
            ++next;
        }
        // Each warp owns its V tile. Refill it while the QK producer finishes the next tile.
        if (next < nk_tiles) {
            __syncwarp();
            load_v_tile(next);
        }
        asm volatile("barrier.sync 2, 512;" ::: "memory");
        if (next >= nk_tiles) {
            break;
        }
        kb = next;
        parity ^= 1;
    }
#endif
}

constexpr int volta_fa_512_combine_stride = 100;
constexpr int volta_fa_512_combine_size = 4*32*volta_fa_512_combine_stride;
constexpr int volta_fa_512_meta_size = 4*32*sizeof(float2);

// Separate QK producers and VKQ consumers use double-buffered probabilities and
// named barriers so producer state and consumer accumulators do not overlap in registers.
template<bool contiguous, bool packed = false, bool paged = false, bool fp8 = false>
static __global__ void __launch_bounds__(512) volta_fa_tile_512_ws(volta_fa_args a) {
#ifdef VOLTA_MMA_AVAILABLE
    if constexpr (contiguous) {
        a.rows = nullptr;
        a.k1 = a.v1 = 256;
    }
    constexpr int D = 512, G = 8, ncols = 32, T = 4, nwarps = 16, np = 4;
    constexpr int nbatch_fa = 32;
    constexpr int stride_Q = D/2 + 4, stride_K = 128 + 4;
    using T_A_KQ  = tile< 8, 4, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using T_B_KQ  = tile<32, 4, half2, DATA_LAYOUT_I_MAJOR>;
    using T_C_KQ  = tile<32, 8, float, DATA_LAYOUT_I_MAJOR>;
    using T_A_VKQ = tile< 8, 4, half2, DATA_LAYOUT_J_MAJOR_MIRRORED>;
    using T_B_VKQ = tile<32, 4, half2, DATA_LAYOUT_I_MAJOR>;
    using T_C_VKQ = tile<32, 4, half2, DATA_LAYOUT_I_MAJOR>;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int h = blockIdx.x % (16/G);
    const int jt = (gridDim.x - 1 - blockIdx.x) / (16/G);
    const bool is_qk = ty < np;
    const int key_part = is_qk ? ty : (ty - np) % np;
    const int v_slice = is_qk ? 0 : (ty - np)/np;

    extern __shared__ half2 smem[];
    half2 * tile_Q = smem;
    half2 * tile_K = tile_Q + ncols*stride_Q;
    half2 * tile_V0 = tile_K + nbatch_fa*stride_K;
    half2 * tile_V1 = tile_V0 + nbatch_fa*100;
    half2 * tile_V2 = tile_V1 + nbatch_fa*100;
    uint4 * shared_B = reinterpret_cast<uint4 *>(packed ? tile_Q + ncols*stride_Q : tile_V2 + nbatch_fa*100);
    static_assert(ncols*stride_Q + 4*4*32*5 <= volta_fa_512_combine_size);
    half2 * shared_scale = reinterpret_cast<half2 *>(shared_B + (packed ? 4 : 2)*4*32);
    // Keep the softmax metadata out of the region reused for the output combine.
    float2 * shared_meta = reinterpret_cast<float2 *>(packed ? smem + volta_fa_512_combine_size : shared_scale + 2*4*32);

    const float2 * const Q_f2 = a.q + h*G*a.q2;
    const half2 * const K_h2 = reinterpret_cast<const half2 *>(a.k + int64_t(h)*a.k2);
    const half2 * const V_h2 = reinterpret_cast<const half2 *>(a.v + int64_t(h)*a.v2);
    const half2 scale_h2 = make_half2(a.scale, a.scale);

#pragma unroll
    for (int stride_k : {32, 16, 8, 4}) {
        const int k0_start = stride_k == 32 ? 0 : D/2 - (D/2) % (2*stride_k);
        const int k0_stop  =                                    D/2 - (D/2) % (1*stride_k);
        const int stride_jc = 32/stride_k;

#pragma unroll
        for (int jc0 = 0; jc0 < ncols; jc0 += nwarps*stride_jc) {
            const int jc = jc0 + ty*stride_jc + (stride_k == 32 ? 0 : tx/stride_k);
            if (jc0 + nwarps*stride_jc > ncols && jc >= ncols) {
                break;
            }
            const int j = jc/G;
            const int c = jc % G;
            if (jt*T + j < int(a.nq.z)) {
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == 32 ? tx : tx % stride_k);
                    const float2 tmp = Q_f2[(jt*T + j)*a.q1 + c*a.q2 + k];
                    tile_Q[jc*stride_Q + k] = scale_h2 * make_half2(tmp.x, tmp.y);
                }
            } else {
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == 32 ? tx : tx % stride_k);
                    tile_Q[jc*stride_Q + k] = make_half2(0.0f, 0.0f);
                }
            }
        }
    }
    asm volatile("barrier.sync 0, 512;" ::: "memory");

    const int nk_tiles = a.nk/nbatch_fa;
    const uint8_t * const flags = a.flags + jt*nk_tiles;
    int kb_first = 0;
    while (kb_first < nk_tiles && flags[kb_first] == 0) {
        ++kb_first;
    }

    if (is_qk) {
        float KQ_max[2] = {-FLT_MAX/2.0f, -FLT_MAX/2.0f};
        float KQ_rowsum[2] = {0.0f, 0.0f};
        uint4 k_prefetch[8];
        constexpr int cached = contiguous ? 2 : 5;
        T_B_KQ q_cache[cached];
#pragma unroll
        for (int iq = 0; iq < cached; ++iq) {
            load_ldmatrix(q_cache[iq], tile_Q + iq*4, stride_Q);
        }

        const auto fetch_k_chunk = [&](const int kb, const int k_global) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = key_part*8 + r;
                const int token = kb*nbatch_fa + row;
                const int64_t kv_row = paged ? fattn_block_row(a.rows, token) : a.rows ? max(a.rows[token], 0) : token;
                k_prefetch[r] = fattn_load_8<fp8>((const char *) K_h2, kv_row*a.k1 + k_global + tx*4);
            }
        };
        const auto store_k_chunk = [&]() {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = key_part*8 + r;
                *reinterpret_cast<uint4 *>(tile_K + row*stride_K + tx*4) = k_prefetch[r];
            }
        };

        const auto qk_tile = [&](const int kb, const int next, T_C_KQ * KQ_C) {
            T_B_KQ Q_B[1];

            if constexpr (contiguous) {
                // The gather packs eight consecutive keys in MMA lane order.
                const int row = kb*nbatch_fa + key_part*8;
                const uint4 * keys = reinterpret_cast<const uint4 *>(K_h2) + row*64 + T_A_KQ::get_i(0);
                const uint4 * other = keys + (min(next, nk_tiles - 1) - kb)*nbatch_fa*64;
#pragma unroll
                for (int j = 0; j < 64; ++j) {
                    const int off = (j + 32) % 64;
                    T_A_KQ K_A, K_B;
                    const uint4 v = __ldg(keys + off*8);
                    if constexpr (packed) {
                        const uint4 v2 = __ldg(other + off*8);
                        memcpy(K_B.x, &v2, sizeof(v2));
                    }
                    memcpy(K_A.x, &v, sizeof(v));
                    load_ldmatrix(Q_B[0], tile_Q + off*4, stride_Q);
                    mma(KQ_C[0], Q_B[0], K_A);
                    if constexpr (packed) { mma(KQ_C[1], Q_B[0], K_B); }
                }
            } else {
                store_k_chunk();
                __syncwarp();
                fetch_k_chunk(kb, 0);

#pragma unroll
                for (int k = 0; k < D/4; k += T_A_KQ::J) {
                    load_ldmatrix(Q_B[0], tile_Q + D/4 + k, stride_Q);
                    T_A_KQ K_A;
                    load_ldmatrix_swizzled<stride_K>(K_A, tile_K, key_part*8*stride_K + k);
                    mma(KQ_C[0], Q_B[0], K_A);
                }
                __syncwarp();
                store_k_chunk();
                __syncwarp();

                if (next < nk_tiles) { fetch_k_chunk(next, D/4); }

#pragma unroll
                for (int k = 0; k < D/4; k += T_A_KQ::J) {
                    if (k < 4*cached) {
                        Q_B[0] = q_cache[k/4];
                    } else {
                        load_ldmatrix(Q_B[0], tile_Q + k, stride_Q);
                    }
                    T_A_KQ K_A;
                    load_ldmatrix_swizzled<stride_K>(K_A, tile_K, key_part*8*stride_K + k);
                    mma(KQ_C[0], Q_B[0], K_A);
                }
            }
        };

        const auto write_tile = [&](const int kb, const int parity, T_C_KQ * KQ_C) {
            if (flags[kb] == 2) {
                const int k_VKQ_0 = kb*nbatch_fa;
                const int i0 = key_part*T_C_KQ::J;
#pragma unroll
                for (int l0 = 0; l0 < T_C_KQ::ne; l0 += 2) {
                    const int i = (i0 + T_C_KQ::get_j(l0))/2;
                    const int j = T_C_KQ::get_i(l0)/G;
                    const int query = fastmodulo(jt*T + j, a.nq);
                    const float mask_x = 2*i < nbatch_fa ? fattn_mask_value(a.mask, a.m1, query, k_VKQ_0 + 2*i) : 0.0f;
                    const float mask_y = 2*i + 1 < nbatch_fa ? fattn_mask_value(a.mask, a.m1, query, k_VKQ_0 + 2*i + 1) : 0.0f;
                    KQ_C[0].x[l0 + 0] += mask_x;
                    KQ_C[0].x[l0 + 1] += mask_y;
                }
            }

            float KQ_max_new[2] = {KQ_max[0], KQ_max[1]};
            float KQ_rowsum_add[2] = {0.0f, 0.0f};
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                const int KQ_idx = (l/2) % 2;
                const float KQ_value = KQ_C[0].x[l] + FATTN_KQ_MAX_OFFSET;
                KQ_max_new[KQ_idx] = fmaxf(KQ_max_new[KQ_idx], KQ_value);
            }
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                KQ_max_new[col] = fmaxf(KQ_max_new[col], ggml_cuda_shfl_xor(KQ_max_new[col], 2, 32));
            }
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                const int KQ_idx = (l/2) % 2;
                const float KQ_value = expf(KQ_C[0].x[l] - KQ_max_new[KQ_idx]);
                KQ_C[0].x[l] = KQ_value;
                KQ_rowsum_add[KQ_idx] += KQ_value;
            }

            float KQ_max_scale[2];
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                const float KQ_max_diff = KQ_max[col] - KQ_max_new[col];
                KQ_max_scale[col] = expf(KQ_max_diff);
                KQ_max[col] = KQ_max_new[col];
                *reinterpret_cast<uint32_t *>(&KQ_max_scale[col]) *= KQ_max_diff >= SOFTMAX_FTZ_THRESHOLD;
                KQ_rowsum[col] = KQ_max_scale[col]*KQ_rowsum[col] + KQ_rowsum_add[col];
            }

            const int col = (tx/2) % 2;
            const half2 scale = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
            shared_scale[(parity*4 + key_part)*32 + tx] = scale;
            const T_B_VKQ B = get_half2(KQ_C[0]);
            shared_B[(parity*4 + key_part)*32 + tx] = *reinterpret_cast<const uint4 *>(&B);
        };

        if constexpr (!contiguous) {
            if (kb_first < nk_tiles) { fetch_k_chunk(kb_first, D/4); }
        }
        // Reuse each query load across independent dot products. Keep softmax updates in key order.
        int kb = kb_first;
        int parity = 0;
        while (kb < nk_tiles) {
            const int next = volta_fa_next_tile(flags, kb, nk_tiles);
            T_C_KQ KQ_C[packed ? 2 : 1];
            qk_tile(kb, next, KQ_C);
            write_tile(kb, parity, KQ_C);
            if constexpr (packed) {
                if (next < nk_tiles) { write_tile(next, parity + 1, KQ_C + 1); }
            }
            asm volatile("barrier.sync 2, 512;" ::: "memory");
            kb = packed ? volta_fa_next_tile(flags, next, nk_tiles) : next;
            parity ^= packed ? 2 : 1;
        }
        asm volatile("barrier.sync 2, 512;" ::: "memory");

#pragma unroll
        for (int col = 0; col < 2; ++col) {
            KQ_rowsum[col] += ggml_cuda_shfl_xor(KQ_rowsum[col], 2, 32);
        }
        const int col = (tx & 2)/2;
        shared_meta[key_part*32 + tx] = make_float2(col == 0 ? KQ_max[0] : KQ_max[1], col == 0 ? KQ_rowsum[0] : KQ_rowsum[1]);
        asm volatile("barrier.sync 3, 128;" ::: "memory");
        if (ty == 0) {
            constexpr int nmeta = 4;
            float2 meta[nmeta];
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                meta[imeta] = shared_meta[imeta*32 + tx];
            }
            float KQ_cmn = meta[0].x;
#pragma unroll
            for (int imeta = 1; imeta < nmeta; ++imeta) {
                KQ_cmn = fmaxf(KQ_cmn, meta[imeta].x);
            }
            float KQ_cms[nmeta];
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                KQ_cms[imeta] = expf(meta[imeta].x - KQ_cmn);
            }
            float KQ_crs = KQ_cms[0]*meta[0].y;
#pragma unroll
            for (int imeta = 1; imeta < nmeta; ++imeta) {
                KQ_crs += KQ_cms[imeta]*meta[imeta].y;
            }
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                shared_meta[imeta*32 + tx] = make_float2(KQ_cms[imeta], KQ_crs);
            }
        }
        asm volatile("barrier.sync 3, 128;" ::: "memory");
        asm volatile("barrier.sync 2, 512;" ::: "memory");
        return;
    }

    T_C_VKQ VKQ_C[22];
    {
        if (v_slice < 2) {
            volta_fa_512_consume<176, 100, packed, paged, fp8>(VKQ_C, V_h2, a.v1, a.rows, flags, nk_tiles, kb_first,
                v_slice == 0 ? tile_V0 : tile_V1, shared_B, shared_scale, key_part, tx, v_slice*88);
        } else {
            volta_fa_512_consume<160, 100, packed, paged, fp8>(VKQ_C, V_h2, a.v1, a.rows, flags, nk_tiles, kb_first,
                tile_V2, shared_B, shared_scale, key_part, tx, 176);
        }
    }
    asm volatile("barrier.sync 2, 512;" ::: "memory");

    half2 * const tile_C = smem;
    constexpr int combine_stride = volta_fa_512_combine_stride;
#pragma unroll
    for (int slice = 0; slice < 3; ++slice) {
        if (!is_qk && v_slice == slice) {
            const int row = key_part*32 + tx;
            if (slice < 2) {
#pragma unroll
                for (int k1 = 0; k1 < 88; k1 += T_C_VKQ::J) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        tile_C[row*combine_stride + k1 + l] = VKQ_C[k1/T_C_VKQ::J].x[l];
                    }
                }
            } else {
#pragma unroll
                for (int k1 = 0; k1 < 80; k1 += T_C_VKQ::J) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        tile_C[row*combine_stride + k1 + l] = VKQ_C[k1/T_C_VKQ::J].x[l];
                    }
                }
            }
        }
        asm volatile("barrier.sync 1, 384;" ::: "memory");

        const int width_half2 = slice < 2 ? 88 : 80;
        const int dst_offset = slice == 0 ? 0 : (slice == 1 ? 88 : 176);
#pragma unroll
        for (int jc0_dst = 0; jc0_dst < ncols; jc0_dst += nwarps - np) {
            const int jc_dst = jc0_dst + (ty - np);
            if (jc_dst >= ncols) {
                break;
            }
            const int j_dst = jc_dst/G;
            const int c_dst = jc_dst % G;
            if (jt*T + j_dst >= int(a.nq.z)) {
                continue;
            }
            const float2 * const meta_j = shared_meta + jc_dst;
#pragma unroll
            for (int k0 = 0; k0 < width_half2; k0 += 32) {
                const int k = k0 + tx;
                if (k >= width_half2) {
                    continue;
                }
                float2 dstk_val = make_float2(0.0f, 0.0f);
#pragma unroll
                for (int ip = 0; ip < np; ++ip) {
                    const float KQ_crs = meta_j[ip*32].x;
                    const float2 dstk_val_add = __half22float2(tile_C[(jc_dst + ip*32)*combine_stride + k]);
                    dstk_val.x += dstk_val_add.x*KQ_crs;
                    dstk_val.y += dstk_val_add.y*KQ_crs;
                }
                const float KQ_rowsum_j = meta_j[0].y == 0.0f ? 1.0f : meta_j[0].y;
                dstk_val.x /= KQ_rowsum_j;
                dstk_val.y /= KQ_rowsum_j;
                const int head = h*G + c_dst;
                a.out[((jt*T + j_dst)*16 + head)*(D/2) + dst_offset + k] = dstk_val;
            }
        }
        if (slice < 2) {
            asm volatile("barrier.sync 1, 384;" ::: "memory");
        }
    }
#endif
}

static __global__ void volta_fa_gather_512(volta_fa_args a, uint4 * dst) {
    const int head = blockIdx.y;
    const int row = max(a.rows[blockIdx.x], 0);
    const int lane = threadIdx.x % 64;
    const bool value = threadIdx.x >= 64;
    const char * src = value ? a.v : a.k;
    src += head*(value ? a.v2 : a.k2) + int64_t(row)*4*(value ? a.v1 : a.k1);
    const int offset = value ? blockIdx.x*64 + lane : (blockIdx.x/8*64 + lane)*8 + blockIdx.x%8;
    dst[(2*value + head)*a.nk*64 + offset] = reinterpret_cast<const uint4 *>(src)[lane];
}

template<int D, int G, int S, int NCOLS, bool USE_WS = false, bool packed = false, bool paged = false, bool fp8 = false>
static void volta_fa_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int T = NCOLS/G;
    constexpr bool use_512_16w = USE_WS && D == 512 && G == 8 && S == 256 && NCOLS == 64;
    constexpr int launch_T = use_512_16w ? 4 : T;
    constexpr int nwarps = NCOLS*(D == 512 ? 4 : 2)/32;
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * r = dst->src[5];
    const int n = (q->ne[1] + launch_T - 1)/launch_T, nk = r ? r->ne[0] : k->ne[1];
    ggml_cuda_pool_alloc<uint8_t> flags(ctx.pool(), size_t(n)*(nk/32));
    volta_fa_mask<launch_T><<<dim3(nk/128, n), dim3(32, 4), 0, ctx.stream()>>>(
        (const char *)m->data, m->nb[1], int(q->ne[1]), m->type == GGML_TYPE_I32, flags.get());
    CUDA_CHECK(cudaGetLastError());
    volta_fa_args a{(const float2 *)q->data, (const char *)k->data, (const char *)v->data, (const half *)m->data,
        r ? (const int *)r->data : nullptr, (float2 *)dst->data, flags.get(), int(q->nb[1]/8), int(q->nb[2]/8),
        int(k->nb[1]/4), int(k->nb[2]), int(v->nb[1]/4), int(v->nb[2]), m->type == GGML_TYPE_I32 ? -int(m->nb[1]) : int(m->nb[1]/2),
        nk, init_fastdiv_values(q->ne[1]), ggml_get_op_params_f32(dst, 0)};
    if constexpr (paged) {
        a.rows = (const int *) dst->src[9]->data;
        if (fp8) {
            a.k1 *= 2;
            a.v1 *= 2;
        }
    }
    constexpr int smem_512_ws = sizeof(half2)*23936;
    constexpr int smem_512_packed = sizeof(half2)*volta_fa_512_combine_size + volta_fa_512_meta_size;
    if constexpr (use_512_16w) {
        ggml_cuda_pool_alloc<uint4> kv(ctx.pool());
        if (!paged && a.rows && nk <= 16384 && n >= 128) {
            kv.alloc(size_t(nk)*256);
            volta_fa_gather_512<<<dim3(nk, 2), 128, 0, ctx.stream()>>>(a, kv.get());
            CUDA_CHECK(cudaGetLastError());
            a.rows = nullptr;
            a.k = reinterpret_cast<const char *>(kv.get());
            a.v = a.k + nk*2048;
            a.k1 = a.v1 = 256;
            a.k2 = a.v2 = nk*1024;
        }
        static thread_local bool configured[GGML_CUDA_MAX_DEVICES] = {};
        if (!configured[ctx.device]) {
            CUDA_CHECK(cudaFuncSetAttribute(volta_fa_tile_512_ws<false, false, paged, fp8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_512_ws));
            CUDA_CHECK(cudaFuncSetAttribute(volta_fa_tile_512_ws<true, packed>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                packed ? smem_512_packed : smem_512_ws));
            configured[ctx.device] = true;
        }
        auto kernel = packed || kv.get() ? volta_fa_tile_512_ws<true, packed> : volta_fa_tile_512_ws<false, false, paged, fp8>;
        kernel<<<n*(16/G), dim3(32, 16), packed ? smem_512_packed : smem_512_ws, ctx.stream()>>>(a);
    } else {
        // Match the padded Q, KV, mask and warp combine tiles in flash_attn_ext_f16_process_tile.
        constexpr auto cfg = ggml_cuda_fattn_mma_get_config_volta(D, S, NCOLS);
        static_assert(cfg.nthreads == nwarps*32 && cfg.nbatch_fa == 32 && !cfg.Q_in_reg);
        constexpr int data = NCOLS*(D/2 + 4) + cfg.nbatch_fa*(std::max(cfg.nbatch_K2, cfg.nbatch_V2) + 4) + T*(cfg.nbatch_fa/2 + 4);
        constexpr int combine = cfg.nthreads*(cfg.nbatch_combine + 4);
        constexpr int smem = sizeof(half2)*(data > combine ? data : combine);
        static thread_local bool configured[GGML_CUDA_MAX_DEVICES] = {};
        if (!configured[ctx.device]) {
            CUDA_CHECK(cudaFuncSetAttribute(volta_fa_tile<D, G, S, NCOLS, packed, paged, fp8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
            configured[ctx.device] = true;
        }
        volta_fa_tile<D, G, S, NCOLS, packed, paged, fp8><<<n*(16/G)*(D/S), dim3(32, nwarps), smem, ctx.stream()>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif

template <int DKQ, int DV>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = dst->src[5] ? dst->src[5]->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    // On Volta the GQA optimizations aren't as impactful vs. minimizing wasted compute:
    if (cc == GGML_CUDA_CC_VOLTA) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if constexpr ((DKQ == 512 || DKQ == 256) && DKQ == DV) {
            constexpr int group = DKQ == 512 ? 8 : 2;
            const auto * rows = dst->src[5];
            const auto can_use = [&](const int queries, const int64_t tiles) {
                const int sm = ggml_cuda_info().devices[ctx.device].nsm;
                // Keep Stream-K for short queries with a sparse last wave. Larger batches benefit from skipping masked tiles.
                const bool whole = tiles > 0 && sm > 0 && (Q->ne[1] >= 128 || 100*tiles >= 75*sm*((tiles + sm - 1)/sm));
                return whole && use_gqa_opt && gqa_ratio == group && Q->ne[2] == 16 && Q->ne[3] == 1 &&
                    Q->ne[1] <= 65535*queries &&
                    mask && mask->ne[1] >= Q->ne[1] && ((uintptr_t(mask->data) | uintptr_t(K->data) | uintptr_t(V->data)) & 15) == 0 &&
                    tiles*n_kv <= int64_t(INT_MAX)*32 &&
                    Q->type == GGML_TYPE_F32 && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
                    K->ne[0] == DKQ && ggml_are_same_shape(K, V) && K->nb[2] <= INT_MAX && V->nb[2] <= INT_MAX &&
                    Q->nb[0] == sizeof(float) && K->nb[0] == sizeof(half) && V->nb[0] == sizeof(half) &&
                    (mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_I32) &&
                    (!rows || (rows->type == GGML_TYPE_I32 && ggml_is_contiguous(rows))) &&
                    !dst->src[4] && !dst->src[6] && !dst->src[7] && !dst->src[8] &&
                    ggml_get_op_params_f32(dst, 2) == 0 && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst);
            };
            if constexpr (DKQ == 256) {
                constexpr int queries128 = 128/group;
                const int64_t tiles128 = ((Q->ne[1] + queries128 - 1)/queries128)*(16/group);
                if (can_use(queries128, tiles128)) {
                    volta_fa_launch<DKQ, group, 256, 128>(ctx, dst);
                    return;
                }
            } else {
                constexpr int queries64 = 64/group;
                const int64_t tiles64 = ((Q->ne[1] + queries64 - 1)/queries64)*(16/group);
                if (can_use(queries64, tiles64)) {
                    constexpr int queries32 = 32/group;
                    const int64_t tiles32 = ((Q->ne[1] + queries32 - 1)/queries32)*(16/group);
                    if (can_use(queries32, tiles32)) {
                        volta_fa_launch<DKQ, group, 256, 64, true>(ctx, dst);
                    } else {
                        volta_fa_launch<DKQ, group, 256, 64, false>(ctx, dst);
                    }
                    return;
                }
            }
            constexpr int queries64 = 64/group;
            const int64_t tiles64 = ((Q->ne[1] + queries64 - 1)/queries64)*(16/group);
            if (can_use(queries64, tiles64)) {
                volta_fa_launch<DKQ, group, 256, 64>(ctx, dst);
                return;
            }
        }
#endif
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if constexpr (DKQ <= 256) {
            if (use_gqa_opt && gqa_ratio % 2 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
                return;
            }

            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
            return;
        } else {
            if (use_gqa_opt && gqa_ratio % 2 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
                return;
            }
            GGML_ABORT("fatal error");
        }
    }

    // On RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask.
    if (amd_wmma_available(cc)) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 2 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
            return;
        }
    }

    if (use_gqa_opt && gqa_ratio > 4) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 2) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 1) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
        return;
    }

    if constexpr (DKQ <= 256) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

#define FATTN_VEC_CASES_EXT_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(512, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASE(512, F16, F16)
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)
    FATTN_VEC_CASE(512, F8_E4M3, F8_E4M3)

    FATTN_VEC_CASES_ALL_D(Q8_KV, Q8_KV)
    FATTN_VEC_CASE(512, Q8_KV, Q8_KV)

    FATTN_VEC_CASES_EXT_D(MXFP4,    MXFP4)
    FATTN_VEC_CASES_EXT_D(MXFP4,    F16)
    FATTN_VEC_CASES_EXT_D(F16,      MXFP4)
    FATTN_VEC_CASES_EXT_D(MXFP4,    TURBO3_0)
    FATTN_VEC_CASES_EXT_D(TURBO3_0, MXFP4)
    FATTN_VEC_CASES_EXT_D(MXFP4,    TURBO4_0)
    FATTN_VEC_CASES_EXT_D(TURBO4_0, MXFP4)
    FATTN_VEC_CASES_EXT_D(TURBO3_0, TURBO3_0)
    FATTN_VEC_CASES_EXT_D(TURBO3_0, TURBO4_0)
    FATTN_VEC_CASES_EXT_D(TURBO3_0, F16)
    FATTN_VEC_CASES_EXT_D(F16,      TURBO3_0)
    FATTN_VEC_CASES_EXT_D(TURBO4_0, TURBO3_0)
    FATTN_VEC_CASES_EXT_D(TURBO4_0, TURBO4_0)
    FATTN_VEC_CASES_EXT_D(TURBO4_0, F16)
    FATTN_VEC_CASES_EXT_D(F16,      TURBO4_0)

    return nullptr;
}

#if defined(GGML_CUDA_VOLTA_FP8) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Two queries share the decoded K and V. Each original 32-key warp still owns one softmax sum.
template<int D>
static __global__ void volta_gqa_decode(
        const char * Q_ptr,
        const char * K_ptr,
        const char * V_ptr,
        const char * mask_ptr,
        const char * sinks_ptr,
        const int  * KV_max_ptr,
        const int  * KV_rows_ptr,
        float      * dst_ptr,
        float2     * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int64_t nb32, const int64_t nb33) {
    constexpr int span = D == 256 ? 64 : 32;
    constexpr int sections = span/32;
    const int t = threadIdx.y*32 + threadIdx.x;
    const int lane = threadIdx.x;
    const int head = blockIdx.z*2;
    const int kv = head/(ne02/ne12);
    const int start = blockIdx.y*span;
    const int seg = t/(D/4);
    const int x = (t%(D/4))*4;
    __shared__ int rows[span];
    __shared__ float scores[2][span];
    __shared__ float hi[2][sections], sums[2][sections];
    __shared__ float partial[2][D];
    if (start >= KV_rows_ptr[1]) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int part = (head+j)*gridDim.y + blockIdx.y;
            if (t == 0) {
                dst_meta_ptr[part] = make_float2(-FLT_MAX/2.f, 0.f);
            }
            for (int c = t; c < D; c += 128) {
                dst_ptr[part*D+c] = 0.f;
            }
        }
        return;
    }
    if (t < span) {
        rows[t] = fattn_block_row(KV_rows_ptr, start+t);
    }
    __syncthreads();
#pragma unroll 2
    for (int pos = threadIdx.y; pos < span; pos += 4) {
        float dot[2] = {};
        const char * key = K_ptr + kv*nb12 + int64_t(rows[pos])*nb11;
#pragma unroll
        for (int c = 0; c < D; c += 128) {
            uint32_t bits;
            ggml_cuda_memcpy_1<4>(&bits, key + c + lane*4);
            half2 f[2];
            volta_unpack_e4m3x4(bits, f[0], f[1]);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float * q = reinterpret_cast<const float *>(Q_ptr + (head+j)*nb02) + c + lane*4;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float2 k = __half22float2(f[i]);
                    dot[j] += k.x*(q[i*2]*scale);
                    dot[j] += k.y*(q[i*2+1]*scale);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float val = warp_reduce_sum<32>(dot[j]);
            if (lane == 0) {
                val += fattn_mask_value(reinterpret_cast<const half *>(mask_ptr), nb31 < 0 ? nb31 : nb31/2, 0, start+pos);
                scores[j][pos] = val;
            }
        }
    }
    __syncthreads();
    if (t < 2*span) {
        const int j = t/span;
        const int pos = t%span;
        const float val = scores[j][pos];
        const float mx = warp_reduce_max<32>(fmaxf(-FLT_MAX/2.f, val + FATTN_KQ_MAX_OFFSET));
        const float prob = expf(val-mx);
        scores[j][pos] = prob;
        if (lane == 0) {
            hi[j][pos/32] = mx;
        }
    }
    __syncthreads();
    // The original vector kernel rescales each lane before the sum reduction.
    if (t < 2*span) {
        const int j = t/span;
        const int pos = t%span;
        const float mx = sections == 1 ? hi[j][0] : fmaxf(hi[j][0], hi[j][1]);
        const float den = warp_reduce_sum<32>(scores[j][pos]*expf(hi[j][pos/32]-mx));
        if (lane == 0) {
            sums[j][pos/32] = den;
        }
    }
    __syncthreads();
    float result[2][4] = {};
#pragma unroll 4
    for (int i = 0; i < 32; ++i) {
        const int pos = seg*32+i;
        const char * value = V_ptr + kv*nb22 + int64_t(rows[pos])*nb21 + x;
        uint32_t bits;
        ggml_cuda_memcpy_1<4>(&bits, value);
        half2 f[2];
        volta_unpack_e4m3x4(bits, f[0], f[1]);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 v = __half22float2(f[p]);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                result[j][2*p] += v.x*scores[j][pos];
                result[j][2*p+1] += v.y*scores[j][pos];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int part = (head+j)*gridDim.y + blockIdx.y;
        const float mx = sections == 1 ? hi[j][0] : fmaxf(hi[j][0], hi[j][1]);
        const float factor = expf(hi[j][seg]-mx);
        if (t == 0) {
            float den = sums[j][0];
            if constexpr (sections == 2) {
                den += sums[j][1];
            }
            dst_meta_ptr[part] = make_float2(mx, den);
        }
        if constexpr (sections == 2) {
            if (seg == 0) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    partial[j][x+c] = __fmul_rn(result[j][c], factor);
                }
            }
            __syncthreads();
        }
        if (seg == sections-1) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float prev = sections == 1 ? 0.f : partial[j][x+c];
                dst_ptr[part*D+x+c] = prev + __fmul_rn(result[j][c], factor);
            }
        }
    }
    GGML_UNUSED_VARS(sinks_ptr, KV_max_ptr, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne01, ne03,
        nb01, nb03, ne10, ne11, ne13, nb13, nb23, ne31, ne32, ne33, nb32, nb33);
}
#endif

template<int D, ggml_type type>
static void volta_rows_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int threads = D == 256 ? 64 : 32;
    constexpr bool f16 = type == GGML_TYPE_F16;
#if defined(GGML_CUDA_VOLTA_FP8) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (type == GGML_TYPE_F8_E4M3) {
        const auto * q = dst->src[0];
        const auto * k = dst->src[1];
        const auto * mask = dst->src[3];
        const int64_t width = dst->src[5]->ne[0];
        if (dst->src[9] && mask && !dst->src[4] && mask->ne[2] == 1 && q->ne[1] == 1 && q->ne[3] == 1 &&
                q->ne[2] == 16 && k->ne[2] == (D == 256 ? 8 : 2) && width > threads && width % threads == 0 &&
                ggml_get_op_params_f32(dst, 1) == 0.0f && ggml_get_op_params_f32(dst, 2) == 0.0f) {
            // Both grids must have one partition per tile to preserve the original reduction order.
            int orig_blocks, pair_blocks;
            auto orig = flash_attn_ext_vec<D, 1, 1, type, type, false, threads, true>;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&orig_blocks, orig, threads, 0));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&pair_blocks, volta_gqa_decode<D>, 128, 0));
            const int sms = ggml_cuda_info().devices[ctx.device].nsm;
            if (width/threads*16 <= orig_blocks*sms && width/threads*8 <= pair_blocks*sms) {
                launch_fattn<D,1,2>(ctx, dst, volta_gqa_decode<D>, 4, 0, threads, false, false, false, false,
                    WARP_SIZE, 0, false, false, dst->src[9]);
                return;
            }
        }
    }
#endif
    auto kernel = flash_attn_ext_vec<D, 1, 1, type, type, false, threads, true>;
    launch_fattn<D, 1, 1>(ctx, dst, kernel, threads/WARP_SIZE, 0, threads, f16, f16, false, false,
        WARP_SIZE, 0, false, false, dst->src[9]);
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    // Keep both address modes in the same vector kernel for bit-exact reductions.
    if (dst->src[5] && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA && K->type == V->type) {
        if (K->type == GGML_TYPE_F16) {
            if (Q->ne[0] == 256) { return volta_rows_vec<256, GGML_TYPE_F16>(ctx, dst); }
            if (Q->ne[0] == 512) { return volta_rows_vec<512, GGML_TYPE_F16>(ctx, dst); }
        }
#if defined(GGML_CUDA_VOLTA_FP8) && GGML_CUDA_FA_F8_E4M3_F8_E4M3
        if (K->type == GGML_TYPE_F8_E4M3) {
            if (Q->ne[0] == 256) { return volta_rows_vec<256, GGML_TYPE_F8_E4M3>(ctx, dst); }
            if (Q->ne[0] == 512) { return volta_rows_vec<512, GGML_TYPE_F8_E4M3>(ctx, dst); }
        }
#endif
    }
    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_KV:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const auto is_packed_vec_type = [](ggml_type type) {
        return type == GGML_TYPE_TURBO3_0 || type == GGML_TYPE_TURBO4_0 || type == GGML_TYPE_MXFP4;
    };
    const bool packed_kv = is_packed_vec_type(K->type) || is_packed_vec_type(V->type);
    const bool packed_or_f16_k = is_packed_vec_type(K->type) || K->type == GGML_TYPE_F16;
    const bool packed_or_f16_v = is_packed_vec_type(V->type) || V->type == GGML_TYPE_F16;
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies && !packed_kv && K->type != GGML_TYPE_Q8_KV) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    if (packed_kv) {
        if (kv_rows || !packed_or_f16_k || !packed_or_f16_v ||
            (Q->ne[0] != 128 && Q->ne[0] != 256 && Q->ne[0] != 512) || K->ne[1] % FATTN_KQ_STRIDE != 0) {
            return BEST_FATTN_KERNEL_NONE;
        }
        return BEST_FATTN_KERNEL_VEC;
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // MMA and vector kernels read K/V through kv_rows
    if (kv_rows) {
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        static const bool volta_f16_rows = [] {
            const char * value = getenv("GGML_CUDA_VOLTA_F16_VEC_ROWS");
            return value && std::atoi(value) != 0;
        }();
        const bool vec_rows = GGML_CUDA_CC_IS_NVIDIA(cc) && volta_mma_available(cc) && mask &&
            n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 ||
             (volta_f16_rows && cc == GGML_CUDA_CC_VOLTA && (Q->ne[0] == 256 || Q->ne[0] == 512))) &&
            K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        for (const ggml_tensor * tensor : {K, V}) {
            if (tensor->type == GGML_TYPE_F16) continue;
            const bool convertible = ggml_is_contiguously_allocated(tensor) ?
                ggml_get_to_fp16_cuda(tensor->type) != nullptr : ggml_get_to_fp16_nc_cuda(tensor->type) != nullptr;
            if (!convertible) return BEST_FATTN_KERNEL_NONE;
        }
        return GGML_CUDA_CC_IS_NVIDIA(cc) && volta_mma_available(cc) && mask && Q->ne[0] != 40 && Q->ne[0] != 72 ?
            BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    if (K->type == GGML_TYPE_Q8_KV && V->type == GGML_TYPE_Q8_KV) {
        if (ggml_cuda_flash_attn_ext_mma_f16_should_use_sparse(device, dst)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        static const char * disable_q8_kv_tile_env = getenv("GGML_CUDA_DISABLE_Q8_KV_TILE");
        static const bool disable_q8_kv_tile = disable_q8_kv_tile_env != nullptr && std::atoi(disable_q8_kv_tile_env) != 0;
        if (!disable_q8_kv_tile && cc == GGML_CUDA_CC_VOLTA && Q->ne[1] > 1 && (K->ne[0] == 256 || K->ne[0] == 512)) {
            return BEST_FATTN_KERNEL_TILE;
        }
        return BEST_FATTN_KERNEL_VEC;
    }

    static const bool high_precision = [] {
        const char * value = getenv("GGML_CUDA_HIGH_PRECISION");
        return value && std::atoi(value) != 0;
    }();
    if (high_precision && !kv_rows && logit_softcap == 0.0f &&
            K->ne[1] % FATTN_KQ_STRIDE == 0 && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
        return BEST_FATTN_KERNEL_VEC;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);
    int gqa_ratio_eff = 1;
    while (max_bias == 0.0f && (!mask || mask->ne[2] == 1) && gqa_ratio % (2*gqa_ratio_eff) == 0 && gqa_ratio_eff < ncols2_max) {
        gqa_ratio_eff *= 2;
    }

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (ggml_cuda_flash_attn_ext_mma_f16_should_use_sparse(device, dst)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (cc == GGML_CUDA_CC_VOLTA && Q->ne[1] == 1 && (Q->ne[0] == 256 || Q->ne[0] == 512) &&
                K->type == GGML_TYPE_F8_E4M3 && V->type == K->type && K->ne[1] % FATTN_KQ_STRIDE == 0 &&
                logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        static const char * disable_volta_d512_q8_vec_env = getenv("GGML_CUDA_DISABLE_VOLTA_FATTN_D512_Q8_VEC");
        static const bool disable_volta_d512_q8_vec =
            disable_volta_d512_q8_vec_env != nullptr && std::atoi(disable_volta_d512_q8_vec_env) != 0;
        if (!disable_volta_d512_q8_vec && cc == GGML_CUDA_CC_VOLTA && Q->ne[0] == 512 && Q->ne[1] == 1 &&
                gqa_ratio == 8 && K->ne[1] >= FATTN_KQ_STRIDE && logit_softcap == 0.0f &&
                K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (can_use_vector_kernel && Q->ne[1] * gqa_ratio_eff <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * gqa_ratio_eff <= 16) {
            return BEST_FATTN_KERNEL_TILE; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * gqa_ratio_eff > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * gqa_ratio_eff > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * gqa_ratio_eff > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * gqa_ratio_eff > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * gqa_ratio_eff > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return BEST_FATTN_KERNEL_TILE;
}

bool ggml_cuda_fattn_can_pack_fp8(const ggml_tensor * dst) {
#ifdef GGML_CUDA_VOLTA_FP8
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * rows = dst->src[5];
    return k->type == GGML_TYPE_F8_E4M3 && v->type == k->type && ggml_are_same_shape(k, v) &&
        k->ne[3] == 1 && rows->ne[1] == dst->src[0]->ne[3] && ggml_nelements(rows) <= k->ne[1] &&
        k->ne[0] % 4 == 0 && k->nb[2] == size_t(k->ne[0]) && k->nb[1] == k->ne[2]*k->nb[2] &&
        v->nb[2] == k->nb[2] && v->nb[1] == k->nb[1];
#else
    GGML_UNUSED(dst);
    return false;
#endif
}

#ifdef GGML_CUDA_VOLTA_FP8
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Gather and convert directly into the layout consumed by the Volta prefill tiles.
template<int D, bool paged, bool fp8>
static __global__ void volta_pack_fa(const uint8_t * k, const uint8_t * v, const int32_t * rows,
        half * out_k, half * out_v, int height) {
    constexpr int heads = D == 512 ? 2 : 8;
    const int token = blockIdx.x;
    const int row = paged ? fattn_block_row(rows, token) : rows[token];
    const bool value = blockIdx.y != 0;
    const uint8_t * src = value ? v : k;
#pragma unroll
    for (int i = 0; i < heads*D/(128*8); ++i) {
        const int pos = (i*128 + threadIdx.x)*8;
        const int head = pos/D;
        const int col = pos%D;
        alignas(16) half2 frag[4];
        const int64_t offset = int64_t(row)*heads*D + pos;
        const bool valid = row >= 0 && row < height;
        if constexpr (fp8) {
            uint2 bits = {};
            if (valid) { ggml_cuda_memcpy_1<8, 1>(&bits, src + offset); }
            volta_unpack_e4m3x4(bits.x, frag[0], frag[1]);
            volta_unpack_e4m3x4(bits.y, frag[2], frag[3]);
        } else {
            const uint4 bits = valid ? fattn_load_8<false>((const char *) src, offset/2) : uint4{};
            ggml_cuda_memcpy_1<16>(frag, &bits);
        }
        half * dst = (value ? out_v : out_k) + head*gridDim.x*D;
        if constexpr (D == 512) {
            // K holds one row per lane. V pairs four columns from rows four tokens apart.
            const int base = (token/8)*8*D + col*8;
            if (value) {
                const int off = base + (token%4)*8 + (token%8)/4*4;
                ggml_cuda_memcpy_1<8>(dst + off, frag);
                ggml_cuda_memcpy_1<8>(dst + off + 32, frag + 2);
            } else {
                ggml_cuda_memcpy_1<16>(dst + base + (token%8)*8, frag);
            }
        } else {
            ggml_cuda_memcpy_1<16>(dst + token*D + col, frag);
        }
    }
}

template<int D, bool paged = false, bool fp8 = true>
static bool volta_try_pack_fa(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * rows = dst->src[5];
    const auto * table = paged ? dst->src[9] : rows;
    constexpr int heads = D == 512 ? 2 : 8;
    constexpr size_t element_size = fp8 ? 1 : sizeof(half);
    const int64_t nk = rows->ne[0];
    if (q->ne[1] < 128 || q->ne[1] > 65535*4 || q->ne[2] != 16 || q->type != GGML_TYPE_F32 ||
        q->nb[0] != sizeof(float) || q->nb[1]%8 || q->nb[2]%8 || uintptr_t(q->data)%8 || k->ne[0] != D || k->ne[2] != heads ||
        v->nb[0] != element_size || k->nb[0] != element_size || k->ne[1] > INT_MAX || (!paged && k->data == v->data) ||
        (!fp8 && ((uintptr_t(k->data) | uintptr_t(v->data))%16)) ||
        k->nb[2] != D*element_size || v->nb[2] != D*element_size ||
        k->nb[1] != heads*D*element_size || v->nb[1] != heads*D*element_size ||
        nk <= 0 || nk > 16384 || nk%FATTN_KQ_STRIDE ||
        table->type != GGML_TYPE_I32 || !ggml_is_contiguous(table) || (!paged && ggml_nelements(rows) != nk) ||
        !m || m->ne[1] < q->ne[1] || m->ne[2] != 1 || m->nb[1]%16 || uintptr_t(m->data)%16 ||
        (m->type != GGML_TYPE_F16 && m->type != GGML_TYPE_I32) ||
        dst->src[4] || dst->src[6] || dst->src[7] || dst->src[8] || ggml_get_op_params_f32(dst, 1) != 0 ||
        ggml_get_op_params_f32(dst, 2) != 0 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    const size_t elements = size_t(nk)*heads*D;
    ggml_cuda_pool_alloc<half> kv(ctx.pool(), 2*elements);
    ggml_tensor packed_k = *k;
    packed_k.type = GGML_TYPE_F16;
    packed_k.ne[1] = nk;
    packed_k.nb[0] = sizeof(half);
    packed_k.nb[1] = D*sizeof(half);
    packed_k.nb[2] = nk*packed_k.nb[1];
    packed_k.nb[3] = heads*packed_k.nb[2];
    packed_k.view_src = nullptr;
    packed_k.view_offs = 0;
    packed_k.data = kv.get();
    ggml_tensor packed_v = packed_k;
    packed_v.data = kv.get() + elements;
    ggml_tensor packed = *dst;
    packed.src[1] = &packed_k;
    packed.src[2] = &packed_v;
    packed.src[5] = packed.src[9] = nullptr;
    volta_pack_fa<D, paged, fp8><<<dim3(nk, 2), 128, 0, ctx.stream()>>>((const uint8_t *) k->data,
        (const uint8_t *) v->data, (const int32_t *) table->data, kv.get(), kv.get() + elements, int(k->ne[1]));
    CUDA_CHECK(cudaGetLastError());
    if constexpr (D == 512) {
        volta_fa_launch<512, 8, 256, 64, true, true>(ctx, &packed);
    } else {
        volta_fa_launch<256, 2, 256, 128, false, true>(ctx, &packed);
    }
    return true;
}
#endif

// Gather K and V in mask order. Each slice then uses a contiguous range of FP16 rows.
static __global__ void volta_pack_fp8_kv(const uint8_t * k, const uint8_t * v, const int32_t * rows,
        half * out_k, half * out_v, int64_t width, int64_t height) {
    const int64_t row = rows[blockIdx.x];
    const uint8_t * src = blockIdx.y == 0 ? k : v;
    half * dst = (blockIdx.y == 0 ? out_k : out_v) + blockIdx.x*width;
    for (int64_t col = 4*threadIdx.x; col < width; col += 4*blockDim.x) {
        uint32_t packed = 0;
        if (row >= 0 && row < height) {
            ggml_cuda_memcpy_1<4, 1>(&packed, src + row*width + col);
        }
        alignas(8) half2 values[2];
        volta_unpack_e4m3x4(packed, values[0], values[1]);
        ggml_cuda_memcpy_1<8>(dst + col, values);
    }
}
#endif

void ggml_cuda_fattn_pack_fp8(const ggml_tensor * dst, half * k, half * v, cudaStream_t stream) {
#ifdef GGML_CUDA_VOLTA_FP8
    const ggml_tensor * src = dst->src[1];
    const ggml_tensor * rows = dst->src[5];
    const dim3 grid(ggml_nelements(rows), k == v ? 1 : 2);
    volta_pack_fp8_kv<<<grid, 128, 0, stream>>>((const uint8_t *) src->data, (const uint8_t *) dst->src[2]->data,
        (const int32_t *) rows->data, k, v, src->ne[0]*src->ne[2], src->ne[1]);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(dst, k, v, stream);
    GGML_ABORT("Volta FP8 kernels unavailable");
#endif
}

static bool volta_fp8_prefill(int device, const ggml_tensor * dst) {
    const auto * q = dst->src[0];
    return ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_VOLTA && dst->src[5] &&
        q->ne[3] == 1 && (q->ne[0] == 256 || q->ne[0] == 512) && ggml_cuda_fattn_can_pack_fp8(dst);
}

static void volta_fp8_prefill_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_CUDA_VOLTA_FP8) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (dst->src[1]->ne[0] == 512 ? volta_try_pack_fa<512>(ctx, dst) : volta_try_pack_fa<256>(ctx, dst)) {
        return;
    }
#endif
    // Allocate for the active rows at execution time. Graph reservation uses the full context.
    ggml_tensor k = *dst->src[1];
    k.type = GGML_TYPE_F16;
    k.ne[1] = dst->src[5]->ne[0];
    k.nb[0] = sizeof(half);
    k.nb[2] = k.ne[0]*k.nb[0];
    k.nb[1] = k.ne[2]*k.nb[2];
    k.nb[3] = k.ne[1]*k.nb[1];
    k.view_src = nullptr;
    k.view_offs = 0;
    const bool shared = dst->src[1]->data == dst->src[2]->data;
    const size_t elements = ggml_nelements(&k);
    ggml_cuda_pool_alloc<half> kv(ctx.pool(), elements*(shared ? 1 : 2));
    k.data = kv.get();
    ggml_tensor v = k;
    v.data = kv.get() + (shared ? 0 : elements);

    ggml_tensor packed = *dst;
    packed.src[1] = &k;
    packed.src[2] = &v;
    packed.src[5] = nullptr;
    ggml_cuda_fattn_pack_fp8(dst, (half *) k.data, (half *) v.data, ctx.stream());
    ggml_cuda_flash_attn_ext_mma_f16(ctx, &packed);
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);
    if (dst->src[8]) return ggml_nbytes(dst);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    if (kernel == BEST_FATTN_KERNEL_MMA_F16 && volta_fp8_prefill(device, dst)) {
        return ggml_nbytes(dst);
    }

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = K->type != GGML_TYPE_Q8_KV;
            need_f16_V = V->type != GGML_TYPE_Q8_KV;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

template<int D>
static void ggml_cuda_flash_attn_ordered(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int threads = 128;
    auto kernel = flash_attn_ext_vec<D, 1, 1, GGML_TYPE_F16, GGML_TYPE_F16, false, threads>;
    launch_fattn<D, 1, 1>(ctx, dst, kernel, threads/WARP_SIZE, 0, threads, true, true, false, false, WARP_SIZE, 1);
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    static const bool ordered = [] {
        const char * value = getenv("GGML_CUDA_HIGH_PRECISION");
        return value && std::atoi(value) >= 2;
    }();
    if (ordered && !dst->src[5] && !dst->src[8] && dst->src[1]->type == GGML_TYPE_F16 &&
            dst->src[2]->type == GGML_TYPE_F16 && dst->src[1]->ne[1] % 128 == 0 &&
            ggml_get_op_params_f32(dst, 2) == 0.0f) {
        if (dst->src[0]->ne[0] == 256) { ggml_cuda_flash_attn_ordered<256>(ctx, dst); return; }
        if (dst->src[0]->ne[0] == 512) { ggml_cuda_flash_attn_ordered<512>(ctx, dst); return; }
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (dst->src[8]) { ggml_cuda_flash_attn_v_from_k(ctx, dst); return; }
#endif
    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst);
    switch (kernel) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (dst->src[9] && dst->src[5] && !dst->src[8] && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA) {
                const auto * q = dst->src[0], * k = dst->src[1];
                if (q->ne[1] >= 128 && q->ne[1] <= 65535*4 && q->ne[2] == 16 && q->ne[3] == 1 &&
                        k->type == dst->src[2]->type && ggml_get_op_params_f32(dst, 1) == 0 && ggml_get_op_params_f32(dst, 2) == 0 &&
                        !dst->src[4] && !dst->src[6] && !dst->src[7] && ggml_are_same_shape(k, dst->src[2])) {
                    if (k->type == GGML_TYPE_F16) {
                        if (k->ne[0] == 256 && k->ne[2] == 8) { return volta_fa_launch<256, 2, 256, 128, false, false, true>(ctx, dst); }
                        if (k->ne[0] == 512 && k->ne[2] == 2) {
#ifdef GGML_CUDA_VOLTA_FP8
                            static const bool pack_paged = [] {
                                const char * value = std::getenv("GGML_CUDA_VOLTA_PAGED_F16_PACK");
                                return value && std::atoi(value) != 0;
                            }();
                            if (pack_paged && volta_try_pack_fa<512, true, false>(ctx, dst)) { return; }
#endif
                            return volta_fa_launch<512, 8, 256, 64, true, false, true>(ctx, dst);
                        }
                    }
#ifdef GGML_CUDA_VOLTA_FP8
                    if (k->type == GGML_TYPE_F8_E4M3) {
                        static const bool pack_paged = [] {
                            const char * value = std::getenv("GGML_CUDA_VOLTA_PAGED_FP8_PACK");
                            return value && std::atoi(value) != 0;
                        }();
                        if (k->ne[0] == 256 && k->ne[2] == 8) {
                            if (pack_paged && q->ne[1] >= 1024 && dst->src[5]->ne[0] <= 4096 && volta_try_pack_fa<256, true>(ctx, dst)) { return; }
                            return volta_fa_launch<256, 2, 256, 128, false, false, true, true>(ctx, dst);
                        }
                        if (k->ne[0] == 512 && k->ne[2] == 2) {
                            if (pack_paged && volta_try_pack_fa<512, true>(ctx, dst)) { return; }
                            return volta_fa_launch<512, 8, 256, 64, true, false, true, true>(ctx, dst);
                        }
                    }
#endif
                }
            }
#endif
            if (volta_fp8_prefill(ctx.device, dst)) {
                volta_fp8_prefill_launch(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            }
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    if (ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }
    if (dst->src[8]) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        return false;
#else
        return dst->src[0]->type == GGML_TYPE_F32 && dst->src[0]->nb[0] == sizeof(float) &&
            dst->src[1]->type == GGML_TYPE_FP4_KV && dst->src[2]->type == GGML_TYPE_FP4_KV &&
            dst->src[1]->ne[0] == 512 && dst->ne[0] == 512 && dst->src[2]->ne[0] < 512 &&
            dst->src[1]->ne[3] == dst->src[0]->ne[3] && dst->src[2]->ne[3] == dst->src[0]->ne[3] &&
            dst->src[8]->type == GGML_TYPE_F32 && ggml_is_contiguous(dst->src[8]) && ggml_nelements(dst->src[8]) == 512;
#endif
    }
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
