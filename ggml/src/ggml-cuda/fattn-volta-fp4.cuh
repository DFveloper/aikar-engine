#pragma once

#include <algorithm>

#include "volta-fp4/native.cuh"
#include <mma.h>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace volta_fp4 {

struct attention_layout {
    int64_t nq, nh, nk, dv, dk, gqa, mask_heads, mask_streams, k_batches, v_batches;
    size_t nbq[4], nbk[4], nbv[4], nbm[4];
    ggml_type tk, tv, tm;
    int chunks;
    float scale, max_bias, softcap;
};

static __device__ __forceinline__ uint4 kv_pack8(const char * row, int index, ggml_type type) {
    uint4 result;
    half * values = reinterpret_cast<half *>(&result);
    if (type == GGML_TYPE_F16) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) values[j] = reinterpret_cast<const half *>(row)[index + j];
    } else if (type == GGML_TYPE_MXFP4) {
        const auto & block = reinterpret_cast<const block_mxfp4 *>(row)[index/32];
        #pragma unroll
        for (int j = 0; j < 8; ++j) values[j] = __float2half_rn(decode_mx((block.qs[index%16 + j] >> (4*((index%32)/16))) & 15, block.e));
    } else {
        const auto & block = reinterpret_cast<const block_nvfp4 *>(row)[index/64];
        const int sub = (index%64)/16;
        const float scale = 2.0f*ggml_cuda_ue4m3_to_fp32(block.d[sub]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) values[j] = __float2half_rn(scale*e2m1((block.qs[sub*8 + j] >> (4*((index%16)/8))) & 15));
    }
    return result;
}

// Keep KQ, online softmax, and PV inside each CTA. Small query batches split the KV range.
template<int DK = 0, int DV = 0>
static __global__ void attention(const char * q, const char * k, const char * v, const char * mask,
        const float * sinks, float * dst, attention_layout p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    using namespace nvcuda;
    const int dk = DK ? DK : p.dk, dv = DV ? DV : p.dv;
    __shared__ __align__(32) half a[16*24], b[16*24], prob[16*24];
    __shared__ __align__(32) float scores[16*20], output[16*((DV ? DV : 512) + 4)];
    __shared__ float maxima[16], sums[16], alpha[16];
    const int lane = threadIdx.x;
    const int64_t kv_head = blockIdx.y;
    const int64_t batch = blockIdx.z;
    const int64_t tiles = (p.nq*p.gqa + 15)/16;
    const int split = blockIdx.x/tiles;
    const int64_t row0 = int64_t(blockIdx.x%tiles)*16;
    const int64_t rows = p.nq*p.gqa;
    q += batch*p.nbq[3];
    k += (batch%p.k_batches)*p.nbk[3] + kv_head*p.nbk[2];
    v += (batch%p.v_batches)*p.nbv[3] + kv_head*p.nbv[2];
    if (lane < 16) { maxima[lane] = -INFINITY; sums[lane] = 0; }
    for (int i = lane; i < 16*dv; i += 32) output[i + i/dv*4] = 0;
    __syncwarp();
    size_t query_offset[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int64_t row = row0 + lane/16 + 2*j;
        query_offset[j] = (row/p.gqa)*p.nbq[1] + (kv_head*p.gqa + row%p.gqa)*p.nbq[2];
    }
    const int64_t query_row = row0 + lane;
    const int64_t query_head = kv_head*p.gqa + query_row%p.gqa;
    const char * m = mask ? mask + (batch%p.mask_streams)*p.nbm[3] + (query_head%p.mask_heads)*p.nbm[2] + (query_row/p.gqa)*p.nbm[1] : nullptr;
    const unsigned h2 = 1u << unsigned(floorf(log2f(float(p.nh))));
    const float slope = p.max_bias == 0 ? 1.0f : query_head < h2 ? exp2f(-p.max_bias*(query_head + 1)/h2) : exp2f(-p.max_bias*(2*(query_head - h2) + 1)/(2*h2));
    const int64_t chunk = ((p.nk + 15)/16 + p.chunks - 1)/p.chunks*16;
    const int64_t end = min(p.nk, (split + 1)*chunk);
    for (int64_t token0 = split*chunk; token0 < end; token0 += 16) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> score;
        wmma::fill_fragment(score, 0.0f);
        for (int d0 = 0; d0 < dk; d0 += 16) {
            #pragma unroll
            for (int i = lane; i < 256; i += 32) {
                const int r = i/16, d = i%16;
                const int64_t row = row0 + r;
                a[i + i/16*8] = row < rows ? __float2half_rn(*reinterpret_cast<const float *>(q + query_offset[i/32] + (d0 + d)*sizeof(float))) : __float2half_rn(0);

            }
            *reinterpret_cast<uint4 *>(b + (lane/2)*24 + (lane%2)*8) = token0 + lane/2 < p.nk ?
                kv_pack8(k + (token0 + lane/2)*p.nbk[1], d0 + (lane%2)*8, p.tk) : make_uint4(0, 0, 0, 0);
            __syncwarp();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
            wmma::load_matrix_sync(qa, a, 24);
            wmma::load_matrix_sync(kb, b, 24);
            wmma::mma_sync(score, qa, kb, score);
            __syncwarp();
        }
        wmma::store_matrix_sync(scores, score, 20, wmma::mem_row_major);
        __syncwarp();
        if (lane < 16) {
            const int64_t row = row0 + lane;
            float maximum = maxima[lane];
            for (int t = 0; t < 16; ++t) {
                const int64_t token = token0 + t;
                float x = scores[lane*20 + t]*p.scale;
                if (p.softcap != 0) x = p.softcap*tanhf(x/p.softcap);
                if (row >= rows || token >= p.nk) x = -INFINITY;
                else if (m) {
                    x += p.tm == GGML_TYPE_I32 ? (((reinterpret_cast<const uint32_t *>(m)[token/32] >> (token%32)) & 1) ? -INFINITY : 0) : slope*__half2float(*reinterpret_cast<const half *>(m + token*p.nbm[0]));
                }
                scores[lane*20 + t] = x;
                maximum = fmaxf(maximum, x);
            }
            const float rescale = maximum == -INFINITY ? 0 : expf(maxima[lane] - maximum);
            float sum = sums[lane]*rescale;
            for (int t = 0; t < 16; ++t) {
                const float x = scores[lane*20 + t];
                const float weight = x == -INFINITY ? 0 : expf(x - maximum);
                prob[lane*24 + t] = __float2half_rn(weight);
                sum += weight;
            }
            maxima[lane] = maximum; sums[lane] = sum; alpha[lane] = rescale;
        }
        __syncwarp();
        for (int i = lane; i < 16*dv; i += 32) output[i + i/dv*4] *= alpha[i/dv];
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
        wmma::load_matrix_sync(pa, prob, 24);
        for (int d0 = 0; d0 < dv; d0 += 16) {
            *reinterpret_cast<uint4 *>(b + (lane/2)*24 + (lane%2)*8) = token0 + lane/2 < p.nk ?
                kv_pack8(v + (token0 + lane/2)*p.nbv[1], d0 + (lane%2)*8, p.tv) : make_uint4(0, 0, 0, 0);
            __syncwarp();
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> out;
            wmma::load_matrix_sync(vb, b, 24);
            wmma::load_matrix_sync(out, output + d0, dv + 4, wmma::mem_row_major);
            wmma::mma_sync(out, pa, vb, out);
            wmma::store_matrix_sync(output + d0, out, dv + 4, wmma::mem_row_major);
            __syncwarp();
        }
    }
    if (sinks && split == 0 && lane < 16 && row0 + lane < rows) {
        const int64_t head = kv_head*p.gqa + (row0 + lane)%p.gqa;
        const float maximum = fmaxf(maxima[lane], sinks[head]);
        alpha[lane] = maximum == -INFINITY ? 0 : expf(maxima[lane] - maximum);
        sums[lane] = sums[lane]*alpha[lane] + (sinks[head] == -INFINITY ? 0 : expf(sinks[head] - maximum));
        maxima[lane] = maximum;
    } else if (lane < 16) alpha[lane] = 1;
    __syncwarp();
    for (int i = lane; i < 16*dv; i += 32) {
        const int r = i/dv, d = i%dv;
        const int64_t row = row0 + r;
        if (row < rows) {
            const int64_t query = row/p.gqa, head = kv_head*p.gqa + row%p.gqa;
            const int64_t task = (batch*p.nq + query)*p.nh + head;
            if (p.chunks == 1) dst[task*dv + d] = sums[r] == 0 ? 0 : output[i + i/dv*4]*alpha[r]/sums[r];
            else {
                float * part = dst + (task*p.chunks + split)*(dv + 2);
                part[d] = output[i + i/dv*4]*alpha[r];
                if (d == 0) { part[dv] = maxima[r]; part[dv + 1] = sums[r]; }
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

template<int DV = 0>
static __global__ void attention_reduce(const float * partials, float * dst, int width, int chunks) {
    const int dv = DV ? DV : width;
    const int lane = threadIdx.x;
    const float * input = partials + int64_t(blockIdx.x)*chunks*(dv + 2);
    float maximum = -INFINITY, sum = 0, output[16] = {};
    for (int c = 0; c < chunks; ++c) {
        const float * part = input + c*(dv + 2);
        if (part[dv + 1] == 0) continue;
        const float next = fmaxf(maximum, part[dv]);
        const float alpha = expf(maximum - next), beta = expf(part[dv] - next);
        #pragma unroll
        for (int d = lane; d < dv; d += 32) output[d/32] = output[d/32]*alpha + part[d]*beta;
        sum = sum*alpha + part[dv + 1]*beta;
        maximum = next;
    }
    #pragma unroll
    for (int d = lane; d < dv; d += 32) dst[int64_t(blockIdx.x)*dv + d] = sum == 0 ? 0 : output[d/32]/sum;
}

static bool attention_supported(int device, const ggml_tensor * dst) {
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    const auto fp4 = [](ggml_type t) { return t == GGML_TYPE_MXFP4 || t == GGML_TYPE_NVFP4 || t == GGML_TYPE_FP4_KV; };
    return ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_VOLTA &&
        (fp4(k->type) || fp4(v->type)) && (fp4(k->type) || k->type == GGML_TYPE_F16) && (fp4(v->type) || v->type == GGML_TYPE_F16) &&
        !dst->src[5] && !dst->src[8] && !ggml_flash_attn_ext_has_bias(dst) &&
        q->type == GGML_TYPE_F32 && q->nb[0] == sizeof(float) && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
        q->ne[0] > 0 && q->ne[0] <= 512 && q->ne[0]%32 == 0 && v->ne[0] > 0 && v->ne[0] <= 512 && v->ne[0]%32 == 0 &&
        k->ne[0] == q->ne[0] && k->ne[1] == v->ne[1] && k->ne[1] > 0 && k->ne[2] == v->ne[2] && k->ne[2] > 0 &&
        q->ne[2] >= k->ne[2] && q->ne[2] <= 65535 && q->ne[2]%k->ne[2] == 0 &&
        q->ne[1] > 0 && q->ne[1] <= INT_MAX/(2*(q->ne[2]/k->ne[2])) && k->ne[2] <= 65535 && q->ne[3] <= 65535 && k->ne[3] > 0 && v->ne[3] > 0 && q->ne[3]%k->ne[3] == 0 && q->ne[3]%v->ne[3] == 0 &&
        (!mask || (mask->ne[2] > 0 && mask->ne[3] > 0 && (mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_I32))) &&
        (!dst->src[4] || (dst->src[4]->type == GGML_TYPE_F32 && ggml_is_contiguous(dst->src[4]) && ggml_nelements(dst->src[4]) == q->ne[2]));
}

static void launch_attention(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    attention_layout p = {};
    p.nq = q->ne[1]; p.nh = q->ne[2]; p.nk = k->ne[1]; p.dk = q->ne[0]; p.dv = v->ne[0]; p.gqa = q->ne[2]/k->ne[2];
    p.k_batches = k->ne[3]; p.v_batches = v->ne[3];
    p.tk = k->type; p.tv = v->type; p.tm = mask ? mask->type : GGML_TYPE_F16;
    p.mask_heads = mask ? mask->ne[2] : 1; p.mask_streams = mask ? mask->ne[3] : 1;
    for (int i = 0; i < 4; ++i) { p.nbq[i] = q->nb[i + i/16*8]; p.nbk[i] = k->nb[i + i/16*8]; p.nbv[i] = v->nb[i + i/16*8]; if (mask) p.nbm[i] = mask->nb[i + i/16*8]; }
    memcpy(&p.scale, dst->op_params, sizeof(float));
    memcpy(&p.max_bias, reinterpret_cast<const float *>(dst->op_params) + 1, sizeof(float));
    memcpy(&p.softcap, reinterpret_cast<const float *>(dst->op_params) + 2, sizeof(float));
    const int64_t tasks = p.nq*p.nh*q->ne[3];
    const int64_t ctas = ((p.nq*p.gqa + 15)/16)*k->ne[2]*q->ne[3];
    const int target = ggml_cuda_info().devices[ctx.device].nsm*2;
    p.chunks = int(std::min<int64_t>({32, std::max<int64_t>(1, (p.nk + 15)/16), std::max<int64_t>(1, (target + ctas - 1)/ctas)}));
    ggml_cuda_pool_alloc<float> partials(ctx.pool());
    if (p.chunks > 1) partials.alloc(tasks*p.chunks*(p.dv + 2));
    auto kernel = p.dk == 64 && p.dv == 64 ? attention<64, 64> :
        p.dk == 128 && p.dv == 128 ? attention<128, 128> :
        p.dk == 256 && p.dv == 256 ? attention<256, 256> :
        p.dk == 512 && p.dv == 512 ? attention<512, 512> : attention<>;
    kernel<<<dim3((p.nq*p.gqa + 15)/16*p.chunks, k->ne[2], q->ne[3]), 32, 0, ctx.stream()>>>(
        static_cast<const char *>(q->data), static_cast<const char *>(k->data), static_cast<const char *>(v->data), mask ? static_cast<const char *>(mask->data) : nullptr,
        dst->src[4] ? static_cast<const float *>(dst->src[4]->data) : nullptr, p.chunks > 1 ? partials.get() : static_cast<float *>(dst->data), p);
    if (p.chunks > 1) {
        auto reduce = p.dv == 64 ? attention_reduce<64> : p.dv == 128 ? attention_reduce<128> :
            p.dv == 256 ? attention_reduce<256> : p.dv == 512 ? attention_reduce<512> : attention_reduce<>;
        reduce<<<tasks, 32, 0, ctx.stream()>>>(partials.get(), static_cast<float *>(dst->data), p.dv, p.chunks);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace volta_fp4
#endif
