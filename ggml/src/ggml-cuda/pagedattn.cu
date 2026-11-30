// Adapted from llama.cpp PR #22569 (matiaslin).
#include "pagedattn.cuh"
#include "cpy-utils.cuh"
#include "ggml-paged-prope.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct paged_prope_codes {
    uint16_t bits[256] = {};

    constexpr paged_prope_codes() {
        for (int i = 0; i < 243; ++i) {
            int code = i;
            for (int j = 0; j < 5; ++j) {
                bits[i] |= (code%3) << (2*j);
                code /= 3;
            }
        }
    }
};

static __device__ const paged_prope_codes paged_prope_decode;

static __device__ __forceinline__ half paged_prope_predict(half value, float norm) {
    return __float2half_rn(__fmul_rn(__half2float(value), norm));
}

static __global__ void paged_write_prope(
        const float * k, const float * v, const float * norm, char * cache, const int * slots,
        int hk, int ns, int bs, size_t token_stride, size_t head_stride, size_t page_stride) {
    constexpr int dim = GGML_PAGED_PROPE_DIM, pairs = GGML_PAGED_PROPE_PAIRS;
    constexpr int half_dim = dim/2, nonrot_half = half_dim - pairs;
    const int h = blockIdx.x%hk, t = blockIdx.x/hk, i = threadIdx.x;
    k += blockIdx.x*dim;
    v += blockIdx.x*dim;
    for (int seq = 0; seq < ns; ++seq) {
        const int slot = slots[t*ns + seq];
        if (slot < 0) {
            continue;
        }
        auto * row = reinterpret_cast<half *>(cache + (slot/bs)*page_stride + h*head_stride + (slot%bs)*token_stride);
        row[i] = __float2half_rn(v[i]);
        if (i%half_dim < pairs) {
            row[dim + (i/half_dim)*pairs + i%half_dim] = __float2half_rn(k[i]);
        }
        if (i < GGML_PAGED_PROPE_BYTES) {
            unsigned code = 0;
            unsigned place = 1;
            for (int j = 0; j < 5 && 5*i + j < GGML_PAGED_PROPE_TRITS; ++j) {
                const int nonrot = 5*i + j;
                const int d = (nonrot/nonrot_half)*half_dim + pairs + nonrot%nonrot_half;
                const auto target = __half_as_ushort(__float2half_rn(k[d]));
                const auto base = __half_as_ushort(paged_prope_predict(__float2half_rn(v[d]), norm[d]));
                const int delta = int(target) - int(base);
                if (unsigned(delta + 1) > 2) {
                    // This row cannot be represented without losing FP16 bits.
                    asm("trap;");
                }
                code += unsigned(delta + 1)*place;
                place *= 3;
            }
            reinterpret_cast<uint8_t *>(row + dim + 2*pairs)[i] = code;
        }
    }
}

static __device__ __forceinline__ float paged_read_prope_k(const char * row, half value, float norm, int d) {
    constexpr int dim = GGML_PAGED_PROPE_DIM, pairs = GGML_PAGED_PROPE_PAIRS;
    constexpr int half_dim = dim/2;
    const auto * values = reinterpret_cast<const half *>(row);
    const int half_index = d%half_dim;
    if (half_index < pairs) {
        return __half2float(values[dim + (d/half_dim)*pairs + half_index]);
    }
    const int nonrot = d - (d/half_dim + 1)*pairs;
    const auto * codes = reinterpret_cast<const uint8_t *>(values + dim + 2*pairs);
    const int delta = int((paged_prope_decode.bits[codes[nonrot/5]] >> (2*(nonrot%5))) & 3) - 1;
    const auto prediction = __half_as_ushort(paged_prope_predict(value, norm));
    return __half2float(__ushort_as_half(prediction + delta));
}
#endif

static __device__ float paged_sum(float value, float * scratch) {
    const int lane = threadIdx.x%32, warp = threadIdx.x/32;
    for (int delta = 16; delta; delta /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, delta);
    }
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    value = threadIdx.x < blockDim.x/32 ? scratch[threadIdx.x] : 0.0f;
    if (warp == 0) {
        for (int delta = 16; delta; delta /= 2) {
            value += __shfl_down_sync(0xffffffffu, value, delta);
        }
        if (lane == 0) { scratch[0] = value; }
    }
    __syncthreads();
    const float result = scratch[0];
    __syncthreads();
    return result;
}


template<bool quantized>
static __global__ void paged_write(
        const float * k, const float * v, char * cache, const int * slots,
        int hk, int ns, int bs, size_t token_stride, size_t head_stride, size_t page_stride) {
    const int h = blockIdx.x%hk, t = blockIdx.x/hk;
    const int i = threadIdx.x, d = blockDim.x;
    extern __shared__ float scratch[];
    for (int kv = 0; kv < 2; ++kv) {
        const float value = (kv ? v : k)[(t*hk + h)*d + i];
        float scale = 0.0f;
        int8_t quant = 0;
        if constexpr (quantized) {
            float amax = fabsf(value);
            for (int delta = 16; delta; delta /= 2) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, delta));
            }
            if (i%32 == 0) { scratch[i/32] = amax; }
            __syncthreads();
            scale = __fdiv_rn(fmaxf(scratch[2*(i/64)], scratch[2*(i/64) + 1]), 127.0f);
            const float inv = scale ? __fdiv_rn(1.0f, scale) : 0.0f;
            quant = (int8_t) max(-127, min(127, (int) roundf(value*inv)));
        }
        for (int seq = 0; seq < ns; ++seq) {
            const int slot = slots[t*ns + seq];
            if (slot < 0) { continue; }
            char * row = cache + (slot/bs)*page_stride + (h + kv*hk)*head_stride + (slot%bs)*token_stride;
            if constexpr (quantized) {
                block_q8_kv * block = (block_q8_kv *) row + i/64;
                if (i%64 == 0) { block->d = __float2half(scale); }
                block->qs[i%64] = quant;
            } else {
                ((half *) row)[i] = __float2half(value);
            }
        }
        if constexpr (quantized) {
            __syncthreads();
        }
    }
}

template<ggml_type cache_type>
static __global__ void paged_write_q4(
        const float * k, const float * v, char * cache, const int * slots,
        int d, int hk, int ns, int bs, size_t token_stride, size_t head_stride, size_t page_stride) {
    const int h = blockIdx.x%hk, t = blockIdx.x/hk, block = threadIdx.x;
    if (block >= d/32) { return; }
    using block_type = typename std::conditional<cache_type == GGML_TYPE_Q4_0, block_q4_0, block_iq4_nl>::type;
    for (int kv = 0; kv < 2; ++kv) {
        const char * src = (const char *) ((kv ? v : k) + (t*hk + h)*d + block*32);
        block_type packed;
        if constexpr (cache_type == GGML_TYPE_Q4_0) {
            cpy_blck_f32_q4_0(src, (char *) &packed);
        } else {
            cpy_blck_f32_iq4_nl(src, (char *) &packed);
        }
        for (int seq = 0; seq < ns; ++seq) {
            const int slot = slots[t*ns + seq];
            if (slot < 0) { continue; }
            char * row = cache + (slot/bs)*page_stride + (h + kv*hk)*head_stride + (slot%bs)*token_stride;
            ((block_type *) row)[block] = packed;
        }
    }
}

template<ggml_type cache_type, bool warp_codebook = true>
static __device__ float paged_read(const char * row, int i, float iq4_value) {
    if constexpr (cache_type == GGML_TYPE_Q8_KV) {
        const block_q8_kv * block = (const block_q8_kv *) row + i/64;
        return __half2float(block->d)*block->qs[i%64];
    } else if constexpr (cache_type == GGML_TYPE_Q4_0) {
        const auto * block = (const block_q4_0 *) row + i/32;
        const int index = (block->qs[i%16] >> (i%32 < 16 ? 0 : 4)) & 15;
        return __half2float(block->d)*(index - 8);
    } else if constexpr (cache_type == GGML_TYPE_IQ4_NL) {
        const auto * block = (const block_iq4_nl *) row + i/32;
        const int index = (block->qs[i%16] >> (i%32 < 16 ? 0 : 4)) & 15;
        const float value = warp_codebook ? __shfl_sync(0xffffffffu, iq4_value, index) : kvalues_iq4nl[index];
        return __half2float(block->d)*value;
    } else {
        return __half2float(((const half *) row)[i]);
    }
}

static __global__ void paged_q8_swa_scores(
        const float * q, const char * cache, const int * table, const int * queries, float * scores,
        int nh, int hk, int np, int bs, int window, float scale,
        size_t token_stride, size_t head_stride, size_t page_stride) {
    const int h = blockIdx.y, lane = threadIdx.x%32;
    const int seq = queries[1], pos = queries[0];
    const int first = max(0, pos - window + 1);
    const int offset = (blockIdx.x*4 + threadIdx.x/32)*8;
    const int hkv = h/(nh/hk);
    float query[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        query[j] = q[h*256 + lane + 32*j];
    }
    for (int j = offset; j < min(offset + 8, window); ++j) {
        if (j > pos - first) { break; }
        const int token = first + j;
        const int in_page = token%bs;
        const int ix = 2*(seq*np + (token/bs)*((bs + 31)/32) + in_page/32);
        const int physical = table[ix];
        const uint32_t mask = (uint32_t) table[ix + 1];
        if (physical < 0 || !(mask & (1u << (in_page%32)))) { continue; }
        const auto * blocks = (const block_q8_kv *)(cache + physical*page_stride + hkv*head_stride + in_page*token_stride);
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const auto & block = blocks[k/2];
            const float dequant_scale = __half2float(block.d);
            dot += query[k]*(dequant_scale*block.qs[lane]);
            dot += query[k + 1]*(dequant_scale*block.qs[lane + 32]);
        }
        for (int delta = 16; delta; delta /= 2) { dot += __shfl_xor_sync(0xffffffffu, dot, delta); }
        if (lane == 0) { scores[h*window + j] = dot*scale; }
    }
}

template<ggml_type cache_type, bool split = false, int dimension = 0, int head_group = 1, bool staged = false, bool prope = false>
static __global__ void paged_decode(
        const float * __restrict__ q, const char * __restrict__ cache, const int * __restrict__ table, const int * __restrict__ queries,
        float * __restrict__ out, int runtime_d, int nh, int hk, int nt, int np, int bs, int window, float scale, int n_kv, bool causal,
        size_t token_stride, size_t head_stride, size_t page_stride, int nsplits = 1, const float * scores = nullptr,
        const float * prope_norm = nullptr) {
    const int d = dimension ? dimension : runtime_d;
    const int row_id = (blockIdx.x*(blockDim.x/32) + threadIdx.x/32)*head_group, lane = threadIdx.x%32;
    if (row_id >= nh*nt) { return; }
    const int h = row_id%nh, t = row_id/nh;
    const int hkv = h/(nh/hk), pos = queries[2*t], seq = queries[2*t + 1];
    const float iq4_value = cache_type == GGML_TYPE_IQ4_NL && head_group == 1 ? kvalues_iq4nl[lane%16] : 0.0f;
    float query[head_group][(dimension ? dimension : 1024)/32], acc[head_group][(dimension ? dimension : 1024)/32];
    #pragma unroll
    for (int head = 0; head < head_group; ++head) {
        #pragma unroll
        for (int j = 0; j < d/32; ++j) {
            query[head][j] = q[(row_id + head)*d + lane + 32*j]; acc[head][j] = 0.0f;
        }
    }
    float maxima[head_group], sums[head_group];
    #pragma unroll
    for (int head = 0; head < head_group; ++head) { maxima[head] = -INFINITY; sums[head] = 0.0f; }
    const int first = window ? max(0, pos - window + 1) : 0;
    const int span = causal && window ? min(window, n_kv) : n_kv;
    const int chunk = (span - 1)/nsplits + 1;
    const int begin = first + (split ? int(blockIdx.y)*chunk : 0);
    const int last = causal ? pos : n_kv - 1;
    const int end = split ? min(last, begin + chunk - 1) : last;
    for (int page_begin = begin; page_begin <= end;) {
        const int ix = 2*(seq*np + (page_begin/bs)*((bs + 31)/32) + (page_begin%bs)/32);
        const int physical = table[ix];
        const uint32_t mask = (uint32_t) table[ix + 1];
        const int offset_begin = page_begin%bs;
        const int page_start = page_begin - offset_begin;
        const int offset_end = min(min(bs - 1, (offset_begin/32 + 1)*32 - 1), offset_begin + end - page_begin);
        page_begin += offset_end - offset_begin + 1;
        if (physical < 0 || !mask) { continue; }
        const char * page = cache + physical*page_stride + hkv*head_stride;
        for (int offset = offset_begin; offset <= offset_end; ++offset) {
            if (!(mask & (1u << (offset%32)))) { continue; }
            const char * kr = page + offset*token_stride;
            const char * vr = kr + hk*head_stride;
            float keys[(dimension ? dimension : 1024)/32], values[(dimension ? dimension : 1024)/32];
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if constexpr (prope) {
                #pragma unroll
                for (int component = 0; component < d/32; ++component) {
                    const int index = lane + 32*component;
                    const half value = reinterpret_cast<const half *>(kr)[index];
                    keys[component] = paged_read_prope_k(kr, value, prope_norm[index], index);
                    values[component] = __half2float(value);
                }
            } else
#endif
            if constexpr (staged) {
                const auto * blocks = (const block_q8_kv *) vr;
                #pragma unroll
                for (int k = 0; k < d/32; k += 2) {
                    const auto & block = blocks[k/2];
                    const float dequant_scale = __half2float(block.d);
                    values[k] = dequant_scale*block.qs[lane];
                    values[k + 1] = dequant_scale*block.qs[lane + 32];
                }
            } else if constexpr (cache_type == GGML_TYPE_Q8_KV) {
                const auto * key_blocks = (const block_q8_kv *) kr;
                const auto * value_blocks = (const block_q8_kv *) vr;
                #pragma unroll
                for (int component = 0; component < d/32; component += 2) {
                    const auto & key_block = key_blocks[component/2];
                    const auto & value_block = value_blocks[component/2];
                    const float key_scale = __half2float(key_block.d);
                    const float value_scale = __half2float(value_block.d);
                    keys[component] = key_scale*key_block.qs[lane];
                    keys[component + 1] = key_scale*key_block.qs[lane + 32];
                    values[component] = value_scale*value_block.qs[lane];
                    values[component + 1] = value_scale*value_block.qs[lane + 32];
                }
            } else {
                #pragma unroll
                for (int component = 0; component < d/32; ++component) {
                    keys[component] = paged_read<cache_type, head_group == 1>(kr, lane + 32*component, iq4_value);
                    values[component] = paged_read<cache_type, head_group == 1>(vr, lane + 32*component, iq4_value);
                }
            }
            #pragma unroll
            for (int head = 0; head < head_group; ++head) {
                float dot = 0.0f;
                if constexpr (staged) {
                    dot = scores[(row_id + head)*span + page_start + offset - first];
                } else {
                    #pragma unroll
                    for (int j = 0; j < d/32; ++j) { dot += query[head][j]*keys[j]; }
                    for (int delta = 16; delta; delta /= 2) { dot += __shfl_xor_sync(0xffffffffu, dot, delta); }
                    dot *= scale;
                }
                const float next = fmaxf(maxima[head], dot), old = expf(maxima[head] - next), weight = expf(dot - next);
                #pragma unroll
                for (int j = 0; j < d/32; ++j) { acc[head][j] = acc[head][j]*old + weight*values[j]; }
                sums[head] = sums[head]*old + weight; maxima[head] = next;
            }
        }
    }
    #pragma unroll
    for (int head = 0; head < head_group; ++head) {
        const size_t row = split ? (size_t(row_id + head)*nsplits + blockIdx.y)*(d + 2) : size_t(row_id + head)*d;
        #pragma unroll
        for (int j = 0; j < d/32; ++j) { out[row + lane + 32*j] = split ? acc[head][j] : acc[head][j]/sums[head]; }
        if constexpr (split) {
            if (lane == 0) { out[row + d] = maxima[head]; out[row + d + 1] = sums[head]; }
        }
    }
}

template<ggml_type cache_type, bool split = false>
static __global__ void paged_decode_block(
        const float * q, const char * cache, const int * table, const int * queries,
        float * out, int nh, int hk, int np, int bs, int window, float scale, int n_kv, bool causal,
        size_t token_stride, size_t head_stride, size_t page_stride, int nsplits = 1) {
    const int h = blockIdx.x%nh, t = blockIdx.x/nh, i = threadIdx.x, d = blockDim.x;
    const int hkv = h/(nh/hk), pos = queries[2*t], seq = queries[2*t + 1];
    const float iq4_value = cache_type == GGML_TYPE_IQ4_NL ? kvalues_iq4nl[i%16] : 0.0f;
    const float query = q[(t*nh + h)*d + i];
    extern __shared__ float scratch[];
    float m = -INFINITY, sum = 0.0f, acc = 0.0f;
    const int first = window ? max(0, pos - window + 1) : 0;
    const int span = causal && window ? min(window, n_kv) : n_kv;
    const int chunk = (span - 1)/nsplits + 1;
    const int begin = first + (split ? int(blockIdx.y)*chunk : 0);
    const int last = causal ? pos : n_kv - 1;
    const int end = split ? min(last, begin + chunk - 1) : last;
    for (int page_begin = begin; page_begin <= end;) {
        const int ix = 2*(seq*np + (page_begin/bs)*((bs + 31)/32) + (page_begin%bs)/32);
        const int physical = table[ix];
        const uint32_t mask = (uint32_t) table[ix + 1];
        const int offset_begin = page_begin%bs;
        const int offset_end = min(min(bs - 1, (offset_begin/32 + 1)*32 - 1), offset_begin + end - page_begin);
        page_begin += offset_end - offset_begin + 1;
        if (physical < 0 || !mask) { continue; }
        const char * page = cache + physical*page_stride + hkv*head_stride;
        for (int offset = offset_begin; offset <= offset_end; ++offset) {
            if (!(mask & (1u << (offset%32)))) { continue; }
            const char * kr = page + offset*token_stride;
            const char * vr = kr + hk*head_stride;
            const float dot = paged_sum(query*paged_read<cache_type>(kr, i, iq4_value), scratch)*scale;
            const float next = fmaxf(m, dot), old = expf(m - next), weight = expf(dot - next);
            acc = acc*old + weight*paged_read<cache_type>(vr, i, iq4_value);
            sum = sum*old + weight; m = next;
        }
    }
    if constexpr (split) {
        const size_t row = (size_t(t*nh + h)*nsplits + blockIdx.y)*(d + 2);
        out[row + i] = acc;
        if (i == 0) { out[row + d] = m; out[row + d + 1] = sum; }
    } else {
        out[(t*nh + h)*d + i] = acc/sum;
    }
}

static __global__ void paged_combine(const float * partial, float * out, int nsplits) {
    const int d = blockDim.x, i = threadIdx.x;
    const size_t base = size_t(blockIdx.x)*nsplits*(d + 2);
    float m = -INFINITY;
    for (int s = 0; s < nsplits; ++s) { m = fmaxf(m, partial[base + size_t(s)*(d + 2) + d]); }
    float acc = 0.0f, sum = 0.0f;
    for (int s = 0; s < nsplits; ++s) {
        const size_t row = base + size_t(s)*(d + 2);
        const float weight = expf(partial[row + d] - m);
        acc += partial[row + i]*weight;
        sum += partial[row + d + 1]*weight;
    }
    out[size_t(blockIdx.x)*d + i] = acc/sum;
}

void ggml_cuda_op_paged_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    auto * cache = dst->src[3];
    const auto * table = dst->src[4];
    const int * slots = (const int *) dst->src[5]->data;
    const int * queries = (const int *) dst->src[6]->data;
    const int d = q->ne[0], nh = q->ne[1], hk = k->ne[1], nt = q->ne[2], ns = table->ne[2], np = table->ne[1];
    GGML_ASSERT(d <= 1024 && d%32 == 0);
    const int bs = ggml_get_op_params_i32(dst, 1), window = ggml_get_op_params_i32(dst, 2);
    const float scale = ggml_get_op_params_f32(dst, 0);
    const int max_tokens = ggml_get_op_params_i32(dst, 3);
    const bool causal = !ggml_get_op_params_i32(dst, 4);
    const int span = causal && window ? std::min(window, max_tokens) : max_tokens;
    const char * fused_setting = getenv("GGML_CUDA_PAGED_FUSED");
    const bool q8_decode = ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA &&
            cache->type == GGML_TYPE_Q8_KV && d == 256 && causal && nt <= 32 && window && span >= 512;
    const bool fused = (d == 256 || d == 512) && (nt > 8 || (d == 512 && span >= 4096) || q8_decode) &&
            (fused_setting ? strcmp(fused_setting, "0") != 0 : nt >= 128);
    const int head_group = fused && d == 512 && (nh/hk)%4 == 0 ? 4 :
            fused && d == 256 && (nh/hk)%2 == 0 ? 2 : 1;
    const int launch_blocks = (nh*nt/head_group + 3)/4;
    const int target_blocks = 4*ggml_cuda_info().devices[ctx.device].nsm;
    // Short splits keep small Volta decode batches from leaving most SMs idle.
    const char * split_setting = getenv("GGML_CUDA_PAGED_SHORT_SPLIT");
    const bool short_split = ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA &&
            ((cache->type == GGML_TYPE_Q8_KV && (d == 256 || d == 512)) ||
             (cache->type == GGML_TYPE_IQ4_NL && d == 512 && span <= 16384)) && causal && nt <= 32 &&
            (!split_setting || strcmp(split_setting, "0") != 0);
    const bool f16_single_warp = split_setting && strcmp(split_setting, "1") == 0 &&
            cache->type == GGML_TYPE_F16 && (d == 256 || d == 512) && causal && nt <= 8 && span >= 512;
    const char * staged_setting = getenv("GGML_CUDA_PAGED_Q8_STAGED");
    const bool grouped_q8 = staged_setting && strcmp(staged_setting, "1") == 0 &&
            cache->type == GGML_TYPE_Q8_KV && (d == 256 || d == 512) && causal && nt <= 8 && span >= 512;
    const int split_size = short_split ? (q8_decode && fused ? 16 : cache->type == GGML_TYPE_IQ4_NL && span >= 4096 ? 64 : 32) : 256;
    // Keep the reference split boundaries when changing the decode launch shape.
    const bool narrow_block = f16_single_warp || grouped_q8;
    const int warps = narrow_block ? 1 : 4;
    const bool group_decode = narrow_block && (!fused_setting || strcmp(fused_setting, "0") != 0);
    const int decode_group = group_decode && d == 512 && (nh/hk)%4 == 0 ? 4 :
            group_decode && d == 256 && (nh/hk)%2 == 0 ? 2 : head_group;
    const int nblocks = (nh*nt + warps - 1)/warps;
    const int fused_blocks = (nh*nt/decode_group + warps - 1)/warps;
    const int nsplits = std::min((span - 1)/split_size + 1, std::max(1, (target_blocks + launch_blocks - 1)/launch_blocks));
    ggml_cuda_pool_alloc<float> partial(ctx.pool());
    float * output = (float *) dst->data;
    if (nsplits > 1) { output = partial.alloc(size_t(nt)*nh*nsplits*(d + 2)); }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (dst->src[7]) {
        const auto * norm = static_cast<const float *>(dst->src[7]->data);
        paged_write_prope<<<hk*nt, d, 0, ctx.stream()>>>(
                (const float *) k->data, (const float *) v->data, norm, (char *) cache->data, slots,
                hk, ns, bs, cache->nb[1], cache->nb[2], cache->nb[3]);
#define PAGED_PROPE(split, group) \
        paged_decode<GGML_TYPE_F16, split, GGML_PAGED_PROPE_DIM, group, false, true> \
                <<<dim3((nh*nt/group + warps - 1)/warps, nsplits), 32*warps, 0, ctx.stream()>>>( \
                (const float *) q->data, (const char *) cache->data, (const int *) table->data, queries, \
                output, d, nh, hk, nt, np, bs, window, scale, max_tokens, causal, cache->nb[1], cache->nb[2], cache->nb[3], \
                nsplits, nullptr, norm)
        if (decode_group == 4) {
            if (nsplits > 1) { PAGED_PROPE(true, 4); } else { PAGED_PROPE(false, 4); }
        } else {
            if (nsplits > 1) { PAGED_PROPE(true, 1); } else { PAGED_PROPE(false, 1); }
        }
#undef PAGED_PROPE
        if (nsplits > 1) { paged_combine<<<nh*nt, d, 0, ctx.stream()>>>(output, (float *) dst->data, nsplits); }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    if (cache->type == GGML_TYPE_Q8_KV) {
        paged_write<true><<<hk*nt, d, d/32*sizeof(float), ctx.stream()>>>(
            (const float *) k->data, (const float *) v->data, (char *) cache->data, slots,
            hk, ns, bs, cache->nb[1], cache->nb[2], cache->nb[3]);
    } else if (cache->type == GGML_TYPE_Q4_0) {
        paged_write_q4<GGML_TYPE_Q4_0><<<hk*nt, 32, 0, ctx.stream()>>>(
            (const float *) k->data, (const float *) v->data, (char *) cache->data, slots,
            d, hk, ns, bs, cache->nb[1], cache->nb[2], cache->nb[3]);
    } else if (cache->type == GGML_TYPE_IQ4_NL) {
        paged_write_q4<GGML_TYPE_IQ4_NL><<<hk*nt, 32, 0, ctx.stream()>>>(
            (const float *) k->data, (const float *) v->data, (char *) cache->data, slots,
            d, hk, ns, bs, cache->nb[1], cache->nb[2], cache->nb[3]);
    } else {
        paged_write<false><<<hk*nt, d, 0, ctx.stream()>>>(
            (const float *) k->data, (const float *) v->data, (char *) cache->data, slots,
            hk, ns, bs, cache->nb[1], cache->nb[2], cache->nb[3]);
    }
#define PAGED_DECODE(quantized, split) \
    paged_decode_block<quantized, split><<<dim3(nh*nt, nsplits), d, d/32*sizeof(float), ctx.stream()>>>( \
        (const float *) q->data, (const char *) cache->data, (const int *) table->data, queries, \
        output, nh, hk, np, bs, window, scale, max_tokens, causal, cache->nb[1], cache->nb[2], cache->nb[3], nsplits)
#define PAGED_PREFILL(quantized, split, dimension) \
    paged_decode<quantized, split, dimension><<<dim3(nblocks, nsplits), 32*warps, 0, ctx.stream()>>>( \
        (const float *) q->data, (const char *) cache->data, (const int *) table->data, queries, \
        output, d, nh, hk, nt, np, bs, window, scale, max_tokens, causal, cache->nb[1], cache->nb[2], cache->nb[3], nsplits)
#define PAGED_FUSED(quantized, split, dimension, head_group) \
    paged_decode<quantized, split, dimension, head_group><<<dim3(fused_blocks, nsplits), 32*warps, 0, ctx.stream()>>>( \
        (const float *) q->data, (const char *) cache->data, (const int *) table->data, queries, \
        output, d, nh, hk, nt, np, bs, window, scale, max_tokens, causal, cache->nb[1], cache->nb[2], cache->nb[3], nsplits)
#define PAGED_DISPATCH(quantized, split) \
    if (decode_group == 2) { PAGED_FUSED(quantized, split, 256, 2); } \
    else if (decode_group == 4) { PAGED_FUSED(quantized, split, 512, 4); } \
    else if (fused && d == 256) { PAGED_FUSED(quantized, split, 256, 1); } \
    else if (fused && d == 512) { PAGED_FUSED(quantized, split, 512, 1); } \
    else if (d == 256) { PAGED_PREFILL(quantized, split, 256); } \
    else if (d == 512) { PAGED_PREFILL(quantized, split, 512); } \
    else if (nt > 8) { PAGED_PREFILL(quantized, split, 0); } \
    else { PAGED_DECODE(quantized, split); }
#define PAGED_FORMAT(type) \
    if (nsplits > 1) { PAGED_DISPATCH(type, true); } \
    else { PAGED_DISPATCH(type, false); }
    const bool staged_q8 = grouped_q8 && d == 256 && nt == 1 && span == window && span <= 4096 && nh <= 256;
    ggml_cuda_pool_alloc<float> scores(ctx.pool());
    if (staged_q8) {
        // Compute independent scores in parallel and keep the existing softmax fold.
        scores.alloc(size_t(nh)*window);
        paged_q8_swa_scores<<<dim3((window + 31)/32, nh), 128, 0, ctx.stream()>>>(
                (const float *) q->data, (const char *) cache->data, (const int *) table->data, queries,
                scores.ptr, nh, hk, np, bs, window, scale, cache->nb[1], cache->nb[2], cache->nb[3]);
#define PAGED_STAGED(split, group) \
        paged_decode<GGML_TYPE_Q8_KV, split, 256, group, true><<<dim3((nh/group + warps - 1)/warps, nsplits), 32*warps, 0, ctx.stream()>>>( \
                (const float *) q->data, (const char *) cache->data, (const int *) table->data, queries, \
                output, d, nh, hk, nt, np, bs, window, scale, max_tokens, causal, cache->nb[1], cache->nb[2], cache->nb[3], nsplits, scores.ptr)
        if (decode_group == 2) {
            if (nsplits > 1) { PAGED_STAGED(true, 2); } else { PAGED_STAGED(false, 2); }
        } else {
            if (nsplits > 1) { PAGED_STAGED(true, 1); } else { PAGED_STAGED(false, 1); }
        }
#undef PAGED_STAGED
    } else switch (cache->type) {
        case GGML_TYPE_F16:    { PAGED_FORMAT(GGML_TYPE_F16);    } break;
        case GGML_TYPE_Q8_KV:  { PAGED_FORMAT(GGML_TYPE_Q8_KV);  } break;
        case GGML_TYPE_Q4_0:   { PAGED_FORMAT(GGML_TYPE_Q4_0);   } break;
        case GGML_TYPE_IQ4_NL: { PAGED_FORMAT(GGML_TYPE_IQ4_NL); } break;
        default: GGML_ABORT("unsupported paged KV type");
    }
#undef PAGED_FORMAT
#undef PAGED_DISPATCH
#undef PAGED_FUSED
#undef PAGED_PREFILL
#undef PAGED_DECODE
    if (nsplits > 1) { paged_combine<<<nh*nt, d, 0, ctx.stream()>>>(output, (float *) dst->data, nsplits); }
    CUDA_CHECK(cudaGetLastError());
}
