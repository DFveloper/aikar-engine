#include "volta-nvfp4.cuh"

#include "mmid.cuh"
#ifdef GGML_CUDA_VOLTA_FP4
#include "volta-fp4/kernel.cuh"
#endif

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "volta-fp4/native.cuh"
#include "volta-fp8/e4m3.cuh"

namespace {

__device__ __forceinline__ uint32_t pack_code(unsigned q, int lane) {
    uint32_t enc = ((q & 8) << 4) | ((q & 7) << 1);
    if (lane & 4) {
        enc = __brev(enc) >> 24;
    }
    return enc << (((0x13022031u >> (4*lane)) & 3)*8);
}

__device__ __forceinline__ float scale_embed(uint8_t code) {
    return __half2float(__ushort_as_half(uint16_t(code) << 7));
}

__device__ __forceinline__ uint32_t fold_scale(uint8_t code) {
    const uint32_t h = __half_as_ushort(__float2half_rn(scale_embed(code)*0x1p15f));
    return h | (h << 16);
}

__device__ __forceinline__ uint32_t mul_half2(uint32_t x, uint32_t y) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(y));
    return r;
}

__device__ __forceinline__ uint4 decode_fold(uint32_t x, uint32_t s) {
    constexpr uint32_t mask = 0x8e008e00u;
    const uint32_t rev = __brev(x);
    return make_uint4(mul_half2(x & mask, s), mul_half2(__byte_perm(x, 0u, 0x2404) & mask, s),
                      mul_half2(rev & mask, s), mul_half2((rev << 8) & mask, s));
}

__device__ __forceinline__ void mma884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    NO_DEVICE_CODE;
#endif
}

using weight_fragment = volta_fp4::fragment;

__device__ __forceinline__ weight_fragment load_native(const uint32_t * src, int row, int kb, int n, int k) {
    return n % 128 ? volta_fp4::load<false>(src,row,kb,n,k) : volta_fp4::load<true>(src,row,kb,n,k);
}

__device__ __forceinline__ weight_fragment load_weight(const uint32_t * src, int row, int kb, int k) {
    const auto & block = reinterpret_cast<const block_nvfp4 *>(src)[size_t(row)*(k/64) + kb/4];
    const int sub = kb & 3;
    weight_fragment result;
    const uint8_t scale = uint8_t(*reinterpret_cast<const uint32_t *>(block.d) >> (sub*8));
    result.scale = scale == 0x7f ? 0 : scale & 127;
    const auto * qs = reinterpret_cast<const uint32_t *>(block.qs + sub*8);
    if ((reinterpret_cast<uintptr_t>(qs) & 7) == 0) {
        const uint2 words = *reinterpret_cast<const uint2 *>(qs);
        result.words[0] = words.x;
        result.words[1] = words.y;
    } else {
        result.words[0] = qs[0];
        result.words[1] = qs[1];
    }
    return result;
}

template<int H>
__device__ __forceinline__ uint4 decode_weight_fold(const weight_fragment & raw, uint32_t scale) {
    const uint32_t lo = raw.words[0] >> (4*H);
    const uint32_t hi = raw.words[1] >> (4*H);
    const uint32_t a = ((lo & 0x08080808u) << 4) | ((lo & 0x07070707u) << 1);
    const uint32_t b = ((hi & 0x08080808u) << 4) | ((hi & 0x07070707u) << 1);
    // Place each FP4 code in bits 15 and 11:9 of its half before folding the scale.
    return make_uint4(mul_half2(__byte_perm(a, 0u, 0x1404), scale),
                      mul_half2(__byte_perm(a, 0u, 0x3424), scale),
                      mul_half2(__byte_perm(b, 0u, 0x1404), scale),
                      mul_half2(__byte_perm(b, 0u, 0x3424), scale));
}

__device__ __forceinline__ uint8_t prefold_scale(unsigned code) {
    // Encode half(E4M3 * 128) >> 7, including subnormal E4M3 codes.
    return code < 8 ? uint8_t(0x7e7c7a7874706800ULL >> (code*8)) : code + 120;
}

using volta_fp4::plane_index;

template<bool Fold = false, bool Warp8 = false>
__global__ void repack_weights(const block_nvfp4 * src, uint32_t * packed, uint8_t * scales, int n, int k, int stride, unsigned * invalid = nullptr) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= size_t(stride)*(k/16)) {
        return;
    }
    const int row = i % stride;
    const int kb = i / stride;
    if (row >= n) {
        scales[i] = 0;
        packed[2*kb*stride + row] = packed[(2*kb + 1)*stride + row] = 0;
        return;
    }
    const block_nvfp4 & block = src[size_t(row)*(k/64) + kb/4];
    const int sub = kb % 4;
    if (invalid && block.d[sub] >= 127) {
        atomicExch(invalid, 1u);
    }
    // Match the SM70 reference's unsigned-scale policy, including 0x7f as zero.
    const uint8_t scale = block.d[sub] == 0x7f ? 0 : block.d[sub] & 127;
    scales[plane_index<Warp8>(kb,row,stride,k/16)] = Fold ? prefold_scale(scale) : scale;
    uint32_t lo = 0, hi = 0;
    for (int j = 0; j < 8; ++j) {
        const uint8_t q = block.qs[sub*8 + j];
        lo |= pack_code(q & 15, j);
        hi |= pack_code(q >> 4, j);
    }
    packed[plane_index<Warp8>(2*kb,row,stride,k/8)] = lo;
    packed[plane_index<Warp8>(2*kb+1,row,stride,k/8)] = hi;
}

template<typename T>
__device__ float load_activation(const T * src, size_t i) {
    return float(src[i]);
}

constexpr int quant_row_max_threads = 128;
constexpr int quant_row_max_chunks = 64;

struct quant_row_plan {
    int chunk;
    int chunks;
};

static quant_row_plan quant_row_plan_for(int m, int k, int vec) {
    int chunks = (k + quant_row_max_threads*vec - 1)/(quant_row_max_threads*vec);
    // Row parallelism already supplies CTAs for prefill. Avoid tiny reduction slices.
    const int row_chunks = std::max(1, (256 + m - 1)/m);
    chunks = std::max(1, std::min(chunks, std::min(row_chunks, quant_row_max_chunks)));
    int chunk = (k + chunks - 1)/chunks;
    chunk = ((chunk + vec - 1)/vec)*vec;
    chunks = (k + chunk - 1)/chunk;
    return {chunk, chunks};
}

template<typename T>
__host__ __device__ constexpr int activation_vec_width() {
    return std::is_same<T, float>::value ? 4 : 8;
}

template<typename T>
__device__ __forceinline__ void accumulate_max_vec(const T * __restrict__ p, float & mx, bool & finite) {
    if (reinterpret_cast<uintptr_t>(p) & 15) {
        #pragma unroll
        for (int i = 0; i < activation_vec_width<T>(); ++i) {
            const float v = load_activation(p, i);
            finite = finite && isfinite(v);
            mx = fmaxf(mx, fabsf(v));
        }
        return;
    }
    if constexpr (std::is_same<T, float>::value) {
        const float4 v = *reinterpret_cast<const float4 *>(p);
        finite = finite && isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    } else {
        union { uint4 u; __half2 h[4]; } v;
        v.u = *reinterpret_cast<const uint4 *>(p);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __half22float2(v.h[q]);
            finite = finite && isfinite(f.x) && isfinite(f.y);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
}

// One block reduces a K slice of one row. Partial maxima are combined by the packing kernel.
template<typename T>
__global__ void row_abs_max_kernel(const T * __restrict__ src, float * __restrict__ partial,
                                   int k, int chunk, int chunks) {
    constexpr int vec = activation_vec_width<T>();
    const int row = blockIdx.x;
    const int c = blockIdx.y;
    const int begin = c*chunk;
    const int end = min(k, begin + chunk);
    float mx = 0.0f;
    bool finite = true;
    if (begin < end) {
        const int64_t base = int64_t(row)*k + begin;
        const int nvec = (end - begin)/vec;
        for (int j = threadIdx.x; j < nvec; j += blockDim.x) {
            accumulate_max_vec<T>(src + base + int64_t(j)*vec, mx, finite);
        }
        for (int j = nvec*vec + threadIdx.x; j < end - begin; j += blockDim.x) {
            const float v = load_activation(src, size_t(base) + j);
            finite = finite && isfinite(v);
            mx = fmaxf(mx, fabsf(v));
        }
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    }
    unsigned fn = finite ? 1u : 0u;
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        fn &= __shfl_xor_sync(0xffffffffu, fn, d);
    }
    __shared__ float warp_max[quant_row_max_threads/32];
    __shared__ unsigned warp_finite[quant_row_max_threads/32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        warp_max[warp] = mx;
        warp_finite[warp] = fn;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nwarps = blockDim.x >> 5;
        float r = warp_max[0];
        unsigned rf = warp_finite[0];
        for (int i = 1; i < nwarps; ++i) {
            r = fmaxf(r, warp_max[i]);
            rf &= warp_finite[i];
        }
        partial[int64_t(row)*chunks + c] = rf ? r : __int_as_float(0x7fc00000);
    }
}

// The MMA fragment represents E2M1 * E4M3 / 128.
__device__ __forceinline__ float activation_gain(float amax, float input_scale) {
    if (!isfinite(amax)) {
        return __int_as_float(0x7fffffff);
    }
    if (input_scale > 0.0f && input_scale <= FLT_MAX/128.0f) {
        return input_scale*128.0f;
    }
    return amax == 0.0f ? 1.0f : fmaxf(FLT_MIN, amax*(128.0f/(6.0f*448.0f)));
}

__device__ __forceinline__ int fast_scale_code(float mx) {
    const float t = fminf(mx*(128.0f/6.0f), 448.0f);
    const int lower = t < 0x1p-6f ? __float2int_rd(t*512.0f) : int(__float_as_uint(t) >> 20) - 960;
    // The rounded product can cross a representable scale but cannot cross both it and a midpoint.
    const int upper = min(lower + 1, 126);
    const float midpoint = 6.0f*(scale_embed(uint8_t(lower)) + scale_embed(uint8_t(upper)));
    return mx > midpoint || (mx == midpoint && (lower & 1)) ? upper : lower;
}

__device__ __forceinline__ unsigned quant_code(float v, float s) {
    if (s == 0.0f) {
        return 0;
    }
    const float x = fabsf(v);
    const unsigned q = unsigned(x > s*0.25f) + unsigned(x >= s*0.75f) + unsigned(x > s*1.25f) +
                       unsigned(x >= s*1.75f) + unsigned(x > s*2.5f) + unsigned(x >= s*3.5f) + unsigned(x > s*5.0f);
    return q | (v < 0.0f ? 8 : 0);
}

struct activation_scales {
    const float * values = nullptr;
    const int32_t * experts = nullptr;
    const int32_t * slots = nullptr;
    int used = 0;
    int stride = 0;

    __device__ float get(int row) const {
        if (!values) {
            return 0.0f;
        }
        if (!experts) {
            return values[0];
        }
        const int slot = slots[row];
        return values[experts[(slot / used)*stride + slot % used]];
    }
};

// Groups stay together for the 8-lane block reduction. Stage the transposed result
// so global stores cover full rows instead of one word per row.
template<typename T, int TILE_M, int TILE_KB, bool Fold = false, bool Warp8 = false>
__global__ void quantize_activation(const T * __restrict__ src, const float * __restrict__ partial, int chunks,
                                    uint32_t * __restrict__ packed, uint8_t * __restrict__ scales,
                                    float * __restrict__ row_scale, int m, int k, activation_scales input_scales, int stride) {
    static_assert(TILE_M*TILE_KB*8 == 256);
    __shared__ float gain_sh[TILE_M];
    __shared__ uint32_t words_sh[2*TILE_KB][TILE_M];
    __shared__ uint8_t scales_sh[TILE_KB][TILE_M];

    const int tid = threadIdx.x;
    const int row0 = blockIdx.y*TILE_M;
    const int kb0 = blockIdx.x*TILE_KB;
    const int group = tid >> 3;
    const int lane8 = tid & 7;
    const int local_row = group / TILE_KB;
    const int local_kb = group % TILE_KB;
    const int kblocks = k/16;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp < TILE_M) {
        const int row = row0 + warp;
        float mx = 0.0f;
        if (row < m) {
            const float * pm = partial + int64_t(row)*chunks;
            for (int c = lane; c < chunks; c += 32) {
                const float v = pm[c];
                mx = fmaxf(mx, isfinite(v) ? v : __int_as_float(0x7f800000));
            }
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        }
        if (lane == 0) {
            const float g = activation_gain(mx, row < m ? input_scales.get(row) : 0.0f);
            gain_sh[warp] = g;
            if (blockIdx.x == 0 && row < m) {
                row_scale[row] = g;
            }
        }
    }
    __syncthreads();

    const float g = gain_sh[local_row];
    const bool finite_g = isfinite(g);
    const bool unit = g == 1.0f;
    const int row = row0 + local_row;
    const int kb = kb0 + local_kb;
    const bool valid = row < m && kb < kblocks;
    float v0 = 0.0f;
    float v1 = 0.0f;
    if (valid) {
        const size_t off = size_t(row)*k + size_t(kb)*16 + lane8;
        const float r0 = load_activation(src, off);
        const float r1 = load_activation(src, off + 8);
        // Division by one is exact, so skip it for the common finite in-range row.
        v0 = finite_g ? (unit ? r0 : __fdiv_rn(r0, g)) : 0.0f;
        v1 = finite_g ? (unit ? r1 : __fdiv_rn(r1, g)) : 0.0f;
    }
    float bmx = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int d = 4; d; d >>= 1) {
        bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, d, 8));
    }
    int code = lane8 == 0 ? fast_scale_code(bmx) : 0;
    code = __shfl_sync(0xffffffffu, code, 0, 8);
    const float bs = 2.0f*scale_embed(uint8_t(code));
    uint32_t p0 = pack_code(quant_code(v0, bs), lane8);
    uint32_t p1 = pack_code(quant_code(v1, bs), lane8);
    #pragma unroll
    for (int d = 4; d; d >>= 1) {
        p0 |= __shfl_xor_sync(0xffffffffu, p0, d, 8);
        p1 |= __shfl_xor_sync(0xffffffffu, p1, d, 8);
    }
    if (lane8 == 0) {
        words_sh[2*local_kb][local_row] = p0;
        words_sh[2*local_kb + 1][local_row] = p1;
        scales_sh[local_kb][local_row] = Fold ? prefold_scale(code) : uint8_t(code);
    }
    __syncthreads();

    constexpr int word_count = 2*TILE_KB*TILE_M;
    for (int i = tid; i < word_count; i += blockDim.x) {
        const int q = i/TILE_M;
        const int r = row0 + i%TILE_M;
        const int wkb = kb0 + q/2;
        if (r < stride && wkb < kblocks) {
            packed[plane_index<Warp8>(2*wkb + (q & 1),r,stride,k/8)] = words_sh[q][i%TILE_M];
        }
    }
    constexpr int scale_count = TILE_KB*TILE_M;
    for (int i = tid; i < scale_count; i += blockDim.x) {
        const int srow = row0 + i%TILE_M;
        const int skb = kb0 + i/TILE_M;
        if (srow < stride && skb < kblocks) {
            scales[plane_index<Warp8>(skb,srow,stride,k/16)] = scales_sh[i/TILE_M][i%TILE_M];
        }
    }
}

// Repeat the bounded row reduction per 512-value tile to keep small M parallel without another launch.
template<typename T>
__global__ void quantize_activation_fused(const T * __restrict__ src, uint32_t * __restrict__ packed,
                                         uint8_t * __restrict__ scales, float * __restrict__ row_scale,
                                         int m, int k, activation_scales input_scales) {
    constexpr int vec = activation_vec_width<T>();
    __shared__ float gain_sh;
    __shared__ float warp_max[8];
    __shared__ unsigned warp_finite[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float mx = 0.0f;
    unsigned finite = 1;
    if (row < m) {
        const int nvec = k/vec;
        for (int j = tid; j < nvec; j += blockDim.x) {
            float local = 0.0f;
            bool local_finite = true;
            accumulate_max_vec<T>(src + size_t(row)*k + size_t(j)*vec, local, local_finite);
            mx = fmaxf(mx, local);
            finite &= local_finite ? 1u : 0u;
        }
        for (int j = nvec*vec + tid; j < k; j += blockDim.x) {
            const float v = load_activation(src, size_t(row)*k + j);
            finite &= isfinite(v) ? 1u : 0u;
            mx = fmaxf(mx, fabsf(v));
        }
    }
    for (int d = 16; d; d >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        finite &= __shfl_xor_sync(0xffffffffu, finite, d);
    }
    if (lane == 0) {
        warp_max[warp] = mx;
        warp_finite[warp] = finite;
    }
    __syncthreads();
    if (tid == 0) {
        float row_max = warp_max[0];
        unsigned row_finite = warp_finite[0];
        for (int i = 1; i < 8; ++i) {
            row_max = fmaxf(row_max, warp_max[i]);
            row_finite &= warp_finite[i];
        }
        gain_sh = row_finite ? activation_gain(row_max, input_scales.get(row)) : __int_as_float(0x7fffffff);
        if (blockIdx.y == 0) {
            row_scale[row] = gain_sh;
        }
    }
    __syncthreads();
    const float gain = gain_sh;
    const bool finite_gain = isfinite(gain);
    const bool unit = gain == 1.0f;
    const int kblocks = k/16;
    const int group = tid >> 3;
    const int lane8 = tid & 7;
    for (int kb = int(blockIdx.y)*32 + group; kb < min(kblocks, (int(blockIdx.y) + 1)*32); kb += 32) {
        const size_t off = size_t(row)*k + size_t(kb)*16 + lane8;
        const float r0 = finite_gain ? load_activation(src, off) : 0.0f;
        const float r1 = finite_gain ? load_activation(src, off + 8) : 0.0f;
        const float v0 = finite_gain ? (unit ? r0 : __fdiv_rn(r0, gain)) : 0.0f;
        const float v1 = finite_gain ? (unit ? r1 : __fdiv_rn(r1, gain)) : 0.0f;
        float bmx = fmaxf(fabsf(v0), fabsf(v1));
        for (int d = 4; d; d >>= 1) {
            bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, d, 8));
        }
        int code = lane8 == 0 ? fast_scale_code(bmx) : 0;
        code = __shfl_sync(0xffffffffu, code, 0, 8);
        const float bs = 2.0f*scale_embed(uint8_t(code));
        uint32_t p0 = pack_code(quant_code(v0, bs), lane8);
        uint32_t p1 = pack_code(quant_code(v1, bs), lane8);
        for (int d = 4; d; d >>= 1) {
            p0 |= __shfl_xor_sync(0xffffffffu, p0, d, 8);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, d, 8);
        }
        if (lane8 == 0) {
            packed[size_t(2*kb)*m + row] = p0;
            packed[size_t(2*kb + 1)*m + row] = p1;
            scales[size_t(kb)*m + row] = uint8_t(code);
        }
    }
}

template<typename T>
__global__ void quantize_activation_fused_gather(const T * __restrict__ src, const int32_t * __restrict__ row_map,
                                                 uint32_t * __restrict__ packed, uint8_t * __restrict__ scales,
                                                 float * __restrict__ row_scale, int m, int k, activation_scales input_scales) {
    constexpr int vec = activation_vec_width<T>();
    __shared__ float gain_sh;
    __shared__ float warp_max[8];
    __shared__ unsigned warp_finite[8];
    const int row = blockIdx.x;
    const int source_row = row_map[row];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float mx = 0.0f;
    unsigned finite = 1;
    if (source_row >= 0) {
        const int nvec = k/vec;
        for (int j = tid; j < nvec; j += blockDim.x) {
            float local = 0.0f;
            bool local_finite = true;
            accumulate_max_vec<T>(src + size_t(source_row)*k + size_t(j)*vec, local, local_finite);
            mx = fmaxf(mx, local);
            finite &= local_finite ? 1u : 0u;
        }
        for (int j = nvec*vec + tid; j < k; j += blockDim.x) {
            const float v = load_activation(src, size_t(source_row)*k + j);
            finite &= isfinite(v) ? 1u : 0u;
            mx = fmaxf(mx, fabsf(v));
        }
    }
    for (int d = 16; d; d >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        finite &= __shfl_xor_sync(0xffffffffu, finite, d);
    }
    if (lane == 0) {
        warp_max[warp] = mx;
        warp_finite[warp] = finite;
    }
    __syncthreads();
    if (tid == 0) {
        float row_max = warp_max[0];
        unsigned row_finite = warp_finite[0];
        for (int i = 1; i < 8; ++i) {
            row_max = fmaxf(row_max, warp_max[i]);
            row_finite &= warp_finite[i];
        }
        gain_sh = row_finite ? activation_gain(row_max, source_row >= 0 ? input_scales.get(row) : 0.0f) : __int_as_float(0x7fffffff);
        if (blockIdx.y == 0) {
            row_scale[row] = gain_sh;
        }
    }
    __syncthreads();
    const float gain = gain_sh;
    const bool finite_gain = isfinite(gain);
    const bool unit = gain == 1.0f;
    const int kblocks = k/16;
    const int group = tid >> 3;
    const int lane8 = tid & 7;
    for (int kb = int(blockIdx.y)*32 + group; kb < min(kblocks, (int(blockIdx.y) + 1)*32); kb += 32) {
        const size_t off = size_t(source_row)*k + size_t(kb)*16 + lane8;
        const float r0 = finite_gain && source_row >= 0 ? load_activation(src, off) : 0.0f;
        const float r1 = finite_gain && source_row >= 0 ? load_activation(src, off + 8) : 0.0f;
        const float v0 = finite_gain ? (unit ? r0 : __fdiv_rn(r0, gain)) : 0.0f;
        const float v1 = finite_gain ? (unit ? r1 : __fdiv_rn(r1, gain)) : 0.0f;
        float bmx = fmaxf(fabsf(v0), fabsf(v1));
        for (int d = 4; d; d >>= 1) {
            bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, d, 8));
        }
        int code = lane8 == 0 ? fast_scale_code(bmx) : 0;
        code = __shfl_sync(0xffffffffu, code, 0, 8);
        const float bs = 2.0f*scale_embed(uint8_t(code));
        uint32_t p0 = pack_code(quant_code(v0, bs), lane8);
        uint32_t p1 = pack_code(quant_code(v1, bs), lane8);
        for (int d = 4; d; d >>= 1) {
            p0 |= __shfl_xor_sync(0xffffffffu, p0, d, 8);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, d, 8);
        }
        if (lane8 == 0) {
            packed[size_t(2*kb)*m + row] = p0;
            packed[size_t(2*kb + 1)*m + row] = p1;
            scales[size_t(kb)*m + row] = uint8_t(code);
        }
    }
}

template<typename T, int TILE_M, int TILE_KB>
__global__ void quantize_activation_gather(const T * __restrict__ src, const int32_t * __restrict__ row_map,
                                           const float * __restrict__ partial, int chunks,
                                           uint32_t * __restrict__ packed, uint8_t * __restrict__ scales,
                                           float * __restrict__ row_scale, int m, int k, activation_scales input_scales) {
    static_assert(TILE_M*TILE_KB*8 == 256);
    __shared__ float gain_sh[TILE_M];
    __shared__ uint32_t words_sh[2*TILE_KB][TILE_M];
    __shared__ uint8_t scales_sh[TILE_KB][TILE_M];

    const int tid = threadIdx.x;
    const int row0 = blockIdx.y*TILE_M;
    const int kb0 = blockIdx.x*TILE_KB;
    const int group = tid >> 3;
    const int lane8 = tid & 7;
    const int local_row = group / TILE_KB;
    const int local_kb = group % TILE_KB;
    const int kblocks = k/16;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp < TILE_M) {
        const int row = row0 + warp;
        float mx = 0.0f;
        if (row < m && row_map[row] >= 0) {
            const float * pm = partial + int64_t(row_map[row])*chunks;
            for (int c = lane; c < chunks; c += 32) {
                const float v = pm[c];
                mx = fmaxf(mx, isfinite(v) ? v : __int_as_float(0x7f800000));
            }
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        }
        if (lane == 0) {
            const float g = activation_gain(mx, row < m && row_map[row] >= 0 ? input_scales.get(row) : 0.0f);
            gain_sh[warp] = g;
            if (blockIdx.x == 0 && row < m) {
                row_scale[row] = g;
            }
        }
    }
    __syncthreads();

    const float g = gain_sh[local_row];
    const bool finite_g = isfinite(g);
    const bool unit = g == 1.0f;
    const int row = row0 + local_row;
    const int source_row = row < m ? row_map[row] : -1;
    const int kb = kb0 + local_kb;
    const bool valid = source_row >= 0 && kb < kblocks;
    float v0 = 0.0f;
    float v1 = 0.0f;
    if (valid) {
        const size_t off = size_t(source_row)*k + size_t(kb)*16 + lane8;
        const float r0 = load_activation(src, off);
        const float r1 = load_activation(src, off + 8);
        v0 = finite_g ? (unit ? r0 : __fdiv_rn(r0, g)) : 0.0f;
        v1 = finite_g ? (unit ? r1 : __fdiv_rn(r1, g)) : 0.0f;
    }
    float bmx = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int d = 4; d; d >>= 1) {
        bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, d, 8));
    }
    int code = lane8 == 0 ? fast_scale_code(bmx) : 0;
    code = __shfl_sync(0xffffffffu, code, 0, 8);
    const float bs = 2.0f*scale_embed(uint8_t(code));
    uint32_t p0 = pack_code(quant_code(v0, bs), lane8);
    uint32_t p1 = pack_code(quant_code(v1, bs), lane8);
    #pragma unroll
    for (int d = 4; d; d >>= 1) {
        p0 |= __shfl_xor_sync(0xffffffffu, p0, d, 8);
        p1 |= __shfl_xor_sync(0xffffffffu, p1, d, 8);
    }
    if (lane8 == 0) {
        words_sh[2*local_kb][local_row] = p0;
        words_sh[2*local_kb + 1][local_row] = p1;
        scales_sh[local_kb][local_row] = uint8_t(code);
    }
    __syncthreads();

    constexpr int word_count = 2*TILE_KB*TILE_M;
    for (int i = tid; i < word_count; i += blockDim.x) {
        const int q = i/TILE_M;
        const int r = row0 + i%TILE_M;
        const int wkb = kb0 + q/2;
        if (r < m && wkb < kblocks) {
            packed[(2*wkb + (q & 1))*m + r] = words_sh[q][i%TILE_M];
        }
    }
    constexpr int scale_count = TILE_KB*TILE_M;
    for (int i = tid; i < scale_count; i += blockDim.x) {
        const int srow = row0 + i%TILE_M;
        const int skb = kb0 + i/TILE_M;
        if (srow < m && skb < kblocks) {
            scales[skb*m + srow] = scales_sh[i/TILE_M][i%TILE_M];
        }
    }
}

__global__ void scatter_activation_tokens(const uint32_t * __restrict__ src_words, const uint8_t * __restrict__ src_scales,
                                          const float * __restrict__ src_row_scale, const int32_t * __restrict__ source_row,
                                          uint32_t * __restrict__ dst_words, uint8_t * __restrict__ dst_scales,
                                          float * __restrict__ dst_row_scale, int rows, int tokens, int k) {
    const int row = int(blockIdx.x)*blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const int token = source_row[row];
    if (token < 0) {
        return;
    }
    for (int q = blockIdx.y; q < k/16; q += gridDim.y) {
        dst_words[(2*q)*rows + row] = src_words[(2*q)*tokens + token];
        dst_words[(2*q + 1)*rows + row] = src_words[(2*q + 1)*tokens + token];
        dst_scales[q*rows + row] = src_scales[q*tokens + token];
    }
    if (blockIdx.y == 0) {
        dst_row_scale[row] = src_row_scale[token];
    }
}

template<int Bits>
struct activation_operand {
    using fragment = std::conditional_t<Bits == 16, uint4, uint2>;

    static __device__ __forceinline__ fragment load(const uint32_t * a, int row, int k, int col) {
        return reinterpret_cast<const fragment *>(a)[size_t(row)*(k/8) + col];
    }

    static __device__ __forceinline__ uint4 transform(fragment v) {
        if constexpr (Bits == 16) {
            return v;
        } else {
            uint4 out;
            embed4<false>(v.x, out.x, out.y);
            embed4<false>(v.y, out.z, out.w);
            return out;
        }
    }
};

template<int Bits, typename T>
__global__ void convert_activation_rows(const T * src, const int32_t * map, void * dst, float * gain, int k) {
    const int row = blockIdx.x;
    const int source = map ? map[row] : row;
    float scale = 1.f;
    if constexpr (Bits == 8) {
        float mx = 0.f;
        if (source >= 0) {
            for (int j = threadIdx.x; j < k; j += blockDim.x) {
                mx = fmaxf(mx, fabsf(float(src[size_t(source)*k + j])));
            }
        }
        __shared__ float maxima[8];
        for (int d = 16; d; d >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
        }
        if ((threadIdx.x & 31) == 0) {
            maxima[threadIdx.x/32] = mx;
        }
        __syncthreads();
        mx = maxima[threadIdx.x & 7];
        for (int d = 4; d; d >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
        }
        // embed4 maps each E4M3 value to half at 1/256 of its value.
        scale = mx > 0.f ? fmaxf(__fdiv_rn(mx, 448.f), FLT_MIN) : 1.f;
        if (threadIdx.x == 0) {
            gain[row] = scale*256.f;
        }
    }
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        const float x = source < 0 ? 0.f : float(src[size_t(source)*k + j]);
        if constexpr (Bits == 8) {
            static_cast<uint8_t *>(dst)[size_t(row)*k + j] = ggml_cuda_fp32_to_f8_e4m3(__fdiv_rn(x, scale));
        } else {
            static_cast<half *>(dst)[size_t(row)*k + j] = __float2half_rn(x);
        }
    }
}

template<int Bits>
static void convert_rows(const ggml_tensor * a, const int32_t * map, void * dst, float * gain, int rows, int k, cudaStream_t stream) {
    if (a->type == GGML_TYPE_F32) {
        convert_activation_rows<Bits><<<rows, 256, 0, stream>>>((const float *) a->data, map, dst, gain, k);
    } else {
        convert_activation_rows<Bits><<<rows, 256, 0, stream>>>((const half *) a->data, map, dst, gain, k);
    }
    CUDA_CHECK(cudaGetLastError());
}

template<bool SPLIT, bool Native = false, int Bits = 4>
__global__ void gemm_8x32_direct(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b,
                                 const uint8_t * __restrict__ sa, const uint8_t * __restrict__ sb,
                                 float * __restrict__ c, const float * __restrict__ row_scale,
                                 const float * __restrict__ weight_scale, int m, int n, int k) {
    const int m0 = blockIdx.y*8;
    const int n0 = blockIdx.x*32;
    if (m0 >= m) {
        return;
    }
    const int lane = threadIdx.x;
    const int group = (lane >> 2) & 3;
    const int idx = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int kblocks = k/16;
    int first = 0;
    int last = kblocks;
    if constexpr (SPLIT) {
        first = int((int64_t(kblocks)*blockIdx.z)/gridDim.z);
        last = int((int64_t(kblocks)*(blockIdx.z + 1))/gridDim.z);
        c += size_t(blockIdx.z)*m*n;
    }
    const int mr = m0 + idx;
    const int nr = n0 + group*8 + idx;
    const bool va = mr < m;
    const bool vb = nr < n;
    float acc[8] = {};
    for (int kb = first; kb < last; ++kb) {
        const uint32_t fa = Bits == 4 && va ? fold_scale(sa[kb*m + mr]) : 0;
        const weight_fragment raw_bw = vb ? (Native ? load_native(b, nr, kb, n, k) : load_weight(b, nr, kb, k)) : weight_fragment{};
        const uint32_t fb = Native ? raw_bw.scale*0x00800080u : fold_scale(raw_bw.scale);
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint4 av = !va ? uint4{} : Bits == 4 ? decode_fold(a[(2*kb + w)*m + mr], fa) :
                activation_operand<Bits>::transform(activation_operand<Bits>::load(a, mr, k, 2*kb + w));
            const uint4 bv = Native ? decode_fold(raw_bw.words[w], fb) : w == 0 ? decode_weight_fold<0>(raw_bw, fb) : decode_weight_fold<1>(raw_bw, fb);
            mma884(acc, av.x, av.y, bv.x, bv.y);
            mma884(acc, av.z, av.w, bv.z, bv.w);
        }
    }

    float gain[2] = {};
    const float ws = !SPLIT && weight_scale ? *weight_scale : 1.0f;
    if constexpr (!SPLIT) {
        const int base = (lane & 1) + ((lane & 16) ? 4 : 0);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = m0 + base + 2*j;
            gain[j] = Bits == 16 ? 1.f : row < m ? row_scale[row] : 0.0f;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const int row = m0 + (lane & 1) + (j & 2) + ((lane & 16) ? 4 : 0);
        const int col = n0 + group*8 + (lane & 2) + (j & 4);
        if (row < m && col < n) {
            float2 v = make_float2(acc[j], acc[j + 1]);
            if constexpr (!SPLIT) {
                v.x = ((v.x*128.0f)*gain[(j & 2) >> 1])*ws;
                v.y = ((v.y*128.0f)*gain[(j & 2) >> 1])*ws;
            }
            if ((n & 1) == 0) {
                *reinterpret_cast<float2 *>(c + size_t(row)*n + col) = v;
            } else {
                c[size_t(row)*n + col] = v.x;
                if (col + 1 < n) {
                    c[size_t(row)*n + col + 1] = v.y;
                }
            }
        }
    }
}

template<bool SPLIT, bool Native = false, int Bits = 4>
static void launch_gemm_8x32_direct(const void * a, const void * b, float * out, const float * row_scale,
                                    const float * weight_scale, int m, int n, int k, int splits, cudaStream_t stream) {
    const auto * sa = (const uint8_t *) a + size_t(m)*(k/2);
    const uint8_t * sb = nullptr;
    const dim3 grid((n + 31)/32, (m + 7)/8, splits);
    gemm_8x32_direct<SPLIT, Native, Bits><<<grid, 32, 0, stream>>>(
        (const uint32_t *) a, (const uint32_t *) b, sa, sb, out, row_scale, weight_scale, m, n, k);
}

template<int Bits = 4>
static __device__ __forceinline__ void gemm_8x32_id_body(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b,
                                                         float * __restrict__ c, const float * __restrict__ row_scale,
                                                         const float * __restrict__ weight_scale, int rows, int n, int k,
                                                         const ggml_cuda_mm_id_tile_spec & spec,
                                                         const int32_t * __restrict__ ids_dst, int lane, int n0) {
    const auto * sa = reinterpret_cast<const uint8_t *>(a) + size_t(rows)*(k/2);
    const int group = (lane >> 2) & 3;
    const int idx = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int kblocks = k/16;
    const int m0 = spec.col_low;
    const int mr = m0 + idx;
    const int nr = n0 + group*8 + idx;
    const bool va = mr < spec.col_high;
    const bool vb = nr < n;
    float acc[8] = {};
    for (int kb0 = 0; kb0 < kblocks; kb0 += 4) {
        weight_fragment raw[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            raw[q] = vb ? load_weight(b, nr, kb0 + q, k) : weight_fragment{};
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int kb = kb0 + q;
            const uint32_t fa = Bits == 4 && va ? fold_scale(sa[kb*rows + mr]) : 0;
            const weight_fragment raw_bw = raw[q];
            const uint32_t fb = fold_scale(raw_bw.scale);
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint4 av = !va ? uint4{} : Bits == 4 ? decode_fold(a[(2*kb + w)*rows + mr], fa) :
                    activation_operand<Bits>::transform(activation_operand<Bits>::load(a, mr, k, 2*kb + w));
                const uint4 bv = w == 0 ? decode_weight_fold<0>(raw_bw, fb) : decode_weight_fold<1>(raw_bw, fb);
                mma884(acc, av.x, av.y, bv.x, bv.y);
                mma884(acc, av.z, av.w, bv.z, bv.w);
            }
        }
    }

    const float ws = weight_scale ? *weight_scale : 1.0f;
    float gain[2] = {};
    const int base = (lane & 1) + ((lane & 16) ? 4 : 0);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int row = m0 + base + 2*j;
        gain[j] = Bits == 16 ? 1.f : row < spec.col_high ? row_scale[row] : 0.0f;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const int row = m0 + (lane & 1) + (j & 2) + ((lane & 16) ? 4 : 0);
        const int col = n0 + group*8 + (lane & 2) + (j & 4);
        if (row < spec.col_high && col < n) {
            float2 v = make_float2(acc[j], acc[j + 1]);
            const float g = gain[(j & 2) >> 1];
            v.x = ((v.x*128.0f)*g)*ws;
            v.y = ((v.y*128.0f)*g)*ws;
            const int out_row = ids_dst[row];
            if ((n & 1) == 0) {
                *reinterpret_cast<float2 *>(c + size_t(out_row)*n + col) = v;
            } else {
                c[size_t(out_row)*n + col] = v.x;
                if (col + 1 < n) {
                    c[size_t(out_row)*n + col + 1] = v.y;
                }
            }
        }
    }
}

__global__ void gemm_8x32_id_direct(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b,
                                    float * __restrict__ c, const float * __restrict__ row_scale,
                                    const float * __restrict__ weight_scale, int rows, int n, int k,
                                    const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
                                    const int32_t * __restrict__ ids_dst) {
    const ggml_cuda_mm_id_tile_spec spec = tile_spec[blockIdx.y];
    if (spec.expert < 0 || spec.col_low >= spec.col_high) {
        return;
    }
    b += size_t(spec.expert)*size_t(n)*(k/64)*9;
    weight_scale = weight_scale ? weight_scale + spec.expert : nullptr;
    gemm_8x32_id_body(a, b, c, row_scale, weight_scale, rows, n, k, spec, ids_dst, threadIdx.x, int(blockIdx.x)*32);
}

template<int BM, int BN, int BK, int WM, int WN, int UNROLL, int GROUP_M, bool SPLIT, bool Native = false, int Bits = 4>
struct gemm_tile {
    static constexpr int threads = (BM/(WM*8))*(BN/(WN*32))*32;

    template<int ROWS>
    struct prefetch {
        static constexpr int count = (BK/16)*ROWS;
        static constexpr int slots = (count + threads - 1)/threads;
        uint32_t words[slots][2];
        uint8_t scales[slots];
    };

    template<int ROWS, bool WEIGHT = false>
    static __device__ __forceinline__ void load(const uint32_t * __restrict__ packed, const uint8_t * __restrict__ scales,
                                                prefetch<ROWS> & pf, int row0, int k0, int rows, int k) {
        if (threadIdx.x >= threads) {
            return;
        }
        constexpr int k_tile = BK/16;
        #pragma unroll
        for (int slot = 0; slot < prefetch<ROWS>::slots; ++slot) {
            const int i = threadIdx.x + slot*threads;
            const int row_offset = WEIGHT && !Native ? i/k_tile : i%ROWS;
            const int kb_offset = WEIGHT && !Native ? i%k_tile : i/ROWS;
            const int row = row0 + row_offset;
            const int kb = k0/16 + kb_offset;
            pf.scales[slot] = 0;
            pf.words[slot][0] = 0;
            pf.words[slot][1] = 0;
            if (i < prefetch<ROWS>::count && row < rows && kb < k/16) {
                if constexpr (WEIGHT) {
                    const weight_fragment bw = Native ? load_native(packed, row, kb, rows, k) : load_weight(packed, row, kb, k);
                    pf.scales[slot] = bw.scale;
                    pf.words[slot][0] = bw.words[0];
                    pf.words[slot][1] = bw.words[1];
                } else {
                    pf.scales[slot] = scales[kb*rows + row];
                    pf.words[slot][0] = packed[(2*kb)*rows + row];
                    pf.words[slot][1] = packed[(2*kb + 1)*rows + row];
                }
            }
        }
    }

    static __device__ __forceinline__ int bank_row(int row) {
        return row ^ (((row >> 3) & 1) << 2);
    }

    template<int ROWS, bool SWIZZLE = false, bool WEIGHT = false>
    static __device__ __forceinline__ void commit(const prefetch<ROWS> & pf, uint4 tile[BK/8][ROWS]) {
        if (threadIdx.x >= threads) {
            return;
        }
        constexpr int k_tile = BK/16;
        #pragma unroll
        for (int slot = 0; slot < prefetch<ROWS>::slots; ++slot) {
            const int i = threadIdx.x + slot*threads;
            if (i < prefetch<ROWS>::count) {
                const int row_offset = WEIGHT && !Native ? i/k_tile : i%ROWS;
                const int kb_offset = WEIGHT && !Native ? i%k_tile : i/ROWS;
                const int row = SWIZZLE ? bank_row(row_offset) : row_offset;
                const uint32_t s = WEIGHT && Native ? pf.scales[slot]*0x00800080u : fold_scale(pf.scales[slot]);
                weight_fragment words = weight_fragment{{pf.words[slot][0], pf.words[slot][1]}, pf.scales[slot]};
                if constexpr (WEIGHT && !Native) {
                    tile[2*kb_offset][row] = decode_weight_fold<0>(words, s);
                    tile[2*kb_offset + 1][row] = decode_weight_fold<1>(words, s);
                } else {
                    tile[2*kb_offset][row] = decode_fold(words.words[0], s);
                    tile[2*kb_offset + 1][row] = decode_fold(words.words[1], s);
                }
            }
        }
    }

    using operand = activation_operand<Bits>;
    static constexpr int accesses = (BM*(BK/8) + threads - 1)/threads;
    using activation_tile = std::conditional_t<Bits == 4, prefetch<BM>, typename operand::fragment[accesses]>;

    static __device__ __forceinline__ void load_a(const uint32_t * a, const uint8_t * sa, activation_tile & pa,
                                                 int m0, int k0, int rows, int k) {
        if constexpr (Bits == 4) {
            load<BM>(a, sa, pa, m0, k0, rows, k);
        } else if (threadIdx.x < threads) {
            static_assert(BM*(BK/8) % threads == 0);
            #pragma unroll
            for (int i = 0; i < accesses; ++i) {
                const int idx = threadIdx.x + i*threads;
                const int row = m0 + idx/(BK/8);
                const int col = k0/8 + idx%(BK/8);
                pa[i] = row < rows && col < k/8 ? operand::load(a, row, k, col) : typename operand::fragment{};
            }
        }
    }

    static __device__ __forceinline__ void store_a(const activation_tile & pa, uint4 tile[BK/8][BM]) {
        if constexpr (Bits == 4) {
            commit<BM>(pa, tile);
        } else if (threadIdx.x < threads) {
            #pragma unroll
            for (int i = 0; i < accesses; ++i) {
                const int idx = threadIdx.x + i*threads;
                tile[idx%(BK/8)][idx/(BK/8)] = operand::transform(pa[i]);
            }
        }
    }

    template<bool ID>
    static __device__ __forceinline__ void run_shared(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b,
                               const uint8_t * __restrict__ sa, const uint8_t * __restrict__ sb,
                               float * __restrict__ c, const float * __restrict__ row_scale,
                               const float * __restrict__ weight_scale, int m, int rows, int n, int k,
                               const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
                               const int32_t * __restrict__ ids_dst,
                               uint4 * as_mem, uint4 * bs_mem, float * row_scale_sh, int * row_dst_sh) {
        static_assert(BK % 16 == 0);
        auto (*as)[BM] = reinterpret_cast<uint4 (*)[BM]>(as_mem);
        auto (*bs)[BN] = reinterpret_cast<uint4 (*)[BN]>(bs_mem);
        const bool active = threadIdx.x < threads;
        const ggml_cuda_mm_id_tile_spec spec = ID ? tile_spec[blockIdx.y] : ggml_cuda_mm_id_tile_spec{};
        const int m0 = ID ? spec.col_low : (blockIdx.y*GROUP_M + blockIdx.x % GROUP_M)*BM;
        const int m_hi = ID ? spec.col_high : m;
        const int n0 = ID ? int(blockIdx.x)*BN : (blockIdx.x/GROUP_M)*BN;
        if (m0 >= m_hi || n0 >= n) {
            return;
        }
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int wm = (warp/(BN/(WN*32)))*(WM*8);
        const int wn = (warp % (BN/(WN*32)))*(WN*32);
        const int group = (lane >> 2) & 3;
        const int idx = (lane & 3) + ((lane & 16) ? 4 : 0);
        const int bidx = bank_row(group*8 + idx);
        float acc[WM][WN][8] = {};
        int k_begin = 0;
        int k_end = k;
        if constexpr (SPLIT) {
            const int kt = (k + BK - 1)/BK;
            k_begin = (kt*blockIdx.z/gridDim.z)*BK;
            const int k_limit = (kt*(blockIdx.z + 1)/gridDim.z)*BK;
            k_end = min(k, k_limit);
            c += size_t(blockIdx.z)*m*n;
        }
        activation_tile pa;
        prefetch<BN> pb;
        load_a(a, sa, pa, m0, k_begin, rows, k);
        load<BN, true>(b, sb, pb, n0, k_begin, n, k);
        store_a(pa, as);
        commit<BN, true, true>(pb, bs);
        if constexpr (!SPLIT) {
            for (int r = threadIdx.x; r < BM; r += blockDim.x) {
                const int row = m0 + r;
                row_scale_sh[r] = Bits == 16 ? 1.f : row < m_hi ? row_scale[row] : 0.0f;
                if constexpr (ID) {
                    row_dst_sh[r] = row < m_hi ? ids_dst[row] : 0;
                }
            }
        }
        __syncthreads();
        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            const bool has_next = k0 + BK < k_end;
            if (has_next) {
                load_a(a, sa, pa, m0, k0 + BK, rows, k);
                load<BN, true>(b, sb, pb, n0, k0 + BK, n, k);
            }
            if (active) {
                if constexpr (BK >= 64) {
                #pragma unroll UNROLL
                for (int w = 0; w < BK/8; w += 2) {
                    uint4 ar[WM], br[WN], an[WM];
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) {
                        ar[mi] = as[w][wm + mi*8 + idx];
                    }
                    #pragma unroll
                    for (int ni = 0; ni < WN; ++ni) {
                        br[ni] = bs[w][wn + ni*32 + bidx];
                    }
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) {
                        an[mi] = as[w + 1][wm + mi*8 + idx];
                    }
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        #pragma unroll
                        for (int mi = 0; mi < WM; ++mi) {
                            #pragma unroll
                            for (int ni = 0; ni < WN; ++ni) {
                                mma884(acc[mi][ni], h ? ar[mi].z : ar[mi].x, h ? ar[mi].w : ar[mi].y,
                                       h ? br[ni].z : br[ni].x, h ? br[ni].w : br[ni].y);
                            }
                        }
                    }
                    #pragma unroll
                    for (int ni = 0; ni < WN; ++ni) {
                        br[ni] = bs[w + 1][wn + ni*32 + bidx];
                    }
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        #pragma unroll
                        for (int mi = 0; mi < WM; ++mi) {
                            #pragma unroll
                            for (int ni = 0; ni < WN; ++ni) {
                                mma884(acc[mi][ni], h ? an[mi].z : an[mi].x, h ? an[mi].w : an[mi].y,
                                       h ? br[ni].z : br[ni].x, h ? br[ni].w : br[ni].y);
                            }
                        }
                    }
                }
                } else {
                #pragma unroll UNROLL
                for (int w = 0; w < BK/8; ++w) {
                    uint4 ar[WM], br[WN];
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) {
                        ar[mi] = as[w][wm + mi*8 + idx];
                    }
                    #pragma unroll
                    for (int ni = 0; ni < WN; ++ni) {
                        br[ni] = bs[w][wn + ni*32 + bidx];
                    }
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        #pragma unroll
                        for (int mi = 0; mi < WM; ++mi) {
                            #pragma unroll
                            for (int ni = 0; ni < WN; ++ni) {
                                mma884(acc[mi][ni], h ? ar[mi].z : ar[mi].x, h ? ar[mi].w : ar[mi].y,
                                       h ? br[ni].z : br[ni].x, h ? br[ni].w : br[ni].y);
                            }
                        }
                    }
                }
                }
            }
            if (has_next) {
                __syncthreads();
                store_a(pa, as);
                commit<BN, true, true>(pb, bs);
                __syncthreads();
            }
        }
        const float ws = !SPLIT && weight_scale ? *weight_scale : 1.0f;
        // For even N a full float2 pair always fits when col < n.
        if (active) {
        if ((n & 1) == 0) {
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    #pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        const int row = m0 + wm + mi*8 + (lane & 1) + (j & 2) + ((lane & 16) ? 4 : 0);
                        const int col = n0 + wn + ni*32 + group*8 + (lane & 2) + (j & 4);
                        if (row < m_hi && col < n) {
                            float2 v = make_float2(acc[mi][ni][j], acc[mi][ni][j + 1]);
                            if constexpr (!SPLIT) {
                                const float g = row_scale_sh[wm + mi*8 + (lane & 1) + (j & 2) + ((lane & 16) ? 4 : 0)];
                                v.x = ((v.x*128.0f)*g)*ws;
                                v.y = ((v.y*128.0f)*g)*ws;
                            }
                            const int out_row = ID ? row_dst_sh[wm + mi*8 + (lane & 1) + (j & 2) + ((lane & 16) ? 4 : 0)] : row;
                            *reinterpret_cast<float2 *>(c + out_row*n + col) = v;
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    #pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        const int row = m0 + wm + mi*8 + (lane & 1) + (j & 2) + ((lane & 16) ? 4 : 0);
                        const int col = n0 + wn + ni*32 + group*8 + (lane & 2) + (j & 4);
                        if (row < m_hi && col < n) {
                            const int out_row = ID ? row_dst_sh[wm + mi*8 + (lane & 1) + (j & 2) + ((lane & 16) ? 4 : 0)] : row;
                            const int off = out_row*n + col;
                            float v0 = acc[mi][ni][j], v1 = acc[mi][ni][j + 1];
                            if constexpr (!SPLIT) {
                                const float g = row_scale_sh[wm + mi*8 + (lane & 1) + (j & 2) + ((lane & 16) ? 4 : 0)];
                                v0 = ((v0*128.0f)*g)*ws;
                                v1 = ((v1*128.0f)*g)*ws;
                            }
                            c[off] = v0;
                            if (col + 1 < n) {
                                c[off + 1] = v1;
                            }
                        }
                    }
                }
            }
        }
        }
    }

    template<bool ID>
    static __device__ void run(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b,
                               const uint8_t * __restrict__ sa, const uint8_t * __restrict__ sb,
                               float * __restrict__ c, const float * __restrict__ row_scale,
                               const float * __restrict__ weight_scale, int m, int rows, int n, int k,
                               const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
                               const int32_t * __restrict__ ids_dst) {
        __shared__ uint4 as[BK/8][BM];
        __shared__ uint4 bs[BK/8][BN];
        __shared__ float row_scale_sh[SPLIT ? 1 : BM];
        __shared__ int row_dst_sh[ID ? BM : 1];
        run_shared<ID>(a, b, sa, sb, c, row_scale, weight_scale, m, rows, n, k, tile_spec, ids_dst,
                       as[0], bs[0], row_scale_sh, row_dst_sh);
    }
};

template<int BM, int BN, int BK, int WM, int WN, int UNROLL, int GROUP_M, bool SPLIT, bool Native = false, int Bits = 4>
__global__ void gemm(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b,
                     const uint8_t * __restrict__ sa, const uint8_t * __restrict__ sb,
                     float * __restrict__ c, const float * __restrict__ row_scale,
                     const float * __restrict__ weight_scale, int m, int n, int k) {
    gemm_tile<BM, BN, BK, WM, WN, UNROLL, GROUP_M, SPLIT, Native, Bits>::template run<false>(
        a, b, sa, sb, c, row_scale, weight_scale, m, m, n, k, nullptr, nullptr);
}

template<int MAX_BM>
static constexpr size_t gemm_id_shared_bytes() {
    constexpr int BK = MAX_BM <= 64 ? 32 : 64;
    return size_t((BK/8)*(MAX_BM + 64))*sizeof(uint4) + size_t(MAX_BM)*(sizeof(float) + sizeof(int));
}

template<int BM, int BN, int BK, int WM, int WN, int UNROLL, int Bits>
static __device__ __forceinline__ void gemm_id_shared(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b,
                                                      float * __restrict__ c, const float * __restrict__ row_scale,
                                                      const float * __restrict__ weight_scale, int rows, int n, int k,
                                                      const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
                                                      const int32_t * __restrict__ ids_dst, uint4 * smem) {
    constexpr int as_count = (BK/8)*BM;
    uint4 * as = smem;
    uint4 * bs = as + as_count;
    float * row_scale_sh = reinterpret_cast<float *>(bs + (BK/8)*BN);
    int * row_dst_sh = reinterpret_cast<int *>(row_scale_sh + BM);
    gemm_tile<BM, BN, BK, WM, WN, UNROLL, 1, false, false, Bits>::template run_shared<true>(
        a, b, reinterpret_cast<const uint8_t *>(a) + size_t(rows)*(k/2), nullptr,
        c, row_scale, weight_scale, rows, rows, n, k, tile_spec, ids_dst,
        as, bs, row_scale_sh, row_dst_sh);
}

template<int MAX_BM, int MAX_THREADS, int Bits = 4>
__global__ void gemm_id_dynamic(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b,
                                float * __restrict__ c, const float * __restrict__ row_scale,
                                const float * __restrict__ weight_scale, int rows, int n, int k,
                                const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
                                const int32_t * __restrict__ ids_dst) {
    const ggml_cuda_mm_id_tile_spec spec = tile_spec[blockIdx.y];
    const int tile_rows = spec.col_high - spec.col_low;
    if (spec.expert < 0 || tile_rows <= 0) {
        return;
    }
    b += size_t(spec.expert)*size_t(n)*(k/64)*9;
    weight_scale = weight_scale ? weight_scale + spec.expert : nullptr;
    extern __shared__ uint4 smem[];

    if (tile_rows <= 8) {
        if (threadIdx.x < 64) {
            const int n0 = int(blockIdx.x)*64 + int(threadIdx.x >> 5)*32;
            if (n0 < n) {
                gemm_8x32_id_body<Bits>(a, b, c, row_scale, weight_scale, rows, n, k, spec, ids_dst,
                                  threadIdx.x & 31, n0);
            }
        }
        return;
    }
    if (tile_rows <= 16) {
        gemm_id_shared<16, 64, 32, 2, 2, 4, Bits>(a, b, c, row_scale, weight_scale, rows, n, k, tile_spec, ids_dst, smem);
        return;
    }
    if (tile_rows <= 32) {
        gemm_id_shared<32, 64, 32, 2, 2, 4, Bits>(a, b, c, row_scale, weight_scale, rows, n, k, tile_spec, ids_dst, smem);
        return;
    }
    if (tile_rows <= 64) {
        gemm_id_shared<64, 64, 32, 2, 2, 4, Bits>(a, b, c, row_scale, weight_scale, rows, n, k, tile_spec, ids_dst, smem);
        return;
    }
    if constexpr (MAX_BM >= 128) {
        if (tile_rows <= 128) {
            gemm_id_shared<128, 64, 64, 2, 2, 1, Bits>(a, b, c, row_scale, weight_scale, rows, n, k, tile_spec, ids_dst, smem);
            return;
        }
    }
    if constexpr (MAX_BM >= 192) {
        gemm_id_shared<192, 64, 64, 2, 2, 1, Bits>(a, b, c, row_scale, weight_scale, rows, n, k, tile_spec, ids_dst, smem);
    }
}

// One block per (row, column range) so the row scale is uniform and i/n is not needed.
__global__ void reduce_output_rows(const float * __restrict__ partial, float * __restrict__ dst,
                                   const float * __restrict__ row_scale, const float * __restrict__ weight_scale,
                                   size_t count, int n, int splits) {
    const int row = blockIdx.y;
    const int col = blockIdx.x*blockDim.x + threadIdx.x;
    if (col >= n) {
        return;
    }
    const size_t i = size_t(row)*n + col;
    float sum = partial[i];
    for (int z = 1; z < splits; ++z) {
        sum += partial[size_t(z)*count + i];
    }
    // A_fold = A_quant/G, B_fold = B/128. The graph scale is already a multiplier.
    dst[i] = ((sum*128.0f)*(row_scale ? row_scale[row] : 1.f))*(weight_scale ? *weight_scale : 1.0f);
}

__global__ void reduce_output_flat(const float * __restrict__ partial, float * __restrict__ dst,
                                   const float * __restrict__ row_scale, const float * __restrict__ weight_scale,
                                   size_t count, int n, int splits) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    float sum = partial[i];
    for (int z = 1; z < splits; ++z) {
        sum += partial[size_t(z)*count + i];
    }
    dst[i] = ((sum*128.0f)*row_scale[i/n])*(weight_scale ? *weight_scale : 1.0f);
}

template<int BM, int BN, int BK, int WM, int WN, int UNROLL, int GROUP_M, bool SPLIT, bool Native = false, int Bits = 4>
static void launch_gemm_group(const void * a, const void * b, float * partial, const float * row_scale,
                              const float * weight_scale, int m, int n, int k, int splits, cudaStream_t stream) {
    const auto * sa = (const uint8_t *) a + size_t(m)*(k/2);
    const uint8_t * sb = nullptr;
    const dim3 grid(GROUP_M*((n + BN - 1)/BN), ((m + BM - 1)/BM + GROUP_M - 1)/GROUP_M, splits);
    gemm<BM, BN, BK, WM, WN, UNROLL, GROUP_M, SPLIT, Native, Bits><<<grid, gemm_tile<BM, BN, BK, WM, WN, UNROLL, GROUP_M, SPLIT, Native, Bits>::threads, 0, stream>>>(
        (const uint32_t *) a, (const uint32_t *) b, sa, sb, partial, row_scale, weight_scale, m, n, k);
}

template<int BM, int BN, int BK, int WM, int WN, int UNROLL, bool Native>
void launch_gemm(const void * a, const void * b, float * partial, const float * row_scale, const float * weight_scale,
                 int m, int n, int k, int splits, cudaStream_t stream) {
    const bool grouped = (m + BM - 1)/BM > 1;
    if (splits > 1) {
        if (grouped) {
            launch_gemm_group<BM, BN, BK, WM, WN, UNROLL, 2, true, Native>(a, b, partial, row_scale, weight_scale, m, n, k, splits, stream);
        } else {
            launch_gemm_group<BM, BN, BK, WM, WN, UNROLL, 1, true, Native>(a, b, partial, row_scale, weight_scale, m, n, k, splits, stream);
        }
    } else if (grouped) {
        launch_gemm_group<BM, BN, BK, WM, WN, UNROLL, 2, false, Native>(a, b, partial, row_scale, weight_scale, m, n, k, splits, stream);
    } else {
        launch_gemm_group<BM, BN, BK, WM, WN, UNROLL, 1, false, Native>(a, b, partial, row_scale, weight_scale, m, n, k, splits, stream);
    }
}

} // namespace

struct activation_policy {
    int bits;
    bool single_token;
};

static activation_policy volta_activation() {
    static const activation_policy policy = []() -> activation_policy {
        const char * value = std::getenv("GGML_CUDA_NVFP4_ACTIVATION");
        if (value && !std::strcmp(value, "f16")) {
            return {16, true};
        }
        if (value && !std::strcmp(value, "e4m3")) {
            return {8, true};
        }
        if (value && !std::strcmp(value, "f16-prefill")) {
            return {16, false};
        }
        if (value && !std::strcmp(value, "e4m3-prefill")) {
            return {8, false};
        }
        return {4, value && !std::strcmp(value, "nvfp4")};
    }();
    return policy;
}

bool ggml_cuda_volta_nvfp4_opt_in() {
    static const bool opt_in = [] {
        const char * value = std::getenv("GGML_CUDA_NVFP4_VOLTA");
        return value && std::strcmp(value, "1") == 0;
    }();
    return opt_in;
}

bool ggml_cuda_volta_nvfp4_supported(const ggml_tensor * dst, int cc) {
    if (!dst || !dst->src[0] || !dst->src[1]) {
        return false;
    }
    const ggml_prec prec = ggml_prec_get_src(dst, 1);
    const bool mul_mat    = dst->op == GGML_OP_MUL_MAT;
    const bool mul_mat_id = dst->op == GGML_OP_MUL_MAT_ID;
    if ((prec != GGML_PREC_Q4 && !(prec == GGML_PREC_UNDEFINED && ggml_cuda_volta_nvfp4_opt_in())) || cc != GGML_CUDA_CC_VOLTA ||
            (!mul_mat && !mul_mat_id) || dst->src[5] ||
            dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (mul_mat_id && ggml_get_op_params_i32(dst, GGML_MUL_MAT_ID_EXPERT_OFFSET) > 0) {
        return false;
    }
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * a = dst->src[1];
    const ggml_tensor * ids = mul_mat_id ? dst->src[2] : nullptr;
    if (prec == GGML_PREC_UNDEFINED && !volta_activation().single_token && (mul_mat ? a->ne[1] == 1 : ids && ids->ne[1] == 1)) {
        return false;
    }
    if (w->type != GGML_TYPE_NVFP4 || (a->type != GGML_TYPE_F32 && a->type != GGML_TYPE_F16) ||
            w->view_src || (w->flags & GGML_TENSOR_FLAG_PARAM) || w->op != GGML_OP_NONE || !ggml_is_contiguous(w) || !ggml_is_contiguous(a) || !ggml_is_contiguous(dst) ||
            w->ne[3] != 1 || a->ne[3] != 1 || w->ne[0] != a->ne[0] || dst->ne[0] != w->ne[1]) {
        return false;
    }
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    if (mul_mat) {
        if (w->ne[2] != 1 || a->ne[2] != 1 || dst->ne[1] != a->ne[1]) {
            return false;
        }
        if (scale && (scale->type != GGML_TYPE_F32 || ggml_nelements(scale) != 1 || !ggml_is_contiguous(scale))) {
            return false;
        }
    } else {
        if (!ids || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
                ids->nb[1] % sizeof(int32_t) != 0 || ids->nb[1]/sizeof(int32_t) > INT_MAX ||
                w->ne[2] <= 0 || w->ne[2] > INT_MAX || ids->ne[0] <= 0 || ids->ne[0] >= (1 << 10) ||
                ids->ne[1] <= 0 || ids->ne[1] >= (1 << 22) || ids->ne[0] != dst->ne[1] || ids->ne[1] != dst->ne[2] ||
                (a->ne[1] != 1 && a->ne[1] != dst->ne[1]) || a->ne[2] != dst->ne[2]) {
            return false;
        }
        if (scale && (scale->type != GGML_TYPE_F32 || ggml_nelements(scale) != w->ne[2] || !ggml_is_contiguous(scale))) {
            return false;
        }
    }
    const auto * input_scale = ggml_get_src_scale(dst, 1);
    if (input_scale && (input_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(input_scale) ||
            (!ggml_is_scalar(input_scale) && (!mul_mat_id || ggml_nelements(input_scale) != w->ne[2])))) {
        return false;
    }
    // Bound all index products, launch dimensions and workspace sizes before narrowing.
    const int64_t k = w->ne[0], n = w->ne[1], m = a->ne[1];
    const int64_t rows = mul_mat_id ? ids->ne[0]*ids->ne[1] : m;
    // The packing grid uses one Y slice per 512 K values; keep it inside the launch limit.
    const int64_t max_grouped_tiles = 65535;
    return k > 0 && k % 64 == 0 && k <= 65535*512 && n > 0 && n <= INT_MAX/64 && m > 0 && m <= 65535*8 &&
        rows > 0 && rows <= INT_MAX && rows <= max_grouped_tiles*8 - w->ne[2] &&
        rows <= INT_MAX/k && m <= INT_MAX/k && n <= INT_MAX/k && rows <= INT_MAX/n;
}

void ggml_cuda_volta_nvfp4_repack(const void * src, void * packed, int n, int k, cudaStream_t stream) {
    const size_t count = size_t(n)*(k/16);
    auto * scales = (uint8_t *) packed + size_t(n)*(k/2);
    repack_weights<><<<(count + 255)/256, 256, 0, stream>>>((const block_nvfp4 *) src, (uint32_t *) packed, scales, n, k, n);
    CUDA_CHECK(cudaGetLastError());
}

int ggml_cuda_volta_nvfp4_quant_workspace(ggml_type type, int m, int k) {
    return m*ggml_cuda_volta_nvfp4_quant_chunks(type, m, k);
}

int ggml_cuda_volta_nvfp4_quant_chunks(ggml_type type, int m, int k) {
    const int vec = type == GGML_TYPE_F32 ? 4 : 8;
    return quant_row_plan_for(m, k, vec).chunks;
}

void ggml_cuda_volta_nvfp4_row_max(const void * src, ggml_type type, float * row_max, int m, int k, cudaStream_t stream) {
    const int vec = type == GGML_TYPE_F32 ? 4 : 8;
    const quant_row_plan plan = quant_row_plan_for(m, k, vec);
    if (type == GGML_TYPE_F32) {
        row_abs_max_kernel<float><<<dim3(m, plan.chunks), quant_row_max_threads, 0, stream>>>(
            (const float *) src, row_max, k, plan.chunk, plan.chunks);
    } else {
        GGML_ASSERT(type == GGML_TYPE_F16);
        row_abs_max_kernel<half><<<dim3(m, plan.chunks), quant_row_max_threads, 0, stream>>>(
            (const half *) src, row_max, k, plan.chunk, plan.chunks);
    }
    CUDA_CHECK(cudaGetLastError());
}

template<typename T, int TILE_M, int TILE_KB>
static void launch_quantize_activation(const void * src, const float * row_max, int chunks, void * packed, float * row_scale,
                                       int m, int k, activation_scales input_scales, cudaStream_t stream) {
    auto * scales = (uint8_t *) packed + size_t(m)*(k/2);
    const int kblocks = k/16;
    const dim3 grid((kblocks + TILE_KB - 1)/TILE_KB, (m + TILE_M - 1)/TILE_M);
    quantize_activation<T, TILE_M, TILE_KB><<<grid, 256, 0, stream>>>(
        (const T *) src, row_max, chunks, (uint32_t *) packed, scales, row_scale, m, k, input_scales, m);
}

static void pack_activation(const void * src, ggml_type type, const float * row_max, int chunks,
                               void * packed, float * row_scale, int m, int k, activation_scales input_scales, cudaStream_t stream) {
    if (type == GGML_TYPE_F32) {
        if (m <= 1) {
            launch_quantize_activation<float, 1, 32>(src, row_max, chunks, packed, row_scale, m, k, input_scales, stream);
        } else if (m <= 2) {
            launch_quantize_activation<float, 2, 16>(src, row_max, chunks, packed, row_scale, m, k, input_scales, stream);
        } else if (m <= 4) {
            launch_quantize_activation<float, 4, 8>(src, row_max, chunks, packed, row_scale, m, k, input_scales, stream);
        } else {
            launch_quantize_activation<float, 4, 8>(src, row_max, chunks, packed, row_scale, m, k, input_scales, stream);
        }
    } else {
        GGML_ASSERT(type == GGML_TYPE_F16);
        if (m <= 1) {
            launch_quantize_activation<half, 1, 32>(src, row_max, chunks, packed, row_scale, m, k, input_scales, stream);
        } else if (m <= 2) {
            launch_quantize_activation<half, 2, 16>(src, row_max, chunks, packed, row_scale, m, k, input_scales, stream);
        } else if (m <= 4) {
            launch_quantize_activation<half, 4, 8>(src, row_max, chunks, packed, row_scale, m, k, input_scales, stream);
        } else {
            launch_quantize_activation<half, 4, 8>(src, row_max, chunks, packed, row_scale, m, k, input_scales, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

static void quantize_activation_cuda(const void * src, ggml_type type, void * packed, float * row_scale,
                                   float * row_max, int m, int k, activation_scales input_scales, cudaStream_t stream) {
    if (m <= 8 && k <= 16384) {
        auto * scales = (uint8_t *) packed + size_t(m)*(k/2);
        if (type == GGML_TYPE_F32) {
            quantize_activation_fused<float><<<dim3(m, (k + 511)/512), 256, 0, stream>>>(
                (const float *) src, (uint32_t *) packed, scales, row_scale, m, k, input_scales);
        } else {
            GGML_ASSERT(type == GGML_TYPE_F16);
            quantize_activation_fused<half><<<dim3(m, (k + 511)/512), 256, 0, stream>>>(
                (const half *) src, (uint32_t *) packed, scales, row_scale, m, k, input_scales);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int chunks = ggml_cuda_volta_nvfp4_quant_chunks(type, m, k);
    ggml_cuda_volta_nvfp4_row_max(src, type, row_max, m, k, stream);
    pack_activation(src, type, row_max, chunks, packed, row_scale, m, k, input_scales, stream);
}

void ggml_cuda_volta_nvfp4_pack(const void * src, ggml_type type, const float * row_max, int chunks,
                               void * packed, float * row_scale, int m, int k, cudaStream_t stream) {
    pack_activation(src, type, row_max, chunks, packed, row_scale, m, k, {}, stream);
}

void ggml_cuda_volta_nvfp4_quantize(const void * src, ggml_type type, void * packed, float * row_scale,
                                   float * row_max, int m, int k, cudaStream_t stream) {
    quantize_activation_cuda(src, type, packed, row_scale, row_max, m, k, {}, stream);
}

template<typename T, int TILE_M, int TILE_KB>
static void launch_quantize_activation_gather(const void * src, const int32_t * row_map, const float * row_max,
                                              int chunks, void * packed, float * row_scale, int m, int k,
                                              activation_scales input_scales, cudaStream_t stream) {
    auto * scales = (uint8_t *) packed + size_t(m)*(k/2);
    const int kblocks = k/16;
    const dim3 grid((kblocks + TILE_KB - 1)/TILE_KB, (m + TILE_M - 1)/TILE_M);
    quantize_activation_gather<T, TILE_M, TILE_KB><<<grid, 256, 0, stream>>>(
        (const T *) src, row_map, row_max, chunks, (uint32_t *) packed, scales, row_scale, m, k, input_scales);
}

static void quantize_activation_gather_cuda(const void * src, ggml_type type, const int32_t * row_map,
                                            void * packed, float * row_scale, float * row_max, int m, int source_rows, int k,
                                            activation_scales input_scales, cudaStream_t stream) {
    if (m <= 8 && k <= 16384) {
        auto * scales = (uint8_t *) packed + size_t(m)*(k/2);
        if (type == GGML_TYPE_F32) {
            quantize_activation_fused_gather<float><<<dim3(m, (k + 511)/512), 256, 0, stream>>>(
                (const float *) src, row_map, (uint32_t *) packed, scales, row_scale, m, k, input_scales);
        } else {
            GGML_ASSERT(type == GGML_TYPE_F16);
            quantize_activation_fused_gather<half><<<dim3(m, (k + 511)/512), 256, 0, stream>>>(
                (const half *) src, row_map, (uint32_t *) packed, scales, row_scale, m, k, input_scales);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int vec = type == GGML_TYPE_F32 ? 4 : 8;
    const quant_row_plan plan = quant_row_plan_for(m, k, vec);
    // Broadcast experts share the source row maximum but can have different calibration scales.
    if (type == GGML_TYPE_F32) {
        row_abs_max_kernel<float><<<dim3(source_rows, plan.chunks), quant_row_max_threads, 0, stream>>>(
            (const float *) src, row_max, k, plan.chunk, plan.chunks);
    } else {
        row_abs_max_kernel<half><<<dim3(source_rows, plan.chunks), quant_row_max_threads, 0, stream>>>(
            (const half *) src, row_max, k, plan.chunk, plan.chunks);
    }
    if (type == GGML_TYPE_F32) {
        if (m <= 1) {
            launch_quantize_activation_gather<float, 1, 32>(src, row_map, row_max, plan.chunks, packed, row_scale, m, k, input_scales, stream);
        } else if (m <= 2) {
            launch_quantize_activation_gather<float, 2, 16>(src, row_map, row_max, plan.chunks, packed, row_scale, m, k, input_scales, stream);
        } else {
            launch_quantize_activation_gather<float, 4, 8>(src, row_map, row_max, plan.chunks, packed, row_scale, m, k, input_scales, stream);
        }
    } else {
        if (m <= 1) {
            launch_quantize_activation_gather<half, 1, 32>(src, row_map, row_max, plan.chunks, packed, row_scale, m, k, input_scales, stream);
        } else if (m <= 2) {
            launch_quantize_activation_gather<half, 2, 16>(src, row_map, row_max, plan.chunks, packed, row_scale, m, k, input_scales, stream);
        } else {
            launch_quantize_activation_gather<half, 4, 8>(src, row_map, row_max, plan.chunks, packed, row_scale, m, k, input_scales, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

static void scatter_activation_tokens_cuda(const void * src_words, const void * src_scales, const float * src_row_scale,
                                           const int32_t * source_row, void * dst_words, float * dst_row_scale,
                                           int rows, int tokens, int k, cudaStream_t stream) {
    auto * dst_scales = (uint8_t *) dst_words + size_t(rows)*(k/2);
    const dim3 grid((rows + 127)/128, rows >= 512 ? std::min(65535, (k + 255)/256) : 1);
    scatter_activation_tokens<<<grid, 128, 0, stream>>>(
        (const uint32_t *) src_words, (const uint8_t *) src_scales, src_row_scale, source_row,
        (uint32_t *) dst_words, dst_scales, dst_row_scale, rows, tokens, k);
    CUDA_CHECK(cudaGetLastError());
}

int ggml_cuda_volta_nvfp4_mmid_tile(int rows, int experts) {
    if (rows <= 8) {
        return 8;
    }
    // Select the shared-memory and thread budget; the kernel picks the tile for each expert slice.
    const int rows_per_expert = (rows + experts - 1)/experts;
    return rows_per_expert <= 64 ? 64 : rows_per_expert <= 128 ? 128 : 192;
}

int ggml_cuda_volta_nvfp4_splits(int m, int n, int k, int nsm) {
    int splits = 1;
    if (m <= 128) {
        // Split-K trades a partial buffer and a reduction launch for more CTAs.
        // Small M cannot fill the GPU from M/N tiles alone; larger N and K need fewer splits.
        int shape = 32;
        if (m == 1) {
            int scale = 1;
            while (int64_t(scale)*scale*4096 < n) {
                ++scale;
            }
            const int target = 128*scale;
            shape = 1;
            while (shape < 32 && int64_t(shape)*target < k) {
                shape <<= 1;
            }
        }
        const int mcap = m == 1 ? 32 : m < 8 ? 16 : m <= 16 ? 12 : m <= 32 ? 10 : m <= 64 ? 5 : 4;
        splits = std::min(shape, mcap);
        const int bm = m <= 8 ? 8 : m <= 16 ? 16 : m <= 32 ? 32 : 64;
        const int bn = m <= 8 ? 32 : 64;
        const int64_t tiles = int64_t((m + bm - 1)/bm)*((n + bn - 1)/bn);
        // Cap CTA waves as well as storage. The V100 candidates stay below 256 CTAs per SM.
        const int64_t cta_limit = int64_t(std::max(1, nsm))*256;
        splits = int(std::min<int64_t>(splits, std::max<int64_t>(1, cta_limit/tiles)));
        // Cap reduction traffic at 8 MiB of partials.
        const int64_t count = int64_t(m)*n;
        splits = std::min(splits, int((8*1024*1024)/(count*int64_t(sizeof(float)))));
    }
    // Each partition must keep at least one 32-wide K step.
    return std::max(1, std::min(splits, k/32));
}

template<bool Native>
static void launch_dense(const void * a, const void * b, float * out, const float * row_scale,
                                       const float * weight_scale, int m, int n, int k, int splits, cudaStream_t stream) {
    if (m <= 8) {
        if (splits > 1) {
            launch_gemm_8x32_direct<true, Native>(a, b, out, row_scale, weight_scale, m, n, k, splits, stream);
        } else {
            launch_gemm_8x32_direct<false, Native>(a, b, out, row_scale, weight_scale, m, n, k, splits, stream);
        }
    } else if (m <= 16) {
        launch_gemm<16, 64, 32, 2, 2, 4, Native>(a, b, out, row_scale, weight_scale, m, n, k, splits, stream);
    } else if (m <= 32) {
        launch_gemm<32, 64, 32, 2, 2, 4, Native>(a, b, out, row_scale, weight_scale, m, n, k, splits, stream);
    } else if (m <= 128) {
        launch_gemm<64, 64, 32, 2, 2, 4, Native>(a, b, out, row_scale, weight_scale, m, n, k, splits, stream);
    } else if (m <= 1024) {
        GGML_ASSERT(splits == 1);
        launch_gemm<128, 64, 64, 2, 2, 1, Native>(a, b, out, row_scale, weight_scale, m, n, k, splits, stream);
    } else {
        GGML_ASSERT(splits == 1);
        launch_gemm<192, 64, 64, 2, 2, 1, Native>(a, b, out, row_scale, weight_scale, m, n, k, splits, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_volta_nvfp4_gemm_kernel(const void * a, const void * b, float * out, const float * row_scale,
                                       const float * weight_scale, int m, int n, int k, int splits, cudaStream_t stream) {
    launch_dense<false>(a,b,out,row_scale,weight_scale,m,n,k,splits,stream);
}

template<int Bits = 4>
static void ggml_cuda_volta_nvfp4_gemm_id_kernel(const void * a, const void * b, float * out,
                                                 const float * row_scale, const float * weight_scale,
                                                 int rows, int n, int k, int tile_m, int ntj,
                                                 const ggml_cuda_mm_id_tile_spec * tile_spec,
                                                 const int32_t * ids_dst, cudaStream_t stream) {
    if (Bits == 4 && tile_m <= 8) {
        const dim3 grid((n + 31)/32, ntj, 1);
        gemm_8x32_id_direct<<<grid, 32, 0, stream>>>(
            (const uint32_t *) a, (const uint32_t *) b, out, row_scale, weight_scale, rows, n, k, tile_spec, ids_dst);
    } else if (tile_m <= 64) {
        gemm_id_dynamic<64, 128, Bits><<<dim3((n + 63)/64, ntj, 1), 128, gemm_id_shared_bytes<64>(), stream>>>(
            (const uint32_t *) a, (const uint32_t *) b, out, row_scale, weight_scale, rows, n, k, tile_spec, ids_dst);
    } else if (tile_m <= 128) {
        gemm_id_dynamic<128, 256, Bits><<<dim3((n + 63)/64, ntj, 1), 256, gemm_id_shared_bytes<128>(), stream>>>(
            (const uint32_t *) a, (const uint32_t *) b, out, row_scale, weight_scale, rows, n, k, tile_spec, ids_dst);
    } else {
        gemm_id_dynamic<192, 384, Bits><<<dim3((n + 63)/64, ntj, 1), 384, gemm_id_shared_bytes<192>(), stream>>>(
            (const uint32_t *) a, (const uint32_t *) b, out, row_scale, weight_scale, rows, n, k, tile_spec, ids_dst);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_volta_nvfp4_reduce(const float * partial, float * dst, const float * row_scale, const float * weight_scale,
                                 int m, int n, int splits, cudaStream_t stream) {
    const size_t count = size_t(m)*n;
    if (m <= 65535) {
        reduce_output_rows<<<dim3((n + 255)/256, m), 256, 0, stream>>>(
            partial, dst, row_scale, weight_scale, count, n, splits);
    } else {
        reduce_output_flat<<<(count + 255)/256, 256, 0, stream>>>(
            partial, dst, row_scale, weight_scale, count, n, splits);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_volta_nvfp4_gemm(const void * a, const void * b, const float * row_scale, const float * weight_scale,
                               float * dst, float * partial, int m, int n, int k, int splits, cudaStream_t stream) {
    ggml_cuda_volta_nvfp4_gemm_kernel(a, b, splits > 1 ? partial : dst, row_scale, weight_scale, m, n, k, splits, stream);
    if (splits > 1) {
        ggml_cuda_volta_nvfp4_reduce(partial, dst, row_scale, weight_scale, m, n, splits, stream);
    }
}

#ifdef GGML_CUDA_VOLTA_FP4
template<typename T, bool Warp8>
static void pack_prefold(const ggml_tensor * a, uint8_t * aq, float * gain, float * maxima, int m, int mp, int k,
                         activation_scales input, cudaStream_t stream) {
    ggml_cuda_volta_nvfp4_row_max(a->data, a->type, maxima, m, k, stream);
    const int chunks = ggml_cuda_volta_nvfp4_quant_chunks(a->type, m, k);
    quantize_activation<T,8,4,true,Warp8><<<dim3(k/64,(mp+7)/8),256,0,stream>>>(
        (const T *) a->data, maxima, chunks, (uint32_t *) aq, aq + size_t(mp)*(k/2), gain, m, k, input, mp);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_volta_fp4_prepare(const void * raw, void * dst, int n, int k, int stride, bool warp, cudaStream_t stream) {
    GGML_ASSERT(!warp || stride == n);
    const size_t blocks = size_t(stride)*(k/16);
    auto repack = warp ? repack_weights<true,true> : repack_weights<true,false>;
    repack<<<(blocks+255)/256,256,0,stream>>>((const block_nvfp4 *) raw, (uint32_t *) dst,
        (uint8_t *) dst + blocks*8, n, k, stride, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void restore_weights(const uint32_t * src, block_nvfp4 * dst, int n, int k) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n*(k/16)) {
        return;
    }
    const auto f = load_native(src, i/(k/16), i%(k/16), n, k);
    dst[i/4].d[i%4] = volta_fp4::unfold(f.scale);
    auto * q = (uint32_t *) (dst[i/4].qs + 8*(i%4));
    q[0] = volta_fp4::unpack4(f.words[0]) | (volta_fp4::unpack4(f.words[1]) << 4);
    q[1] = volta_fp4::unpack4(__brev(f.words[0])) | (volta_fp4::unpack4(__brev(f.words[1])) << 4);
}

bool ggml_cuda_volta_fp4_convert(void * data, int n, int k, bool reverse, cudaStream_t stream) {
    const int stride = reverse ? n : volta_fp4_stride(n);
    const size_t blocks = size_t(stride)*(k/16);
    uint8_t * scratch = nullptr;
    auto status = cudaMalloc(&scratch, blocks*9 + sizeof(unsigned));
    if (!reverse && status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return false;
    }
    CUDA_CHECK(status);
    unsigned invalid = 0;
    if (reverse) {
        restore_weights<<<(blocks+255)/256,256,0,stream>>>((const uint32_t *) data,(block_nvfp4 *) scratch,n,k);
    } else {
        auto * flag = (unsigned *) (scratch + blocks*9);
        CUDA_CHECK(cudaMemsetAsync(flag,0,sizeof(unsigned),stream));
        auto pack = stride == n ? repack_weights<true,true> : repack_weights<true,false>;
        pack<<<(blocks+255)/256,256,0,stream>>>((const block_nvfp4 *) data,(uint32_t *) scratch,
            scratch + blocks*8,n,k,stride,flag);
        CUDA_CHECK(cudaMemcpyAsync(&invalid,flag,sizeof(unsigned),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CUDA_CHECK(cudaGetLastError());
    if (!invalid) {
        CUDA_CHECK(cudaMemcpyAsync(data,scratch,blocks*9,cudaMemcpyDeviceToDevice,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CUDA_CHECK(cudaFree(scratch));
    return !invalid;
}

static bool mul_prefold(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const void * weights,
                        int m, int n, int k, fp4_layout layout) {
    const bool warp = layout == fp4_layout::warp8;
    const bool padded = warp || layout == fp4_layout::padded;
    const int mp = padded ? volta_fp4_stride(m) : m;
    const int np = padded ? volta_fp4_stride(n) : n;
    const auto * a = dst->src[1];
    const auto * input = ggml_get_src_scale(dst, 1);
    const auto * weight = ggml_get_src_scale(dst, 0);
    const size_t blocks = size_t(np)*(k/16);
    const auto mode = ggml_cuda_volta_fp4_mode();
    const bool cached = mode == volta_fp4_mode::cache || (mode == volta_fp4_mode::automatic && ggml_cuda_volta_nvfp4_opt_in());
    const void * packed = cached ? ggml_cuda_volta_fp4_cached(dst->src[0], warp) : nullptr;
    if (cached && !packed) {
        return false;
    }
    ggml_cuda_pool_alloc<uint8_t> b(ctx.pool());
    if (!packed) {
        b.alloc(blocks*9);
        ggml_cuda_volta_fp4_prepare(weights, b.get(), n, k, np, warp, ctx.stream());
        packed = b.get();
    }
    ggml_cuda_pool_alloc<uint8_t> aq(ctx.pool(), size_t(mp)*(k/16)*9);
    ggml_cuda_pool_alloc<float> gain(ctx.pool(), m);
    ggml_cuda_pool_alloc<float> maxima(ctx.pool(), ggml_cuda_volta_nvfp4_quant_workspace(a->type,m,k));
    auto pack = a->type == GGML_TYPE_F32 ? (warp ? pack_prefold<float,true> : pack_prefold<float,false>)
                                         : (warp ? pack_prefold<half,true> : pack_prefold<half,false>);
    pack(a,aq.get(),gain.get(),maxima.get(),m,mp,k,{input ? (const float *) input->data : nullptr},ctx.stream());
    CUDA_CHECK(volta_fp4_launch(layout,aq.get(),packed,(float *) dst->data,gain.get(),
        weight ? (const float *) weight->data : nullptr,m,n,k,ctx.stream()));
    return true;
}
#endif

template<int Bits>
static void mul_wide(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const void * weights, int m, int n, int k) {
    const auto * a = dst->src[1];
    const auto * scale = ggml_get_src_scale(dst, 0);
    const float * ws = scale ? (const float *) scale->data : nullptr;
    auto * out = (float *) dst->data;
    const auto stream = ctx.stream();
    ggml_cuda_pool_alloc<float> gain(ctx.pool());
    ggml_cuda_pool_alloc<uint8_t> converted(ctx.pool());
    if constexpr (Bits == 8) {
        gain.alloc(m);
    }
    const void * data = a->data;
    if (Bits != 16 || a->type != GGML_TYPE_F16 || uintptr_t(data)%16) {
        converted.alloc(size_t(m)*k*(Bits/8));
        convert_rows<Bits>(a, nullptr, converted.get(), gain.get(), m, k, stream);
        data = converted.get();
    }
    bool native = false;
#ifdef GGML_CUDA_VOLTA_FP4
    const bool warp = n%128 == 0;
    native = ggml_cuda_volta_fp4_cached(dst->src[0], warp) != nullptr;
    if (native && m >= 128 && m <= 65535*8 - 127 && n <= 65535*128 && uintptr_t(out)%16 == 0) {
        CUDA_CHECK(volta_fp4_launch(warp ? fp4_layout::warp8 : fp4_layout::padded,
                                    data, weights, out, gain.get(), ws, m, n, k, stream, Bits));
        return;
    }
#endif
    const int splits = ggml_cuda_volta_nvfp4_splits(m, n, k, ggml_cuda_info().devices[ctx.device].nsm);
    ggml_cuda_pool_alloc<float> partial(ctx.pool());
    if (splits > 1) {
        partial.alloc(size_t(m)*n*splits);
        if (m <= 8) {
            auto launch = native ? launch_gemm_8x32_direct<true, true, Bits> : launch_gemm_8x32_direct<true, false, Bits>;
            launch(data, weights, partial.get(), gain.get(), ws, m, n, k, splits, stream);
        } else {
            auto launch = native ? launch_gemm_group<32, 64, 32, 2, 2, 4, 1, true, true, Bits> :
                                   launch_gemm_group<32, 64, 32, 2, 2, 4, 1, true, false, Bits>;
            launch(data, weights, partial.get(), gain.get(), ws, m, n, k, splits, stream);
        }
        ggml_cuda_volta_nvfp4_reduce(partial.get(), out, gain.get(), ws, m, n, splits, stream);
    } else {
        auto launch = native ? launch_gemm_group<64, 64, 32, 2, 2, 4, 2, false, true, Bits> :
                               launch_gemm_group<64, 64, 32, 2, 2, 4, 2, false, false, Bits>;
        launch(data, weights, out, gain.get(), ws, m, n, k, 1, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_volta_nvfp4(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const void * weights) {
    const auto * w = dst->src[0];
    const auto * a = dst->src[1];
    const int m = a->ne[1], n = w->ne[1], k = w->ne[0];
    if (ggml_prec_get_src(dst, 1) == GGML_PREC_UNDEFINED && volta_activation().bits != 4) {
        auto launch = volta_activation().bits == 8 ? mul_wide<8> : mul_wide<16>;
        launch(ctx, dst, weights, m, n, k);
        return;
    }
#ifdef GGML_CUDA_VOLTA_FP4
    const auto mode = ggml_cuda_volta_fp4_mode();
    // Small direct GEMMs can use split K, which changes the reduction order.
    const int min_m = mode == volta_fp4_mode::automatic ? 512 : 128;
    if (mode != volta_fp4_mode::direct && m >= min_m && m <= 65535*8 - 127 &&
            n % 4 == 0 && n >= 128 && n <= 65535*128 && uintptr_t(dst->data) % 16 == 0) {
        // A cached weight has one physical layout for all prompt lengths.
        const bool warp = n % 128 == 0 && (mode != volta_fp4_mode::pack || m % 128 == 0);
        const auto layout = mode == volta_fp4_mode::r2p ? (n % 128 ? fp4_layout::general : fp4_layout::tail) :
            (warp ? fp4_layout::warp8 : fp4_layout::padded);
        if (mul_prefold(ctx, dst, weights, m, n, k, layout)) {
            return;
        }
    }
#endif
    const int splits = ggml_cuda_volta_nvfp4_splits(m, n, k, ggml_cuda_info().devices[ctx.device].nsm);
    ggml_cuda_pool_alloc<uint8_t> aq(ctx.pool(), size_t(m)*(k/16)*9);
    ggml_cuda_pool_alloc<float> scales(ctx.pool(), m);
    ggml_cuda_pool_alloc<float> row_max(ctx.pool(), ggml_cuda_volta_nvfp4_quant_workspace(a->type, m, k));
    ggml_cuda_pool_alloc<float> partial(ctx.pool());
    if (splits > 1) {
        partial.alloc(size_t(m)*n*splits);
    }
    const auto * input_scale = ggml_get_src_scale(dst, 1);
    quantize_activation_cuda(a->data, a->type, aq.get(), scales.get(), row_max.get(), m, k,
        {input_scale ? static_cast<const float *>(input_scale->data) : nullptr}, ctx.stream());
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
#ifdef GGML_CUDA_VOLTA_FP4
    if (ggml_cuda_volta_fp4_cached(w, n % 128 == 0)) {
        auto * out = (float *) dst->data;
        const auto * gain = scale ? (const float *) scale->data : nullptr;
        launch_dense<true>(aq.get(), weights, splits > 1 ? partial.get() : out, scales.get(), gain, m,n,k,splits,ctx.stream());
        if (splits > 1) {
            ggml_cuda_volta_nvfp4_reduce(partial.get(),out,scales.get(),gain,m,n,splits,ctx.stream());
        }
        return;
    }
#endif
    ggml_cuda_volta_nvfp4_gemm(aq.get(), weights, scales.get(), scale ? (const float *) scale->data : nullptr,
                             (float *) dst->data, partial.get(), m, n, k, splits, ctx.stream());
}

void ggml_cuda_mul_mat_id_volta_nvfp4(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const void * weights) {
    const auto * w    = dst->src[0];
    const auto * a    = dst->src[1];
    const auto * ids  = dst->src[2];
    const int experts = int(w->ne[2]);
    const int used    = int(ids->ne[0]);
    const int tokens  = int(ids->ne[1]);
    const int rows    = used*tokens;
    const int n       = int(w->ne[1]);
    const int k       = int(w->ne[0]);
    const int tile_m = ggml_cuda_volta_nvfp4_mmid_tile(rows, experts);
    const int ntj = (rows + tile_m - 1)/tile_m + experts;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), rows);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);
    CUDA_CHECK(cudaMemsetAsync(ids_src1.get(), 0xff, size_t(rows)*sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, size_t(ntj)*sizeof(ggml_cuda_mm_id_tile_spec), stream));

    const int si1  = int(ids->nb[1] / sizeof(int32_t));
    const int sis1 = int(a->nb[2] / a->nb[1]);
    ggml_cuda_launch_mm_ids_helper(static_cast<const int32_t *>(ids->data), ids_src1.get(), ids_dst.get(), tile_spec.get(),
        experts, tokens, used, int(a->ne[1]), tile_m, si1, sis1, /*write_inverse =*/ false,
        static_cast<float *>(dst->data), n, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float), stream);
    CUDA_CHECK(cudaGetLastError());

    if (ggml_prec_get_src(dst, 1) == GGML_PREC_UNDEFINED && volta_activation().bits != 4) {
        const int bits = volta_activation().bits;
        ggml_cuda_pool_alloc<uint8_t> data(ctx.pool(), size_t(rows)*k*(bits/8));
        ggml_cuda_pool_alloc<float> gain(ctx.pool());
        if (bits == 8) {
            gain.alloc(rows);
        }
        const auto * scale = ggml_get_src_scale(dst, 0);
        auto convert = bits == 8 ? convert_rows<8> : convert_rows<16>;
        convert(a, ids_src1.get(), data.get(), gain.get(), rows, k, stream);
        auto launch = bits == 8 ? ggml_cuda_volta_nvfp4_gemm_id_kernel<8> : ggml_cuda_volta_nvfp4_gemm_id_kernel<16>;
        launch(data.get(), weights, (float *) dst->data, gain.get(), scale ? (const float *) scale->data : nullptr,
               rows, n, k, tile_m, ntj, tile_spec.get(), ids_dst.get(), stream);
        return;
    }

    const size_t packed_bytes = size_t(rows)*(k/16)*9;
    ggml_cuda_pool_alloc<uint8_t> aq(ctx.pool(), packed_bytes);
    ggml_cuda_pool_alloc<float> scales(ctx.pool(), rows);
    ggml_cuda_pool_alloc<float> row_max(ctx.pool(), ggml_cuda_volta_nvfp4_quant_workspace(a->type, rows, k));
    const auto * input_scale = ggml_get_src_scale(dst, 1);
    activation_scales input_scales{input_scale ? static_cast<const float *>(input_scale->data) : nullptr};
    if (input_scale && !ggml_is_scalar(input_scale)) {
        input_scales = {input_scales.values, static_cast<const int32_t *>(ids->data), ids_dst.get(), used, si1};
    }
    if (a->ne[1] == 1 && used > 1 && !input_scales.experts) {
        const size_t token_packed_bytes = size_t(tokens)*(k/16)*9;
        ggml_cuda_pool_alloc<uint8_t> token_q(ctx.pool(), token_packed_bytes);
        ggml_cuda_pool_alloc<float> token_scales(ctx.pool(), tokens);
        ggml_cuda_pool_alloc<float> token_row_max(ctx.pool(), ggml_cuda_volta_nvfp4_quant_workspace(a->type, tokens, k));
        quantize_activation_cuda(a->data, a->type, token_q.get(), token_scales.get(), token_row_max.get(), tokens, k, input_scales, stream);
        auto * token_q_scales = token_q.get() + size_t(tokens)*(k/2);
        scatter_activation_tokens_cuda(token_q.get(), token_q_scales, token_scales.get(), ids_src1.get(), aq.get(), scales.get(),
                                      rows, tokens, k, stream);
    } else {
        quantize_activation_gather_cuda(a->data, a->type, ids_src1.get(), aq.get(), scales.get(), row_max.get(), rows, tokens*int(a->ne[1]), k, input_scales, stream);
    }

    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    ggml_cuda_volta_nvfp4_gemm_id_kernel(aq.get(), weights, static_cast<float *>(dst->data), scales.get(),
        scale ? static_cast<const float *>(scale->data) : nullptr, rows, n, k, tile_m, ntj, tile_spec.get(), ids_dst.get(), stream);
}

#else
bool ggml_cuda_volta_nvfp4_supported(const ggml_tensor *, int) { return false; }
void ggml_cuda_volta_nvfp4_repack(const void *, void *, int, int, cudaStream_t) { GGML_ABORT("Volta requires CUDA"); }
int ggml_cuda_volta_nvfp4_quant_workspace(ggml_type, int, int) { GGML_ABORT("Volta requires CUDA"); }
int ggml_cuda_volta_nvfp4_quant_chunks(ggml_type, int, int) { GGML_ABORT("Volta requires CUDA"); }
void ggml_cuda_volta_nvfp4_row_max(const void *, ggml_type, float *, int, int, cudaStream_t) { GGML_ABORT("Volta requires CUDA"); }
void ggml_cuda_volta_nvfp4_pack(const void *, ggml_type, const float *, int, void *, float *, int, int, cudaStream_t) { GGML_ABORT("Volta requires CUDA"); }
void ggml_cuda_volta_nvfp4_quantize(const void *, ggml_type, void *, float *, float *, int, int, cudaStream_t) { GGML_ABORT("Volta requires CUDA"); }
int ggml_cuda_volta_nvfp4_splits(int, int, int, int) { GGML_ABORT("Volta requires CUDA"); }
void ggml_cuda_volta_nvfp4_gemm_kernel(const void *, const void *, float *, const float *, const float *, int, int, int, int, cudaStream_t) { GGML_ABORT("Volta requires CUDA"); }
void ggml_cuda_volta_nvfp4_reduce(const float *, float *, const float *, const float *, int, int, int, cudaStream_t) { GGML_ABORT("Volta requires CUDA"); }
void ggml_cuda_volta_nvfp4_gemm(const void *, const void *, const float *, const float *, float *, float *, int, int, int, int, cudaStream_t) { GGML_ABORT("Volta requires CUDA"); }
void ggml_cuda_mul_mat_volta_nvfp4(ggml_backend_cuda_context &, const ggml_tensor *, const void *) { GGML_ABORT("Volta requires CUDA"); }
void ggml_cuda_mul_mat_id_volta_nvfp4(ggml_backend_cuda_context &, const ggml_tensor *, const void *) { GGML_ABORT("Volta requires CUDA"); }
#endif
