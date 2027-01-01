#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <climits>
#include <cstdint>

namespace bada_direct {

// Two 16-word code planes and four words of raw scales.
static constexpr unsigned words_per_tile = 36;

static __device__ __forceinline__ uint32_t scale_pair(uint8_t code) {
    const uint32_t value = code == 127 ? 0 : code & 127;
    uint32_t result;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(result) : "r"(value*0x00800080u), "r"(0x74007400u));
    return result;
}

static __device__ __forceinline__ uint32_t multiply(uint32_t value, uint32_t scale) {
    uint32_t result;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(result) : "r"(value), "r"(scale));
    return result;
}

static __device__ __forceinline__ uint4 decode_word(uint32_t word, uint32_t scale0, uint32_t scale1) {
    const uint32_t mask = 0x8e008e00u;
    const uint32_t reverse = __brev(word);
    return {multiply(word & mask, scale0), multiply(__byte_perm(word, 0u, 0x2404) & mask, scale0),
            multiply(reverse & mask, scale1), multiply((reverse << 8) & mask, scale1)};
}

static __device__ __forceinline__ uint32_t encode_four(uint32_t word) {
    const uint32_t fields = ((word << 1) & 0x0e0e0e0eu) | ((word << 4) & 0x80808080u);
    return __byte_perm(fields, 0u, 0x1302);
}

static __global__ void pack(const block_nvfp4 * source, uint32_t * destination,
        unsigned cols, unsigned rows, unsigned count) {
    const unsigned index = blockIdx.x*blockDim.x + threadIdx.x;
    if (index >= count) return;
    const unsigned lane = index%16;
    const unsigned tile = index/16;
    const unsigned kt = tile%(rows/16);
    const unsigned mt = tile/(rows/16)%(cols/16);
    const unsigned expert = tile/((rows/16)*(cols/16));
    const unsigned group = ((lane >> 2) & 1)*2 + ((lane >> 3) & 1);
    const unsigned col = mt*16 + group*4;
    uint32_t words[4];
    uint32_t scales = 0;
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned row = kt*16 + lane%4 + j*4;
        const auto & block = source[(expert*rows + row)*(cols/64) + col/64];
        const unsigned sub = (col%64)/16;
        const auto * input = reinterpret_cast<const uint32_t *>(block.qs + sub*8 + col%8);
        words[j] = encode_four(__ldg(input) >> ((col%16)/8*4));
        if (group == 0) scales |= uint32_t(block.d[sub]) << (j*8);
    }
    destination[tile*words_per_tile + lane] = words[0] | __brev(words[1]);
    destination[tile*words_per_tile + 16 + lane] = words[2] | __brev(words[3]);
    if (group == 0) destination[tile*words_per_tile + 32 + lane%4] = scales;
}

static __global__ void pack_prefold(const block_nvfp4 * source, uint32_t * destination,
        unsigned cols, unsigned rows, unsigned count) {
    const unsigned index = blockIdx.x*blockDim.x + threadIdx.x;
    if (index >= count) return;
    const unsigned lane = index%16;
    const unsigned tile = index/16;
    const unsigned kt = tile%(rows/16);
    const unsigned mt = tile/(rows/16)%(cols/16);
    const unsigned expert = tile/((rows/16)*(cols/16));
    const unsigned group = ((lane >> 2) & 1)*2 + ((lane >> 3) & 1);
    const unsigned col = mt*16 + group*4;
    uint32_t words[4];
    uint32_t scales0 = 0, scales1 = 0;
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned row = kt*16 + lane%4 + j*4;
        const auto & block = source[(expert*rows + row)*(cols/64) + col/64];
        const unsigned sub = (col%64)/16;
        const auto * input = reinterpret_cast<const uint32_t *>(block.qs + sub*8 + col%8);
        words[j] = encode_four(__ldg(input) >> ((col%16)/8*4));
        if (group == 0) {
            const uint8_t code = block.d[sub];
            // Positive folded scales leave these bits free for reversible code flags.
            const uint16_t value = uint16_t(scale_pair(code)) | uint16_t((code & 128u) << 8) | uint16_t(code == 127);
            if (j < 2) scales0 |= uint32_t(value) << (j*16);
            else scales1 |= uint32_t(value) << ((j - 2)*16);
        }
    }
    destination[tile*40 + lane] = words[0] | __brev(words[1]);
    destination[tile*40 + 16 + lane] = words[2] | __brev(words[3]);
    if (group == 0) {
        destination[tile*40 + 32 + 2*(lane%4)] = scales0;
        destination[tile*40 + 33 + 2*(lane%4)] = scales1;
    }
}

static __device__ __forceinline__ unsigned unpack_code(uint32_t word, unsigned slot) {
    const unsigned byte = (0x13022031u >> (slot*4)) & 3;
    uint32_t value = (word >> (byte*8)) & 255;
    if (slot & 4) value = __brev(value) >> 24;
    return ((value >> 1) & 7) | ((value >> 4) & 8);
}

static __device__ __forceinline__ unsigned get_code(const uint32_t * tile, unsigned row, unsigned col) {
    const unsigned group = col/4;
    const unsigned lane = row%4 + ((group >> 1) << 2) + ((group & 1) << 3);
    const uint32_t word = tile[(row/8)*16 + lane];
    return unpack_code(word, ((row/4)%2)*4 + col%4);
}

static __global__ void restore(const uint32_t * source, block_nvfp4 * destination,
        unsigned cols, unsigned rows, unsigned count) {
    const unsigned index = blockIdx.x*blockDim.x + threadIdx.x;
    if (index >= count) return;
    const unsigned row = index/(cols/64)%rows;
    const unsigned expert = index/((cols/64)*rows);
    const unsigned mt = index%(cols/64)*4;
    auto & block = destination[index];
    #pragma unroll
    for (unsigned sub = 0; sub < 4; ++sub) {
        const uint32_t * tile = source + ((expert*(cols/16) + mt + sub)*(rows/16) + row/16)*words_per_tile;
        block.d[sub] = uint8_t(tile[32 + row%4] >> ((row%16)/4*8));
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            block.qs[sub*8 + j] = get_code(tile, row%16, j) | (get_code(tile, row%16, j + 8) << 4);
        }
    }
}

static __global__ void restore_prefold(const uint32_t * source, block_nvfp4 * destination,
        unsigned cols, unsigned rows, unsigned count) {
    const unsigned index = blockIdx.x*blockDim.x + threadIdx.x;
    if (index >= count) return;
    const unsigned row = index/(cols/64)%rows;
    const unsigned expert = index/((cols/64)*rows);
    const unsigned mt = index%(cols/64)*4;
    auto & block = destination[index];
    #pragma unroll
    for (unsigned sub = 0; sub < 4; ++sub) {
        const uint32_t * tile = source + ((expert*(cols/16) + mt + sub)*(rows/16) + row/16)*40;
        const uint16_t stored = uint16_t(tile[32 + 2*(row%4) + (row%16)/8] >> (((row/4)%2)*16));
        const uint16_t value = stored & 0x7f80;
        const unsigned code = (stored & 1) ? 127 : value < 0x3c00 ? unsigned(__half2float(__ushort_as_half(value))*8) : (value - 0x3800)/128;
        block.d[sub] = uint8_t(code | ((stored >> 8) & 128));
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            block.qs[sub*8 + j] = get_code(tile, row%16, j) | (get_code(tile, row%16, j + 8) << 4);
        }
    }
}

using a_fragment = nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::col_major>;

template<bool Shuffle>
static __device__ __forceinline__ void load_a(a_fragment & fragment, const uint32_t * tile, unsigned lane) {
    uint4 first = {}, second = {};
    // SM70 A fragments duplicate lane bit 3.
    if (!Shuffle || !(lane & 8)) {
        const unsigned unique = (lane & 7) | ((lane & 16) >> 1);
        const uint32_t lo = __ldg(tile + unique);
        const uint32_t hi = __ldg(tile + 16 + unique);
        const uint32_t scales = __ldg(tile + 32 + lane%4);
        first = decode_word(lo, scale_pair(uint8_t(scales)), scale_pair(uint8_t(scales >> 8)));
        second = decode_word(hi, scale_pair(uint8_t(scales >> 16)), scale_pair(uint8_t(scales >> 24)));
    }
    uint32_t * words = reinterpret_cast<uint32_t *>(fragment.x);
    words[0] = first.x; words[1] = first.y; words[2] = first.z; words[3] = first.w;
    words[4] = second.x; words[5] = second.y; words[6] = second.z; words[7] = second.w;
    if constexpr (Shuffle) {
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) words[j] = __shfl_sync(0xffffffffu, words[j], lane & ~8u);
    }
}

static __device__ __forceinline__ void load_a_prefold(a_fragment & fragment, const uint32_t * tile, unsigned lane) {
    const unsigned unique = (lane & 7) | ((lane & 16) >> 1);
    const uint32_t lo = __ldg(tile + unique);
    const uint32_t hi = __ldg(tile + 16 + unique);
    const uint2 scales = __ldg(reinterpret_cast<const uint2 *>(tile + 32 + 2*(lane%4)));
    const uint32_t mask = 0x7f807f80u;
    const uint4 first = decode_word(lo, __byte_perm(scales.x, 0, 0x1010) & mask, __byte_perm(scales.x, 0, 0x3232) & mask);
    const uint4 second = decode_word(hi, __byte_perm(scales.y, 0, 0x1010) & mask, __byte_perm(scales.y, 0, 0x3232) & mask);
    uint32_t * words = reinterpret_cast<uint32_t *>(fragment.x);
    words[0] = first.x; words[1] = first.y; words[2] = first.z; words[3] = first.w;
    words[4] = second.x; words[5] = second.y; words[6] = second.z; words[7] = second.w;
}

static __global__ void pack_gradient(const float * gradient, const int32_t * routes,
        const int32_t * expert_offsets, const int32_t * experts, const int32_t * offsets,
        const int32_t * exponents, half * output, unsigned rows, unsigned n_used,
        unsigned grad_s1, unsigned grad_s2) {
    const unsigned tile = blockIdx.x/8;
    const int expert = experts[tile];
    if (expert < 0) return;
    const unsigned lane = threadIdx.x%32;
    const unsigned col = (blockIdx.x%8)*4 + threadIdx.x/32;
    const unsigned rank = offsets[tile] + col;
    const bool valid = rank < unsigned(expert_offsets[expert + 1]);
    unsigned base = 0;
    float scale = 0;
    if (valid) {
        const unsigned route = routes[rank];
        base = (route%n_used)*grad_s1 + (route/n_used)*grad_s2;
        const int exponent = exponents[route];
        scale = exponent == INT_MIN ? 0.0f : __uint_as_float(unsigned(exponent + 127) << 23);
    }
    const unsigned plane = (col/16)*2 + (lane%8)/4;
    unsigned index = tile*(rows/16)*256 + (lane/8)*256 + plane*64 + (col%16)*4 + lane%4;
    for (unsigned row = 2*lane; row < rows; row += 64, index += 1024) {
        float2 pair = {};
        if (valid) {
            pair = __ldg(reinterpret_cast<const float2 *>(gradient + base + row));
            pair.x *= scale;
            pair.y *= scale;
        }
        reinterpret_cast<half2 *>(output)[index] = __floats2half2_rn(pair.x, pair.y);
    }
}

static __global__ void pack_gradient_k4(const float * gradient, const int32_t * routes,
        const int32_t * expert_offsets, const int32_t * experts, const int32_t * offsets,
        const int32_t * exponents, half * output, unsigned rows, unsigned n_used,
        unsigned grad_s1, unsigned grad_s2) {
    const int expert = experts[blockIdx.y];
    if (expert < 0) return;
    const unsigned begin = offsets[blockIdx.y];
    const unsigned end = expert_offsets[expert + 1];
    const unsigned tid = threadIdx.x;
    unsigned base[2] = {};
    float scale[2] = {};
    bool valid[2];
    #pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const unsigned rank = begin + tid/8 + j*16;
        valid[j] = rank < end;
        if (valid[j]) {
            const unsigned route = routes[rank];
            base[j] = (route%n_used)*grad_s1 + (route/n_used)*grad_s2;
            const int exponent = exponents[route];
            scale[j] = exponent == INT_MIN ? 0.0f : __uint_as_float(unsigned(exponent + 127) << 23);
        }
    }
    const unsigned first = blockIdx.x*4;
    const unsigned initial = (blockIdx.y*(rows/16) + first)*256 + ((tid%8)/4)*64 + (tid/8)*4 + tid%4;
    #pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        const unsigned row = (first + k)*16 + 2*(tid%8);
        if (row >= rows) break;
        #pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            float2 pair = {};
            if (valid[j]) {
                pair = __ldg(reinterpret_cast<const float2 *>(gradient + base[j] + row));
                pair.x *= scale[j];
                pair.y *= scale[j];
            }
            reinterpret_cast<half2 *>(output)[initial + k*256 + j*128] = __floats2half2_rn(pair.x, pair.y);
        }
    }
}

static __global__ void pack_gradient_naive(const float * gradient, const int32_t * routes,
        const int32_t * expert_offsets, const int32_t * experts, const int32_t * offsets,
        const int32_t * exponents, half * output, unsigned rows, unsigned n_used,
        unsigned grad_s1, unsigned grad_s2) {
    const int expert = experts[blockIdx.y];
    if (expert < 0) return;
    const unsigned begin = offsets[blockIdx.y];
    const unsigned end = expert_offsets[expert + 1];
    for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) {
        const unsigned col = i/8;
        const unsigned row = blockIdx.x*16 + 2*(i%8);
        float2 pair = {};
        if (begin + col < end) {
            const unsigned route = routes[begin + col];
            const unsigned base = (route%n_used)*grad_s1 + (route/n_used)*grad_s2;
            const int exponent = exponents[route];
            const float scale = exponent == INT_MIN ? 0.0f : __uint_as_float(unsigned(exponent + 127) << 23);
            pair = __ldg(reinterpret_cast<const float2 *>(gradient + base + row));
            pair.x *= scale;
            pair.y *= scale;
        }
        const unsigned plane = (col/16)*2 + (i%8)/4;
        const unsigned index = ((blockIdx.y*(rows/16) + blockIdx.x)*4 + plane)*64 + (col%16)*4 + i%4;
        reinterpret_cast<half2 *>(output)[index] = __floats2half2_rn(pair.x, pair.y);
    }
}

} // namespace bada_direct
