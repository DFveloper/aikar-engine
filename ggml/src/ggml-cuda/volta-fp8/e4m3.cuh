#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

// FP8 x4 -> FP16 x4
// Each embedded value = actual FP8 * 2^-8
template<bool finite>
__device__ __forceinline__
void embed4(uint32_t x, uint32_t &a, uint32_t &b) {
    asm(
        "{ .reg .b32 p, q;\n\t"
        "prmt.b32 p, %2, 0, 0x9180;\n\t"
        "prmt.b32 q, %2, 0, 0xB3A2;\n\t"
        "shl.b32 p, p, 7;\n\t"
        "shl.b32 q, q, 7;\n\t"
        "and.b32 %0, p, 0xBF80BF80;\n\t"
        "and.b32 %1, q, 0xBF80BF80;\n\t"
        "}"
        : "=r"(a), "=r"(b)
        : "r"(x)
    );
    if constexpr (finite) {
        return;
    }
    // Only magnitude 0x7f carries into the high bit of its byte. Set half exponent bit 4 for NaN.
    const uint32_t nan = (((x & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u);
    a |= __byte_perm(nan, 0, 0x1404) >> 1;
    b |= __byte_perm(nan, 0, 0x3424) >> 1;
}

static __device__ __forceinline__ void volta_unpack_e4m3x4(uint32_t x, half2 & lo, half2 & hi) {
    uint32_t a, b;
    embed4<false>(x, a, b);
    const half2 scale = __float2half2_rn(256.0f);
    lo = __hmul2(__halves2half2(__ushort_as_half(a), __ushort_as_half(a >> 16)), scale);
    hi = __hmul2(__halves2half2(__ushort_as_half(b), __ushort_as_half(b >> 16)), scale);
}
