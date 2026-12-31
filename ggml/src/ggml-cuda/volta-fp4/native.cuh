#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace volta_fp4 {

// Each plane has one word per row for data or one byte per row for scales.
template<bool Warp8>
__device__ __forceinline__ size_t plane_index(int plane, int row, int rows, int planes) {
    return Warp8 ? (size_t(row/8)*planes + plane)*8 + row%8 : size_t(plane)*rows + row;
}

__device__ __forceinline__ uint32_t unpack4(uint32_t word) {
    const uint32_t enc = __byte_perm(word, 0, 0x2031);
    return ((enc >> 1) & 0x07070707u) | ((enc >> 4) & 0x08080808u);
}

__device__ __forceinline__ uint8_t unfold(uint8_t scale) {
    if (scale >= 128) {
        return scale - 120;
    }
    return __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(scale << 7))*0x1p-15f)) >> 7;
}

} // namespace volta_fp4

namespace volta_fp4 {

struct fragment {
    uint32_t words[2];
    uint8_t scale;
};

template<bool Warp8>
__device__ __forceinline__ fragment load(const uint32_t * src, int row, int kb, int n, int k) {
    const int stride = Warp8 ? n : (n + 127)/128*128;
    const auto * scales = (const uint8_t *) src + size_t(stride)*(k/2);
    const size_t i = plane_index<Warp8>(2*kb,row,stride,k/8);
    return {{src[i], src[i + (Warp8 ? 8 : stride)]}, scales[plane_index<Warp8>(kb,row,stride,k/16)]};
}

} // namespace volta_fp4

namespace volta_fp4 {

__device__ __forceinline__ float e2m1(unsigned code) {
    const float value = float((0xc8643210u >> (4*(code & 7))) & 15)*0.5f;
    return __uint_as_float(__float_as_uint(value) | ((code & 8) << 28));
}

__device__ __forceinline__ float decode_mx(unsigned code, uint8_t exponent) {
    const float scale = exponent < 2 ? __uint_as_float(0x00200000u << exponent) : __uint_as_float(unsigned(exponent - 1) << 23);
    return (2.0f*e2m1(code))*scale;
}

} // namespace volta_fp4
