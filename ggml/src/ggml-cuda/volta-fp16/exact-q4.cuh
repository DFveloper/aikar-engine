#pragma once

#include "mma884.cuh"

namespace {
// Inject four unsigned bytes into half mantissas, then remove the bias.
template<int Bias>
static __device__ __forceinline__ uint2 q4_mma_bytes(unsigned bytes) {
    const half2 offset = __float2half2_rn(1024 + Bias);
    const unsigned lo = __byte_perm(bytes, 0x64646464, 0x4140);
    const unsigned hi = __byte_perm(bytes, 0x64646464, 0x4342);
    const half2 a = __hsub2(*reinterpret_cast<const half2 *>(&lo), offset);
    const half2 b = __hsub2(*reinterpret_cast<const half2 *>(&hi), offset);
    return {*reinterpret_cast<const unsigned *>(&a), *reinterpret_cast<const unsigned *>(&b)};
}

// Store FP16 integer fragments in token order for reuse across output columns.
static __global__ void prepare_q8_mma(mmq_args args, uint2 * fragments) {
#if __CUDA_ARCH__ >= 700
    const auto tile = args.tile_spec[blockIdx.y];
    if (tile.col_low == tile.col_high) {
        return;
    }
    const int p = blockIdx.x;
    const int j = threadIdx.x/8;
    const int q = threadIdx.x%8;
    if (j >= tile.col_high - tile.col_low) {
        return;
    }
    const auto & y = ((const block_q8_1_mmq *) args.y)[(p/4)*args.ncols_y + tile.col_low + j];
    const unsigned bytes = ((const unsigned *) y.qs)[(p%4)*8 + q];
    const int stride = blockDim.x/8;
    fragments[((blockIdx.y*(args.ncols_x/32) + p)*8 + q)*stride + j] = q4_mma_bytes<128>(bytes ^ 0x80808080);
#endif
}

static __device__ __forceinline__ void correct_dot(float (&acc)[8], const float (&dot)[8], half weight, half2 ds) {
    const int lane = threadIdx.x;
    const float d4 = __half2float(weight);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const unsigned bits = __shfl_sync(0xffffffff, *reinterpret_cast<const unsigned *>(&ds), (lane & ~2) | (2*r));
        const float2 scale = __half22float2(*reinterpret_cast<const half2 *>(&bits));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int t = (c & 1) + (c/2)*4 + 2*r;
            const float d = __shfl_sync(0xffffffff, d4, (lane & ~17) | (c & 1) | (c/2)*16);
            acc[t] += d*(dot[t]*scale.x - 8.0f*scale.y);
        }
    }
}

template<bool Gate, bool Packed = false>
static __global__ void exact_q4_experts(mmq_args args, const uint2 * fragments) {
#if __CUDA_ARCH__ >= 700
    const auto tile = args.tile_spec[blockIdx.y];
    const int first = tile.col_low + 8*threadIdx.y;
    if (first >= tile.col_high) {
        return;
    }
    const int lane = threadIdx.x;
    const int idx = (lane & 3) + (lane & 16)/4;
    const int group = (lane/4)%4;
    const int col = blockIdx.x*(Gate ? 16 : 32) + (Gate ? group/2 : group)*8;
    const auto * weights = (const block_q4_0 *) (Gate && (group & 1) ? args.fusion.gate : args.x);
    const int block = tile.expert*args.stride_channel_x + (col + idx)*args.stride_row_x;
    const auto * activations = (const block_q8_1_mmq *) args.y;
    const int slot = min(first + idx, tile.col_high - 1);
    float acc[8] = {};
    const int stride = blockDim.y*8;
    fragments += blockIdx.y*(args.ncols_x/4)*stride + slot - tile.col_low;
    // One pair occupies nine words. The second block's quants start on a word boundary.
    constexpr int blocks = Gate ? 4 : 2;
    for (int base = 0; base < args.ncols_x/32; base += blocks) {
        unsigned words[blocks/2*9];
        if constexpr (Gate && !Packed) {
#pragma unroll
            for (int q = 0; q < 9; ++q) {
                const uint2 v = reinterpret_cast<const uint2 *>(weights + block + base)[q];
                words[2*q] = v.x;
                words[2*q+1] = v.y;
            }
        }
#pragma unroll
        for (int offset = 0; offset < blocks; offset += 2) {
            const int p = base + offset;
            const auto & y = activations[(p/4)*args.ncols_y + slot];
            const auto * a = fragments + p*8*stride;
            const auto * pair = Gate ? words + offset/2*9 : reinterpret_cast<const unsigned *>(weights + block + p);
            uint4 q0, q1;
            half d0, d1;
            if constexpr (Packed) {
                const bool tiled = args.stride_channel_x == (Gate ? 1408*88 : 2816*22);
                const auto * data = tiled && Gate ? static_cast<const block_q4_0 *>(args.fusion.gate) : weights;
                const int pos = block + p + (tiled && Gate && !(group & 1) ? 704*88 : 0);
                const int i0 = tiled ? expert_tile_index(pos, Gate ? 88 : 22) : pos;
                const int i1 = tiled ? expert_tile_index(pos+1, Gate ? 88 : 22) : pos+1;
                q0 = expert_q4_quants(data, i0);
                q1 = expert_q4_quants(data, i1);
                d0 = expert_q4_scale(data, i0);
                d1 = expert_q4_scale(data, i1);
            } else {
                d0 = __ushort_as_half(pair[0]);
                d1 = __ushort_as_half(pair[4] >> 16);
            }
            float even[8] = {}, odd[8] = {};
            // Keep two independent integer dots. Apply each scale in the original MMQ order.
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned v = Packed ? reinterpret_cast<const unsigned *>(&q0)[j] : __byte_perm(pair[j], pair[j+1], 0x5432);
                mma884(even, a[j*stride], q4_mma_bytes<0>(v & 0x0f0f0f0f));
                if (j < 3) {
                    const unsigned u = Packed ? reinterpret_cast<const unsigned *>(&q1)[j] : pair[5+j];
                    mma884(odd, a[(8+j)*stride], q4_mma_bytes<0>(u & 0x0f0f0f0f));
                }
                mma884(even, a[(4+j)*stride], q4_mma_bytes<0>((v >> 4) & 0x0f0f0f0f));
                if (j < 3) {
                    const unsigned u = Packed ? reinterpret_cast<const unsigned *>(&q1)[j] : pair[5+j];
                    mma884(odd, a[(12+j)*stride], q4_mma_bytes<0>((u >> 4) & 0x0f0f0f0f));
                }
            }
            const unsigned last = Packed ? q1.w : pair[8];
            mma884(odd, a[11*stride], q4_mma_bytes<0>(last & 0x0f0f0f0f));
            correct_dot(acc, even, d0, y.ds4[p%4]);
            mma884(odd, a[15*stride], q4_mma_bytes<0>((last >> 4) & 0x0f0f0f0f));
            correct_dot(acc, odd, d1, y.ds4[p%4+1]);
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int row = first + (lane & 1) + (lane & 16)/4 + (t & 2);
        const int c = col + (lane & 2) + (t & 5);
        float value = acc[t];
        if constexpr (Gate) {
            const float gate = __shfl_xor_sync(0xffffffff, value, 4);
            value = ggml_cuda_op_glu_single(args.fusion.glu_op, gate, value, args.fusion.glu_limit);
        }
        if ((!Gate || !(group & 1)) && row < tile.col_high) {
            args.dst[args.ids_dst[row]*args.nrows_dst + c] = value;
        }
    }
#endif
}
} // namespace
