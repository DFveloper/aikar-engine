#include "../unary.cuh"
#include "../mm.cuh"
#include "../vecdotq.cuh"

#include "native.cuh"
#include "../volta-nvfp4.cuh"

namespace volta_fp4 {

// Embed four E2M1 magnitudes as signed bytes in units of 0.5 for DP4A.
__device__ __forceinline__ int embed4(uint32_t word) {
    const unsigned q = unpack4(word);
    const unsigned sel = __byte_perm(q | (q >> 4), 0, 0x20);
    const unsigned pos = __byte_perm(0x03020100, 0x0c080604, sel);
    const unsigned neg = __byte_perm(0xfdfeff00, 0xf4f8fafc, sel);
    return __byte_perm(pos, neg, 0x3210 | ((sel & 0x8888) >> 1));
}

template<bool Warp8>
__device__ __forceinline__ float dot32(const uint32_t * w, const block_q8_1 * y, int row, int q, int n, int k) {
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const auto f = load<Warp8>(w, row, 2*q + j, n, k);
        const int * v = (const int *) y[q].qs + j*4;
        int dot = ggml_cuda_dp4a(embed4(f.words[0]), v[0], 0);
        dot = ggml_cuda_dp4a(embed4(__brev(f.words[0])), v[1], dot);
        dot = ggml_cuda_dp4a(embed4(f.words[1]), v[2], dot);
        dot = ggml_cuda_dp4a(embed4(__brev(f.words[1])), v[3], dot);
        const float d = __half2float(__ushort_as_half(f.scale << 7))*0x1p-8f;
        sum += (d*__low2float(y[q].ds))*dot;
    }
    return sum;
}

template<bool Warp8, bool Gate, bool RawX, bool RawGate>
static __global__ void gemv(const uint32_t * w, const block_q8_1 * y, float * dst, int n, int k, ggml_cuda_mm_fusion_args_device f) {
    constexpr int rows = Warp8 ? 8 : 4;
    const int t = threadIdx.x;
    const int row = blockIdx.x*rows + t%rows;
    __shared__ float tile[Gate ? 2 : 1][rows][33];
    const auto * gate = (const uint32_t *) f.gate;
    float x = 0, g = 0;
    // Keep the four partial sums in the same order as SM70 MMVQ.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = 0, b = 0;
        for (int q = t/rows + 32*j; q < k/32; q += 128) {
            const int block = row*(k/64) + q/2;
            a += RawX ? vec_dot_nvfp4_q8_1<4>(w, y + (q & ~1), block, 4*(q & 1)) : dot32<Warp8>(w,y,row,q,n,k);
            if constexpr (Gate) {
                b += RawGate ? vec_dot_nvfp4_q8_1<4>(gate, y + (q & ~1), block, 4*(q & 1)) : dot32<Warp8>(gate,y,row,q,n,k);
            }
        }
        x += a;
        g += b;
    }
    tile[0][t%rows][t/rows] = x;
    if constexpr (Gate) {
        tile[1][t%rows][t/rows] = g;
    }
    __syncthreads();
    x = warp_reduce_sum<32,true>(tile[0][t/32][t%32]);
    if constexpr (Gate) {
        g = warp_reduce_sum<32,true>(tile[1][t/32][t%32]);
    }
    if (t%32 == 0) {
        const int i = blockIdx.x*rows + t/32;
        if (f.x_scale) x *= *(const float *) f.x_scale;
        if (f.x_bias) x += ((const float *) f.x_bias)[i];
        if constexpr (Gate) {
            if (f.gate_scale) g *= *(const float *) f.gate_scale;
            if (f.gate_bias) g += ((const float *) f.gate_bias)[i];
            x = ggml_cuda_op_glu_single(f.glu_op, g, x, f.glu_limit);
        }
        dst[i] = x;
    }
}

// For long rows each thread computes two MMVQ partials. Adjacent lanes load one 32-byte sector.
template<int K>
static __global__ void gemv_long(const uint32_t * w, const block_q8_1 * y, float * dst, int n, int k,
                                 ggml_cuda_mm_fusion_args_device f) {
    if constexpr (K != 0) {
        k = K;
    }
    __shared__ float sums[4][8][33];
    const int t = threadIdx.x;
    const int row = blockIdx.x*8 + t%8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int lane = t/8 + j*64;
        float a = 0;
        for (int q = lane; q < k/32; q += 128) {
            a += dot32<true>(w, y, row, q, n, k);
        }
        sums[lane/32][t%8][lane%32] = a;
    }
    __syncthreads();
    if (t < 256) {
        float x = sums[0][t/32][t%32];
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            x += sums[j][t/32][t%32];
        }
        x = warp_reduce_sum<32,true>(x);
        if (t%32 == 0) {
            const int i = blockIdx.x*8 + t/32;
            if (f.x_scale) x *= *(const float *) f.x_scale;
            if (f.x_bias) x += ((const float *) f.x_bias)[i];
            dst[i] = x;
        }
    }
}

template<bool Warp8>
static void launch(const void * w, const void * y, float * dst, int n, int k, ggml_cuda_mm_fusion_args_device f,
                   bool native_x, bool native_gate, cudaStream_t stream) {
    constexpr int rows = Warp8 ? 8 : 4;
    auto kernel = !f.gate ? gemv<Warp8,false,false,false> :
        !native_x ? gemv<Warp8,true,true,false> : !native_gate ? gemv<Warp8,true,false,true> : gemv<Warp8,true,false,false>;
    kernel<<<n/rows,rows*32,0,stream>>>((const uint32_t *) w,(const block_q8_1 *) y,dst,n,k,f);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace volta_fp4

void ggml_cuda_volta_fp4_gemv(const void * w, const void * y, float * dst, int n, int k, ggml_cuda_mm_fusion_args_device f,
                               bool native_x, bool native_gate, cudaStream_t stream) {
    if (n % 128 == 0 && !f.gate && k >= 4096) {
        auto kernel = k == 4096 ? volta_fp4::gemv_long<4096> :
                      k == 6144 ? volta_fp4::gemv_long<6144> : volta_fp4::gemv_long<0>;
        kernel<<<n/8,512,0,stream>>>((const uint32_t *) w,(const block_q8_1 *) y,dst,n,k,f);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto launch = n % 128 ? volta_fp4::launch<false> : volta_fp4::launch<true>;
    launch(w, y, dst, n, k, f, native_x, native_gate, stream);
}
