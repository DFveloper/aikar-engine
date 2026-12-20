#pragma once

#include "mma884.cuh"

namespace {
// Adapted from gemm_epilogue, gemm_early (early commit off) and gemm_operand3.
// Read consecutive half8 vectors directly, without folding FP4 block scales.
template<int Rows, int K, int Threads, bool B>
struct DirectTile {
    static constexpr int count = Rows * (K / 8) / Threads;
    static_assert(count * Threads == Rows * (K / 8));
    uint4 v[count];

    __device__ void load(const half * p, int k, int valid) {
#pragma unroll
        for (int i = 0; i < count; ++i) {
            int t = threadIdx.x + i * Threads;
            int r = t / (K / 8);
            v[i] = r < valid ? *reinterpret_cast<const uint4 *>(p + r * dim + k + t % (K / 8) * 8) : uint4{};
        }
    }

    __device__ void store(uint4 (&tile)[K / 8][Rows]) {
#pragma unroll
        for (int i = 0; i < count; ++i) {
            int t = threadIdx.x + i * Threads;
            int r = t / (K / 8);
            tile[t % (K / 8)][B ? r ^ ((r & 8) >> 1) : r] = v[i];
        }
    }
};

template<int M, int N, int K, int WM, int WN, int Group>
__global__ void direct_gemm(const half * x, const half * w, float * out, int rows) {
    constexpr int warps_n = N / (32 * WN);
    constexpr int threads = M / (8 * WM) * warps_n * 32;
    __shared__ uint4 a[K / 8][M], b[K / 8][N];
    const int m = (blockIdx.y * Group + blockIdx.x % Group) * M;
    const int n = blockIdx.x / Group * N;
    const int lane = threadIdx.x % 32;
    const int wm = threadIdx.x / 32 / warps_n * WM * 8;
    const int wn = threadIdx.x / 32 % warps_n * WN * 32;
    const int idx = (lane & 3) + (lane & 16) / 4;
    const int group = (lane / 4) % 4;
    const int bidx = group * 8 + idx;
    const int span = dim / gridDim.z;
    const int start = blockIdx.z * span;
    x += m * dim;
    w += n * dim;
    out += blockIdx.z * rows * dim;

    DirectTile<M,K,threads,false> pa;
    DirectTile<N,K,threads,true> pb;
    float acc[WM][WN][8] = {};
    pa.load(x, start, M == 8 ? rows : M);
    pb.load(w, start, N);
    for (int k = start; k < start + span; k += K) {
        if (k != start) {
            __syncthreads();
        }
        pa.store(a);
        pb.store(b);
        __syncthreads();
        if (k + K < start + span) {
            pa.load(x, k + K, M == 8 ? rows : M);
            pb.load(w, k + K, N);
        }
        constexpr int step = K == 64 ? 2 : 1;
#pragma unroll (K == 64 ? 1 : 4)
        for (int q = 0; q < K / 8; q += step) {
            uint4 ar[step][WM], br[step][WN];
#pragma unroll
            for (int s = 0; s < step; ++s) {
#pragma unroll
                for (int i = 0; i < WM; ++i) {
                    ar[s][i] = a[q+s][wm + i*8 + idx];
                }
#pragma unroll
                for (int j = 0; j < WN; ++j) {
                    br[s][j] = b[q+s][wn + j*32 + (bidx ^ ((bidx & 8) >> 1))];
                }
            }
#pragma unroll
            for (int h = 0; h < 2 * step; ++h) {
#pragma unroll
                for (int i = 0; i < WM; ++i) {
#pragma unroll
                    for (int j = 0; j < WN; ++j) {
                        uint4 u = ar[h/2][i], v = br[h/2][j];
                        mma884(acc[i][j], h%2 ? uint2{u.z,u.w} : uint2{u.x,u.y},
                                         h%2 ? uint2{v.z,v.w} : uint2{v.x,v.y});
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < WM; ++i) {
#pragma unroll
        for (int j = 0; j < WN; ++j) {
#pragma unroll
            for (int t = 0; t < 8; t += 2) {
                int r = m + wm + i*8 + (lane & 1) + (t & 2) + (lane & 16)/4;
                int c = n + wn + j*32 + group*8 + (lane & 2) + (t & 4);
                if (M != 8 || r < rows) {
                    *reinterpret_cast<float2 *>(out + r*dim + c) = {acc[i][j][t], acc[i][j][t+1]};
                }
            }
        }
    }
}

__global__ void reduce_parts(const float * partial, float * out, int size, int parts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = partial[i];
    for (int p = 1; p < parts; ++p) {
        sum += partial[i + p * size];
    }
    out[i] = sum;
}

template<int M, int N, int K, int WM, int WN, int Group = 1>
void direct(const half * x, const half * w, float * dst, int rows, cudaStream_t stream, float * tmp = nullptr, int parts = 1) {
    constexpr int threads = M / (8 * WM) * (N / (32 * WN)) * 32;
    dim3 grid(dim / N * Group, M == 8 ? 1 : rows / (M * Group), parts);
    direct_gemm<M,N,K,WM,WN,Group><<<grid, threads, 0, stream>>>(x, w, tmp ? tmp : dst, rows);
    if (tmp) {
        reduce_parts<<<rows * dim / 256, 256, 0, stream>>>(tmp, dst, rows * dim, parts);
    }
}
} // namespace
