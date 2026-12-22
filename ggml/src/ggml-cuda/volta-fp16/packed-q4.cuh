#pragma once

namespace {
template<bool Reverse>
__global__ void convert_q4(unsigned short * raw, uint4 * packed, int n, int planes) {
    int block = blockIdx.x * blockDim.x + threadIdx.x;
    if (block >= n * planes) {
        return;
    }
    int index = (block % planes) * n + block / planes;
    auto * scales = reinterpret_cast<unsigned short *>(packed + n * planes);
    raw += block * 9;
    auto * bytes = reinterpret_cast<unsigned char *>(raw + 1);
    uint4 words;
    if constexpr (Reverse) {
        raw[0] = scales[index];
        words = packed[index];
    } else {
        scales[index] = raw[0];
    }
    // Even and odd K positions occupy opposite halves of each word.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        unsigned lo = 0, hi = 0;
        if constexpr (Reverse) {
            lo = reinterpret_cast<unsigned *>(&words)[i];
            hi = reinterpret_cast<unsigned *>(&words)[i + 2];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int shift = (j / 2 + (j % 2) * 4) * 4;
            if constexpr (Reverse) {
                bytes[i*8+j] = ((lo >> shift) & 15) | (((hi >> shift) & 15) << 4);
            } else {
                unsigned byte = bytes[i*8+j];
                lo |= (byte & 15) << shift;
                hi |= (byte >> 4) << shift;
            }
        }
        if constexpr (!Reverse) {
            reinterpret_cast<unsigned *>(&words)[i] = lo;
            reinterpret_cast<unsigned *>(&words)[i + 2] = hi;
        }
    }
    if constexpr (!Reverse) {
        packed[index] = words;
    }
}

template<int Rows, bool Shared>
__global__ void packed_mma(const half * x, const uint4 * w, const half * scales, float * dst, int m, int n, int planes) {
    constexpr int warps = Shared ? 4 : 1;
    __shared__ uint4 tile[Shared ? 32 : 1];
    __shared__ half scale[Shared ? 32 : 1];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int idx = (lane & 3) + (lane & 16) / 4;
    int group = (lane / 4) % 4;
    int row = (blockIdx.y * warps + warp) * Rows;
    int col = blockIdx.x * 32 + group * 8;
    int first = planes * blockIdx.z / gridDim.z;
    int end = planes * (blockIdx.z + 1) / gridDim.z;
    float acc[Rows/8][8] = {};
    for (int p = first; p < end; ++p) {
        uint4 words{};
        half2 d = __float2half2_rn(0);
        if constexpr (Shared) {
            __syncthreads();
            if (warp == 0) {
                int c = blockIdx.x * 32 + lane;
                tile[lane] = c < n ? w[p*n+c] : uint4{};
                scale[lane] = c < n ? scales[p*n+c] : __float2half(0);
            }
            __syncthreads();
            words = tile[group*8+idx];
            d = __half2half2(scale[group*8+idx]);
        } else if (col + idx < n) {
            words = w[p*n+col+idx];
            d = __half2half2(scales[p*n+col+idx]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 b = decode_q4(reinterpret_cast<unsigned *>(&words)[q], d);
#pragma unroll
            for (int i = 0; i < Rows/8; ++i) {
                int r = row + i*8 + idx;
                uint4 a = r < m ? reinterpret_cast<const uint4 *>(x)[(r*planes+p)*4+q] : uint4{};
                mma884(acc[i], {a.x,a.y}, {b.x,b.y});
                mma884(acc[i], {a.z,a.w}, {b.z,b.w});
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Rows/8; ++i) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            int r = row + i*8 + (lane & 1) + (t & 2) + (lane & 16)/4;
            int c = col + (lane & 2) + (t & 5);
            if (r < m && c < n) {
                dst[(size_t(blockIdx.z)*m+r)*n+c] = acc[i][t];
            }
        }
    }
}

__global__ void reduce_q4(const float * partial, float * dst, int size, int parts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float sum = partial[i];
        for (int p = 1; p < parts; ++p) {
            sum += partial[p*size+i];
        }
        dst[i] = sum;
    }
}

} // namespace

void ggml_cuda_volta_convert_q4(void * raw, void * packed, int n, int k, bool reverse, cudaStream_t stream) {
    auto fn = reverse ? convert_q4<true> : convert_q4<false>;
    fn<<<(n*(k/32)+255)/256,256,0,stream>>>(static_cast<unsigned short *>(raw), static_cast<uint4 *>(packed), n, k/32);
}

int ggml_cuda_volta_q4_parts(int m, int, int k) {
    if (m == 1 || k < 512 || m > 64) {
        return 1;
    }
    return m <= 16 ? 8 : m <= 32 ? 4 : 2;
}

void ggml_cuda_volta_packed_q4(const half * x, const void * weights, float * dst, int m, int n, int k, float * tmp, cudaStream_t stream) {
    if (m >= 128 && n % 64 == 0) {
        const half * b = static_cast<const half *>(weights);
        if (m >= 1536 && uintptr_t(dst)%16 == 0 && ((k == 2816 && (n == 1024 || n == 2048 || n == 4096 || n == 8192)) ||
                (n == 2816 && (k == 2112 || k == 4096 || k == 8192)))) {
            launch<128,128,64,64,1,Weight::direct_q4,true>(x, b, dst, m, stream, n, k);
        } else if (m == 128 && k == 2816 && n <= 2112) {
            launch<64,64,32,32,8,Weight::packed_q4>(x, b, dst, m, stream, n, k);
        } else if (m == 1024 && k == 2816 && n == 512) {
            launch<64,64,32,32,8,Weight::packed_q4>(x, b, dst, m, stream, n, k);
        } else if (m == 1024 && n == 2816 && k == 4096) {
            launch<128,64,64,32,2,Weight::packed_q4,true>(x, b, dst, m, stream, n, k);
        } else if (m == 1024 && n == 2816 && (k == 2816 || k == 8192)) {
            launch<64,128,32,64,8,Weight::packed_q4>(x, b, dst, m, stream, n, k);
        } else if (m >= 1024 && k == 2816 && (n == 4096 || n == 8192)) {
            launch<128,128,64,64,2,Weight::packed_q4,true>(x, b, dst, m, stream, n, k);
        } else if (m == 512 && k == 2816 && n == 1024) {
            launch<128,64,32,32,8,Weight::packed_q4>(x, b, dst, m, stream, n, k);
        } else if (m >= 1024 && n == 2816 && (k == 4096 || k == 8192)) {
            launch<128,128,64,64,8,Weight::packed_q4,true>(x, b, dst, m, stream, n, k);
        } else if (m >= 1024 && k == 2816 && n == 2048) {
            launch<128,128,64,64,8,Weight::packed_q4,true>(x, b, dst, m, stream, n, k);
        } else if (m >= 512 && k == 2816 && n == 2048) {
            launch<128,64,64,32,8,Weight::packed_q4,true>(x, b, dst, m, stream, n, k);
        } else if (m >= 512 && (n == 2816 || (k == 2816 && n <= 2112))) {
            launch<128,64,64,32,8,Weight::packed_q4>(x, b, dst, m, stream, n, k);
        } else if (m >= 512 && k == 2816 && n % 128 == 0) {
            launch<128,128,64,64,8,Weight::packed_q4>(x, b, dst, m, stream, n, k);
        } else if (m >= 512 && n % 256 == 0) {
            launch<128,256,64,64,8,Weight::packed_q4>(x, b, dst, m, stream, n, k);
        } else if (m == 256 && k == 2816 && (n == 4096 || n == 2048)) {
            launch<128,64,32,32,8,Weight::packed_q4,true>(x, b, dst, m, stream, n, k);
        } else {
            launch<128,64,32,32,8,Weight::packed_q4>(x, b, dst, m, stream, n, k);
        }
        return;
    }
    auto * w = static_cast<const uint4 *>(weights);
    auto * scales = reinterpret_cast<const half *>(w + n*(k/32));
    int parts = ggml_cuda_volta_q4_parts(m,n,k);
    float * out = parts > 1 ? tmp : dst;
    int cols = (n+31)/32;
    static const char * mode = std::getenv("GGML_CUDA_VOLTA_Q4_SHARED");
    static const bool shared = mode && !std::strcmp(mode, "1");
    if (m <= 8) {
        packed_mma<8,false><<<dim3(cols,1,parts),32,0,stream>>>(x,w,scales,out,m,n,k/32);
    } else if (shared) {
        packed_mma<16,true><<<dim3(cols,(m+63)/64,parts),128,0,stream>>>(x,w,scales,out,m,n,k/32);
    } else {
        packed_mma<16,false><<<dim3(cols,(m+15)/16,parts),32,0,stream>>>(x,w,scales,out,m,n,k/32);
    }
    if (parts > 1) {
        reduce_q4<<<(m*n+255)/256,256,0,stream>>>(tmp,dst,m*n,parts);
    }
}
