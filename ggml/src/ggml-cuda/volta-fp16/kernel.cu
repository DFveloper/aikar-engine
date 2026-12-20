#include "kernel.cuh"
#include "../mmid.cuh"

#include <cutlass/gemm/device/gemm.h>
#include <cstdlib>
#include <cstring>

namespace {
using H = cutlass::half_t;
constexpr int dim = 4096;
enum class Weight { fp16, q4, packed_q4, gated_q4, paired_q4, activation, routed, tiled_gate, tiled_down, expert_gate, expert_down };

__device__ __forceinline__ uint4 decode_q4(unsigned q, half2 scale) {
    uint4 result;
    auto * out = reinterpret_cast<half2 *>(&result);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        // High nibbles encode 1024 + 16*q. Divide by 16 and subtract 64 + 8.
        // Keep both halves in one register through the mask and exponent insert.
        unsigned lo, hi;
        const unsigned bits = q >> (8*j);
        asm("lop3.b32 %0, %1, 0x000f000f, 0x64006400, 0xea;" : "=r"(lo) : "r"(bits));
        asm("lop3.b32 %0, %1, 0x00f000f0, 0x64006400, 0xea;" : "=r"(hi) : "r"(bits));
        half2 a, b;
        memcpy(&a, &lo, sizeof(a));
        memcpy(&b, &hi, sizeof(b));
        out[2*j] = __hmul2(__hsub2(a, __float2half2_rn(1032.f)), scale);
        out[2*j+1] = __hmul2(__hfma2(b, __float2half2_rn(0.0625f), __float2half2_rn(-72.f)), scale);
    }
    return result;
}

// Full tiles only. Both inputs have K as the contiguous dimension.
template<class Base, bool A, bool CacheL1, Weight Format = Weight::fp16>
struct Iterator : Base {
    using Map = typename Base::ThreadMap;
    const H * ptr;
    int lane_k;
    int stride;
    const half * scales;
    const H * up;
    const half * up_scales;
    int start;
    bool live = true;

    CUTLASS_DEVICE Iterator(const typename Base::Params & params, H * data, cutlass::MatrixCoord extent,
                            int tid, cutlass::MatrixCoord offset, const int * indices)
        : Base(params, data, extent, tid, offset, indices) {
        auto t = Map::initial_offset(tid);
        int row = (A ? offset.row() : offset.column()) + t.strided();
        if constexpr (Format == Weight::routed) {
            static_assert(Map::Iterations::kStrided <= 2);
            const int first = indices[row < extent.row() ? row : 0];
            ptr = data + first * extent.column() + t.contiguous();
            if constexpr (Map::Iterations::kStrided == 2) {
                row += Map::Delta::kStrided;
                stride = (indices[row < extent.row() ? row : 0] - first) * extent.column();
            } else {
                stride = 0;
            }
        } else if constexpr (Format == Weight::activation) {
            stride = extent.column();
            ptr = data + row * stride + t.contiguous();
        } else if constexpr (Format == Weight::packed_q4 || (Format == Weight::gated_q4 || Format == Weight::paired_q4)) {
            stride = extent.column();
            if constexpr ((Format == Weight::gated_q4 || Format == Weight::paired_q4)) {
                start = row;
                row = 0;
                up = reinterpret_cast<const H *>(indices) + t.contiguous() / 4;
                up_scales = reinterpret_cast<const half *>(indices) + (stride / 2) * (extent.row() / 4);
                stride /= 2;
            }
            ptr = data + row * 8 + t.contiguous() / 4;
            scales = reinterpret_cast<const half *>(data) + stride * (extent.row() / 4) + row;
        } else if constexpr (Format == Weight::tiled_gate || Format == Weight::tiled_down) {
            constexpr int blocks = Format == Weight::tiled_gate ? 88 : 22;
            const H * group = data + (row/32)*blocks*288;
            ptr = group + (row%32)*8 + t.contiguous()/4;
            scales = reinterpret_cast<const half *>(group) + 256 + row%32;
        } else if constexpr (Format == Weight::expert_gate || Format == Weight::expert_down) {
            ptr = data;
            start = row;
            lane_k = t.contiguous();
        } else if constexpr (Format == Weight::q4) {
            ptr = data + row * (dim / 32 * 9);
            lane_k = t.contiguous();
        } else {
            ptr = data + row * dim + t.contiguous();
        }
    }

    CUTLASS_DEVICE void clear_mask(bool clear = true) { live &= !clear; }
    CUTLASS_DEVICE void operator++() {
        if constexpr (Format == Weight::packed_q4 || (Format == Weight::gated_q4 || Format == Weight::paired_q4)) {
            ptr += stride * 8;
            scales += stride;
            if constexpr ((Format == Weight::gated_q4 || Format == Weight::paired_q4)) {
                up += stride * 8;
                up_scales += stride;
            }
        } else if constexpr (Format == Weight::tiled_gate || Format == Weight::tiled_down) {
            ptr += 288;
            scales += 288;
        } else {
            ptr += Format == Weight::q4 || Format == Weight::expert_gate || Format == Weight::expert_down ? 9 : 32;
        }
    }

    CUTLASS_DEVICE void load(typename Base::Fragment & fragment) {
        static_assert(Map::kElementsPerAccess == 8 && Map::Iterations::kContiguous == 1);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < Map::Iterations::kStrided; ++i) {
            if (live) {
                if constexpr (Format == Weight::packed_q4 || (Format == Weight::gated_q4 || Format == Weight::paired_q4)) {
                    int r = i * Map::Delta::kStrided;
                    bool upper = false;
                    if constexpr ((Format == Weight::gated_q4 || Format == Weight::paired_q4)) {
                        // Pair columns separated by 16 in one SM70 accumulator fragment.
                        r += start;
                        if constexpr (Format == Weight::paired_q4) {
                            upper = r & 32;
                            r = (r/64)*32 + r%32;
                        } else {
                            upper = r & 16;
                            r = (r/32)*16 + r%16;
                        }
                    }
                    unsigned q = reinterpret_cast<const unsigned *>(upper ? up : ptr)[r * 4];
                    half2 scale = __half2half2((upper ? up_scales : scales)[r]);
                    reinterpret_cast<uint4 *>(&fragment)[i] = decode_q4(q, scale);
                    continue;
                }
                if constexpr (Format == Weight::tiled_gate || Format == Weight::tiled_down) {
                    // Each warp starts in rows 0..7 of one group and covers its 32 rows in four loads.
                    static_assert(Map::Iterations::kStrided == 4 && Map::Delta::kStrided == 8);
                    const unsigned * qptr = reinterpret_cast<const unsigned *>(ptr + i*64);
                    const unsigned short * sptr = reinterpret_cast<const unsigned short *>(scales + i*8);
                    const unsigned q = __ldg(qptr);
                    const unsigned short s = __ldg(sptr);
                    reinterpret_cast<uint4 *>(&fragment)[i] = decode_q4(q, __half2half2(__ushort_as_half(s)));
                    continue;
                }
                if constexpr (Format == Weight::expert_gate || Format == Weight::expert_down) {
                    constexpr int blocks = Format == Weight::expert_gate ? 88 : 22;
                    int row = start + i * Map::Delta::kStrided;
                    if constexpr (Format == Weight::expert_gate) {
                        row = (row/32)*16 + row%16 + (row & 16 ? 704 : 0);
                    }
                    const auto * block = reinterpret_cast<const unsigned short *>(ptr) + row * blocks * 9;
                    const auto * words = block + 1 + lane_k/4;
                    unsigned s, w0, w1;
                    asm volatile("ld.global.u16 %0, [%1];" : "=r"(s) : "l"(block));
                    asm volatile("ld.global.u16 %0, [%1];" : "=r"(w0) : "l"(words + 0));
                    asm volatile("ld.global.u16 %0, [%1];" : "=r"(w1) : "l"(words + 1));
                    const half2 scale = __half2half2(__ushort_as_half(s));
                    const unsigned q = w0 | (w1 << 16);
                    reinterpret_cast<uint4 *>(&fragment)[i] = decode_q4(q, scale);
                    continue;
                }
                if constexpr (Format == Weight::q4) {
                    // Each block has a half scale and 16 bytes for two groups of 16 weights.
                    const auto * block = reinterpret_cast<const unsigned short *>(ptr) + i * Map::Delta::kStrided * (dim / 32 * 9);
                    half2 scale = __half2half2(__ushort_as_half(block[0]));
                    auto * out = reinterpret_cast<half2 *>(&fragment) + 4 * i;
                    const auto * q = reinterpret_cast<const unsigned char *>(block + 1) + (lane_k & 8);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        unsigned bits = (unsigned(q[2*j]) | (unsigned(q[2*j+1]) << 16)) >> (lane_k >> 4) * 4;
                        // Embed the nibbles in the mantissas of 1024, then remove the Q4_0 bias.
                        unsigned pair = (bits & 0x000f000f) | 0x64006400;
                        half2 v = __halves2half2(__ushort_as_half(pair), __ushort_as_half(pair >> 16));
                        out[j] = __hmul2(__hsub2(v, __float2half2_rn(1032.f)), scale);
                    }
                    continue;
                }
                const H * p = ptr + i * (Format == Weight::routed ? stride : Map::Delta::kStrided * (Format == Weight::activation ? stride : dim));
                auto & v = reinterpret_cast<uint4 *>(&fragment)[i];
                if constexpr (CacheL1) {
                    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
                } else {
                    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
                }
            }
        }
    }
};

static __device__ __forceinline__ uint4 pack_expert_row(float4 lo, float4 hi) {
    uint4 data;
    auto * h = reinterpret_cast<half2 *>(&data);
    h[0] = __floats2half2_rn(lo.x, lo.z);
    h[1] = __floats2half2_rn(hi.x, hi.z);
    h[2] = __floats2half2_rn(lo.y, lo.w);
    h[3] = __floats2half2_rn(hi.y, hi.w);
    return data;
}

static __global__ void gather_half(const float * x, half * compact, const int * src, int k) {
    const int row = blockIdx.x;
    // Match decode_q4's nibble order once per token instead of permuting each weight.
    for (int j = threadIdx.x; j < k/8; j += blockDim.x) {
        const auto * p = reinterpret_cast<const float4 *>(x) + (src ? src[row] : row)*(k/4) + (j/4)*8 + j%4;
        reinterpret_cast<uint4 *>(compact)[row*(k/8) + j] = pack_expert_row(p[0], p[4]);
    }
}

template<class Mma, bool Gate, int M, bool Chain>
static __device__ __forceinline__ void expert_mma(const H * x, const H * w, float * dst, const int * src, const int * out, const ggml_cuda_mm_id_tile_spec * tiles, const float * scales, int col_block, int tile_index) {
    const auto tile = tiles[tile_index];
    constexpr int k = Gate ? 2816 : 704;
    constexpr int n = Gate ? 1408 : 2816;
    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int col = col_block*128;
    w += tile.expert*n*(k/32)*9;
    typename Mma::IteratorA::Params pa(cutlass::layout::RowMajor{k});
    typename Mma::IteratorB::Params pb(cutlass::layout::ColumnMajor{k});
    typename Mma::IteratorA a(pa, const_cast<H *>(Gate ? x : x + tile.col_low*k), {tile.col_high-tile.col_low,k}, threadIdx.x, {0,0}, Gate ? src + tile.col_low : nullptr);
    typename Mma::IteratorB b(pb, const_cast<H *>(w), {k,n}, threadIdx.x, {0,col}, nullptr);
    extern __shared__ __align__(16) unsigned char storage[];
    Mma mma(*reinterpret_cast<typename Mma::SharedStorage *>(storage), threadIdx.x, warp, lane);
    typename Mma::FragmentC acc;
    acc.clear();
    mma(k/32, acc, a, b, acc);

    const int row = tile.col_low + (lane & 16) + (lane & 4)*2 + (lane & 1);
    const float scale = !Gate && scales ? scales[tile.expert] : 1.0f;
#pragma unroll
    for (int i = 0; i < M/8; ++i) {
        if (!Gate && (i & 2)) {
            continue;
        }
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const int r = row + (i/4)*32 + (i%2)*4 + j;
            if constexpr (!Gate) {
                // Exchange four columns so each store covers a full 32-byte sector.
                const int c = col + warp*32 + (lane & 8)/2 + (lane & 2);
                float v[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int e = i*8 + j + (k/2)*4 + k%2;
                    const float lo = acc[e]*scale;
                    const float hi = acc[e+16]*scale;
                    const float other = __shfl_xor_sync(0xffffffff, (lane & 8) ? lo : hi, 8);
                    v[2*k] = lane & 8 ? other : lo;
                    v[2*k+1] = lane & 8 ? hi : other;
                }
                if (r < tile.col_high) {
                    auto * y = reinterpret_cast<float2 *>(dst + out[r]*2816 + c);
                    y[0] = make_float2(v[0], v[2]);
                    y[4] = make_float2(v[1], v[3]);
                    y[8] = make_float2(v[4], v[6]);
                    y[12] = make_float2(v[5], v[7]);
                }
            } else if (r < tile.col_high) {
                const int c = (col + warp*32)/2 + (lane & 8) + (lane & 2) + (i & 2)*2;
                const float g = acc[i*8+j];
                const float u = acc[i*8+j+4];
                const float g1 = acc[i*8+j+1];
                const float u1 = acc[i*8+j+5];
                const float a = u * (0.5f*g*(1.f+tanhf(0.7978845608028654f*g*(1.f+0.044715f*g*g))));
                const float b = u1 * (0.5f*g1*(1.f+tanhf(0.7978845608028654f*g1*(1.f+0.044715f*g1*g1))));
                if constexpr (Chain) {
                    // Write the down iterator's nibble order directly in expert order.
                    const int offset = (c/32)*32 + (c%16/4)*8 + (c%4)/2 + (c%32/16)*2;
                    half * row_out = reinterpret_cast<half *>(dst) + r*704;
                    row_out[offset] = __float2half(a);
                    row_out[offset+4] = __float2half(b);
                } else {
                    *reinterpret_cast<float2 *>(dst + out[r]*704 + c) = make_float2(a, b);
                }
            }
        }
    }
}

template<bool Gate, int M, bool Chain, bool Tiled>
static __device__ __forceinline__ void expert_tile(const H * x, const H * w, float * dst, const int * src, const int * out, const ggml_cuda_mm_id_tile_spec * tiles, const float * scales, int col_block, int tile_index) {
    using namespace cutlass;
    using Device = gemm::device::Gemm<H, layout::RowMajor, H, layout::ColumnMajor, float, layout::RowMajor,
            float, arch::OpClassTensorOp, arch::Sm70, gemm::GemmShape<M,128,32>, gemm::GemmShape<M,32,32>,
            gemm::GemmShape<8,8,4>, epilogue::thread::LinearCombination<float,4,float,float>,
            gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8, false>;
    using Op = typename Device::GemmKernel::Mma;
    using Mma = gemm::threadblock::MmaPipelined<typename Op::Shape,
            Iterator<typename Op::IteratorA, true, true, Gate ? Weight::routed : Weight::activation>, typename Op::SmemIteratorA,
            Iterator<typename Op::IteratorB, false, true, Tiled ? (Gate ? Weight::tiled_gate : Weight::tiled_down) : (Gate ? Weight::expert_gate : Weight::expert_down)>, typename Op::SmemIteratorB,
            float, layout::RowMajor, typename Op::Policy>;
    static_assert(sizeof(typename Mma::SharedStorage) <= 24576);
    expert_mma<Mma,Gate,M,Chain>(x,w,dst,src,out,tiles,scales,col_block,tile_index);
}

template<bool Gate, bool Chain, bool Tiled>
static __global__ void expert_kernel(const H * x, const H * w, float * dst, const int * src, const int * out, const ggml_cuda_mm_id_tile_spec * tiles, const float * scales, int count) {
    // Pair adjacent row tiles to share each weight tile through L2.
    const int tile_index = blockIdx.y*2 + blockIdx.x%2;
    if (tile_index >= count) {
        return;
    }
    const auto t = tiles[tile_index];
    if (t.col_low >= t.col_high) { return; }
    const int col_block = blockIdx.x/2;
    if (t.col_high - t.col_low > 32) {
        expert_tile<Gate,64,Chain,Tiled>(x,w,dst,src,out,tiles,scales,col_block,tile_index);
    } else {
        expert_tile<Gate,32,Chain,Tiled>(x,w,dst,src,out,tiles,scales,col_block,tile_index);
    }
}

template<class Mma, int M, int N, int WM>
__global__ void gated_mma(const H * x, const H * gate, const H * up, float * dst, int m, int n, int k) {
    extern __shared__ __align__(16) unsigned char storage[];
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.y * M;
    int col = blockIdx.x * N;
    typename Mma::IteratorA::Params pa(cutlass::layout::RowMajor{k});
    typename Mma::IteratorB::Params pb(cutlass::layout::ColumnMajor{k});
    typename Mma::IteratorA a(pa, const_cast<H *>(x), {m,k}, threadIdx.x, {row,0}, nullptr);
    typename Mma::IteratorB b(pb, const_cast<H *>(gate), {k,2*n}, threadIdx.x, {0,col}, reinterpret_cast<const int *>(up));
    Mma mma(*reinterpret_cast<typename Mma::SharedStorage *>(storage), threadIdx.x, warp, lane);
    typename Mma::FragmentC acc;
    acc.clear();
    mma(k/32, acc, a, b, acc);

    // SM70 FP32 fragments hold gate in slots 0..3 and up in slots 4..7.
    row += warp % (M/WM) * WM + ((lane & 16) + (lane & 4)*2) + (lane & 1);
    col = col/2 + warp / (M/WM) * 16 + (lane & 8) + (lane & 2);
#pragma unroll
    for (int i = 0; i < WM/8; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int r = row + (i/4)*32 + (i%2)*4 + (j & 2);
            int c = col + (i & 2)*2 + (j & 1);
            float g = acc[i*8+j];
            float u = acc[i*8+j+4];
            if (r < m) {
                dst[r*n+c] = u * (0.5f*g*(1.f+tanhf(0.7978845608028654f*g*(1.f+0.044715f*g*g))));
            }
        }
    }
}

template<int M, int N, int WM, int WN, int Width = 8, Weight Format = Weight::fp16>
void launch(const half * x, const half * w, float * dst, int rows, cudaStream_t stream, int n = dim, int k = dim, const half * up = nullptr) {
    using namespace cutlass;
    using Swizzle = gemm::threadblock::GemmIdentityThreadblockSwizzle<Width>;
    using Device = gemm::device::Gemm<H, layout::RowMajor, H, layout::ColumnMajor, float, layout::RowMajor,
            float, arch::OpClassTensorOp, arch::Sm70, gemm::GemmShape<M,N,32>, gemm::GemmShape<WM,WN,32>,
            gemm::GemmShape<8,8,4>, epilogue::thread::LinearCombination<float,4,float,float>, Swizzle, 2, 8, 8, false>;
    using Base = typename Device::GemmKernel;
    using Op = typename Base::Mma;
    using Mma = gemm::threadblock::MmaPipelined<typename Op::Shape,
            Iterator<typename Op::IteratorA, true, M == 64, Format == Weight::packed_q4 || (Format == Weight::gated_q4 || Format == Weight::paired_q4) ? Weight::activation : Weight::fp16>, typename Op::SmemIteratorA,
            Iterator<typename Op::IteratorB, false, M == 64, Format>, typename Op::SmemIteratorB,
            float, layout::RowMajor, typename Op::Policy>;
    using Kernel = gemm::kernel::Gemm<Mma, typename Base::Epilogue, Swizzle, false>;
    static_assert(sizeof(typename Kernel::SharedStorage) <= 48 * 1024);
    if constexpr ((Format == Weight::gated_q4 || Format == Weight::paired_q4)) {
        static_assert(WN == 32);
        gated_mma<Mma,M,N,WM><<<dim3(2*n/N,(rows+M-1)/M),Kernel::kThreadCount,sizeof(typename Mma::SharedStorage),stream>>>(
                reinterpret_cast<const H *>(x), reinterpret_cast<const H *>(w), reinterpret_cast<const H *>(up), dst, rows, n, k);
    } else {
        gemm::GemmCoord tiles((rows+M-1) / M, n / N, 1);
        typename Kernel::Params params({rows, n, k}, tiles,
                {reinterpret_cast<H *>(const_cast<half *>(x)), k}, {reinterpret_cast<H *>(const_cast<half *>(w)), k},
                {dst, n}, {dst, n}, {1.f, 0.f});
        cutlass::Kernel<Kernel><<<Swizzle().get_grid_shape(tiles), Kernel::kThreadCount, sizeof(typename Kernel::SharedStorage), stream>>>(params);
    }
}
} // namespace

#include "direct.cuh"

namespace {
enum class Mode { automatic, direct, square };

Mode mode() {
    static const Mode selected = [] {
        const char * value = std::getenv("GGML_CUDA_VOLTA_FP16_MODE");
        if (value && !std::strcmp(value, "direct")) {
            return Mode::direct;
        }
        if (value && !std::strcmp(value, "square")) {
            return Mode::square;
        }
        return Mode::automatic;
    }();
    return selected;
}

int split_count(int rows) {
    switch (rows) {
        case 1:
        case 2:  return mode() == Mode::direct ? 2 : 0;
        case 16: return mode() == Mode::direct ? 4 : 0;
        case 4:
        case 8:
        case 32:
        case 64: return 4;
        default: return 0;
    }
}
} // namespace

size_t ggml_cuda_volta_fp16_workspace(int rows) {
    return size_t(split_count(rows)) * rows * dim;
}

bool ggml_cuda_volta_fp16(const half * x, const half * w, float * dst, int rows, cudaStream_t stream, float * tmp) {
    if ((uintptr_t(x) | uintptr_t(w) | uintptr_t(dst)) & 15) {
        return false;
    }
    const int parts = split_count(rows);
    if (parts) {
        if (!tmp) {
            return false;
        }
        if (rows <= 8) {
            direct<8,32,32,1,1>(x, w, dst, rows, stream, tmp, parts);
        } else if (rows == 16) {
            direct<16,64,32,2,2>(x, w, dst, rows, stream, tmp, parts);
        } else if (rows == 32) {
            direct<32,64,32,2,2>(x, w, dst, rows, stream, tmp, parts);
        } else {
            direct<64,64,32,2,2>(x, w, dst, rows, stream, tmp, parts);
        }
    } else if (mode() == Mode::direct && rows == 128) {
        direct<64,64,32,2,2,2>(x, w, dst, rows, stream);
    } else if (mode() == Mode::direct && rows == 1024) {
        direct<64,64,32,2,2,8>(x, w, dst, rows, stream);
    } else if (mode() == Mode::direct && rows == 4096) {
        direct<64,128,64,2,2,2>(x, w, dst, rows, stream);
    } else if (mode() == Mode::square && rows == 4096) {
        launch<128,128,64,64,1>(x, w, dst, rows, stream);
    } else if (rows == 128) {
        launch<64,64,32,32>(x, w, dst, rows, stream);
    } else if (rows == 512 || rows == 1024) {
        launch<128,256,64,64>(x, w, dst, rows, stream);
    } else if (rows == 2048 || rows == 4096) {
        // Each group of 640 rows fills 80 SMs. Split the last wave into smaller tiles.
        const int main = rows / 640 * 640;
        launch<128,256,64,64>(x, w, dst, main, stream);
        launch<128,128,64,32>(x + main * dim, w, dst + main * dim, rows - main, stream);
    } else {
        return false;
    }
    return true;
}

void ggml_cuda_volta_q4_fp16(const half * x, const void * weights, float * dst, int rows, cudaStream_t stream) {
    const half * w = static_cast<const half *>(weights);
    if (rows == 128) {
        launch<64,64,32,32,8,Weight::q4>(x, w, dst, rows, stream);
    } else {
        launch<128,256,64,64,8,Weight::q4>(x, w, dst, rows, stream);
    }
}

void ggml_cuda_volta_q4_geglu(const half * x, const void * gate, const void * up, float * dst, int m, int n, int k, cudaStream_t stream, bool paired) {
    if (paired && m >= 256) {
        launch<128,128,64,32,8,Weight::paired_q4>(x, static_cast<const half *>(gate), dst, m, stream, n, k, static_cast<const half *>(up));
    } else if (paired) {
        launch<64,64,32,32,8,Weight::paired_q4>(x, static_cast<const half *>(gate), dst, m, stream, n, k, static_cast<const half *>(up));
    } else if (m == 128) {
        launch<64,64,32,32,8,Weight::gated_q4>(x, static_cast<const half *>(gate), dst, m, stream, n, k, static_cast<const half *>(up));
    } else {
        launch<128,128,64,32,8,Weight::gated_q4>(x, static_cast<const half *>(gate), dst, m, stream, n, k, static_cast<const half *>(up));
    }
}

#include "packed-q4.cuh"

void ggml_cuda_volta_q4_experts(const float * x, const void * w, float * dst, half * compact,
        const int * src, const int * out, const ggml_cuda_mm_id_tile_spec * tiles, int count, int rows, bool gate, cudaStream_t stream, const float * scales, bool tiled) {
    gather_half<<<rows,256,0,stream>>>(x, compact, gate ? nullptr : src, gate ? 2816 : 704);
    auto fn = gate ? (tiled ? expert_kernel<true,false,true> : expert_kernel<true,false,false>) :
                     (tiled ? expert_kernel<false,false,true> : expert_kernel<false,false,false>);
    fn<<<dim3(2*(gate ? 11 : 22),(count+1)/2),128,24576,stream>>>(reinterpret_cast<const H *>(compact), static_cast<const H *>(w), dst, src, out, tiles, scales, count);
}

void ggml_cuda_volta_q4_ffn(const float * x, const void * gate, const void * down, const float * scales,
        float * dst, half * input, half * hidden, const int * src, const int * out,
        const ggml_cuda_mm_id_tile_spec * tiles, int count, int tokens, cudaStream_t stream, bool tiled) {
    gather_half<<<tokens,256,0,stream>>>(x, input, nullptr, 2816);
    auto first = tiled ? expert_kernel<true,true,true> : expert_kernel<true,true,false>;
    auto second = tiled ? expert_kernel<false,false,true> : expert_kernel<false,false,false>;
    first<<<dim3(22,(count+1)/2),128,24576,stream>>>(reinterpret_cast<const H *>(input),
        static_cast<const H *>(gate), reinterpret_cast<float *>(hidden), src, out, tiles, nullptr, count);
    second<<<dim3(44,(count+1)/2),128,24576,stream>>>(reinterpret_cast<const H *>(hidden),
        static_cast<const H *>(down), dst, src, out, tiles, scales, count);
}

namespace {
template<bool Expert>
__global__ void pack_vector(const float4 * x, uint4 * dst, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float4 * v = x + (Expert ? i/4*8+i%4 : i*2);
    const float4 a = v[0];
    const float4 b = v[Expert ? 4 : 1];
    uint4 data;
    half2 * h = reinterpret_cast<half2 *>(&data);
    if constexpr (Expert) {
        data = pack_expert_row(a, b);
    } else {
        h[0] = __floats2half2_rn(a.x, a.y);
        h[1] = __floats2half2_rn(a.z, a.w);
        h[2] = __floats2half2_rn(b.x, b.y);
        h[3] = __floats2half2_rn(b.z, b.w);
    }
    dst[i] = data;
}

template<bool Expert, bool Fuse, int K, bool Chain = false, bool Adapter = false, int Unroll = 4>
__device__ __forceinline__ void q4_mma_vec_tile(int tile, const uint4 * w, const uint4 * x, float * dst, int n, int size, const int * ids, const uint4 * mate, bool upper, const float * expert_scales,
        const float2 * adapter = nullptr, const float2 * rank = nullptr, float alpha = 0.0f) {
    constexpr int groups = K == 22 ? 8 : 16;
    constexpr int parts = Fuse ? groups/2 : groups;
    const int blocks = K ? K : size;
    const int lane = threadIdx.x % 32;
    // Each eight-lane group handles one K block for eight output channels.
    const int group = threadIdx.x/32*4 + lane/4%4;
    const int col = tile*8 + lane%4 + (lane & 16)/4;
    const int side = Fuse ? group/parts : 0;
    int row = col;
    int stride = n;
    const half * scales;
    float factor = 1.0f;
    if constexpr (Expert) {
        const int id = ids[blockIdx.y];
        if (id < 0) {
            if (!Chain && threadIdx.x < 8) dst[blockIdx.y*n+tile*8+threadIdx.x] = 0;
            return;
        }
        if (blocks == 88) {
            row = (col%704)/16*32 + col%16 + 16*(Fuse ? side : col/704);
        } else {
            x += blockIdx.y*blocks*4;
            if (expert_scales) factor = expert_scales[id];
        }
        // Each group contains 32 uint4 weights and 32 FP16 scales.
        w += (id*(n*(Fuse ? 2 : 1)/32)+row/32)*blocks*36;
        scales = reinterpret_cast<const half *>(w+32) + row%32;
        w += row%32;
        stride = 36;
    } else {
        if (mate) {
            if (bool(col & 16) != upper) w = mate;
            row = (col & ~16) + 16*(Fuse ? side : upper);
        }
        scales = reinterpret_cast<const half *>(w+n*blocks) + row;
        w += row;
    }

    float delta = 0.0f;
    if constexpr (Adapter) {
        static_assert(!Expert && !Fuse && !Chain);
        const int r = tile*8 + threadIdx.x/16;
        const int lane8 = threadIdx.x%8;
        const float2 a = adapter[r*8 + lane8];
        const float2 b = rank[lane8];
        delta += a.x*b.x;
        delta += a.y*b.y;
    }

    // The final MMA must run on all lanes, even for K = 704 (22 blocks).
    float acc[8] = {};
#pragma unroll Unroll
    for (int p = group%parts; p < ((blocks+3)&~3); p += parts) {
        uint4 words{};
        if (p < blocks) {
            asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(words.x), "=r"(words.y), "=r"(words.z), "=r"(words.w) : "l"(w+p*stride));
        }
        const half2 d = p < blocks ? __half2half2(__ldg(scales + p*(Expert ? 288 : n))) : __float2half2_rn(0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 a = p < blocks ? __ldg(x + p*4+i) : uint4{};
            const uint4 b = decode_q4(reinterpret_cast<const unsigned *>(&words)[i], d);
            mma884(acc, {a.x,a.y}, {b.x,b.y});
            mma884(acc, {a.z,a.w}, {b.z,b.w});
        }
    }

    // The input vector is replicated across the MMA rows. Each lane keeps one column.
    __shared__ float sums[8][groups+1];
    const float2 pair = lane & 16 ? make_float2(acc[4], acc[5]) : make_float2(acc[0], acc[1]);
    sums[col%8][group] = lane & 1 ? pair.y : pair.x;
    __syncthreads();
    const int i = threadIdx.x/groups;
    float v = sums[i][threadIdx.x%groups];
#pragma unroll
    for (int offset = parts/2; offset > 0; offset /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    if constexpr (Fuse) {
        const float up = __shfl_xor_sync(0xffffffff, v, parts);
        v = up*(0.5f*v*(1.f+tanhf(0.7978845608028654f*v*(1.f+0.044715f*v*v))));
    }
    if constexpr (Adapter) {
#pragma unroll
        for (int offset = 4; offset; offset /= 2) {
            delta += __shfl_xor_sync(0xffffffff, delta, offset, 8);
        }
        v += __fmul_rn(delta, alpha);
    }
    if (threadIdx.x%groups == 0) {
        if constexpr (Chain) {
            static_assert(Expert && Fuse && K == 88);
            // Store the gate result in the FP16 order consumed by the down projection.
            const unsigned c = tile*8 + i;
            const unsigned offset = c/32*32 + c%16/4*8 + c%4/2 + c%32/16*2 + c%2*4;
            reinterpret_cast<half *>(dst)[blockIdx.y*n+offset] = __float2half_rn(v);
        } else {
            dst[blockIdx.y*n+tile*8+i] = v*factor;
        }
    }
}

template<bool Expert, bool Fuse, int K, bool Chain = false>
__global__ void q4_mma_vec(const uint4 * w, const uint4 * x, float * dst, int n, int size, const int * ids, const uint4 * mate, bool upper, const float * expert_scales) {
    q4_mma_vec_tile<Expert,Fuse,K,Chain>(blockIdx.x, w, x, dst, n, size, ids, mate, upper, expert_scales);
}

template<int K>
static __global__ void q4_lora_vec(const uint4 * w, const uint4 * x, float * dst, int n,
                                   const float2 * adapter, const float2 * rank, float alpha) {
    q4_mma_vec_tile<false,false,K,false,true>(blockIdx.x, w, x, dst, n, K, nullptr, nullptr, false, nullptr,
        adapter, rank, alpha);
}

static __global__ void q4_qkv_vec(const uint4 * x, const uint4 * q, const uint4 * k, const uint4 * v,
                                  float * qo, float * ko, float * vo) {
    const int tile = blockIdx.x;
    const bool query = tile < 512;
    const bool key = tile < 768;
    q4_mma_vec_tile<false,false,88,false,false,6>(tile - (query ? 0 : key ? 512 : 768), query ? q : key ? k : v, x,
            query ? qo : key ? ko : vo, query ? 4096 : 2048, 88, nullptr, nullptr, false, nullptr);
}
}

void ggml_cuda_volta_q4_lora(const void * w, const half * x, float * dst, int n, int k,
                              const float2 * adapter, const float2 * rank, float alpha, cudaStream_t stream) {
    auto fn = k == 2816 ? q4_lora_vec<88> : k == 4096 ? q4_lora_vec<128> : q4_lora_vec<256>;
    fn<<<n/8,128,0,stream>>>(static_cast<const uint4 *>(w), reinterpret_cast<const uint4 *>(x), dst, n,
        adapter, rank, alpha);
}

void ggml_cuda_volta_q4_qkv(const float * x, half * tmp, const void * q, const void * k, const void * v,
                             float * qo, float * ko, float * vo, cudaStream_t stream) {
    pack_vector<false><<<6,64,0,stream>>>(reinterpret_cast<const float4 *>(x), reinterpret_cast<uint4 *>(tmp), 352);
    q4_qkv_vec<<<1024,128,0,stream>>>(reinterpret_cast<const uint4 *>(tmp), static_cast<const uint4 *>(q),
        static_cast<const uint4 *>(k), static_cast<const uint4 *>(v), qo, ko, vo);
}

void ggml_cuda_volta_q4_vec(const void * w, const float * x, half * tmp, float * dst, int n, int k,
        const int * ids, const void * mate, bool upper, bool fuse, cudaStream_t stream) {
    const int rows = ids && k == 704 ? 8 : 1;
    auto pack = ids ? pack_vector<true> : pack_vector<false>;
    // A fused rank-16 projection can supply the packed input directly.
    if (x) {
        pack<<<(rows*k+511)/512,64,0,stream>>>(reinterpret_cast<const float4 *>(x), reinterpret_cast<uint4 *>(tmp), rows*k/8);
    }
    auto fn = q4_mma_vec<false,false,0>;
    if (ids) {
        fn = k == 704 ? q4_mma_vec<true,false,22> : fuse ? q4_mma_vec<true,true,88> : q4_mma_vec<true,false,88>;
    } else if (k == 2816) {
        fn = fuse ? q4_mma_vec<false,true,88> : q4_mma_vec<false,false,88>;
    } else if (k == 4096) {
        fn = q4_mma_vec<false,false,128>;
    }
    const int threads = ids && k == 704 ? 64 : 128;
    fn<<<dim3(n/8,ids ? 8 : 1),threads,0,stream>>>(static_cast<const uint4 *>(w),
        reinterpret_cast<const uint4 *>(tmp),dst,n,k/32,ids,static_cast<const uint4 *>(mate),upper,nullptr);
}

void ggml_cuda_volta_q4_down_vec(const void * w, const float * x, half * tmp, float * dst,
        const int * ids, const float * scales, cudaStream_t stream) {
    pack_vector<true><<<11,64,0,stream>>>(reinterpret_cast<const float4 *>(x), reinterpret_cast<uint4 *>(tmp), 704);
    q4_mma_vec<true,false,22><<<dim3(352,8),64,0,stream>>>(static_cast<const uint4 *>(w),
        reinterpret_cast<const uint4 *>(tmp),dst,2816,22,ids,nullptr,false,scales);
}

void ggml_cuda_volta_q4_ffn_vec(const float * x, const void * gate, const void * down, const float * scales,
        float * dst, half * input, half * hidden, const int * ids, cudaStream_t stream) {
    pack_vector<true><<<6,64,0,stream>>>(reinterpret_cast<const float4 *>(x), reinterpret_cast<uint4 *>(input), 352);
    q4_mma_vec<true,true,88,true><<<dim3(88,8),128,0,stream>>>(static_cast<const uint4 *>(gate),
        reinterpret_cast<const uint4 *>(input), reinterpret_cast<float *>(hidden), 704, 88, ids, nullptr, false, nullptr);
    q4_mma_vec<true,false,22><<<dim3(352,8),64,0,stream>>>(static_cast<const uint4 *>(down),
        reinterpret_cast<const uint4 *>(hidden), dst, 2816, 22, ids, nullptr, false, scales);
}
