#include "kernel.cuh"
#include "../mmid.cuh"

#include <cutlass/gemm/device/gemm.h>
#include <cub/block/block_scan.cuh>
#include <cooperative_groups.h>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace {
using H = cutlass::half_t;
constexpr int dim = 4096;
enum class Weight { fp16, q4, packed_q4, direct_q4, gated_q4, paired_q4, activation, routed, tiled_gate, tiled_down, expert_gate, expert_down };

template<Weight Format>
constexpr bool is_packed_dense = Format == Weight::packed_q4 || Format == Weight::direct_q4 || Format == Weight::gated_q4 || Format == Weight::paired_q4;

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
template<class Base, bool A, bool CacheL1, Weight Format = Weight::fp16, bool Chain = false>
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
    static constexpr int routed_iters = Format == Weight::routed ? Map::Iterations::kStrided : 1;
    int routed_offsets[routed_iters];

    CUTLASS_DEVICE Iterator(const typename Base::Params & params, H * data, cutlass::MatrixCoord extent,
                            int tid, cutlass::MatrixCoord offset, const int * indices)
        : Base(params, data, extent, tid, offset, indices) {
        auto t = Map::initial_offset(tid);
        int row = (A ? offset.row() : offset.column()) + t.strided();
        // Map independent output columns to aligned half2 and float4 stores on SM70.
        if constexpr (Chain && (Format == Weight::tiled_gate || Format == Weight::expert_gate)) {
            row = (row & ~3) + (row & 1)*2 + (row & 2)/2;
        } else if constexpr (Format == Weight::tiled_down || Format == Weight::expert_down || Format == Weight::direct_q4) {
            row = (row & ~6) + (row & 2)*2 + (row & 4)/2;
        }
        if constexpr (Format == Weight::routed) {
            const int first = indices[row < extent.row() ? row : 0];
            ptr = data + first * extent.column() + t.contiguous();
            routed_offsets[0] = 0;
            CUTLASS_PRAGMA_UNROLL
            for (int i = 1; i < routed_iters; ++i) {
                const int ri = row + i*Map::Delta::kStrided;
                routed_offsets[i] = (indices[ri < extent.row() ? ri : 0] - first)*extent.column();
            }
        } else if constexpr (Format == Weight::activation) {
            stride = extent.column();
            ptr = data + row * stride + t.contiguous();
        } else if constexpr (is_packed_dense<Format>) {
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
        if constexpr (is_packed_dense<Format>) {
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

    CUTLASS_DEVICE void load_packed(int i, unsigned & q, unsigned short & scale) {
        if constexpr (is_packed_dense<Format>) {
            int row = i*Map::Delta::kStrided;
            bool upper = false;
            if constexpr (Format == Weight::paired_q4 || Format == Weight::gated_q4) {
                constexpr int group = Format == Weight::paired_q4 ? 32 : 16;
                row += start;
                upper = row & group;
                row = (row/(2*group))*group + row%group;
            }
            q = reinterpret_cast<const unsigned *>(upper ? up : ptr)[row*4];
            scale = __half_as_ushort((upper ? up_scales : scales)[row]);
        } else {
            static_assert(Map::Iterations::kStrided == 4 && Map::Delta::kStrided == 8);
            q = __ldg(reinterpret_cast<const unsigned *>(ptr + i*64));
            scale = __ldg(reinterpret_cast<const unsigned short *>(scales + i*8));
        }
    }

    CUTLASS_DEVICE void load(typename Base::Fragment & fragment) {
        static_assert(Map::kElementsPerAccess == 8 && Map::Iterations::kContiguous == 1);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < Map::Iterations::kStrided; ++i) {
            if (live) {
                if constexpr (is_packed_dense<Format> || Format == Weight::tiled_gate || Format == Weight::tiled_down) {
                    unsigned q;
                    unsigned short s;
                    load_packed(i, q, s);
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
                const H * p = ptr + (Format == Weight::routed ? routed_offsets[i] : i * Map::Delta::kStrided * (Format == Weight::activation ? stride : dim));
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

// Fetch packed weights for the next K tile. Decode just before the shared store.
template<class Base, Weight Format, bool Chain = false>
struct PackedWeightIterator : Iterator<Base, false, true, Format, Chain> {
    using Parent = Iterator<Base, false, true, Format, Chain>;
    using Map = typename Parent::Map;
    using Fragment = cutlass::Array<unsigned, 2 * Map::Iterations::kStrided>;
    using Parent::Parent;

    CUTLASS_DEVICE void load(Fragment & fragment) {
        static_assert(Map::kElementsPerAccess == 8 && Map::Iterations::kContiguous == 1);
        if (!this->live) {
            return;
        }
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < Map::Iterations::kStrided; ++i) {
            unsigned short scale;
            this->load_packed(i, fragment[2*i], scale);
            fragment[2*i+1] = scale;
        }
    }
};

template<class Packed, class Unpacked>
struct DequantWeightFragment {
    CUTLASS_DEVICE Unpacked operator()(const Packed & packed) const {
        Unpacked unpacked;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < Packed::kElements / 2; ++i) {
            const half scale = __ushort_as_half(static_cast<unsigned short>(packed[2*i+1]));
            reinterpret_cast<uint4 *>(&unpacked)[i] = decode_q4(packed[2*i], __half2half2(scale));
        }
        return unpacked;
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

template<class Fragment>
static __device__ __forceinline__ void store_quads(float4 * dst, const Fragment & acc, int index, float scale) {
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int i = index + b*4;
        dst[b*4] = make_float4(acc[i]*scale, acc[i+1]*scale, acc[i+16]*scale, acc[i+17]*scale);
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

    constexpr int wm = Mma::Operator::Shape::kM, wn = Mma::Operator::Shape::kN;
    const int row = tile.col_low + warp%(M/wm)*wm + (lane & 16) + (lane & 4)*2 + (lane & 1);
    const float scale = !Gate && scales ? scales[tile.expert] : 1.0f;
#pragma unroll
    for (int i = 0; i < wm*wn/256; ++i) {
        if (!Gate && (i & 2)) {
            continue;
        }
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const int r = row + (i/4%(wm/32))*32 + (i%2)*4 + j;
            const int warp_col = warp/(M/wm)*wn + i/(wm/8)*32;
            if constexpr (!Gate) {
                if (r < tile.col_high) {
                    const int c = col + warp_col + (lane & 8) + (lane & 2)*2;
                    auto * y = reinterpret_cast<float4 *>(dst + out[r]*2816 + c);
                    store_quads(y, acc, i*8 + j, scale);
                }
            } else if (r < tile.col_high) {
                const int c = (col + warp_col)/2 + (lane & 8) + (lane & 2) + (i & 2)*2;
                const float g = acc[i*8+j];
                const float u = acc[i*8+j+4];
                const float g1 = acc[i*8+j+1];
                const float u1 = acc[i*8+j+5];
                const float a = u * (0.5f*g*(1.f+tanhf(0.7978845608028654f*g*(1.f+0.044715f*g*g))));
                const float b = u1 * (0.5f*g1*(1.f+tanhf(0.7978845608028654f*g1*(1.f+0.044715f*g1*g1))));
                if constexpr (Chain) {
                    // Write the down iterator's nibble order directly in expert order.
                    const int offset = (c/32)*32 + (c%16/4)*8 + (c%4)*2 + (c%32/16)*2;
                    half * row_out = reinterpret_cast<half *>(dst) + r*704;
                    *reinterpret_cast<half2 *>(row_out + offset) = __floats2half2_rn(a,b);
                } else {
                    *reinterpret_cast<float2 *>(dst + out[r]*704 + c) = make_float2(a, b);
                }
            }
        }
    }
}

template<bool Gate, int M, bool Chain, bool Tiled, bool Delayed = false>
static __device__ __forceinline__ void expert_tile(const H * x, const H * w, float * dst, const int * src, const int * out, const ggml_cuda_mm_id_tile_spec * tiles, const float * scales, int col_block, int tile_index) {
    using namespace cutlass;
    using Warp = std::conditional_t<M == 128, gemm::GemmShape<64,64,32>, gemm::GemmShape<M,32,32>>;
    using Device = gemm::device::Gemm<H, layout::RowMajor, H, layout::ColumnMajor, float, layout::RowMajor,
            float, arch::OpClassTensorOp, arch::Sm70, gemm::GemmShape<M,128,32>, Warp,
            gemm::GemmShape<8,8,4>, epilogue::thread::LinearCombination<float,4,float,float>,
            gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8, false>;
    using Op = typename Device::GemmKernel::Mma;
    using A = Iterator<typename Op::IteratorA, true, true, Gate ? Weight::routed : Weight::activation>;
    constexpr Weight format = Tiled ? (Gate ? Weight::tiled_gate : Weight::tiled_down) : (Gate ? Weight::expert_gate : Weight::expert_down);
    using B = std::conditional_t<Delayed,
            PackedWeightIterator<typename Op::IteratorB, format, Chain>,
            Iterator<typename Op::IteratorB, false, true, format, Chain>>;
    using IdentityA = NumericArrayConverter<H, H, A::Fragment::kElements>;
    using TransformB = std::conditional_t<Delayed,
            DequantWeightFragment<typename B::Fragment, typename Op::IteratorB::Fragment>,
            NumericArrayConverter<H, H, B::Fragment::kElements>>;
    using Mma = gemm::threadblock::MmaPipelined<typename Op::Shape, A, typename Op::SmemIteratorA, B,
            typename Op::SmemIteratorB, float, layout::RowMajor, typename Op::Policy, IdentityA, TransformB>;
    static_assert(sizeof(typename Mma::SharedStorage) <= (M == 128 ? 32768 : 24576));
    expert_mma<Mma,Gate,M,Chain>(x,w,dst,src,out,tiles,scales,col_block,tile_index);
}

constexpr int expert_count = 128;
constexpr int expert_tile_rows = 64;
constexpr int expert_tall_rows = 128;
constexpr int expert_tall_min = 97;
constexpr int expert_tile_group_size = 4;

template<bool Tall>
static __global__ void compact_expert_tiles(const ggml_cuda_mm_id_tile_spec * tails,
        ggml_cuda_mm_id_tile_spec * tiles, int capacity) {
    using Scan = cub::BlockScan<int, expert_count>;
    __shared__ Scan::TempStorage scan;
    const int expert = threadIdx.x;
    const int begin = tails[expert].expert_begin;
    const int end = tails[expert].col_high;
    const int rows = end - begin;
    int tall_count = 0;
    if constexpr (Tall) {
        tall_count = rows/expert_tall_rows + (rows%expert_tall_rows >= expert_tall_min);
    }
    const int short_rows = max(0, rows - tall_count*expert_tall_rows);
    const int short_count = (short_rows + expert_tile_rows - 1)/expert_tile_rows;
    int offset, total;
    Scan(scan).ExclusiveSum(short_count, offset, total);
    if (expert == 0) {
        tiles[capacity].col_high = total;
    }
    for (int i = 0; i < short_count; ++i) {
        const int row = begin + tall_count*expert_tall_rows + i*expert_tile_rows;
        tiles[offset+i] = {expert, row, min(row + expert_tile_rows, end), 0};
    }
    if constexpr (Tall) {
        __syncthreads();
        Scan(scan).ExclusiveSum(tall_count, offset, total);
        if (expert == 0) {
            tiles[capacity].expert_begin = total;
        }
        // Grow the tall list from the opposite end of the same allocation.
        for (int i = 0; i < tall_count; ++i) {
            const int row = begin + i*expert_tall_rows;
            tiles[capacity-1-offset-i] = {expert, row, min(row + expert_tall_rows, end), 0};
        }
    }
}

template<bool Gate, bool Chain, bool Tiled, bool Delayed = false, bool Compact = false, bool Tall = false>
static __global__ void expert_kernel(const H * x, const H * w, float * dst, const int * src, const int * out, const ggml_cuda_mm_id_tile_spec * tiles, const float * scales, int count, const int * compact_count) {
    const auto run = [&](int col, int index) {
        const auto t = tiles[index];
        const int rows = t.col_high - t.col_low;
        if (rows <= 0) { return; }
        if constexpr (Tall) {
            expert_tile<Gate,expert_tall_rows,Chain,Tiled,Delayed>(x,w,dst,src,out,tiles,scales,col,index);
        } else if (rows > 32) {
            expert_tile<Gate,64,Chain,Tiled,Delayed>(x,w,dst,src,out,tiles,scales,col,index);
        } else {
            expert_tile<Gate,32,Chain,Tiled,Delayed>(x,w,dst,src,out,tiles,scales,col,index);
        }
    };
    if constexpr (Compact) {
        constexpr int columns = Gate ? 11 : 22;
        const int total = *compact_count;
        const int id = blockIdx.x;
        if (id >= total*columns) { return; }
        const int group = id/(expert_tile_group_size*columns);
        const int first = group*expert_tile_group_size;
        const int size = min(total - first, expert_tile_group_size);
        const int within = id % (expert_tile_group_size*columns);
        const int index = first + within%size;
        run(within/size, Tall ? count-1-index : index);
    } else {
        const int index = blockIdx.y*2 + blockIdx.x%2;
        if (index < count) { run(blockIdx.x/2, index); }
    }
}

template<class Mma, int M, int N, int WM, bool Direct, class Output>
__global__ void dense_mma(const H * x, const H * gate, const H * up, Output * dst, int m, int n, int k) {
    extern __shared__ __align__(16) unsigned char storage[];
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.y * M;
    int col = blockIdx.x * N;
    typename Mma::IteratorA::Params pa(cutlass::layout::RowMajor{k});
    typename Mma::IteratorB::Params pb(cutlass::layout::ColumnMajor{k});
    typename Mma::IteratorA a(pa, const_cast<H *>(x), {m,k}, threadIdx.x, {row,0}, nullptr);
    typename Mma::IteratorB b(pb, const_cast<H *>(gate), {k,Direct ? n : 2*n}, threadIdx.x, {0,col}, reinterpret_cast<const int *>(up));
    Mma mma(*reinterpret_cast<typename Mma::SharedStorage *>(storage), threadIdx.x, warp, lane);
    typename Mma::FragmentC acc;
    acc.clear();
    mma(k/32, acc, a, b, acc);

    row += warp%(M/WM)*WM + (lane & 16) + (lane & 4)*2 + (lane & 1);
    if constexpr (Direct) {
        static_assert(WM == 64 && Mma::Operator::Shape::kN == 64);
        col += warp/(M/WM)*64 + (lane & 8) + (lane & 2)*2;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i & 2) { continue; }
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const int r = row + (i/4%2)*32 + (i%2)*4 + j;
                if (r < m) {
                    auto * y = reinterpret_cast<float4 *>(dst + r*n + col + i/8*32);
                    store_quads(y, acc, i*8 + j, 1.f);
                }
            }
        }
        return;
    }

    // SM70 FP32 fragments hold gate in slots 0..3 and up in slots 4..7.
    col = col/2 + warp / (M/WM) * 16 + (lane & 8) + (lane & 2);
#pragma unroll
    for (int i = 0; i < WM/8; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int r = row + (i/4)*32 + (i%2)*4 + (j & 2);
            int c = col + (i & 2)*2 + (j & 1);
            float g = acc[i*8+j];
            float u = acc[i*8+j+4];
            if constexpr (std::is_same_v<Output, half>) {
                const float value = r < m ? u * (0.5f*g*(1.f+tanhf(0.7978845608028654f*g*(1.f+0.044715f*g*g)))) : 0.0f;
                dst[r*n+c] = __float2half_rn(value);
            } else if (r < m) {
                dst[r*n+c] = u * (0.5f*g*(1.f+tanhf(0.7978845608028654f*g*(1.f+0.044715f*g*g))));
            }
        }
    }
}

template<int M, int N, int WM, int WN, int Width = 8, Weight Format = Weight::fp16, bool Delayed = false, class Output = float>
void launch(const half * x, const half * w, Output * dst, int rows, cudaStream_t stream, int n = dim, int k = dim, const half * up = nullptr) {
    using namespace cutlass;
    using Swizzle = gemm::threadblock::GemmIdentityThreadblockSwizzle<Width>;
    using Device = gemm::device::Gemm<H, layout::RowMajor, H, layout::ColumnMajor, float, layout::RowMajor,
            float, arch::OpClassTensorOp, arch::Sm70, gemm::GemmShape<M,N,32>, gemm::GemmShape<WM,WN,32>,
            gemm::GemmShape<8,8,4>, epilogue::thread::LinearCombination<float,4,float,float>, Swizzle, 2, 8, 8, false>;
    using Base = typename Device::GemmKernel;
    using Op = typename Base::Mma;
    using A = Iterator<typename Op::IteratorA, true, M == 64, is_packed_dense<Format> ? Weight::activation : Weight::fp16>;
    using B = std::conditional_t<Delayed, PackedWeightIterator<typename Op::IteratorB, Format>,
            Iterator<typename Op::IteratorB, false, M == 64, Format>>;
    using TransformA = NumericArrayConverter<H, H, A::Fragment::kElements>;
    using TransformB = std::conditional_t<Delayed, DequantWeightFragment<typename B::Fragment, typename Op::IteratorB::Fragment>,
            NumericArrayConverter<H, H, B::Fragment::kElements>>;
    using Mma = gemm::threadblock::MmaPipelined<typename Op::Shape, A, typename Op::SmemIteratorA, B, typename Op::SmemIteratorB,
            float, layout::RowMajor, typename Op::Policy, TransformA, TransformB>;
    using Kernel = gemm::kernel::Gemm<Mma, typename Base::Epilogue, Swizzle, false>;
    static_assert(sizeof(typename Kernel::SharedStorage) <= 48 * 1024);
    if constexpr (Format == Weight::gated_q4 || Format == Weight::paired_q4 || Format == Weight::direct_q4) {
        constexpr bool direct = Format == Weight::direct_q4;
        static_assert(direct || WN == 32);
        dense_mma<Mma,M,N,WM,direct><<<dim3((direct ? n : 2*n)/N,(rows+M-1)/M),Kernel::kThreadCount,sizeof(typename Mma::SharedStorage),stream>>>(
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
        launch<128,128,64,32,8,Weight::paired_q4,true>(x, static_cast<const half *>(gate), dst, m, stream, n, k, static_cast<const half *>(up));
    } else if (paired) {
        launch<64,64,32,32,8,Weight::paired_q4>(x, static_cast<const half *>(gate), dst, m, stream, n, k, static_cast<const half *>(up));
    } else if (m == 128) {
        launch<64,64,32,32,8,Weight::gated_q4>(x, static_cast<const half *>(gate), dst, m, stream, n, k, static_cast<const half *>(up));
    } else {
        launch<128,128,64,32,8,Weight::gated_q4>(x, static_cast<const half *>(gate), dst, m, stream, n, k, static_cast<const half *>(up));
    }
}

#include "packed-q4.cuh"

void ggml_cuda_volta_q4_dense_ffn(const half * x, const void * gate, const void * up, const void * down,
        half * hidden, float * dst, int m, int n, int k, int output, cudaStream_t stream) {
    launch<128,128,64,32,8,Weight::paired_q4,true>(x, static_cast<const half *>(gate), hidden, m, stream, n, k,
        static_cast<const half *>(up));
    ggml_cuda_volta_packed_q4(hidden, down, dst, m, output, n, nullptr, stream);
}

void ggml_cuda_volta_q4_experts(const float * x, const void * w, float * dst, half * compact,
        const int * src, const int * out, const ggml_cuda_mm_id_tile_spec * tiles, int count, int rows, bool gate, cudaStream_t stream, const float * scales, bool tiled) {
    gather_half<<<rows,256,0,stream>>>(x, compact, gate ? nullptr : src, gate ? 2816 : 704);
    auto fn = gate ? (tiled ? expert_kernel<true,false,true> : expert_kernel<true,false,false>) :
                     (tiled ? expert_kernel<false,false,true> : expert_kernel<false,false,false>);
    fn<<<dim3(2*(gate ? 11 : 22),(count+1)/2),128,24576,stream>>>(reinterpret_cast<const H *>(compact), static_cast<const H *>(w), dst, src, out, tiles, scales, count, nullptr);
}

void ggml_cuda_volta_q4_ffn(const float * x, const void * gate, const void * down, const float * scales,
        float * dst, half * input, half * hidden, const int * src, const int * out,
        const ggml_cuda_mm_id_tile_spec * tiles, int count, int tokens, cudaStream_t stream, bool tiled,
        ggml_cuda_mm_id_tile_spec * ordered, bool tall) {
    gather_half<<<tokens,256,0,stream>>>(x, input, nullptr, 2816);
    if (ordered) {
        const int * total = &ordered[count].col_high;
        const int * tall_total = &ordered[count].expert_begin;
        const int tall_capacity = std::min(count, tokens*8/expert_tall_min);
        const bool schedule_tall = tall && tall_capacity > 0;
        if (schedule_tall) {
            compact_expert_tiles<true><<<1,expert_count,0,stream>>>(tiles + count - expert_count, ordered, count);
            expert_kernel<true,true,true,true,true,true><<<11*tall_capacity,128,32768,stream>>>(reinterpret_cast<const H *>(input),
                static_cast<const H *>(gate), reinterpret_cast<float *>(hidden), src, out, ordered, nullptr, count, tall_total);
        } else {
            compact_expert_tiles<false><<<1,expert_count,0,stream>>>(tiles + count - expert_count, ordered, count);
        }
        expert_kernel<true,true,true,true,true><<<11*count,128,24576,stream>>>(reinterpret_cast<const H *>(input),
            static_cast<const H *>(gate), reinterpret_cast<float *>(hidden), src, out, ordered, nullptr, count, total);
        if (schedule_tall) {
            expert_kernel<false,false,true,true,true,true><<<22*tall_capacity,128,32768,stream>>>(reinterpret_cast<const H *>(hidden),
                static_cast<const H *>(down), dst, src, out, ordered, scales, count, tall_total);
        }
        expert_kernel<false,false,true,true,true><<<22*count,128,24576,stream>>>(reinterpret_cast<const H *>(hidden),
            static_cast<const H *>(down), dst, src, out, ordered, scales, count, total);
        return;
    }
    auto first = tiled ? expert_kernel<true,true,true,true> : expert_kernel<true,true,false>;
    auto second = tiled ? expert_kernel<false,false,true,true> : expert_kernel<false,false,false>;
    first<<<dim3(22,(count+1)/2),128,24576,stream>>>(reinterpret_cast<const H *>(input),
        static_cast<const H *>(gate), reinterpret_cast<float *>(hidden), src, out, tiles, nullptr, count, nullptr);
    second<<<dim3(44,(count+1)/2),128,24576,stream>>>(reinterpret_cast<const H *>(hidden),
        static_cast<const H *>(down), dst, src, out, tiles, scales, count, nullptr);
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

template<bool Expert, bool Fuse, int K, bool Chain = false, bool Adapter = false, int Unroll = 4, bool paired = false>
__device__ __forceinline__ void q4_mma_vec_tile(int tile, const uint4 * w, const uint4 * x, float * dst, int n, int size, const int * ids, const uint4 * mate, bool upper, const float * expert_scales,
        const float2 * adapter = nullptr, const float2 * rank = nullptr, float alpha = 0.0f) {
    constexpr int groups = K == 22 ? 8 : 16;
    constexpr int parts = Fuse ? groups/2 : groups;
    const int blocks = K ? K : size;
    const unsigned tid = paired ? threadIdx.x%128 : threadIdx.x;
    const int lane = tid % 32;
    // Each eight-lane group handles one K block for eight output channels.
    const int group = tid/32*4 + lane/4%4;
    const int col = tile*8 + lane%4 + (lane & 16)/4;
    const int side = Fuse ? group/parts : 0;
    int row = col;
    int stride = n;
    const half * scales;
    float factor = 1.0f;
    if constexpr (Expert) {
        const int id = ids[blockIdx.y];
        if (id < 0) {
            if (!Chain && tid < 8) dst[blockIdx.y*n+tile*8+tid] = 0;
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
        const int r = tile*8 + tid/16;
        const int lane8 = tid%8;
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
            const uint4 a = p < blocks ? (paired ? x[p*4+i] : __ldg(x + p*4+i)) : uint4{};
            const uint4 b = decode_q4(reinterpret_cast<const unsigned *>(&words)[i], d);
            mma884(acc, {a.x,a.y}, {b.x,b.y});
            mma884(acc, {a.z,a.w}, {b.z,b.w});
        }
    }

    // The input vector is replicated across the MMA rows. Each lane keeps one column.
    __shared__ float workspace[paired ? 2 : 1][8][groups+1];
    auto & sums = workspace[paired ? threadIdx.x/128 : 0];
    const float2 pair = lane & 16 ? make_float2(acc[4], acc[5]) : make_float2(acc[0], acc[1]);
    sums[col%8][group] = lane & 1 ? pair.y : pair.x;
    __syncthreads();
    const int i = tid/groups;
    float v = sums[i][tid%groups];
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
    if (tid%groups == 0) {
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

// One warp owns eight outputs. Two independent accumulators preserve the original eight-way K reduction.
static __global__ void expert_vec_warp(const uint4 * w, const uint4 * x, float * dst, const int * ids, const float * scales) {
    constexpr int blocks = 22;
    constexpr int n = 2816;
    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int tile = blockIdx.x*4 + warp;
    const int channel = tile*8 + lane%4 + (lane & 16)/4;
    const int id = ids[blockIdx.y];
    if (id < 0) {
        if (lane/4%4 == 0) {
            dst[blockIdx.y*n + channel] = 0.f;
        }
        return;
    }
    const int row = channel%32;
    const int group = (id*n + channel)/32;
    w += group*blocks*36;
    x += blockIdx.y*blocks*4;
    float acc[2][8] = {};
#pragma unroll 2
    for (int p = lane/4%4; p < 24; p += 8) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int b = p + j*4;
            const uint4 * base = b < blocks ? w + b*36 : w;
            uint4 q{};
            if (b < blocks) {
                asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "l"(base+row));
            }
            const half2 d = b < blocks ? __half2half2(__ldg(reinterpret_cast<const half *>(base+32)+row)) : __float2half2_rn(0);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 a = b < blocks ? __ldg(x + b*4+i) : uint4{};
                const uint4 u = decode_q4(reinterpret_cast<const unsigned *>(&q)[i], d);
                mma884(acc[j], {a.x,a.y}, {u.x,u.y});
                mma884(acc[j], {a.z,a.w}, {u.z,u.w});
            }
        }
    }
    float value[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float a = lane & 1 ? acc[j][1] : acc[j][0];
        const float b = lane & 1 ? acc[j][5] : acc[j][4];
        value[j] = lane & 16 ? b : a;
    }
    float sum = value[0] + value[1];
    sum += __shfl_xor_sync(0xffffffff, sum, 8);
    sum += __shfl_xor_sync(0xffffffff, sum, 4);
    if (lane/4%4 == 0) {
        dst[blockIdx.y*n + channel] = sum*(scales ? scales[id] : 1.f);
    }
}

// Two eight-row tiles share a CTA. The first 16 CTAs also compute one adapter row each.
template<int K>
static __global__ void __launch_bounds__(256, 5) q4_lora_single(const uint4 * w, const float2 * x, const float2 * a,
        const float * mod, const float2 * b, float alpha, float * dst, int n, half2 * packed, float * rank) {
    const int t = threadIdx.x;
    const int row = blockIdx.x;
    __shared__ float partial[8];
    if (row < 16) {
        float sum = 0.f;
#pragma unroll 2
        for (int i = t; i < K*16; i += 256) {
            const float2 u = a[row*K*16 + i];
            const float2 v = x[i];
            sum = __fmaf_rn(u.x, v.x, sum);
            sum = __fmaf_rn(u.y, v.y, sum);
        }
#pragma unroll
        for (int d = 16; d; d /= 2) {
            sum += __shfl_xor_sync(0xffffffff, sum, d);
        }
        if (t%32 == 0) {
            partial[t/32] = sum;
        }
        __syncthreads();
        if (t < 32) {
            sum = t < 8 ? partial[t] : 0.f;
#pragma unroll
            for (int d = 16; d; d /= 2) {
                sum += __shfl_xor_sync(0xffffffff, sum, d);
            }
            if (t == 0) {
                rank[row] = sum*mod[row];
            }
        }
    } else {
        const int i = (row-16)*256 + t;
        if (i < K*16) {
            packed[i] = __float22half2_rn(x[i]);
        }
    }
    cooperative_groups::this_grid().sync();
    for (int i = row; i < n/16; i += gridDim.x) {
        if (i != row) {
            __syncthreads();
        }
        q4_mma_vec_tile<false,false,K,false,true,(K == 88 ? 4 : 2),true>(2*i + t/128, w, reinterpret_cast<const uint4 *>(packed),
            dst, n, K, nullptr, nullptr, false, nullptr, b, reinterpret_cast<const float2 *>(rank), alpha);
    }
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

bool ggml_cuda_volta_q4_lora_single(const void * w, const float2 * x, const float2 * a, const float * mod,
        const float2 * b, float alpha, float * dst, int n, int k, half * packed, float * rank, int sms, cudaStream_t stream) {
    auto fn = k == 2816 ? q4_lora_single<88> : k == 4096 ? q4_lora_single<128> : q4_lora_single<256>;
    // Launch bounds guarantee five resident CTAs per SM on SM70. Use a second pass for wide outputs.
    const int blocks = n/16 < sms*4 ? n/16 : sms*4;
    if (n%16 || blocks < 16 + (k+511)/512) {
        return false;
    }
    void * args[] = { &w, &x, &a, &mod, &b, &alpha, &dst, &n, &packed, &rank };
    return cudaLaunchCooperativeKernel(reinterpret_cast<void *>(fn), blocks, 256, args, 0, stream) == cudaSuccess;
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
    expert_vec_warp<<<dim3(88,8),128,0,stream>>>(static_cast<const uint4 *>(down),
        reinterpret_cast<const uint4 *>(hidden), dst, ids, scales);
}
