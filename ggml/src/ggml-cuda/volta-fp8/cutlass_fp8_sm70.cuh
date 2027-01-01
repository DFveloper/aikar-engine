#pragma once

#include <cstdint>

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/half.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/mma_pipelined.h>
#include <cutlass/transform/threadblock/predicated_tile_iterator.h>

#include "e4m3.cuh"

#define GGML_COMMON_DECL_CPP
#include "../../ggml-common.h"

namespace volta_fp8 {

struct mxfp8_weight { uint8_t bits; };

template<int N>
struct Mxfp8Fragment {
    static int const kElements = N;
    cutlass::Array<uint8_t, N> qs;
    cutlass::Array<uint8_t, N/8> e;
    CUTLASS_DEVICE void clear() { qs.clear(); e.clear(); }
};

template<int N>
struct ScaleFragment {
    CUTLASS_DEVICE cutlass::Array<cutlass::half_t, N> operator()(Mxfp8Fragment<N> const & src) const {
        cutlass::Array<cutlass::half_t, N> dst;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; i += 8) {
            uint2 q;
            memcpy(&q, src.qs.data() + i, sizeof(q));
            const uint8_t e = src.e[i/8];
            CUTLASS_PRAGMA_UNROLL
            for (int v = 0; v < 2; ++v) {
                uint32_t a, b;
                embed4<false>(v ? q.y : q.x, a, b);
                if (e >= 105 && e <= 134) {
                    const half2 scale = __half2half2(__ushort_as_half(uint16_t(e - 104) << 10));
                    half2 ha, hb;
                    memcpy(&ha, &a, sizeof(ha));
                    memcpy(&hb, &b, sizeof(hb));
                    ha = __hmul2(ha, scale);
                    hb = __hmul2(hb, scale);
                    memcpy(&a, &ha, sizeof(a));
                    memcpy(&b, &hb, sizeof(b));
                    dst[i + 4*v + 0] = cutlass::half_t::bitcast(uint16_t(a));
                    dst[i + 4*v + 1] = cutlass::half_t::bitcast(uint16_t(a >> 16));
                    dst[i + 4*v + 2] = cutlass::half_t::bitcast(uint16_t(b));
                    dst[i + 4*v + 3] = cutlass::half_t::bitcast(uint16_t(b >> 16));
                } else {
                    const uint16_t h[4] = {uint16_t(a), uint16_t(a >> 16), uint16_t(b), uint16_t(b >> 16)};
                    CUTLASS_PRAGMA_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        const float value = float(cutlass::half_t::bitcast(h[j]));
                        const float scaled = e == 0xFF ? nanf("") : ldexpf(value, int(e) - 119);
                        dst[i + 4*v + j] = cutlass::half_t(scaled);
                    }
                }
            }
        }
        return dst;
    }
};


template<class Shape, class ThreadMap>
class Mxfp8Iterator {
public:
    using Element = mxfp8_weight;
    using Layout = cutlass::layout::ColumnMajor;
    using TensorCoord = cutlass::MatrixCoord;
    using TensorRef = cutlass::TensorRef<Element, Layout>;
    using Index = int32_t;
    using LongIndex = int64_t;
    using Fragment = Mxfp8Fragment<ThreadMap::Iterations::kCount * 8>;
    static int const kElementsPerAccess = 8;
    using AccessType = cutlass::AlignedArray<Element, 8>;

    struct Params {
        int64_t stride;
        CUTLASS_HOST_DEVICE Params() : stride(0) {}
        CUTLASS_HOST_DEVICE Params(Layout const & layout) : stride(layout.stride(0)) {}
    };

private:
    block_mxfp8_e4m3 const * data;
    TensorCoord extent;
    int row;
    int column;
    int64_t blocks_per_row;
    bool enabled = true;

public:
    CUTLASS_DEVICE Mxfp8Iterator(Params const & params, Element const * pointer, TensorCoord extent,
            int thread_id, TensorCoord const & offset = TensorCoord(), int const * = nullptr)
        : data(reinterpret_cast<block_mxfp8_e4m3 const *>(pointer)), extent(extent),
          blocks_per_row(params.stride / QK_MXFP8_E4M3) {
        auto coord = ThreadMap::initial_offset(thread_id);
        row = offset.row() + coord.contiguous();
        column = offset.column() + coord.strided();
    }

    CUTLASS_DEVICE void clear_mask(bool enable = true) { enabled = enabled && !enable; }
    CUTLASS_DEVICE Mxfp8Iterator & operator++() { row += Shape::kRow; return *this; }

    CUTLASS_DEVICE void load(Fragment & frag) {
        frag.clear();
        CUTLASS_PRAGMA_UNROLL
        for (int s = 0; s < ThreadMap::Iterations::kStrided; ++s) {
            CUTLASS_PRAGMA_UNROLL
            for (int c = 0; c < ThreadMap::Iterations::kContiguous; ++c) {
                const int k = row + c * ThreadMap::Delta::kContiguous;
                const int n = column + s * ThreadMap::Delta::kStrided;
                if (!enabled || k >= extent.row() || n >= extent.column()) {
                    continue;
                }
                const auto & block = data[int64_t(n) * blocks_per_row + k / QK_MXFP8_E4M3];
                const int sub = (k % QK_MXFP8_E4M3) / QK_MXFP8_E4M3_SUB;
                const int j = k % QK_MXFP8_E4M3_SUB;
                uint2 q;
                memcpy(&q, &block.qs[sub][j], sizeof(q));
                const int index = (c + s * ThreadMap::Iterations::kContiguous) * 8;
                memcpy(frag.qs.data() + index, &q, sizeof(q));
                frag.e[index / 8] = block.e[sub];
            }
        }
    }
};

template<int N, bool finite>
struct EmbedFragment {

    static_assert(N % 4 == 0);

    using Input = cutlass::Array<uint8_t,N>;
    using Output = cutlass::Array<cutlass::half_t,N>;

    CUTLASS_DEVICE
    Output operator()(Input const& src) const {

        Output dst;

        #pragma unroll
        for (int i=0; i<N; i+=4) {

            uint32_t x =
                  uint32_t(src[i])
                | (uint32_t(src[i+1]) << 8)
                | (uint32_t(src[i+2]) << 16)
                | (uint32_t(src[i+3]) << 24);

            uint32_t a,b;

            embed4<finite>(x,a,b);

            dst[i] =
                cutlass::half_t::bitcast(uint16_t(a));

            dst[i+1] =
                cutlass::half_t::bitcast(uint16_t(a>>16));

            dst[i+2] =
                cutlass::half_t::bitcast(uint16_t(b));

            dst[i+3] =
                cutlass::half_t::bitcast(uint16_t(b>>16));
        }

        return dst;
    }
};

} // namespace volta_fp8


namespace cutlass {
namespace gemm {
namespace threadblock {

template<
    typename Activation,
    typename Weight,
    typename ThreadblockShape,
    typename WarpShape
>
struct Fp8Mma {

    // Reuse the original FP16 SM70 configuration.
    using BaseMma = DefaultMma<
        half_t,layout::RowMajor,8,
        half_t,layout::ColumnMajor,8,
        float,layout::RowMajor,
        arch::OpClassTensorOp,arch::Sm70,
        ThreadblockShape,WarpShape,
        GemmShape<8,8,4>,
        2,arch::OpMultiplyAdd,false
    >;

    using MmaCore = typename BaseMma::MmaCore;

    static_assert(platform::is_same<Activation, uint8_t>::value || platform::is_same<Activation, half_t>::value);
    using IteratorA =
        transform::threadblock::PredicatedTileIterator<
            MatrixShape<
                ThreadblockShape::kM,
                ThreadblockShape::kK>,
            Activation,
            layout::RowMajor,
            1,
            typename MmaCore::IteratorThreadMapA,
            8
        >;

    static_assert(platform::is_same<Weight, uint8_t>::value || platform::is_same<Weight, volta_fp8::mxfp8_weight>::value);

    using IteratorRawB =
        transform::threadblock::PredicatedTileIterator<
            MatrixShape<
                ThreadblockShape::kK,
                ThreadblockShape::kN>,
            uint8_t,
            layout::ColumnMajor,
            0,
            typename MmaCore::IteratorThreadMapB,
            8
        >;

    using IteratorB = typename platform::conditional<platform::is_same<Weight, uint8_t>::value,
        IteratorRawB, volta_fp8::Mxfp8Iterator<MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
            typename MmaCore::IteratorThreadMapB>>::type;

    template<bool finite>
    using TransformA = typename platform::conditional<
        platform::is_same<Activation, half_t>::value,
        NumericArrayConverter<half_t, half_t, IteratorA::Fragment::kElements>,
        volta_fp8::EmbedFragment<IteratorA::Fragment::kElements, finite>>::type;

    template<bool finite>
    using TransformB = typename platform::conditional<platform::is_same<Weight, uint8_t>::value,
        volta_fp8::EmbedFragment<IteratorB::Fragment::kElements, finite>,
        volta_fp8::ScaleFragment<IteratorB::Fragment::kElements>>::type;

    // Reuse CUTLASS pipeline, shared-memory layout,
    // warp MMA, and accumulator.
    template<bool finite>
    using Pipeline = MmaPipelined<
        typename MmaCore::Shape,
        IteratorA,
        typename MmaCore::SmemIteratorA,
        IteratorB,
        typename MmaCore::SmemIteratorB,
        float,
        layout::RowMajor,
        typename MmaCore::MmaPolicy,
        TransformA<finite>,
        TransformB<finite>
    >;

    using ThreadblockMma = Pipeline<false>;
};

template<typename Activation, typename ThreadblockShape, typename WarpShape>
struct DefaultMma<Activation, layout::RowMajor, 8, uint8_t, layout::ColumnMajor, 8,
    float, layout::RowMajor, arch::OpClassTensorOp, arch::Sm70, ThreadblockShape, WarpShape,
    GemmShape<8, 8, 4>, 2, arch::OpMultiplyAdd, false>
    : Fp8Mma<Activation, uint8_t, ThreadblockShape, WarpShape> {};

template<typename Activation, typename ThreadblockShape, typename WarpShape>
struct DefaultMma<Activation, layout::RowMajor, 8, volta_fp8::mxfp8_weight, layout::ColumnMajor, 8,
    float, layout::RowMajor, arch::OpClassTensorOp, arch::Sm70, ThreadblockShape, WarpShape,
    GemmShape<8, 8, 4>, 2, arch::OpMultiplyAdd, false>
    : Fp8Mma<Activation, volta_fp8::mxfp8_weight, ThreadblockShape, WarpShape> {};

} // namespace threadblock
} // namespace gemm
} // namespace cutlass
