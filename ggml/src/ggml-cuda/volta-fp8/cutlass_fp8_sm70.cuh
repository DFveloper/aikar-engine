#pragma once

#include <cstdint>

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/half.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/mma_pipelined.h>
#include <cutlass/transform/threadblock/predicated_tile_iterator.h>

#include "e4m3.cuh"

namespace volta_fp8 {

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
    typename ThreadblockShape,
    typename WarpShape
>
struct DefaultMma<
    Activation,
    layout::RowMajor,
    8,

    uint8_t,
    layout::ColumnMajor,
    8,

    float,
    layout::RowMajor,

    arch::OpClassTensorOp,
    arch::Sm70,

    ThreadblockShape,
    WarpShape,
    GemmShape<8,8,4>,

    2,
    arch::OpMultiplyAdd,
    false
> {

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

    using IteratorB =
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

    template<bool finite>
    using TransformA = typename platform::conditional<
        platform::is_same<Activation, half_t>::value,
        NumericArrayConverter<half_t, half_t, IteratorA::Fragment::kElements>,
        volta_fp8::EmbedFragment<IteratorA::Fragment::kElements, finite>>::type;

    template<bool finite>
    using TransformB = volta_fp8::EmbedFragment<
        IteratorB::Fragment::kElements, finite>;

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

} // namespace threadblock
} // namespace gemm
} // namespace cutlass
