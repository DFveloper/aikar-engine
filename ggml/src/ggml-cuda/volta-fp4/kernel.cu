#include "iterator.cuh"
#include "kernel.cuh"
#include "../volta-fp8/e4m3.cuh"

#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/mma_pipelined.h>

template <fp4_layout L> struct Tile : cutlass::gemm::GemmShape<128, 128, 32> {};

namespace cutlass {
namespace gemm {
namespace threadblock {

template<typename Element, int N>
struct ConvertActivation {
    CUTLASS_DEVICE Array<half_t, N> operator()(const Array<Element, N> & src) const {
        if constexpr (std::is_same_v<Element, half_t>) {
            return src;
        } else {
            Array<half_t, N> result;
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < N; i += 4) {
                uint32_t lo, hi;
                embed4<false>(reinterpret_cast<const uint32_t *>(src.data())[i/4], lo, hi);
                result[i]     = half_t::bitcast(lo);
                result[i + 1] = half_t::bitcast(lo >> 16);
                result[i + 2] = half_t::bitcast(hi);
                result[i + 3] = half_t::bitcast(hi >> 16);
            }
            return result;
        }
    }
};

template <fp4_layout L, typename WarpShape, typename ElementA>
struct DefaultMma<ElementA,
                  layout::RowMajor,
                  8,

                  cutlass::uint4b_t,
                  layout::ColumnMajor,
                  8,

                  float,
                  layout::RowMajor,

                  arch::OpClassTensorOp,
                  arch::Sm70,

                  Tile<L>,
                  WarpShape,
                  GemmShape<8, 8, 4>,

                  2,
                  arch::OpMultiplyAdd,
                  false> {
    using ThreadblockShape = GemmShape<128, 128, 32>;
    // Reuse the original FP16 SM70 configuration.
    using BaseMma          = DefaultMma<half_t,
                                        layout::RowMajor,
                                        8,
                                        half_t,
                                        layout::ColumnMajor,
                                        8,
                                        float,
                                        layout::RowMajor,
                                        arch::OpClassTensorOp,
                                        arch::Sm70,
                                        ThreadblockShape,
                                        WarpShape,
                                        GemmShape<8, 8, 4>,
                                        2,
                                        arch::OpMultiplyAdd,
                                        false>;

    using MmaCore = typename BaseMma::MmaCore;

    using PackedA = volta_fp4::NativeIterator<MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
                                                cutlass::uint4b_t,
                                                layout::RowMajor,
                                                1,
                                                typename MmaCore::IteratorThreadMapA,
                                                8,
                                                L == fp4_layout::tail || L == fp4_layout::general,
                                                L == fp4_layout::warp8>;

    using IteratorB = volta_fp4::NativeIterator<MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
                                                cutlass::uint4b_t,
                                                layout::ColumnMajor,
                                                0,
                                                typename MmaCore::IteratorThreadMapB,
                                                8,
                                                L == fp4_layout::general,
                                                L == fp4_layout::warp8>;

    using DirectA = transform::threadblock::PredicatedTileIterator<MatrixShape<128, 32>, ElementA, layout::RowMajor,
                                                                  1, typename MmaCore::IteratorThreadMapA, 8>;
    using IteratorA = std::conditional_t<std::is_same_v<ElementA, uint4b_t>, PackedA, DirectA>;
    using TransformA = std::conditional_t<std::is_same_v<ElementA, uint4b_t>, volta_fp4::FoldFragment<PackedA::Fragment::kElements>,
                                          ConvertActivation<ElementA, IteratorA::Fragment::kElements>>;

    using TransformB = volta_fp4::FoldFragment<IteratorB::Fragment::kElements>;

    // Reuse CUTLASS pipeline, shared-memory layout,
    // warp MMA, and accumulator.
    using ThreadblockMma = MmaPipelined<typename MmaCore::Shape,
                                        IteratorA,
                                        typename MmaCore::SmemIteratorA,
                                        IteratorB,
                                        typename MmaCore::SmemIteratorB,
                                        float,
                                        layout::RowMajor,
                                        typename MmaCore::MmaPolicy,
                                        TransformA,
                                        TransformB>;
};

}  // namespace threadblock
}  // namespace gemm
}  // namespace cutlass

namespace {
using namespace cutlass;
using Warp = gemm::GemmShape<64, 64, 32>;
using Map =
    epilogue::threadblock::DefaultThreadMapVoltaTensorOp<gemm::GemmShape<128, 128, 32>, Warp, 1, float, 4, float>::Type;
using Linear = epilogue::thread::LinearCombination<float, 4, float, float>;

template<bool Identity>
struct Scale : Linear {
    struct Params {
        const float * gain;
        const float * weight;
        int           m;
    };

    Params      p;
    mutable int index = 0;

    CUTLASS_DEVICE Scale(const Params & params) : Linear(Linear::Params(1.f, 0.f)), p(params) {}

    CUTLASS_DEVICE FragmentOutput operator()(const FragmentAccumulator & a) const {
        using I     = Map::Iterations;
        using D     = Map::Delta;
        const int i = index++ / I::kColumn;
        // The Volta output iterator advances four rows, then starts the next 32-row group.
        static_assert(Map::Shape::kRow == 4 && Map::Count::kRow == 2 && Map::Count::kGroup == 2);
        const int   step = i / (I::kRow * I::kGroup * I::kCluster);
        const int   row = blockIdx.x * 128 + Map::initial_offset(threadIdx.x).row() + (step % 2) * 4 + (step / 2) * 32 +
                          (i % I::kRow) * D::kRow + (i / I::kRow % I::kGroup) * D::kGroup +
                          (i / (I::kRow * I::kGroup) % I::kCluster) * D::kCluster;
        const float g   = Identity ? 1.f : row < p.m ? p.gain[row] : 0.f;
        const float w   = p.weight ? *p.weight : 1.f;
        FragmentOutput result;
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j) {
            result[j] = ((a[j] * 128.f) * g) * w;
        }
        return result;
    }

    CUTLASS_DEVICE FragmentOutput operator()(const FragmentAccumulator & a, const FragmentOutput &) const {
        return (*this)(a);
    }
};

template <fp4_layout L, typename A>
cudaError_t launch(const void *  a,
                   const void *  b,
                   float *       dst,
                   const float * gain,
                   const float * weight,
                   int           m,
                   int           n,
                   int           k,
                   cudaStream_t  stream) {
    using G =
        gemm::device::Gemm<A, layout::RowMajor, uint4b_t, layout::ColumnMajor, float, layout::RowMajor, float,
                           arch::OpClassTensorOp, arch::Sm70, Tile<L>, Warp, gemm::GemmShape<8, 8, 4>, Scale<std::is_same_v<A, half_t>>,
                           gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8, false, arch::OpMultiplyAdd>;
    typename G::Arguments args({ m, n, k }, { static_cast<const A *>(a), k },
                               { static_cast<const uint4b_t *>(b), k }, { dst, n }, { dst, n }, { gain, weight, m });
    return G{}(args, nullptr, stream) == Status::kSuccess ? cudaSuccess : cudaErrorLaunchFailure;
}
}  // namespace

template<typename A>
static cudaError_t dispatch(fp4_layout    layout,
                             const void *  a,
                             const void *  b,
                             float *       dst,
                             const float * gain,
                             const float * weight,
                             int           m,
                             int           n,
                             int           k,
                             cudaStream_t  stream) {
    auto fn = layout == fp4_layout::warp8  ? launch<fp4_layout::warp8, A> :
              layout == fp4_layout::padded ? launch<fp4_layout::padded, A> :
              layout == fp4_layout::tail   ? launch<fp4_layout::tail, A> :
                                             launch<fp4_layout::general, A>;
    return fn(a, b, dst, gain, weight, m, n, k, stream);
}

cudaError_t volta_fp4_launch(fp4_layout    layout,
                             const void *  a,
                             const void *  b,
                             float *       dst,
                             const float * gain,
                             const float * weight,
                             int           m,
                             int           n,
                             int           k,
                             cudaStream_t  stream,
                             int           bits) {
    auto fn = bits == 16 ? dispatch<cutlass::half_t> : bits == 8 ? dispatch<uint8_t> : dispatch<cutlass::uint4b_t>;
    return fn(layout, a, b, dst, gain, weight, m, n, k, stream);
}
