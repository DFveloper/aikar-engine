#include "iterator.cuh"
#include "kernel.cuh"

#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/mma_pipelined.h>

template <fp4_layout L> struct Tile : cutlass::gemm::GemmShape<128, 128, 32> {};

namespace cutlass {
namespace gemm {
namespace threadblock {

template <fp4_layout L, typename WarpShape>
struct DefaultMma<cutlass::uint4b_t,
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

    using IteratorA = volta_fp4::NativeIterator<MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
                                                cutlass::uint4b_t,
                                                layout::RowMajor,
                                                1,
                                                typename MmaCore::IteratorThreadMapA,
                                                8,
                                                L == fp4_layout::tail || L == fp4_layout::general,
                                                L == fp4_layout::warp8>;

    using NativeB = volta_fp4::NativeIterator<MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
                                                cutlass::uint4b_t,
                                                layout::ColumnMajor,
                                                0,
                                                typename MmaCore::IteratorThreadMapB,
                                                8,
                                                L == fp4_layout::general,
                                                L == fp4_layout::warp8>;

    using IteratorB = std::conditional_t<L == fp4_layout::mxfp4,
        volta_fp4::MXIterator<MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>, cutlass::uint4b_t,
            layout::ColumnMajor, 0, typename MmaCore::IteratorThreadMapB, 8>, NativeB>;

    using TransformA = volta_fp4::FoldFragment<IteratorA::Fragment::kElements>;

    using TransformB = std::conditional_t<L == fp4_layout::mxfp4,
        volta_fp4::MXFragment<IteratorB::Fragment::kElements>, volta_fp4::FoldFragment<IteratorB::Fragment::kElements>>;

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

struct Scale : Linear {
    struct Params {
        const float * gain;
        const float * weight;
        int           m;
        const float * residual;
        float factor;
    };

    Params      p;
    mutable int index = 0;

    CUTLASS_DEVICE Scale(const Params & params) : Linear(Linear::Params(1.f, 0.f)), p(params) {}

    CUTLASS_DEVICE bool is_source_needed() const { return p.residual != nullptr; }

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
        const float g   = row < p.m ? p.gain[row] : 0.f;
        const float w   = p.weight ? *p.weight : 1.f;
        FragmentOutput result;
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j) {
            result[j] = ((a[j] * p.factor) * g) * w;
        }
        return result;
    }

    CUTLASS_DEVICE FragmentOutput operator()(const FragmentAccumulator & a, const FragmentOutput & source) const {
        auto result = (*this)(a);
        if (p.residual) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < 4; ++j) result[j] += source[j];
        }
        return result;
    }
};

template <fp4_layout L>
cudaError_t launch(const void *  a,
                   const void *  b,
                   float *       dst,
                   const float * gain,
                   const float * weight,
                   int           m,
                   int           n,
                   int           k,
                   cudaStream_t  stream,
                   const float * residual) {
    using G =
        gemm::device::Gemm<uint4b_t, layout::RowMajor, uint4b_t, layout::ColumnMajor, float, layout::RowMajor, float,
                           arch::OpClassTensorOp, arch::Sm70, Tile<L>, Warp, gemm::GemmShape<8, 8, 4>, Scale,
                           gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8, false, arch::OpMultiplyAdd>;
    typename G::Arguments args({ m, n, k }, { static_cast<const uint4b_t *>(a), k },
                               { static_cast<const uint4b_t *>(b), k }, { residual ? residual : dst, n }, { dst, n }, { gain, weight, m, residual, L == fp4_layout::mxfp4 ? 1.f : 128.f });
    return G{}(args, nullptr, stream) == Status::kSuccess ? cudaSuccess : cudaErrorLaunchFailure;
}
}  // namespace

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
                             const float * residual) {
    auto fn = layout == fp4_layout::mxfp4 ? launch<fp4_layout::mxfp4> :
              layout == fp4_layout::warp8  ? launch<fp4_layout::warp8> :
              layout == fp4_layout::padded ? launch<fp4_layout::padded> :
              layout == fp4_layout::tail   ? launch<fp4_layout::tail> :
                                             launch<fp4_layout::general>;
    return fn(a, b, dst, gain, weight, m, n, k, stream, residual);
}
