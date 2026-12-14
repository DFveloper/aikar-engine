#include "kernel.cuh"
#include <cutlass/version.h>
#include <cutlass/gemm/device/gemm.h>
#include "cutlass_fp8_sm70.cuh"

static_assert(CUTLASS_VERSION == 351);

namespace {
using CTA = cutlass::gemm::GemmShape<128, 128, 32>;
using Warp = cutlass::gemm::GemmShape<64, 64, 32>;
using Linear = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;
using Map = cutlass::epilogue::threadblock::DefaultThreadMapVoltaTensorOp<CTA, Warp, 1, float, 4, float>::Type;

struct ScaleParams {
    const float * w;
    const float * x;
    float correction;
    int channels;
};

template<bool channels, bool a8>
struct Scale : Linear {
    using Params = ScaleParams;
    static constexpr int count = channels ? Map::Iterations::kColumn : 1;
    float4 factors[count];
    mutable unsigned index = 0;

    CUTLASS_DEVICE Scale(const Params & p) : Linear(Linear::Params(1.f, 0.f)) {
        const float d = p.correction * (a8 && p.x ? *p.x : 1.f);
        #pragma unroll
        for (int i = 0; i < count; ++i) {
            float4 & factor = factors[i];
            const int col = blockIdx.y * CTA::kN + Map::initial_offset(threadIdx.x).column() + i * Map::Delta::kColumn;
            if constexpr (channels) {
                factor = col < p.channels ? *reinterpret_cast<const float4 *>(p.w + col) : make_float4(0, 0, 0, 0);
                factor.x *= d;
                factor.y *= d;
                factor.z *= d;
                factor.w *= d;
            } else {
                float f = p.w ? d * *p.w : d;
                factor = make_float4(f, f, f, f);
            }
        }
    }

    CUTLASS_DEVICE FragmentOutput operator()(FragmentAccumulator const & a) const {
        // CUTLASS visits the columns of each output fragment in order.
        const float4 factor = factors[index++ % count];
        FragmentOutput r;
        r[0] = a[0] * factor.x;
        r[1] = a[1] * factor.y;
        r[2] = a[2] * factor.z;
        r[3] = a[3] * factor.w;
        return r;
    }

    CUTLASS_DEVICE FragmentOutput operator()(FragmentAccumulator const & a, FragmentOutput const &) const {
        return (*this)(a);
    }
};

// The stream orders the input check before this uniform branch, including graph replay.
template<class Fast, class Safe>
__global__ void cooperative(const unsigned * has_nan, typename Fast::Params fast, typename Safe::Params safe) {
    extern __shared__ __align__(16) unsigned char storage[];
    if (*has_nan == 0) {
        Fast{}(fast, *reinterpret_cast<typename Fast::SharedStorage *>(storage));
    } else {
        Safe{}(safe, *reinterpret_cast<typename Safe::SharedStorage *>(storage));
    }
}

template<class A, bool channels>
bool launch(cudaStream_t stream, int m, int n, int k, const void * x, const void * w, float * out,
            ScaleParams scale, const unsigned * has_nan) {
    using namespace cutlass;
    using Swizzle = gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
    using Mma = gemm::threadblock::DefaultMma<A, layout::RowMajor, 8, uint8_t, layout::ColumnMajor, 8,
        float, layout::RowMajor, arch::OpClassTensorOp, arch::Sm70, CTA, Warp, gemm::GemmShape<8, 8, 4>,
        2, arch::OpMultiplyAdd, false>;
    using Gemm = gemm::device::Gemm<A, layout::RowMajor, uint8_t, layout::ColumnMajor, float, layout::RowMajor,
        float, arch::OpClassTensorOp, arch::Sm70, CTA, Warp, gemm::GemmShape<8, 8, 4>, Scale<channels, platform::is_same<A, uint8_t>::value>,
        Swizzle, 2, 8, 8, false, arch::OpMultiplyAdd>;
    using Safe = typename Gemm::GemmKernel;
    using Fast = gemm::kernel::Gemm<typename Mma::template Pipeline<true>, typename Safe::Epilogue, Swizzle, false>;
    static_assert(sizeof(typename Fast::SharedStorage) == sizeof(typename Safe::SharedStorage));
    const gemm::GemmCoord problem(m, n, k);
    const auto tiles = Swizzle().get_tiled_shape(problem, {CTA::kM, CTA::kN, CTA::kK}, 1);
    typename Gemm::Arguments args(problem, {static_cast<const A *>(x), k},
        {static_cast<const uint8_t *>(w), k}, {out, n}, {out, n}, scale);
    if (Gemm::can_implement(args) != Status::kSuccess) {
        return false;
    }
    const auto a = args.ref_A.non_const_ref();
    const auto b = args.ref_B.non_const_ref();
    const auto c = args.ref_C.non_const_ref();
    typename Fast::Params fast(problem, tiles, a, b, c, args.ref_D, scale);
    typename Safe::Params safe(problem, tiles, a, b, c, args.ref_D, scale);
    cooperative<Fast, Safe><<<Swizzle().get_grid_shape(tiles), Fast::kThreadCount, sizeof(typename Fast::SharedStorage), stream>>>(
        has_nan, fast, safe);
    return cudaGetLastError() == cudaSuccess;
}
}

bool volta_fp8_gemm(cudaStream_t stream, bool a8, int m, int n, int k, const void * x, const void * w,
                     float * out, const float * ws, const float * xs, bool channels, const unsigned * has_nan) {
    ScaleParams scale{ws, xs, a8 ? 65536.f : 256.f, channels ? n : 0};
    auto run = a8 ? (channels ? launch<uint8_t, true> : launch<uint8_t, false>)
                  : (channels ? launch<cutlass::half_t, true> : launch<cutlass::half_t, false>);
    return run(stream, m, n, k, x, w, out, scale, has_nan);
}
