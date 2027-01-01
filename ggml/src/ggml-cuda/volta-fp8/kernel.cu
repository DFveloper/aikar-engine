#include "kernel.cuh"
#include <cutlass/version.h>
#include <cutlass/gemm/device/gemm.h>
#include "cutlass_fp8_sm70.cuh"

static_assert(CUTLASS_VERSION == 351);

namespace {
using CTA = cutlass::gemm::GemmShape<128, 128, 32>;
using Warp = cutlass::gemm::GemmShape<64, 64, 32>;
using Linear = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;

struct ScaleParams {
    const float * w;
    const float * x;
    float correction;
    int channels;
};

template<bool channels, bool a8, class Block = CTA, class WarpShape = Warp>
struct Scale : Linear {
    using Map = typename cutlass::epilogue::threadblock::DefaultThreadMapVoltaTensorOp<Block, WarpShape, 1, float, 4, float>::Type;
    using Params = ScaleParams;
    static constexpr int count = channels ? Map::Iterations::kColumn : 1;
    float4 factors[count];
    mutable unsigned index = 0;

    CUTLASS_DEVICE Scale(const Params & p) : Linear(Linear::Params(1.f, 0.f)) {
        const float d = p.correction * (a8 && p.x ? *p.x : 1.f);
        #pragma unroll
        for (int i = 0; i < count; ++i) {
            float4 & factor = factors[i];
            const int col = blockIdx.y * Block::kN + Map::initial_offset(threadIdx.x).column() + i * Map::Delta::kColumn;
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

template<class A, bool channels, class W = uint8_t>
bool launch(cudaStream_t stream, int m, int n, int k, const void * x, const void * w, float * out,
            ScaleParams scale, const unsigned * has_nan) {
    using namespace cutlass;
    using Block = typename platform::conditional<platform::is_same<W, volta_fp8::mxfp8_weight>::value,
        gemm::GemmShape<64, 64, 32>, CTA>::type;
    using WarpShape = typename platform::conditional<platform::is_same<W, volta_fp8::mxfp8_weight>::value,
        gemm::GemmShape<32, 32, 32>, Warp>::type;
    using Swizzle = gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
    using Mma = gemm::threadblock::DefaultMma<A, layout::RowMajor, 8, W, layout::ColumnMajor, 8,
        float, layout::RowMajor, arch::OpClassTensorOp, arch::Sm70, Block, WarpShape, gemm::GemmShape<8, 8, 4>,
        2, arch::OpMultiplyAdd, false>;
    using Gemm = gemm::device::Gemm<A, layout::RowMajor, W, layout::ColumnMajor, float, layout::RowMajor,
        float, arch::OpClassTensorOp, arch::Sm70, Block, WarpShape, gemm::GemmShape<8, 8, 4>, Scale<channels, platform::is_same<A, uint8_t>::value, Block, WarpShape>,
        Swizzle, 2, 8, 8, false, arch::OpMultiplyAdd>;
    using Safe = typename Gemm::GemmKernel;
    using Fast = gemm::kernel::Gemm<typename Mma::template Pipeline<true>, typename Safe::Epilogue, Swizzle, false>;
    static_assert(sizeof(typename Fast::SharedStorage) == sizeof(typename Safe::SharedStorage));
    const gemm::GemmCoord problem(m, n, k);
    const auto tiles = Swizzle().get_tiled_shape(problem, {Block::kM, Block::kN, Block::kK}, 1);
    typename Gemm::Arguments args(problem, {static_cast<const A *>(x), k},
        {static_cast<const W *>(w), k}, {out, n}, {out, n}, scale);
    if (Gemm::can_implement(args) != Status::kSuccess) {
        return false;
    }
    const auto a = args.ref_A.non_const_ref();
    const auto b = args.ref_B.non_const_ref();
    const auto c = args.ref_C.non_const_ref();
    typename Fast::Params fast(problem, tiles, a, b, c, args.ref_D, scale);
    typename Safe::Params safe(problem, tiles, a, b, c, args.ref_D, scale);
    if constexpr (platform::is_same<W, volta_fp8::mxfp8_weight>::value) {
        cutlass::Kernel<Safe><<<Swizzle().get_grid_shape(tiles), Safe::kThreadCount, sizeof(typename Safe::SharedStorage), stream>>>(safe);
    } else {
        cooperative<Fast, Safe><<<Swizzle().get_grid_shape(tiles), Fast::kThreadCount, sizeof(typename Fast::SharedStorage), stream>>>(
            has_nan, fast, safe);
    }
    return cudaGetLastError() == cudaSuccess;
}
}

bool volta_fp8_gemm(cudaStream_t stream, bool a8, int m, int n, int k, const void * x, const void * w,
                     float * out, const float * ws, const float * xs, bool channels, const unsigned * has_nan, bool mxfp8) {
    ScaleParams scale{ws, xs, a8 ? 65536.f : 256.f, channels ? n : 0};
    if (mxfp8) {
        scale.correction = a8 ? 256.f : 1.f;
        auto run = a8 ? (channels ? launch<uint8_t, true, volta_fp8::mxfp8_weight> : launch<uint8_t, false, volta_fp8::mxfp8_weight>)
                      : (channels ? launch<cutlass::half_t, true, volta_fp8::mxfp8_weight> : launch<cutlass::half_t, false, volta_fp8::mxfp8_weight>);
        return run(stream, m, n, k, x, w, out, scale, has_nan);
    }
    auto run = a8 ? (channels ? launch<uint8_t, true> : launch<uint8_t, false>)
                  : (channels ? launch<cutlass::half_t, true> : launch<cutlass::half_t, false>);
    return run(stream, m, n, k, x, w, out, scale, has_nan);
}

#include <cooperative_groups.h>

namespace {

static __device__ float ffn_activation(float gate, float up, float beta, float limit) {
    if (beta > 0.f) {
        gate = beta*tanhf(gate/beta)/(1.f + expf(-gate));
        up = limit*tanhf(up/limit);
    } else {
        gate /= 1.f + expf(-gate);
    }
    return gate*up;
}

static __device__ float ffn_dot(const void * weights, const float * x, int k) {
    const auto * blocks = static_cast<const block_mxfp8_e4m3 *>(weights);
    float sum = 0.f;
    for (int p = 4*(threadIdx.x % 32); p < k; p += 128) {
        const auto & b = blocks[p/32];
        uint32_t q;
        memcpy(&q, &b.qs[0][p % 32], sizeof(q));
        uint32_t a, c;
        embed4<false>(q, a, c);
        const float scale = b.e[0] == 255 ? nanf("") : ldexpf(1.f, int(b.e[0]) - 119);
        const uint16_t h[4] = {uint16_t(a), uint16_t(a >> 16), uint16_t(c), uint16_t(c >> 16)};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sum = fmaf(float(cutlass::half_t::bitcast(h[j]))*scale, x[p + j], sum);
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, d);
    }
    return sum;
}

template<bool moe>
__global__ void mxfp8_ffn_decode(volta_mxfp8_ffn_args args, float * hidden) {
    const auto grid = cooperative_groups::this_grid();
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int warps = blockDim.x / 32;
    const int slots = args.used*args.tokens;
    for (int job = blockIdx.x*warps + warp; job < slots*args.hidden; job += gridDim.x*warps) {
        const int slot = job/args.hidden;
        const int row = job % args.hidden;
        const int token = slot/args.used;
        const int selected = slot % args.used;
        const int expert = moe ? args.ids[int64_t(token)*args.ids_stride + selected] : 0;
        float value = 0.f;
        if (expert >= 0 && expert < args.experts) {
            const int input_slot = selected % args.input_slots;
            const float * x = args.x + (int64_t(token)*args.input_slots + input_slot)*args.k;
            const size_t row_size = size_t(args.k/32)*sizeof(block_mxfp8_e4m3);
            const float gate = ffn_dot(static_cast<const char *>(args.gate) + expert*args.gate_stride + row*row_size, x, args.k);
            const float up = ffn_dot(static_cast<const char *>(args.up) + expert*args.up_stride + row*row_size, x, args.k);
            value = ffn_activation(gate, up, args.beta, args.limit);
        }
        if (lane == 0) {
            hidden[job] = value;
        }
    }
    grid.sync();
    for (int job = blockIdx.x*warps + warp; job < slots*args.n; job += gridDim.x*warps) {
        const int slot = job/args.n;
        const int row = job % args.n;
        const int expert = moe ? args.ids[int64_t(slot/args.used)*args.ids_stride + slot % args.used] : 0;
        float value = 0.f;
        if (expert >= 0 && expert < args.experts) {
            const size_t row_size = size_t(args.hidden/32)*sizeof(block_mxfp8_e4m3);
            value = ffn_dot(static_cast<const char *>(args.down) + expert*args.down_stride + row*row_size,
                hidden + int64_t(slot)*args.hidden, args.hidden);
        }
        if (lane == 0) {
            args.out[job] = value;
        }
    }
}

struct FfnSwizzle : cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<> {
    CUTLASS_DEVICE static cutlass::gemm::GemmCoord get_tile_offset(int) {
        extern __shared__ __align__(16) unsigned char shared[];
        const int * tile = reinterpret_cast<const int *>(shared);
        return {tile[0], tile[1], 0};
    }
};

using FfnBlock = cutlass::gemm::GemmShape<64, 64, 32>;
using FfnWarp = cutlass::gemm::GemmShape<32, 32, 32>;
using FfnDevice = cutlass::gemm::device::Gemm<cutlass::half_t, cutlass::layout::RowMajor,
    volta_fp8::mxfp8_weight, cutlass::layout::ColumnMajor, float, cutlass::layout::RowMajor,
    float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm70, FfnBlock, FfnWarp,
    cutlass::gemm::GemmShape<8, 8, 4>, Linear, FfnSwizzle, 2, 8, 8>;
using FfnGemm = typename FfnDevice::GemmKernel;

struct FfnWorkspace {
    half * x;
    half * hidden;
    float * gate;
    float * up;
    float * result;
    int * route;
    int * offsets;
};

static FfnWorkspace ffn_workspace(const volta_mxfp8_ffn_args & a, void * workspace) {
    const size_t slots = size_t(a.tokens)*a.used;
    char * next = static_cast<char *>(workspace);
    const auto alloc = [&](size_t size) {
        char * p = next;
        next += (size + 15) & ~size_t(15);
        return p;
    };
    FfnWorkspace w;
    w.x = reinterpret_cast<half *>(alloc(slots*a.k*sizeof(half)));
    w.hidden = reinterpret_cast<half *>(alloc(slots*a.hidden*sizeof(half)));
    w.gate = reinterpret_cast<float *>(alloc(slots*a.hidden*sizeof(float)));
    w.up = reinterpret_cast<float *>(alloc(slots*a.hidden*sizeof(float)));
    w.result = reinterpret_cast<float *>(alloc(slots*a.n*sizeof(float)));
    w.route = reinterpret_cast<int *>(alloc(slots*sizeof(int)));
    w.offsets = reinterpret_cast<int *>(next);
    return w;
}

static __device__ void ffn_gemm_stage(FfnGemm::Params base, const void * weights, int64_t expert_stride,
        const half * input, float * output, const int * offsets, int experts) {
    extern __shared__ __align__(16) unsigned char shared[];
    auto & storage = *reinterpret_cast<FfnGemm::SharedStorage *>(shared + 16);
    const int k = base.problem_size.k(), n = base.problem_size.n();
    const int nt = (n + FfnBlock::kN - 1)/FfnBlock::kN;
    int jobs = 0;
    for (int e = 0; e < experts; ++e) {
        jobs += ((offsets[e + 1] - offsets[e] + FfnBlock::kM - 1)/FfnBlock::kM)*nt;
    }
    for (int job = blockIdx.x; job < jobs; job += gridDim.x) {
        int local = job, e = 0, mt;
        for (; e < experts; ++e) {
            mt = (offsets[e + 1] - offsets[e] + FfnBlock::kM - 1)/FfnBlock::kM;
            if (local < mt*nt) {
                break;
            }
            local -= mt*nt;
        }
        const int start = offsets[e];
        const int count = offsets[e + 1] - start;
        base.problem_size.m() = count;
        base.grid_tiled_shape.m() = mt;
        base.ref_A.reset(reinterpret_cast<cutlass::half_t *>(const_cast<half *>(input + int64_t(start)*k)));
        base.ref_B.reset(reinterpret_cast<volta_fp8::mxfp8_weight *>(const_cast<char *>(static_cast<const char *>(weights) + e*expert_stride)));
        base.ref_C.reset(output + int64_t(start)*n);
        base.ref_D.reset(output + int64_t(start)*n);
        if (threadIdx.x == 0) {
            reinterpret_cast<int *>(shared)[0] = local % mt;
            reinterpret_cast<int *>(shared)[1] = local/mt;
        }
        __syncthreads();
        FfnGemm{}(base, storage);
        __syncthreads();
    }
}

template<bool moe>
__global__ void mxfp8_ffn_prefill(volta_mxfp8_ffn_args a, FfnWorkspace w, FfnGemm::Params gu, FfnGemm::Params down) {
    const auto grid = cooperative_groups::this_grid();
    const int tid = blockIdx.x*blockDim.x + threadIdx.x;
    const int stride = gridDim.x*blockDim.x;
    const int slots = a.used*a.tokens;
    if constexpr (moe) {
        for (int e = tid; e < a.experts; e += stride) {
            int count = 0;
            for (int slot = 0; slot < slots; ++slot) {
                const int id = moe ? a.ids[int64_t(slot/a.used)*a.ids_stride + slot % a.used] : 0;
                count += id == e;
            }
            w.offsets[e + 1] = count;
        }
        grid.sync();
        if (tid == 0) {
            w.offsets[0] = 0;
            for (int e = 0; e < a.experts; ++e) {
                w.offsets[e + 1] += w.offsets[e];
            }
        }
        grid.sync();
        for (int e = tid; e < a.experts; e += stride) {
            int next = w.offsets[e];
            for (int slot = 0; slot < slots; ++slot) {
                const int id = moe ? a.ids[int64_t(slot/a.used)*a.ids_stride + slot % a.used] : 0;
                if (id == e) {
                    w.route[next++] = slot;
                }
            }
        }
        grid.sync();
    } else {
        if (tid == 0) {
            w.offsets[0] = 0;
            w.offsets[1] = slots;
        }
        grid.sync();
    }
    const int active = w.offsets[a.experts];
    for (int i = tid; i < active*a.k; i += stride) {
        const int slot = moe ? w.route[i/a.k] : i/a.k;
        const int input_slot = slot % a.used % a.input_slots;
        w.x[i] = __float2half(a.x[(int64_t(slot/a.used)*a.input_slots + input_slot)*a.k + i % a.k]);
    }
    grid.sync();
    ffn_gemm_stage(gu, a.gate, a.gate_stride, w.x, w.gate, w.offsets, a.experts);
    if (!a.merged) {
        ffn_gemm_stage(gu, a.up, a.up_stride, w.x, w.up, w.offsets, a.experts);
    }
    grid.sync();
    for (int i = tid; i < active*a.hidden; i += stride) {
        const int g = a.merged ? (i/a.hidden)*(2*a.hidden) + i % a.hidden : i;
        const float up = a.merged ? w.gate[g + a.hidden] : w.up[i];
        w.hidden[i] = __float2half(ffn_activation(w.gate[g], up, a.beta, a.limit));
    }
    grid.sync();
    if constexpr (!moe) {
        ffn_gemm_stage(down, a.down, a.down_stride, w.hidden, a.out, w.offsets, a.experts);
        return;
    }
    ffn_gemm_stage(down, a.down, a.down_stride, w.hidden, w.result, w.offsets, a.experts);
    for (int i = tid; i < slots*a.n; i += stride) {
        a.out[i] = 0.f;
    }
    grid.sync();
    for (int i = tid; i < active*a.n; i += stride) {
        a.out[int64_t(w.route[i/a.n])*a.n + i % a.n] = w.result[i];
    }
}

static FfnGemm::Params ffn_params(int k, int n) {
    using namespace cutlass;
    return FfnGemm::Params({1, n, k}, {1, (n + FfnBlock::kN - 1)/FfnBlock::kN, 1},
        {nullptr, k}, {nullptr, k}, {nullptr, n}, {nullptr, n}, Linear::Params(1.f, 0.f));
}

template<typename Kernel, typename... Args>
static bool ffn_launch(cudaStream_t stream, Kernel kernel, int shared, int nsm, int jobs, Args... args) {
    int blocks = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 128, shared) != cudaSuccess || blocks == 0) {
        return false;
    }
    void * params[] = {static_cast<void *>(&args)...};
    return cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(kernel), dim3(std::min(blocks*nsm, jobs)), dim3(128), params, shared, stream) == cudaSuccess;
}
}

size_t volta_mxfp8_ffn_workspace(const volta_mxfp8_ffn_args & a) {
    const size_t slots = size_t(a.tokens)*a.used;
    return slots*(size_t(a.k)*2 + size_t(a.hidden)*10 + size_t(a.n)*4 + 4) + size_t(a.experts + 1)*4 + 128;
}

bool volta_mxfp8_ffn(cudaStream_t stream, const volta_mxfp8_ffn_args & a, void * workspace, int nsm) {
    if (a.tokens <= 4) {
        const int jobs = (a.tokens*a.used*std::max(a.hidden, a.n) + 3)/4;
        return a.ids ? ffn_launch(stream, mxfp8_ffn_decode<true>, 0, nsm, jobs, a, static_cast<float *>(workspace)) :
                       ffn_launch(stream, mxfp8_ffn_decode<false>, 0, nsm, jobs, a, static_cast<float *>(workspace));
    }
    const auto w = ffn_workspace(a, workspace);
    const auto gu = ffn_params(a.k, a.hidden*(a.merged ? 2 : 1));
    const auto down = ffn_params(a.hidden, a.n);
    const int shared = 16 + sizeof(FfnGemm::SharedStorage);
    const int jobs = ((a.tokens*a.used + 63)/64 + a.experts - 1)*
        std::max((a.hidden*(a.merged ? 2 : 1) + 63)/64, (a.n + 63)/64);
    static_assert(FfnGemm::kThreadCount == 128);
    return a.ids ? ffn_launch(stream, mxfp8_ffn_prefill<true>, shared, nsm, jobs, a, w, gu, down) :
                   ffn_launch(stream, mxfp8_ffn_prefill<false>, shared, nsm, jobs, a, w, gu, down);
}
