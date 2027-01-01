#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-float.cuh"
#include "convert.cuh"
#include "fp8.cuh"
#include "mm.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080

template <typename src_t>
struct fp8_abs_src {
    const src_t * x;
    int64_t ne0;
    int64_t ne1;
    int64_t ne2;
    int64_t s1;
    int64_t s2;
    int64_t s3;

    __device__ float operator()(int64_t i) const {
        const int64_t i0 = i % ne0;
        i /= ne0;
        const int64_t i1 = i % ne1;
        i /= ne1;
        const int64_t i2 = i % ne2;
        const int64_t i3 = i / ne2;
        const float value = fabsf(ggml_cuda_cast<float>(x[i0 + i1*s1 + i2*s2 + i3*s3]));
        return isfinite(value) ? value : 448.0f;
    }
};

template <typename src_t>
static __global__ void fp8_amax_partials(fp8_abs_src<src_t> src, int64_t ne, float * partials) {
    float amax = 0.0f;
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < ne; i += (int64_t) blockDim.x*gridDim.x) {
        amax = fmaxf(amax, src(i));
    }

    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, 256>(amax, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = amax;
    }
}

template<bool as_scale = false>
static __global__ void fp8_amax_final(const float * partials, int n, float * amax) {
    float value = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        value = fmaxf(value, partials[i]);
    }

    __shared__ float shared[WARP_SIZE];
    value = block_reduce<block_reduce_method::MAX, 256>(value, shared);
    if (threadIdx.x == 0) {
        *amax = as_scale ? (value > 0.f ? __fdiv_rn(value, 448.f) : 1.f) : value;
    }
}

template <typename src_t>
static __global__ void quantize_fp8_e4m3(
        const src_t * __restrict__ x, uint8_t * __restrict__ y, const float * __restrict__ amax,
        float * __restrict__ scale, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne, int64_t s1, int64_t s2, int64_t s3) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ne) {
        return;
    }

    int64_t tmp = i / ne0;
    const int64_t i0 = i - tmp*ne0;
    const int64_t i1 = tmp % ne1;
    tmp /= ne1;
    const int64_t i2 = tmp % ne2;
    const int64_t i3 = tmp / ne2;

    const float d = *amax > 0.0f ? *amax / 448.0f : 1.0f;
    y[i] = ggml_cuda_fp32_to_f8_e4m3(ggml_cuda_cast<float>(x[i0 + i1*s1 + i2*s2 + i3*s3]) / d);
    if (i == 0) {
        *scale = d;
    }
}

// src1 (F32 or BF16) to FP8 with one scale for the whole tensor: amax / 448
template <typename src_t>
static void fp8_quantize_src1(
        ggml_backend_cuda_context & ctx, const src_t * x, uint8_t * y, float * amax, float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne, int64_t s1, int64_t s2, int64_t s3, cudaStream_t stream) {
    const fp8_abs_src<src_t> abs_src = { x, ne0, ne1, ne2, s1, s2, s3 };
    const int reduce_blocks = std::min<int64_t>((ne + 255)/256, 1024);
    ggml_cuda_pool_alloc<float> reduce_tmp(ctx.pool(), reduce_blocks);
    fp8_amax_partials<<<reduce_blocks, 256, 0, stream>>>(abs_src, ne, reduce_tmp.ptr);
    fp8_amax_final<><<<1, 256, 0, stream>>>(reduce_tmp.ptr, reduce_blocks, amax);

    quantize_fp8_e4m3<<<(ne + 255)/256, 256, 0, stream>>>(x, y, amax, scale, ne0, ne1, ne2, ne, s1, s2, s3);
}

static void fp8_set_batch(cublasLtMatrixLayout_t desc, int32_t count, int64_t stride) {
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
}

static void fp8_destroy_matmul(
        cublasLtMatmulDesc_t op_desc, cublasLtMatrixLayout_t a_desc, cublasLtMatrixLayout_t b_desc,
        cublasLtMatrixLayout_t d_desc) {
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(d_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(b_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(a_desc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(op_desc));
}

bool ggml_cuda_mul_mat_fp8(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * weight_scale) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!fp8_mma_hardware_available(cc) || src0->type != GGML_TYPE_F8_E4M3 || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
            (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16) || !ggml_is_contiguous(dst) || src0->ne[0] % 16 != 0 || src0->ne[1] % 16 != 0 ||
            src0->nb[0] != sizeof(uint8_t) || src0->nb[1] != (size_t) src0->ne[0] || src1->nb[0] != ggml_type_size(src1->type) ||
            !ggml_cuda_is_aligned(src0, 16) || !ggml_cuda_is_aligned(dst, 16)) {
        return false;
    }

    GGML_ASSERT(!weight_scale || (weight_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(weight_scale) && ggml_nelements(weight_scale) == 1));

    GGML_TENSOR_BINARY_OP_LOCALS
    GGML_ASSERT(ne10 == ne00);
    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    cudaStream_t stream = ctx.stream();
    const int64_t ne_src1 = ggml_nelements(src1);
    ggml_cuda_pool_alloc<uint8_t> src1_fp8(ctx.pool(), ne_src1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool(), 1);
    ggml_cuda_pool_alloc<float> src1_amax(ctx.pool(), 1);

    const int64_t s11 = nb11 / nb10;
    const int64_t s12 = nb12 / nb10;
    const int64_t s13 = nb13 / nb10;
    if (src1->type == GGML_TYPE_BF16) {
        fp8_quantize_src1(ctx, (const nv_bfloat16 *) src1->data, src1_fp8.ptr, src1_amax.ptr, src1_scale.ptr,
            ne10, ne11, ne12, ne_src1, s11, s12, s13, stream);
    } else {
        GGML_ASSERT(src1->type == GGML_TYPE_F32);
        fp8_quantize_src1(ctx, (const float *) src1->data, src1_fp8.ptr, src1_amax.ptr, src1_scale.ptr,
            ne10, ne11, ne12, ne_src1, s11, s12, s13, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t a_desc;
    cublasLtMatrixLayout_t b_desc;
    cublasLtMatrixLayout_t d_desc;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t trans_a = CUBLAS_OP_T;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &src1_scale.ptr, sizeof(src1_scale.ptr)));
    if (weight_scale) {
        const float * scale_ptr = (const float *) weight_scale->data;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_ptr, sizeof(scale_ptr)));
    }
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    // src1 batches that share a src0 matrix are adjacent in the compact src1 copy and in dst, fold them into N
    const int64_t n = ne11*(ne02 == 1 ? r2*r3 : r2);

    // batch the remaining matmuls with a fixed src0 stride, or issue one batched call per i3 if there is none
    int64_t batch_count = ne02;
    int64_t stride_a    = nb02;
    int64_t n_calls     = ne13;
    if (ne02 == 1) {
        batch_count = ne03;
        stride_a    = nb03;
        n_calls     = 1;
    } else if (r3 == 1 && (ne03 == 1 || nb03 == ne02*nb02)) {
        batch_count = ne02*ne03;
        n_calls     = 1;
    }

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, ne00, ne01, ne00));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, ne10, n, ne10));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d_desc, dst->type == GGML_TYPE_BF16 ? CUDA_R_16BF : CUDA_R_32F, ne0, n, ne0));
    if (batch_count > 1) {
        fp8_set_batch(a_desc, batch_count, stride_a);
        fp8_set_batch(b_desc, batch_count, ne10*n);
        fp8_set_batch(d_desc, batch_count, ne0*n);
    }

    // TODO: Allow workspace in the heuristic search for potential performance gains.
    // cuBLASLt takes caller-owned workspace per matmul call.
    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    cublasLtMatmulHeuristicResult_t heuristic;
    int returned = 0;
    const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(
        ctx.cublaslt_handle(), op_desc, a_desc, b_desc, d_desc, d_desc, preference, 1, &heuristic, &returned);
    CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(preference));
    if (status != CUBLAS_STATUS_SUCCESS || returned == 0) {
        fp8_destroy_matmul(op_desc, a_desc, b_desc, d_desc);
        return false;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (int64_t i3 = 0; i3 < n_calls; ++i3) {
        const char * a = (const char *) src0->data + (i3/r3)*nb03;
        const uint8_t * b = src1_fp8.ptr + i3*ne12*ne11*ne10;
        void * d = (char *) dst->data + i3*dst->nb[3];
        CUBLAS_CHECK(cublasLtMatmul(ctx.cublaslt_handle(), op_desc, &alpha, a, a_desc, b, b_desc,
            &beta, d, d_desc, d, d_desc, &heuristic.algo, nullptr, 0, stream));
    }

    fp8_destroy_matmul(op_desc, a_desc, b_desc, d_desc);
    return true;
}

#else

bool ggml_cuda_mul_mat_fp8(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * weight_scale) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, weight_scale);
    return false;
}

#endif

#ifdef GGML_CUDA_VOLTA_FP8
#include "volta-fp8/kernel.cuh"

// Only magnitude 0x7f carries into the high bit of its byte.
static __device__ __forceinline__ unsigned volta_nan_bits(unsigned v) {
    return ((v & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u;
}

static __global__ void volta_check_fp8(const uint2 * w, const uint2 * x, int nw, int nx, unsigned * has_nan) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nw + nx) {
        const uint2 v = i < nw ? w[i] : x[i - nw];
        if (volta_nan_bits(v.x) | volta_nan_bits(v.y)) {
            atomicExch(has_nan, 1u);
        }
    }
}

static __device__ __forceinline__ uint8_t volta_e4m3(float x) {
    const unsigned bits = __float_as_uint(x);
    const unsigned mag = bits & 0x7fffffffu;
    // Keep three mantissa bits and round ties to even before rebiasing the exponent.
    unsigned code = ((mag + 0x7ffffu + ((mag >> 20) & 1)) >> 20) - (120u << 3);
    code = min(code, 126u);
    if (mag < 0x3c800000u) {
        code = __float2uint_rn(fabsf(x)*512.f);
    }
    return mag > 0x7f800000u ? 0x7f : ((bits >> 24) & 0x80) | code;
}

template<typename T>
static __global__ void volta_pack(const T * x, uint8_t * y, const float * scale, int count, unsigned * has_nan) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const uint8_t code = volta_e4m3(__fdiv_rn(ggml_cuda_cast<float>(x[i]), *scale));
        y[i] = code;
        if (code == 0x7f) {
            atomicExch(has_nan, 1u);
        }
    }
}

static __global__ void volta_pack4(const float4 * x, unsigned * y, const float * scale, int count, unsigned * has_nan) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float4 v = x[i];
        const float d = *scale;
        const unsigned codes = unsigned(volta_e4m3(__fdiv_rn(v.x, d))) |
                              (unsigned(volta_e4m3(__fdiv_rn(v.y, d))) << 8) |
                              (unsigned(volta_e4m3(__fdiv_rn(v.z, d))) << 16) |
                              (unsigned(volta_e4m3(__fdiv_rn(v.w, d))) << 24);
        y[i] = codes;
        if (volta_nan_bits(codes)) {
            atomicExch(has_nan, 1u);
        }
    }
}

template<typename T>
static __global__ void volta_amax(const T * x, float * partials, int count) {
    float value = 0.f;
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const float v = fabsf(ggml_cuda_cast<float>(x[i]));
        value = fmaxf(value, isfinite(v) ? v : 448.f);
    }
    __shared__ float shared[WARP_SIZE];
    value = block_reduce<block_reduce_method::MAX, 256>(value, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = value;
    }
}

enum class volta_mode { off, automatic, w8a8, w8a16 };

static volta_mode volta_fp8_mode() {
    static const volta_mode mode = [] {
        const char * value = getenv("GGML_CUDA_VOLTA_FP8");
        if (!value || !strcmp(value, "auto")) {
            return volta_mode::automatic;
        }
        if (!strcmp(value, "w8a8")) {
            return volta_mode::w8a8;
        }
        if (!strcmp(value, "w8a16")) {
            return volta_mode::w8a16;
        }
        return volta_mode::off;
    }();
    return mode;
}

static bool volta_use_a8(const ggml_tensor * dst, bool raw) {
    return raw || volta_fp8_mode() == volta_mode::w8a8 ||
        (volta_fp8_mode() == volta_mode::automatic && ggml_prec_get_src(dst, 1) == GGML_PREC_Q8);
}

bool ggml_cuda_volta_fp8_shape(const ggml_tensor * dst, int64_t m, int64_t n, int64_t k, bool raw) {
    const volta_mode mode = volta_fp8_mode();
    const ggml_prec prec = ggml_prec_get_src(dst, 1);
    if (mode == volta_mode::off || m < 32 || k % 8 || n % 4 ||
            (prec != GGML_PREC_UNDEFINED && prec != GGML_PREC_F16 && prec != GGML_PREC_Q8) ||
            ggml_prec_get_acc(dst) == GGML_PREC_F32 || ggml_prec_get_acc(dst) == GGML_PREC_BF16 ||
            (prec == GGML_PREC_F16 && volta_use_a8(dst, raw)) || (raw && mode == volta_mode::w8a16)) {
        return false;
    }
    if (mode != volta_mode::automatic) {
        return true;
    }
    if (k < 4096 || n < 2048) {
        return false;
    }
    if (n < 4096) {
        return m >= 512;
    }
    if (volta_use_a8(dst, raw)) {
        return m >= (k > 4096 ? 512 : 256);
    }
    return m >= (k > 4096 ? 128 : 64);
}

bool ggml_cuda_volta_fp8(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                         ggml_tensor * dst, const ggml_tensor * ws, const ggml_tensor * xs) {
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VOLTA || (w->type != GGML_TYPE_F8_E4M3 && w->type != GGML_TYPE_MXFP8_E4M3) ||
            dst->type != GGML_TYPE_F32 || !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(dst) ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
            !ggml_cuda_is_aligned(w, 8) || !ggml_cuda_is_aligned(dst, 16) ||
            w->ne[1] > 65535*128 ||
            ggml_nelements(w) > INT_MAX || ggml_nelements(x) > INT_MAX || ggml_nelements(dst) > INT_MAX ||
            (ws && (ws->type != GGML_TYPE_F32 || !ggml_is_contiguous(ws) ||
                (!ggml_is_scalar(ws) && (ggml_nelements(ws) != w->ne[1] || !ggml_cuda_is_aligned(ws, 16))))) ||
            (xs && (xs->type != GGML_TYPE_F32 || !ggml_is_scalar(xs)))) {
        return false;
    }
    const bool mxfp8 = w->type == GGML_TYPE_MXFP8_E4M3;
    const bool raw = x->type == GGML_TYPE_F8_E4M3;
    const int m = x->ne[1], n = w->ne[1], k = w->ne[0];
    if (!ggml_cuda_volta_fp8_shape(dst, m, n, k, raw)) {
        return false;
    }
    if (mxfp8 && volta_fp8_mode() == volta_mode::automatic && (m > 128 || n < 4096)) {
        return false;
    }
    const bool a8 = volta_use_a8(dst, raw);
    if ((raw && !ggml_cuda_is_aligned(x, 8)) ||
            (x->type == GGML_TYPE_F16 && (a8 || !ggml_cuda_is_aligned(x, 16))) ||
            (!raw && x->type != GGML_TYPE_F16 && x->type != GGML_TYPE_BF16 && x->type != GGML_TYPE_F32)) {
        return false;
    }

    const int count = m*k;
    cudaStream_t stream = ctx.stream();
    // Recheck on each replay. Views and expert slices can reuse an address with different contents.
    ggml_cuda_pool_alloc<unsigned> has_nan(ctx.pool(), 1);
    CUDA_CHECK(cudaMemsetAsync(has_nan.ptr, 0, sizeof(unsigned), stream));
    const int nw = mxfp8 ? 0 : ggml_nelements(w)/8;
    const int nx = raw ? count/8 : 0;
    if (nw + nx > 0) {
        volta_check_fp8<<<(nw + nx + 255)/256, 256, 0, stream>>>(
            (const uint2 *) w->data, (const uint2 *) x->data, nw, nx, has_nan.ptr);
    }

    ggml_cuda_pool_alloc<uint8_t> packed(ctx.pool());
    ggml_cuda_pool_alloc<float> tmp(ctx.pool());
    const void * input = x->data;
    const float * scale = a8 && xs ? (const float *) xs->data : nullptr;
    if (a8 && !raw) {
        packed.alloc(count);
        const int blocks = (count - 1)/256 + 1;
        const auto quantize = [&](auto data) {
            if (!scale) {
                const int groups = std::min(blocks, 1024);
                tmp.alloc(groups + 1);
                volta_amax<<<groups, 256, 0, stream>>>(data, tmp.ptr, count);
                fp8_amax_final<true><<<1, 256, 0, stream>>>(tmp.ptr, groups, tmp.ptr + groups);
                scale = tmp.ptr + groups;
            }
            if (x->type == GGML_TYPE_F32 && ggml_cuda_is_aligned(x, 16)) {
                volta_pack4<<<(count/4 + 255)/256, 256, 0, stream>>>(
                    (const float4 *) input, (unsigned *) packed.ptr, scale, count/4, has_nan.ptr);
            } else {
                volta_pack<<<blocks, 256, 0, stream>>>(data, packed.ptr, scale, count, has_nan.ptr);
            }
        };
        if (x->type == GGML_TYPE_F32) {
            quantize((const float *) input);
        } else {
            quantize((const nv_bfloat16 *) input);
        }
        input = packed.ptr;
    } else if (!a8 && x->type != GGML_TYPE_F16) {
        packed.alloc(size_t(count)*sizeof(half));
        ggml_get_to_fp16_cuda(x->type)(input, (half *) packed.ptr, count, stream);
        input = packed.ptr;
    }
    CUDA_CHECK(cudaGetLastError());
    return volta_fp8_gemm(stream, a8, m, n, k, input, w->data, (float *) dst->data,
                          ws ? (const float *) ws->data : nullptr, scale, ws && !ggml_is_scalar(ws), has_nan.ptr, mxfp8);
}
bool ggml_cuda_mxfp8_ffn(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        ggml_tensor * down, float beta, float limit) {
    const auto & device = ggml_cuda_info().devices[ctx.device];
    const char * mode = getenv("GGML_CUDA_MXFP8_FFN");
    if (device.cc != GGML_CUDA_CC_VOLTA || !device.supports_cooperative_launch ||
            (mode && !strcmp(mode, "off")) || ggml_cuda_high_precision()) {
        return false;
    }
    const bool moe = down->op == GGML_OP_MUL_MAT_ID;
    const auto * gu = gate->src[0];
    const auto * uu = up->src[0];
    const auto * dw = down->src[0];
    const auto * x = gate->src[1];
    const auto * ids = moe ? gate->src[2] : nullptr;
    const bool merged = gate == up;
    if (!moe && x->ne[1] > 1 && (!mode || strcmp(mode, "on"))) {
        return false;
    }
    if (gu->type != GGML_TYPE_MXFP8_E4M3 || uu->type != gu->type || dw->type != gu->type ||
            x->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || down->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(gu) || !ggml_is_contiguous(uu) || !ggml_is_contiguous(dw) ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(down) || gu->ne[3] != 1 || dw->ne[3] != 1 ||
            gu->ne[0] != x->ne[0] || !ggml_are_same_shape(gu, uu) ||
            gu->ne[1] != dw->ne[0]*(merged ? 2 : 1) || gu->ne[2] != dw->ne[2] ||
            up->src[1] != x || (moe && (ids != up->src[2] || ids != down->src[2] ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || !ggml_is_matrix(ids)))) {
        return false;
    }
    const ggml_tensor * matrices[] = {gate, up, down};
    for (const auto * mm : matrices) {
        if (mm->op != down->op || ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) ||
                ggml_prec_get_src(mm, 1) != GGML_PREC_UNDEFINED || ggml_prec_get_acc(mm) != GGML_PREC_UNDEFINED ||
                ggml_get_op_params_i32(mm, 1) != GGML_HINT_NONE ||
                (moe && (ggml_get_op_params_i32(mm, GGML_MUL_MAT_ID_EXPERT_OFFSET) || mm->src[5] || mm->src[6] || mm->src[7]))) {
            return false;
        }
    }
    const ggml_tensor * tensors[] = {gu, uu, dw, x, down};
    for (const auto * t : tensors) {
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (t->ne[d] <= 0 || t->ne[d] > 16384) {
                return false;
            }
        }
    }
    if (ids && (ids->ne[0] > 128 || ids->ne[1] > 4096)) {
        return false;
    }
    volta_mxfp8_ffn_args args = {};
    args.k = gu->ne[0];
    args.hidden = dw->ne[0];
    args.n = dw->ne[1];
    args.experts = gu->ne[2];
    args.used = moe ? ids->ne[0] : 1;
    args.tokens = moe ? ids->ne[1] : x->ne[1];
    args.input_slots = moe ? x->ne[1] : 1;
    if (args.k <= 0 || args.k > 16384 || args.hidden <= 0 || args.hidden > 16384 || args.n <= 0 || args.n > 16384 ||
            args.experts <= 0 || args.experts > 1024 || args.used <= 0 || args.used > 128 || args.tokens <= 0 || args.tokens > 4096 || (args.tokens > 4 && args.n % 4 != 0) ||
            int64_t(args.tokens)*args.used*std::max({args.k, args.hidden, args.n}) > INT_MAX ||
            (moe && (x->ne[2] != args.tokens || (args.input_slots != 1 && args.input_slots != args.used))) ||
            (!moe && (!ggml_is_matrix(x) || !ggml_is_matrix(gu) || !ggml_is_matrix(dw))) ||
            x->ne[3] != 1 || down->ne[0] != args.n || down->ne[1] != (moe ? args.used : args.tokens) ||
            down->ne[2] != (moe ? args.tokens : 1) || down->ne[3] != 1) {
        return false;
    }
    args.gate = gu->data;
    args.up = merged ? static_cast<const char *>(gu->data) + args.hidden*gu->nb[1] : uu->data;
    args.down = dw->data;
    args.x = static_cast<const float *>(x->data);
    args.ids = ids ? static_cast<const int *>(ids->data) : nullptr;
    args.out = static_cast<float *>(down->data);
    args.gate_stride = gu->nb[2];
    args.up_stride = uu->nb[2];
    args.down_stride = dw->nb[2];
    args.ids_stride = ids ? ids->nb[1]/sizeof(int32_t) : 0;
    args.merged = merged;
    args.beta = beta;
    args.limit = limit;
    const size_t workspace_size = volta_mxfp8_ffn_workspace(args);
    if (workspace_size > 512ull*1024*1024) {
        return false;
    }
    ggml_cuda_pool_alloc<uint8_t> workspace(ctx.pool(), workspace_size);
    return volta_mxfp8_ffn(ctx.stream(), args, workspace.ptr, device.nsm);
}

#endif
