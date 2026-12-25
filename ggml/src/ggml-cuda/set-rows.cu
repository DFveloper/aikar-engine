#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "set-rows.cuh"
#include "nvfp4.cuh"
#include "cpy-utils.cuh"
#include "turbo-quant.cuh"

typedef void (*set_rows_kernel_t)(const char * src, char * dst);

template <typename src_t, typename idx_t, typename block_t, bool turbo4>
static __global__ void k_set_rows_turbo(
        const src_t * __restrict__ src0,
        const idx_t * __restrict__ src1,
        char * __restrict__ dst,
        const int64_t ne_total,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s10, const int64_t s11, const int64_t s12,
        const int64_t s1,  const int64_t s2,  const int64_t s3,
        const uint3 ne00, const uint3 ne01, const uint3 ne02,
        const uint3 ne11_fd, const uint3 ne12_fd) {
    const int64_t block_index = blockIdx.x;
    if (block_index >= ne_total) {
        return;
    }

    const int tid = threadIdx.x;
    const int64_t i_base = block_index*128;
    uint32_t tmp = (uint32_t) i_base;
    uint2 div_mod = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp = div_mod.x;
    div_mod = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp = div_mod.x;
    div_mod = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t dst_row = src1[i01*s10 + i11*s11 + i12*s12];
    const float value = ggml_cuda_cast<float>(src0[i01*s01 + i02*s02 + i03*s03 + i00 + tid]);

    __shared__ float work[128];
    __shared__ uint8_t codes[128];
    work[tid] = value*value;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            work[tid] += work[tid + stride];
        }
        __syncthreads();
    }

    const float norm = sqrtf(work[0]);
    __syncthreads();
    const float normalized = norm > 1e-10f ? value/norm : 0.0f;
    const float rotated = turbo_wht_128_cuda<false>(normalized, work);
    const int code = turbo4 ? turbo_nearest_4_cuda(rotated) : turbo_nearest_3_cuda(rotated);
    codes[tid] = code;
    work[tid] = turbo4
        ? turbo_centroids_4_cuda[code]*turbo_centroids_4_cuda[code]
        : turbo_centroids_3_cuda[code]*turbo_centroids_3_cuda[code];
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            work[tid] += work[tid + stride];
        }
        __syncthreads();
    }

    block_t * dst_blocks = (block_t *) (dst + dst_row*s1 + i02*s2 + i03*s3);
    block_t * dst_block = dst_blocks + i00/128;
    if (tid == 0) {
        const float recon_norm = sqrtf(work[0]);
        dst_block->norm = __float2half(recon_norm > 1e-10f ? norm/recon_norm : norm);
    }
    if constexpr (turbo4) {
        if (tid < 64) {
            dst_block->qs[tid] = codes[2*tid] | (codes[2*tid + 1] << 4);
        }
    } else {
        if (tid < 32) {
            dst_block->qs[tid] = (codes[4*tid] & 3) | ((codes[4*tid + 1] & 3) << 2) |
                ((codes[4*tid + 2] & 3) << 4) | ((codes[4*tid + 3] & 3) << 6);
        }
        if (tid < 16) {
            uint8_t packed = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                packed |= (codes[8*tid + i] >> 2) << i;
            }
            dst_block->signs[tid] = packed;
        }
    }
}

template <typename src_t, typename idx_t, typename block_t, bool turbo4>
static void set_rows_cuda_turbo(
        const src_t * src0, const idx_t * src1, char * dst,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne11, const int64_t ne12,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {
    GGML_ASSERT(ne00 % 128 == 0);
    const int64_t ne_total = ne00*ne01*ne02*ne03/128;
    if (ne_total == 0 || ne11 == 0 || ne12 == 0) {
        return;
    }

    k_set_rows_turbo<src_t, idx_t, block_t, turbo4><<<ne_total, 128, 0, stream>>>(
        src0, src1, dst, ne_total,
        nb01/sizeof(src_t), nb02/sizeof(src_t), nb03/sizeof(src_t),
        nb10/sizeof(idx_t), nb11/sizeof(idx_t), nb12/sizeof(idx_t),
        nb1, nb2, nb3,
        init_fastdiv_values((uint32_t) ne00), init_fastdiv_values((uint32_t) ne01),
        init_fastdiv_values((uint32_t) ne02), init_fastdiv_values((uint32_t) ne11),
        init_fastdiv_values((uint32_t) ne12));
}

template <typename src_t, typename idx_t>
static __global__ void k_set_rows_q8_kv(
        const src_t * __restrict__ src,
        const idx_t * __restrict__ rows,
        char * __restrict__ dst,
        int64_t ncols,
        int64_t nrows,
        int64_t src_row_stride,
        int64_t dst_row_stride) {
    const int64_t blocks_per_row = ncols/QK8_KV;
    const int64_t row = blockIdx.x/blocks_per_row;
    const int64_t ib = blockIdx.x%blocks_per_row;
    if (row >= nrows) {
        return;
    }

    const src_t * src_block = src + row*src_row_stride + ib*QK8_KV;
    block_q8_kv * dst_block = (block_q8_kv *) (dst + rows[row]*dst_row_stride) + ib;
    __shared__ float max_abs[QK8_KV];

    const float value = ggml_cuda_cast<float>(src_block[threadIdx.x]);
    max_abs[threadIdx.x] = fabsf(value);
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            max_abs[threadIdx.x] = fmaxf(max_abs[threadIdx.x], max_abs[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    const float scale = max_abs[0]/127.0f;
    if (threadIdx.x == 0) {
        dst_block->d = __float2half(scale);
    }
    const float inv_scale = scale ? 1.0f/scale : 0.0f;
    dst_block->qs[threadIdx.x] = (int8_t) max(-127, min(127, (int) roundf(value*inv_scale)));
}

template <typename src_t, typename idx_t>
static void set_rows_cuda_q8_kv(
        const src_t * src, const idx_t * rows, char * dst,
        int64_t ncols, int64_t nrows,
        size_t src_row_stride, size_t dst_row_stride,
        cudaStream_t stream) {
    GGML_ASSERT(ncols % QK8_KV == 0);
    if (nrows == 0) {
        return;
    }
    k_set_rows_q8_kv<src_t, idx_t><<<nrows*(ncols/QK8_KV), QK8_KV, 0, stream>>>(
            src, rows, dst, ncols, nrows, src_row_stride/sizeof(src_t), dst_row_stride);
}

template <int d_head, bool q8_kv>
static __global__ void k_rms_norm_set_rows(
        const float * __restrict__ src,
        const int64_t * __restrict__ rows,
        char * __restrict__ dst,
        int64_t n_head,
        int64_t src_head_stride,
        int64_t src_token_stride,
        int64_t dst_row_stride,
        float eps) {
    constexpr int block_size = 256;

    const int64_t row   = blockIdx.x;
    const int64_t head  = row % n_head;
    const int64_t token = row / n_head;
    const int tid = threadIdx.x;

    const float * src_row = src + token*src_token_stride + head*src_head_stride;
    float tmp = 0.0f;

    ggml_cuda_pdl_sync();
    for (int col = tid; col < d_head; col += block_size) {
        const float value = src_row[col];
        tmp += value*value;
    }

    extern __shared__ float scratch[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, scratch);
    const float norm_scale = rsqrtf(tmp/d_head + eps);

    ggml_cuda_pdl_lc();
    if constexpr (q8_kv) {
        block_q8_kv * dst_row = (block_q8_kv *) (dst + rows[row]*dst_row_stride);

        for (int col_base = 0; col_base < d_head; col_base += block_size) {
            const int col = col_base + tid;
            const float value = src_row[col]*norm_scale;
            scratch[tid] = fabsf(value);
            __syncthreads();

            const int lane = tid % QK8_KV;
            for (int stride = QK8_KV/2; stride > 0; stride >>= 1) {
                if (lane < stride) {
                    scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
                }
                __syncthreads();
            }

            block_q8_kv * dst_block = dst_row + col/QK8_KV;
            const float scale = scratch[tid - lane]/127.0f;
            if (lane == 0) {
                dst_block->d = __float2half(scale);
            }
            const float inv_scale = scale ? 1.0f/scale : 0.0f;
            dst_block->qs[lane] = (int8_t) max(-127, min(127, (int) roundf(value*inv_scale)));
            __syncthreads();
        }
    } else {
        half * dst_row = (half *) (dst + rows[token]*dst_row_stride) + head*d_head;
        for (int col = tid; col < d_head; col += block_size) {
            dst_row[col] = __float2half(src_row[col]*norm_scale);
        }
    }
}

template <int d_head, bool q8_kv>
static void rms_norm_set_rows_cuda(
        const float * src,
        const int64_t * rows,
        char * dst,
        int64_t n_head,
        int64_t n_tokens,
        size_t src_head_stride,
        size_t src_token_stride,
        size_t dst_row_stride,
        float eps,
        cudaStream_t stream) {
    constexpr int block_size = 256;
    const ggml_cuda_kernel_launch_params launch_params = {
        (unsigned int) (n_head*n_tokens), block_size, block_size*sizeof(float), stream
    };
    ggml_cuda_kernel_launch(k_rms_norm_set_rows<d_head, q8_kv>, launch_params,
        src, rows, dst, n_head, src_head_stride/sizeof(float), src_token_stride/sizeof(float), dst_row_stride, eps);
}

void ggml_cuda_op_rms_norm_set_rows(ggml_backend_cuda_context & ctx,
                                    ggml_tensor *               rms_norm,
                                    ggml_tensor *               set_rows) {
    const ggml_tensor * src = rms_norm->src[0];
    const ggml_tensor * rows = set_rows->src[1];

    GGML_ASSERT(src->type == GGML_TYPE_F32);
    GGML_ASSERT(rows->type == GGML_TYPE_I64);
    GGML_ASSERT(src->ne[0] == 256 || src->ne[0] == 512);

    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const bool q8_kv = set_rows->type == GGML_TYPE_Q8_KV;
    const int64_t d_head = src->ne[0];
    const int64_t n_head = src->ne[1];
    const int64_t n_tokens = src->ne[2];
    cudaStream_t stream = ctx.stream();

    if (d_head == 256) {
        if (q8_kv) {
            rms_norm_set_rows_cuda<256, true>((const float *) src->data, (const int64_t *) rows->data,
                (char *) set_rows->data, n_head, n_tokens, src->nb[1], src->nb[2], set_rows->nb[1], eps, stream);
        } else {
            rms_norm_set_rows_cuda<256, false>((const float *) src->data, (const int64_t *) rows->data,
                (char *) set_rows->data, n_head, n_tokens, src->nb[1], src->nb[2], set_rows->nb[1], eps, stream);
        }
    } else {
        if (q8_kv) {
            rms_norm_set_rows_cuda<512, true>((const float *) src->data, (const int64_t *) rows->data,
                (char *) set_rows->data, n_head, n_tokens, src->nb[1], src->nb[2], set_rows->nb[1], eps, stream);
        } else {
            rms_norm_set_rows_cuda<512, false>((const float *) src->data, (const int64_t *) rows->data,
                (char *) set_rows->data, n_head, n_tokens, src->nb[1], src->nb[2], set_rows->nb[1], eps, stream);
        }
    }
}

// Generic quantized set_rows kernel template
template <typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float *, block_type *)>
static __global__ void k_set_rows_quant(const src_t * __restrict__ src0,
                                        const idx_t * __restrict__ src1,
                                        block_type * __restrict__ dst,
                                        const int64_t ne_total,
                                        const int64_t ne10,
                                        const int64_t ne11,
                                        const int64_t ne12,
                                        const int64_t ne13,
                                        const int64_t s01,
                                        const int64_t s02,
                                        const int64_t s03,
                                        const int64_t s10,
                                        const int64_t s11,
                                        const int64_t s12,
                                        const int64_t s1,
                                        const int64_t s2,
                                        const int64_t s3,
                                        const uint3   ne00,
                                        const uint3   ne01,
                                        const uint3   ne02,
                                        const uint3   ne11_fd,
                                        const uint3   ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * qk;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    block_type * dst_row_ptr = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_type);

    const src_t * src_block = src0_row + i00;
    block_type * dst_block = dst_row_ptr + i00 / qk;

    if constexpr (std::is_same_v<src_t, float>) {
        quantize_func(src_block, dst_block);
    } else {
        // the quantize functions take F32 input: widen the block first
        float src_block_f32[qk];
#pragma unroll
        for (int j = 0; j < qk; ++j) {
            src_block_f32[j] = ggml_cuda_cast<float>(src_block[j]);
        }
        quantize_func(src_block_f32, dst_block);
    }

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

// Template dispatch function for quantized set_rows
template<typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float*, block_type*)>
static void set_rows_cuda_quant(
        const src_t * src0_d, const idx_t * src1_d, block_type * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    GGML_ASSERT(ne00 % qk == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / qk;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);

    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1;
    const int64_t s2  = nb2;
    const int64_t s3  = nb3;

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        k_set_rows_quant<src_t, idx_t, block_type, qk, quantize_func><<<grid_size, block_size, 0, stream>>>(
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01, s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd,
            ne01_fd, ne02_fd, ne11_fd, ne12_fd);
    }
}

template <typename src_t, typename idx_t, typename dst_t>
static __global__ void k_set_rows(const src_t * src0_ptr,
                                  const idx_t * src1_ptr,
                                  dst_t * dst_ptr,
                                  const int64_t ne_total,
                                  const int64_t ne10,
                                  const int64_t ne11,
                                  const int64_t ne12,
                                  const int64_t ne13,
                                  const int64_t s01,
                                  const int64_t s02,
                                  const int64_t s03,
                                  const int64_t s10,
                                  const int64_t s11,
                                  const int64_t s12,
                                  const int64_t s1,
                                  const int64_t s2,
                                  const int64_t s3,
                                  const uint3   ne00,
                                  const uint3   ne01,
                                  const uint3   ne02,
                                  const uint3   ne11_fd,
                                  const uint3   ne12_fd) {
    const src_t * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const idx_t * GGML_CUDA_RESTRICT src1 = src1_ptr;
    dst_t       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);
    ggml_cuda_pdl_lc();

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    dst_t * dst_row_ptr    = dst + dst_row*s1 + i02*s2 + i03*s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

template<typename src_t, typename idx_t, typename dst_t>
static void set_rows_cuda(
        const src_t * src0_d, const idx_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    const int64_t ne_total = ne00 * ne01 * ne02 * ne03;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);


    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1/sizeof(dst_t);
    const int64_t s2  = nb2/sizeof(dst_t);
    const int64_t s3  = nb3/sizeof(dst_t);

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_size, block_size, 0, stream);
        ggml_cuda_kernel_launch(k_set_rows<src_t, idx_t, dst_t>, launch_params,
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01,
            s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd, ne01_fd, ne02_fd,
            ne11_fd, ne12_fd);
    }
}

template<typename src_t, typename idx_t>
static void set_rows_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const src_t * src0_d = (const src_t *)src0->data;
    const idx_t * src1_d = (const idx_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F32) {
        set_rows_cuda(
            src0_d, src1_d, (float*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_BF16) {
        set_rows_cuda(
            src0_d, src1_d, (nv_bfloat16*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F8_E4M3) {
        set_rows_cuda(
            src0_d, src1_d, (ggml_fp8_e4m3_t *) dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_0, QK4_0, quantize_f32_q4_0_block>(
            src0_d, src1_d, (block_q4_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_1, QK4_1, quantize_f32_q4_1_block>(
            src0_d, src1_d, (block_q4_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_0, QK5_0, quantize_f32_q5_0_block>(
            src0_d, src1_d, (block_q5_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_1, QK5_1, quantize_f32_q5_1_block>(
            src0_d, src1_d, (block_q5_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q8_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q8_0, QK8_0, quantize_f32_q8_0_block>(
            src0_d, src1_d, (block_q8_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q8_KV) {
        GGML_ASSERT(ne02 == 1 && ne03 == 1 && ne11 == 1 && ne12 == 1 && ne13 == 1);
        set_rows_cuda_q8_kv<src_t, idx_t>(src0_d, src1_d, (char *) dst->data,
                ne00, ne01, nb01, nb1, stream);
    } else if (dst->type == GGML_TYPE_IQ4_NL) {
        set_rows_cuda_quant<src_t, idx_t, block_iq4_nl, QK4_NL, quantize_f32_iq4_nl_block>(
            src0_d, src1_d, (block_iq4_nl*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_MXFP4) {
        set_rows_cuda_quant<src_t, idx_t, block_mxfp4, QK_MXFP4, quantize_f32_mxfp4_block>(
            src0_d, src1_d, (block_mxfp4 *) dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_TURBO3_0) {
        set_rows_cuda_turbo<src_t, idx_t, block_turbo3_0, false>(
            src0_d, src1_d, (char *) dst->data,
            ne00, ne01, ne02, ne03, ne11, ne12,
            nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3, stream);
    } else if (dst->type == GGML_TYPE_TURBO4_0) {
        set_rows_cuda_turbo<src_t, idx_t, block_turbo4_0, true>(
            src0_d, src1_d, (char *) dst->data,
            ne00, ne01, ne02, ne03, ne11, ne12,
            nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3, stream);
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int32_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int32_t * src1_d = (const int32_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int64_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int64_t * src1_d = (const int64_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (dst->type == GGML_TYPE_NVFP4 || dst->type == GGML_TYPE_FP4_KV) {
        ggml_cuda_set_rows_nvfp4(ctx, src0, src1, dst);
        return;
    }

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16 || (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16));
    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    if (src0->type == GGML_TYPE_F32) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<float, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<float, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_F16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<half, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<half, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_BF16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<nv_bfloat16, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<nv_bfloat16, int32_t>(ctx, src0, src1, dst);
        }
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}
