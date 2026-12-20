#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

#include <cstdint>
#ifdef GGML_CUDA_VOLTA_FP16
#include "volta-fp16/kernel.cuh"
#endif

bool ggml_cuda_volta_q4_grouped();
int ggml_cuda_volta_q4_exact();
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "volta-fp16/exact-q4.cuh"
#endif

// Each expert has at most one partial tile. Keep short tails out of the wide GEMM.
static __global__ void split_q4_expert_tiles(ggml_cuda_mm_id_tile_spec * tiles, ggml_cuda_mm_id_tile_spec * tails,
        ggml_cuda_mm_id_tile_spec * small, int count, int width) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < count) {
        const auto tile = tiles[i];
        const int rows = tile.col_high - tile.col_low;
        if (rows > 0 && rows <= width) {
            auto * target = small && rows <= 4 ? small : tails;
            target[tile.expert] = tile;
            tiles[i].col_high = tile.col_low;
        }
    }
}

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

static __device__ int expert_batch_token(int token, int tokens) {
    return (token % 2)*((tokens + 1)/2) + token/2;
}

static __global__ void remap_expert_ids(const int32_t * ids, int32_t * local, int count, int used, int stride, int offset, int experts) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const int token = expert_batch_token(i/used, count/used);
        const int64_t expert = int64_t(ids[int64_t(token)*stride + i % used]) - offset;
        local[i] = expert >= 0 && expert < experts ? expert : INT_MAX;
    }
}

// Interleave the two batch halves inside each expert tile, then restore physical row IDs.
static __global__ void restore_expert_rows(
        int32_t * src, int32_t * dst, int32_t * inverse, int count, int tokens, int used, int stride) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int destination = dst[i];
    dst[i] = expert_batch_token(destination/used, tokens)*used + destination%used;
    if (inverse) {
        inverse[expert_batch_token(i/used, tokens)*used + i%used] = src[i];
    } else {
        const int source = src[i];
        src[i] = expert_batch_token(source/stride, tokens)*stride + source%stride;
    }
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, bool * scale_applied) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    const ggml_tensor * global_ids = ids;
    const int expert_offset = fusion ? fusion->expert_offset :
        (dst->op == GGML_OP_MUL_MAT_ID ? ggml_get_op_params_i32(dst, GGML_MUL_MAT_ID_EXPERT_OFFSET) - 1 : -1);
    ggml_cuda_pool_alloc<int32_t> local_ids(ctx.pool());
    ggml_tensor local_ids_tensor;
    if (ids && expert_offset >= 0) {
        GGML_ASSERT(ggml_nelements(ids) <= INT_MAX && ids->nb[0] == sizeof(int32_t));
        const int count = ggml_nelements(ids);
        local_ids.alloc(count);
        remap_expert_ids<<<count / 256 + (count % 256 != 0), 256, 0, stream>>>(
            static_cast<const int32_t *>(ids->data), local_ids.get(), count, ids->ne[0], ids->nb[1] / sizeof(int32_t), expert_offset, src0->ne[2]);
        CUDA_CHECK(cudaGetLastError());
        local_ids_tensor = *ids;
        local_ids_tensor.data = local_ids.get();
        local_ids_tensor.nb[1] = ids->ne[0] * sizeof(int32_t);
        ids = &local_ids_tensor;
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
    }

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (cc == GGML_CUDA_CC_VOLTA && src0->type == GGML_TYPE_Q4_0 && !fallback && ncols_opt > 16 && ncols_opt <= 24) {
                ncols_opt = 32;
            }
        }

        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
    }
    // Smaller expert tiles reduce padding during prompt processing.
    if (ids && ne12 >= 256) {
        const int expert_tile = cc == GGML_CUDA_CC_VOLTA && src0->type == GGML_TYPE_Q4_0 ? 32 : 64;
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, expert_tile, fallback, cc, prec_src1);
        if (config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, cc) <= smpbo) {
            J_best = expert_tile;
            nthreads_best = config.nthreads;
        }
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, dst_d,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    const bool reduce_experts = dst->op == GGML_OP_MUL_MAT_ID && dst->src[5];
    GGML_ASSERT(ne1 == (reduce_experts ? 1 : n_expert_used));

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    bool cutlass = false;
#ifdef GGML_CUDA_VOLTA_FP16
    cutlass = ggml_cuda_volta_q4_experts_enabled() && cc == GGML_CUDA_CC_VOLTA &&
        src0->type == GGML_TYPE_Q4_0 && src1->type == GGML_TYPE_F32 &&
        J_best == 32 && ne12 >= 256 && ne12 <= 8192 && ne02 == 128 && n_expert_used == 8 && !reduce_experts && expert_offset < 0 &&
        ggml_is_contiguous(src1) && (uintptr_t(src1->data) % 16) == 0 && ggml_is_contiguous(dst) && uintptr_t(dst_d)%alignof(float2) == 0 && s01 == ne00/32 &&
        ((gate && fusion->glu_op == GGML_GLU_OP_GEGLU && ne11 == 1 && ne00 == 2816 && ne01 == 704 &&
          s02 == 1408*88 && static_cast<const char *>(gate->data) + 704*nb01 == src0_d) ||
         (!fusion && ne11 == 8 && ne00 == 704 && ne01 == 2816 && s02 == 2816*22));
#endif
    const int tile_width = cutlass ? 64 : J_best;
    const int ntj = (ne_get_rows + tile_width - 1) / tile_width + ne02;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = !cutlass && ne11 == 1 && n_expert_used > 1;
    if (cutlass || expert_offset >= 0) {
        CUDA_CHECK(cudaMemsetAsync(ids_src1.get(), dedup_bcast ? 0xff : 0, ne_get_rows * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(ids_dst.get(), 0, (ne_get_rows + J_best - 1) * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, ntj * sizeof(ggml_cuda_mm_id_tile_spec), stream));
    }

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, tile_width, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, stream);
        CUDA_CHECK(cudaGetLastError());
    }

#ifdef GGML_CUDA_VOLTA_FP16
    if (cutlass) {
        // The iterator reads a full tile. The epilogue only stores routed rows.
        ggml_cuda_pool_alloc<half> compact(ctx.pool(), (gate ? ne12 : ne_get_rows + 63)*ne00);
        const ggml_tensor * scale = !gate && scale_applied ? ggml_get_src_scale(dst, 0) : nullptr;
        const bool fold = scale && scale->type == GGML_TYPE_F32 && ggml_nelements(scale) == ne02 && ggml_is_contiguous(scale);
        if (scale_applied) {
            *scale_applied = fold;
        }
        ggml_cuda_volta_q4_experts(static_cast<const float *>(src1->data), gate ? gate->data : src0->data,
            dst_d, compact.get(), ids_src1.get(), ids_dst.get(), tile_spec.get(), ntj, gate ? ne12 : ne_get_rows, gate != nullptr, stream, fold ? static_cast<const float *>(scale->data) : nullptr, ggml_cuda_volta_expert_layout(src0));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif

    ggml_cuda_pool_alloc<int32_t> inverse_rows(ctx.pool());
    const int32_t * quant_rows = ids_src1.get();
    if (expert_offset >= 0) {
        if (dedup_bcast) inverse_rows.alloc(ne_get_rows);
        restore_expert_rows<<<(ne_get_rows + 255)/256, 256, 0, stream>>>(
            ids_src1.get(), ids_dst.get(), inverse_rows.get(), ne_get_rows, ne12, n_expert_used, nb12/nb11);
        CUDA_CHECK(cudaGetLastError());
        if (dedup_bcast) quant_rows = inverse_rows.get();
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, quant_rows, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, quant_rows, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, quant_rows, src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, quant_rows, src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

    args.expert_layout = ggml_cuda_volta_expert_layout(src0);
    if (reduce_experts) {
        args.reduction = { (const float *) dst->src[7]->data, (const float *) dst->src[5]->data,
                (const int32_t *) global_ids->data, int(n_expert_used), int(global_ids->nb[1]/sizeof(int32_t)) };
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
    }

    const auto aligned = [](const ggml_tensor * w) {
        const size_t alignment = w->ne[0] == 2816 ? 8 : 4;
        return (uintptr_t(w->data) | w->nb[1] | w->nb[2]) % alignment == 0;
    };
    const bool exact = cc == GGML_CUDA_CC_VOLTA && src0->type == GGML_TYPE_Q4_0 && ggml_cuda_volta_q4_exact() &&
            prec_src1 == GGML_PREC_Q8 && aligned(src0) && (!gate || aligned(gate)) && ne02 == 128 && n_expert_used == 8 && !reduce_experts && expert_offset < 0 &&
            (ne12 == 128 || ne12 == 288 || ne12 == 512 || ne12 == 640 || ne12 == 768 || ne12 == 1024) && J_best <= 32 &&
            ((gate && ne00 == 2816 && ne01 == 704) || (!gate && ne00 == 704 && ne01 == 2816));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const auto launch_exact = [&]() {
        const dim3 threads(32, (args.J_best+7)/8);
        ggml_cuda_pool_alloc<uint2> fragments(ctx.pool(), size_t(args.ntj)*threads.y*8*(ne00/4));
        prepare_q8_mma<<<dim3(ne00/32, args.ntj), threads.y*64, 0, stream>>>(args, fragments.get());
        CUDA_CHECK(cudaGetLastError());
        if (args.expert_layout && gate) {
            exact_q4_experts<true, true><<<dim3(ne01/16, args.ntj), threads, 0, stream>>>(args, fragments.get());
        } else if (args.expert_layout) {
            exact_q4_experts<false, true><<<dim3(ne01/32, args.ntj), threads, 0, stream>>>(args, fragments.get());
        } else if (gate) {
            exact_q4_experts<true><<<dim3(ne01/16, args.ntj), threads, 0, stream>>>(args, fragments.get());
        } else {
            exact_q4_experts<false><<<dim3(ne01/32, args.ntj), threads, 0, stream>>>(args, fragments.get());
        }
        CUDA_CHECK(cudaGetLastError());
    };
    if (exact && ggml_cuda_volta_q4_exact() == 2) {
        launch_exact();
        return;
    }
#endif
    if (ggml_cuda_volta_q4_grouped() && cc == GGML_CUDA_CC_VOLTA && src0->type == GGML_TYPE_Q4_0 && J_best == 32 &&
            ne02 == 128 && n_expert_used == 8 && (ne12 == 512 || exact) && !reduce_experts && expert_offset < 0 &&
            ((ne00 == 2816 && (ne01 == 1408 || (gate && ne01 == 704))) || (ne00 == 704 && ne01 == 2816))) {
        constexpr int tail_width = 16;
        ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tails(ctx.pool(), ne02*(1 + int(exact)));
        CUDA_CHECK(cudaMemsetAsync(tails.get(), 0, ne02*(1 + int(exact))*sizeof(ggml_cuda_mm_id_tile_spec), stream));
        split_q4_expert_tiles<<<(ntj+255)/256,256,0,stream>>>(tile_spec.get(), tails.get(), exact ? tails.get() + ne02 : nullptr, ntj, tail_width);
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        args.J_best = tail_width;
        args.ntj = ne02;
        args.tile_spec = tails.get();
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (exact) {
            args.J_best = 8;
            args.tile_spec += ne02;
            launch_exact();
        }
#endif
        return;
    }
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

static bool ggml_cuda_mmq_type_supported(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return true;
        default:
            return false;
    }
}

static bool ggml_cuda_mmq_has_shared_memory() {
    const int    id    = ggml_cuda_get_device();
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    return smpbo >= 48 * 1024;
}

bool ggml_cuda_can_use_mmq(enum ggml_type type, int cc) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    if (!ggml_cuda_mmq_type_supported(type) || !ggml_cuda_mmq_has_shared_memory()) {
        return false;
    }

    if (GGML_CUDA_CC_IS_NVIDIA(cc) && !turing_mma_available(cc)) {
        return ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A;
    }

    return true;
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    if (!ggml_cuda_mmq_type_supported(type) || !ggml_cuda_mmq_has_shared_memory()) {
        return false;
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (cc == GGML_CUDA_CC_VOLTA) {
            if (n_experts > 0 && (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0 ||
                    type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K)) {
                return ne11 <= 2048;
            }
            if (type == GGML_TYPE_Q4_0) {
                return ne11 <= 96;
            }
        }
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
