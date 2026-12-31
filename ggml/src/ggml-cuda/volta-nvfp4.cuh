#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "common-float.cuh"

struct ggml_cuda_mm_fusion_args_device;

// Activations: [K/8][rows] words followed by [K/16][rows] scale bytes.
// GEMM weights use the original block_nvfp4 layout.
bool ggml_cuda_volta_nvfp4_supported(const ggml_tensor * dst, int cc);
GGML_BACKEND_API void ggml_cuda_volta_nvfp4_repack(const void * src, void * packed, int n, int k, cudaStream_t stream);
GGML_BACKEND_API int ggml_cuda_volta_nvfp4_quant_workspace(ggml_type type, int m, int k);
GGML_BACKEND_API int ggml_cuda_volta_nvfp4_quant_chunks(ggml_type type, int m, int k);
GGML_BACKEND_API void ggml_cuda_volta_nvfp4_row_max(const void * src, ggml_type type, float * row_max, int m, int k, cudaStream_t stream);
GGML_BACKEND_API void ggml_cuda_volta_nvfp4_pack(const void * src, ggml_type type, const float * row_max, int chunks, void * packed, float * row_scale, int m, int k, cudaStream_t stream);
GGML_BACKEND_API void ggml_cuda_volta_nvfp4_quantize(const void * src, ggml_type type, void * packed, float * row_scale,
                                   float * row_max, int m, int k, cudaStream_t stream);
GGML_BACKEND_API int ggml_cuda_volta_nvfp4_mmid_tile(int rows, int experts);
GGML_BACKEND_API int ggml_cuda_volta_nvfp4_splits(int m, int n, int k, int nsm = 80);
GGML_BACKEND_API void ggml_cuda_volta_nvfp4_gemm_kernel(const void * a, const void * b, float * partial, const float * row_scale, const float * weight_scale,
                               int m, int n, int k, int splits, cudaStream_t stream);
GGML_BACKEND_API void ggml_cuda_volta_nvfp4_reduce(const float * partial, float * dst, const float * row_scale, const float * weight_scale,
                               int m, int n, int splits, cudaStream_t stream);
GGML_BACKEND_API void ggml_cuda_volta_nvfp4_gemm(const void * a, const void * b, const float * row_scale, const float * weight_scale,
                               float * dst, float * partial, int m, int n, int k, int splits, cudaStream_t stream);
bool ggml_cuda_volta_fp4_fuse_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * add);
void ggml_cuda_mul_mat_volta_nvfp4(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const void * weights);
void ggml_cuda_mul_mat_id_volta_nvfp4(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const void * weights);

#ifdef GGML_CUDA_VOLTA_FP4
enum class volta_fp4_mode { automatic, direct, pack, cache, r2p };
volta_fp4_mode ggml_cuda_volta_fp4_mode();
bool ggml_cuda_volta_nvfp4_opt_in();
void ggml_cuda_volta_fp4_gemv(const void * w, const void * y, float * dst, int n, int k, ggml_cuda_mm_fusion_args_device f,
                               bool native_x, bool native_gate, cudaStream_t stream);
bool ggml_cuda_volta_fp4_convert(void * data, int n, int k, bool reverse, cudaStream_t stream);
const void * ggml_cuda_volta_fp4_cached(const ggml_tensor * w, bool warp);
inline int volta_fp4_stride(int n) { return (n + 127)/128*128; }
void ggml_cuda_volta_fp4_prepare(const void * raw, void * dst, int n, int k, int stride, bool warp, cudaStream_t stream);
#endif
