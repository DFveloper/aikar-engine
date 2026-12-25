#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "common-float.cuh"

void ggml_cuda_distillation(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_top_k_stats(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_mul_mat_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
