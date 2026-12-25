#include "common-context.cuh"

#define CUDA_CONCAT_BLOCK_SIZE 256

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_scale_concat(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, ggml_tensor * dst);
