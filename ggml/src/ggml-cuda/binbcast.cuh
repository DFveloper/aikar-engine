#include "common-context.cuh"

void ggml_cuda_op_repeat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_sub(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_mul(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_div(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_repeat_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_fused_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int n_fuse);
void ggml_cuda_op_fused_mul(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int n_fuse);

bool ggml_cuda_should_fuse_mul_repeat_back(const ggml_tensor * mul, const ggml_tensor * dst);
void ggml_cuda_op_mul_repeat_back(ggml_backend_cuda_context & ctx, const ggml_tensor * mul, ggml_tensor * dst);

void ggml_cuda_op_sigmoid_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
