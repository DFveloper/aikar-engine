#include "common-context.cuh"

void ggml_cuda_out_prod(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float beta = 0.0f);

// Scattered outer-product for MUL_MAT_ID backward (gradient w.r.t. expert weight matrices).
// src0: activations [cols, n_expert_used, n_tokens]  F32
// src1: grad_output [rows, n_expert_used, n_tokens]  F32
// src2: expert ids  [n_expert_used, n_tokens]        I32 (may be CPU-resident)
// dst:  grad_weight [cols, rows, n_expert, 1]         F32
void ggml_cuda_out_prod_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_mul_mat_id_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_acc_qlion_qat_experts(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Optional CPU outer-product acceleration; host quantization stays on the CPU.
bool ggml_cuda_out_prod_host(ggml_tensor * dst, bool accumulate);
void ggml_cuda_out_prod_host_device(int device, bool active);
