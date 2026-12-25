#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "common-float.cuh"

void ggml_cuda_acc_qlion_qat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_acc_qlion_qat_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_opt_step_qlion_qat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_opt_step_qlion_qat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_opt_step_qlion_qat_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_opt_step_qlion_qat_sparse_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_opt_step_qlion_qat_tied(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_qlion_qat_stats(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
