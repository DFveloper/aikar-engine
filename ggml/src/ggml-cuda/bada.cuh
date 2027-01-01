#pragma once

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#define GGML_CUDA_BADA

#include "../ggml-opt-bada.h"
#include <cuda_runtime.h>

extern "C" int ggml_cuda_bada_step(float *, const float *, uint8_t *, uint8_t *, int64_t, int64_t, float, float, float, float, float, float, uint32_t, cudaStream_t);
bool ggml_backend_cuda_bada_step(ggml_backend_t, ggml_tensor *, const ggml_tensor *, ggml_tensor *, ggml_tensor *, int64_t, const ggml_opt_optimizer_params *);

void ggml_cuda_bada_step_graph(float *, const void *, uint8_t *, uint8_t *, int64_t, const float *, cudaStream_t, ggml_type = GGML_TYPE_F32, void * = nullptr, ggml_type = GGML_TYPE_F32, const float * = nullptr);

#endif
