#pragma once

#include "common.cuh"

void ggml_cuda_q4_0_to_fp64(const void * source, double * target, int64_t count, cudaStream_t stream);
