#pragma once
#include <cuda_runtime.h>

bool volta_fp8_gemm(cudaStream_t stream, bool a8, int m, int n, int k, const void * x, const void * w,
                     float * out, const float * ws, const float * xs, bool channels, const unsigned * has_nan);
