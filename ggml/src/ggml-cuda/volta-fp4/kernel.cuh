#pragma once
#include <cuda_runtime.h>

enum class fp4_layout { warp8, padded, tail, general, mxfp4 };

cudaError_t volta_fp4_launch(fp4_layout    layout,
                             const void *  a,
                             const void *  b,
                             float *       dst,
                             const float * gain,
                             const float * weight,
                             int           m,
                             int           n,
                             int           k,
                             cudaStream_t  stream,
                             const float * residual = nullptr);
