#pragma once
#include <cuda_runtime.h>

bool volta_fp8_gemm(cudaStream_t stream, bool a8, int m, int n, int k, const void * x, const void * w,
                     float * out, const float * ws, const float * xs, bool channels, const unsigned * has_nan, bool mxfp8 = false);

struct volta_mxfp8_ffn_args {
    const void * gate;
    const void * up;
    const void * down;
    const float * x;
    const int * ids;
    float * out;
    int k, hidden, n, experts, used, tokens, input_slots;
    int64_t gate_stride, up_stride, down_stride, ids_stride;
    float beta, limit;
    bool merged;
};

size_t volta_mxfp8_ffn_workspace(const volta_mxfp8_ffn_args & args);
bool volta_mxfp8_ffn(cudaStream_t stream, const volta_mxfp8_ffn_args & args, void * workspace, int nsm);
