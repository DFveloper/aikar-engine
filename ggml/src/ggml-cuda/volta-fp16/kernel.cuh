#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Workspace size in FP32 elements.
size_t ggml_cuda_volta_fp16_workspace(int rows);
bool ggml_cuda_volta_fp16(const half * x, const half * w, float * dst, int rows, cudaStream_t stream, float * tmp);
void ggml_cuda_volta_q4_fp16(const half * x, const void * weights, float * dst, int rows, cudaStream_t stream);
void ggml_cuda_volta_convert_q4(void * raw, void * packed, int n, int k, bool reverse, cudaStream_t stream);
int ggml_cuda_volta_q4_parts(int m, int n, int k);
// For m >= 128 and n divisible by 64, pad x to a multiple of 128 rows for both Q4 kernels.
void ggml_cuda_volta_packed_q4(const half * x, const void * weights, float * dst, int m, int n, int k, float * tmp, cudaStream_t stream);
void ggml_cuda_volta_q4_geglu(const half * x, const void * gate, const void * up, float * dst, int m, int n, int k, cudaStream_t stream, bool paired = false);
void ggml_cuda_volta_q4_dense_ffn(const half * x, const void * gate, const void * up, const void * down,
        half * hidden, float * dst, int m, int n, int k, int output, cudaStream_t stream);

bool ggml_cuda_volta_q4_experts_enabled();
struct ggml_cuda_mm_id_tile_spec;
void ggml_cuda_volta_q4_experts(const float * x, const void * w, float * dst, half * compact,
        const int * src, const int * out, const ggml_cuda_mm_id_tile_spec * tiles, int count, int rows, bool gate, cudaStream_t stream, const float * scales = nullptr, bool tiled = false);

void ggml_cuda_volta_q4_ffn(const float * x, const void * gate, const void * down, const float * scales,
        float * dst, half * input, half * hidden, const int * src, const int * out,
        const ggml_cuda_mm_id_tile_spec * tiles, int count, int tokens, cudaStream_t stream, bool tiled = false,
        ggml_cuda_mm_id_tile_spec * ordered = nullptr, bool tall = false);
bool ggml_cuda_volta_q4_lora_single(const void * w, const float2 * x, const float2 * a, const float * mod,
        const float2 * b, float alpha, float * dst, int n, int k, half * packed, float * rank, int sms, cudaStream_t stream);
void ggml_cuda_volta_q4_lora(const void * w, const half * x, float * dst, int n, int k,
                              const float2 * adapter, const float2 * rank, float alpha, cudaStream_t stream);
void ggml_cuda_volta_q4_qkv(const float * x, half * tmp, const void * q, const void * k, const void * v,
                             float * qo, float * ko, float * vo, cudaStream_t stream);
void ggml_cuda_volta_q4_vec(const void * w, const float * x, half * tmp, float * dst, int n, int k,
        const int * ids, const void * mate, bool upper, bool fuse, cudaStream_t stream);
void ggml_cuda_volta_q4_down_vec(const void * w, const float * x, half * tmp, float * dst,
        const int * ids, const float * scales, cudaStream_t stream);
void ggml_cuda_volta_q4_ffn_vec(const float * x, const void * gate, const void * down, const float * scales,
        float * dst, half * input, half * hidden, const int * ids, cudaStream_t stream);
