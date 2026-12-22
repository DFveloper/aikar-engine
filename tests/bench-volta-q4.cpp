#include "ggml-alloc.h"
#include "ggml-cuda.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

static void check(ggml_backend_t backend, cublasHandle_t handle, int rows, int n = 4096, int k = 4096) {
    auto ctx = ggml_init({ 2 << 20, nullptr, true });
    const bool expanded = std::getenv("BENCH_EXPANDED_FP16") != nullptr;
    auto weights = ggml_init({ 2 << 20, nullptr, true });
    auto w = ggml_new_tensor_2d(weights, expanded ? GGML_TYPE_F16 : GGML_TYPE_Q4_0, k, n);
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
    auto ref = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
    auto y = ggml_mul_mat(ctx, w, x);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto unpack = !expanded && n == 37 ? ggml_cast(ctx, w, GGML_TYPE_F32) : nullptr;
    auto ids = unpack && std::getenv("GGML_CUDA_VOLTA_Q4_GET_ROWS") && std::atoi(std::getenv("GGML_CUDA_VOLTA_Q4_GET_ROWS")) ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4) : nullptr;
    auto gathered = ids ? ggml_get_rows(ctx, w, ids) : nullptr;
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    auto weight_buffer = ggml_backend_alloc_ctx_tensors(weights, backend);
    GGML_ASSERT(weight_buffer);
    ggml_backend_buffer_set_usage(weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::mt19937 rng(19);
    std::vector<float> values(n * k);
    for (auto & v : values) {
        v = (int(rng() % 2049) - 1024) / 1024.f;
    }
    std::vector<uint8_t> packed(ggml_row_size(GGML_TYPE_Q4_0, k) * n);
    ggml_quantize_chunk(GGML_TYPE_Q4_0, values.data(), packed.data(), 0, n, k, nullptr);
    std::vector<ggml_fp16_t> data(n * k);
    ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(packed.data(), values.data(), values.size());
    ggml_fp32_to_fp16_row(values.data(), data.data(), values.size());
    void * weight;
    GGML_ASSERT(cudaMalloc(&weight, data.size()*2) == cudaSuccess);
    GGML_ASSERT(cudaMemcpy(weight, data.data(), data.size()*2, cudaMemcpyHostToDevice) == cudaSuccess);
    if (expanded) {
        ggml_backend_tensor_set(w, data.data(), 0, ggml_nbytes(w));
    } else {
        ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    }
    if (n == 4096 && k == 4096 && !expanded) {
        GGML_ASSERT(ggml_backend_buffer_get_alloc_size(weight_buffer, w) == packed.size());
    }
    if (gathered) {
        const int32_t tokens[] = { n - 1, 0, 7, 7 };
        ggml_backend_tensor_set(ids, tokens, 0, sizeof(tokens));
        auto lookup = ggml_new_graph(ctx);
        ggml_build_forward_expand(lookup, gathered);
        std::vector<uint8_t> before(packed.size()), after(packed.size());
        GGML_ASSERT(cudaMemcpy(before.data(), w->data, before.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        GGML_ASSERT(ggml_backend_graph_compute(backend, lookup) == GGML_STATUS_SUCCESS);
        std::vector<float> result(ggml_nelements(gathered));
        ggml_backend_tensor_get(gathered, result.data(), 0, ggml_nbytes(gathered));
        for (int i = 0; i < ids->ne[0]; ++i) {
            GGML_ASSERT(!std::memcmp(result.data() + i*k, values.data() + tokens[i]*k, k*sizeof(float)));
        }
        GGML_ASSERT(cudaMemcpy(after.data(), w->data, after.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        GGML_ASSERT(before == after);
    }
    values.resize(rows * k);
    data.resize(rows * k);
    std::vector<float> actual(ggml_nelements(y)), expected(actual.size());
    for (auto & v : values) {
        v = (int(rng() % 2049) - 1024) / 1024.f;
    }
    ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
    double samples[8];
    for (double & us : samples) {
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 30; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        }
        us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 30;
    }
    std::sort(samples + 1, samples + 8);
    ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
    if (!expanded && (rows == 128 || n == 37)) {
        std::vector<uint8_t> raw(packed.size());
        ggml_backend_tensor_get(w, raw.data(), 0, raw.size());
        GGML_ASSERT(raw == packed);
        ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
        // A partial update must invalidate the packed weights and any captured graph.
        std::vector<uint8_t> zeros(w->nb[1]);
        ggml_backend_tensor_set(w, zeros.data(), 0, zeros.size());
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, expected.data(), 0, ggml_nbytes(y));
        for (int i = 0; i < rows; ++i) {
            GGML_ASSERT(expected[i * n] == 0.f);
        }
        ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, expected.data(), 0, ggml_nbytes(y));
        GGML_ASSERT(expected == actual);
    }
    if (unpack) {
        auto fallback = ggml_new_graph(ctx);
        ggml_build_forward_expand(fallback, unpack);
        GGML_ASSERT(ggml_backend_graph_compute(backend, fallback) == GGML_STATUS_SUCCESS);
        std::vector<float> restored(n*k), cpu(n*k);
        ggml_backend_tensor_get(unpack, restored.data(), 0, ggml_nbytes(unpack));
        ggml_get_type_traits(w->type)->to_float(packed.data(), cpu.data(), cpu.size());
        GGML_ASSERT(restored == cpu);
    }
    ggml_fp32_to_fp16_row(values.data(), data.data(), data.size());
    ggml_backend_tensor_set(x, data.data(), 0, data.size() * sizeof(ggml_fp16_t));
    const float alpha = 1, beta = 0;
    GGML_ASSERT(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k,
                &alpha, weight, CUDA_R_16F, k, x->data, CUDA_R_16F, k,
                &beta, ref->data, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS);
    GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
    ggml_backend_tensor_get(ref, expected.data(), 0, ggml_nbytes(ref));
    double err = 0, norm = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double d = double(actual[i]) - expected[i];
        err += d * d;
        norm += double(expected[i]) * expected[i];
    }
    printf("M=%d N=%d K=%d us=%.2f L2=%.7g\n", rows, n, k, samples[4], std::sqrt(err / norm));
    const char * mode = std::getenv("GGML_CUDA_VOLTA_Q4_PACKED");
    bool mma = rows >= 128 || (rows > 1 && !expanded && mode && !std::strcmp(mode, "1"));
    GGML_ASSERT(norm > 0 && err <= (mma ? 1e-8 : 1e-4) * norm);
    GGML_ASSERT(cudaFree(weight) == cudaSuccess);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_buffer_free(weight_buffer);
    ggml_free(weights);
}

static void check_geglu(ggml_backend_t backend, int rows) {
    constexpr int n = 2112, k = 2816;
    auto ctx = ggml_init({ 2 << 20, nullptr, true });
    auto weights = ggml_init({ 2 << 20, nullptr, true });
    auto wg = ggml_new_tensor_2d(weights, GGML_TYPE_Q4_0, k, n);
    auto wu = ggml_new_tensor_2d(weights, GGML_TYPE_Q4_0, k, n);
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
    auto gate = ggml_mul_mat(ctx, wg, x);
    auto up = ggml_mul_mat(ctx, wu, x);
    auto y = ggml_geglu_split(ctx, gate, up);
    auto separate = ggml_new_graph(ctx);
    ggml_build_forward_expand(separate, gate);
    ggml_build_forward_expand(separate, up);
    auto fused = ggml_new_graph(ctx);
    ggml_build_forward_expand(fused, y);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    auto wb = ggml_backend_alloc_ctx_tensors(weights, backend);
    GGML_ASSERT(buffer && wb);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(39);
    std::vector<float> values(n*k);
    std::vector<uint8_t> packed(ggml_nbytes(wg));
    for (auto w : { wg, wu }) {
        for (auto & v : values) {
            v = (int(rng()%2049) - 1024)/32768.f;
        }
        ggml_quantize_chunk(GGML_TYPE_Q4_0, values.data(), packed.data(), 0, n, k, nullptr);
        ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    }
    for (auto & v : values) {
        v = (int(rng()%2049) - 1024)/1024.f;
    }
    ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
    std::vector<float> g(rows*n), u(rows*n), result(rows*n);
    GGML_ASSERT(ggml_backend_graph_compute(backend, separate) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(gate, g.data(), 0, ggml_nbytes(gate));
    ggml_backend_tensor_get(up, u.data(), 0, ggml_nbytes(up));
    GGML_ASSERT(ggml_backend_graph_compute(backend, fused) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
    double err = 0, norm = 0;
    for (size_t i = 0; i < result.size(); ++i) {
        const double ref = 0.5*g[i]*(1 + std::tanh(0.79788456*g[i]*(1 + 0.044715*g[i]*g[i])))*u[i];
        err += (ref - result[i])*(ref - result[i]);
        norm += ref*ref;
    }
    GGML_ASSERT(norm > 0 && err <= 1e-8*norm);
    ggml_backend_buffer_free(buffer);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx);
    ggml_free(weights);
}

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 7 || prop.minor != 0 || prop.multiProcessorCount != 80) {
        return 77;
    }
    auto backend = ggml_backend_cuda_init(0);
    cublasHandle_t handle;
    GGML_ASSERT(backend && cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    for (int rows : { 1, 8, 16, 32, 64, 128, 512, 1024, 2048, 4096 }) {
        check(backend, handle, rows);
    }
    check(backend, handle, 1, 37, 96);
    check(backend, handle, 7, 37, 96);
    check(backend, handle, 19, 37, 544);
    check(backend, handle, 65, 768, 256);
    check(backend, handle, 128, 256, 768);
    const auto mode = std::getenv("GGML_CUDA_VOLTA_Q4_PACKED");
    if (mode && std::atoi(mode)) {
        check_geglu(backend, 128);
        check_geglu(backend, 512);
        check(backend, handle, 512, 2048, 2816);
    }
    GGML_ASSERT(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    ggml_backend_free(backend);
}
