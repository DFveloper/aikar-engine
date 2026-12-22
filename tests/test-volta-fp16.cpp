#include "ggml-alloc.h"
#include "ggml-cuda.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static void check(ggml_backend_t backend, cublasHandle_t handle, int rows, int padding, bool convert) {
    constexpr int dim = 4096;
    auto ctx = ggml_init({ 2 << 20, nullptr, true });
    auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, dim + padding, dim);
    auto x = ggml_new_tensor_2d(ctx, convert ? GGML_TYPE_F32 : GGML_TYPE_F16, dim, rows);
    auto ref = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, rows);
    auto weights = padding ? ggml_view_2d(ctx, w, dim, dim, w->nb[1], 0) : w;
    auto y = ggml_mul_mat(ctx, weights, x);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);

    std::mt19937 rng(19);
    std::vector<ggml_fp16_t> data(ggml_nelements(w));
    for (auto & v : data) {
        v = ggml_fp32_to_fp16((int(rng() % 2049) - 1024) / 1024.f);
    }
    ggml_backend_tensor_set(w, data.data(), 0, ggml_nbytes(w));
    for (auto & v : data) {
        v = ggml_fp32_to_fp16((int(rng() % 2049) - 1024) / 1024.f);
    }
    std::vector<float> actual(ggml_nelements(y)), expected(actual.size());
    if (convert) {
        ggml_fp16_to_fp32_row(data.data(), actual.data(), actual.size());
        ggml_backend_tensor_set(x, actual.data(), 0, ggml_nbytes(x));
    } else {
        ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));

    // Reuse the activation allocation for the FP16 reference input.
    ggml_backend_tensor_set(x, data.data(), 0, actual.size() * sizeof(ggml_fp16_t));
    const float alpha = 1, beta = 0;
    GGML_ASSERT(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, dim, rows, dim,
                &alpha, w->data, CUDA_R_16F, dim + padding, x->data, CUDA_R_16F, dim,
                &beta, ref->data, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS);
    GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
    ggml_backend_tensor_get(ref, expected.data(), 0, ggml_nbytes(ref));
    double err = 0, norm = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double d = double(actual[i]) - expected[i];
        err += d * d;
        norm += double(expected[i]) * expected[i];
    }
    printf("rows=%d padding=%d convert=%d relative_L2=%.9g\n", rows, padding, convert, std::sqrt(err / norm));
    GGML_ASSERT(norm > 0 && err <= 1e-8 * norm);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

static void check_rank16(ggml_backend_t backend, int dim, bool down) {
    const int rows = down ? 16 : dim;
    const int k = down ? dim : 16;
    auto ctx = ggml_init({ 2 << 20, nullptr, true });
    auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
    auto x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
    auto base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, rows);
    auto graph = ggml_new_graph(ctx);
    auto mm = ggml_mul_mat(ctx, w, x);
    ggml_set_output(mm); // Keep the reference projection separate.
    auto project = [&](ggml_tensor * t) {
        return down ? ggml_mul(ctx, t, base) : ggml_add(ctx, base, ggml_scale(ctx, t, 1.75f));
    };
    auto ref = project(mm);
    auto y = project(ggml_mul_mat(ctx, w, x));
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, y);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    std::mt19937 rng(57);
    for (auto * input : { w, x, base }) {
        std::vector<float> data(ggml_nelements(input));
        for (auto & v : data) {
            v = (int(rng() % 2001) - 1000) / 1000.f;
        }
        ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
    }
    std::vector<float> expected(rows), actual(rows);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(ref, expected.data(), 0, ggml_nbytes(ref));
    ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
    GGML_ASSERT(std::memcmp(expected.data(), actual.data(), actual.size()*sizeof(float)) == 0);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

static void check_paired_ffn(ggml_backend_t backend, int rows) {
    constexpr int k = 2816, n = 128;
    auto ctx = ggml_init({2 << 20, nullptr, true});
    auto gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, n);
    auto up = ggml_dup_tensor(ctx, gate);
    ggml_set_name(gate, "blk.0.ffn_gate.weight");
    ggml_set_name(up, "blk.0.ffn_up.weight");
    auto g = ggml_dup_tensor(ctx, gate);
    auto u = ggml_dup_tensor(ctx, up);
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
    auto y = ggml_geglu_split(ctx, ggml_mul_mat(ctx, gate, x), ggml_mul_mat(ctx, up, x));
    auto ref = ggml_geglu_split(ctx, ggml_mul_mat(ctx, g, x), ggml_mul_mat(ctx, u, x));
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_build_forward_expand(graph, ref);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(17);
    std::vector<float> input(k*rows);
    for (auto & v : input) v = (int(rng()%61)-30)/32.f;
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    std::vector<uint8_t> a(ggml_nbytes(gate)), b(a.size()), data(a.size());
    for (auto * bytes : {&a, &b}) {
        for (size_t i = 0; i < bytes->size(); ++i) {
            (*bytes)[i] = i%18 == 1 ? 0x20 : rng()%256;
        }
    }
    for (auto * w : {up,u,gate,g}) {
        ggml_backend_tensor_set(w, w == up || w == u ? b.data() : a.data(), 0, a.size());
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> actual(n*rows), expected(n*rows);
    ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
    ggml_backend_tensor_get(ref, expected.data(), 0, ggml_nbytes(ref));
    GGML_ASSERT(std::memcmp(expected.data(), actual.data(), actual.size()*sizeof(float)) == 0);
    ggml_backend_tensor_get(up, data.data(), 0, data.size());
    GGML_ASSERT(data == b);
    ggml_backend_tensor_get(gate, data.data(), 0, data.size());
    GGML_ASSERT(data == a);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

static void check_attention(ggml_backend_t backend, int d, int group, bool indexed, bool packed) {
    constexpr int n = 1024;
    const int queries = indexed ? 284 : n;
    auto ctx = ggml_init({ 2 << 20, nullptr, true });
    auto q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, queries, 16);
    auto k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, n, 16/group);
    auto v = ggml_dup_tensor(ctx, k);
    auto m = ggml_new_tensor_2d(ctx, packed ? GGML_TYPE_I32 : GGML_TYPE_F16, packed ? n/32 : n, queries);
    auto r = indexed ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n) : nullptr;
    auto attention = [&]() {
        const float scale = 1.0f/sqrtf(float(d));
        return r ? ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, scale, 0, 0)
                 : ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0, 0);
    };
    auto y = attention();
    auto ref = attention();
    // A sink with zero softmax weight selects the generic kernel.
    auto sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    ggml_flash_attn_ext_set_sinks(ref, sinks);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_build_forward_expand(graph, ref);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    std::mt19937 rng(d);
    std::vector<float> data(ggml_nelements(q));
    for (auto & x : data) x = (int(rng()%1024) - 512)/512.f;
    ggml_backend_tensor_set(q, data.data(), 0, ggml_nbytes(q));
    std::vector<ggml_fp16_t> half_data(ggml_nelements(k));
    for (auto * t : { k, v }) {
        for (auto & x : half_data) x = ggml_fp32_to_fp16((int(rng()%1024) - 512)/512.f);
        ggml_backend_tensor_set(t, half_data.data(), 0, ggml_nbytes(t));
    }
    std::vector<float> disabled(16, -INFINITY);
    ggml_backend_tensor_set(sinks, disabled.data(), 0, ggml_nbytes(sinks));
    half_data.resize(queries*n);
    std::vector<uint32_t> bits(queries*n/32);
    for (int i = 0; i < queries; ++i) {
        for (int j = 0; j < n; ++j) {
            const bool hidden = j > i || (indexed && j < i - 128);
            if (hidden) {
                bits[(i*n + j)/32] |= 1u << (j%32);
            }
            const float bias = indexed && j%37 == 0 ? -0.25f : 0.0f;
            half_data[i*n + j] = ggml_fp32_to_fp16(hidden ? -INFINITY : bias);
        }
    }
    const void * mask = packed ? static_cast<const void *>(bits.data()) : half_data.data();
    ggml_backend_tensor_set(m, mask, 0, ggml_nbytes(m));
    if (r) {
        std::vector<int32_t> rows(n);
        for (int i = 0; i < n; ++i) rows[i] = n - 1 - i;
        ggml_backend_tensor_set(r, rows.data(), 0, ggml_nbytes(r));
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> expected(ggml_nelements(y));
    ggml_backend_tensor_get(y, data.data(), 0, ggml_nbytes(y));
    ggml_backend_tensor_get(ref, expected.data(), 0, ggml_nbytes(y));
    GGML_ASSERT(std::memcmp(expected.data(), data.data(), ggml_nbytes(y)) == 0);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 7 || prop.minor != 0 || prop.multiProcessorCount != 80) {
        return 77;
    }
    auto backend = ggml_backend_cuda_init(0);
    cublasHandle_t handle;
    GGML_ASSERT(backend && cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    for (int d : {256, 512}) {
        const int group = d == 256 ? 2 : 8;
        check_attention(backend, d, group, false, false);
        check_attention(backend, d, group, false, true);
        check_attention(backend, d, group, true, false);
    }
    for (int rows : { 1, 7, 128, 129, 255, 256, 257, 1607 }) check_paired_ffn(backend, rows);
    for (int rows : { 128, 2816, 4096, 8192 }) {
        check_rank16(backend, rows, true);
        check_rank16(backend, rows, false);
    }
    for (int rows : { 1, 2, 4, 8, 16, 32, 64, 128, 512, 1024, 2048, 4096, 129 }) {
        check(backend, handle, rows, 0, false);
    }
    check(backend, handle, 64, 0, true);
    check(backend, handle, 128, 8, false);
    check(backend, handle, 128, 0, true);
    GGML_ASSERT(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    ggml_backend_free(backend);
}
