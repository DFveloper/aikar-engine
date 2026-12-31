#include <cuda_runtime.h>
#include <cstdint>
#include "../../ggml/src/ggml-cuda/bada.cu"

extern "C" int bada_replay(float * weights, const float * gradients, uint8_t * momentum, uint8_t * statistic, int64_t n, int steps, int64_t start, float lr, float wd, float beta1, float beta2, float eps, uint32_t stream_id, float * elapsed_ms, size_t * memory) {
    float * w = nullptr, * g = nullptr;
    uint8_t * m = nullptr, * v = nullptr;
    cudaEvent_t a = nullptr, b = nullptr;
    size_t mb = (n + 31) / 32 * 18, vb = (n + 7) / 8 * 2;
    int rc = 0;
#define TRY(x) if ((rc = int(x)) != 0) goto done
    TRY(cudaMalloc(&w, n * 4));
    TRY(cudaMalloc(&g, n * 4));
    TRY(cudaMalloc(&m, mb));
    TRY(cudaMalloc(&v, vb));
    TRY(cudaMemcpy(w, weights, n * 4, cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(m, momentum, mb, cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(v, statistic, vb, cudaMemcpyHostToDevice));
    TRY(cudaEventCreate(&a));
    TRY(cudaEventCreate(&b));
    *elapsed_ms = 0;
    *memory = mb + vb;
    for (int t = 0; t < steps; ++t) {
        TRY(cudaMemcpy(g, gradients + int64_t(t) * n, n * 4, cudaMemcpyHostToDevice));
        TRY(cudaEventRecord(a));
        TRY(ggml_cuda_bada_step(w, g, m, v, n, start + t, lr, wd, beta1, beta2, eps, 0, stream_id, nullptr));
        TRY(cudaEventRecord(b));
        TRY(cudaEventSynchronize(b));
        float ms;
        TRY(cudaEventElapsedTime(&ms, a, b));
        *elapsed_ms += ms;
    }
    TRY(cudaMemcpy(weights, w, n * 4, cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(momentum, m, mb, cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(statistic, v, vb, cudaMemcpyDeviceToHost));
done:
    if (a) cudaEventDestroy(a);
    if (b) cudaEventDestroy(b);
    cudaFree(w); cudaFree(g); cudaFree(m); cudaFree(v);
    return rc;
}

static __global__ void bada_initialize(float * w, float * g, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        w[i] = .1f;
        g[i] = .003f * sinf(float(i) * .013f);
    }
}

extern "C" int bada_benchmark(int64_t n, int rounds, float * ms, size_t * requested_state, size_t * device_state_delta) {
    float * w = nullptr, * g = nullptr;
    uint8_t * m = nullptr, * v = nullptr;
    cudaEvent_t a = nullptr, b = nullptr;
    size_t mb = (n + 31) / 32 * 18, vb = (n + 7) / 8 * 2, before = 0, after = 0, total = 0;
    int rc = 0;
    TRY(cudaMalloc(&w, n * 4));
    TRY(cudaMalloc(&g, n * 4));
    TRY(cudaDeviceSynchronize());
    TRY(cudaMemGetInfo(&before, &total));
    TRY(cudaMalloc(&m, mb));
    TRY(cudaMalloc(&v, vb));
    TRY(cudaDeviceSynchronize());
    TRY(cudaMemGetInfo(&after, &total));
    *requested_state = mb + vb;
    *device_state_delta = before - after;
    TRY(cudaMemset(m, 0, mb));
    TRY(cudaMemset(v, 0, vb));
    bada_initialize<<<unsigned((n + 255) / 256), 256>>>(w, g, n);
    for (int t = 1; t <= 4; ++t) {
        TRY(ggml_cuda_bada_step(w, g, m, v, n, t, .001f, .01f, .9f, .999f, 1e-8f, 0, 0, nullptr));
    }
    TRY(cudaEventCreate(&a));
    TRY(cudaEventCreate(&b));
    TRY(cudaEventRecord(a));
    for (int t = 5; t < rounds + 5; ++t) {
        TRY(ggml_cuda_bada_step(w, g, m, v, n, t, .001f, .01f, .9f, .999f, 1e-8f, 0, 0, nullptr));
    }
    TRY(cudaEventRecord(b));
    TRY(cudaEventSynchronize(b));
    TRY(cudaEventElapsedTime(ms, a, b));
done:
    if (a) cudaEventDestroy(a);
    if (b) cudaEventDestroy(b);
    cudaFree(w); cudaFree(g); cudaFree(m); cudaFree(v);
    return rc;
}
