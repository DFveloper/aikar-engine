#include "ggml-cuda/common.cuh"
#include "ggml-cuda/volta-q4-g16.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>

static bool test_mma_enabled(bool routed) {
    const char * activation = std::getenv("GGML_CUDA_Q4_EXPERT_MMA");
    if (routed && activation && (std::strcmp(activation, "g16") == 0 ||
            std::strcmp(activation, "a8") == 0 || std::strcmp(activation, "fp16") == 0)) {
        return true;
    }
    const char * env = std::getenv("GGML_CUDA_Q4_G16_MMA");
    return env && (std::strcmp(env, "1") == 0 || std::strcmp(env, "all") == 0 ||
        std::strcmp(env, routed ? "expert" : "dense") == 0);
}

static void test(int device, int m, int n, int k, bool padded, bool benchmark, bool wide_case = false) {
    auto backend = ggml_backend_cuda_init(device);
    auto * ctx = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
    const int kb = k / 32;
    const int ws = kb + int(padded);
    const int as = k + 4 * int(padded);
    auto * wbase = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, ws * 32, n + int(padded));
    auto * abase = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, as, m + int(padded));
    auto * w = padded ? ggml_view_2d(ctx, wbase, k, n, wbase->nb[1], sizeof(block_q4_0)) : wbase;
    auto * a = padded ? ggml_view_2d(ctx, abase, k, m, abase->nb[1], sizeof(float)) : abase;
    auto * dst = ggml_mul_mat(ctx, w, a);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    ggml_tensor * second = padded ? ggml_mul_mat(ctx, w, a) : nullptr;
    if (second) {
        ggml_build_forward_expand(graph, second);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0, 0.5f);
    std::vector<block_q4_0> weights(size_t(ws) * (n + int(padded)));
    for (auto & block : weights) {
        block.d = __float2half(dist(rng));
        for (auto & q : block.qs) {
            q = uint8_t(rng());
        }
    }
    std::vector<float> input(size_t(as) * (m + int(padded)));
    for (auto & x : input) {
        x = dist(rng);
    }
    const bool enabled = std::getenv("GGML_CUDA_Q4_G16") && std::atoi(std::getenv("GGML_CUDA_Q4_G16"));
    const bool mma = test_mma_enabled(false) && m >= 16;
    if (padded && enabled && (!mma || wide_case)) {
        auto * edge = input.data() + 1;
        std::fill(edge, edge + 32, 0.0f);
        if (k >= 64) {
            edge[32] = 8.0f;
            edge[33] = -8.0f;
            edge[34] = 0.5f;
            edge[35] = std::nextafter(0.5f, 0.0f);
            edge[48] = -8.0f;
            edge[49] = 1.5f;
            edge[50] = -1.5f;
        }
        if (k >= 96) {
            edge[64] = 1.0e20f;
            edge[80] = -1.0e20f;
            edge[81] = 1.0e-30f;
        }
    }
    ggml_backend_tensor_set(wbase, weights.data(), 0, weights.size() * sizeof(block_q4_0));
    ggml_backend_tensor_set(abase, input.data(), 0, input.size() * sizeof(float));

    for (int run = 0; run < 5; ++run) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    }
    if (second) {
        // Replay with the same pointers and different activation data.
        for (float & x : input) {
            x *= 0.5f;
        }
        ggml_backend_tensor_set(abase, input.data(), 0, input.size() * sizeof(float));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    }
    std::vector<float> got(size_t(m) * n);
    ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
    if (second) {
        std::vector<float> reused(got.size());
        ggml_backend_tensor_get(second, reused.data(), 0, reused.size() * sizeof(float));
        GGML_ASSERT(reused == got);
    }
    std::vector<float> quantized(size_t(m) * k);
    for (int t = 0; t < m; ++t) {
        const float * row = input.data() + size_t(t) * as + int(padded);
        for (int i = 0; i < k; i += 16) {
            float vmax = 0.0f;
            for (int j = 0; j < 16; ++j) {
                if (std::fabs(row[i + j]) > std::fabs(vmax)) {
                    vmax = row[i + j];
                }
            }
            const float d = vmax / -8.0f;
            const float inv = std::fabs(d) >= 0x1p-25f ? 1.0f / d : 0.0f;
            const float stored = __half2float(__float2half(std::clamp(d, -65504.0f, 65504.0f)));
            for (int j = 0; j < 16; ++j) {
                const volatile float product = row[i + j] * inv;
                const int q = std::clamp(int(product + 8.5f), 0, 15) - 8;
                quantized[size_t(t) * k + i + j] = stored * q;
            }
        }
    }

    double err_quant = 0, err_raw = 0, err_exact = 0, norm_quant = 0, norm_raw = 0, norm_exact = 0;
    for (int t = 0; t < m; ++t) {
        for (int r = 0; r < n; ++r) {
            double ref_quant = 0, ref_raw = 0, ref_exact = 0;
            for (int b = 0; b < kb; ++b) {
                const auto & block = weights[size_t(r) * ws + b + int(padded)];
                const float d = __half2float(block.d);
                for (int j = 0; j < 32; ++j) {
                    const float value = d * (int((block.qs[j % 16] >> (4 * (j / 16))) & 15) - 8);
                    const int i = b * 32 + j;
                    const float activation = quantized[size_t(t) * k + i];
                    ref_quant += mma && !wide_case ? double(__half2float(__float2half(value))) * __half2float(__float2half(activation)) :
                        double(value) * activation;
                    ref_exact += double(value) * activation;
                    ref_raw += double(value) * input[size_t(t) * as + i + int(padded)];
                }
            }
            const double result = got[size_t(t) * n + r];
            err_quant += (result - ref_quant) * (result - ref_quant);
            err_raw += (result - ref_raw) * (result - ref_raw);
            norm_quant += ref_quant * ref_quant;
            norm_raw += ref_raw * ref_raw;
            err_exact += (result - ref_exact) * (result - ref_exact);
            norm_exact += ref_exact * ref_exact;
        }
    }
    const double quant_l2 = std::sqrt(err_quant / std::max(1e-30, norm_quant));
    const double raw_l2 = std::sqrt(err_raw / std::max(1e-30, norm_raw));
    std::printf("M=%d N=%d K=%d padded=%d relL2(operands)=%.8g relL2(A4 exact)=%.8g relL2(F32)=%.8g\n", m, n, k, padded, quant_l2, std::sqrt(err_exact / std::max(1e-30, norm_exact)), raw_l2);
    GGML_ASSERT(enabled && (m == 1 || m == 8 || mma) ? quant_l2 < (mma ? 1e-5 : 2e-6) : raw_l2 < 0.03);

    if (benchmark) {
        auto stream = static_cast<ggml_backend_cuda_context *>(backend->context)->stream();
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        std::vector<float> timings;
        for (int trial = 0; trial < 11; ++trial) {
            CUDA_CHECK(cudaEventRecord(start, stream));
            for (int rep = 0; rep < 200; ++rep) {
                GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
            }
            CUDA_CHECK(cudaEventRecord(stop, stream));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            timings.push_back(ms * 5.0f);
        }
        std::sort(timings.begin(), timings.end());
        std::printf("graph E2E us median=%.3f range=[%.3f, %.3f]\n", timings[5], timings.front(), timings.back());
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void test_routed(int device, int tokens, int channels, bool wide = false, bool random = false, bool scaled = false) {
    constexpr int experts = 4, slots = 4, n = 7, k = 96;
    auto backend = ggml_backend_cuda_init(device);
    auto * ctx = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, k, n, experts);
    auto * a_base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k + 4, channels, tokens);
    auto * a = ggml_view_3d(ctx, a_base, k, channels, tokens, a_base->nb[1], a_base->nb[2], sizeof(float));
    auto * id_base = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, slots + 2, tokens);
    auto * ids = ggml_view_2d(ctx, id_base, slots, tokens, id_base->nb[1], sizeof(int32_t));
    auto * scale = scaled ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, experts) : nullptr;
    auto * out = ggml_mul_mat_id_ext(ctx, w, a, ids, scale, nullptr);
    auto * second = ggml_mul_mat_id_ext(ctx, w, a, ids, scale, nullptr);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_build_forward_expand(graph, second);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);

    std::vector<block_q4_0> weights(experts * n * (k / 32));
    for (int i = 0; i < int(weights.size()); ++i) {
        weights[i].d = __float2half(random ? 0.003f*int(i%11 + 1) : wide ? 10000.0f : i % 2 ? -0.5f : 0.25f);
        for (int j = 0; j < 16; ++j) {
            weights[i].qs[j] = uint8_t(i * 17 + j * 29);
        }
    }
    std::vector<float> input((k + 4) * channels * tokens);
    for (int r = 0; r < channels * tokens; ++r) {
        for (int j = 0; j < k; ++j) {
            input[r * (k + 4) + 1 + j] = random ? std::sin(float(r*k + j))*0.37f :
                float((j + r) % 16 - 8) * (j % 32 < 16 ? 1.0f : 0.5f);
        }
    }
    std::vector<float> reference_input = input;
    const char * activation_mode = std::getenv("GGML_CUDA_Q4_EXPERT_MMA");
    const bool a8 = activation_mode && std::strcmp(activation_mode, "a8") == 0 && tokens > 8;
    const bool fp16 = activation_mode && std::strcmp(activation_mode, "fp16") == 0 && tokens > 8;
    if (fp16) {
        for (float & value : reference_input) {
            value = __half2float(__float2half(value));
        }
    }
    if (a8) {
        for (int row = 0; row < channels*tokens; ++row) {
            for (int block = 0; block < k; block += 32) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(input[row*(k + 4) + 1 + block + j]));
                }
                const float d = amax/127.0f;
                const float stored = __half2float(__float2half(d));
                for (int j = 0; j < 32; ++j) {
                    const int index = row*(k + 4) + 1 + block + j;
                    const int code = amax == 0 ? 0 : int(std::round(input[index]/d));
                    const float value = stored*code;
                    reference_input[index] = wide ? value : __half2float(__float2half(value));
                }
            }
        }
    }
    double error = 0.0, norm = 0.0;
    std::vector<int32_t> routing((slots + 2) * tokens);
    ggml_backend_tensor_set(w, weights.data(), 0, weights.size() * sizeof(block_q4_0));
    ggml_backend_tensor_set(a_base, input.data(), 0, input.size() * sizeof(float));
    std::vector<float> got(tokens * slots * n), paired(got.size());
    for (int step = 0; step < 5; ++step) {
        float scales[experts];
        for (int e = 0; e < experts; ++e) {
            scales[e] = float((e + step)%5 - 2)*0.5f;
        }
        if (scale) {
            ggml_backend_tensor_set(scale, scales, 0, sizeof(scales));
        }
        for (int t = 0; t < tokens; ++t) {
            for (int s = 0; s < slots; ++s) {
                routing[t * (slots + 2) + s + 1] = (t + s + step) % (experts + 1) - 1;
            }
        }
        ggml_backend_tensor_set(id_base, routing.data(), 0, routing.size() * sizeof(int32_t));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        ggml_backend_tensor_get(second, paired.data(), 0, paired.size() * sizeof(float));
        GGML_ASSERT(got == paired);
        for (int t = 0; t < tokens; ++t) {
            for (int s = 0; s < slots; ++s) {
                const int e = routing[t * (slots + 2) + s + 1];
                for (int r = 0; r < n; ++r) {
                    double expected = 0;
                    if (e >= 0) {
                        for (int j = 0; j < k; ++j) {
                            const auto & b = weights[(e * n + r) * (k / 32) + j / 32];
                            const int code = ((b.qs[j % 16] >> (4 * (j % 32 / 16))) & 15) - 8;
                            float weight = __half2float(b.d)*code;
                            if ((a8 || fp16) && !wide) {
                                weight = __half2float(__float2half(weight));
                            }
                            expected += double(weight)*reference_input[(t * channels + s % channels) * (k + 4) + 1 + j];
                        }
                    }
                    if (scaled && e >= 0) {
                        expected *= scales[e];
                    }
                    const double delta = double(got[(t * slots + s) * n + r]) - expected;
                    error += delta*delta;
                    norm += double(expected)*expected;
                    if (!a8 && !random) {
                        GGML_ASSERT(delta == 0);
                    }
                }
            }
        }
    }
    GGML_ASSERT(std::sqrt(error/std::max(norm, 1e-30)) < 1e-5);
    std::printf("routed M=%d channels=%d CPU relative L2=%g\n", tokens, channels, std::sqrt(error/std::max(norm, 1e-30)));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void test_selective_policy() {
    const char * mode = std::getenv("GGML_CUDA_Q4_G16_MMA");
    if (!mode || std::strcmp(mode, "selective") != 0) {
        return;
    }
    auto * ctx = ggml_init({ggml_tensor_overhead()*256, nullptr, true});
    for (int k : { 2816, 704 }) {
        const int n = k == 2816 ? 1408 : 2816;
        for (int experts : { 8, 128 }) {
            for (int tokens : { 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024 }) {
                auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, k, n, experts);
                auto * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, tokens);
                auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, tokens);
                auto * out = ggml_mul_mat_id(ctx, w, a, ids);
                const bool expected = tokens == 1 || (experts == 8 &&
                    (tokens == 128 || tokens == 256 || tokens == 512 || tokens == 1024));
                GGML_ASSERT(ggml_cuda_volta_q4_g16_supported(out, 700) == expected);
            }
        }
    }
    ggml_free(ctx);
}

int main(int argc, char **) {
    GGML_ASSERT(!ggml_cuda_volta_q4_g16_supported(nullptr, 700));
    ggml_tensor synthetic = {};
    synthetic.op = GGML_OP_MUL_MAT;
    GGML_ASSERT(!ggml_cuda_volta_q4_g16_supported(&synthetic, 700));
    const bool benchmark = argc > 1;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        return 77;
    }
    for (int device = 0; device < count; ++device) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        int vmm = 0;
        CU_CHECK(cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));
        if (prop.major != 7 || prop.minor != 0 || !vmm) {
            continue;
        }
        if (benchmark) {
            test(device, 1, 8192, 4096, false, true);
            test(device, 8, 8192, 4096, false, true);
        } else {
            test(device, 1, 3, 32, true, false);
            test(device, 8, 5, 96, true, false);
            test(device, 8, 13, 544, true, false);
            test(device, 2, 17, 160, false, false);
            test(device, 4, 17, 160, false, false);
            if (test_mma_enabled(false)) {
                test(device, 63, 65, 96, true, false);
                test(device, 129, 67, 544, true, false);
                test(device, 32, 7, 96, true, false, true);
            }
            if (test_mma_enabled(true)) {
                test_routed(device, 9, 1, true);
                test_routed(device, 16, 1);
                test_routed(device, 65, 4);
                test_routed(device, 129, 1);
                test_routed(device, 1024, 4);
                const char * activation = std::getenv("GGML_CUDA_Q4_EXPERT_MMA");
                if (activation && (std::strcmp(activation, "a8") == 0 || std::strcmp(activation, "fp16") == 0)) {
                    test_routed(device, 31, 4, false, true);
                }
                if (activation && (std::strcmp(activation, "g16") == 0 || std::strcmp(activation, "a8") == 0 || std::strcmp(activation, "fp16") == 0)) {
                    test_routed(device, 31, 4, false, false, true);
                }
            }
            const char * moe = std::getenv("GGML_CUDA_Q4_G16_MOE");
            if (moe && std::atoi(moe) == 1) {
                test_routed(device, 1, 1);
                const char * mode = std::getenv("GGML_CUDA_Q4_G16_MMA");
                if (!mode || std::strcmp(mode, "selective") != 0) {
                    test_routed(device, 8, 4);
                }
            }
        }
        test_selective_policy();
        return 0;
    }
    return 77;
}
