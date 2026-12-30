#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-opt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(bool condition, const char * message) {
    if (!condition) {
        fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

static void run(ggml_backend_dev_t device, ggml_type type, int unit, bool benchmark) {
    auto * backend = ggml_backend_dev_init(device, nullptr);
    check(backend, "backend init");
    auto * ctx = ggml_init({32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    const int64_t n = benchmark ? 2 * 1024 * 1024 : 65;
    auto * w = ggml_new_tensor_1d(ctx, type, n);
    auto * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    auto * m = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    auto * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
    ggml_set_param(w);
    auto * step = ggml_opt_step_qlion_qat(ctx, w, g, m, nullptr, p);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, step);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer, "tensor allocation");
    std::vector<float> weights(n), momentum(n), gradients(n), expected(n);
    std::vector<ggml_fp16_t> half(n);
    for (int64_t i = 0; i < n; ++i) {
        weights[i] = float(i % 17 - 8) / 16;
        momentum[i] = i % 7 == 0 ? 0 : float(i % 19 - 9) / 32;
        gradients[i] = float(i % 13 - 6) / 8;
        half[i] = GGML_FP32_TO_FP16(weights[i]);
    }
    gradients[0] = NAN;
    const float pars[] = {0.01f, 0.9f, 0.02f, 0.25f, 0, float(unit), 0.001f, 0, 0.99f};
    ggml_backend_tensor_set(w, type == GGML_TYPE_F32 ? (void *) weights.data() : (void *) half.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(m, momentum.data(), 0, ggml_nbytes(m));
    ggml_backend_tensor_set(g, gradients.data(), 0, ggml_nbytes(g));
    ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
    auto * cpu = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU ? nullptr : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t backends[] = {backend, cpu};
    auto * scheduler = benchmark ? nullptr : ggml_backend_sched_new(backends, nullptr, cpu ? 2 : 1, 128, false, true);
    const int steps = benchmark ? 500 : 4;
    const auto start = std::chrono::steady_clock::now();
    for (int iteration = 0; iteration < steps; ++iteration) {
        if (!benchmark) {
            for (int64_t i = 0; i < n; ++i) {
                float magnitude = std::fabs(momentum[i]);
                if (unit == -32) {
                    float sum = 0;
                    const int64_t begin = i / 32 * 32, end = std::min(begin + 32, n);
                    for (int64_t j = begin; j < end; ++j) sum += momentum[j] * momentum[j];
                    magnitude = std::sqrt(sum / (end - begin));
                }
                const float alpha = unit == 0 ? pars[0] : pars[0] * (magnitude > 0 ? magnitude / (magnitude + pars[6]) : 0.0f);
                const float gradient = std::isfinite(gradients[i]) ? std::max(-pars[3], std::min(pars[3], gradients[i])) : 0;
                const float update = pars[1] * momentum[i] + (1 - pars[1]) * gradient;
                expected[i] = weights[i] - alpha * ((update > 0) - (update < 0) + pars[2] * weights[i]);
            }
            for (int64_t i = 0; i < n; ++i) {
                const float gradient = std::isfinite(gradients[i]) ? std::max(-pars[3], std::min(pars[3], gradients[i])) : 0;
                momentum[i] = pars[8] * momentum[i] + (1 - pars[8]) * gradient;
                if (type == GGML_TYPE_F16) expected[i] = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(expected[i]));
            }
        }
        check((benchmark ? ggml_backend_graph_compute(backend, graph) : ggml_backend_sched_graph_compute(scheduler, graph)) == GGML_STATUS_SUCCESS, "graph execution");
        if (!benchmark) {
            if (type == GGML_TYPE_F32) ggml_backend_tensor_get(w, weights.data(), 0, ggml_nbytes(w));
            else {
                ggml_backend_tensor_get(w, half.data(), 0, ggml_nbytes(w));
                for (int64_t i = 0; i < n; ++i) weights[i] = GGML_FP16_TO_FP32(half[i]);
            }
            for (int64_t i = 0; i < n; ++i) check(std::fabs(weights[i] - expected[i]) < 2e-6f, "float weight reference mismatch");
            std::vector<float> actual(n);
            ggml_backend_tensor_get(m, actual.data(), 0, ggml_nbytes(m));
            for (int64_t i = 0; i < n; ++i) check(std::fabs(actual[i] - momentum[i]) < 2e-6f, "float momentum reference mismatch");
        }
    }
    ggml_backend_synchronize(backend);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    printf("%s type=%s unit=%d elements=%lld steps=%d seconds=%.6f %s\n", ggml_backend_dev_name(device), ggml_type_name(type), unit, (long long) n, steps, seconds, benchmark ? "benchmark" : "PASS");
    if (scheduler) ggml_backend_sched_free(scheduler);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    if (cpu) ggml_backend_free(cpu);
    ggml_backend_free(backend);
}

static void test_small_reduction(ggml_backend_dev_t device) {
    auto * backend = ggml_backend_dev_init(device, nullptr);
    auto * ctx = ggml_init({16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1024, 4, 64);
    auto * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 4);
    auto * output = ggml_repeat_back(ctx, input, shape);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float> values(ggml_nelements(input));
    float expected[4] = {}, actual[4];
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(int(i%8)-3)/64;
        expected[i/1024%4] += values[i];
    }
    ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "small reduction execution");
    ggml_backend_tensor_get(output, actual, 0, sizeof(actual));
    for (int i = 0; i < 4; ++i) check(actual[i] == expected[i], "small reduction reference mismatch");
    printf("%s small-output reduction PASS\n", ggml_backend_dev_name(device));
    ggml_backend_buffer_free(buffer); ggml_free(ctx); ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    const bool benchmark = argc > 1;
    for (size_t index = 0; index < ggml_backend_dev_count(); ++index) {
        auto * device = ggml_backend_dev_get(index);
        const char * name = ggml_backend_dev_name(device);
        if (ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU && strncmp(name, "CUDA", 4)) continue;
        if (benchmark && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU) continue;
        if (!benchmark) test_small_reduction(device);
        for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            for (int unit : {0, -32, -1}) run(device, type, unit, benchmark);
        }
    }
    GGML_UNUSED(argv);
}
