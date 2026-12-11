#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static ggml_backend_meta_split_state split_input(const ggml_tensor * tensor, void *) {
    if (std::strcmp(tensor->name, "heads") == 0) {
        return {GGML_BACKEND_SPLIT_AXIS_1, {tensor->ne[1]/2, tensor->ne[1]/2}, {1}, 1};
    }
    if ((std::strcmp(tensor->name, "input") == 0 || std::strcmp(tensor->name, "weight") == 0)) {
        return {GGML_BACKEND_SPLIT_AXIS_0, {tensor->ne[0]/2, tensor->ne[0]/2}, {1}, 1};
    }
    return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("CUDA0"), ggml_backend_dev_by_name("CUDA1")};
    if (!devices[0] || !devices[1]) {
        std::fprintf(stderr, "SKIP: two CUDA devices required\n");
        return 77;
    }
    auto * device = ggml_backend_meta_device(devices, 2, split_input, nullptr);
    constexpr int width = 256;
    bool ok = true;
    for (int lifetime = 0; lifetime < 4 && ok; ++lifetime) {
        auto * backend = ggml_backend_dev_init(device, nullptr);
        if (!backend) {
            return 1;
        }
        for (int tokens : {1, 4, 256, 1}) {
            auto * ctx = ggml_init({1024*1024, nullptr, true});
            auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
            ggml_set_name(input, "input");
            auto * output = ggml_scale(ctx, ggml_add(ctx, input, input), 0.5f);
            auto * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, output);
            auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buffer) {
                ggml_free(ctx);
                ggml_backend_free(backend);
                return 1;
            }
            std::vector<float> expected(width*tokens), actual(width*tokens);
            for (int step = 0; step < 16 && ok; ++step) {
                for (size_t i = 0; i < expected.size(); ++i) {
                    expected[i] = float(int(i) + 17*step - 1024);
                }
                ggml_backend_tensor_set(input, expected.data(), 0, ggml_nbytes(input));
                if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
                    ok = false;
                    break;
                }
                ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
                if (std::memcmp(actual.data(), expected.data(), ggml_nbytes(output)) != 0) {
                    std::fprintf(stderr, "mismatch: lifetime=%d tokens=%d step=%d\n", lifetime, tokens, step);
                    ok = false;
                }
            }
            ggml_backend_synchronize(backend);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            if (!ok) {
                break;
            }
        }
        for (int tokens : {1, 4}) {
            if (!ok) { break; }
            auto * ctx = ggml_init({1024*1024, nullptr, true});
            auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width/4, 4, tokens);
            auto * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
            ggml_set_name(input, "heads");
            ggml_set_name(weight, "weight");
            auto * flat = ggml_reshape_2d(ctx, input, width, tokens);
            auto * dependency = ggml_view_tensor(ctx, flat);
            dependency->src[0] = flat;
            auto * correction = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
            auto * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
            auto * output = ggml_mul(ctx, ggml_mul_mat(ctx, weight, ggml_add(ctx, dependency, correction)), scale);
            auto * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, output);
            auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buffer) {
                ggml_free(ctx);
                ggml_backend_free(backend);
                return 1;
            }
            std::vector<float> values(width*tokens), ones(width, 1.0f), actual(tokens), expected(tokens);
            for (int token = 0; token < tokens; ++token) {
                double sum = 0;
                for (int i = 0; i < width; ++i) {
                    const float value = 1.0f + float(i + 17*token)/65536.0f;
                    values[token*width + i] = value;
                    sum += value;
                }
                expected[token] = float(sum);
            }
            std::vector<float> corrections(values.size(), 0.125f);
            for (auto & value : expected) { value = (value + width*0.125f)*0.5f; }
            const float half = 0.5f;
            ggml_backend_tensor_set(scale, &half, 0, sizeof(half));
            ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
            ggml_backend_tensor_set(correction, corrections.data(), 0, ggml_nbytes(correction));
            ggml_backend_tensor_set(weight, ones.data(), 0, ggml_nbytes(weight));
            ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
            if (ok) {
                ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
                for (size_t i = 0; i < actual.size(); ++i) {
                    if (std::fabs(actual[i] - expected[i]) > 1e-4f) {
                        std::fprintf(stderr, "F32 AllReduce mismatch: row=%zu got=%f expected=%f\n", i, actual[i], expected[i]);
                        ok = false;
                    }
                }
            }
            ggml_backend_synchronize(backend);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
        ggml_backend_free(backend);
    }
    std::puts(ok ? "meta worker: repeated graphs and backend destruction passed" : "meta worker: FAILED");
    return ok ? 0 : 1;
}
