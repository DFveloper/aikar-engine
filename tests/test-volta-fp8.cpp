#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

struct errors {
    double peak = 0, max_abs = 0, ref2 = 0, test2 = 0, diff2 = 0, dot = 0;
    void add(double ref, double test) {
        if (std::isnan(ref) && std::isnan(test)) {
            return;
        }
        GGML_ASSERT(std::isfinite(ref) && std::isfinite(test));
        peak = std::max(peak, fabs(ref));
        max_abs = std::max(max_abs, fabs(ref-test));
        ref2 += ref*ref;
        test2 += test*test;
        diff2 += (ref-test)*(ref-test);
        dot += ref*test;
    }
    void print(const char * name) const {
        printf("%s %.9g %.9g %.9g %.12g\n", name, max_abs, max_abs/peak, sqrt(diff2/ref2), dot/sqrt(ref2*test2));
    }
};

static int test_mxfp8_decode() {
    auto backend = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU), nullptr);
    GGML_ASSERT(backend && strstr(ggml_backend_name(backend), "CUDA"));
    auto ctx = ggml_init({1 << 20, nullptr, true});
    auto weights = ggml_new_tensor_2d(ctx, GGML_TYPE_MXFP8_E4M3, 256, 256);
    auto rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 256);
    auto output = ggml_get_rows(ctx, weights, rows);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);

    std::vector<uint8_t> raw(ggml_nbytes(weights));
    std::vector<int32_t> indices(256);
    for (int e = 0; e < 256; ++e) {
        indices[e] = e;
        for (int j = 0; j < 256; ++j) {
            raw[e*264 + (j/32)*33 + j%32] = uint8_t(j);
        }
        for (int sub = 0; sub < 8; ++sub) {
            raw[e*264 + sub*33 + 32] = uint8_t(e);
        }
    }
    std::vector<float> expected(256*256), actual(256*256);
    ggml_get_type_traits(GGML_TYPE_MXFP8_E4M3)->to_float(raw.data(), expected.data(), expected.size());
    ggml_backend_tensor_set(weights, raw.data(), 0, raw.size());
    ggml_backend_tensor_set(rows, indices.data(), 0, indices.size()*sizeof(int32_t));
    GGML_ASSERT(ggml_backend_supports_op(backend, output));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size()*sizeof(float));

    int failed = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const float ref = expected[i], got = actual[i];
        const bool matches = std::isnan(ref) ? std::isnan(got) :
            ref == got && (ref != 0.f || std::signbit(ref) == std::signbit(got));
        if (!matches && failed++ < 8) {
            printf("MXFP8 decode e=%zu code=0x%02zx got=%a expected=%a\n", i/256, i%256, got, ref);
        }
    }
    printf("MXFP8 CUDA decode: %zu checks, %d failures\n", actual.size(), failed);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return failed != 0;
}

int main(int argc, char ** argv) {
    if (argc == 2 && !strcmp(argv[1], "--mxfp8-decode")) {
        return test_mxfp8_decode();
    }
    GGML_ASSERT(argc == 8);
    const int m = atoi(argv[1]), n = atoi(argv[2]), k = atoi(argv[3]), experts = atoi(argv[4]);
    const bool channels = atoi(argv[5]), fixed = atoi(argv[6]);
    const int reps = atoi(argv[7]);
    const bool moe = experts > 1;
    const int rows = m*experts;
    const char * mode = getenv("GGML_CUDA_VOLTA_FP8");
    GGML_ASSERT(mode);
    const bool strided = getenv("STRIDED");
    const bool exact = getenv("EXACT");
    const bool q8 = getenv("REQUEST_Q8");
    GGML_ASSERT(!exact || (m == 256 && n == 256 && k == 8 && !moe));
    GGML_ASSERT(!strided || !moe);
    const bool a8 = (!strcmp(mode, "w8a8") || q8) && !strided && m >= 32 && k%8 == 0 && n%4 == 0;
    auto backend = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU), nullptr);
    GGML_ASSERT(backend && strstr(ggml_backend_name(backend), "CUDA"));
    auto ctx = ggml_init({16 << 20, nullptr, true});
    auto w = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, k, n, experts);
    const bool bf16 = getenv("BF16_INPUT");
    auto x = ggml_new_tensor_3d(ctx, bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, k, moe ? 1 : rows, moe ? rows : 1);
    auto ws = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels ? n : experts, channels ? experts : 1);
    auto xs = fixed ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, experts) : nullptr;
    auto ids = moe ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, rows) : nullptr;
    const bool raw = getenv("PREPACKED");
    GGML_ASSERT(!bf16 || (!raw && !strided && !getenv("NAN_REPLAY")));
    GGML_ASSERT(!raw || (!moe && !strided && (!fixed || a8)));
    if (strided) {
        auto padded = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k+8, rows);
        x = ggml_view_2d(ctx, padded, k, rows, padded->nb[1], 0);
    }
    auto source = x;
    if (raw) {
        source = ggml_new_tensor_2d(ctx, a8 ? GGML_TYPE_F8_E4M3 : GGML_TYPE_F16, k, rows);
        x = ggml_cast(ctx, source, GGML_TYPE_F32);
        if (xs) {
            x = ggml_mul(ctx, x, xs);
        }
    }
    auto y = moe ? ggml_mul_mat_id_ext(ctx, w, x, ids, ws, xs) : ggml_mul_mat_ext(ctx, w, x, ws, raw ? nullptr : xs);
    if (q8) {
        GGML_ASSERT(ggml_prec_set_src(y, GGML_PREC_Q8, 1));
    }
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    size_t free0, free1, total;
    cudaMemGetInfo(&free0, &total);
    std::mt19937 rng(931);
    std::vector<uint8_t> weights(ggml_nelements(w));
    std::vector<float> input(rows*k), scales(ggml_nelements(ws)), act(experts), output(rows*n);
    std::vector<int> route(rows);
    for (auto & v : weights) {
        v = rng()%127 | (rng() & 128);
    }
    for (auto & v : input) {
        v = (int(rng()%4097)-2048)/1024.f;
    }
    for (int i = 0; i < rows; ++i) {
        route[i] = i%experts;
    }
    for (int i = 0; i < experts; ++i) {
        act[i] = (i+1)*0.007f;
    }
    for (int i = 0; i < int(scales.size()); ++i) {
        scales[i] = 0.0023f*(1+i%11);
    }
    const bool replay = getenv("NAN_REPLAY");
    if (reps == 0 && n >= 256 && !replay) {
        for (int j = 0; j < 256; ++j) {
            weights[j*k] = j;
        }
    }
    if (getenv("SAME_INPUT")) {
        GGML_ASSERT(fixed && !raw);
        std::fill(act.begin(), act.end(), 1.f);
        for (float & v : input) {
            v = ggml_f8_e4m3_to_fp32(ggml_fp32_to_f8_e4m3(v));
        }
    }
    if (exact) {
        std::fill(weights.begin(), weights.end(), 0);
        std::fill(input.begin(), input.end(), 0.f);
        std::fill(scales.begin(), scales.end(), 1.f);
        act[0] = 1.f;
        for (int i = 0; i < 256; ++i) {
            weights[i*k] = i;
            input[i*k] = ggml_f8_e4m3_to_fp32(i);
        }
    }
    ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    if (raw && a8) {
        std::vector<uint8_t> codes(rows*k);
        for (int i = 0; i < rows*k; ++i) {
            codes[i] = exact ? (i%k ? 0 : i/k) : (i%127 | (i & 128));
            input[i] = ggml_f8_e4m3_to_fp32(codes[i])*(fixed ? act[0] : 1.f);
        }
        ggml_backend_tensor_set(source, codes.data(), 0, ggml_nbytes(source));
    } else if (raw) {
        std::vector<ggml_fp16_t> halves(rows*k);
        ggml_fp32_to_fp16_row(input.data(), halves.data(), rows*k);
        ggml_backend_tensor_set(source, halves.data(), 0, ggml_nbytes(source));
    } else if (bf16) {
        std::vector<ggml_bf16_t> values(rows*k);
        ggml_fp32_to_bf16_row(input.data(), values.data(), rows*k);
        ggml_bf16_to_fp32_row(values.data(), input.data(), rows*k);
        ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
    } else if (strided) {
        for (int i = 0; i < rows; ++i) {
            ggml_backend_tensor_set(x, input.data()+i*k, i*x->nb[1], k*sizeof(float));
        }
    } else {
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    }
    ggml_backend_tensor_set(ws, scales.data(), 0, ggml_nbytes(ws));
    if (xs) {
        ggml_backend_tensor_set(xs, act.data(), 0, ggml_nbytes(xs));
    }
    if (ids) {
        ggml_backend_tensor_set(ids, route.data(), 0, ggml_nbytes(ids));
    }
    auto run = [&]() {
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    };
    for (int i = 0; i < 6; ++i) {
        run();
    }
    if (replay) {
        GGML_ASSERT(!moe && !exact && !strided && !reps && !q8);
        const auto check = [&](bool nan) {
            run();
            float value;
            ggml_backend_tensor_get(y, &value, 0, sizeof(value));
            GGML_ASSERT(nan ? std::isnan(value) : std::isfinite(value));
        };
        check(false);
        const uint8_t invalid = 0xff;
        ggml_backend_tensor_set(w, &invalid, k-1, 1);
        check(true);
        ggml_backend_tensor_set(w, &weights[k-1], k-1, 1);
        check(false);
        const float nan = NAN;
        if (raw && a8) {
            uint8_t code;
            ggml_backend_tensor_get(source, &code, 0, 1);
            ggml_backend_tensor_set(source, &invalid, 0, 1);
            check(true);
            ggml_backend_tensor_set(source, &code, 0, 1);
        } else if (!raw) {
            ggml_backend_tensor_set(source, &nan, 0, sizeof(nan));
            check(true);
            ggml_backend_tensor_set(source, input.data(), 0, sizeof(float));
        }
        check(false);
    }
    cudaMemGetInfo(&free1, &total);
    if (reps) {
        std::vector<double> times;
        for (int t = 0; t < 5; ++t) {
            auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) {
                run();
            }
            ggml_backend_synchronize(backend);
            times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count()/reps);
        }
        std::sort(times.begin(), times.end());
        printf("%s,%d,%d,%d,%d,%d,%d,%.6f,%.3f,%.2f,%.2f\n", mode, m, n, k, experts, channels, fixed,
            times[2], 2.0*rows*n*k/(times[2]*1e9), (total-free1)/1048576., (double(free0)-free1)/1048576.);
    } else {
        ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
        if (raw && !fixed) {
            act[0] = 1.f;
        } else if (!fixed) {
            std::fill(act.begin(), act.end(), 0.f);
            for (int i = 0; i < rows*k; ++i) {
                float & d = act[route[i/k]];
                d = std::max(d, fabsf(input[i])/448.f);
            }
        }
        errors kernel, quant, end;
        const int step = n > 1024 ? 31 : 1;
        for (int i = 0; i < rows; i += step) {
            const int e = route[i];
            for (int j = 0; j < n; j += step) {
                float ref = 0, rounded = 0;
                for (int l = 0; l < k; ++l) {
                    const float v = ggml_f8_e4m3_to_fp32(weights[(e*n+j)*k+l]);
                    const float z = input[i*k+l];
                    ref += v*z;
                    rounded += v*(a8 ? ggml_f8_e4m3_to_fp32(ggml_fp32_to_f8_e4m3(z/act[e])) : z);
                }
                const float scale = scales[channels ? e*n+j : e];
                ref *= scale;
                rounded *= scale*(a8 ? act[e] : 1.f);
                kernel.add(rounded, output[i*n+j]);
                quant.add(ref, rounded);
                end.add(ref, output[i*n+j]);
            }
        }
        kernel.print("kernel");
        quant.print("quant");
        end.print("end");
        GGML_ASSERT(!exact || kernel.max_abs == 0);
        GGML_ASSERT(kernel.diff2 <= 1e-10*kernel.ref2);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
