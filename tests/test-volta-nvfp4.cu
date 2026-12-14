#include "ggml-cuda/volta-nvfp4.cuh"
#include "ggml-cuda.h"
#include "ggml-backend.h"
#include "gguf.h"

#undef NDEBUG
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static const float levels[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};

static float scale_ref(int code) {
    const int e = (code >> 3) & 15, m = code & 7;
    return code == 127 ? 0.0f : std::ldexp(float(e ? 8 + m : m), e ? e - 10 : -9);
}

static uint32_t pack_ref(const unsigned * q) {
    uint8_t bytes[4] = {};
    const int byte_index[8] = {1, 3, 0, 2, 2, 0, 3, 1};
    for (int j = 0; j < 8; ++j) {
        uint8_t v = uint8_t(((q[j] & 8) << 4) | ((q[j] & 7) << 1));
        if (j >= 4) {
            uint8_t reversed = 0;
            for (int b = 0; b < 8; ++b) {
                reversed |= ((v >> b) & 1) << (7 - b);
            }
            v = reversed;
        }
        bytes[byte_index[j]] |= v;
    }
    uint32_t word;
    std::memcpy(&word, bytes, 4);
    return word;
}

struct quant_reference {
    std::vector<uint8_t> packed;
    std::vector<float> scales;
    std::vector<float> values;
};

static quant_reference quant_ref(const std::vector<float> & input, int m, int k, float input_scale = 0.0f, bool legacy = false) {
    quant_reference ref{std::vector<uint8_t>(size_t(m)*(k/16)*9), std::vector<float>(m), std::vector<float>(input.size())};
    for (int row = 0; row < m; ++row) {
        float amax = 0.0f;
        bool finite = true;
        for (int j = 0; j < k; ++j) {
            const float v = input[size_t(row)*k + j];
            amax = std::fmax(amax, std::fabs(v));
            finite &= std::isfinite(v);
        }
        const float dynamic_gain = amax == 0.0f ? 1.0f : std::fmax(std::numeric_limits<float>::min(), float(amax*(128.0f/(6.0f*448.0f))));
        const float g = !finite ? std::numeric_limits<float>::quiet_NaN() :
            legacy ? std::fmax(1.0f, amax/16.0f) : input_scale > 0.0f ? input_scale*128.0f : dynamic_gain;
        ref.scales[row] = g;
        for (int kb = 0; kb < k/16; ++kb) {
            float block[16], mx = 0.0f;
            for (int j = 0; j < 16; ++j) {
                block[j] = finite ? input[size_t(row)*k + kb*16 + j]/g : 0.0f;
                mx = std::fmax(mx, std::fabs(block[j]));
            }
            int code = 0;
            double error = std::numeric_limits<double>::infinity();
            const double target = std::fmin(448.0, double(mx)*128.0/6.0);
            for (int candidate = 0; candidate <= 126; ++candidate) {
                if (legacy && candidate < 126 && scale_ref(candidate) < target) {
                    continue;
                }
                const double distance = std::abs(target - scale_ref(candidate));
                if (distance < error || (!legacy && distance == error && candidate % 2 == 0)) {
                    code = candidate;
                    error = distance;
                }
            }
            const float s = scale_ref(code)/128.0f;
            ref.packed[size_t(m)*(k/2) + size_t(kb)*m + row] = uint8_t(code);
            unsigned q[16];
            for (int j = 0; j < 16; ++j) {
                unsigned best = 0;
                double err = std::abs(double(block[j]));
                for (unsigned c = 1; c < 8 && s > 0.0f; ++c) {
                    const double d = std::abs(std::abs(double(block[j])) - double(levels[c])*s);
                    if (d < err || (d == err && (legacy || c % 2 == 0))) {
                        err = d;
                        best = c;
                    }
                }
                q[j] = best | (block[j] < 0.0f ? 8 : 0);
                ref.values[size_t(row)*k + kb*16 + j] = (q[j] & 8 ? -1 : 1)*levels[best]*s*g;
            }
            for (int h = 0; h < 2; ++h) {
                const uint32_t word = pack_ref(q + 8*h);
                std::memcpy(ref.packed.data() + (size_t(2*kb + h)*m + row)*4, &word, 4);
            }
        }
    }
    return ref;
}

template<typename T>
struct device_array {
    T * data = nullptr;
    explicit device_array(size_t n) { CUDA_CHECK(cudaMalloc(&data, n*sizeof(T))); }
    ~device_array() { CUDA_CHECK(cudaFree(data)); }
    device_array(const device_array &) = delete;
    device_array & operator=(const device_array &) = delete;
};

static __global__ void decode_scales(float * values) {
    values[threadIdx.x] = ggml_cuda_ue4m3_to_fp32(uint8_t(threadIdx.x));
}

static void check_scale_decode(cudaStream_t stream) {
    device_array<float> values(256);
    decode_scales<<<1, 256, 0, stream>>>(values.data);
    std::vector<float> actual(256);
    CUDA_CHECK(cudaMemcpyAsync(actual.data(), values.data, actual.size()*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < 256; ++i) {
        assert(actual[i] == scale_ref(i)*0.5f);
    }
    printf("All 256 CUDA NVFP4 scale codes match the CPU convention PASS\n");
}

static void check_quant(cudaStream_t stream) {
    constexpr int m = 9, k = 192;
    std::vector<float> x(m*k);
    for (int r = 0; r < m; ++r) {
        for (int j = 0; j < k; ++j) {
            x[r*k + j] = r == 0 ? 0.0f : std::sin(float(j))*std::pow(4.0f, r - 2);
        }
    }
    x[7*k] = std::numeric_limits<float>::infinity();
    x[8*k] = std::numeric_limits<float>::quiet_NaN();
    const auto ref = quant_ref(x, m, k);
    device_array<float> src(x.size()), scales(m);
    device_array<float> row_max(ggml_cuda_volta_nvfp4_quant_workspace(GGML_TYPE_F32, m, k));
    device_array<uint8_t> packed(ref.packed.size());
    CUDA_CHECK(cudaMemcpyAsync(src.data, x.data(), x.size()*sizeof(float), cudaMemcpyHostToDevice, stream));
    ggml_cuda_volta_nvfp4_quantize(src.data, GGML_TYPE_F32, packed.data, scales.data, row_max.data, m, k, stream);
    std::vector<uint8_t> actual(ref.packed.size());
    std::vector<float> actual_scales(m);
    CUDA_CHECK(cudaMemcpyAsync(actual.data(), packed.data, actual.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(actual_scales.data(), scales.data, m*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    assert(actual == ref.packed);
    for (int i = 0; i < m; ++i) {
        assert(actual_scales[i] == ref.scales[i] || (std::isnan(actual_scales[i]) && std::isnan(ref.scales[i])));
    }
    std::vector<ggml_fp16_t> half(x.size());
    ggml_fp32_to_fp16_row(x.data(), half.data(), x.size());
    ggml_fp16_to_fp32_row(half.data(), x.data(), x.size());
    const auto half_ref = quant_ref(x, m, k);
    device_array<ggml_fp16_t> src_half(x.size());
    device_array<float> row_max_half(ggml_cuda_volta_nvfp4_quant_workspace(GGML_TYPE_F16, m, k));
    CUDA_CHECK(cudaMemcpyAsync(src_half.data, half.data(), half.size()*2, cudaMemcpyHostToDevice, stream));
    ggml_cuda_volta_nvfp4_quantize(src_half.data, GGML_TYPE_F16, packed.data, scales.data, row_max_half.data, m, k, stream);
    CUDA_CHECK(cudaMemcpyAsync(actual.data(), packed.data, actual.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    assert(actual == half_ref.packed);
    printf("F32/F16 quantizer: packed bytes, zero/outlier/non-finite rows and row scales PASS\n");
}

static void report_activation_error() {
    constexpr int m = 128, k = 2816;
    std::vector<float> x(m*k);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(float(i)*0.013f)*(i/k % 5 == 2 ? 64.0f : 1.0f);
    }
    for (bool legacy : {true, false}) {
        const auto ref = quant_ref(x, m, k, 0.0f, legacy);
        double error = 0.0, norm = 0.0;
        for (size_t i = 0; i < x.size(); ++i) {
            const double diff = double(ref.values[i]) - x[i];
            error += diff*diff;
            norm += double(x[i])*x[i];
        }
        printf("Activation %s RMSE %.8f relative L2 %.8f\n", legacy ? "Ceil" : "RNE",
               std::sqrt(error/x.size()), std::sqrt(error/norm));
    }
}

static void check_rne_midpoints(cudaStream_t stream) {
    constexpr int m = 1, k = 2048;
    std::vector<float> x(k);
    // The last block sets the dynamic gain to 1. Exercise all E4M3 midpoints.
    x.back() = 21.0f;
    for (int code = 0; code < 126; ++code) {
        const float midpoint = (scale_ref(code) + scale_ref(code + 1))*(3.0f/128.0f);
        x[16*code] = midpoint;
        for (int q = 0; q < 7; ++q) {
            const float boundary = (levels[q] + levels[q + 1])*(0.5f/128.0f)*scale_ref(code + (code % 2));
            x[16*code + 1 + q] = boundary;
            x[16*code + 8 + q] = -boundary;
        }
    }
    const auto ref = quant_ref(x, m, k);
    device_array<float> input(k), gain(m);
    device_array<float> workspace(ggml_cuda_volta_nvfp4_quant_workspace(GGML_TYPE_F32, m, k));
    device_array<uint8_t> packed(ref.packed.size());
    CUDA_CHECK(cudaMemcpyAsync(input.data, x.data(), k*sizeof(float), cudaMemcpyHostToDevice, stream));
    ggml_cuda_volta_nvfp4_quantize(input.data, GGML_TYPE_F32, packed.data, gain.data, workspace.data, m, k, stream);
    std::vector<uint8_t> actual(ref.packed.size());
    CUDA_CHECK(cudaMemcpyAsync(actual.data(), packed.data, actual.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    assert(actual == ref.packed);
    for (int code = 0; code < 126; ++code) {
        assert(actual[k/2 + code] == code + (code % 2));
    }
    printf("E4M3 midpoints and signed E2M1 ties PASS\n");
}

static void check_quant_shape(int m, int k, ggml_type type, cudaStream_t stream, int offset = 0) {
    std::vector<float> x(size_t(m)*k);
    for (int r = 0; r < m; ++r) {
        for (int j = 0; j < k; ++j) {
            const int i = r*k + j;
            x[i] = i % 31 == 0 ? 0.0f : std::sin(float(i)*0.37f)*(i % 97 == 0 ? 64.0f : 1.0f);
        }
    }
    if (k == 64) {
        std::fill(x.begin(), x.begin() + k, 0.0f);
    }
    if (k == 192) {
        x[k - 1] = std::numeric_limits<float>::quiet_NaN();
        if (m > 1) {
            x[2*k - 1] = std::numeric_limits<float>::infinity();
        }
    }
    std::vector<ggml_fp16_t> half_input(x.size());
    if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(x.data(), half_input.data(), x.size());
        ggml_fp16_to_fp32_row(half_input.data(), x.data(), x.size());
    }
    const auto ref = quant_ref(x, m, k);
    device_array<float> src(x.size() + offset), scales(m);
    device_array<ggml_fp16_t> src_half(x.size() + offset);
    device_array<float> row_max(ggml_cuda_volta_nvfp4_quant_workspace(type, m, k));
    device_array<uint8_t> packed(ref.packed.size());
    CUDA_CHECK(cudaMemcpyAsync(src.data + offset, x.data(), x.size()*sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(src_half.data + offset, half_input.data(), x.size()*2, cudaMemcpyHostToDevice, stream));
    const void * input = type == GGML_TYPE_F16 ? (const void *) (src_half.data + offset) : (const void *) (src.data + offset);
    ggml_cuda_volta_nvfp4_quantize(input, type, packed.data, scales.data, row_max.data, m, k, stream);
    std::vector<uint8_t> actual(ref.packed.size());
    std::vector<float> actual_scales(m);
    CUDA_CHECK(cudaMemcpyAsync(actual.data(), packed.data, actual.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(actual_scales.data(), scales.data, m*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (actual != ref.packed) {
        fprintf(stderr, "quant mismatch m=%d k=%d type=%s\n", m, k, ggml_type_name(type));
        for (size_t i = 0; i < actual.size(); ++i) {
            if (actual[i] != ref.packed[i]) {
                fprintf(stderr, "byte %zu actual=%u expected=%u gain=%g expected-gain=%g\n", i, actual[i], ref.packed[i], actual_scales[0], ref.scales[0]);
                break;
            }
        }
        assert(false);
    }
    for (int i = 0; i < m; ++i) {
        assert(actual_scales[i] == ref.scales[i] || (std::isnan(actual_scales[i]) && std::isnan(ref.scales[i])));
    }
    ggml_cuda_volta_nvfp4_row_max(input, type, row_max.data, m, k, stream);
    ggml_cuda_volta_nvfp4_pack(input, type, row_max.data, ggml_cuda_volta_nvfp4_quant_chunks(type, m, k),
                              packed.data, scales.data, m, k, stream);
    std::vector<uint8_t> staged(actual.size());
    CUDA_CHECK(cudaMemcpyAsync(staged.data(), packed.data, staged.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    assert(staged == actual);
}

static void check_quant_shapes(cudaStream_t stream) {
    for (int m : {1, 2, 4, 8, 17, 33}) {
        for (int k : {64, 192, 4096, 11008, 16384, 16448}) {
            check_quant_shape(m, k, GGML_TYPE_F32, stream);
            check_quant_shape(m, k, GGML_TYPE_F16, stream);
        }
    }
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        check_quant_shape(1, 4096, type, stream, 1);
        check_quant_shape(17, 11008, type, stream, 1);
    }
    printf("F32/F16 fused/staged quantizer layouts PASS\n");
}

static std::vector<uint8_t> make_weights(int n, int k, bool exhaustive) {
    std::vector<uint8_t> w(size_t(n)*(k/64)*36);
    for (size_t b = 0; b < w.size()/36; ++b) {
        for (int s = 0; s < 4; ++s) {
            w[b*36 + s] = exhaustive ? uint8_t((b*4 + s) % 256) : 56;
        }
        for (int j = 0; j < 32; ++j) {
            w[b*36 + 4 + j] = exhaustive ? uint8_t((j % 8) | ((j % 8 + 8) << 4)) : uint8_t((b*19 + j*13) % 256);
        }
    }
    return w;
}

static void check_repack(const std::vector<uint8_t> & w, const std::vector<uint8_t> & actual, int n, int k) {
    for (int row = 0; row < n; ++row) {
        for (int kb = 0; kb < k/16; ++kb) {
            const uint8_t * b = w.data() + (size_t(row)*(k/64) + kb/4)*36;
            const int sub = kb % 4;
            const uint8_t scale = b[sub] == 127 ? 0 : b[sub] & 127;
            assert(actual[size_t(n)*(k/2) + size_t(kb)*n + row] == scale);
            for (int h = 0; h < 2; ++h) {
                unsigned q[8];
                for (int j = 0; j < 8; ++j) {
                    q[j] = (b[4 + sub*8 + j] >> (4*h)) & 15;
                }
                uint32_t word;
                std::memcpy(&word, actual.data() + (size_t(2*kb + h)*n + row)*4, 4);
                assert(word == pack_ref(q));
            }
        }
    }
}

static double check_result(const std::vector<float> & c, const std::vector<float> & a, const std::vector<float> & w,
                           int m, int n, int k, float global, bool matched = true) {
    double err2 = 0.0, ref2 = 0.0;
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            double ref = 0;
            for (int j = 0; j < k; ++j) {
                ref += double(a[size_t(row)*k + j])*w[size_t(col)*k + j];
            }
            ref *= global;
            const double value = c[size_t(row)*n + col];
            assert(std::isfinite(value));
            err2 += (ref - value)*(ref - value);
            ref2 += ref*ref;
        }
    }
    const double rel = std::sqrt(err2/std::fmax(ref2, 1e-30));
    if (matched) {
        assert(rel < 1e-5);
    }
    return rel;
}

static void check_extreme_scales(cudaStream_t stream) {
    constexpr int n = 64, k = 64;
    std::vector<uint8_t> weights(size_t(n)*36, 0);
    for (int row = 0; row < n; ++row) {
        weights[row*36] = 1;
        weights[row*36 + 4] = 1;
    }
    std::vector<float> w(size_t(n)*k);
    ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(weights.data(), w.data(), n*k);
    device_array<uint8_t> raw(weights.size());
    device_array<float> global(1);
    CUDA_CHECK(cudaMemcpyAsync(raw.data, weights.data(), weights.size(), cudaMemcpyHostToDevice, stream));
    for (int m : {1, 16, 128, 129}) {
        std::vector<float> a(size_t(m)*k), c(size_t(m)*n);
        device_array<float> src(a.size()), scales(m), out(c.size()), partial(c.size()*2);
        device_array<float> row_max(ggml_cuda_volta_nvfp4_quant_workspace(GGML_TYPE_F32, m, k));
        device_array<uint8_t> aq(size_t(m)*(k/16)*9);
        for (bool large_row : {false, true}) {
            std::fill(a.begin(), a.end(), large_row ? 0x1p127f : 1.0f);
            const float g = large_row ? 1.0f : 0x1p127f;
            const auto ref = quant_ref(a, m, k);
            CUDA_CHECK(cudaMemcpyAsync(src.data, a.data(), a.size()*sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(global.data, &g, sizeof(g), cudaMemcpyHostToDevice, stream));
            ggml_cuda_volta_nvfp4_quantize(src.data, GGML_TYPE_F32, aq.data, scales.data, row_max.data, m, k, stream);
            for (int splits : {1, 2}) {
                if (m > 128 && splits > 1) {
                    continue;
                }
                ggml_cuda_volta_nvfp4_gemm(aq.data, raw.data, scales.data, global.data, out.data, partial.data,
                                          m, n, k, splits, stream);
                CUDA_CHECK(cudaMemcpyAsync(c.data(), out.data, c.size()*sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                check_result(c, ref.values, w, m, n, k, g);
            }
        }
    }
    printf("Finite extreme row/weight scales without epilogue overflow PASS\n");
}

static void check_host_dispatch() {
    struct split_case { int m, n, k, splits; };
    const split_case cases[] = {
        {1, 4096, 4096, 32}, {1, 4096, 11008, 32}, {1, 11008, 4096, 16}, {1, 65536, 4096, 8},
        {8, 4096, 4096, 12}, {8, 4096, 11008, 12},
        {16, 4096, 4096, 12}, {32, 4096, 4096, 10}, {64, 4096, 4096, 5},
        {128, 4096, 4096, 4}, {128, 4096, 11008, 4}, {128, 11008, 4096, 1}, {128, 65536, 4096, 1},
        {512, 4096, 4096, 1}, {1024, 4096, 4096, 1}, {4096, 4096, 4096, 1},
    };
    for (const split_case & c : cases) {
        assert(ggml_cuda_volta_nvfp4_splits(c.m, c.n, c.k) == c.splits);
    }
    assert(ggml_cuda_volta_nvfp4_splits(128, 65536, 4096) == 1);
    assert(ggml_cuda_volta_nvfp4_splits(1, 4096, 64) <= 2);
    assert(ggml_cuda_volta_nvfp4_splits(1, 4096, 4096, 1) == 2);
    assert(ggml_cuda_volta_nvfp4_splits(1, 65536, 4096, 1) == 1);
    assert(ggml_cuda_volta_nvfp4_quant_workspace(GGML_TYPE_F32, 1, 4096) == 8);
    assert(ggml_cuda_volta_nvfp4_quant_workspace(GGML_TYPE_F16, 1, 4096) == 4);
    assert(ggml_cuda_volta_nvfp4_quant_workspace(GGML_TYPE_F32, 128, 11008) == 128*2);
    assert(ggml_cuda_volta_nvfp4_quant_workspace(GGML_TYPE_F16, 128, 11008) == 128*2);
    assert(ggml_cuda_volta_nvfp4_quant_workspace(GGML_TYPE_F32, 9, 192) == 9);
    assert(ggml_cuda_volta_nvfp4_quant_workspace(GGML_TYPE_F32, 1, 65535*512) == 64);
    printf("Split-K dispatch and quantizer workspace planning PASS\n");
}

__global__ static void evict_cache(const uint32_t * data, uint32_t * sink, int words) {
    const int tid = blockIdx.x*blockDim.x + threadIdx.x;
    uint32_t sum = 0;
    for (int i = tid; i < words; i += gridDim.x*blockDim.x) {
        sum += __ldcg(data + i);
    }
    sink[tid] = sum;
}

template<typename F>
static float time_cuda(F launch, cudaStream_t stream, int repeats = 30) {
    const char * cold_env = std::getenv("COLD_CACHE");
    const bool cold = cold_env && std::atoi(cold_env);
    const char * graph_env = std::getenv("VOLTA_BENCH_GRAPH");
    const bool graph = graph_env && std::atoi(graph_env);
    device_array<uint32_t> eviction(cold ? 16*1024*1024 : 0), sink(cold ? 256*256 : 0);
    if (cold) {
        CUDA_CHECK(cudaMemsetAsync(eviction.data, 1, 64*1024*1024, stream));
    }
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    for (int i = 0; i < 3; ++i) { launch(); }
    cudaGraph_t captured = nullptr;
    cudaGraphExec_t executable = nullptr;
    if (graph) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        CUDA_CHECK(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
    }
    auto run = [&] {
        if (graph) {
            CUDA_CHECK(cudaGraphLaunch(executable, stream));
        } else {
            launch();
        }
    };
    float ms = 0;
    if (cold) {
        for (int i = 0; i < repeats; ++i) {
            evict_cache<<<256, 256, 0, stream>>>(eviction.data, sink.data, 16*1024*1024);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(begin, stream));
            run();
            CUDA_CHECK(cudaEventRecord(end, stream));
            CUDA_CHECK(cudaEventSynchronize(end));
            float sample;
            CUDA_CHECK(cudaEventElapsedTime(&sample, begin, end));
            ms += sample;
        }
    } else {
        CUDA_CHECK(cudaEventRecord(begin, stream));
        for (int i = 0; i < repeats; ++i) { run(); }
        CUDA_CHECK(cudaEventRecord(end, stream));
        CUDA_CHECK(cudaEventSynchronize(end));
        CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    }
    if (graph) {
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(captured));
    }
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    return ms*1000/repeats;
}

static void bench_cublas(const std::vector<float> & a, const std::vector<float> & w,
                         int m, int n, int k, float global, cudaStream_t stream) {
    std::vector<ggml_fp16_t> ah(a.size()), wh(w.size());
    ggml_fp32_to_fp16_row(a.data(), ah.data(), a.size());
    ggml_fp32_to_fp16_row(w.data(), wh.data(), w.size());
    device_array<ggml_fp16_t> da(a.size()), dw(w.size());
    device_array<float> dc(size_t(m)*n);
    CUDA_CHECK(cudaMemcpyAsync(da.data, ah.data(), ah.size()*2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dw.data, wh.data(), wh.size()*2, cudaMemcpyHostToDevice, stream));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH));
    const float beta = 0;
    auto launch = [&] {
        CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &global,
                                 dw.data, CUDA_R_16F, k, da.data, CUDA_R_16F, k, &beta,
                                 dc.data, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    printf("cuBLAS FP16 (same logical weights, original activation rounded to FP16): %.3f us\n", time_cuda(launch, stream));
    CUBLAS_CHECK(cublasDestroy(handle));
}

static void check_gemm(int m, int n, int k, cudaStream_t stream, bool bench) {
    auto weights = make_weights(n, k, !bench);
    std::vector<float> w(size_t(n)*k), a(size_t(m)*k), c(size_t(m)*n);
    ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(weights.data(), w.data(), int64_t(n)*k);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = std::sin(float(i)*0.7f)*(!bench && i/k % 3 == 1 ? 1024.0f : 1.0f);
    }
    const char * dtype = std::getenv("VOLTA_BENCH_F16");
    const ggml_type type = bench && dtype && std::atoi(dtype) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    std::vector<ggml_fp16_t> ah(a.size());
    if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(a.data(), ah.data(), a.size());
        ggml_fp16_to_fp32_row(ah.data(), a.data(), a.size());
    }
    const auto ref = quant_ref(a, m, k);
    size_t free_before = 0, total = 0;
    if (bench) {
        CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    }
    device_array<float> src(a.size()), scales(m), out(c.size()), global(1);
    device_array<ggml_fp16_t> src_half(a.size());
    device_array<float> row_max_buf(ggml_cuda_volta_nvfp4_quant_workspace(type, m, k));
    device_array<uint8_t> raw(weights.size()), aq(ref.packed.size());
    CUDA_CHECK(cudaMemcpyAsync(raw.data, weights.data(), weights.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(src.data, a.data(), a.size()*4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(src_half.data, ah.data(), ah.size()*2, cudaMemcpyHostToDevice, stream));
    const void * input = type == GGML_TYPE_F16 ? (const void *) src_half.data : (const void *) src.data;
    const float g = 0.3125f;
    CUDA_CHECK(cudaMemcpyAsync(global.data, &g, 4, cudaMemcpyHostToDevice, stream));
    {
        device_array<uint8_t> packed(weights.size());
        ggml_cuda_volta_nvfp4_repack(raw.data, packed.data, n, k, stream);
        std::vector<uint8_t> actual(weights.size());
        CUDA_CHECK(cudaMemcpyAsync(actual.data(), packed.data, actual.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check_repack(weights, actual, n, k);
    }
    ggml_cuda_volta_nvfp4_quantize(input, type, aq.data, scales.data, row_max_buf.data, m, k, stream);
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int selected = ggml_cuda_volta_nvfp4_splits(m, n, k, prop.multiProcessorCount);
    std::vector<int> partitions = {1};
    if (selected != 1) {
        partitions.push_back(selected);
    }
    for (int splits : partitions) {
        device_array<float> partial(splits > 1 ? c.size()*splits : 0);
        auto gemm = [&] {
            ggml_cuda_volta_nvfp4_gemm(aq.data, raw.data, scales.data, global.data, out.data, partial.data, m, n, k, splits, stream);
        };
        gemm();
        CUDA_CHECK(cudaMemcpyAsync(c.data(), out.data, c.size()*4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // Large benchmark shapes use the small self-tests for correctness; avoid a host O(MNK) benchmark preamble.
        if (!bench) {
            printf("M=%d N=%d K=%d split=%d matched-operand relative L2 %.9g\n", m, n, k, splits,
                   check_result(c, ref.values, w, m, n, k, g));
        } else {
            size_t free_now;
            CUDA_CHECK(cudaMemGetInfo(&free_now, &total));
            printf("cudaMemGetInfo free before=%zu now=%zu total=%zu bytes\n", free_before, free_now, total);
            const int chunks = ggml_cuda_volta_nvfp4_quant_chunks(type, m, k);
            const char * kernel = m <= 8 ? "8x32x16 direct" : m <= 16 ? "16x64x32 u4" : m <= 32 ? "32x64x32 u4" :
                                  m <= 128 ? "64x64x32 u4" : m <= 1024 ? "128x64x64 u1" : "192x64x64 u1";
            auto row_max = [&] { ggml_cuda_volta_nvfp4_row_max(input, type, row_max_buf.data, m, k, stream); };
            auto pack = [&] { ggml_cuda_volta_nvfp4_pack(input, type, row_max_buf.data, chunks, aq.data, scales.data, m, k, stream); };
            auto quantize = [&] { ggml_cuda_volta_nvfp4_quantize(input, type, aq.data, scales.data, row_max_buf.data, m, k, stream); };
            auto gemm_kernel = [&] {
                ggml_cuda_volta_nvfp4_gemm_kernel(aq.data, raw.data, splits > 1 ? partial.data : out.data,
                                                  scales.data, global.data, m, n, k, splits, stream);
            };
            auto reduce = [&] { ggml_cuda_volta_nvfp4_reduce(partial.data, out.data, scales.data, global.data, m, n, splits, stream); };
            auto staged = [&] { row_max(); pack(); };
            auto e2e = [&] { quantize(); gemm(); };
            e2e();
            CUDA_CHECK(cudaMemcpyAsync(c.data(), out.data, c.size()*sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            double error2 = 0, reference2 = 0;
            for (size_t sample = 0; sample < 32; ++sample) {
                const size_t index = sample*(c.size() - 1)/31;
                const size_t row = index/n, col = index%n;
                double expected = 0;
                for (int j = 0; j < k; ++j) {
                    expected += double(ref.values[row*k + j])*w[col*k + j];
                }
                expected *= g;
                const double error = c[index] - expected;
                error2 += error*error;
                reference2 += expected*expected;
            }
            const double relative_l2 = std::sqrt(error2/std::fmax(reference2, 1e-30));
            assert(std::isfinite(relative_l2) && relative_l2 < 1e-5);
            printf("sampled matched-operand relative L2 %.9g (32 outputs)\n", relative_l2);
            printf("activation=%s quantizer=%s staged-quantize %.3f us\n", ggml_type_name(type),
                   m <= 8 && k <= 16384 ? "fused" : "staged", time_cuda(staged, stream));
            const int bm = m <= 8 ? 8 : m <= 16 ? 16 : m <= 32 ? 32 : m <= 128 ? 64 : m <= 1024 ? 128 : 192;
            const int bn = m <= 8 ? 32 : 64;
            const int group_m = m <= 8 || (m + bm - 1)/bm <= 1 ? 1 : 2;
            const int threads = m <= 8 ? 32 : (bm/16)*(bn/64)*32;
            printf("M=%d N=%d K=%d kernel=%s split=%d kblocks=%d quant-chunks=%d grid=(%d,%d,%d) threads=%d group-m=%d\n",
                   m, n, k, kernel, splits, k/16, chunks, group_m*((n + bn - 1)/bn),
                   ((m + bm - 1)/bm + group_m - 1)/group_m, splits, threads, group_m);
            printf("  row_max %.3f us | pack %.3f us | quantize %.3f us | gemm_kernel %.3f us | reduce %s | gemm %.3f us | full %.3f us\n",
                   time_cuda(row_max, stream), time_cuda(pack, stream), time_cuda(quantize, stream), time_cuda(gemm_kernel, stream),
                   splits > 1 ? "" : "n/a", time_cuda(gemm, stream), time_cuda(e2e, stream));
            if (splits > 1) {
                printf("  reduce %.3f us\n", time_cuda(reduce, stream));
            }
            printf("  weight source=%zu packed=0 bpw=4.5 activation=%zu row-max=%zu row-scales=%zu partial=%zu bytes (allocator overhead excluded)\n",
                   weights.size(), ref.packed.size(), size_t(m)*chunks*4, size_t(m)*4,
                   (splits > 1 ? c.size()*splits*4 : 0));
        }
    }
    if (bench) {
        bench_cublas(a, w, m, n, k, g, stream);
        printf("Matched quantized-activation baseline: ");
        bench_cublas(ref.values, w, m, n, k, g, stream);
    }
}

static void check_repeat(ggml_backend_t backend, ggml_cgraph * graph, ggml_tensor * out, const std::vector<float> & first) {
    std::vector<float> second(first.size());
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(out, second.data(), 0, ggml_nbytes(out));
    assert(std::memcmp(first.data(), second.data(), ggml_nbytes(out)) == 0);
}

static int wide_bits() {
    const char * mode = std::getenv("GGML_CUDA_NVFP4_ACTIVATION");
    return mode && !std::strcmp(mode, "f16") ? 16 : mode && !std::strcmp(mode, "e4m3") ? 8 : 0;
}

static std::vector<float> wide_ref(const std::vector<float> & x, int k) {
    std::vector<float> result(x.size());
    for (size_t row = 0; row < x.size(); row += k) {
        float mx = 0;
        for (int j = 0; j < k; ++j) {
            mx = std::fmax(mx, std::fabs(x[row + j]));
        }
        const float scale = mx > 0 ? mx/448.f : 1.f;
        const bool half_input = wide_bits() == 16;
        for (int j = 0; j < k; ++j) {
            const float value = x[row + j];
            result[row + j] = half_input ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(value)) :
                scale*ggml_f8_e4m3_to_fp32(ggml_fp32_to_f8_e4m3(value/scale));
        }
    }
    return result;
}

static void check_backend(int m = 7, int n = 67, int k = 192, bool bench = false, bool f16 = false, bool canonical = true, bool gemv = false) {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    assert(backend);
    ggml_init_params params = {4*1024*1024, nullptr, true};
    ggml_context * cw = ggml_init(params);
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * weights = ggml_new_tensor_2d(cw, GGML_TYPE_NVFP4, k, n);
    ggml_tensor * global = ggml_new_tensor_1d(cw, GGML_TYPE_F32, 1);
    ggml_tensor * calibration = ggml_new_tensor_1d(cw, GGML_TYPE_F32, 1);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, k, m);
    ggml_set_name(weights, "volta_test_weights");
    ggml_tensor * out = ggml_mul_mat_ext(ctx, weights, input, global, gemv ? nullptr : calibration);
    if (!gemv && !wide_bits()) {
        ggml_prec_set_src(out, GGML_PREC_Q4, 1);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors(cw, backend);
    ggml_backend_buffer_t cb = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(wb && cb);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    size_t free0, free1, total;
    CUDA_CHECK(cudaMemGetInfo(&free0, &total));
    std::vector<uint8_t> raw = make_weights(n, k, !bench);
    if (canonical) {
        for (size_t i = 0; i < raw.size(); ++i) {
            if (i%36 < 4) {
                raw[i] %= 127;
            }
        }
    }
    const auto start = std::chrono::steady_clock::now();
    ggml_backend_tensor_set(weights, raw.data(), 0, raw.size());
    const auto uploaded = std::chrono::steady_clock::now();
    const float scale = 0.3125f;
    ggml_backend_tensor_set(global, &scale, 0, sizeof(scale));
    std::vector<float> x(m*k), w(bench ? 0 : n*k), c(bench ? 0 : m*n);
    for (int run = 0; run < 7; ++run) {
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = std::sin(float(i + run))*(i/k == 3 ? 1000.0f : 1.0f);
        }
        if (run == 4) {
            raw[0] = 126;
            ggml_backend_tensor_set(weights, raw.data(), 0, 1);
        }
        if (run == 5) {
            ggml_backend_tensor_memset(weights, 0, 0, raw.size());
            std::fill(raw.begin(), raw.end(), 0);
        }
        const float input_scale = run == 1 || bench ? 0.f : std::ldexp(1.0f, -10 + run % 3);
        ggml_backend_tensor_set(calibration, &input_scale, 0, sizeof(input_scale));
        if (!bench) {
            ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(raw.data(), w.data(), n*k);
        }
        if (f16) {
            std::vector<ggml_fp16_t> half_input(x.size());
            ggml_fp32_to_fp16_row(x.data(), half_input.data(), x.size());
            ggml_fp16_to_fp32_row(half_input.data(), x.data(), x.size());
            ggml_backend_tensor_set(input, half_input.data(), 0, ggml_nbytes(input));
        } else {
            ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
        }
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        if (!bench && !gemv && !wide_bits() && run == 1) {
            device_array<uint8_t> aq(size_t(m)*(k/16)*9);
            device_array<float> gain(m), maxima(ggml_cuda_volta_nvfp4_quant_workspace(input->type, m, k)), direct(c.size());
            ggml_cuda_volta_nvfp4_quantize(input->data, input->type, aq.data, gain.data, maxima.data, m, k, cudaStreamPerThread);
            device_array<uint8_t> original(raw.size());
            CUDA_CHECK(cudaMemcpy(original.data, raw.data(), raw.size(), cudaMemcpyHostToDevice));
            cudaDeviceProp prop;
            CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
            const char * mode = std::getenv("GGML_CUDA_VOLTA_FP4");
            const bool cutlass = m == 128 && mode && (std::strcmp(mode, "cache") == 0 || std::strcmp(mode, "auto") == 0 || std::strcmp(mode, "r2p") == 0);
            const int splits = cutlass ? 1 : ggml_cuda_volta_nvfp4_splits(m, n, k, prop.multiProcessorCount);
            device_array<float> partial(c.size()*splits);
            ggml_cuda_volta_nvfp4_gemm(aq.data, original.data, gain.data, (const float *) global->data,
                                       direct.data, partial.data, m, n, k, splits, cudaStreamPerThread);
            std::vector<float> expected(c.size());
            CUDA_CHECK(cudaMemcpyAsync(expected.data(), direct.data, ggml_nbytes(out), cudaMemcpyDeviceToHost, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            ggml_backend_tensor_get(out, c.data(), 0, ggml_nbytes(out));
            assert(std::memcmp(expected.data(), c.data(), ggml_nbytes(out)) == 0);
        }
        if (bench) {
            for (int i = 0; i < 5; ++i) {
                assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(backend);
            CUDA_CHECK(cudaMemGetInfo(&free1, &total));
            const auto begin = std::chrono::steady_clock::now();
            for (int i = 0; i < 30; ++i) {
                assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(backend);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-begin).count()/30;
            printf("GGML %d %d %d upload_ms=%.4f graph_ms=%.4f effective_TFLOPS=%.3f extra_MiB=%.2f\n",
                m, n, k, std::chrono::duration<double, std::milli>(uploaded-start).count(), ms, 2.0*m*n*k/ms/1e9, (double(free0)-free1)/1048576.);
            break;
        }
        ggml_backend_tensor_get(out, c.data(), 0, c.size()*sizeof(float));
        if (run == 1 && m == 129 && n == 256 && k == 64) {
            printf("Dense M=%d N=%d K=%d FP32 relative L2=%.9g\n", m, n, k, check_result(c, x, w, m, n, k, scale, false));
        }
        if (wide_bits()) {
            check_repeat(backend, graph, out, c);
            const double error = check_result(c, wide_ref(x, k), w, m, n, k, scale);
            printf("A%d M=%d N=%d K=%d matched L2=%.9g\n", wide_bits(), m, n, k, error);
            continue;
        }
        if (gemv) {
            if (run == 3) {
                std::vector<uint8_t> readback(raw.size());
                ggml_backend_tensor_get(weights, readback.data(), 0, raw.size());
                assert(readback == raw);
                assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(backend);
                std::vector<float> expected(c.size());
                ggml_backend_tensor_get(out, expected.data(), 0, ggml_nbytes(out));
                assert(std::memcmp(expected.data(), c.data(), ggml_nbytes(out)) == 0);
                break;
            }
            continue;
        }
        const auto ref = quant_ref(x, m, k, input_scale);
        check_result(c, ref.values, w, m, n, k, scale);
        if (run < 4) {
            continue;
        }
        std::vector<uint8_t> readback(raw.size());
        ggml_backend_tensor_get(weights, readback.data(), 0, raw.size());
        assert(readback == raw);
    }
    ggml_backend_buffer_free(cb);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx);
    ggml_free(cw);
    ggml_backend_free(backend);
    if (!bench) {
        printf("backend %s M=%d N=%d K=%d graph replay, partial writes, memset and readback PASS\n", f16 ? "F16" : "F32", m, n, k);
    }
}

struct mmid_case {
    int experts;
    int used;
    int tokens;
    int n;
    int k;
    bool broadcast;
    bool skew;
    bool skip;
    bool calibrated = false;
};

static std::vector<int32_t> make_mmid_ids(const mmid_case & tc) {
    std::vector<int32_t> ids(size_t(tc.used)*tc.tokens);
    for (int t = 0; t < tc.tokens; ++t) {
        for (int s = 0; s < tc.used; ++s) {
            int32_t expert = (t*3 + s*5) % tc.experts;
            if (tc.skew) {
                expert = t < tc.tokens*7/8 ? (s == 0 ? 0 : (t + s) % tc.experts) : (t + s) % tc.experts;
            }
            if (tc.skip && (t*7 + s*3) % 11 == 0) {
                expert = -1;
            }
            ids[size_t(s) + size_t(tc.used)*t] = expert;
        }
    }
    return ids;
}

static double relative_l2(const std::vector<float> & actual, const std::vector<float> & expected) {
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        assert(std::isfinite(actual[i]));
        const double error = double(actual[i]) - expected[i];
        err2 += error*error;
        ref2 += double(expected[i])*expected[i];
    }
    return std::sqrt(err2/std::fmax(ref2, 1e-30));
}

static double run_mmid_case(const mmid_case & tc, bool custom, bool bench, const char * model = nullptr, const char * projection = nullptr) {
    const int rows = tc.used*tc.tokens;
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    assert(backend);
    ggml_init_params params = {size_t(16)*1024*1024, nullptr, true};
    ggml_context * cw = ggml_init(params);
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * weights = ggml_new_tensor_3d(cw, GGML_TYPE_NVFP4, tc.k, tc.n, tc.experts);
    ggml_tensor * scale = ggml_new_tensor_1d(cw, GGML_TYPE_F32, tc.experts);
    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.k, tc.broadcast ? 1 : tc.used, tc.tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tc.used, tc.tokens);
    ggml_tensor * input_scale = tc.calibrated ? ggml_new_tensor_1d(cw, GGML_TYPE_F32, tc.experts) : nullptr;
    ggml_tensor * out = ggml_mul_mat_id_ext(ctx, weights, input, ids, scale, input_scale);
    if (custom && !wide_bits()) {
        ggml_prec_set_src(out, GGML_PREC_Q4, 1);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);

    ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors(cw, backend);
    ggml_backend_buffer_t cb = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(wb && cb);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<uint8_t> raw;
    std::vector<float> w;
    const int input_rows = tc.broadcast ? tc.tokens : rows;
    std::vector<float> x(size_t(input_rows)*tc.k);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(float(i)*0.013f)*(i/tc.k % 5 == 2 ? 64.0f : 1.0f);
    }
    std::vector<int32_t> ids_host = make_mmid_ids(tc);
    std::vector<float> scales(tc.experts);
    for (int e = 0; e < tc.experts; ++e) {
        scales[e] = 0.25f + 0.125f*(e % 5);
    }
    std::vector<float> input_scales(tc.experts);
    if (input_scale) {
        for (int e = 0; e < tc.experts; ++e) {
            input_scales[e] = std::ldexp(1.0f, -11 + e % 5);
        }
        ggml_backend_tensor_set(input_scale, input_scales.data(), 0, input_scales.size()*sizeof(float));
    }
    if (bench) {
        ggml_backend_tensor_memset(weights, 0, 0, ggml_nbytes(weights));
    } else {
        if (model) {
            ggml_context * metadata = nullptr;
            auto * file = std::fopen(model, "rb");
            assert(file);
            auto * gguf = gguf_init_from_file_ptr(file, {true, &metadata});
            assert(gguf && metadata);
            const std::string prefix = std::string("blk.0.ffn_") + projection + "_exps.";
            auto read = [&](const char * suffix, const ggml_tensor * target, void * data) {
                const auto name = prefix + suffix;
                const auto id = gguf_find_tensor(gguf, name.c_str());
                const auto * tensor = ggml_get_tensor(metadata, name.c_str());
                assert(id >= 0 && tensor && tensor->type == target->type && ggml_are_same_shape(tensor, target));
                const auto offset = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, id);
                assert(!std::fseek(file, offset, SEEK_SET));
                assert(std::fread(data, 1, ggml_nbytes(target), file) == ggml_nbytes(target));
            };
            raw.resize(ggml_nbytes(weights));
            read("weight", weights, raw.data());
            read("scale", scale, scales.data());
            read("input_scale", input_scale, input_scales.data());
            ggml_backend_tensor_set(input_scale, input_scales.data(), 0, ggml_nbytes(input_scale));
            gguf_free(gguf);
            ggml_free(metadata);
            std::fclose(file);
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] = 0.1f*std::sin(float(i)*0.013f);
            }
        } else {
            const auto expert_weights = make_weights(tc.n, tc.k, custom);
            raw.reserve(size_t(tc.experts)*expert_weights.size());
            for (int e = 0; e < tc.experts; ++e) {
                raw.insert(raw.end(), expert_weights.begin(), expert_weights.end());
            }
        }
        w.resize(size_t(tc.experts)*tc.n*tc.k);
        ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(raw.data(), w.data(), int64_t(w.size()));
        ggml_backend_tensor_set(weights, raw.data(), 0, raw.size());
    }
    ggml_backend_tensor_set(scale, scales.data(), 0, scales.size()*sizeof(float));
    ggml_backend_tensor_set(input, x.data(), 0, x.size()*sizeof(float));
    ggml_backend_tensor_set(ids, ids_host.data(), 0, ids_host.size()*sizeof(int32_t));

    for (int i = 0; i < 3; ++i) {
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(backend);

    double us = 0.0;
    if (bench) {
        constexpr int repeats = 20;
        const auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) {
            assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        const auto end = std::chrono::steady_clock::now();
        us = std::chrono::duration<double, std::micro>(end - begin).count()/repeats;
    }

    if (!bench) {
        std::vector<float> actual(size_t(rows)*tc.n);
        ggml_backend_tensor_get(out, actual.data(), 0, actual.size()*sizeof(float));
        if (wide_bits()) {
            check_repeat(backend, graph, out, actual);
        }
        auto aref = quant_ref(x, input_rows, tc.k);
        if (wide_bits()) {
            aref.values = wide_ref(x, tc.k);
        }
        std::vector<float> fp32(model ? actual.size() : 0);
        std::vector<float> expected(actual.size(), 0.0f);
        for (int t = 0; t < tc.tokens; ++t) {
            for (int s = 0; s < tc.used; ++s) {
                const int32_t expert = ids_host[size_t(s) + size_t(tc.used)*t];
                if (expert < 0) {
                    continue;
                }
                const int arow = tc.broadcast ? t : s + tc.used*t;
                const float * av = (custom ? aref.values.data() : x.data()) + size_t(arow)*tc.k;
                quant_reference reference;
                if (input_scale && !wide_bits()) {
                    auto start = x.begin() + size_t(arow)*tc.k;
                    reference = quant_ref(std::vector<float>(start, start + tc.k), 1, tc.k, input_scales[expert]);
                    av = reference.values.data();
                }
                const float * ew = w.data() + size_t(expert)*tc.n*tc.k;
                for (int col = 0; col < tc.n; ++col) {
                    double sum = 0, original = 0;
                    for (int j = 0; j < tc.k; ++j) {
                        sum += double(av[j])*ew[size_t(col)*tc.k + j];
                        if (model) {
                            original += double(x[size_t(arow)*tc.k + j])*ew[size_t(col)*tc.k + j];
                        }
                    }
                    if (model) {
                        fp32[size_t(col) + size_t(tc.n)*(s + tc.used*t)] = float(original*scales[expert]);
                    }
                    expected[size_t(col) + size_t(tc.n)*(s + tc.used*t)] = float(sum*scales[expert]);
                }
            }
        }
        const double rel = relative_l2(actual, expected);
        if (model) {
            printf("%s FP32 relative L2=%.9g matched L2=%.9g\n", projection, relative_l2(actual, fp32), rel);
        }
        const double tolerance = custom ? 1e-5 : 0.02;
        if (!(rel < tolerance)) {
            fprintf(stderr, "MMID mismatch tokens=%d experts=%d used=%d N=%d K=%d bcast=%d skew=%d skip=%d rel=%.9g tile=%d\n",
                   tc.tokens, tc.experts, tc.used, tc.n, tc.k, tc.broadcast, tc.skew, tc.skip, rel,
                   ggml_cuda_volta_nvfp4_mmid_tile(rows, tc.experts));
            for (size_t i = 0; i < actual.size() && i < 32; ++i) {
                fprintf(stderr, "  %zu actual=%g expected=%g\n", i, actual[i], expected[i]);
            }
            for (int t = 0; t < tc.tokens; ++t) {
                fprintf(stderr, "  t=%d ids:", t);
                for (int s = 0; s < tc.used; ++s) {
                    fprintf(stderr, " %d", ids_host[size_t(s) + size_t(tc.used)*t]);
                }
                fprintf(stderr, "\n");
            }
            fflush(stderr);
        }
        assert(rel < tolerance);
        printf("MUL_MAT_ID tokens=%d experts=%d used=%d N=%d K=%d bcast=%d skew=%d skip=%d relL2=%.3g tile=%d PASS\n",
               tc.tokens, tc.experts, tc.used, tc.n, tc.k, tc.broadcast, tc.skew, tc.skip, rel,
               ggml_cuda_volta_nvfp4_mmid_tile(rows, tc.experts));
    }

    ggml_backend_buffer_free(cb);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx);
    ggml_free(cw);
    ggml_backend_free(backend);
    return us;
}

static void check_mmid_fallback() {
    run_mmid_case({128, 8, 1, 67, 192, true, false, false}, false, false);
    run_mmid_case({128, 8, 1, 67, 192, false, false, false}, false, false);
}

static void check_mmid() {
    assert(ggml_cuda_volta_nvfp4_mmid_tile(8, 8) == 8);
    assert(ggml_cuda_volta_nvfp4_mmid_tile(9, 8) == 64);
    assert(ggml_cuda_volta_nvfp4_mmid_tile(512, 8) == 64);
    assert(ggml_cuda_volta_nvfp4_mmid_tile(520, 8) == 128);
    assert(ggml_cuda_volta_nvfp4_mmid_tile(1032, 8) == 192);
    const mmid_case cases[] = {
        {  8, 2,    5, 37, 192, false, false, false},
        {  8, 2,    1, 67, 192, true,  false, false, true},
        {  8, 1,    1, 37, 192, true,  false, true },
        { 16, 4,   17, 32, 192, false, true,  true },
        {  8, 2,   64, 37, 192, false, false, false},
        {128, 8,   64, 37, 192, true,  true,  false},
        { 32, 8,   64, 64, 256, true,  true,  false, true},
        { 16, 4,  129, 64, 256, false, false, false},
        {  8, 2,  512, 64, 192, true,  false, false},
        {  8, 2, 1024, 64, 192, false, false, false},
    };
    for (const mmid_case & tc : cases) {
        run_mmid_case(tc, true, false);
    }
    if (!wide_bits()) {
        check_mmid_fallback();
    }
    printf("MUL_MAT_ID direct-load routing, scales, skew, skipped slots and tile dispatch PASS\n");
}

int main(int argc, char ** argv) {
    check_host_dispatch();
    ggml_init_params init = {1024*1024, nullptr, false};
    ggml_context * ctx = ggml_init(init);
    ggml_free(ctx);
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        printf("SKIP: CUDA unavailable: %s\n", cudaGetErrorString(err));
        return 77;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 7 || prop.minor != 0) {
        printf("SKIP: SM70 required\n");
        return 77;
    }
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    printf("%s SM%d%d SMs=%d cache=%s timing=%s\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           std::getenv("COLD_CACHE") ? std::getenv("COLD_CACHE") : "0",
           std::getenv("VOLTA_BENCH_GRAPH") ? std::getenv("VOLTA_BENCH_GRAPH") : "0");
    if (argc == 5 && (std::strcmp(argv[1], "--bench-backend") == 0 || std::strcmp(argv[1], "--bench-gemv") == 0)) {
        const int m = std::atoi(argv[2]), n = std::atoi(argv[3]), k = std::atoi(argv[4]);
        assert(m > 0 && m <= 4096 && n > 0 && n <= 16384 && k > 0 && k <= 16384 && k % 64 == 0);
        const bool gemv = std::strcmp(argv[1], "--bench-gemv") == 0;
        assert(!gemv || m == 1);
        check_backend(m, n, k, true, false, true, gemv);
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    }
    if (argc == 3 && !std::strcmp(argv[1], "--check-gemma-experts")) {
        for (const char * projection : {"down", "gate", "up"}) {
            const bool down = !std::strcmp(projection, "down");
            run_mmid_case({128, 8, 128, down ? 2816 : 704, down ? 704 : 2816, !down, false, false, true},
                          true, false, argv[2], projection);
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--check-wide")) {
        assert(wide_bits() && std::getenv("GGML_CUDA_NVFP4_VOLTA") && !std::strcmp(std::getenv("GGML_CUDA_NVFP4_VOLTA"), "1"));
        check_backend(1, 128, 192, false, false, true, true);
        check_backend(7, 67, 192);
        check_backend(37, 132, 192);
        check_backend(129, 256, 64);
        check_backend(129, 256, 192);
        check_backend(257, 132, 192, false, true);
        check_mmid();
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    }
    if (std::getenv("VOLTA_MMID_ONLY")) {
        check_mmid();
        CUDA_CHECK(cudaStreamDestroy(stream));
        printf("PASS\n");
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--check-mmid-fallback") == 0) {
        check_mmid_fallback();
        CUDA_CHECK(cudaStreamDestroy(stream));
        printf("PASS\n");
        return 0;
    }
    if (!std::getenv("VOLTA_BENCH_ONLY")) {
        check_scale_decode(stream);
        check_quant(stream);
    check_rne_midpoints(stream);
    report_activation_error();
        check_quant_shapes(stream);
        check_extreme_scales(stream);
        check_backend();
        for (int k : {64, 192, 1536, 4096, 6144}) {
            check_backend(1, 128, k, false, false, true, true);
            check_backend(1, 132, k, false, false, true, true);
        }
        check_backend(256, 256, 192, false, false, false);
        for (int m : {1, 7, 16, 32, 64, 128}) {
            check_backend(m, 128, 512);
            check_backend(m, 132, 192);
        }
        check_backend(256, 256, 192);
        check_backend(512, 128, 1536);
        check_backend(513, 132, 512, false, true);
        check_backend(129, 256, 64);
        check_backend(255, 196, 192);
        check_backend(256, 256, 384, false, true);
        check_backend(257, 260, 128, false, true);
        check_mmid();
        for (int m : {1, 2, 7, 8, 9, 16, 31, 65, 129}) {
            check_gemm(m, 67, 192, stream, false);
        }
        check_gemm(3, 64, 64, stream, false);
        check_gemm(8, 64, 1024, stream, false);
        check_gemm(1, 64, 192, stream, false);
        check_gemm(16, 64, 192, stream, false);
        check_gemm(32, 64, 192, stream, false);
        check_gemm(64, 64, 192, stream, false);
        check_gemm(128, 128, 192, stream, false);
        check_gemm(192, 128, 192, stream, false);
    }
    if (argc == 5 && std::strcmp(argv[1], "--bench") == 0) {
        const int m = std::atoi(argv[2]), n = std::atoi(argv[3]), k = std::atoi(argv[4]);
        assert(m > 0 && m <= 4096 && n > 0 && n <= 131072 && k > 0 && k <= 131072 && k % 64 == 0);
        check_gemm(m, n, k, stream, true);
    } else if (argc == 9 && (std::strcmp(argv[1], "--bench-mmid") == 0 || std::strcmp(argv[1], "--bench-mmid-fallback") == 0)) {
        mmid_case tc = {
            std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[2]), std::atoi(argv[5]), std::atoi(argv[6]),
            std::atoi(argv[7]) != 0, std::atoi(argv[8]) != 0, false,
        };
        assert(tc.experts > 0 && tc.used > 0 && tc.used <= tc.experts && tc.tokens > 0 &&
               tc.n > 0 && tc.k > 0 && tc.k % 64 == 0);
        const bool custom = std::strcmp(argv[1], "--bench-mmid") == 0;
        const double us = run_mmid_case(tc, custom, true);
        printf("MMID_PATH=%s tokens=%d experts=%d used=%d N=%d K=%d bcast=%d skew=%d tile=%d %.3f us\n",
               custom ? "direct" : "fallback", tc.tokens, tc.experts, tc.used, tc.n, tc.k,
               tc.broadcast, tc.skew, ggml_cuda_volta_nvfp4_mmid_tile(tc.tokens*tc.used, tc.experts), us);
    } else {
        assert(argc == 1);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("PASS\n");
}
