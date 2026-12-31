#pragma once

#include "ggml-opt.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

struct ggml_opt_lowbit_layout {
    int64_t padded;
    int64_t groups;
    size_t momentum_bytes;
    size_t statistic_bytes;
    int group;
};

static inline ggml_opt_lowbit_layout ggml_opt_lowbit_get_layout(int64_t n) {
    if (n <= 0 || n > std::numeric_limits<int64_t>::max() - 31 || uint64_t(n) > SIZE_MAX / sizeof(float) - 31) {
        throw std::invalid_argument("invalid BADA size");
    }
    return {(n + 31) / 32 * 32, (n + 7) / 8, size_t((n + 31) / 32) * 18, size_t((n + 7) / 8) * 2, 8};
}

static inline float ggml_opt_lowbit_read_stat(const uint8_t * data) {
    ggml_fp16_t value;
    memcpy(&value, data, sizeof(value));
    return GGML_FP16_TO_FP32(value) / 65536.0f;
}

static inline float ggml_opt_bada_random(uint32_t group, uint32_t step, uint32_t stream_id = 0) {
    uint32_t h = group + step * 2654435761u + 991u + 104729u * stream_id + 19u * 2246822519u;
    h = (h ^ (h >> 16)) * 0x7feb352du;
    h = (h ^ (h >> 15)) * 0x846ca68bu;
    h ^= h >> 16;
    return float(h >> 8) / 16777216.0f;
}

static inline void ggml_opt_lowbit_write_stat(uint8_t * data, float value, uint32_t group, uint32_t step, uint32_t stream_id = 0) {
    value += (ggml_opt_bada_random(group, step, stream_id) - .5f) * std::max(std::fabs(value) * 0x1p-10f, 0x1p-40f);
    const float scaled = std::min(65504.0f, std::max(0.0f, value * 65536.0f));
    ggml_fp16_t stored = GGML_FP32_TO_FP16(scaled);
    if (value > 0 && GGML_FP16_TO_FP32(stored) == 0) {
        stored = GGML_FP32_TO_FP16(0x1p-24f);
    }
    memcpy(data, &stored, sizeof(stored));
}

static inline float ggml_opt_bada_mean(const float * values, int count, bool square = false) {
    double sum[8] = {};
    for (int i = 0; i < count; ++i) {
        sum[i] = square ? double(values[i]) * values[i] : values[i];
    }
    for (int d = 4; d; d >>= 1) {
        for (int i = 0; i < d; ++i) {
            sum[i] += sum[i + d];
        }
    }
    return float(sum[0] / count);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static inline void ggml_opt_lowbit_step(
        const ggml_opt_lowbit_layout & layout, int64_t n, int64_t step,
        const ggml_opt_optimizer_params & params, float * weight, const float * gradient,
        uint8_t * momentum, uint8_t * statistic, uint32_t stream_id = 0) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const auto & p = params.adamw;
    if (step <= 0 || !(p.beta1 >= 0 && p.beta1 < 1) || !(p.beta2 >= 0 && p.beta2 < 1) || !(p.eps > 0) || !std::isfinite(p.alpha) || !std::isfinite(p.wd)) {
        throw std::invalid_argument("invalid BADA parameters");
    }
    const auto * traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
    const float bc1 = float(1.0 - std::pow(double(p.beta1), double(step)));
    const float bc2 = float(1.0 - std::pow(double(p.beta2), double(step)));
    const float previous_bc = step > 1 ? float(1.0 - std::pow(double(p.beta1), double(step - 1))) : 1.0f;
    const float weights[4] = {0.103085f, 0.015412f, 0.011523f, 0.008956f};
    const float powers[4] = {.5f, 1.5f, 2.0f, 1.0f};
    for (int64_t block = 0; block < layout.padded / 32; ++block) {
        float old[32], m[32] = {};
        traits->to_float(momentum + block * 18, old, 32);
        if (step % 120 == 0) {
            std::fill(old, old + 32, 0.0f);
        }
        bool safe = true;
        for (int j = 0; j < 32 && block * 32 + j < n; ++j) {
            float g = gradient[block * 32 + j];
            g = std::isfinite(g) ? g : 0.0f;
            if (p.gclip > 0) {
                g = std::clamp(g, -p.gclip, p.gclip);
            }
            const float next = p.beta1 * old[j] + (1 - p.beta1) * g;
            safe = safe && std::isfinite(g * g) && std::isfinite(next) && std::fabs(next) <= 524032.0f;
        }
        if (!safe) {
            continue;
        }
        for (int k = 0; k < 4 && block * 32 + k * 8 < n; ++k) {
            const int64_t begin = block * 32 + k * 8;
            const int count = int(std::min(int64_t(8), n - begin));
            float g[8] = {}, mh[8] = {}, previous[8] = {}, re[8], den[8] = {};
            for (int j = 0; j < count; ++j) {
                float v = gradient[begin + j];
                v = std::isfinite(v) ? v : 0.0f;
                if (p.gclip > 0) {
                    v = std::clamp(v, -p.gclip, p.gclip);
                }
                g[j] = v;
                m[k * 8 + j] = p.beta1 * old[k * 8 + j] + (1 - p.beta1) * v;
                mh[j] = m[k * 8 + j] / bc1;
                previous[j] = step > 1 ? old[k * 8 + j] / previous_bc : 0.0f;
                re[j] = 1 - weights[0] - weights[1] - weights[2] - weights[3];
            }
            const float X = ggml_opt_bada_mean(g, count, true);
            const float M = ggml_opt_bada_mean(mh, count, true);
            const int64_t group = begin / 8;
            uint8_t * state = statistic + group * 2;
            const float raw = p.beta2 * ggml_opt_lowbit_read_stat(state) + (1 - p.beta2) * (.5f * (X + M));
            ggml_opt_lowbit_write_stat(state, raw, uint32_t(group), uint32_t(step), stream_id);
            const float Vh = raw / bc2;
            const float a = std::min(1.204726f, Vh / (M + 1e-30f));
            const float residual = std::max(0.0f, Vh - a * M);
            for (int feature = 0; feature < 4; ++feature) {
                float f[8] = {};
                for (int j = 0; j < count; ++j) {
                    const float innovation = (g[j] - previous[j]) * (g[j] - previous[j]);
                    const float value = feature < 2 ? innovation : feature == 2 ? mh[j] * mh[j] : innovation / (X + previous[j] * previous[j] + 1e-20f);
                    f[j] = std::pow(std::max(value, 0.0f), powers[feature]);
                }
                const float mu = ggml_opt_bada_mean(f, count);
                for (int j = 0; j < count; ++j) {
                    re[j] += weights[feature] * (mu > 1e-30f ? f[j] / mu : 1.0f);
                }
            }
            for (int j = 0; j < count; ++j) {
                const float v = a * mh[j] * mh[j] + residual * re[j];
                den[j] = std::pow(std::max(Vh > 1e-30f ? v / Vh : 0.0f, 1e-12f), 1.009257f);
            }
            const float mu = ggml_opt_bada_mean(den, count);
            for (int j = 0; j < count; ++j) {
                float v = Vh * (mu > 1e-30f ? den[j] / mu : 0.0f);
                v = (1 - .000057f) * v + .000057f * Vh;
                const float u = mh[j] / (std::sqrt(std::max(v, 0.0f)) + p.eps);
                const float next = weight[begin + j] * (1 - p.alpha * p.wd) - p.alpha * u;
                if (std::isfinite(next)) {
                    weight[begin + j] = next;
                }
            }
        }
        traits->from_float_ref(m, momentum + block * 18, 32);
    }
}
