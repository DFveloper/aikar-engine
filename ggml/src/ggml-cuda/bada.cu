#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#include "bada.cuh"
#include "cpy-utils.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <type_traits>

template<bool aligned>
static __device__ float bada_hread(const uint8_t * p) {
    if constexpr (aligned) {
        return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(p)));
    }
    return __half2float(__ushort_as_half(uint16_t(p[0]) | (uint16_t(p[1]) << 8)));
}

template<bool aligned>
static __device__ void bada_hwrite(uint8_t * p, float x) {
    unsigned u = __half_as_ushort(__float2half_rn(x));
    if constexpr (aligned) {
        *reinterpret_cast<uint16_t *>(p) = uint16_t(u);
        return;
    }
    asm volatile("st.u8 [%0], %1;" :: "l"(p), "r"(u & 255u));
    asm volatile("st.u8 [%0], %1;" :: "l"(p + 1), "r"(u >> 8));
}

static __device__ float bada_random(uint32_t group, uint32_t step, uint32_t stream_id) {
    uint32_t h = group + step * 2654435761u + 991u + 104729u * stream_id + 19u * 2246822519u;
    h = (h ^ (h >> 16)) * 0x7feb352du;
    h = (h ^ (h >> 15)) * 0x846ca68bu;
    h ^= h >> 16;
    return float(h >> 8) / 16777216.0f;
}

static __device__ float bada_mean(double value, int count) {
    for (int d = 4; d; d >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, d, 8);
    }
    const float mean = float(count == 8 ? value * 0.125 : value / count);
    return __shfl_sync(0xffffffffu, mean, 0, 8);
}

template<typename index_t>
static __device__ void bada_writeback(void * dst, ggml_type type, float value, index_t pos, index_t n) {
    if (!dst) {
        return;
    }
    const int lane = threadIdx.x & 31;
    if (type == GGML_TYPE_F16) {
        if (pos < n) ((half *) dst)[pos] = ggml_cuda_cast<half>(value);
    } else if (type == GGML_TYPE_BF16) {
        if (pos < n) ((nv_bfloat16 *) dst)[pos] = ggml_cuda_cast<nv_bfloat16>(value);
    } else if (type == GGML_TYPE_F32) {
        if (pos < n) ((float *) dst)[pos] = value;
    } else if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0) {
        float amax = fabsf(value);
        for (int d = 16; d; d >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
        }
        const unsigned matches = __ballot_sync(0xffffffffu, fabsf(value) == amax);
        const int first = __clz(__brev(matches));
        const float vmax = amax > 0 ? __shfl_sync(0xffffffffu, value, first) : 0;
        const float scale = vmax / (type == GGML_TYPE_Q4_0 ? -8.0f : -128.0f);
        const float inv = scale ? 1.0f / scale : 0;
        if (type == GGML_TYPE_Q4_0) {
            auto & block = ((block_q4_0 *) dst)[pos / 32];
            // Match rounding in the copy kernel, which permits FMA.
            const int q = min(15, int(int8_t(__fmaf_rn(value, inv, 8.5f))));
            const int other = __shfl_sync(0xffffffffu, q, (lane + 16) & 31);
            if (lane == 0) block.d = scale;
            if (lane < 16) block.qs[lane] = q | (other << 4);
        } else {
            auto & block = ((block_q8_0 *) dst)[pos / 32];
            if (lane == 0) block.d = scale;
            block.qs[lane] = min(127, max(-128, int(roundf(value * inv))));
        }
    } else if (type == GGML_TYPE_NVFP4) {
        float amax = fabsf(value);
        for (int d = 8; d; d >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d, 16));
        }
        const uint8_t code = nvfp4_scale_code(__fdiv_rn(amax, 6.0f));
        const int q = nvfp4_nearest(value, ggml_cuda_ue4m3_to_fp32(code));
        const int other = __shfl_sync(0xffffffffu, q, (lane + 8) & 31);
        auto & block = ((block_nvfp4 *) dst)[pos / 64];
        const int sub = (pos % 64) / 16;
        if ((lane & 15) == 0) block.d[sub] = code;
        if ((lane & 15) < 8) block.qs[sub * 8 + (lane & 7)] = q | (other << 4);
    } else if (type == GGML_TYPE_MXFP4) {
        float amax = fabsf(value);
        for (int d = 16; d; d >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
        }
        const int exponent = amax > 0 ? int(floorf(log2f(amax))) - 2 + 127 : 0;
        const uint8_t code = max(0, min(255, exponent));
        const float scale = ggml_cuda_e8m0_to_fp32(code) * .5f;
        int q = 0;
        float error = fabsf(scale * kvalues_mxfp4[0] - value);
        for (int j = 1; j < 16; ++j) {
            const float candidate = fabsf(scale * kvalues_mxfp4[j] - value);
            if (candidate < error) {
                error = candidate;
                q = j;
            }
        }
        const int other = __shfl_sync(0xffffffffu, q, (lane + 16) & 31);
        auto & block = ((block_mxfp4 *) dst)[pos / 32];
        if (lane == 0) block.e = code;
        if (lane < 16) block.qs[lane] = q | (other << 4);
    }
}

template<bool dense_q4>
static __global__ void bada_step_kernel(
        float * w, const void * gradient, uint8_t * momentum, uint8_t * statistic,
        int64_t n64, int64_t step, float lr, float wd, float beta1, float beta2,
        float eps, float gclip, float bc1, float bc2, float previous_bc, uint32_t stream_id, const float * pars, ggml_type gradient_type, void * output, ggml_type output_type, const float * gradient_add) {
    using index_t = std::conditional_t<dense_q4, uint32_t, int64_t>;
    const index_t n = n64;
    if (pars) {
        lr = pars[0]; beta1 = pars[1]; beta2 = pars[2]; eps = pars[3]; wd = pars[4];
        bc1 = pars[5]; bc2 = pars[6]; gclip = pars[7]; previous_bc = pars[8]; step = int64_t(pars[9]);
    }
    if constexpr (dense_q4) {
        gradient_type = GGML_TYPE_F32;
        output_type = GGML_TYPE_Q4_0;
        gradient_add = nullptr;
    }
    const int lane = threadIdx.x & 31;
    const index_t block = index_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (block * 32 >= n) {
        return;
    }
    const index_t pos = block * 32 + lane;
    const index_t group = pos / 8;
    const int count = dense_q4 ? 8 : int(min(int64_t(8), int64_t(n) - int64_t(pos / 8)*8));
    const bool valid = dense_q4 || pos < n;
    uint8_t * packed = momentum + block * 18;
    const int code = (packed[2 + lane % 16] >> (lane >= 16 ? 4 : 0)) & 15;
    const float old = step % 120 == 0 ? 0.0f : bada_hread<dense_q4>(packed) * float(code - 8);
    float g = 0;
    if (valid) {
        if (gradient_type == GGML_TYPE_Q8_0) {
            const auto & q = ((const block_q8_0 *) gradient)[block];
            g = __half2float(q.d) * q.qs[lane];
        } else {
            g = ((const float *) gradient)[pos];
            if (gradient_add) {
                g += gradient_add[pos];
            }
        }
    }
    g = isfinite(g) ? g : 0.0f;
    if (gclip > 0) {
        g = fminf(gclip, fmaxf(-gclip, g));
    }
    const float m = valid ? beta1 * old + (1 - beta1) * g : 0.0f;
    const bool invalid_gradient = (__float_as_uint(g*g) & 0x7fffffffu) >= 0x7f800000u;
    const bool invalid_momentum = (__float_as_uint(m) & 0x7fffffffu) > __float_as_uint(524032.0f);
    if (__any_sync(0xffffffffu, valid && (invalid_gradient || invalid_momentum))) {
        bada_writeback(output, output_type, valid ? w[pos] : 0, pos, n);
        return;
    }
    const float mh = m / bc1;
    const float previous = step > 1 ? old / previous_bc : 0.0f;
    const float X = bada_mean(valid ? double(g) * g : 0, max(count, 1));
    const float M = bada_mean(valid ? double(mh) * mh : 0, max(count, 1));
    float raw = 0;
    if ((lane & 7) == 0 && valid) {
        raw = beta2 * (bada_hread<dense_q4>(statistic + group * 2) / 65536.0f) + (1 - beta2) * (.5f * (X + M));
        float dithered = raw + (bada_random(uint32_t(group), uint32_t(step), stream_id) - .5f) * fmaxf(fabsf(raw) * 0x1p-10f, 0x1p-40f);
        uint8_t * dst = statistic + group * 2;
        const half rounded = __float2half_rn(fminf(65504.0f, fmaxf(0.0f, dithered * 65536.0f)));
        const float stored = dithered > 0 && __half2float(rounded) == 0 ? 0x1p-24f : __half2float(rounded);
        bada_hwrite<dense_q4>(dst, stored);
    }
    raw = __shfl_sync(0xffffffffu, raw, 0, 8);
    const float Vh = raw / bc2;
    const float a = fminf(1.204726f, Vh / (M + 1e-30f));
    const float residual = fmaxf(0, Vh - a * M);
    const float weights[4] = {0.103085f, 0.015412f, 0.011523f, 0.008956f};
    const float powers[4] = {.5f, 1.5f, 2, 1};
    float re = 1 - weights[0] - weights[1] - weights[2] - weights[3];
    const float innovation = (g - previous) * (g - previous);
    for (int j = 0; j < 4; ++j) {
        float feature = j < 2 ? innovation : j == 2 ? mh * mh : innovation / (X + previous * previous + 1e-20f);
        feature = powf(fmaxf(feature, 0), powers[j]);
        const float mu = bada_mean(valid ? feature : 0, max(count, 1));
        re += weights[j] * (mu > 1e-30f ? feature / mu : 1.0f);
    }
    float den = a * mh * mh + residual * re;
    const float ratio = Vh > 1e-30f ? den / Vh : 0.0f;
    const float powered = powf(fmaxf(ratio, 1e-12f), 1.009257f);
    const float mu = bada_mean(valid ? powered : 0, max(count, 1));
    den = Vh * (mu > 1e-30f ? powered / mu : 0.0f);
    den = (1 - .000057f) * den + .000057f * Vh;
    const float u = mh / (sqrtf(fmaxf(den, 0)) + eps);
    float value = valid ? w[pos] : 0;
    if (valid) {
        const float next = value * (1 - lr * wd) - lr * u;
        if (isfinite(next)) {
            w[pos] = value = next;
        }
    }
    bada_writeback(output, output_type, value, pos, n);
    float mx = fabsf(m);
    for (int d = 16; d; d >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    }
    const unsigned matches = __ballot_sync(0xffffffffu, fabsf(m) == mx);
    const int first = __clz(__brev(matches));
    const float scale = __shfl_sync(0xffffffffu, m, first) / -8.0f;
    const float inv = scale ? 1.0f / scale : 0.0f;
    const int q = max(0, min(15, int(m * inv + 8 + .5f)));
    const int other = __shfl_sync(0xffffffffu, q, (lane + 16) & 31);
    __syncwarp();
    if (lane == 0) {
        bada_hwrite<dense_q4>(packed, scale);
    }
    if (lane < 16) {
        packed[2 + lane] = uint8_t(q | (other << 4));
    }
}

extern "C" int ggml_cuda_bada_step(
        float * w, const float * g, uint8_t * m, uint8_t * v, int64_t n, int64_t step,
        float lr, float wd, float beta1, float beta2, float eps, float gclip,
        uint32_t stream_id, cudaStream_t stream) {
    if (n <= 0 || step <= 0 || !w || !g || !m || !v || !(beta1 >= 0 && beta1 < 1) || !(beta2 >= 0 && beta2 < 1) || !(eps > 0) || !std::isfinite(lr) || !std::isfinite(wd)) {
        return int(cudaErrorInvalidValue);
    }
    float bc1 = float(1.0 - std::pow(double(beta1), double(step)));
    float bc2 = float(1.0 - std::pow(double(beta2), double(step)));
    float previous_bc = step > 1 ? float(1.0 - std::pow(double(beta1), double(step - 1))) : 1.0f;
    bada_step_kernel<false><<<unsigned((n + 127) / 128), 128, 0, stream>>>(w, g, m, v, n, step, lr, wd, beta1, beta2, eps, gclip, bc1, bc2, previous_bc, stream_id, nullptr, GGML_TYPE_F32, nullptr, GGML_TYPE_F32, nullptr);
    return int(cudaGetLastError());
}

void ggml_cuda_bada_step_graph(float * w, const void * g, uint8_t * m, uint8_t * v, int64_t n, const float * pars, cudaStream_t stream,
        ggml_type gradient_type, void * output, ggml_type output_type, const float * gradient_add) {
    if (gradient_type == GGML_TYPE_F32 && output && output_type == GGML_TYPE_Q4_0 && !gradient_add && n > 0 && n <= UINT32_MAX && n%32 == 0 &&
            (reinterpret_cast<uintptr_t>(m) | reinterpret_cast<uintptr_t>(v))%2 == 0) {
        bada_step_kernel<true><<<unsigned((n + 127) / 128), 128, 0, stream>>>(w, g, m, v, n, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, pars, gradient_type, output, output_type, gradient_add);
    } else {
        bada_step_kernel<false><<<unsigned((n + 127) / 128), 128, 0, stream>>>(w, g, m, v, n, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, pars, gradient_type, output, output_type, gradient_add);
    }
}


#endif
