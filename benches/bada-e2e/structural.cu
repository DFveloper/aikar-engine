#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK_BENCH(call) do { const cudaError_t error = (call); if (error != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error)); std::exit(1); } } while (0)

namespace wmma = nvcuda::wmma;

constexpr int threads = 128;
constexpr int tile_m = 64;
constexpr int tile_n = 32;
constexpr int tile_k = 16;
constexpr int stride_a = 80;
constexpr int stride_b = 16;
constexpr int plane_half = stride_a*tile_k + stride_b*tile_n;

enum mode {
    compute_register,
    compute_shared,
    producer_sink,
    dequant_register,
    independent_fused,
    dequant_shared,
    pipeline_serial,
    pipeline_double,
    pipeline_unrolled,
    mode_count,
};

static const char * names[] = {
    "compute_register", "compute_shared", "producer_sink", "dequant_register",
    "independent_fused", "dequant_shared", "pipeline_serial", "pipeline_double", "pipeline_unrolled",
};

struct raw_tile {
    uint32_t lo, hi, scale;
};

struct result {
    float compute;
    uint32_t decode;
};

static __host__ __device__ raw_tile make_raw(unsigned i, unsigned seed) {
    return {0x1234567u ^ (i*747796405u + seed), 0x7654321u ^ (i*2891336453u + seed), (i + seed)%127u};
}

static __host__ __device__ void advance(raw_tile & raw) {
    raw.lo = raw.lo*1664525u + 1013904223u;
    raw.hi = raw.hi*22695477u + 1u;
    raw.scale = (raw.scale + 1u) & 127u;
}

static __device__ __forceinline__ uint2 quad(uint32_t packed) {
    const uint32_t fields = ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
    return {__byte_perm(fields, 0, 0x1504), __byte_perm(fields, 0, 0x3524)};
}

static __device__ __forceinline__ uint32_t scale_pair(uint32_t packed, half2 scale) {
    half2 value;
    memcpy(&value, &packed, sizeof(value));
    value = __hmul2(scale, value);
    memcpy(&packed, &value, sizeof(packed));
    return packed;
}

static __device__ __forceinline__ uint4 decode(raw_tile raw, unsigned tid) {
    const unsigned shift = (tid & 1)*4;
    const uint2 lo = quad(raw.lo >> shift);
    const uint2 hi = quad(raw.hi >> shift);
    const uint32_t code = raw.scale == 127 ? 0 : raw.scale & 127;
    const uint32_t bits = code*0x00800080u;
    uint32_t scaled;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(scaled) : "r"(bits), "r"(0x74007400u));
    half2 scale;
    memcpy(&scale, &scaled, sizeof(scale));
    return {scale_pair(lo.x, scale), scale_pair(lo.y, scale), scale_pair(hi.x, scale), scale_pair(hi.y, scale)};
}

static __device__ __forceinline__ void store_tile(half * a, uint4 value, unsigned tid) {
    const unsigned offset = (tid/8)*stride_a + (tid%8)*8;
    const unsigned address = __cvta_generic_to_shared(a + offset);
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(address), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w) : "memory");
}

static __global__ void initialize(raw_tile * raw, half * prepared_a, half * prepared_b, unsigned count, unsigned seed) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned block = i/threads;
    const unsigned tid = i%threads;
    const raw_tile value = make_raw(i, seed);
    raw[i] = value;
    const uint4 decoded = decode(value, tid);
    const unsigned offset = block*tile_m*tile_k + (tid/8)*tile_m + (tid%8)*8;
    *reinterpret_cast<uint4 *>(prepared_a + offset) = decoded;
    for (unsigned j = 0; j < tile_k*tile_n/threads; ++j) {
        const unsigned p = tid + j*threads;
        prepared_b[block*tile_k*tile_n + p] = __float2half_rn((int((p%tile_k + 3*(p/tile_k) + block)%13) - 6)*0.015625f);
    }
}

static __global__ void verify_decoder(float * output) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= 4096) return;
    const raw_tile raw = {(i%16)*0x11111111u, (i%16)*0x11111111u, i/16};
    const uint4 value = decode(raw, 0);
    half2 pair;
    memcpy(&pair, &value.x, sizeof(pair));
    output[i] = __half2float(__low2half(pair));
}

static __global__ void warmup_kernel(result * output) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2];
    wmma::fill_fragment(a, __float2half_rn(0.01f));
    wmma::fill_fragment(b, __float2half_rn(0.02f));
    wmma::fill_fragment(c[0], 0.0f);
    wmma::fill_fragment(c[1], 0.0f);
    #pragma unroll 1
    for (int i = 0; i < 4096; ++i) {
        wmma::mma_sync(c[0], a, b, c[0]);
        wmma::mma_sync(c[1], a, b, c[1]);
    }
    float sum = 0;
    for (int i = 0; i < c[0].num_elements; ++i) sum += c[0].x[i] + c[1].x[i];
    output[blockIdx.x*blockDim.x + threadIdx.x] = {sum, 0};
}

template<int variant>
static __global__ __launch_bounds__(128) void structural_kernel(
        const raw_tile * input, const half * prepared_a, const half * prepared_b,
        result * output, float * matrix, int iterations) {
    constexpr bool has_mma = variant == compute_register || variant == compute_shared || variant == independent_fused || variant == pipeline_serial || variant == pipeline_double || variant == pipeline_unrolled;
    constexpr bool has_shared = variant == compute_shared || variant == dequant_shared || variant == pipeline_serial || variant == pipeline_double || variant == pipeline_unrolled;
    constexpr bool has_sink = variant == producer_sink || variant == dequant_register || variant == independent_fused;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid/32;
    const unsigned index = blockIdx.x*threads + tid;
    extern __shared__ __align__(32) unsigned char workspace[];
    half * a = reinterpret_cast<half *>(workspace);
    half * b = a + stride_a*tile_k;
    raw_tile raw = {};
    if constexpr (variant != compute_register && variant != compute_shared) raw = input[index];
    uint4 checksum = {};
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    if constexpr (has_mma) {
        wmma::fill_fragment(acc[0], 0.0f);
        wmma::fill_fragment(acc[1], 0.0f);
    }
    if constexpr (variant == compute_register || variant == independent_fused) {
        wmma::load_matrix_sync(af, prepared_a + blockIdx.x*tile_m*tile_k + warp*16, tile_m);
        wmma::load_matrix_sync(bf[0], prepared_b + blockIdx.x*tile_k*tile_n, tile_k);
        wmma::load_matrix_sync(bf[1], prepared_b + blockIdx.x*tile_k*tile_n + 16*tile_k, tile_k);
    }
    if constexpr (has_shared) {
        for (unsigned i = tid; i < tile_k*tile_n; i += threads) {
            b[i] = prepared_b[blockIdx.x*tile_k*tile_n + i];
            b[i + plane_half] = b[i];
        }
        if constexpr (variant == compute_shared) {
            for (unsigned i = tid; i < tile_m*tile_k; i += threads) {
                a[(i/tile_m)*stride_a + i%tile_m] = prepared_a[blockIdx.x*tile_m*tile_k + i];
            }
        }
        if constexpr (variant == pipeline_double || variant == pipeline_unrolled) store_tile(a, decode(raw, tid), tid);
        __syncthreads();
    }
    auto mma_shared = [&](const half * source_a, const half * source_b) {
        wmma::load_matrix_sync(af, source_a + warp*16, stride_a);
        wmma::load_matrix_sync(bf[0], source_b, stride_b);
        wmma::load_matrix_sync(bf[1], source_b + 16*stride_b, stride_b);
        wmma::mma_sync(acc[0], af, bf[0], acc[0]);
        wmma::mma_sync(acc[1], af, bf[1], acc[1]);
    };
    if constexpr (variant == pipeline_unrolled) {
        int iteration = 0;
        #pragma unroll 1
        for (; iteration + 2 < iterations; iteration += 2) {
            advance(raw);
            const uint4 next0 = decode(raw, tid);
            mma_shared(a, b);
            store_tile(a + plane_half, next0, tid);
            __syncthreads();
            advance(raw);
            const uint4 next1 = decode(raw, tid);
            mma_shared(a + plane_half, b + plane_half);
            store_tile(a, next1, tid);
            __syncthreads();
        }
        if (iteration + 1 < iterations) {
            advance(raw);
            const uint4 next = decode(raw, tid);
            mma_shared(a, b);
            store_tile(a + plane_half, next, tid);
            __syncthreads();
            mma_shared(a + plane_half, b + plane_half);
        } else {
            mma_shared(a, b);
        }
        __syncthreads();
    } else {
        #pragma unroll 1
        for (int iteration = 0; iteration < iterations; ++iteration) {
            if constexpr (variant == compute_register) {
                wmma::mma_sync(acc[0], af, bf[0], acc[0]);
                wmma::mma_sync(acc[1], af, bf[1], acc[1]);
            } else if constexpr (variant == compute_shared) {
                asm volatile("" ::: "memory");
                mma_shared(a, b);
                __syncthreads();
            } else if constexpr (has_sink) {
                uint4 value;
                if constexpr (variant == producer_sink) value = {raw.lo, raw.hi, raw.scale, raw.lo ^ raw.hi};
                else value = decode(raw, tid);
                if constexpr (variant == independent_fused) {
                    wmma::mma_sync(acc[0], af, bf[0], acc[0]);
                    wmma::mma_sync(acc[1], af, bf[1], acc[1]);
                }
                checksum.x ^= value.x;
                checksum.y ^= value.y;
                checksum.z ^= value.z;
                checksum.w ^= value.w;
                advance(raw);
            } else if constexpr (variant == dequant_shared) {
                store_tile(a, decode(raw, tid), tid);
                __syncthreads();
                advance(raw);
            } else if constexpr (variant == pipeline_serial) {
                store_tile(a, decode(raw, tid), tid);
                __syncthreads();
                mma_shared(a, b);
                __syncthreads();
                advance(raw);
            } else if constexpr (variant == pipeline_double) {
                const unsigned phase = (iteration & 1)*plane_half;
                if (iteration + 1 < iterations) {
                    advance(raw);
                    const uint4 next = decode(raw, tid);
                    mma_shared(a + phase, b + phase);
                    store_tile(a + (phase ^ plane_half), next, tid);
                } else {
                    mma_shared(a + phase, b + phase);
                }
                __syncthreads();
            }
        }
    }
    float sum = 0;
    if constexpr (has_mma) {
        #pragma unroll
        for (int i = 0; i < acc[0].num_elements; ++i) sum += acc[0].x[i] + acc[1].x[i];
        if (blockIdx.x == 0) {
            wmma::store_matrix_sync(matrix + warp*16, acc[0], tile_m, wmma::mem_col_major);
            wmma::store_matrix_sync(matrix + warp*16 + 16*tile_m, acc[1], tile_m, wmma::mem_col_major);
        }
    }
    uint32_t sink = checksum.x + 3u*checksum.y + 5u*checksum.z + 7u*checksum.w;
    if constexpr (variant == dequant_shared) {
        __syncthreads();
        sink = reinterpret_cast<const uint32_t *>(a)[(tid/8)*(stride_a/2) + (tid%8)*4];
    }
    output[index] = {sum, sink};
}

static float decode_host(unsigned code, unsigned q) {
    if (code == 127) code = 0;
    code &= 127;
    static const float values[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    const unsigned exponent = code >> 3;
    const float scale = exponent ? std::ldexp(1.0f + (code & 7)*0.125f, int(exponent) - 7) : std::ldexp(float(code & 7), -9);
    return (q & 8 ? -1.0f : 1.0f)*values[q & 7]*scale*0.00390625f;
}

static uint4 decode_host(raw_tile raw, unsigned tid) {
    uint32_t words[4] = {};
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned q = ((i < 4 ? raw.lo : raw.hi) >> ((i%4)*8 + (tid & 1)*4)) & 15;
        const half value = __float2half_rn(decode_host(raw.scale, q));
        uint16_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        words[i/2] |= uint32_t(bits) << ((i%2)*16);
    }
    return {words[0], words[1], words[2], words[3]};
}

template<int variant>
static void run_mode(const raw_tile * input, const half * a, const half * b, result * output, float * matrix,
        int blocks, int iterations, int seed, int samples, int repetitions) {
    constexpr bool shared = variant == compute_shared || variant == dequant_shared || variant == pipeline_serial || variant == pipeline_double || variant == pipeline_unrolled;
    const unsigned shared_bytes = shared ? 2*plane_half*sizeof(half) : 0;
    auto launch = [&]() { structural_kernel<variant><<<blocks, threads, shared_bytes>>>(input, a, b, output, matrix, iterations); };
    launch();
    CUDA_CHECK_BENCH(cudaGetLastError());
    CUDA_CHECK_BENCH(cudaDeviceSynchronize());
    std::vector<result> actual(threads);
    CUDA_CHECK_BENCH(cudaMemcpy(actual.data(), output, threads*sizeof(result), cudaMemcpyDeviceToHost));
    if constexpr (variant == producer_sink || variant == dequant_register || variant == independent_fused) {
        for (unsigned tid = 0; tid < threads; ++tid) {
            raw_tile raw = make_raw(tid, seed);
            uint4 sum = {};
            for (int i = 0; i < iterations; ++i) {
                const uint4 value = variant == producer_sink ? uint4{raw.lo, raw.hi, raw.scale, raw.lo ^ raw.hi} : decode_host(raw, tid);
                sum.x ^= value.x; sum.y ^= value.y; sum.z ^= value.z; sum.w ^= value.w;
                advance(raw);
            }
            if ((sum.x + 3u*sum.y + 5u*sum.z + 7u*sum.w) != actual[tid].decode) {
                std::fprintf(stderr, "%s decoder mismatch lane=%u\n", names[variant], tid);
                std::exit(2);
            }
        }
    }
    if constexpr (variant == dequant_shared) {
        for (unsigned tid = 0; tid < threads; ++tid) {
            raw_tile raw = make_raw(tid, seed);
            for (int i = 1; i < iterations; ++i) advance(raw);
            if (decode_host(raw, tid).x != actual[tid].decode) {
                std::fprintf(stderr, "%s shared decoder mismatch lane=%u\n", names[variant], tid);
                std::exit(2);
            }
        }
    }
    if constexpr (variant == compute_register || variant == compute_shared || variant == independent_fused || variant == pipeline_serial || variant == pipeline_double || variant == pipeline_unrolled) {
        std::vector<float> expected(tile_m*tile_n, 0), observed(tile_m*tile_n);
        raw_tile raws[threads];
        for (unsigned tid = 0; tid < threads; ++tid) raws[tid] = make_raw(tid, seed);
        for (int iteration = 0; iteration < iterations; ++iteration) {
            float decoded[tile_m*tile_k];
            for (unsigned tid = 0; tid < threads; ++tid) {
                for (unsigned j = 0; j < 8; ++j) {
                    const auto raw = raws[tid];
                    const unsigned q = ((j < 4 ? raw.lo : raw.hi) >> ((j%4)*8 + (tid & 1)*4)) & 15;
                    decoded[(tid/8)*tile_m + (tid%8)*8 + j] = decode_host(raw.scale, q);
                }
                if constexpr (variant == pipeline_serial || variant == pipeline_double || variant == pipeline_unrolled) advance(raws[tid]);
            }
            for (unsigned n = 0; n < tile_n; ++n) {
                for (unsigned m = 0; m < tile_m; ++m) {
                    for (unsigned k = 0; k < tile_k; ++k) expected[n*tile_m + m] += decoded[k*tile_m + m]*(int((k + 3*n)%13) - 6)*0.015625f;
                }
            }
        }
        CUDA_CHECK_BENCH(cudaMemcpy(observed.data(), matrix, tile_m*tile_n*sizeof(float), cudaMemcpyDeviceToHost));
        float max_error = 0;
        for (unsigned i = 0; i < expected.size(); ++i) {
            max_error = std::max(max_error, std::fabs(observed[i] - expected[i]));
            if (!std::isfinite(observed[i]) || std::fabs(observed[i] - expected[i]) > 0.002f + 0.002f*std::fabs(expected[i])) {
                std::fprintf(stderr, "%s matrix mismatch i=%u actual=%g expected=%g\n", names[variant], i, observed[i], expected[i]);
                std::exit(2);
            }
        }
        std::printf("validation mode=%s max_abs_error=%.9g\n", names[variant], max_error);
    }
    for (int i = 0; i < 3; ++i) launch();
    CUDA_CHECK_BENCH(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CUDA_CHECK_BENCH(cudaEventCreate(&start));
    CUDA_CHECK_BENCH(cudaEventCreate(&stop));
    std::vector<float> times;
    for (int sample = 0; sample < samples; ++sample) {
        CUDA_CHECK_BENCH(cudaEventRecord(start));
        for (int i = 0; i < repetitions; ++i) launch();
        CUDA_CHECK_BENCH(cudaEventRecord(stop));
        CUDA_CHECK_BENCH(cudaEventSynchronize(stop));
        float ms;
        CUDA_CHECK_BENCH(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms*1000/repetitions);
    }
    std::sort(times.begin(), times.end());
    const float median = times[times.size()/2];
    constexpr bool has_mma = variant == compute_register || variant == compute_shared || variant == independent_fused || variant == pipeline_serial || variant == pipeline_double || variant == pipeline_unrolled;
    const double flops = has_mma ? 2.0*tile_m*tile_n*tile_k*iterations*blocks : 0;
    std::printf("result mode=%s blocks=%d threads=%d iterations=%d samples=%d repetitions=%d shared_bytes=%u min_us=%.6f median_us=%.6f max_us=%.6f tflops=%.6f\n",
        names[variant], blocks, threads, iterations, samples, repetitions, shared_bytes, times.front(), median, times.back(), flops/(median*1.0e6));
    CUDA_CHECK_BENCH(cudaEventDestroy(start));
    CUDA_CHECK_BENCH(cudaEventDestroy(stop));
}

int main(int argc, char ** argv) {
    int parameters[] = {-1, 1254, 176, 42, 7, 10, 500};
    if (argc > 8) return 1;
    for (int i = 1; i < argc; ++i) {
        char * end = nullptr;
        errno = 0;
        const long value = std::strtol(argv[i], &end, 10);
        if (errno || end == argv[i] || *end || value < INT_MIN || value > INT_MAX) return 1;
        parameters[i - 1] = int(value);
    }
    const int selected = parameters[0];
    const int blocks = parameters[1];
    const int iterations = parameters[2];
    const int seed = parameters[3];
    const int samples = parameters[4];
    const int repetitions = parameters[5];
    const int warmup_ms = parameters[6];
    if (selected < -1 || selected >= mode_count || blocks < 1 || blocks > 16384 || iterations < 1 || iterations > 4096 || samples < 1 || samples > 100 || repetitions < 1 || repetitions > 1000 || warmup_ms < 0 || warmup_ms > 10000) return 1;
    cudaDeviceProp property;
    CUDA_CHECK_BENCH(cudaGetDeviceProperties(&property, 0));
    if (property.major != 7 || property.minor != 0) { std::fprintf(stderr, "This experiment requires SM70\n"); return 1; }
    raw_tile * input;
    half * a, * b;
    result * output;
    float * matrix, * check;
    CUDA_CHECK_BENCH(cudaMalloc(&input, size_t(blocks)*threads*sizeof(raw_tile)));
    CUDA_CHECK_BENCH(cudaMalloc(&a, size_t(blocks)*tile_m*tile_k*sizeof(half)));
    CUDA_CHECK_BENCH(cudaMalloc(&b, size_t(blocks)*tile_k*tile_n*sizeof(half)));
    CUDA_CHECK_BENCH(cudaMalloc(&output, size_t(blocks)*threads*sizeof(result)));
    CUDA_CHECK_BENCH(cudaMalloc(&matrix, tile_m*tile_n*sizeof(float)));
    CUDA_CHECK_BENCH(cudaMalloc(&check, 4096*sizeof(float)));
    cudaEvent_t warm_start, warm_stop;
    CUDA_CHECK_BENCH(cudaEventCreate(&warm_start));
    CUDA_CHECK_BENCH(cudaEventCreate(&warm_stop));
    CUDA_CHECK_BENCH(cudaEventRecord(warm_start));
    float warmed_ms = 0;
    while (warmed_ms < warmup_ms) {
        for (int i = 0; i < 16; ++i) warmup_kernel<<<blocks, threads>>>(output);
        CUDA_CHECK_BENCH(cudaEventRecord(warm_stop));
        CUDA_CHECK_BENCH(cudaEventSynchronize(warm_stop));
        CUDA_CHECK_BENCH(cudaEventElapsedTime(&warmed_ms, warm_start, warm_stop));
    }
    CUDA_CHECK_BENCH(cudaEventDestroy(warm_start));
    CUDA_CHECK_BENCH(cudaEventDestroy(warm_stop));
    initialize<<<blocks, threads>>>(input, a, b, unsigned(blocks)*threads, unsigned(seed));
    verify_decoder<<<16, 256>>>(check);
    CUDA_CHECK_BENCH(cudaGetLastError());
    CUDA_CHECK_BENCH(cudaDeviceSynchronize());
    std::vector<float> decoded(4096);
    CUDA_CHECK_BENCH(cudaMemcpy(decoded.data(), check, decoded.size()*sizeof(float), cudaMemcpyDeviceToHost));
    for (unsigned i = 0; i < decoded.size(); ++i) {
        const float expected = decode_host(i/16, i%16);
        if (std::memcmp(&decoded[i], &expected, sizeof(expected)) != 0) { std::fprintf(stderr, "Exhaustive decoder mismatch at %u\n", i); return 2; }
    }
    std::printf("device=%s seed=%d warmup_ms=%.3f decoder_cases=4096 PASS\n", property.name, seed, warmed_ms);
    #define RUN_MODE(value) if (selected == -1 || selected == value) run_mode<value>(input, a, b, output, matrix, blocks, iterations, seed, samples, repetitions)
    RUN_MODE(compute_register);
    RUN_MODE(compute_shared);
    RUN_MODE(producer_sink);
    RUN_MODE(dequant_register);
    RUN_MODE(independent_fused);
    RUN_MODE(dequant_shared);
    RUN_MODE(pipeline_serial);
    RUN_MODE(pipeline_double);
    RUN_MODE(pipeline_unrolled);
    #undef RUN_MODE
    CUDA_CHECK_BENCH(cudaFree(input));
    CUDA_CHECK_BENCH(cudaFree(a));
    CUDA_CHECK_BENCH(cudaFree(b));
    CUDA_CHECK_BENCH(cudaFree(output));
    CUDA_CHECK_BENCH(cudaFree(matrix));
    CUDA_CHECK_BENCH(cudaFree(check));
    return 0;
}
