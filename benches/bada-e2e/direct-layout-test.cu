#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include "direct-layout.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call) do { const auto error = (call); if (error != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error)); std::exit(1); } } while (0)

static __global__ void expand(const block_nvfp4 * source, half * output, unsigned count) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto & block = source[i/64];
    const unsigned sub = (i%64)/16;
    const unsigned q = (block.qs[sub*8 + i%8] >> ((i%16)/8*4)) & 15;
    const half value = __ushort_as_half(((q & 7) << 9) | ((q & 8) << 12));
    const unsigned bits = bada_direct::scale_pair(block.d[sub]);
    half2 scale;
    memcpy(&scale, &bits, sizeof(scale));
    output[i] = __hmul(value, __low2half(scale));
}

template<bool Shuffle, bool Prefold = false>
static __global__ void audit(const uint32_t * packed, const half * reference, unsigned cols, unsigned rows, unsigned * errors) {
    const unsigned tile = blockIdx.x;
    const unsigned kt = tile%(rows/16);
    const unsigned mt = tile/(rows/16)%(cols/16);
    const unsigned expert = tile/((rows/16)*(cols/16));
    bada_direct::a_fragment actual, expected;
    if constexpr (Prefold) bada_direct::load_a_prefold(actual, packed + tile*40, threadIdx.x);
    else bada_direct::load_a<Shuffle>(actual, packed + tile*bada_direct::words_per_tile, threadIdx.x);
    nvcuda::wmma::load_matrix_sync(expected, reference + (expert*rows + kt*16)*cols + mt*16, cols);
    for (unsigned i = 0; i < actual.num_elements; ++i) {
        if (__half_as_ushort(actual.x[i]) != __half_as_ushort(expected.x[i])) atomicAdd(errors, 1u);
    }
}

static void check_shape(unsigned cols, unsigned rows, unsigned experts, bool prefold = false) {
    const unsigned elements = cols*rows*experts;
    const unsigned blocks = elements/64;
    const unsigned tiles = elements/256;
    const size_t bytes = size_t(blocks)*sizeof(block_nvfp4);
    std::vector<block_nvfp4> source(blocks), restored(blocks);
    uint32_t state = 42;
    for (unsigned i = 0; i < blocks; ++i) {
        for (unsigned j = 0; j < 4; ++j) source[i].d[j] = uint8_t(i*4 + j);
        for (auto & byte : source[i].qs) { state = state*1664525u + 1013904223u; byte = state >> 24; }
    }
    block_nvfp4 * input, * inverse;
    uint32_t * packed;
    half * decoded;
    unsigned * errors;
    CHECK(cudaMalloc(&input, bytes)); CHECK(cudaMalloc(&inverse, bytes)); CHECK(cudaMalloc(&packed, size_t(tiles)*(prefold ? 40 : 36)*sizeof(uint32_t)));
    CHECK(cudaMalloc(&decoded, size_t(elements)*sizeof(half))); CHECK(cudaMalloc(&errors, sizeof(unsigned)));
    CHECK(cudaMemcpy(input, source.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(errors, 0, sizeof(unsigned)));
    auto pack = [&]() {
        if (prefold) bada_direct::pack_prefold<<<(elements/16 + 127)/128, 128>>>(input, packed, cols, rows, elements/16);
        else bada_direct::pack<<<(elements/16 + 127)/128, 128>>>(input, packed, cols, rows, elements/16);
    };
    pack();
    if (prefold) bada_direct::restore_prefold<<<(blocks + 127)/128, 128>>>(packed, inverse, cols, rows, blocks);
    else bada_direct::restore<<<(blocks + 127)/128, 128>>>(packed, inverse, cols, rows, blocks);
    expand<<<(elements + 255)/256, 256>>>(input, decoded, elements);
    if (prefold) audit<false,true><<<tiles, 32>>>(packed, decoded, cols, rows, errors);
    else {
        audit<false><<<tiles, 32>>>(packed, decoded, cols, rows, errors);
        audit<true><<<tiles, 32>>>(packed, decoded, cols, rows, errors);
    }
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(restored.data(), inverse, bytes, cudaMemcpyDeviceToHost));
    unsigned mismatches;
    CHECK(cudaMemcpy(&mismatches, errors, sizeof(mismatches), cudaMemcpyDeviceToHost));
    if (std::memcmp(source.data(), restored.data(), bytes) || mismatches) {
        std::fprintf(stderr, "FAIL cols=%u rows=%u experts=%u fragment_mismatches=%u\n", cols, rows, experts, mismatches);
        std::exit(2);
    }
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < 10; ++i) pack();
    CHECK(cudaEventRecord(stop)); CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    std::printf("PASS cols=%u rows=%u experts=%u prefold=%d bytes=%zu roundtrip=exact fragments=exact pack_us=%.3f\n", cols, rows, experts, prefold, bytes, ms*100);
    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(input)); CHECK(cudaFree(inverse)); CHECK(cudaFree(packed)); CHECK(cudaFree(decoded)); CHECK(cudaFree(errors));
}

static void check_gradient(unsigned rows) {
    const unsigned stride1 = rows + 4;
    const unsigned stride2 = 2*stride1 + 4;
    std::vector<float> gradient(32*stride2);
    for (unsigned i = 0; i < gradient.size(); ++i) gradient[i] = (int(i%31) - 15)*0.001953125f;
    int32_t routes[64], exponents[64];
    for (unsigned i = 0; i < 64; ++i) {
        routes[i] = (i*17)%64;
        exponents[i] = i%7 == 0 ? INT_MIN : int(i%13) - 6;
    }
    int32_t expert_offsets[] = {0, 19, 19, 64};
    int32_t experts[] = {0, 2, 2, -1};
    int32_t offsets[] = {0, 19, 51, 0};
    float * input;
    int32_t * metadata;
    half * naive, * column, * k4;
    const size_t bytes = size_t(4)*rows*32*sizeof(half);
    CHECK(cudaMalloc(&input, gradient.size()*sizeof(float)));
    CHECK(cudaMalloc(&metadata, (64 + 64 + 4 + 4 + 4)*sizeof(int32_t)));
    CHECK(cudaMalloc(&naive, bytes)); CHECK(cudaMalloc(&column, bytes)); CHECK(cudaMalloc(&k4, bytes));
    CHECK(cudaMemcpy(input, gradient.data(), gradient.size()*sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(metadata, routes, sizeof(routes), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(metadata + 64, exponents, sizeof(exponents), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(metadata + 128, expert_offsets, sizeof(expert_offsets), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(metadata + 132, experts, sizeof(experts), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(metadata + 136, offsets, sizeof(offsets), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(naive, 0x55, bytes)); CHECK(cudaMemset(column, 0x55, bytes)); CHECK(cudaMemset(k4, 0x55, bytes));
    bada_direct::pack_gradient_naive<<<dim3(rows/16, 4), 128>>>(input, metadata, metadata + 128, metadata + 132, metadata + 136, metadata + 64, naive, rows, 2, stride1, stride2);
    bada_direct::pack_gradient<<<32, 128>>>(input, metadata, metadata + 128, metadata + 132, metadata + 136, metadata + 64, column, rows, 2, stride1, stride2);
    bada_direct::pack_gradient_k4<<<dim3((rows/16 + 3)/4, 4), 128>>>(input, metadata, metadata + 128, metadata + 132, metadata + 136, metadata + 64, k4, rows, 2, stride1, stride2);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> reference(bytes), actual(bytes);
    CHECK(cudaMemcpy(reference.data(), naive, bytes, cudaMemcpyDeviceToHost));
    for (const half * candidate : {column, k4}) {
        CHECK(cudaMemcpy(actual.data(), candidate, bytes, cudaMemcpyDeviceToHost));
        if (reference != actual) { std::fprintf(stderr, "Gradient mismatch rows=%u\n", rows); std::exit(2); }
    }
    std::printf("PASS gradient_rows=%u all_producers=bit_exact padded_masked_strided=1\n", rows);
    CHECK(cudaFree(input)); CHECK(cudaFree(metadata)); CHECK(cudaFree(naive)); CHECK(cudaFree(column)); CHECK(cudaFree(k4));
}

int main(int argc, char **) {
    cudaDeviceProp device;
    CHECK(cudaGetDeviceProperties(&device, 0));
    if (device.major != 7 || device.minor != 0) return 1;
    for (bool prefold : {false, true}) {
        check_shape(64, 32, 3, prefold);
        check_shape(128, 64, 3, prefold);
        check_shape(704, 64, 37, prefold);
        check_shape(2816, 704, 1, prefold);
        if (argc > 1) check_shape(704, 2816, 128, prefold);
    }
    for (unsigned rows : {16u, 32u, 64u, 704u, 2816u}) check_gradient(rows);
    return 0;
}
