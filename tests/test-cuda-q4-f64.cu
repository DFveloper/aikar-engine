#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/convert-f64.cuh"

#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        return 77;
    }
    std::vector<block_q4_0> source;
    for (unsigned bits = 0; bits < 65536; ++bits) {
        if ((bits & 0x7c00) == 0x7c00) {
            continue;
        }
        block_q4_0 block;
        const uint16_t scale = uint16_t(bits);
        std::memcpy(&block.d, &scale, sizeof(scale));
        for (int j = 0; j < 16; ++j) {
            block.qs[j] = j | ((15 - j) << 4);
        }
        source.push_back(block);
    }
    block_q4_0 * weights;
    float * reference;
    double * output;
    const size_t elements = source.size()*32;
    CUDA_CHECK(cudaMalloc(&weights, source.size()*sizeof(block_q4_0)));
    CUDA_CHECK(cudaMalloc(&reference, elements*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&output, elements*sizeof(double)));
    CUDA_CHECK(cudaMemcpy(weights, source.data(), source.size()*sizeof(block_q4_0), cudaMemcpyHostToDevice));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    for (size_t blocks : { size_t(1), size_t(7), size_t(8), size_t(9), size_t(15), size_t(16), size_t(17), source.size() }) {
        const size_t count = blocks*32;
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        ggml_get_to_fp32_cuda(GGML_TYPE_Q4_0)(weights, reference, count, stream);
        ggml_cuda_q4_0_to_fp64(weights, output, count, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < 2; ++replay) {
            CUDA_CHECK(cudaGraphLaunch(executable, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        std::vector<float> previous(count);
        std::vector<double> actual(count);
        CUDA_CHECK(cudaMemcpy(previous.data(), reference, count*sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(actual.data(), output, count*sizeof(double), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            const double expected = previous[i];
            GGML_ASSERT(std::memcmp(&expected, &actual[i], sizeof(double)) == 0);
            const auto & block = source[i/32];
            const int code = ((block.qs[i%16] >> (4*((i%32)/16))) & 15) - 8;
            uint16_t scale;
            std::memcpy(&scale, &block.d, sizeof(scale));
            const double cpu = double(ggml_fp16_to_fp32(scale))*code;
            GGML_ASSERT(cpu == actual[i]);
        }
        std::printf("Q4_0 F64 conversion: %zu blocks, CPU and legacy conversion match\n", blocks);
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(output));
    CUDA_CHECK(cudaFree(reference));
    CUDA_CHECK(cudaFree(weights));
}
