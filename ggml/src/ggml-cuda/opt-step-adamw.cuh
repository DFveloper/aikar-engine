#pragma once

#include "common-context.cuh"

#define CUDA_OPT_STEP_ADAMW_BLOCK_SIZE 256

void ggml_cuda_opt_step_adamw(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
struct ggml_cuda_optimizer_event_timer {
    cudaStream_t stream;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    const char * mode;
    int64_t elements;

    ggml_cuda_optimizer_event_timer(cudaStream_t stream_, const ggml_tensor * op, bool writeback = false, bool gradient_sum = false) : stream(stream_), elements(ggml_nelements(op)) {
        static const bool enabled = std::getenv("GGML_OPT_PROFILE") != nullptr;
        mode = gradient_sum ? (writeback ? "bada_add_fused" : "bada_add") : op->src[2]->type == GGML_TYPE_Q4_0 ? (writeback ? "bada_fused" : "bada") : op->src[2]->type == GGML_TYPE_Q8_0 ? "adamw_q8_0" : "adamw";
        if (!enabled) {
            return;
        }
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        if (status != cudaStreamCaptureStatusNone) {
            return;
        }
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start, stream));
    }

    ~ggml_cuda_optimizer_event_timer() {
        if (!start) {
            return;
        }
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        fprintf(stderr, "optimizer_profile: device=cuda mode=%s elements=%lld us=%.6f\n", mode, (long long) elements, 1000.0 * ms);
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }
};
#endif
