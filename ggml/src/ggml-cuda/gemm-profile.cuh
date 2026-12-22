#pragma once

// Collect timings outside graph capture. Read events after the graph to avoid per-node synchronization.
struct ggml_cuda_gemm_profile {
    struct span {
        cudaEvent_t start, end;
        int index, skipped;
    };
    ggml_cgraph * graph;
    std::vector<span> spans;
    int count = 0;

    explicit ggml_cuda_gemm_profile(ggml_cgraph * g) : graph(g) {
        if (g) {
            spans.resize(g->n_nodes);
            for (auto & s : spans) {
                CUDA_CHECK(cudaEventCreate(&s.start));
                CUDA_CHECK(cudaEventCreate(&s.end));
            }
        }
    }

    struct scope {
        span * s = nullptr;
        cudaStream_t stream;
        int skipped = 0;
        scope(ggml_cuda_gemm_profile & p, ggml_backend_cuda_context * ctx, int i) {
            if (p.graph) {
                s = &p.spans[p.count++];
                s->index = i;
                stream = ctx->stream();
                CUDA_CHECK(cudaEventRecord(s->start, stream));
            }
        }
        ~scope() {
            if (s) {
                s->skipped = skipped;
                CUDA_CHECK(cudaEventRecord(s->end, stream));
            }
        }
    };

    ~ggml_cuda_gemm_profile() {
        if (!graph) {
            return;
        }
        static std::atomic<int> sequence{0};
        const int id = sequence++;
        for (int j = 0; j < count; ++j) {
            auto & s = spans[j];
            CUDA_CHECK(cudaEventSynchronize(s.end));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, s.start, s.end));
            for (int i = s.index; i <= s.index + s.skipped; ++i) {
                const auto * node = graph->nodes[i];
                const auto * w = node->src[0];
                const auto * x = node->src[1];
                if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
                    fprintf(stderr, "GEMM\t%d\t%d\t%d\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%.3f\n",
                        id, s.index, s.skipped, node->name, w->name, ggml_op_name(node->op), ggml_type_name(w->type),
                        int(node->ne[1]), int(w->ne[1]), int(w->ne[0]), int(node->ne[2]), int(node->ne[3]), ms*1000);
                }
            }
        }
        for (auto & s : spans) {
            CUDA_CHECK(cudaEventDestroy(s.start));
            CUDA_CHECK(cudaEventDestroy(s.end));
        }
    }
};
