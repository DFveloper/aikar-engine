#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static bool check(ggml_backend_t backend, ggml_type type, int dim, int nq, int width, bool packed = false) {
    ggml_context_ptr ctx(ggml_init({2*1024*1024, nullptr, true}));
    const int heads = 16, nkv = dim == 512 ? 2 : 8;
    const int valid = width - 63, skip = 7, capacity = 2*width;
    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, heads, nq);
    auto * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width, nq);
    auto * paged_mask = packed ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, width/32, nq) : mask;
    auto * table = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, width/16 + 4);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_tensor * result[2], * rows[2], * data[2], * slots[2];
    for (int i = 0; i < 2; ++i) {
        data[i] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, dim*nkv, valid);
    }
    for (int paged = 0; paged < 2; ++paged) {
        rows[paged] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, width);
        slots[paged] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, valid);
        ggml_tensor * kv[2];
        // The paged cache alternates K and V planes within each physical block.
        auto * pages = paged ? ggml_new_tensor_4d(ctx.get(), type, dim*nkv, 16, 2, capacity/32) : nullptr;
        if (pages) { ggml_set_name(pages, "paged_kv_l0"); }
        const int count = paged ? capacity - 16 : capacity;
        for (int i = 0; i < 2; ++i) {
            auto * pool = pages ? ggml_view_2d(ctx.get(), pages, dim*nkv, count, pages->nb[1], i*pages->nb[2])
                                : ggml_new_tensor_2d(ctx.get(), type, dim*nkv, count);
            auto * written = ggml_set_rows(ctx.get(), pool, data[i], slots[paged]);
            if (!ggml_backend_supports_op(backend, written)) { return false; }
            ggml_build_forward_expand(graph, written);
            auto * view = ggml_reshape_3d(ctx.get(), written, dim, nkv, count);
            kv[i] = ggml_permute(ctx.get(), view, 0, 2, 1, 3);
        }
        auto * out = ggml_flash_attn_ext_rows(ctx.get(), ggml_permute(ctx.get(), q, 0, 2, 1, 3),
                kv[0], kv[1], paged ? paged_mask : mask, rows[paged], 1.0f/std::sqrt(float(dim)), 0, 0);
        if (paged) { out->src[9] = table; }
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_flash_attn_ext_set_causal(out, true);
        if (!ggml_backend_supports_op(backend, out)) { return false; }
        ggml_build_forward_expand(graph, out);
        result[paged] = out;
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buffer);
    ggml_backend_buffer_clear(buffer.get(), 0);
    std::vector<int32_t> blocks(width/16 + 4);
    blocks[0] = skip;
    blocks[1] = valid;
    blocks[2] = 65;
    for (int b = 0; b < width/16; ++b) { blocks[3 + b] = ((b*7 + 5)%(width/16))*32; }
    ggml_backend_tensor_set(table, blocks.data(), 0, ggml_nbytes(table));
    for (int paged = 0; paged < 2; ++paged) {
        std::vector<int32_t> idx(width, -1);
        for (int j = 0; j < valid; ++j) {
            const int pos = skip + (j + blocks[2])%valid;
            idx[j] = paged ? blocks[3 + pos/16] + pos%16 : j;
        }
        ggml_backend_tensor_set(rows[paged], idx.data(), 0, ggml_nbytes(rows[paged]));
        ggml_backend_tensor_set(slots[paged], idx.data(), 0, ggml_nbytes(slots[paged]));
    }
    std::vector<ggml_fp16_t> bias(width*nq, ggml_fp32_to_fp16(-INFINITY));
    for (int t = 0; t < nq; ++t) {
        const int end = valid - nq + t + 1;
        const int begin = packed && dim == 256 ? std::max(0, end - 1024) : 0;
        std::fill_n(bias.data() + width*t + begin, end - begin, 0);
    }
    ggml_backend_tensor_set(mask, bias.data(), 0, ggml_nbytes(mask));
    if (packed) {
        std::vector<uint32_t> bits(ggml_nelements(paged_mask));
        for (size_t i = 0; i < bias.size(); ++i) {
            if (bias[i]) { bits[i/32] |= 1u << (i%32); }
        }
        ggml_backend_tensor_set(paged_mask, bits.data(), 0, ggml_nbytes(paged_mask));
    }
    uint32_t seed = 42;
    for (auto * input : {q, data[0], data[1]}) {
        std::vector<float> values(ggml_nelements(input));
        for (auto & x : values) {
            seed = seed*1664525u + 1013904223u;
            x = float(seed >> 8)/8388608.0f - 1.0f;
        }
        ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    const size_t n = ggml_nelements(result[0]);
    std::vector<float> ref(n), actual(n);
    ggml_backend_tensor_get(result[0], ref.data(), 0, n*sizeof(float));
    ggml_backend_tensor_get(result[1], actual.data(), 0, n*sizeof(float));
    return std::all_of(ref.begin(), ref.end(), [](float x) { return std::isfinite(x); }) &&
           std::any_of(ref.begin(), ref.end(), [](float x) { return x != 0; }) &&
           std::memcmp(ref.data(), actual.data(), n*sizeof(float)) == 0;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_ptr backend(argc > 1 ? ggml_backend_init_by_name(argv[1], nullptr) :
            ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    if (!backend) { return argc > 1 ? 1 : 77; }
    bool passed = true;
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_F8_E4M3}) {
        for (int dim : {256, 512}) {
            // Cover both one-tile partitions and the long-context fallback.
            for (int width : {256, 1024, 1280, 8192}) {
                const int nq = width == 256 ? 128 : 1;
                const bool ok = check(backend.get(), type, dim, nq, width);
                std::printf("%s %s D=%d Q=%d KV=%d %s\n", ggml_backend_name(backend.get()), ggml_type_name(type), dim, nq, width, ok ? "PASS" : "FAIL");
                passed &= ok;
            }
            {
                const int nq = dim == 256 ? 1808 : 257;
                const int width = dim == 256 ? 3072 : 10240;
                const bool ok = check(backend.get(), type, dim, nq, width, true);
                std::printf("%s %s D=%d Q=%d KV=%d packed %s\n", ggml_backend_name(backend.get()), ggml_type_name(type), dim, nq, width, ok ? "PASS" : "FAIL");
                passed &= ok;
            }
            if (dim == 512) {
                const bool ok = check(backend.get(), type, dim, 256, 10240);
                std::printf("%s %s D=%d Q=256 KV=10240 %s\n", ggml_backend_name(backend.get()), ggml_type_name(type), dim, ok ? "PASS" : "FAIL");
                passed &= ok;
            }
        }
    }
    return passed ? 0 : 1;
}
