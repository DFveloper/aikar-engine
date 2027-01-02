#include "common.h"

#include <algorithm>
#include <cstring>
#include <random>
#include <sstream>
#include <utility>


// The persistent SYCL weight reorder installs on the first small-batch mul_mat; a
// later >8-column mul_mat on the same weight goes through the fused-dequant GEMM /
// conversion routes, which must decode the reordered layout (regression test for the
// #29107 crash: the plain fused-dequant GEMM decoded standard layout unconditionally).
struct test_mul_mat_reorder_then_big_batch : public test_case {
    // lives in gemm.cpp, also when its output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type;
    const int n; // cols of the big batch
    const int m; // rows

    std::string vars() override {
        return VARS_TO_STR3(type, n, m);
    }

    test_mul_mat_reorder_then_big_batch(ggml_type type = GGML_TYPE_IQ3_S, int n = 64, int m = 64)
        : type(type), n(n), m(m) {}

    double max_nmse_err() override {
        return 5e-4; // same as test_mul_mat
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, 1*256, m);
        ggml_set_name(w, "w");

        ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1*256, 1);
        ggml_set_name(x1, "x1");

        ggml_tensor * x2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1*256, n);
        ggml_set_name(x2, "x2");

        ggml_tensor * mm1 = ggml_mul_mat(ctx, w, x1);
        ggml_set_name(mm1, "mm1");

        ggml_tensor * mm2 = ggml_mul_mat(ctx, w, x2);
        ggml_set_name(mm2, "mm2");

        // mm1 is the first source of the final ADD, so the reorder-installing
        // small-batch mul_mat is computed before the big-batch one
        return ggml_add(ctx, ggml_repeat(ctx, mm1, mm2), mm2);
    }
};

// GGML_OP_MUL_MAT
struct test_mul_mat : public test_case {
    // lives in gemm.cpp, its fused cases too
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs;  // dims 3 and 4
    const std::array<int64_t, 2> nr;  // repeat in dims 3 and 4
    const std::array<int64_t, 4> per; // permutation of dimensions
    const int64_t k_v; // size of k in memory, resulting in a non-contiguous view for k_v > k, no view for k_v == 0
    const uint32_t o; // number of outputs
    const bool src_overlap; // a and b are overlapping views of the same tensor
    const ggml_prec src0_prec;
    const int64_t m_v; // rows of a in memory, the batches of a are strided for m_v > m, no view for m_v == 0
    const int64_t pad; // bytes after the m_v rows of each batch of a, so nb[2] of a is not a multiple of nb[1]
    const size_t offset_a; // byte offset of the a view when k_v > k or m_v > m
    const bool weights; // a in a weights buffer (CUDA with PDL reads weights early)
    const int scale_gran; // weight scale granularity: 0=default, 1=per-tensor, 2=per-output-channel
    const bool scale_view;

    std::string vars() override {
        std::string s = VARS_TO_STR16(type_a, type_b, m, n, k, bs, nr, per, k_v, o, src_overlap, m_v, pad, offset_a, scale_gran, scale_view);
        if (weights) {
            s += ",weights=1";
        }
        return s + "," + VAR_TO_STR(src0_prec);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    int graph_warmup_runs() const override { return o > 1 ? 3 : 0; }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) &&
                !graph_mul_mat_hi_prec_act(gf, GGML_OP_MUL_MAT) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        // src1 may be converted to FP8 (cuBLASLt above 8 columns, Vulkan fp8 matmul at any n)
        if (type_a == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    int64_t grad_nmax() override {
        return 20000;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * n * k * bs[0] * nr[0] * bs[1] * nr[1];
    }

    test_mul_mat(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            std::array<int64_t, 4> per = {0, 1, 2, 3},
            int64_t k_v = 0, uint32_t o = 1, bool src_overlap = false, int64_t m_v = 0, int64_t pad = 0, size_t offset_a = 0, bool weights = false, int scale_gran = 0, bool scale_view = false, ggml_prec src0_prec = GGML_PREC_UNDEFINED)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), per(per), k_v(k_v), o(o), src_overlap(src_overlap), src0_prec(src0_prec), m_v(m_v), pad(pad), offset_a(offset_a), weights(weights), scale_gran(scale_gran), scale_view(scale_view) {}

    bool use_weight_context() override {
        return weights;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        return build_graph(ctx, ctx);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_context * ctx_a = weights ? ctx_weights : ctx;
        GGML_ASSERT(ctx_a);

        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * a;
        ggml_tensor * b;

        const int npermuted = (per[0] != 0) + (per[1] != 1) + (per[2] != 2) + (per[3] != 3);
        if (npermuted > 0) {
            GGML_ASSERT(npermuted == 2);
            GGML_ASSERT(k_v == 0); // not handled
            GGML_ASSERT(m_v == 0); // not handled
            GGML_ASSERT(!ggml_is_quantized(type_a) || per[0] == 0);
            GGML_ASSERT(!ggml_is_quantized(type_b) || per[0] == 0);

            // Create tensors with the permuted dimensions, then permute them back to the dimensions given by m,n,k.
            const int64_t ne_a[4] = {k, m, bs[0],       bs[1]};
            const int64_t ne_b[4] = {k, n, bs[0]*nr[0], bs[1]*nr[1]};

            a = ggml_new_tensor_4d(ctx_a, type_a, ne_a[per[0]], ne_a[per[1]], ne_a[per[2]], ne_a[per[3]]);
            b = ggml_new_tensor_4d(ctx, type_b, ne_b[per[0]], ne_b[per[1]], ne_b[per[2]], ne_b[per[3]]);
            if (!ggml_is_quantized(type_a)) {
                // with weights, a is not a param: the backends do not treat params as constant weights
                if (bs[1] == 1 && nr[1] == 1 && !weights) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");

            a = ggml_permute(ctx, a, per[0], per[1], per[2], per[3]);
            b = ggml_permute(ctx, b, per[0], per[1], per[2], per[3]);
            ggml_set_name(a, "a_permuted");
            ggml_set_name(b, "b_permuted");
        } else if (src_overlap) {
            GGML_ASSERT(type_a == type_b);
            GGML_ASSERT(k_v == 0);
            GGML_ASSERT(m_v == 0);
            GGML_ASSERT(ctx_a == ctx); // not handled: b is a view of the same tensor

            // a and b are interleaved views of the same tensor: (e.g. fused QKV in MiniMax-01)
            ggml_tensor * base = ggml_new_tensor_4d(ctx, type_a, 2*k, std::max(m, n), bs[0]*nr[0], bs[1]*nr[1]);
            ggml_set_name(base, "base");

            a = ggml_view_4d(ctx, base, k, m, bs[0],       bs[1],       base->nb[1], base->nb[2], base->nb[3], 0);
            b = ggml_view_4d(ctx, base, k, n, bs[0]*nr[0], bs[1]*nr[1], base->nb[1], base->nb[2], base->nb[3], k*ggml_type_size(type_a));
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        } else {
            const int64_t k_physical = k_v == 0 ? k : k_v;
            const int64_t m_physical = m_v == 0 ? m : m_v + (pad != 0);
            a = ggml_new_tensor_4d(ctx_a, type_a, k_physical, m_physical, bs[0], bs[1]);
            b = ggml_new_tensor_4d(ctx, type_b, k_physical, n,          bs[0]*nr[0], bs[1]*nr[1]);

            if (!ggml_is_quantized(type_a)) {
                // with weights, a is not a param: the backends do not treat params as constant weights
                if (bs[1] == 1 && nr[1] == 1 && !weights) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }

            if (k_v != 0) {
                GGML_ASSERT(k_v > k);
                GGML_ASSERT(offset_a <= ggml_row_size(type_a, k_v) - ggml_row_size(type_a, k));
                a = ggml_view_4d(ctx, a, k, m, bs[0],       bs[1],       a->nb[1], a->nb[2], a->nb[3], offset_a);
                b = ggml_view_4d(ctx, b, k, n, bs[0]*nr[0], bs[1]*nr[1], b->nb[1], b->nb[2], b->nb[3], 0);
            }
            if (m_v != 0) {
                GGML_ASSERT(m_v > m);
                GGML_ASSERT(pad < (int64_t) a->nb[1]);
                GGML_ASSERT(k_v != 0 || offset_a <= (m_v - m)*a->nb[1]);
                a = ggml_view_4d(ctx, a, k, m, bs[0], bs[1], a->nb[1], m_v*a->nb[1] + pad, a->nb[3], k_v == 0 ? offset_a : 0);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        }

        ggml_tensor * s = nullptr;
        if (scale_gran == 2) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
        } else if (scale_gran == 1 || ggml_needs_scale(type_a)) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        }
        if (s && scale_view) {
            s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, s->ne[0], s->ne[1]);
            s = ggml_view_3d(ctx, s, 1, s->ne[1], s->ne[2], s->nb[1], s->nb[2], sizeof(float));
            s = ggml_permute(ctx, s, 2, 0, 1, 3);
        }
        if (s) {
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_mul_mat_ext(ctx, a, b, s, nullptr);
        ggml_set_name(out, "out");
        if (src0_prec != GGML_PREC_UNDEFINED) {
            GGML_ASSERT(ggml_prec_set_src(out, src0_prec, 0));
        }
        for (uint32_t i = 1; i < o; ++i) {
            ggml_tensor * out2 = ggml_mul_mat_ext(ctx, a, b, s, nullptr);
            ggml_set_name(out2, "out2");
            if (src0_prec != GGML_PREC_UNDEFINED) {
                GGML_ASSERT(ggml_prec_set_src(out2, src0_prec, 0));
            }
            out = ggml_add(ctx, out, out2);
        }

        return out;
    }

    bool run_whole_graph() override { return o > 1; }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

struct test_mul_mat_mxfp8 : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (t->type != GGML_TYPE_MXFP8_E4M3 || t->view_src) {
                continue;
            }
            std::vector<uint8_t> data(ggml_nbytes(t));
            for (size_t b = 0; b < data.size() / 33; ++b) {
                for (int j = 0; j < 32; ++j) {
                    data[b*33 + j] = uint8_t((b*17 + j*13) % 127) | ((j & 1) ? 0x80 : 0);
                }
                data[b*33 + 32] = uint8_t(110 + (b*3) % 16);
            }
            ggml_backend_tensor_set(t, data.data(), 0, data.size());
        }
    }
};

// MUL_MAT with the result type set by ggml_set_compute_type, then changed by ggml_set_type if set_type is given
struct test_mul_mat_compute_type : public test_mul_mat {
    const ggml_type type_dst;
    const ggml_type set_type; // GGML_TYPE_COUNT: no ggml_set_type

    test_mul_mat_compute_type(ggml_type type_dst, ggml_type type_a, ggml_type type_b, int64_t m, int64_t n, int64_t k,
            std::array<int64_t, 2> bs = {1, 1}, std::array<int64_t, 2> nr = {1, 1}, int scale_gran = 0,
            ggml_type set_type = GGML_TYPE_COUNT, std::array<int64_t, 4> per = {0, 1, 2, 3}, int64_t k_v = 0)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr, per, k_v, 1, false, 0, 0, 0, false, scale_gran),
          type_dst(type_dst), set_type(set_type) {}

    std::string vars() override {
        std::string s = test_mul_mat::vars() + "," + VAR_TO_STR(type_dst);
        if (set_type != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(set_type);
        }
        return s;
    }

    using test_mul_mat::build_graph;
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        if (set_type != GGML_TYPE_COUNT) {
            ggml_set_type(out, set_type);
        }
        return out;
    }
};

// GGML_OP_MUL_MAT with a contiguous src0 and a src1 whose rows are strided in memory
// test_mul_mat's k_v views src0 too, which keeps a backend off its paths that need a contiguous src0
struct test_mul_mat_strided_b : public test_case {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t k_v; // row length of src1 in memory, k_v > k

    std::string vars() override {
        return VARS_TO_STR5(type_a, m, n, k, k_v);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_strided_b(ggml_type type_a = GGML_TYPE_Q4_0, int64_t m = 64, int64_t n = 4, int64_t k = 256, int64_t k_v = 512)
        : type_a(type_a), m(m), n(n), k(k), k_v(k_v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(k_v > k);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_v, n);
        b = ggml_view_2d(ctx, b, k, n, b->nb[1], 0);
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");
        return out;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// GGML_OP_MUL_MAT(_ID) with src0 and src1 views that start at an odd element, so pairs of elements are not aligned
struct test_mul_mat_odd_offset : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t offset_a; // in elements
    const int64_t offset_b; // in elements
    const bool mul_mat_id;

    static constexpr int64_t n_mats = 4;

    std::string vars() override {
        return VARS_TO_STR8(type_a, type_b, m, n, k, offset_a, offset_b, mul_mat_id);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_odd_offset(ggml_type type_a, ggml_type type_b, int64_t m, int64_t n, int64_t k,
            int64_t offset_a, int64_t offset_b, bool mul_mat_id = false)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), offset_a(offset_a), offset_b(offset_b), mul_mat_id(mul_mat_id) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t k_v = k + 8;

        ggml_tensor * a = ggml_new_tensor_3d(ctx, type_a, k_v, m, mul_mat_id ? n_mats : 1);
        a = ggml_view_3d(ctx, a, k, m, a->ne[2], a->nb[1], a->nb[2], offset_a*ggml_type_size(type_a));
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k_v, mul_mat_id ? 1 : n, mul_mat_id ? n : 1);
        b = ggml_view_3d(ctx, b, k, b->ne[1], b->ne[2], b->nb[1], b->nb[2], offset_b*ggml_type_size(type_b));
        ggml_set_name(b, "b");

        ggml_tensor * out;
        if (mul_mat_id) {
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
            ggml_set_name(ids, "ids");
            out = ggml_mul_mat_id(ctx, a, b, ids);
        } else {
            out = ggml_mul_mat(ctx, a, b);
        }
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, /*skip =*/ false);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ggml_op_name(mul_mat_id ? GGML_OP_MUL_MAT_ID : GGML_OP_MUL_MAT);
    }
};

// GGML_HINT_SRC0_IS_HADAMARD
struct test_mul_mat_hadamard : public test_mul_mat {
    const ggml_type type_dst;

    test_mul_mat_hadamard(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1},
            ggml_type type_dst = GGML_TYPE_F32)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr), type_dst(type_dst) {
            GGML_ASSERT(type_a == GGML_TYPE_F32);
        }

    std::string vars() override {
        std::string s = test_mul_mat::vars();
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        return s;
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        // Find the mul_mat op in the graph and set the hint
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_mul_mat_set_hint(t, GGML_HINT_SRC0_IS_HADAMARD);
            }
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                const int64_t n_cols = t->ne[0];
                const int64_t n_rows = ggml_nrows(t);
                std::vector<float> data(n_cols * n_rows);
                float scale = 1.0f / sqrtf((float)n_cols);
                for (int64_t r = 0; r < n_rows; r++) {
                    float * row_data = data.data() + r * n_cols;
                    for (int64_t i = 0; i < n_cols; i++) {
                        int pop = 0;
                        int64_t val = r & i;
                        while (val) {
                            pop += (val & 1);
                            val >>= 1;
                        }
                        row_data[i] = (pop % 2 == 0) ? scale : -scale;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) {
                init_tensor_uniform(t);
            }
        }
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_HADAMARD";
    }
};

// FP4 W4A8 path (GGML_PREC_Q8 on src1 disallows 4-bit activations), or with prec = GGML_PREC_Q4 the W4A4 path requested by the graph
struct test_mul_mat_w4a8 : public test_mul_mat {
    const ggml_prec prec;

    test_mul_mat_w4a8(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1},
            ggml_prec prec = GGML_PREC_Q8)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr), prec(prec) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, prec, 1);
            }
        }
        return out;
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return prec == GGML_PREC_Q4 ? "MUL_MAT_W4A4_REQ" : "MUL_MAT_W4A8";
    }
};

struct test_mul_mat_volta_mxfp4 : public test_mul_mat {
    test_mul_mat_volta_mxfp4(int m, int n, ggml_type activation)
        : test_mul_mat(GGML_TYPE_MXFP4, activation, m, n, 256, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true) {}

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        auto * out = test_mul_mat::build_graph(ctx, ctx_weights);
        ggml_prec_set_src(out, GGML_PREC_Q4, 1);
        return out;
    }

    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_VOLTA_MXFP4"; }
    double max_nmse_err() override { return 2e-2; }
    double max_nmse_err(ggml_backend_t) override { return max_nmse_err(); }
};

struct test_mul_mat_fp4_residual : public test_mul_mat {
    const bool reversed;
    const bool shared_result;
    const bool inplace;

    test_mul_mat_fp4_residual(ggml_type type, int n, bool reversed, bool shared_result = false, bool inplace = false)
        : test_mul_mat(type, GGML_TYPE_F32, 132, n, 256, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true),
          reversed(reversed), shared_result(shared_result), inplace(inplace) {}

    bool run_whole_graph() override { return true; }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        auto * mm = test_mul_mat::build_graph(ctx, ctx_weights);
        ggml_prec_set_src(mm, GGML_PREC_Q4, 1);
        auto * residual = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n);
        auto * out = inplace ? ggml_add_inplace(ctx, residual, mm) : reversed ? ggml_add(ctx, residual, mm) : ggml_add(ctx, mm, residual);
        return shared_result ? ggml_add(ctx, out, mm) : out;
    }

    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_FP4_RESIDUAL"; }
    std::string vars() override { return test_mul_mat::vars() + "," + VARS_TO_STR3(reversed, shared_result, inplace); }
    double max_nmse_err() override { return 2e-2; }
    double max_nmse_err(ggml_backend_t) override { return max_nmse_err(); }
};

// src1 GGML_PREC_BF16: the implementation may keep src1 in F32 or BF16, but must not convert it down to F16,
// which cannot hold the src1 values that the BF16 range allows
struct test_mul_mat_prec_src1_bf16 : public test_mul_mat {
    test_mul_mat_prec_src1_bf16(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, bs, nr) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_BF16, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_BF16";
    }
};

// src1 GGML_PREC_F32: the implementation can not convert src1 or the F32 src0 tiles down to F16 or TF32
struct test_mul_mat_prec_src1_f32 : public test_mul_mat {
    test_mul_mat_prec_src1_f32(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, bs, nr) {}
    double max_nmse_err() override {
        return 1e-10;
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_F32, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_F32";
    }
};

// src1 GGML_PREC_BF16 with src0 values outside the F16 range: the F32 src0 tiles must not be downcast to F16
struct test_mul_mat_prec_src1_bf16_src0 : public test_mul_mat_prec_src1_bf16 {
    test_mul_mat_prec_src1_bf16_src0(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat_prec_src1_bf16(type_a, m, n, k, bs, nr) {}
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_BF16_SRC0";
    }
};

// GGML_OP_MUL_MAT with small src0 and src1 values: the product of the scales of two quantized blocks is below the F16 normal range
struct test_mul_mat_small_values : public test_mul_mat {
    test_mul_mat_small_values(ggml_type type_a = GGML_TYPE_Q4_K, int64_t m = 64, int64_t n = 32, int64_t k = 256)
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}) {}
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -0.02f, 0.02f);
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_SMALL_VALUES";
    }
};

// FP4 native W4A4 path (default precision)
struct test_mul_mat_w4a4 : public test_mul_mat {
    test_mul_mat_w4a4(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr) {}
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_W4A4";
    }
};

// GGML_OP_MUL_MAT on a weight that an earlier mat-vec used: a backend that reorders the weight on
// its first mat-vec must compute the wider product from the reordered layout. The second input
// depends on the first product, so the mat-vec runs first.
struct test_mul_mat_reused_weight : public test_case {
    const ggml_type type_a;
    const int64_t   k;
    const int64_t   n;

    std::string vars() override {
        return VARS_TO_STR3(type_a, k, n);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * k * k * n;
    }

    test_mul_mat_reused_weight(ggml_type type_a = GGML_TYPE_Q8_0, int64_t k = 256, int64_t n = 128)
        : type_a(type_a), k(k), n(n) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type_a, k, k);
        ggml_set_name(w, "w");
        ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x1, "x1");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w, x1);
        ggml_set_name(y1, "y1");
        ggml_tensor * xn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(xn, "xn");
        // scaled down so that the shared y1 term does not hide errors in single columns
        ggml_tensor * xb = ggml_add(ctx, xn, ggml_scale(ctx, y1, 1.0f / k));
        ggml_set_name(xb, "xb");
        ggml_tensor * out = ggml_mul_mat(ctx, w, xb);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_MUL_MAT_ID
struct test_mul_mat_id : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int n_mats;
    const int n_used;
    const bool b; // broadcast b matrix
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const bool b_param;
    const float amax; // magnitude of src1
    const int64_t m_v; // rows of as in memory, the experts of as are strided for m_v > m, no view for m_v == 0
    const bool ids_offset;
    const bool skip; // set some ids to a negative value
    const int scale_gran; // weight scale granularity: 0=default, 1=per-expert scalar, 2=per-channel-per-expert, 3=per-tensor scalar
    const bool scale_view;

    std::string vars() override {
        return VARS_TO_STR15(type_a, type_b, n_mats, n_used, b, m, n, k, amax, m_v, ids_offset, b_param, skip, scale_gran, scale_view);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_maa_err() override {
        // Quantized forward activation conversion makes finite differences differ from the STE gradient.
        return b_param && ggml_is_quantized(type_a) ? 0.15 : 1e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) &&
                !graph_mul_mat_hi_prec_act(gf, GGML_OP_MUL_MAT_ID) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        // src1 may be converted to FP8 (cuBLASLt above 8 columns, Vulkan fp8 matmul at any n)
        if (type_a == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return n > 8 ? 5e-3 : 1e-4;
        }
        return max_nmse_err();
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * n_used;
    }

    test_mul_mat_id(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            int64_t m_v = 0, bool ids_offset = false, bool skip = false, int scale_gran = 0, bool scale_view = false, float amax = 1.0f, bool b_param = false)
        : type_a(type_a), type_b(type_b), n_mats(n_mats), n_used(n_used), b(b),
            m(m), n(n), k(k), b_param(b_param), amax(amax), m_v(m_v), ids_offset(ids_offset), skip(skip), scale_gran(scale_gran), scale_view(scale_view) {
            GGML_ASSERT(n_used <= n_mats);
            GGML_ASSERT(m_v == 0 || m_v > m);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        return build_graph(ctx, nullptr);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_context * ctx_as = ctx_weights ? ctx_weights : ctx;
        ggml_tensor * as = ggml_new_tensor_3d(ctx_as, type_a, k, m_v == 0 ? m : m_v, n_mats);
        if (m_v != 0) {
            as = ggml_view_3d(ctx, as, k, m, n_mats, as->nb[1], as->nb[2], 0);
        }
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats + int(ids_offset), n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats || ids_offset) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], ids_offset ? sizeof(int32_t) : 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, n);
        ggml_set_name(b, "b");
        if (b_param) {
            ggml_set_param(b);
        }

        ggml_tensor * s = nullptr;
        if (scale_gran == 3) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        } else if (scale_gran == 2) {
            s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n_mats);
        } else if (scale_gran == 1 || ggml_needs_scale(type_a)) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mats);
        }
        if (s && skip && !scale_view && scale_gran != 3) {
            const int64_t n_channels = scale_gran == 2 ? m : 1;
            ggml_tensor * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_channels, n_mats + 1);
            ggml_set_name(storage, "scale_storage");
            s = scale_gran == 2 ? ggml_view_2d(ctx, storage, m, n_mats, storage->nb[1], storage->nb[1]) :
                ggml_view_1d(ctx, storage, n_mats, sizeof(float));
        }
        if (s && scale_view) {
            s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, s->ne[0], s->ne[1]);
            s = ggml_view_3d(ctx, s, 1, s->ne[1], s->ne[2], s->nb[1], s->nb[2], sizeof(float));
            s = ggml_permute(ctx, s, 2, 0, 1, 3);
        }
        if (s) {
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_mul_mat_id_ext(ctx, as, b, ids, s, nullptr);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, skip);
        if (ggml_tensor * storage = ggml_get_tensor(ctx, "scale_storage")) {
            // A skipped expert must not read the scale row before the view.
            std::vector<float> prefix(storage->ne[0], NAN);
            ggml_backend_tensor_set(storage, prefix.data(), 0, prefix.size()*sizeof(float));
        }
        if (scale_gran == 3) {
            for (const char * name : {"as", "b"}) {
                init_tensor_uniform(ggml_get_tensor(ctx, name), 0.1f, 1.0f);
            }
            // Infinity exposes scaling of skipped zeros. A finite scale exposes repeated scaling.
            const float s = skip ? INFINITY : 4.0f;
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "s"), &s, 0, sizeof(float));
        }
    }

    void reinit_perf_iter(ggml_context * ctx) override {
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
};

// MUL_MAT_ID with the result type set by ggml_set_compute_type, then changed by ggml_set_type if set_type is given
struct test_mul_mat_id_compute_type : public test_mul_mat_id {
    const ggml_type type_dst;
    const ggml_type set_type; // GGML_TYPE_COUNT: no ggml_set_type

    test_mul_mat_id_compute_type(ggml_type type_dst, ggml_type type_a, ggml_type type_b, int n_mats, int n_used, bool b,
            int64_t m, int64_t n, int64_t k, int scale_gran = 0, ggml_type set_type = GGML_TYPE_COUNT, bool skip = false)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k, 0, false, skip, scale_gran),
          type_dst(type_dst), set_type(set_type) {}

    std::string vars() override {
        std::string s = test_mul_mat_id::vars() + "," + VAR_TO_STR(type_dst);
        if (set_type != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(set_type);
        }
        return s;
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        if (set_type != GGML_TYPE_COUNT) {
            ggml_set_type(out, set_type);
        }
        return out;
    }
};

// MUL_MAT_ID with expert ids repeated within a token's row
struct test_mul_mat_id_dup : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",dup=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        std::default_random_engine rng(1234);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = (rng() % 4 == 0) ? (int32_t) (rng() % n_mats) : 0;   // repeated ids, mostly expert 0
                    }
                    if (r == ggml_nrows(t) - 1) {
                        data[ids_offset ? 1 : 0] = n_mats - 1;
                    }
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// MUL_MAT_ID with weights beyond the f16 range (|w| up to 1e5), which a BF16 weight can hold
struct test_mul_mat_id_wide_range : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",wide_range=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "as"), -1e5f, 1e5f);
    }
};

// MUL_MAT_ID with all slots skipped, the result is all zeros
struct test_mul_mat_id_skip_all : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",skip_all=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32 && !ggml_is_view_op(t->op)) {
                std::vector<int32_t> data(ggml_nelements(t), -1);
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            }
        }
    }
};

// FP4 W4A8 path on the MoE path (GGML_PREC_Q8 on src1 disallows 4-bit activations)
struct test_mul_mat_id_w4a8 : public test_mul_mat_id {
    test_mul_mat_id_w4a8(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_Q8, 1);
            }
        }
        return out;
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_W4A8";
    }
};

// src1 GGML_PREC_BF16: the implementation may keep src1 in F32 or BF16, but must not convert it down to F16
struct test_mul_mat_id_prec_src1_bf16 : public test_mul_mat_id {
    test_mul_mat_id_prec_src1_bf16(ggml_type type_a = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, b, m, n, k) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_BF16, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                continue;
            }
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_PREC_SRC1_BF16";
    }
};

struct test_mul_mat_id_prec_src1_f32 : public test_mul_mat_id {
    test_mul_mat_id_prec_src1_f32(ggml_type type_a = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, b, m, n, k) {}
    double max_nmse_err() override {
        if (type_a == GGML_TYPE_F32 || type_a == GGML_TYPE_F16) {
            return 1e-10;
        }
        return test_mul_mat_id::max_nmse_err();
    }
    double max_nmse_err(ggml_backend_t backend) override {
        return type_a == GGML_TYPE_F8_E4M3 ? 1e-10 : test_mul_mat_id::max_nmse_err(backend);
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_F32, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                continue;
            }
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_PREC_SRC1_F32";
    }
};

// FP4 native W4A4 path on the MoE path (default precision)
struct test_mul_mat_id_w4a4 : public test_mul_mat_id {
    test_mul_mat_id_w4a4(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256,
            int64_t m_v = 0, bool ids_offset = false, bool skip = false, int scale_gran = 0,
            bool scale_view = false, float amax = 1.0f, bool b_param = false)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k, m_v, ids_offset, skip,
            scale_gran, scale_view, amax, b_param) {}
    bool use_weight_context() override { return true; }
    double max_nmse_err(ggml_backend_t backend) override {
        if (type_a == GGML_TYPE_NVFP4 && backend_has_feature(backend, "VOLTA_NVFP4")) {
            return 2e-2;
        }
        return test_mul_mat_id::max_nmse_err(backend);
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_W4A4";
    }
};

// GGML_OP_OUT_PROD
struct test_out_prod : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs; // dims 3 and 4
    const std::array<int64_t, 2> nr; // repeat in dims 3 and 4
    const bool trans_b;
    const bool view_a;

    std::string vars() override {
        return VARS_TO_STR9(type_a, type_b, m, n, k, bs, nr, trans_b, view_a);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_out_prod(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            bool trans_b = false, bool view_a = false)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), trans_b(trans_b), view_a(view_a) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type_a, m + (view_a ? 4 : 0), k, bs[0], bs[1]);
        if (view_a) {
            a = ggml_view_4d(ctx, a, m, k, bs[0], bs[1], a->nb[1], a->nb[2], a->nb[3], ggml_type_size(type_a));
        }
        ggml_set_name(a, "a");

        ggml_tensor * b;
        if (trans_b) {
            b = ggml_new_tensor_4d(ctx, type_b, k, n, bs[0]*nr[0], bs[1]*nr[1]);
            b = ggml_transpose(ctx, b);
        } else {
            b = ggml_new_tensor_4d(ctx, type_b, n, k, bs[0]*nr[0], bs[1]*nr[1]);
        }
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_out_prod(ctx, a, b);
        ggml_set_name(out, "out");

        return out;
    }
};

// mul_mat with src1 in [0, 1]: a zero-mean src1 hides errors in the zero point or the min of a quantized src0
struct test_mul_mat_pos : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1=[0,1]";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F32) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// mul_mat with 4-bit src1 requested by the graph (GGML_PREC_Q4): the FP4 W4A4 path also where the default src1 is 8-bit (CUDA few-row MMQ)
struct test_mul_mat_src1_q4 : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1_prec=q4";
    }

    double max_nmse_err(ggml_backend_t backend) override {
        if (weights && type_a == GGML_TYPE_NVFP4 && backend_has_feature(backend, "VOLTA_NVFP4")) {
            // W4A4 activation error; matched operands are tested separately.
            return 2e-2;
        }
        return test_mul_mat::max_nmse_err(backend);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_Q4, 1);
            }
        }
        return out;
    }
};

// mul_mat with 4-bit src1 and the src1 rows scaled by 1, 5, ..., 25 (period 7): with a src1 scale per row (FP4 W4A4) the scale of a wrong row changes the result.
// Period 7 does not divide the row offsets of other channels and samples for the shapes used here, so a wrong channel or sample also changes it.
struct test_mul_mat_rows_scaled : public test_mul_mat_src1_q4 {
    using test_mul_mat_src1_q4::test_mul_mat_src1_q4;

    std::string vars() override {
        return test_mul_mat_src1_q4::vars() + ",src1_rows=x1..x25";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (std::string(ggml_get_name(t)) != "b") {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] *= 1.0f + 4.0f*((int64_t) i / t->ne[0] % 7);
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }
};

// mul_mat with the default src1 precision and at most 8 columns: CUDA keeps 8-bit src1 there (MMVQ or few-row MMQ W4A8), so the W4A8 tolerance applies also on Blackwell.
// Checks that the default does not switch to 4-bit src1.
struct test_mul_mat_8bit_default : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1_prec=default_8bit";
    }

    double max_nmse_err(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        GGML_ASSERT(n <= 8);
        return test_mul_mat::max_nmse_err();
    }
};

// mul_mat with the src1 values scaled by 2^(r % 3 + u % 3), r the src1 row and u the block of 256 values in the row.
// CUDA few-row MMQ for F8_E4M3 converts src1 to F16 with a power of 2 scale per 256 values and src1 row. With these values the scales differ, so a wrong or missing scale changes the result.
struct test_mul_mat_src1_pow2 : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1=x2^(r%3+u%3)";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (std::string(ggml_get_name(t)) != "b") {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            for (size_t i = 0; i < data.size(); ++i) {
                const int64_t r = (int64_t) i / t->ne[0];
                const int64_t u = (int64_t) i % t->ne[0] / 256;
                data[i] = ldexpf(data[i], (int) (r % 3 + u % 3));
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }
};

struct test_hadamard_roundtrip : public test_mul_mat_hadamard {
    std::vector<float> input;
    explicit test_hadamard_roundtrip(int n) : test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, n, 3, n) {}
    bool run_whole_graph() override { return true; }
    std::string op_desc(ggml_tensor *) override { return "HADAMARD_ROUNDTRIP"; }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        auto * first = test_mul_mat_hadamard::build_graph(ctx, ctx_weights);
        auto * result = ggml_mul_mat(ctx, first->src[0], first);
        ggml_mul_mat_set_hint(result, GGML_HINT_SRC0_IS_HADAMARD);
        return result;
    }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_hadamard::initialize_tensors(ctx);
        input = tensor_to_float(ggml_get_tensor(ctx, "b"));
    }
    double err(const float * a, const float * b, size_t n) override {
        GGML_ASSERT(n == input.size());
        return std::max({nmse(a, b, n), nmse(a, input.data(), n), nmse(b, input.data(), n)});
    }
};

struct test_mul_mat_id_weighted_sum : public test_mul_mat_id {
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }
    const bool reference_only;
    test_mul_mat_id_weighted_sum(int64_t tokens, int64_t rows = 257, int experts = 16, int used = 8,
            bool reference_only = false) :
        test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, experts, used, false, rows, tokens, 704),
        reference_only(reference_only) {}

    std::string op_desc(ggml_tensor *) override { return reference_only ? "MOE_DOWN_REFERENCE" : "MUL_MAT_ID_WEIGHTED_SUM"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        auto * original = test_mul_mat_id::build_graph(ctx, ctx_weights);
        auto * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n);
        auto * scales = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mats);
        ggml_set_name(weights, "router_weights");
        ggml_set_name(scales, "expert_scales");
        auto * fused = ggml_mul_mat_id_weighted_sum(ctx, original->src[0], original->src[1], original->src[2], weights, scales);
        auto * selected_scales = ggml_get_rows(ctx, ggml_repeat_4d(ctx,
                ggml_reshape_3d(ctx, scales, 1, n_mats, 1), 1, n_mats, n, 1), original->src[2]);
        auto * weighted = ggml_mul(ctx, ggml_mul(ctx, original, selected_scales), weights);
        auto * reference = ggml_view_2d(ctx, weighted, m, n, weighted->nb[2], 0);
        for (int slot = 1; slot < n_used; ++slot) {
            auto * value = ggml_view_2d(ctx, weighted, m, n, weighted->nb[2], slot*weighted->nb[1]);
            reference = ggml_add(ctx, reference, value);
        }
        reference = ggml_cont(ctx, reference);
        auto * output = ggml_reshape_2d(ctx, fused, m, n);
        if (mode == MODE_PERF) return reference_only ? reference : output;
        return ggml_concat(ctx, output, reference, 0);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "router_weights"), 0.01f, 1.0f);
        init_tensor_uniform(ggml_get_tensor(ctx, "expert_scales"), 0.25f, 2.0f);
    }

    double err(const float * a, const float * b, size_t count) override {
        auto reference_error = [&](const float * values) {
            std::vector<float> fused(count/2), reference(count/2);
            for (size_t token = 0; token < size_t(n); ++token) {
                std::copy_n(values + token*2*m, m, fused.data() + token*m);
                std::copy_n(values + token*2*m + m, m, reference.data() + token*m);
            }
            return nmse(fused.data(), reference.data(), count/2);
        };
        const double local_error = std::max(reference_error(a), reference_error(b));
        if (local_error > 2e-5) {
            fprintf(stderr, "weighted expert sum differs from its backend reference: NMSE=%g\n", local_error);
            return INFINITY;
        }
        return nmse(a, b, count);
    }
};

struct test_mul_mat_id_grad : public test_mul_mat_id_dup {
    using test_mul_mat_id_dup::test_mul_mat_id_dup;

    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_ID_GRAD"; }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        auto * out = test_mul_mat_id_dup::build_graph(ctx, ctx_weights);
        ggml_set_param(out->src[0]);
        ggml_set_param(out->src[1]);
        return out;
    }
};

struct test_mul_mat_id_back : public test_mul_mat_id_dup {
    using test_mul_mat_id_dup::test_mul_mat_id_dup;

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * forward = test_mul_mat_id_dup::build_graph(ctx, ctx_weights);
        ggml_tensor * grad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, m, n_used, n);
        ggml_set_name(grad, "grad");
        ggml_tensor * out = ggml_mul_mat_id_back(ctx, forward->src[0], grad, forward->src[2]);
        ggml_set_name(out, "out_back");
        return out;
    }
};

struct test_mul_mat_id_back_nvfp4_subnormal : public test_mul_mat_id_back {
    test_mul_mat_id_back_nvfp4_subnormal() : test_mul_mat_id_back(GGML_TYPE_NVFP4, GGML_TYPE_F32, 128, 8, false, 35, 107, 704) {}
    std::string vars() override { return test_mul_mat_id_back::vars() + ",subnormal=1"; }
    double max_nmse_err() override { return 1e-10; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id_back::initialize_tensors(ctx);
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_NVFP4 && !ggml_is_view_op(t->op)) {
                const size_t block_bytes = ggml_type_size(t->type);
                std::vector<uint8_t> data(ggml_nbytes(t));
                for (size_t i = 0; i < data.size()/block_bytes; ++i) {
                    const bool first_row = (i/(t->ne[0]/64))%t->ne[1] == 0;
                    for (int j = 0; j < 4; ++j) data[i*block_bytes + j] = first_row ? j + 1 : 126;
                    for (size_t j = 4; j < block_bytes; ++j) data[i*block_bytes + j] = uint8_t(17*j);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size());
            }
            if (std::strcmp(t->name, "grad") == 0) {
                std::vector<float> data(ggml_nelements(t), 0.0f);
                for (size_t i = 0; i < data.size(); i += t->ne[0]) data[i] = 1.0f;
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            }
        }
    }
};

struct test_mul_mat_id_back_strided_grad : public test_mul_mat_id_back {
    using test_mul_mat_id_back::test_mul_mat_id_back;
    std::string vars() override { return test_mul_mat_id_back::vars() + ",grad_strided=1"; }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        auto * forward = test_mul_mat_id_dup::build_graph(ctx, ctx_weights);
        auto * grad = ggml_permute(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_used, m, n), 1, 0, 2, 3);
        ggml_set_name(grad, "grad");
        return ggml_mul_mat_id_back(ctx, forward->src[0], grad, forward->src[2]);
    }
};

struct test_mul_mat_id_back_balanced : public test_mul_mat_id_back {
    using test_mul_mat_id_back::test_mul_mat_id_back;
    std::string vars() override { return test_mul_mat_id::vars() + ",dup=0"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
    }
};

struct test_mul_mat_id_back_scaled : public test_mul_mat_id_back {
    const float gradient_scale;
    const float weight_scale;
    const bool masked;
    test_mul_mat_id_back_scaled(float gradient_scale, float weight_scale = 1.0f, bool masked = false, ggml_type type = GGML_TYPE_Q4_0, int64_t rows = 35, int64_t tokens = 129)
        : test_mul_mat_id_back(type, GGML_TYPE_F32, 37, 2, false, rows, tokens, type == GGML_TYPE_NVFP4 ? 128 : 96),
          gradient_scale(gradient_scale), weight_scale(weight_scale), masked(masked) {}
    std::string vars() override {
        std::ostringstream out;
        out << test_mul_mat_id_back::vars() << ",gradient_scale=" << gradient_scale << ",weight_scale=" << weight_scale << ",masked=" << masked;
        return out.str();
    }
    double max_nmse_err() override { return 1e-6; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id_back::initialize_tensors(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if ((t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_NVFP4) && !ggml_is_view_op(t->op)) {
                init_tensor_uniform(t, -weight_scale, weight_scale);
            }
            if (std::strcmp(t->name, "grad") != 0) continue;
            init_tensor_uniform(t, -gradient_scale, gradient_scale);
            if (masked) {
                std::vector<float> data(ggml_nelements(t));
                ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
                for (int64_t route = 0; route < t->ne[1]*t->ne[2]; ++route) {
                    if (route%4 != 0) std::fill_n(data.data() + route*t->ne[0], t->ne[0], 0.0f);
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            }
        }
    }
};

struct test_out_prod_id : public test_case {
    const int64_t cols;
    const int64_t rows;
    const int64_t n_experts;
    const int64_t n_experts_used;
    const int64_t n_tokens;
    const bool broadcast;
    const bool strided;

    std::string vars() override {
        return VARS_TO_STR5(cols, rows, n_experts, n_experts_used, n_tokens) +
            (broadcast || strided ? "," + VARS_TO_STR2(broadcast, strided) : "");
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_out_prod_id(int64_t cols = 32, int64_t rows = 24, int64_t n_experts = 8,
            int64_t n_experts_used = 4, int64_t n_tokens = 10, bool broadcast = false, bool strided = false)
        : cols(cols), rows(rows), n_experts(n_experts),
          n_experts_used(n_experts_used), n_tokens(n_tokens), broadcast(broadcast), strided(strided) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t padding = strided ? 2 : 1;
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, broadcast ? 1 : n_experts_used, n_tokens * padding);
        ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rows, n_experts_used, n_tokens * padding);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_experts_used * padding, n_tokens);
        if (strided) {
            a = ggml_view_3d(ctx, a, cols, a->ne[1], n_tokens, a->nb[1], a->nb[2] * padding, 0);
            b = ggml_view_3d(ctx, b, rows, n_experts_used, n_tokens, b->nb[1], b->nb[2] * padding, 0);
            ids = ggml_view_2d(ctx, ids, n_experts_used, n_tokens, ids->nb[1], 0);
        }
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");
        ggml_set_name(ids, "ids");

        ggml_tensor * out = ggml_out_prod_id(ctx, a, b, ids, n_experts);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                for (int64_t itok = 0; itok < n_tokens; ++itok) {
                    std::vector<int32_t> data(n_experts_used);
                    for (int64_t iexp = 0; iexp < n_experts_used; ++iexp) {
                        data[iexp] = (int32_t)((iexp + itok) % n_experts);
                    }
                    ggml_backend_tensor_set(t, data.data(), itok*t->nb[1], n_experts_used*sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

struct test_mul_mat_id_src1_pow2 : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;

    std::string vars() override {
        return test_mul_mat_id::vars() + ",src1=x2^(r%3+u%3)";
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        ggml_tensor * b = ggml_get_tensor(ctx, "b");
        GGML_ASSERT(b->type == GGML_TYPE_F32 && ggml_is_contiguous(b));
        std::vector<float> data(ggml_nelements(b));
        ggml_backend_tensor_get(b, data.data(), 0, ggml_nbytes(b));
        for (size_t i = 0; i < data.size(); ++i) {
            const int64_t r = (int64_t) i / b->ne[0];
            const int64_t u = (int64_t) i % b->ne[0] / 256;
            data[i] = ldexpf(data[i], (int) (r % 3 + u % 3));
        }
        ggml_backend_tensor_set(b, data.data(), 0, ggml_nbytes(b));
    }
};


struct test_mul_mat_vec_strided : public test_case {
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type_b;
    const int64_t m;
    const int64_t k;
    const int64_t bs;
    const int64_t nr;
    const bool permuted;
    const int64_t pad_a; // elements after each row of a
    const int64_t pad_b;

    std::string vars() override {
        return VARS_TO_STR8(type_b, m, k, bs, nr, permuted, pad_a, pad_b);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_vec_strided(ggml_type type_b, int64_t m, int64_t k, int64_t bs, int64_t nr, bool permuted, int64_t pad_a, int64_t pad_b)
        : type_b(type_b), m(m), k(k), bs(bs), nr(nr), permuted(permuted), pad_a(pad_a), pad_b(pad_b) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = permuted ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, k + pad_a, bs, m) : ggml_new_tensor_3d(ctx, GGML_TYPE_F16, k + pad_a, m, bs);
        ggml_set_name(a, "a");
        a = ggml_view_3d(ctx, a, k, a->ne[1], a->ne[2], a->nb[1], a->nb[2], 0);

        ggml_tensor * b = ggml_new_tensor_1d(ctx, type_b, (k + pad_b) * bs * nr);
        ggml_set_name(b, "b");
        const size_t nb1 = (k + pad_b) * b->nb[0];
        b = permuted ? ggml_view_3d(ctx, b, k, bs * nr, 1, nb1, nb1 * bs * nr, 0) :
                       ggml_view_3d(ctx, b, k, 1, bs * nr, nb1, nb1, 0);
        if (permuted) {
            a = ggml_permute(ctx, a, 0, 2, 1, 3);
            b = ggml_permute(ctx, b, 0, 2, 1, 3);
        }
        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");
        return out;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_VEC_STRIDED";
    }
};


struct test_mul_mat_fp8_rows : public test_case {
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type_d;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t bs;
    const int64_t n_mats;
    const bool scale_per_row;
    const bool input_scale;

    std::string vars() override {
        return VARS_TO_STR9(type_d, type_b, m, n, k, bs, n_mats, scale_per_row, input_scale);
    }

    double max_nmse_err() override {
        return 5e-3;
    }

    test_mul_mat_fp8_rows(ggml_type type_d, ggml_type type_b, int64_t m, int64_t n, int64_t k, int64_t bs = 1, int64_t n_mats = 0, bool scale_per_row = true, bool input_scale = false)
        : type_d(type_d), type_b(type_b), m(m), n(n), k(k), bs(bs), n_mats(n_mats), scale_per_row(scale_per_row), input_scale(input_scale) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_used = 2;
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, k, m, n_mats ? n_mats : bs);
        ggml_set_name(a, "a");
        ggml_tensor * b = n_mats ? ggml_new_tensor_3d(ctx, type_b, k, n_used, n) : ggml_new_tensor_3d(ctx, type_b, k, n, bs);
        ggml_set_name(b, "b");
        ggml_tensor * s = n_mats && scale_per_row ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n_mats) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, scale_per_row ? m : 1);
        ggml_set_name(s, "s");
        ggml_tensor * s_in = nullptr;
        if (input_scale) {
            s_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mats ? n_mats : 1);
            ggml_set_name(s_in, "s_in");
        }

        ggml_set_compute_type(ctx, type_d);
        ggml_tensor * out;
        if (n_mats) {
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n);
            ggml_set_name(ids, "ids");
            out = ggml_mul_mat_id_ext(ctx, a, b, ids, s, s_in);
        } else {
            out = ggml_mul_mat_ext(ctx, a, b, s, s_in);
        }
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_tensor_uniform(ggml_get_tensor(ctx, "a"));
        init_tensor_uniform(ggml_get_tensor(ctx, "s"), 0.1f, 1.0f);
        if (input_scale) {
            init_tensor_uniform(ggml_get_tensor(ctx, "s_in"), 0.04f, 0.05f);
        }
        if (n_mats) {
            init_mul_mat_id_ids(ctx, n_mats, false);
        }
        ggml_tensor * b = ggml_get_tensor(ctx, "b");
        std::default_random_engine rng(1234);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> row(k);
        std::vector<ggml_bf16_t> row_bf16(k);
        for (int64_t r = 0; r < ggml_nrows(b); r++) {
            for (float & v : row) {
                v = ldexpf(dist(rng), (int) (r % 5));
            }
            if (type_b == GGML_TYPE_BF16) {
                ggml_fp32_to_bf16_row(row.data(), row_bf16.data(), k);
                ggml_backend_tensor_set(b, row_bf16.data(), r * b->nb[1], b->nb[1]);
            } else {
                ggml_backend_tensor_set(b, row.data(), r * b->nb[1], b->nb[1]);
            }
        }
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return n_mats ? "MUL_MAT_ID_FP8_ROWS" : "MUL_MAT_FP8_ROWS";
    }
};


struct test_mul_mat_top_k : public test_case {
    const ggml_type type;
    const int dim, nv, nr, k;
    const float temperature, softcap;
    const bool ties;
    test_mul_mat_top_k(ggml_type type, int dim, int nv, int nr, int k, float temperature, float softcap, bool ties = false) :
        type(type), dim(dim), nv(nv), nr(nr), k(k), temperature(temperature), softcap(softcap), ties(ties) {}
    std::string vars() override { return VARS_TO_STR8(type, dim, nv, nr, k, temperature, softcap, ties); }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        auto * w = ggml_new_tensor_2d(ctx, type, dim, nv);
        auto * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, nr);
        ggml_set_name(h, "hidden");
        return ggml_mul_mat_top_k(ctx, w, h, k, temperature, softcap);
    }
    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);
        if (ties) {
            std::vector<float> zeros(size_t(dim)*nr, 0);
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "hidden"), zeros.data(), 0, zeros.size()*sizeof(float));
        }
    }
    double max_err() override { return 1e-6; }
    bool grad_check_supported(ggml_backend_t) override { return false; }
    double err(const float * a, const float * b, size_t n) override {
        if (n != size_t(nr)*(2*k + 3)) return test_case::err(a, b, n);
        for (int row = 0; row < nr; ++row) {
            const float * x = a + row*(2*k + 3), * y = b + row*(2*k + 3);
            std::vector<int> xi(k), yi(k);
            for (int j = 0; j < k; ++j) {
                if (!std::isfinite(x[j]) || !std::isfinite(y[j]) || x[j] < 0 || y[j] < 0 || x[j] >= nv || y[j] >= nv) return INFINITY;
                xi[j] = x[j]; yi[j] = y[j];
            }
            std::sort(xi.begin(), xi.end());
            std::sort(yi.begin(), yi.end());
            if ((ties && xi != yi) || std::adjacent_find(xi.begin(), xi.end()) != xi.end() ||
                    std::adjacent_find(yi.begin(), yi.end()) != yi.end()) return INFINITY;
            for (int side = 0; side < 2; ++side) {
                const float * u = side ? y : x, * v = side ? x : y;
                for (int j = 0; j < k; ++j) {
                    int match = 0;
                    while (match < k && v[match] != u[j]) ++match;
                    const float other = v[k + (match < k ? match : k - 1)];
                    if (std::abs(u[k + j] - other) > 1e-4f) return INFINITY;
                }
            }
            for (int j = k; j < 2*k + 3; ++j) {
                if (!std::isfinite(x[j]) || !std::isfinite(y[j]) || std::abs(x[j] - y[j]) > 1e-4f) return INFINITY;
            }
        }
        return 0;
    }
};

static const ggml_type other_types[] = {
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_TQ2_0,
    GGML_TYPE_TQ1_0,
    GGML_TYPE_PTQ1_0,
    GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
    GGML_TYPE_BF16,
};

#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif

void add_eval_cases_gemm(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (std::array<int64_t, 2> repeat : {std::array<int64_t, 2>{1, 2}, {2, 1}, {2, 2}}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4, 5, {2, 3}, repeat));
    }
    // tiny inner dimension, e.g. NemoChonk hyper-connection read [3,1], mix [3,3], write [1,3]
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int64_t k : {1, 2, 3, 5, 8}) {
            for (int64_t m : {1, 3, 16}) {
                for (int64_t n : {1, 7, 3072}) {
                    if (type_a == GGML_TYPE_BF16 && n == 1) {
                        // the CPU rounds src1 to BF16: with so few results, one that cancels to almost 0 fails the NMSE check
                        continue;
                    }
                    test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                }
            }
        }
        // many columns, the last block is not full
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3, 100003, 3, {1, 1}, {1, 1}));
    }
    // just outside the small-K limits, a strided src0 view and a broadcast
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 17, 4096, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 9, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 3, {1, 1}, {1, 1}, {0, 1, 2, 3}, 8));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 3, {2, 1}, {1, 1}));
    // weight scale, per tensor and per output channel
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 3, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran));
    }

    std::default_random_engine rng(0);
    for (ggml_type type : {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_reorder_then_big_batch(type));
    }
    // past the fused dequant GEMM's column limit the reordered weight goes through the conversion kernels
    for (ggml_type type : {GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_reorder_then_big_batch(type, 128));
    }

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 4, 128, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 32, 1, 32)); // too small (N<64)
    test_cases.emplace_back(
        new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 16384, 1, 16384));               // too big (N>8192)
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 4, 128, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 1, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 2048, 1, 2048));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 4096, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 8192, 1, 8192));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 7, 1024));  // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 1, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 2048, 1, 2048));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 4096, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 8192, 1, 8192));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 7, 1024));  // many rows

    for (int64_t n : {1, 7, 32, 128, 512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP8_E4M3, GGML_TYPE_F32, 128, n, 512, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP8_E4M3, GGML_TYPE_F32, 67, 33, 768, {2, 3}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP8_E4M3, GGML_TYPE_F32, 64, 32, 512, {1, 1}, {1, 1}, {0, 1, 2, 3}, 768));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP8_E4M3, GGML_TYPE_F32, 2048, 128, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP8_E4M3, GGML_TYPE_F32, 4, 2, false, 64, 9, 512));

    test_cases.emplace_back(new test_mul_mat_mxfp8(GGML_TYPE_MXFP8_E4M3, GGML_TYPE_F32, 68, 33, 768, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat_mxfp8(GGML_TYPE_MXFP8_E4M3, GGML_TYPE_F32, 4096, 64, 4096, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat_mxfp8(GGML_TYPE_MXFP8_E4M3, GGML_TYPE_F32, 4096, 64, 4096, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 2));

    // src1 precision: few-row paths, aligned tiles, partial tiles (K and output), broadcast batches
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        // Q8_0 requires K to be a multiple of its block size (32)
        const int64_t k_partial = type_a == GGML_TYPE_Q8_0 ? 96 : 100;
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,   8, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a, 128, 512, 512));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  67,  33, k_partial));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,  32, 256, {2, 3}, {2, 1}));
    }

    // src1 precision: same shapes with GGML_PREC_F32, which the backends must not round down to F16 or TF32
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,   8, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a, 128, 512, 512));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  67,  33, 100));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,  32, 256, {2, 3}, {2, 1}));
    }

    // src0 range: an F32 src0 must not be downcast to F16 when src1 requests BF16
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,   1, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,   8, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,  32, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32, 128, 512, 512));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  67,  33, 100));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,  32, 256, {2, 3}, {2, 1}));

    // src1 precision on the MoE path: mm_id (n >= 32) and mv_id (n < 32), broadcast and partial K
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_MXFP4}) {
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64, 512, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a, 16, 4, true,   72,  33, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  4, 2, false,  67, 100, 256));
    }

    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_MXFP4}) {
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64, 512, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a, 16, 4, true,   72,  33, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  4, 2, false,  67, 100, 256));
    }

    // FP4 activation precision (default = native W4A4, src1 GGML_PREC_Q8 = W4A8)
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32,  1, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 64, 16, 512));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32,  1, 256));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, true,  64, 16, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, true,  64, 16, 256));
    // stream-k fixup with a partial column tile
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 4, false, 32, 17, 1024));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 64, 16, 512));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));

    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int64_t n : {1, 32, 512}) {
            test_cases.emplace_back(new test_mul_mat_small_values(type_a, 64, n, 256));
        }
    }

    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        for (int64_t n : {1, 2, 4, 8, 9, 16}) {
            test_cases.emplace_back(new test_mul_mat_strided_b(type_a, 64, n, 256, 512));
        }
    }

    // small K at batch > 8, e.g. LoRA B matrices with K = rank
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int64_t k : {16, 32, 48}) {
            for (int64_t n : {9, 33, 128}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 100, n, k, {1, 1}, {1, 1}));
            }
        }
    }

    // views at an odd element offset
    for (auto [type_a, type_b] : std::vector<std::pair<ggml_type, ggml_type>>{
            {GGML_TYPE_F32, GGML_TYPE_F32}, {GGML_TYPE_F16, GGML_TYPE_F32}, {GGML_TYPE_BF16, GGML_TYPE_F32}, {GGML_TYPE_BF16, GGML_TYPE_BF16}}) {
        for (auto [offset_a, offset_b] : std::vector<std::pair<int64_t, int64_t>>{{1, 0}, {0, 1}}) {
            for (auto [m, n, k] : std::vector<std::array<int64_t, 3>>{{32, 1, 2048}, {4, 2, 2048}, {32, 12, 2048}, {512, 12, 256}}) {
                test_cases.emplace_back(new test_mul_mat_odd_offset(type_a, type_b, m, n, k, offset_a, offset_b));
            }
            test_cases.emplace_back(new test_mul_mat_odd_offset(type_a, type_b, 64, 12, 256, offset_a, offset_b, /*mul_mat_id =*/ true));
        }
    }

    // few weight rows at 2-16 columns (CUDA split-K small-M kernel): hyper-connection inject, GDN alpha/beta, MoE router shapes
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int64_t m : {4, 32, 256}) {
            for (int64_t n : {2, 9, 16}) {
                for (int64_t k : {512, 8192}) {
                    test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                }
            }
        }
        // strided weight rows (a multiple of 4 elements: MMF, which takes these on other GPUs, needs an even stride of pairs)
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 32, 12, 2048, {1, 1}, {1, 1}, {0, 1, 2, 3}, 2056));
    }
    for (int64_t n : {2, 16}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_BF16, 256, n, 2048, {1, 1}, {1, 1}));
    }

    // one column with BF16 weights (CUDA 16-byte GEMV): long and short rows, few and many rows, 1 to 8 warps per row
    for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{ {8192, 256}, {256, 8192}, {1003, 264}, {33, 2048}, {4, 8192}, {2048, 512} }) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, type_b, m, 1, k, {1, 1}, {1, 1}));
        }
        // strided weight rows, 16-byte aligned
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, type_b, 512, 1, 2048, {1, 1}, {1, 1}, {0, 1, 2, 3}, 2056));
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F8_E4M3}) {
        for (int64_t n : {1, 9}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, n, 32, 0, false, true, 3));
        }
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 9, 32, 0, true, true, 3));
    }

    for (int scale_gran : {1, 2}) {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F8_E4M3}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 1, 1, false, 32, 4, 32, 0, false, false, scale_gran));
            for (int64_t n : {1, 4}) {
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 4, false, 64, n, 256, 0, false, true, scale_gran));
            }
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 32, 4, 32, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 4, 32, 0, false, false, scale_gran, true));
            // misaligned ids view
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 9, 32, 0, true, true, scale_gran));
        }
        for (int64_t n : {1, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 32, n, 256, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran));
        }
    }
    // per-tensor weight scale applied by cuBLAS as alpha (strided batched GEMM)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 256, 64, 1024, {2, 3}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 1));

    for (int64_t n : {1, 16}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, false, 32, n, 256, 0, false, false, 0, true));
    }

#if 0
    // > 2^31-element dst (8.9 GB), about 45 GB peak memory. Too large to be enabled by default.
    // kernel_mul_mm dst offset of the last batch is past INT32_MAX: rows 0-31 use full tiles, rows 32-39 use edge tiles.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1048576, 40, 64, {1, 1}, {53, 1}));
    // CUDA mul_mat_q: > 2^31-element dst (8.9 GB), the dst offset of column tiles starting past column 8648 does not fit in 32 bits
    // (same shape class as a 248k-vocab output head with a 16k ubatch of outputs)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 248320, 8960, 32, {1, 1}, {1, 1}));

    // kernel_mul_mm_id: the index of tokens 32768-33791 does not fit in 16 bits (about 0.3 GB peak memory).
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 64, 33792, 64));
    // kernel_mul_mm_id: > 2^31-element dst (8.7 GB), about 45 GB peak memory. Tokens 32514+ have a dst offset past INT32_MAX, tokens 32768+ also need a 32-bit token index.
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 8, false, 8256, 32832, 64));
    // CUDA mul_mat_f_ids: 160 F16 experts of 4096 x 7168 (9.4 GB), about 36 GB peak memory. Experts 147-159 start past INT32_MAX half2 values, 32 tokens x 8 random experts.
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 160, 8, true, 4096, 32, 7168));
#endif

#if 0
    // > 4GB A matrix. Too slow to be enabled by default.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16,  900000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000, 96, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  1, 2592, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 2, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 1, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 1, 5120, {128, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 512, 5120, {128, 1}, {1, 1}));
#endif

    for (ggml_type type_a : all_types) {
        for (int i = 1; i < 10; ++i) {
            test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  i, 1*256, { 1,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 12,  i, 2*256, { 2,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 11,  i, 3*256, { 1,  3}, {5, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 13,  i, 4*256, { 2,  3}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 17,  i, 31*256, { 4,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 18,  i, 32*256, { 1,  1}, {8, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 19,  i, 33*256, { 1,  1}, {1, 1}));
        }
        // mat-vec shaders split k across lanes and loop over the blocks in strides. k must be
        // long enough that the loop wraps, else the stride is never exercised
        test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  1, 16*256, { 1,  1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  8, 16*256, { 1,  1}, {1, 1}));
    }

    // Multi-column MMVQ coverage for the Q4_K and IQ4 weight-reuse paths and a Q5_K control.
    for (ggml_type type_a : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
        for (int n = 1; n <= 8; ++n) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4096, n, 1024, { 1, 1 }, { 1, 1 }));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1023, n, 4096, { 1, 1 }, { 1, 1 }));
        }
    }

    // The SYCL backend picks between one and two output rows per subgroup by row count when there
    // are two destination columns (Q4_K_MMVQ_ROW_PAIR_MIN_NROWS in ggml-sycl/mmvq.cpp). Cover both
    // sides of that boundary, including an odd row count above it for the row-pair tail.
    for (int64_t m : {6271, 6272, 6273}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, m, 2, 1024, { 1, 1 }, { 1, 1 }));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP4, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));


    // m == 1, with n on both sides of MMVF_MAX_BATCH_SIZE (8): mmvf below, operand swap above
    for (int64_t n : {1, 7, 8, 9, 16, 127, 128, 511, 512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1, n, 2048, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 512, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1, 512, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 509, 2051, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1, 509, 2051, {1, 1}, {1, 1}));
    // f32 -> f16 convert of src1 with a launch range past INT_MAX (qwen4 PLE conv shape, n_tokens = 2048)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 2048, 4, {8192, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 4, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 4, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 65, 13, 33, {1, 1}, {2, 1}));

    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (int64_t n : {1, 8, 32}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_BF16, 64, n, 256, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_BF16, 2880, 32, 2880, {1, 1}, {1, 1}));
    }

    // FP8 views with an odd byte offset must use the cuBLAS fallback instead of MMVF.
    for (int n : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 2, n, 64, {1, 1}, {1, 1}, {0, 1, 2, 3}, 66, 1, false, 0, 0, 1));
    }
    // Native FP8 cuBLASLt requires 16-byte alignment, including each batch pointer.
    for (size_t offset_a : {1, 2, 4, 16}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 16, 64, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 17, 0, offset_a));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 16, 64, {2, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 17, 4));
    // scaled weights sliced out of a larger tensor
    for (ggml_type type : {GGML_TYPE_F8_E4M3, GGML_TYPE_NVFP4}) {
        for (int scale_gran : {1, 2}) {
            for (int64_t n : {1, 16}) {
                for (int64_t bs : {1, 2}) {
                    test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 16, n, 64, {bs, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 20, 0, 3*ggml_row_size(type, 64), false, scale_gran));
                }
            }
        }
    }

    // testing very large N
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 16, 2105344, 32, {1, 1}, {1, 1}));

#if 0
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 16, 8400000, 32, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 8400000, 32, {1, 1}, {1, 1}));
    // same shapes with a repeat in dim 3
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 16, 8400000, 32, {1, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 8400000, 32, {1, 1}, {2, 1}));
#endif

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 31, 509, 2051, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3500, 3, 2816, {1, 1}, {1, 1}));

    // a few rows of a few columns against many rows, batched (the weighted sum over the depth states of Inkling 2)
    for (int64_t m : {1, 3, 8, 33}) {
        for (int64_t k : {2, 5, 24, 31}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, m, 2304, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, m, 97, k, {7, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, m, 33, k, {2, 3}, {2, 1}));
        }
    }
    // K up to 8 and M up to 16, and 9 and 17, just past the Vulkan small-K limits
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3}) {
        for (int64_t k : {1, 3, 4, 7, 8, 9}) {
            for (int64_t m : {1, 3, 16, 17}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 4099, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {2, 3}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {1, 2}, {2, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {1, 1}, {2, 3}));
            }
        }
        // non-contiguous: permuted dims, rows wider than K; then a weight scale per row of A
        for (int64_t k : {3, 8, 9}) {
            for (int64_t m : {3, 17}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {3, 2}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {1, 1}, {2, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {2, 1}, {1, 1}, {0, 1, 2, 3}, k + 5));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 2));
            }
        }
    }
    // more elements of D than 65535 workgroups of 256 invocations cover
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 16, 1048577, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 32, 509, 2112, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 32, 509, 2112, {1, 1}, {1, 1}));

    // few src1 rows (speculative verify): odd m, a single K block, long K, every tile width, broadcast batches
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{40, 32}, {100, 96}, {1000, 5120}, {3000, 1024}, {6144, 5120}, {17408, 512}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 64, n, 256, {3, 2}, {2, 1}));
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
                                 GGML_TYPE_Q8_0, GGML_TYPE_Q1_0, GGML_TYPE_Q2_0, GGML_TYPE_MXFP4, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                                 GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_TQ2_0,
                                 GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                                 GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 48,  n, 2560, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3000, n, 512,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4100, n, 256,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 64,  n, 256,  {3, 2}, {2, 1}));
            // a K that is not a multiple of the 64-weight chunk takes the other kernels
            if (96 % ggml_blck_size(type_a) == 0) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 100, n, 96, {1, 1}, {1, 1}));
            }
        }
        // the widest tiles with two src1 tiles, and src1 rows padded in memory
        for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 8192, n, 512,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 1280));
        }
        // a src1 with a nonzero mean, for the zero points and mins of quantized src0 types
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) {
            test_cases.emplace_back(new test_mul_mat_pos(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}));
        }
    }
    // CUDA few-row MMQ: 1-3 column groups, 32-row tiles (6170 rows), K = 18 units (uneven over the warps) and 9 units (one unit per ring stage)
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
        for (int64_t k : {4608, 2304}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000,  8, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 6170, 13, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, 21, k, {1, 1}, {1, 1}));
        }
        // MUL_MAT_ID: K = 8 units (the warps split K, broadcast src1), K = 2 units (the warps split the rows, more than 8 tokens per expert, unaligned experts)
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, true,   72, 13, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32,  4, 2, false, 202, 24,  512));
    }
    // MXFP4 3 column groups (17-24 columns) and BF16 src1 with few-row MMQ (on Blackwell W4A8 exercises ncg=3)
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32,  1000, 21, 4608));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_BF16, 1000, 13, 2304));
    test_cases.emplace_back(new test_mul_mat     (GGML_TYPE_MXFP4, GGML_TYPE_F32,    64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat_id  (GGML_TYPE_MXFP4, GGML_TYPE_BF16,   16,  4, true, 72, 13, 2048));
    // Metal k-quant expert mat-vec: 4 rows a simdgroup, and two row groups a simdgroup for q5_K rows of 512 inputs; partial row groups (202 rows)
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) {
        for (int64_t k : {512, 1024, 2048}) {
            for (int n : {1, 3, 8}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, false, 202, n, k));
            }
        }
    }
    // permuted and broadcast src0/src1 for the 2 byte aligned types
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K,  GGML_TYPE_F32, 64, 13, 2304, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K,  GGML_TYPE_F32, 63,  5, 2304, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q3_K,  GGML_TYPE_F32, 64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 63,  5, 4608, {3, 2}, {2, 2}));
    // partial column group, broadcast, padded rows, src1 in [0, 1], src0 in a weights buffer
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000,  5, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat_pos(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat_pos(GGML_TYPE_Q5_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 1000, 21, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // CUDA few-row MMQ for MUL_MAT_ID: strided experts, more than 32 experts
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32,  16, 4, true,  72, 13, 2048, 80));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 8, false, 72, 16, 2048));
    for (int m : {128, 132, 256}) {
        for (int n : {1, 7, 128, 129, 512}) {
            for (ggml_type activation : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                test_cases.emplace_back(new test_mul_mat_volta_mxfp4(m, n, activation));
            }
        }
    }
    for (ggml_type type : {GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
        for (int n : {128, 129, 512}) {
            for (bool reversed : {false, true}) {
                for (bool shared : {false, true}) {
                    test_cases.emplace_back(new test_mul_mat_fp4_residual(type, n, reversed, shared));
                }
            }
        }
    }
    for (ggml_type type : {GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
        test_cases.emplace_back(new test_mul_mat_fp4_residual(type, 512, true, false, true));
    }
    // CUDA few-row MMQ for NVFP4 (also in the loop above): 8-bit src1 (by default and with GGML_PREC_Q8) from 7 tokens (DGX Spark: 9),
    // 4-bit src1 only with GGML_PREC_Q4, from 6 tokens (DGX Spark: 8), K = 8 units and not a multiple of 256
    for (int64_t n : {7, 8, 9, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 4608));
        if (n <= 8) {
            test_cases.emplace_back(new test_mul_mat_8bit_default(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 2048, {1, 1}, {1, 1}));
        } else {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 2048, {1, 1}, {1, 1}));
        }
    }
    for (int64_t n : {6, 8, 9, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}, GGML_PREC_Q4));
    }
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 21, 2304));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000,  8, 4160));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    // 4-bit src1 with broadcast: src1 rows of different magnitudes, so a wrong row, channel or sample of the src1 scales changes the result
    test_cases.emplace_back(new test_mul_mat_rows_scaled(GGML_TYPE_NVFP4, GGML_TYPE_F32, 63, 13, 4608, {3, 2}, {2, 2}));
    // 8-bit and 4-bit src1 with the weights in a WEIGHTS buffer (with PDL the kernel reads them before the wait)
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // 4-bit and 8-bit src1 with padded and permuted rows of src0 and src1
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    for (int n : {1, 7, 9, 17, 65, 129}) {
        test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 67, n, 192, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    }
    // BF16 src1: 8-bit (NVFP4 value order) and 4-bit src1, contiguous and as a permuted view (rows 4*k values apart)
    for (int64_t n : {8, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // weight scale as a strided view: per tensor (applied in the few-row write-back) and per output channel (a separate pass)
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
        test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
    }
    // CUDA few-row MMQ for F8_E4M3 with F16 src1 (Blackwell): 2-24 columns, 1-3 column groups, partial row tiles, K = 18 units (uneven over the warps) and K = 9 units (odd, one unit per ring stage)
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16, 17, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}));
    for (int64_t n : {8, 13, 21}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 2304, {1, 1}, {1, 1}));
    }
    // src1 scales that differ per src1 row and 256 values, also with broadcast
    for (int64_t n : {4, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat_src1_pow2(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat_src1_pow2(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 63, 13, 4608, {3, 2}, {2, 2}));
    // broadcast, permuted src0 and src1, padded src0 rows, src0 in a weights buffer
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // BF16 src1, contiguous and as a permuted view (rows 4*k values apart)
    for (int64_t n : {4, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // weight scale as a strided view: per tensor (applied in the few-row write-back) and per output channel (a separate pass)
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
    }
    // KQV with an F8_E4M3 V cache without flash attention: V^T rows padded to the cache size (8192 > n_kv 4096), GQA broadcast 6
    for (int64_t n : {8, 16}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 256, n, 4096, {4, 1}, {6, 1}, {0, 1, 2, 3}, 8192));
    }
    // MUL_MAT_ID with F8_E4M3: few-row MMQ (hash and non-hash pair builders, ksplit on/off, broadcast src1, BF16 src1/dst, skipped slots, duplicate ids, scale granularities)
    for (int64_t n : {9, 16, 24}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 4, 4, false, 72, n, 2304));
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   8,  2, false,  72, 16, 2304));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   4,  4, false,  72, 16, 2304, 80, false, false, 2));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,  16,  4, true,   72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id_src1_pow2(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 4, false, 72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,  16,  4, false, 202, 24,  512));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128,  8, false,  72, 64, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128,  8, false,  72, 64, 2048, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 256, 64, false,  32, 20,  512, 0, false, true, 1));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16,  4, true,   72, 13, 2048, 0, false, true, 1));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,  16,  4, false,  72, 13, 2048, 80, false, true, 1, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,  16,  4, false,  72, 13, 2048, 0, false, true, 3));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 4, false, 72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 4, false, 72, 13, 2048, 0, false, true, 1));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 4, false, 72, 13, 2048, 1, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32 (GGML_TYPE_F8_E4M3, 16, 4, false, 72,  8, 2048));

#if 0
    {
        // Test paths in OpenCL
        std::vector<int> ns = {32, 64, 128, 256, 512, 1024, 4096};
        std::vector<int> ks = {896, 1536, 4096};
        for (auto n : ns) {
            for (auto k : ks) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 1024, n, k, {1, 1}, {1, 1}));
            }
        }
    }
#endif
#if 1
    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            std::vector<int> ks = { 256 };
            if (ggml_blck_size(type_a) == 1) {
                ks.push_back(4);
            }
            for (auto k : ks) {
                // test cases without permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {3, 2}, {2, 2}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 2}));

                // test cases with permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                // test cases with permutation and a broadcast of a in dim 3 (e.g. a weight against a per-stream attention output)
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 2}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {1, 1}, {1, 2}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {1, 1}, {4, 2}, {0, 2, 1, 3}));
            }

            // test cases with large ne00/ne10 to cover stream-k fixup
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, 1024, {3, 2}, {1, 1}));

            // test cases with large batch size
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 8, 256, {1536, 1}, {1, 1}));
        }
    }

    // stream-k with more tiles than SMs, also batched
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3968, 512, 1024, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 2688, 384, 1024, {3, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1025, 383, 1024, {2, 2}, {1, 1}));
    }

    // F32 and BF16 matrices of few rows and a long K at small batch sizes (MMVF instead of MMF)
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int n : {2, 3, 4, 5, 8}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  320, n, 10240, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  512, n,  2560, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  128, n,  2560, {1, 1}, {1, 1}));
        }
    }

    // BF16 mat-vec with short rows (CUDA: one warp per row): nw 2..8, partial last chunks (K 96, 300, 350), a partial last block
    for (int k : {96, 192, 256, 300, 350, 448, 512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 1003, 1, k, {1, 1}, {1, 1}));
    }
    // the same with a row stride longer than the row
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 1003, 1, 192, {1, 1}, {1, 1}, {0, 1, 2, 3}, 256));

    // BF16 is absent from base_types: add the 3 standard non-contig permutations explicitly
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));

    // BF16 in src1, as ggml_conv_1d_dw emits it for a BF16 kernel
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 1, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 1, 256, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 8, 256, {1, 1}, {1, 1}));

    // BF16 in src1 (activations): MMVQ, few-row MMQ, MMQ with each layout of the Q8_1 src1 and the FP4 src1,
    // cuBLAS for F16 weights, MMVF for BF16 weights and the transposed F32 vector
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0,  GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q2_K,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP4, GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16,   GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16,  GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,   GGML_TYPE_BF16,   1, 16, 2048, {1, 1}, {1, 1}));
    // FP8 weights with more tokens than MMVF takes: src1 quantized to FP8 for cuBLASLt
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 16, 64, {1, 1}, {1, 1}));
    // BF16 src1 as a permuted view (rows 4*k values apart, channels k apart): MMVQ, few-row MMQ, MMQ with the Q8_1 and the FP4 src1,
    // FP8 on cuBLASLt, MMVF for BF16 and FP8 weights
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16, 64,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4,    GGML_TYPE_BF16, 16, 64,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 16, 16,   64, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16,     GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // MUL_MAT_ID: MMVQ, MMQ without and with a broadcast src1 (quantized once per token), MMVF with several tokens
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, true,  256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    // MUL_MAT_ID few-row MMQ (CUDA, from MMVQ's max. batch size up to 24 tokens)
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16, 4, false, 72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4,    GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4,    GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 4, 4, true, 65, 13, 33));
    // MUL_MAT_ID with BF16 activations and F32 or FP8 weights
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32,     GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    // K not a multiple of 64: exercises the coopmat2 K-padded Y staging
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,     GGML_TYPE_BF16, 8, 2, false, 256, 32, 1056));
    // float experts (MMF reads only an F32 src1): MMVF for BF16 experts up to 8 tokens, the fallback that sorts src1 by expert for F16
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16,     GGML_TYPE_BF16, 8, 2, false, 256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16,     GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,      GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));

    // BF16 result (ggml_set_compute_type): MMVF for BF16 weights (also a transposed vector), MMF, MMVQ, few-row MMQ, MMQ (stream-k fixup, batched and with a partial row tile; native FP4), few-row MMQ for NVFP4 and F8_E4M3 (weight scale in the kernel)
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_BF16, 256,  3, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,   GGML_TYPE_BF16,   1, 16, 2048));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,   GGML_TYPE_F32,  256,  8, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_0,  GGML_TYPE_BF16, 256,  3, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256,  8, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256, 64, 4096, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 1000, 64, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 64, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 16, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 16, 4096));
    // BF16 result without split-k: Vulkan int8 coopmat
    for (ggml_type type_a : {GGML_TYPE_Q4_1, GGML_TYPE_Q5_1, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_NVFP4}) {
        test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, type_a, GGML_TYPE_BF16,  512,  32,  256));
        test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, type_a, GGML_TYPE_BF16, 2051, 515, 1024));
    }
    // BF16 result: cuBLAS with BF16 compute (single, strided batched, broadcast batched), with F16 and F32 compute (FP8 cuBLASLt: the weight-scale case below)
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,  256, 64, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,   64, 32,  256, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,   64, 32,  256, {2, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,   GGML_TYPE_BF16, 256, 64, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,   GGML_TYPE_F32,  256, 64, 1024));
    // BF16 result of a Hadamard-hinted MUL_MAT: CUDA's FWHT writes only F32, so its general path runs
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 4, 128, {1, 1}, {1, 1}, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 7, 1024, {1, 1}, {1, 1}, GGML_TYPE_BF16));
    // tiny inner dimension, then one output row, the last case of each with a weight scale
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_BF16, 3, 4096, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,  GGML_TYPE_F32,  3, 4096, 3));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16, 3, 4096, 3, {2, 1}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,  GGML_TYPE_BF16, 3, 4096, 3, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,  GGML_TYPE_BF16, 1,  512, 2048));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,  GGML_TYPE_F32,  1,  512, 2048));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,  GGML_TYPE_BF16, 1,  512, 2048, {1, 1}, {1, 1}, 1));
    // F16 weights and one token: permuted and row-strided inputs, without and with a weight scale
    for (int scale_gran : {0, 2}) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
            test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16, type_b, 1056, 1, 129, {2, 1}, {4, 1}, scale_gran, GGML_TYPE_COUNT, {0, 2, 1, 3}));
            test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16, type_b, 128, 1, 1056, {2, 3}, {4, 1}, scale_gran, GGML_TYPE_COUNT, {0, 1, 2, 3}, 2112));
        }
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_BF16, 1056, 1, 128, {4, 1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_BF16, 128, 1, 1056, {2, 3}, {4, 1}, {0, 1, 2, 3}, 2112));
    // BF16 result of MUL_MAT_ID: MMVQ (1 token, and 4 tokens except on DGX Spark), few-row MMQ, MMQ, MMVF (BF16 experts), MMF and the fallback that sorts src1 by expert
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16, 16, 4, false,  72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,  GGML_TYPE_F32,   8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,  GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024));
    // BF16 result of MUL_MAT_ID with skipped slots (id -1), zeroed by MMVQ (1 token, and 4 tokens except on DGX Spark), few-row MMQ and MMQ
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  1, 1024, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16, 16, 4, false,  72, 13, 2048, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024, 0, GGML_TYPE_COUNT, true));
    // BF16 result with a weight scale: per-expert NVFP4 scale applied by MMQ, per-tensor scale applied by cuBLAS as alpha (BF16 weights); on routes that do not apply it (FP8 per channel on MMVF and cuBLASLt, per expert on MMVF, per channel and expert in the fallback) the BF16 result is scaled afterwards
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4,   GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,    GGML_TYPE_F32,  256, 64, 1024, {1, 1}, {1, 1}, 1));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256,  4, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 64, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024, 2));
    // F32 src1 so the mat-mat ID route with a weight scale runs on every backend
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   8, 2, false, 256, 32, 1024, 3));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   8, 2, false, 256, 32, 1024, 1));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4,   GGML_TYPE_F32,   8, 2, false, 256, 32, 1024, 2));
    // n and k select split-K or stream-K on the bf16-dst mat-mat route, m leaves a partial output tile
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 32, 4096, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 180, 64, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   8, 2, false, 180, 32, 1024, 2));
    // Vulkan native FP8 matmul with a BF16 result: whole K range, few columns, split-K, stream-K, MUL_MAT_ID
    test_cases.emplace_back(new test_mul_mat_fp8_rows(GGML_TYPE_BF16, GGML_TYPE_BF16,  300,  70,  512, 2));
    test_cases.emplace_back(new test_mul_mat_fp8_rows(GGML_TYPE_BF16, GGML_TYPE_F32,   256,   5, 1024, 1, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_fp8_rows(GGML_TYPE_BF16, GGML_TYPE_BF16,  180,  64, 4096, 2, 0, true,  true));
    test_cases.emplace_back(new test_mul_mat_fp8_rows(GGML_TYPE_BF16, GGML_TYPE_BF16,  640, 512, 2048, 3, 0, true,  false));
    for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (bool permuted : {false, true}) {
            test_cases.emplace_back(new test_mul_mat_vec_strided(type_b, 32, 128, 4, 1, permuted, 4, 1));
            test_cases.emplace_back(new test_mul_mat_vec_strided(type_b, 32, 128, 4, 2, permuted, 4, 0));
        }
        test_cases.emplace_back(new test_mul_mat_vec_strided(type_b, 32, 128, 4, 1, true, 0, 4));
        test_cases.emplace_back(new test_mul_mat_vec_strided(type_b, 32, 128, 4, 2, true, 0, 0));
    }

    // F32 result: split K and Stream-K scale the partial sums when they are combined
    test_cases.emplace_back(new test_mul_mat_fp8_rows(GGML_TYPE_F32, GGML_TYPE_F32,  256,   5, 4096, 1, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_fp8_rows(GGML_TYPE_F32, GGML_TYPE_F32,  180,  64, 4096, 2, 0, true,  true));
    test_cases.emplace_back(new test_mul_mat_fp8_rows(GGML_TYPE_F32, GGML_TYPE_F32,  640, 512, 2048, 3, 0, true,  false));
    test_cases.emplace_back(new test_mul_mat_fp8_rows(GGML_TYPE_BF16, GGML_TYPE_BF16,  180, 100,  512, 1, 8, true,  true));
    test_cases.emplace_back(new test_mul_mat_fp8_rows(GGML_TYPE_BF16, GGML_TYPE_F32,   256, 100,  512, 1, 8, false, false));
    // BF16 src1 that Vulkan coopmat1 converts to F16, contiguous and permuted
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_BF16, 256, 64, 1024, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_BF16,  64, 64,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // ggml_set_type: an F32 result in a BF16 context (the logits), a BF16 result of MUL_MAT_ID in an F32 context
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q6_K, GGML_TYPE_BF16, 256, 8, 1024, {1, 1}, {1, 1}, 0, GGML_TYPE_F32));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 2, false, 256, 32, 1024, 0, GGML_TYPE_BF16));

    // token-tile boundary coverage. With n_used == n_mats every token routes to every expert, so
    // each expert receives exactly n rows, with no dependence on the random draw. mul_mm_id is used
    // from 32 tokens up: n = 32, 33, 47, 48, 49 reach it, leaving a last tile of 32, 1, 15, 16 and
    // 17 rows - 16 and 17 straddle the point where the upper half stops being skipped. The smaller
    // n cover the same row counts on the mat-vec path.
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_IQ2_XS, GGML_TYPE_F16}) {
        for (int n : {1, 15, 16, 17, 31, 32, 33, 47, 48, 49}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 512, n, 256));
        }
        // experts that receive no rows at all
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 1, false, 512, 1, 256));
    }

    // K-quant mat-vec with less superblocks per row than groups of threads, m = 70 leaves a partial last workgroup
    for (ggml_type type_a : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int64_t k : {256, 512, 768}) {
            for (int n : {1, 2, 8}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 70, n, k, {1, 1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, false, 70, 2, k));
        }
    }

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32}) {
            if (ggml_blck_size(type_a) != 256) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, ggml_blck_size(type_a), {1,  1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, 256, {1,  1}, {1, 1}));
        }
    }

    // Test IQP panel path for all grid IQ types
    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 16, 10, 256, {1, 1}, {1, 1}));
    }

    // Tile-aligned shapes for NVFP4 and IQ2_XXS across GEMV (n=1, 2) and HMX (n=16, 64) paths
    for (ggml_type type_a : {GGML_TYPE_NVFP4, GGML_TYPE_IQ2_XXS}) {
        for (int n : {1, 2, 16, 64}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 64, n, 256, {1, 1}, {1, 1}));
        }
    }
#else
    // m = a rows
    // n = b rows
    // k = cols
    std::uniform_int_distribution<> dist_m(1, 128);
    std::uniform_int_distribution<> dist_n(16, 128);
    std::uniform_int_distribution<> dist_k(1, 16);
    for (int i = 0; i < 1000; i++) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                int m = dist_m(rng);
                int n = dist_n(rng);
                int k = dist_k(rng) * ggml_blck_size(type_a);
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, m, n, k, { 1,  1}, {1, 1}));
            }
        }
    }
#endif
    // Exercise both small and larger batches with negative Q8 codes.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q2_K, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,  128, { 8,  1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,  128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 45, 128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 45,  64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 193, {1,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 67,  {1,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 16, 32, 32, { 1,  1}, {1, 1}, {0, 1, 2, 3}, 64, 3));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, 77, {12,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 32, 4, 96, {3, 2}, {1, 1}, {0, 1, 2, 3}, 0, 1, true));
    // the first rows of a KV cache: a is a view whose batches are strided by the cache length
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 8,  1, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 5120));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 8, 16, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 5120));
    // the batches of a are padded, nb[2] is not a multiple of nb[1]
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 8, 1, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 16, 16));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 8, 16, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 16, 16));
    // Ragged expert slices, strided routing IDs and broadcast activations.
    for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ2_XXS}) {
        for (int n : {3, 17, 33}) {
            for (bool broadcast : {false, true}) {
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 37, 2, broadcast, 65, n, 256));
            }
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 37, 2, false, 65, n, 256, 0, false, true));
        }
    }

    // Both experts receive every token
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K}) {
        for (int n : {64, 65}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 2, 2, false, 33, n, 512));
        }
    }

    // as is a view whose experts are strided by more rows than it uses
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 8,  1, 64, 64));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 4, 2, false, 8, 16, 64, 64));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 576, 512, 576, {1,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 64, 1, 256, {1,1}, {1,1}, {0,1,2,3}, 0, 3));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 64, 128, 256, {1,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 64, 128, 256, {1,1}, {1,1}, {0,1,2,3}, 0, 1, false, 0, 0, 0, false, 0, false, GGML_PREC_Q4));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,  GGML_TYPE_F32, 64, 128, 256, {1,1}, {1,1}, {0,1,2,3}, 0, 1, false, 0, 0, 0, false, 0, false, GGML_PREC_Q4));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 1, 2048, 8192, {1,  1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 128, 128,  4352, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32,  64, 192, 17664, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 128, 128, 4096, {1, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 512, 1, 256, {1, 1}, {1, 1}, {0, 1, 2, 3}, 512));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 512, 1, 512, {1, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 576));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 512, 1, 512, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 576, 0, 64*ggml_row_size(GGML_TYPE_Q8_0, 512)));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 512, 1, 512, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 515, 0, 0));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 512, 1, 512, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 576, 0, 64*ggml_row_size(GGML_TYPE_Q4_0, 512)));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 256, 4096, {1, 1}, {1, 1}));

    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1, 64, 256, {1,  1}, {1, 1}));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6, 4096, 5120, {1, 1}, {1, 1}));

    // The dense ESIMD cases below are smaller than GGML_SYCL_DENSE_ESIMD_MIN_WEIGHTS (16M weights), so with the default
    // thresholds they check the paths that replace the dense ESIMD GEMM. Lower the threshold to run them on it.
    // Dense ESIMD K ranges (few row tiles, K of >= 16 stored blocks): ranges on separate threads, summed atomically.
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0}) {
        for (int n : {17, 64, 100}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 64, n, 4096, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 96, n, 8192, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat_reused_weight(type, 4096, 64));
    }

    // Dense ESIMD tile tails and reuse after the single-column weight reorder.
    for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                            GGML_TYPE_IQ4_XS }) {
        for (int n : {2, 31, 32, 33, 63, 64, 65, 80, 81, 127, 128, 129}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 96, n, 256, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat_reused_weight(type, 256, n));
        }
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 97, 65, 256, {1, 1}, {1, 1}));
    }

    // Dense ESIMD: short and odd K, row counts not a multiple of the row tile.
    for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                            GGML_TYPE_IQ4_XS }) {
        for (int n : {33, 65, 129}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 24, n, 768, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 32, 129, 1536, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 25, 65, 768, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat_reused_weight(type, 768, 65));
    }

    // These reach the dense ESIMD GEMM with the default thresholds in a GGML_SYCL_F16 build: 2048 rows split K into
    // ranges, 2064 rows use 16-row tiles, 8192 rows keep the whole K per thread, and the reused-weight products have
    // more columns than the XMX mat-vec takes (80).
    for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                            GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
        for (int n : {17, 127}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 2048, n, 8192, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 2064, 65, 8192, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 8192, 65, 2048, {1, 1}, {1, 1}));
        for (int n : {81, 127}) {
            test_cases.emplace_back(new test_mul_mat_reused_weight(type, 4096, n));
        }
    }

    // SIMD K boundaries, including tails shorter than one vector.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int k : {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48}) {
            test_cases.emplace_back(new test_mul_mat(type, type, 64, 17, k, {1, 1}, {1, 1}));
            if (type != GGML_TYPE_F32) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 64, 17, k, {1, 1}, {1, 1}));
            }
        }
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  65, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 80, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 64, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // misaligned A batch offset, K a multiple of the tile K
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // misaligned A batch offset, K aligned for the large tile
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_BF16, 131, 137, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // misaligned A batch offset, K aligned for the large tile
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // A batch stride is 1 mod 4
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 2)); // A batch stride is 1 mod 8
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_BF16, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 2)); // A batch stride is 1 mod 8
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 0, 4)); // A base pointer is 4-byte aligned
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // A batch stride is 1 mod 4, mat-vec
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 129, 0, 4)); // A offset is 1 mod 4, mat-vec
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 2)); // A batch stride is 2 mod 4
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 1, 37, 4, {8, 1}, {1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32, 588, {1, 1}, {1, 1})); // 14*14*3, e.g. conv_2d im2col
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {4, 1}, {1, 1}));

#if 0
    // test the mat-mat path for Metal
    for (int k = 1; k < 512; ++k) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
    }
#endif

    for (auto bs2 : {1,3}) {
        for (auto bs : {1,2,4,8}) {
            for (auto nr : {1,4}) {
                for (uint32_t m = 0; m < 2; ++m) {
                    for (uint32_t k = 0; k < 2; ++k) {
                        for (ggml_type type: {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 1056 + m, 1, 128 + k,  {bs,  bs2}, {nr, 1}, {0, 2, 1, 3}));
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 128 + m,  1, 1056 + k, {bs,  bs2}, {nr, 1}, {0, 1, 2, 3}, 2*1056 + k));
                        }
                    }
                }
            }
        }
    }

    // sycl backend will limit task global_range < MAX_INT
    // test case for f16-type-convert-to-fp32 kernel with large k under fp32 compute dtype (occurs in stable-diffusion)
    // however this case needs to alloc more memory which may fail in some devices (Intel Arc770, etc.)
    // this case is verified (pass) in Intel(R) Data Center GPU Max 1100 (sycl backend) and NV A30 (cuda backend)
    // test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 512, 262144, 9216, {1, 1}, {1, 1}));

    // test large experts*tokens
    for (bool b : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 2, 2, b, 32, 8192, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
    }

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, 1));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32,  GGML_TYPE_F32, 4, 2, false, 8, 3, 32, 0, false, false, 0, false, 1.0f, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 4, 2, false, 8, 3, 32, 0, false, false, 0, false, 1.0f, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 4, 2, false, 8, 3, 32, 0, false, false, 0, false, 1.0f, true));

    // One very large one to trigger a code path in CUDA requiring >1 pass over expert IDs due to shared memory limits:
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 16, false, 32, 65536, 256));

    // For issue 27873
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 1, 1, false, 1, 8192, 4096));

    for (int k : {1, 63, 65}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, k));
    }
    // odd k with few tokens, e.g. lora_b of a rank 1 LoRA on expert weights
    for (int n : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, n, 1));
    }

    // gpt-oss issue with Vulkan mmq_id
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));
    // more than 256 experts (hoisted row-id path): 512 as in Qwen3.8-Flash-Next,
    // and 1024 at the LLAMA_MAX_EXPERTS limit
    for (int n : {1, 5, 64, 300}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32,  512, 10, false, 128, n, 512));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0,   GGML_TYPE_F32,  512, 10, false, 256, n, 128));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32, 1024, 10, false, 128, n, 512));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0,   GGML_TYPE_F32, 1024, 10, false, 256, n, 128));
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));

    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 128, 8, false, 128, 1, 256));
    }
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        for (int m : {32, 64, 128}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 128, 8, false, m, 64, 256));
        }
    }

    // multiple blocks per row: exercises the block-stride loop and the
    // per-expert base offset, which k == 256 alone leaves untested
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_TQ1_0, GGML_TYPE_F32, 28, 10, false, 1024, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_TQ1_0, GGML_TYPE_F32, 128, 8, false, 1024, 1, 2048));

    // repeated expert ids within a row
    for (ggml_type ta : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int n : {9, 16, 33, 64}) {
            test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 28, 10, false, 1024, n, 256));
        }
    }

    for (ggml_type ta : {GGML_TYPE_F16, GGML_TYPE_Q4_0}) {
        test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 1025, 10, false, 64, 33, 256, 0, true));
        test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 2050, 10, true, 64, 33, 256));
    }

    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 64, 16, 3*ggml_blck_size(type_a)));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 96, 1, 256));
    }

    // one token, short K (several rows per block), rows not a multiple of the block: the last block of an expert slot must not write into the next slot
    for (ggml_type type_a : all_types) {
        if (ggml_blck_size(type_a) < 32) {
            continue;
        }
        for (int n_used : {2, 4}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, n_used, false, 67, 1, 2*ggml_blck_size(type_a)));
        }
        // the same with skipped experts (id < 0): their zero rows must not go into the next slot either
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 67, 1, 2*ggml_blck_size(type_a), 0, false, true));
    }

    // Test IQP panel path for all grid IQ types
    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 16, 10, 256));
    }

    for (int n : {255, 256}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 16, 6, false, 64, n, 2560));
    }

    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4, 8}) {
                for (int n_used : {1, 2, 4}) {
                    for (bool b : {false, true}) {
                        for (int n : {1, 4, 5, 17, 32, 129}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4}) {
                for (int n_used : {2}) {
                    for (bool b : {false}) {
                        for (int n : {1, 32}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    // skipped slots (negative ids)
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
        for (int n_used : {1, 2, 4}) {
            for (bool b : {false, true}) {
                for (int n : {1, 4, 33, 129}) {
                    test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, n_used, b, 512, n, 256, 0, false, true));
                }
            }
        }
    }
    // skipped slots at 2 to 32 tokens with K = 2 units of 256 values, e.g. for the CUDA few-row MMQ, and with all slots skipped
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q4_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K,
                             GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
        for (bool b : {false, true}) {
            for (int n : {2, 3, 5, 8, 9, 16, 32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, b, 96, n, 512, 0, false, true));
            }
        }
        for (int n : {1, 2, 8, 9, 33}) {
            test_cases.emplace_back(new test_mul_mat_id_skip_all(type_a, GGML_TYPE_F32, 8, 4, false, 96, n, 512, 0, false, true));
        }
    }
    // Skipped IDs in an offset view, with separate and shared activation rows.
    for (bool b : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q6_K, GGML_TYPE_F32,  16, 8, b, 96, 4, 1024, 0, true, true));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_BF16, 16, 8, b, 96, 4, 1024, 0, true, true));
    }
    // BF16 src1, CUDA takes MMVF for these
    for (int n : {1, 2, 8}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_BF16, 8, 4, false, 96, n, 512, 0, false, true));
        test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_BF16, GGML_TYPE_BF16, 8, 4, false, 96, n, 512, 0, false, true));
    }
    // BF16 weights beyond the f16 range keep it in the grouped paths
    for (int n : {8, 64, 256}) {
        test_cases.emplace_back(new test_mul_mat_id_wide_range(GGML_TYPE_BF16, GGML_TYPE_F32, 8, 2, false, 256, n, 1024));
    }
    // more tokens than the CUDA MMF takes, the experts are done one by one
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, 600, 64, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, 600, 64, 0, false, true));
    // more tokens than a GPU has SMs, a CUDA block zeroes the rows of several tokens
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 4, false, 96, 600, 512, 0, false, true));
    // single-expert prefill (n_used == 1): exercises mm_ids_helper<1> in both MMF and MMQ, with skipped slots
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 1, false, 64, 512, 256, 0, false, true));
    }
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_BF16, GGML_TYPE_F32, 4, 1, false, 64, 512, 256, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 1, false, 96, 600, 512, 0, false, true));
    // large n_mats (e.g. MoE cache bank with >6143 slots): exercises hash mmq-few and tiles_by_col mm_ids_helper paths
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, false));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, true,  16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, false, 32, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, true,  32, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F16, GGML_TYPE_F32, 6400, 10, false, 32, 32, 512, 0, false, true));
    // nentries > 1024 with few-row MMQ: exercises the non-hash fallback quantizer
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 128, false, 16, 9, 512, 0, false, true));
    // n_used == n_mats, so every expert can be skipped
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 4, 4, false, 512, 64, 256, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, 1, 0, false, true));
    // Q4_K, Q5_K and IQ4_XS experts with 8-47 tokens per expert: the pipelined MoE kernel on sm_12x, else mul_mat_q.
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 8, false, 1536, 48, 512));
        test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, type, GGML_TYPE_BF16, 16, 8, false, 1536, 48, 512));
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 8, false, 1536, 48, 512, 0, false, true));
        test_cases.emplace_back(new test_mul_mat_id_skip_all(type, GGML_TYPE_F32, 16, 8, false, 256, 48, 512));
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 8, false, 256, 48, 512, 384));
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 8, false, 200, 48, 512));
    }

    // multi-token (2 <= n <= 8) MoE MMVQ edge cases: strided experts (m_v > m), ids_offset, skip, and non-512-multiple k
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
        for (int n : {2, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 2, false, 128, n, 256, 0, true, true));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 2, false, 128, n, 256, 256, true, true));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, true, 128, n, 768, 0, false, false));
        }
    }


    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (int n : {1, 16}) {
                for (int k : {1, 16}) {
                    for (int bs2 : {1, 3}) {
                        for (int bs3 : {1, 3}) {
                            for (int nr2 : {1, 2}) {
                                for (int nr3 : {1, 2}) {
                                    test_cases.emplace_back(new test_out_prod(type_a, type_b, 256, n, k, {bs2, bs3}, {nr2, nr3}));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 32, 13, 17, {2, 2}, {2, 1}, true, true));
    // a transposed b with one column (k = 1) or one row (n = 1) has equal strides
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 32, 13, 1, {2, 2}, {2, 1}, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 32, 1, 17, {2, 2}, {2, 1}, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 128, 128, 128, {1, 1}, {2, 1}, false, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 128, 128, 128, {1, 1}, {2, 1}, true, true));

    // ne2 sweep to cover the cublasSgemmStridedBatched path (dps2 == 1, ne2 > 1)
    for (int64_t ne2 : {1, 8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {ne2, 1}, {1, 1}));
    }

    // nr2 sweep to cover the cublasSgemmBatched pointer-array path (dps2 > 1)
    for (int64_t nr2 : {8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {1, 1}, {nr2, 1}));
    }

    for (std::array<int64_t, 2> nr : {std::array<int64_t, 2>{1, 1}, std::array<int64_t, 2>{2, 1}, std::array<int64_t, 2>{1, 2}}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {3, 3}, nr, true));
    }

    for (ggml_type type_a : {
            GGML_TYPE_Q1_0,
            GGML_TYPE_Q4_0,
            GGML_TYPE_Q4_1,
            GGML_TYPE_Q5_0,
            GGML_TYPE_Q5_1,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q5_K,
            GGML_TYPE_Q6_K,
            GGML_TYPE_IQ1_S,
            GGML_TYPE_IQ1_M,
            GGML_TYPE_IQ2_XXS,
            GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S,
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
            GGML_TYPE_IQ4_NL,
            GGML_TYPE_IQ4_XS,
            GGML_TYPE_MXFP4,
            GGML_TYPE_NVFP4,
        }) {
        test_cases.emplace_back(new test_out_prod(type_a, GGML_TYPE_F32,
                                                  256, 16, 16, {3, 3}, {1, 1}, true));
    }

    test_cases.emplace_back(new test_out_prod(GGML_TYPE_Q4_0, GGML_TYPE_F32, 32, 33, 257));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_Q4_0, GGML_TYPE_F32, 96, 17, 129));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_Q4_0, GGML_TYPE_F32, 1536, 8, 4096));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_Q4_0, GGML_TYPE_F32, 4096, 64, 4096));
    for (const int64_t k : { 65504, 65536 }) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_Q6_K, GGML_TYPE_F32, 256, 2, k, {1, 1}, {1, 1}, true));
    }
    for (const auto type : { GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
        for (bool transposed : { false, true }) {
            test_cases.emplace_back(new test_out_prod(type, GGML_TYPE_F32, 256, 2, 65568, {1, 1}, {1, 1}, transposed));
        }
    }
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_Q6_K, GGML_TYPE_F32, 256, 2, 65568, {1, 1}, {2, 1}, true));

    for (int tokens : {1, 4, 8, 64, 256}) {
        for (int used : {2, 8}) {
            test_cases.emplace_back(new test_mul_mat_id_weighted_sum(tokens, 257, 16, used));
        }
    }

    for (int n : {64, 256, 512}) {
        test_cases.emplace_back(new test_hadamard_roundtrip(n));
    }

    test_cases.emplace_back(new test_out_prod_id(16, 12, 4, 2, 5));
    test_cases.emplace_back(new test_out_prod_id(32, 24, 8, 4, 10));
    test_cases.emplace_back(new test_out_prod_id(64, 32, 16, 4, 16));
    for (bool broadcast : { false, true }) {
        for (bool strided : { false, true }) {
            test_cases.emplace_back(new test_out_prod_id(96, 35, 11, 3, 37, broadcast, strided));
        }
    }
    test_cases.emplace_back(new test_out_prod_id(32, 24, 1, 3, 41, true, true));

    test_cases.emplace_back(new test_mul_mat_id_grad(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 3, 2, 4));

    for (const int64_t cols : { 64, 128, 256, 704 }) {
        test_cases.emplace_back(new test_mul_mat_id_back(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, false, 35, 3, cols));
        test_cases.emplace_back(new test_mul_mat_id_back(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, false, 35, 5, cols, 0, true, false, 1.0f));
    }
    test_cases.emplace_back(new test_mul_mat_id_back_nvfp4_subnormal());
    test_cases.emplace_back(new test_mul_mat_id_back_strided_grad(GGML_TYPE_NVFP4, GGML_TYPE_F32, 128, 8, false, 35, 107, 704));
    for (const int tokens : { 32, 107, 129, 256 }) {
        for (const bool broadcast : { false, true }) {
            test_cases.emplace_back(new test_mul_mat_id_back_balanced(GGML_TYPE_NVFP4, GGML_TYPE_F32, 128, 8, broadcast, 35, tokens, 704));
        }
    }
    test_cases.emplace_back(new test_mul_mat_id_back_balanced(GGML_TYPE_NVFP4, GGML_TYPE_F32, 16, 8, false, 35, 256, 704));
    test_cases.emplace_back(new test_mul_mat_id_back_balanced(GGML_TYPE_NVFP4, GGML_TYPE_F32, 128, 8, false, 2816, 107, 704));
    test_cases.emplace_back(new test_mul_mat_id_back_balanced(GGML_TYPE_NVFP4, GGML_TYPE_F32, 128, 8, false, 704, 107, 2816));
    for (const int tokens : { 512, 1024 }) {
        test_cases.emplace_back(new test_mul_mat_id_back(GGML_TYPE_NVFP4, GGML_TYPE_F32, 37, 2, false, 35, tokens, 128));
    }
    for (const auto type : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4 }) {
        for (const int64_t cols : { 32, 96, 256, 288, 704 }) {
            test_cases.emplace_back(new test_mul_mat_id_back(type, GGML_TYPE_F32, 4, 2, false, 35, 3, cols));
            test_cases.emplace_back(new test_mul_mat_id_back(type, GGML_TYPE_F32, 4, 2, false, 35, 5, cols, 40, true, false, 1.0f));
        }
    }
    for (const auto type : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4 }) {
        test_cases.emplace_back(new test_mul_mat_id_back(type, GGML_TYPE_F32, 37, 2, false, 35, 512, 96));
        test_cases.emplace_back(new test_mul_mat_id_back(type, GGML_TYPE_F32, 37, 2, false, 35, 1024, 96, 0, true, false, 1.0f));
    }
    for (bool broadcast : { false, true }) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 116, 8, broadcast, 64, 256, 96));
        test_cases.emplace_back(new test_mul_mat_id_back_balanced(GGML_TYPE_Q4_0, GGML_TYPE_F32, 116, 8, broadcast, 64, 256, 96));
    }
    for (const float scale : { 0.0f, 1.0f, 1e-35f, 1e-20f, 1e20f }) {
        test_cases.emplace_back(new test_mul_mat_id_back_scaled(scale, 1.0f, false, GGML_TYPE_NVFP4));
    }
    test_cases.emplace_back(new test_mul_mat_id_back_scaled(1.0f, 1.0f, true, GGML_TYPE_NVFP4));
    for (float scale : { 0.0f, 1e-35f, 1e-20f, 1e20f }) {
        test_cases.emplace_back(new test_mul_mat_id_back_scaled(scale, 1.0f, false, GGML_TYPE_NVFP4, 512));
    }
    test_cases.emplace_back(new test_mul_mat_id_back_scaled(1.0f, 1.0f, true, GGML_TYPE_NVFP4, 512));
    test_cases.emplace_back(new test_mul_mat_id_back_balanced(GGML_TYPE_NVFP4, GGML_TYPE_F32, 128, 8, false, 64, 256, 704));
    for (float scale : { 0.0f, 1e-35f, 1e-20f, 1e20f }) {
        test_cases.emplace_back(new test_mul_mat_id_back_scaled(scale, 1.0f, false, GGML_TYPE_NVFP4, 64, 512));
    }
    test_cases.emplace_back(new test_mul_mat_id_back_scaled(1.0f, 1.0f, true, GGML_TYPE_NVFP4, 64, 512));
    test_cases.emplace_back(new test_mul_mat_id_back_balanced(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 8, false, 35, 256, 96));
    for (float scale : { 0.0f, 1e-20f, 1e-10f, 1.0f, 1e10f, 1e20f }) {
        test_cases.emplace_back(new test_mul_mat_id_back_scaled(scale));
    }
    test_cases.emplace_back(new test_mul_mat_id_back_scaled(1e-20f, 100000.0f));
    test_cases.emplace_back(new test_mul_mat_id_back_scaled(1e20f, 100000.0f));
    test_cases.emplace_back(new test_mul_mat_id_back_scaled(1e-20f, 1e-6f));
    test_cases.emplace_back(new test_mul_mat_id_back_scaled(1.0f, 0.0f));
    test_cases.emplace_back(new test_mul_mat_id_back_scaled(1.0f, 1.0f, true));

    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
        for (int nv : { 13, 4097, 9001 }) {
            for (int k : { 1, 7, 512 }) {
                if (k < nv) {
                    test_cases.emplace_back(new test_mul_mat_top_k(type, 128, nv, 3, k, 0.7f, 30.f));
                }
            }
        }
        test_cases.emplace_back(new test_mul_mat_top_k(type, 128, 262144, 1, 512, 1.f, 0.f));
        test_cases.emplace_back(new test_mul_mat_top_k(type, 128, 9001, 2, 512, 2.f, 0.f, true));
    }
    test_cases.emplace_back(new test_mul_mat_top_k(GGML_TYPE_Q4_0, 2816, 262144, 1, 512, 1.f, 30.f));
    test_cases.emplace_back(new test_mul_mat_top_k(GGML_TYPE_Q4_0, 2816, 262144, 32, 512, 1.f, 30.f));
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

void add_perf_cases_gemm(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (int64_t m : {4096, 8192, 16384}) {
        for (int64_t n : {64, 128}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP8_E4M3, GGML_TYPE_F32, m, n, 4096, {1, 1}, {1, 1}));
        }
    }

    for (ggml_type type : {GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
        for (int n : {128, 512}) {
            test_cases.emplace_back(new test_mul_mat_fp4_residual(type, n, false));
        }
    }

    // NemoChonk hyper-connection shapes: n = n_embd (3072) x n_tokens (1 = decode, 512 = one prefill ubatch)
    for (int64_t n : {3072, 3072*512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,  GGML_TYPE_F32, 1, n, 3, {1, 1}, {1, 1})); // read
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 3, n, 3, {1, 1}, {1, 1})); // mix
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,  GGML_TYPE_F32, 3, n, 1, {1, 1}, {1, 1})); // write
    }

    // hyper-connection stream mixes: 3 streams, 3072 features, 512 tokens
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1, 3072*512, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 3072*512, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 3072*512, 1, {1, 1}, {1, 1}));

    // MoE expert projections at decode sizes, 256 experts, 8 used: gate/up [2048 -> 512] and down [512 -> 2048]
    for (int n : {1, 2, 4, 8}) {
        for (ggml_type t : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 256, 8, false, 512, n, 2048));
            test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 256, 8, false, 2048, n, 512));
        }
    }

    // LoRA at prefill: B is [rank, n_out], so K = rank
    for (int64_t k : {16, 32, 48, 64}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 2048, 512, k, {1, 1}, {1, 1}));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 16416, 1, 128, {8,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 1, 16416, {8,  1}, {4, 1}, {0, 1, 2, 3}, 2*16416));

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 2048, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 2048, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 2048, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 2048, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 2048, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 2048, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 2048, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 2048, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 2048, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 4096, 2048, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 8192, 2048, 8192));

    for (int bs : {1, 2, 3, 4, 5, 8, 512}) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 4096, bs, 14336, {1,  1}, {1, 1}));
            }
        }
    }

    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 24, 25, 32, 33}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 4096, n, 14336, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 14336, n, 4096, {1, 1}, {1, 1}));
    }

    // The same product on a weight an earlier mat-vec used: a backend that reorders weights on their first mat-vec
    // (as in real inference, after the first decode) computes these from the reordered layout. Only the last node
    // is repeated; the mat-vec and add before it run once per graph and add a small share to the time.
    // Square sizes from 4M to 67M weights, also as a plain product (canonical layout), to place the dense ESIMD
    // GEMM's size threshold (GGML_SYCL_DENSE_ESIMD_MIN_WEIGHTS).
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ3_S}) {
        for (int64_t k : {2048, 4096, 8192}) {
            for (int n : {32, 64, 128, 256, 512}) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, k, n, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat_reused_weight(type, k, n));
            }
        }
    }

    // Dense FFN gate/up and down shapes of a 27B model (17408 x 5120).
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS}) {
        for (auto mk : std::vector<std::array<int64_t, 2>>{ { 17408, 5120 }, { 5120, 17408 } }) {
            for (int n : {16, 32, 64, 128, 256, 512, 1024}) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, mk[0], n, mk[1], {1, 1}, {1, 1}));
            }
        }
    }

    // Q4_K multi-column mat-vec
    for (int64_t m : {4096, 6144, 6272, 14336}) {
        for (int bs : {1, 2, 3, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, m, bs, 4096, {1, 1}, {1, 1}));
        }
    }

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 128, 8, false, 768, 64, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 8, false, 768, 64, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 8, false, 768, 512, 2048));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 768, 64, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 768, 512, 2048, {1, 1}, {1, 1}));

    // qwen3-30b-a3b
    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512, 1024, 2048}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 128, 8, false, 768, bs, 2048));
            }
        }
    }

    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512, 1024, 2048}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 1792, bs, 2048));
            }
        }
    }

    // gpt-oss-20b
    for (int bs : {1, 4, 8, 512}) {
        for (ggml_type type_a : {GGML_TYPE_MXFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 2880, bs, 2880));
            }
        }
    }

    for (int tokens : {1, 256}) {
        test_cases.emplace_back(new test_mul_mat_id_weighted_sum(tokens, 2816, 128));
        test_cases.emplace_back(new test_mul_mat_id_weighted_sum(tokens, 2816, 128, 8, true));
    }
    for (int tokens : {512, 1024}) {
        test_cases.emplace_back(new test_mul_mat_id_back_balanced(GGML_TYPE_Q4_0, GGML_TYPE_F32, 116, 8, false, 1408, tokens, 2816));
        test_cases.emplace_back(new test_mul_mat_id_back_balanced(GGML_TYPE_Q4_0, GGML_TYPE_F32, 116, 8, false, 2816, tokens, 704));
    }
    for (int rows : {1, 32, 128, 512}) {
        test_cases.emplace_back(new test_mul_mat_top_k(GGML_TYPE_Q4_0, 2816, 262144, rows, 512, 1.f, 30.f));
    }
}
