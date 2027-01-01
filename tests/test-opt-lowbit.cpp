#include "ggml.h"
#include "ggml-opt.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-opt-lowbit.h"

#include <cstdio>
#include <limits>
#include <string>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) {
        fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

struct fixture {
    ggml_backend_t backend;
    ggml_backend_t fallback = nullptr;
    ggml_backend_sched_t sched;
    ggml_context * storage;
    ggml_context * compute;
    ggml_backend_buffer_t buffer;
    ggml_opt_context_t opt;
    ggml_tensor * input;
    ggml_tensor * weight;
    int64_t n = 4832;

    fixture(ggml_opt_optimizer_type optimizer) {
        if (std::getenv("BADA_TEST_GPU")) {
            ggml_backend_load_all();
            auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            require(dev != nullptr, "CUDA device unavailable");
            backend = ggml_backend_dev_init(dev, nullptr);
            fallback = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(fallback, 2);
        } else {
            backend = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(backend, 2);
        }
        ggml_backend_t backends[] = {backend, fallback};
        sched = ggml_backend_sched_new(backends, nullptr, fallback ? 2 : 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
        storage = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
        compute = ggml_init({GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead(), nullptr, true});
        input = ggml_new_tensor_1d(storage, GGML_TYPE_F32, n);
        weight = ggml_new_tensor_1d(storage, GGML_TYPE_F32, n);
        ggml_set_name(input, "input");
        ggml_set_name(weight, "weight");
        ggml_set_param(weight);
        auto * output = ggml_sqr(compute, ggml_add(compute, input, weight));
        buffer = ggml_backend_alloc_ctx_tensors(storage, backend);
        std::vector<float> initial(n);
        for (int64_t i = 0; i < n; ++i) {
            initial[i] = 0.2f + 0.01f * (i % 17);
        }
        ggml_backend_tensor_set(weight, initial.data(), 0, initial.size() * sizeof(float));
        auto params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
        params.ctx_compute = compute;
        params.inputs = input;
        params.outputs = output;
        params.optimizer = optimizer;
        opt = ggml_opt_init(params);
    }
    ~fixture() {
        ggml_opt_free(opt);
        ggml_backend_buffer_free(buffer);
        ggml_free(storage);
        ggml_free(compute);
        ggml_backend_sched_free(sched);
        ggml_backend_free(backend);
        if (fallback) {
            ggml_backend_free(fallback);
        }
    }
    void step(int step) {
        ggml_opt_alloc(opt, true);
        std::vector<float> data(n);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = 0.01f * ((i + step) % 13);
        }
        ggml_backend_tensor_set(input, data.data(), 0, data.size() * sizeof(float));
        ggml_opt_eval(opt, nullptr);
    }
    std::vector<float> weights() {
        std::vector<float> result(n);
        ggml_backend_tensor_get(weight, result.data(), 0, result.size() * sizeof(float));
        return result;
    }
};

static void codec_checks() {
    {
        for (int64_t n : {int64_t(1), int64_t(31), int64_t(32), int64_t(127), int64_t(128), int64_t(4832)}) {
            const auto layout = ggml_opt_lowbit_get_layout(n);
            require(layout.momentum_bytes == size_t((n + 31) / 32 * 18), "Q4_0 scale or padding bytes missing");
            require(layout.statistic_bytes == size_t((n + layout.group - 1) / layout.group * 2), "statistic tail bytes missing");
            auto p = ggml_opt_get_default_optimizer_params(nullptr);
            p.adamw.wd = 0;
            std::vector<float> w(n, 1.0f), g(n, 0.5f);
            std::vector<uint8_t> m(layout.momentum_bytes, 0), v(layout.statistic_bytes, 0);
            ggml_opt_lowbit_step(layout, n, 1, p, w.data(), g.data(), m.data(), v.data());
            for (float value : w) {
                require(std::abs(value - (1.0f - p.adamw.alpha)) < 2e-6f, "first constant-gradient update differs from AdamW");
            }
            std::fill(g.begin(), g.end(), 0.0f);
            ggml_opt_lowbit_step(layout, n, 2, p, w.data(), g.data(), m.data(), v.data());
            for (float value : w) {
                require(std::isfinite(value), "zero-gradient update is not finite");
            }
        }
    }
    {
        const auto layout = ggml_opt_lowbit_get_layout(33);
        auto p = ggml_opt_get_default_optimizer_params(nullptr);
        p.adamw.gclip = 0;
        std::vector<float> w(33, 1), g(33, std::numeric_limits<float>::max());
        std::vector<uint8_t> m(layout.momentum_bytes, 0), v(layout.statistic_bytes, 0);
        ggml_opt_lowbit_step(layout, 33, 1, p, w.data(), g.data(), m.data(), v.data());
        require(w == std::vector<float>(33, 1), "overflowing gradient changed weights");
        require(m == std::vector<uint8_t>(m.size(), 0) && v == std::vector<uint8_t>(v.size(), 0), "overflowing gradient changed state");
    }
    bool rejected = false;
    try {
        ggml_opt_lowbit_get_layout(INT64_MAX);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "size overflow was accepted");
}

static void checkpoint_checks(ggml_opt_optimizer_type mode, const std::string & path) {
    fixture first(mode), resumed(mode);
    for (int i = 1; i <= 119; ++i) {
        first.step(i);
    }
    ggml_opt_lowbit_memory memory;
    require(ggml_opt_lowbit_get_memory(first.opt, &memory), "memory accounting failed");
    require(memory.parameters == uint64_t(first.n), "wrong parameter count");
    require(memory.packed_bytes == 3926, "wrong Gen57 state size");
    if (std::getenv("BADA_TEST_GPU")) {
        require(memory.host_state_bytes == 0, "persistent host state mirror exists");
        require(memory.device_buffer_bytes >= memory.packed_bytes, "device allocation missing");
    }
    printf("parameters=%llu packed=%llu host=%llu device_allocation=%llu metadata=%llu\n",
        (unsigned long long) memory.parameters, (unsigned long long) memory.packed_bytes,
        (unsigned long long) memory.host_state_bytes, (unsigned long long) memory.device_buffer_bytes,
        (unsigned long long) memory.metadata_bytes);
    require(ggml_opt_lowbit_save(first.opt, path.c_str()), "checkpoint save failed");
    auto initial = first.weights();
    ggml_backend_tensor_set(resumed.weight, initial.data(), 0, initial.size() * sizeof(float));
    require(ggml_opt_lowbit_load(resumed.opt, path.c_str()), "checkpoint load failed");
    require(ggml_opt_step(resumed.opt) == 119, "checkpoint step differs");
    for (int i = 120; i <= 128; ++i) {
        first.step(i);
        resumed.step(i);
    }
    require(first.weights() == resumed.weights(), "resumed training differs from uninterrupted training");
    require(ggml_opt_lowbit_save(first.opt, path.c_str()), "cannot refresh checkpoint");
    FILE * corrupt = fopen(path.c_str(), "r+b");
    require(corrupt != nullptr, "cannot open checkpoint for corruption check");
    require(fseek(corrupt, 24, SEEK_SET) == 0, "cannot seek checkpoint count");
    const uint8_t oversized_count[8] = {255,255,255,255,255,255,255,255};
    require(fwrite(oversized_count, 1, sizeof(oversized_count), corrupt) == sizeof(oversized_count), "cannot change checkpoint count");
    fclose(corrupt);
    require(!ggml_opt_lowbit_load(resumed.opt, path.c_str()), "unbounded checkpoint count was accepted");
    require(ggml_opt_lowbit_save(first.opt, path.c_str()), "cannot refresh checkpoint");
    corrupt = fopen(path.c_str(), "r+b");
    require(corrupt != nullptr && fseek(corrupt, 32, SEEK_SET) == 0, "cannot seek checkpoint hyperparameters");
    const int byte = fgetc(corrupt);
    require(byte != EOF && fseek(corrupt, 32, SEEK_SET) == 0, "cannot read checkpoint hyperparameter");
    fputc(byte ^ 1, corrupt);
    fclose(corrupt);
    require(!ggml_opt_lowbit_load(resumed.opt, path.c_str()), "mismatched checkpoint beta was accepted");
    require(first.weights() == resumed.weights(), "rejected checkpoint changed weights");
    require(ggml_opt_lowbit_save(first.opt, path.c_str()), "cannot refresh checkpoint");
    corrupt = fopen(path.c_str(), "r+b");
    const long state_offset = 64 + 24 + GGML_MAX_NAME + GGML_MAX_DIMS * 8;
    require(corrupt && fseek(corrupt, state_offset, SEEK_SET) == 0, "cannot seek momentum scale");
    const uint8_t infinity[2] = {0, 0x7c};
    require(fwrite(infinity, 1, 2, corrupt) == 2, "cannot corrupt momentum scale");
    fclose(corrupt);
    require(!ggml_opt_lowbit_load(resumed.opt, path.c_str()), "nonfinite momentum checkpoint was accepted");
    FILE * file = fopen(path.c_str(), "wb");
    require(file != nullptr, "cannot create truncated checkpoint");
    fputs("truncated", file);
    fclose(file);
    require(!ggml_opt_lowbit_load(resumed.opt, path.c_str()), "truncated checkpoint was accepted");
    require(ggml_opt_step(resumed.opt) == 128, "failed checkpoint load changed the step");
    ggml_opt_reset(resumed.opt, true);
    require(ggml_opt_step(resumed.opt) == 0, "optimizer reset did not reset the step");
    std::remove(path.c_str());
}

static void graph_checks() {
    fixture owner(GGML_OPT_OPTIMIZER_TYPE_BADA);
    for (int64_t n : {int64_t(33), int64_t(4832)}) {
        const auto layout = ggml_opt_lowbit_get_layout(n);
        auto * ctx = ggml_init({6 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        auto * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        auto * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        auto * m = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, layout.padded);
        auto * v = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, layout.statistic_bytes);
        auto * pars = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 10);
        ggml_set_param(w);
        auto * output = ggml_opt_step_adamw(ctx, w, g, m, v, pars);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, output);
        auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, owner.backend);
        ggml_backend_buffer_clear(buffer, 0);
        std::vector<float> expected(n, .1f), gradient(n), actual(n);
        std::vector<uint8_t> cm(layout.momentum_bytes, 0), cv(layout.statistic_bytes, 0);
        std::vector<uint8_t> dm(cm.size()), dv(cv.size());
        ggml_backend_tensor_set(w, expected.data(), 0, n * sizeof(float));
        auto p = ggml_opt_get_default_optimizer_params(nullptr);
        p.adamw.alpha = .001f;
        p.adamw.gclip = 0;
        for (int t = 1; t <= 180; ++t) {
            for (int64_t j = 0; j < n; ++j) {
                gradient[j] = .003f * std::sin(float(j * 7 + t) * .013f);
                if (t == 1 || t == 120) gradient[j] = (j & 1) ? .003f : -.003f;
                if (t == 2) gradient[j] = 0.0f;
            }
            float values[10] = {p.adamw.alpha, p.adamw.beta1, p.adamw.beta2, p.adamw.eps, p.adamw.wd,
                float(1.0 - std::pow(double(p.adamw.beta1), t)), float(1.0 - std::pow(double(p.adamw.beta2), t)), 0,
                t > 1 ? float(1.0 - std::pow(double(p.adamw.beta1), t - 1)) : 1.0f, float(t)};
            ggml_backend_tensor_set(g, gradient.data(), 0, n * sizeof(float));
            ggml_backend_tensor_set(pars, values, 0, sizeof(values));
            ggml_opt_lowbit_step(layout, n, t, p, expected.data(), gradient.data(), cm.data(), cv.data());
            require(ggml_backend_graph_compute(owner.backend, graph) == GGML_STATUS_SUCCESS, "BADA graph execution failed");
        }
        ggml_backend_tensor_get(w, actual.data(), 0, n * sizeof(float));
        ggml_backend_tensor_get(m, dm.data(), 0, dm.size());
        ggml_backend_tensor_get(v, dv.data(), 0, dv.size());
        for (int64_t j = 0; j < n; ++j) {
            if (std::abs(actual[j] - expected[j]) >= 2e-6f) {
                fprintf(stderr, "graph n=%lld j=%lld actual=%.9g expected=%.9g\n", (long long) n, (long long) j, actual[j], expected[j]);
            }
            require(std::abs(actual[j] - expected[j]) < 2e-6f, "BADA QAT graph differs from reference");
        }
        require(cm == dm && cv == dv, "BADA QAT graph packed state differs");
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
}

static ggml_opt_optimizer_params bada_qat_params(void *) {
    auto p = ggml_opt_get_default_optimizer_params(nullptr);
    p.adamw.momentum_type = GGML_TYPE_Q4_0;
    p.adamw.group_size = 8;
    return p;
}

static void master_alias_checks() {
    fixture owner(GGML_OPT_OPTIMIZER_TYPE_BADA);
    auto params = ggml_opt_default_params(owner.sched, GGML_OPT_LOSS_TYPE_SUM);
    params.optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT;
    params.get_opt_pars = bada_qat_params;
    auto opt = ggml_opt_init(params);
    auto before = owner.weights();
    ggml_opt_qat_register_param(opt, owner.weight);
    require(ggml_opt_qat_state_count(opt) == 1, "F32 master alias was not registered");
    auto * master = ggml_opt_qat_state_master(opt, 0);
    require(master->view_src == owner.weight && master->data == owner.weight->data, "F32 master allocated duplicate storage");
    const auto layout = ggml_opt_lowbit_get_layout(owner.n);
    auto * buffer = ggml_opt_qat_state_momentum(opt, 0)->buffer;
    require(ggml_backend_buffer_get_size(buffer) < owner.n * sizeof(float), "F32 state buffer includes a redundant master");
    require(ggml_nbytes(ggml_opt_qat_state_momentum(opt, 0)) == layout.momentum_bytes, "F32 alias momentum layout changed");
    ggml_backend_buffer_clear(buffer, 0);
    require(owner.weights() == before, "clearing optimizer state changed aliased F32 weights");
    ggml_opt_free(opt);
}

static std::vector<uint8_t> tensor_bytes(ggml_tensor * tensor) {
    std::vector<uint8_t> bytes(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
    return bytes;
}

static void writeback_checks(const std::vector<float> & initial, int steps = 128, int64_t columns = 0, bool add_gradient = false, bool unaligned = false) {
    fixture owner(GGML_OPT_OPTIMIZER_TYPE_BADA);
    const int64_t n = initial.size();
    if (!columns) columns = n;
    require(columns > 0 && n % columns == 0, "invalid tensor slice row size");
    const auto layout = ggml_opt_lowbit_get_layout(n);
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_NVFP4,
                      GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q2_0, GGML_TYPE_MXFP4}) {
        if (columns % ggml_blck_size(type)) continue;
        for (auto gradient_type : {GGML_TYPE_F32, GGML_TYPE_Q8_0}) {
            if (columns % ggml_blck_size(gradient_type) || (add_gradient && gradient_type != GGML_TYPE_F32)) continue;
            auto * ctx = ggml_init({28 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true});
            ggml_tensor * w[2], * g[2], * m[2], * v[2], * model[2];
            ggml_cgraph * graph[2];
            auto * pars = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 10);
            auto * extra = add_gradient ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, columns, n / columns) : nullptr;
            for (int k = 0; k < 2; ++k) {
                w[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, columns, n / columns);
                g[k] = ggml_new_tensor_2d(ctx, gradient_type, columns, n / columns);
                auto * packed_m = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, layout.padded + (unaligned ? 32 : 0));
                auto * packed_v = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, layout.statistic_bytes + (unaligned ? 1 : 0));
                m[k] = unaligned ? ggml_view_1d(ctx, packed_m, layout.padded, 1) : packed_m;
                v[k] = unaligned ? ggml_view_1d(ctx, packed_v, layout.statistic_bytes, 1) : packed_v;
                model[k] = ggml_new_tensor_2d(ctx, type, columns, n / columns);
                ggml_set_param(w[k]);
                auto * gradient = k == 0 && gradient_type != GGML_TYPE_F32 ? ggml_cast(ctx, g[k], GGML_TYPE_F32) : g[k];
                if (extra) {
                    gradient = ggml_add(ctx, gradient, extra);
                    if (k == 0) ggml_set_output(gradient);
                }
                auto * step = ggml_opt_step_adamw(ctx, w[k], gradient, m[k], v[k], pars);
                if (k == 0 && !add_gradient) ggml_set_output(step);
                auto * copy = ggml_cpy(ctx, step, model[k]);
                graph[k] = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph[k], copy);
                require(ggml_backend_supports_op(owner.backend, step), "backend rejected BADA gradient type");
                require(ggml_backend_supports_op(owner.backend, copy), "backend rejected BADA writeback type");
            }
            auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, owner.backend);
            require(buffer, "writeback buffer allocation failed");
            ggml_backend_buffer_clear(buffer, 0);
            for (int k = 0; k < 2; ++k) {
                ggml_backend_tensor_set(w[k], initial.data(), 0, n * sizeof(float));
            }
            auto p = ggml_opt_get_default_optimizer_params(nullptr);
            p.adamw.alpha = .001f;
            std::vector<float> gradient(n);
            if (extra) {
                std::vector<float> values(n);
                for (int64_t j = 0; j < n; ++j) {
                    values[j] = .002f * std::cos(float(j) * .017f);
                }
                ggml_backend_tensor_set(extra, values.data(), 0, n * sizeof(float));
            }
            std::vector<uint8_t> packed(ggml_row_size(gradient_type, n));
            double elapsed[2] = {};
            const int warmup = steps > 2 ? 2 : 0;
            for (int t = 1; t <= steps; ++t) {
                for (int64_t j = 0; j < n; ++j) {
                    gradient[j] = .003f * std::sin(float(j * 7 + t) * .013f);
                    if (t == 1 || t == 120) gradient[j] = (j & 1) ? .003f : -.003f;
                    if (t == 2) gradient[j] = 0.0f;
                }
                if (gradient_type == GGML_TYPE_Q8_0) {
                    const auto * traits = ggml_get_type_traits(gradient_type);
                    traits->from_float_ref(gradient.data(), packed.data(), n);
                    traits->to_float(packed.data(), gradient.data(), n);
                    ggml_backend_tensor_set(g[1], packed.data(), 0, packed.size());
                    ggml_backend_tensor_set(g[0], packed.data(), 0, packed.size());
                } else {
                    // Invalid gradients and a skipped overflow warp must preserve writeback.
                    if (t == 3) gradient[0] = std::numeric_limits<float>::quiet_NaN();
                    if (t == 4) gradient[n - 1] = std::numeric_limits<float>::infinity();
                    if (t == 5) gradient[0] = 1e20f;
                    ggml_backend_tensor_set(g[1], gradient.data(), 0, n * sizeof(float));
                }
                if (gradient_type == GGML_TYPE_F32) {
                    ggml_backend_tensor_set(g[0], gradient.data(), 0, n * sizeof(float));
                }
                float values[10] = {p.adamw.alpha, p.adamw.beta1, p.adamw.beta2, p.adamw.eps, p.adamw.wd,
                    float(1.0 - std::pow(double(p.adamw.beta1), t)), float(1.0 - std::pow(double(p.adamw.beta2), t)), 0,
                    t > 1 ? float(1.0 - std::pow(double(p.adamw.beta1), t - 1)) : 1.0f, float(t)};
                ggml_backend_tensor_set(pars, values, 0, sizeof(values));
                for (int launch = 0; launch < 2; ++launch) {
                    const int k = (launch + t) % 2;
                    const int64_t begin = ggml_time_us();
                    require(ggml_backend_graph_compute(owner.backend, graph[k]) == GGML_STATUS_SUCCESS, "writeback graph failed");
                    ggml_backend_synchronize(owner.backend);
                    if (t > warmup) elapsed[k] += ggml_time_us() - begin;
                }
                require(tensor_bytes(w[0]) == tensor_bytes(w[1]), "BADA master differs bit for bit");
                const auto reference = tensor_bytes(model[0]);
                const auto actual = tensor_bytes(model[1]);
                if (reference != actual) {
                    size_t byte = 0;
                    while (byte < reference.size() && reference[byte] == actual[byte]) ++byte;
                    fprintf(stderr, "writeback mismatch: type=%s gradient=%s step=%d byte=%zu reference=%u actual=%u\n",
                        ggml_type_name(type), ggml_type_name(gradient_type), t, byte, reference[byte], actual[byte]);
                }
                require(reference == actual, "BADA writeback differs bit for bit");
                require(tensor_bytes(m[0]) == tensor_bytes(m[1]), "BADA momentum differs bit for bit");
                require(tensor_bytes(v[0]) == tensor_bytes(v[1]), "BADA statistic differs bit for bit");
            }
            printf("writeback type=%s gradient=%s add=%d unaligned=%d elements=%lld columns=%lld steps=%d warmup=%d bit_exact=1 reference_us=%.3f fused_us=%.3f\n",
                ggml_type_name(type), ggml_type_name(gradient_type), int(add_gradient), int(unaligned), (long long) n, (long long) columns, steps, warmup, elapsed[0] / (steps - warmup), elapsed[1] / (steps - warmup));
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
    }
}

static void gradient_sum_checks() {
    fixture owner(GGML_OPT_OPTIMIZER_TYPE_BADA);
    const int64_t n = 128;
    const auto layout = ggml_opt_lowbit_get_layout(n);
    for (int mode = 0; mode < 6; ++mode) {
        auto * ctx = ggml_init({32 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true});
        auto * pars = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 10);
        auto * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 8);
        auto * extra = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mode == 2 ? 1 : 8, mode == 2 ? 1 : 16);
        auto * rhs = mode == 2 ? extra : ggml_cont(ctx, ggml_transpose(ctx, extra));
        if (mode == 4) rhs = ggml_transpose(ctx, extra);
        ggml_tensor * w[2], * m[2], * v[2], * sum[2], * observed[2];
        ggml_cgraph * graph[2];
        for (int k = 0; k < 2; ++k) {
            w[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 8);
            m[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, layout.padded);
            v[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, layout.statistic_bytes);
            ggml_set_param(w[k]);
            sum[k] = ggml_add(ctx, g, mode == 3 ? w[k] : rhs);
            if (k == 0 || mode == 1) ggml_set_output(sum[k]);
            auto * step = ggml_opt_step_adamw(ctx, w[k], sum[k], m[k], v[k], pars);
            graph[k] = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph[k], step);
            observed[k] = mode == 5 ? ggml_scale(ctx, sum[k], 2.0f) : nullptr;
            if (observed[k]) ggml_build_forward_expand(graph[k], observed[k]);
        }
        auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, owner.backend);
        require(buffer != nullptr, "gradient sum buffer allocation failed");
        ggml_backend_buffer_clear(buffer, 0);
        std::vector<float> initial(n, .1f), gradient(n), additional(ggml_nelements(extra));
        for (size_t j = 0; j < additional.size(); ++j) additional[j] = .002f * std::cos(float(j) * .031f);
        ggml_backend_tensor_set(extra, additional.data(), 0, ggml_nbytes(extra));
        for (auto * tensor : w) ggml_backend_tensor_set(tensor, initial.data(), 0, n * sizeof(float));
        auto p = ggml_opt_get_default_optimizer_params(nullptr);
        for (int t = 1; t <= 121; ++t) {
            for (int64_t j = 0; j < n; ++j) gradient[j] = .003f * std::sin(float(j * 7 + t) * .013f);
            float values[10] = {p.adamw.alpha, p.adamw.beta1, p.adamw.beta2, p.adamw.eps, p.adamw.wd,
                float(1.0 - std::pow(double(p.adamw.beta1), t)), float(1.0 - std::pow(double(p.adamw.beta2), t)), 0,
                t > 1 ? float(1.0 - std::pow(double(p.adamw.beta1), t - 1)) : 1.0f, float(t)};
            ggml_backend_tensor_set(g, gradient.data(), 0, n * sizeof(float));
            ggml_backend_tensor_set(pars, values, 0, sizeof(values));
            for (auto * gf : graph) require(ggml_backend_graph_compute(owner.backend, gf) == GGML_STATUS_SUCCESS, "gradient sum graph failed");
            require(tensor_bytes(w[0]) == tensor_bytes(w[1]), "gradient sum master differs");
            require(tensor_bytes(m[0]) == tensor_bytes(m[1]), "gradient sum momentum differs");
            require(tensor_bytes(v[0]) == tensor_bytes(v[1]), "gradient sum statistic differs");
            if (mode == 1) require(tensor_bytes(sum[0]) == tensor_bytes(sum[1]), "exposed gradient sum differs");
            if (mode == 5) require(tensor_bytes(observed[0]) == tensor_bytes(observed[1]), "shared gradient sum differs");
        }
        printf("gradient_sum mode=%d steps=121 bit_exact=1\n", mode);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
}

int main(int argc, char ** argv) {
    require(argc >= 2 && argc <= 5, "expected a scratch directory, optional F32 tensor slice, step count and row size");
    codec_checks();
    graph_checks();
    master_alias_checks();
    gradient_sum_checks();
    writeback_checks(std::vector<float>(33, .1f));
    writeback_checks(std::vector<float>(128, .1f));
    writeback_checks(std::vector<float>(128, .1f), 128, 0, false, true);
    writeback_checks(std::vector<float>(33, .1f), 128, 0, true);
    writeback_checks(std::vector<float>(128, .1f), 128, 0, true);
    if (argc >= 3) {
        FILE * file = std::fopen(argv[2], "rb");
        require(file != nullptr, "cannot open tensor slice");
        std::vector<float> initial(8 * 1024 * 1024);
        const size_t count = std::fread(initial.data(), sizeof(float), initial.size(), file);
        std::fclose(file);
        require(count > 0 && count % 64 == 0, "tensor slice must contain a multiple of 64 F32 values");
        const int64_t columns = argc == 5 ? std::atoll(argv[4]) : int64_t(count);
        require(columns > 0 && columns <= int64_t(count), "invalid row size");
        initial.resize(count - count % columns);
        const int steps = argc >= 4 ? std::atoi(argv[3]) : 128;
        require(steps > 0 && steps <= 100000, "invalid step count");
        writeback_checks(initial, steps, columns);
        writeback_checks(initial, steps, columns, true);
    }
    for (auto mode : {GGML_OPT_OPTIMIZER_TYPE_BADA}) {
        const std::string path = std::string(argv[1]) + "/" + ggml_opt_optimizer_name(mode) + ".state";
        checkpoint_checks(mode, path);
    }
    puts("BADA Gen57 codec, tail, optimizer integration, and checkpoint checks passed");
    return 0;
}
