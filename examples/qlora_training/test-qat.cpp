#include "qat-parabolic.h"
#include "qat.h"

#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-opt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void check(bool condition, const char * message) {
    if (!condition) {
        fprintf(stderr, "FAIL: %s\n", message);
        exit(1);
    }
}

static double rmse(const std::vector<float> & a, const std::vector<float> & b) {
    check(a.size() == b.size(), "RMSE shape mismatch");
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - b[i];
        sum += d * d;
    }
    return std::sqrt(sum / a.size());
}

static double cosine_similarity(const std::vector<float> & a, const std::vector<float> & b) {
    check(a.size() == b.size(), "cosine shape mismatch");
    double dot = 0.0;
    double a2 = 0.0;
    double b2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * b[i];
        a2 += (double) a[i] * a[i];
        b2 += (double) b[i] * b[i];
    }
    return a2 > 0.0 && b2 > 0.0 ? dot / std::sqrt(a2 * b2) : (a2 == 0.0 && b2 == 0.0 ? 1.0 : 0.0);
}

static void test_reference_trajectory(enum qat_weight_format format);

static qat_tensor_state make_state(enum qat_weight_format format, int64_t ne = 32) {
    if (format == QAT_WEIGHT_Q2_0 && ne == 32) {
        ne = 64;
    }
    std::vector<float> weight(ne, 0.5f);
    weight[0] = 1.0f;
    for (int64_t i = 1; i < ne; ++i) {
        weight[i] += 0.125f * std::sin((float) i);
    }
    qat_tensor_state state;
    std::string error;
    check(qat_tensor_state_init(state, format, weight.data(), weight.size(), error), error.c_str());
    return state;
}

static void test_zero_gradient(enum qat_weight_format format) {
    qat_tensor_state state = make_state(format);
    const std::vector<uint8_t> before = state.weight;
    std::vector<float> gradient(state.ne, 0.0f);
    qat_qlion_params params;
    qat_step_stats stats;
    std::string error;
    check(qat_tensor_state_step(state, gradient.data(), params, stats, error), error.c_str());
    check(state.weight == before, "zero gradient changed quantized weight");
    check(stats.weight_codes_changed == 0, "zero gradient changed weight codes");
    check(stats.residual_norm == 0.0, "zero gradient created a residual");
}

static void test_q4_0_residual_round_trip() {
    qat_tensor_state state = make_state(QAT_WEIGHT_MXFP4);
    std::vector<float> gradient(state.ne, 0.0f);
    gradient[1] = 1.0f;
    qat_qlion_params params;
    params.learning_rate = 0.007f;
    params.beta = 0.0f;
    params.beta2 = params.beta;
    qat_step_stats stats;
    std::string error;
    check(qat_tensor_state_step(state, gradient.data(), params, stats, error), error.c_str());
    std::vector<float> residual;
    check(qat_tensor_state_decode_residual(state, residual, error), error.c_str());
    check(ggml_validate_row_data(GGML_TYPE_Q4_0, state.residual.data(), state.residual.size()), "Q4_0 residual failed validation");
    check(std::isfinite(stats.residual_rmse), "residual RMSE is not finite");
    check(stats.residual_cosine_similarity > 0.99, "Q4_0 residual direction was not preserved");
    check(std::abs(residual[1]) > 0.0f, "Q4_0 residual lost a representable update");
}

static int run_tiny_updates(enum qat_weight_format format, bool feedback, int64_t & feedback_transitions) {
    qat_tensor_state state = make_state(format);
    const std::vector<uint8_t> before = state.weight;
    std::vector<float> gradient(state.ne, 0.0f);
    gradient[1] = 1.0f;
    qat_qlion_params params;
    params.learning_rate = 0.001f;
    params.beta = 0.0f;
    params.beta2 = params.beta;
    params.enable_residual = feedback;
    std::string error;
    feedback_transitions = 0;
    int first_change = -1;
    for (int step = 1; step <= 256; ++step) {
        qat_step_stats stats;
        check(qat_tensor_state_step(state, gradient.data(), params, stats, error), error.c_str());
        feedback_transitions += stats.feedback_code_transitions;
        if (first_change < 0 && state.weight != before) {
            first_change = step;
        }
        std::vector<float> residual;
        check(qat_tensor_state_decode_residual(state, residual, error), error.c_str());
        for (float value : residual) {
            check(std::isfinite(value), "residual became nonfinite");
            check(std::abs(value) < 1.0f, "residual became unbounded");
        }
    }
    return first_change;
}

static void test_error_feedback(enum qat_weight_format format) {
    int64_t transitions_feedback = 0;
    int64_t transitions_disabled = 0;
    const int change_feedback = run_tiny_updates(format, true, transitions_feedback);
    const int change_disabled = run_tiny_updates(format, false, transitions_disabled);
    check(change_feedback > 1, "tiny update changed the weight without accumulation");
    check(change_feedback <= 256, "error feedback did not produce a code transition");
    check(change_disabled < 0, "weight changed after residual feedback was disabled");
    check(transitions_feedback > 0, "feedback transition metric did not record a transition");
    check(transitions_disabled == 0, "disabled feedback recorded a transition");
}

static void test_q8_0_momentum_cycles() {
    qat_tensor_state state = make_state(QAT_WEIGHT_MXFP4);
    std::vector<float> gradient(state.ne);
    for (int i = 0; i < state.ne; ++i) {
        gradient[i] = 0.03f * std::sin((float) i);
    }
    qat_qlion_params params;
    params.learning_rate = 1.0e-5f;
    params.beta = 0.95f;
    params.beta2 = params.beta;
    std::vector<float> reference(state.ne, 0.0f);
    std::string error;
    for (int step = 0; step < 100; ++step) {
        qat_step_stats stats;
        check(qat_tensor_state_step(state, gradient.data(), params, stats, error), error.c_str());
        for (int64_t i = 0; i < state.ne; ++i) {
            reference[i] = params.beta * reference[i] + (1.0f - params.beta) * gradient[i];
        }
    }
    std::vector<float> momentum;
    check(qat_tensor_state_decode_momentum(state, momentum, error), error.c_str());
    check(rmse(reference, momentum) < 5.0e-4, "Q8_0 momentum drift exceeded tolerance");
}

static void test_zero_residual_blocks() {
    qat_tensor_state state = make_state(QAT_WEIGHT_Q4_0);
    std::vector<float> residual;
    std::string error;
    check(qat_tensor_state_decode_residual(state, residual, error), error.c_str());
    for (float value : residual) {
        check(value == 0.0f, "all-zero Q4_0 residual block decoded nonzero");
    }
    check(ggml_validate_row_data(GGML_TYPE_Q4_0, state.residual.data(), state.residual.size()), "all-zero Q4_0 residual block failed validation");
}

static void test_output_formats() {
    for (enum qat_weight_format format : { QAT_WEIGHT_MXFP4, QAT_WEIGHT_Q4_0, QAT_WEIGHT_Q2_0 }) {
        qat_tensor_state state = make_state(format);
        std::vector<float> gradient(state.ne, 0.0f);
        gradient[3] = -1.0f;
        qat_qlion_params params;
        qat_step_stats stats;
        std::string error;
        check(qat_tensor_state_step(state, gradient.data(), params, stats, error), error.c_str());
        const enum ggml_type type = qat_weight_ggml_type(format);
        check(state.weight.size() == ggml_row_size(type, state.ne), "output format byte size changed");
        check(ggml_validate_row_data(type, state.weight.data(), state.weight.size()), "output format failed GGML validation");
    }
}

static void test_q2_0_reference_trajectory() {
    test_reference_trajectory(QAT_WEIGHT_Q2_0);
}

static void test_nonfinite_gradient_guard() {
    qat_tensor_state state = make_state(QAT_WEIGHT_MXFP4);
    std::vector<float> gradient(state.ne, 0.0f);
    gradient[1] = NAN;
    gradient[2] = INFINITY;
    qat_qlion_params params;
    qat_step_stats stats;
    std::string error;
    check(qat_tensor_state_step(state, gradient.data(), params, stats, error), error.c_str());
    check(stats.nonfinite_gradients == 2, "nonfinite gradient count is incorrect");
    check(qat_tensor_state_validate(state, error), error.c_str());
}

static void test_reference_trajectory(enum qat_weight_format format) {
    qat_tensor_state state = make_state(format, 128);
    std::string error;
    std::vector<float> reference_weight;
    check(qat_tensor_state_decode_weight(state, reference_weight, error), error.c_str());
    std::vector<float> reference_momentum(state.ne, 0.0f);
    std::vector<float> gradient(state.ne);
    qat_qlion_params params;
    params.learning_rate = 0.0007f;
    params.beta = 0.9f;
    params.beta2 = params.beta;
    params.weight_decay = 0.01f;
    int64_t feedback_transitions = 0;
    qat_step_stats last_stats;
    for (int step = 0; step < 96; ++step) {
        for (int64_t i = 0; i < state.ne; ++i) {
            gradient[i] = 0.03f * std::sin(0.17f * (float) i + 0.09f * step);
            reference_momentum[i] = params.beta * reference_momentum[i] + (1.0f - params.beta) * gradient[i];
            const float direction = reference_momentum[i] > 0.0f ? 1.0f : (reference_momentum[i] < 0.0f ? -1.0f : 0.0f);
            reference_weight[i] -= params.learning_rate * (direction + params.weight_decay * reference_weight[i]);
        }
        check(qat_tensor_state_step(state, gradient.data(), params, last_stats, error), error.c_str());
        feedback_transitions += last_stats.feedback_code_transitions;
    }
    std::vector<float> actual_weight;
    std::vector<float> actual_momentum;
    check(qat_tensor_state_decode_weight(state, actual_weight, error), error.c_str());
    check(qat_tensor_state_decode_momentum(state, actual_momentum, error), error.c_str());
    const double weight_cosine = cosine_similarity(reference_weight, actual_weight);
    const double weight_rmse = rmse(reference_weight, actual_weight);
    const double momentum_cosine = cosine_similarity(reference_momentum, actual_momentum);
    const double momentum_rmse = rmse(reference_momentum, actual_momentum);
    check(std::isfinite(weight_rmse) && weight_cosine > 0.95, "quantized weight trajectory diverged from reference");
    check(std::isfinite(momentum_rmse) && momentum_cosine > 0.99, "Q8_0 momentum trajectory diverged from reference");
    check(std::isfinite(last_stats.residual_rmse) && std::isfinite(last_stats.residual_norm), "residual quality metrics are nonfinite");
    printf("QAT trajectory %s: weight_rmse=%.8g weight_cosine=%.8f momentum_rmse=%.8g momentum_cosine=%.8f residual_rmse=%.8g residual_cosine=%.8f residual_zero_rate=%.8f residual_saturation_rate=%.8f residual_norm=%.8g feedback_transitions=%ld\n",
        ggml_type_name(qat_weight_ggml_type(format)), weight_rmse, weight_cosine, momentum_rmse, momentum_cosine,
        last_stats.residual_rmse, last_stats.residual_cosine_similarity, last_stats.residual_zero_rate,
        last_stats.residual_saturation_rate, last_stats.residual_norm, (long) feedback_transitions);
}

static void test_state_resume_trajectory(enum qat_weight_format format) {
    qat_tensor_state uninterrupted = make_state(format, 128);
    qat_tensor_state resumed;
    qat_qlion_params params;
    params.learning_rate = 0.001f;
    params.beta = 0.91f;
    params.beta2 = params.beta;
    params.weight_decay = 0.02f;
    std::vector<float> gradient(uninterrupted.ne);
    std::string error;
    for (int step = 0; step < 64; ++step) {
        for (int64_t i = 0; i < uninterrupted.ne; ++i) {
            gradient[i] = 0.04f * std::cos(0.11f * (float) i + 0.07f * step);
        }
        qat_step_stats stats;
        check(qat_tensor_state_step(uninterrupted, gradient.data(), params, stats, error), error.c_str());
        if (step == 31) {
            resumed.format = uninterrupted.format;
            resumed.ne = uninterrupted.ne;
            resumed.weight = uninterrupted.weight;
            resumed.momentum = uninterrupted.momentum;
            resumed.residual = uninterrupted.residual;
            check(qat_tensor_state_validate(resumed, error), error.c_str());
        } else if (step > 31) {
            check(qat_tensor_state_step(resumed, gradient.data(), params, stats, error), error.c_str());
        }
    }
    check(uninterrupted.weight == resumed.weight, "resumed QAT weight differs from uninterrupted trajectory");
    check(uninterrupted.momentum == resumed.momentum, "resumed QAT momentum differs from uninterrupted trajectory");
    check(uninterrupted.residual == resumed.residual, "resumed QAT residual differs from uninterrupted trajectory");
}

static void test_fp32_residual_registration() {
    auto * backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    auto * sched = ggml_backend_sched_new(&backend, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    auto * ctx = ggml_init({ 4*ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * weights[] = {
        ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, 4),
        ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, 32, 4, 2),
        ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, 4),
        ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, 4),
    };
    const char * names[] = { "blk.5.attn_k.weight", "blk.5.ffn_up_exps.weight", "token_embd.weight", "output.weight" };
    for (int i = 0; i < 4; ++i) ggml_set_name(weights[i], names[i]);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    auto pars = ggml_opt_get_default_optimizer_params(nullptr);
    pars.qlion_qat.fp32_residual = true;
    auto params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
    params.optimizer = GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT;
    params.get_opt_pars = ggml_opt_get_constant_optimizer_params;
    params.get_opt_pars_ud = &pars;
    auto * opt = ggml_opt_init(params);
    for (int i = 0; i < 4; ++i) {
        ggml_opt_qat_register_param(opt, weights[i]);
        check(ggml_opt_qat_state_residual(opt, i)->type == (i == 0 ? GGML_TYPE_F32 : GGML_TYPE_Q4_0),
            "F32 residual must select supported dense parameters only");
    }
    ggml_opt_free(opt);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_free(backend);
}

static void test_fp32_residual(ggml_backend_dev_t device) {
    for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) for (auto gradient_type : {GGML_TYPE_F32, GGML_TYPE_Q8_0}) {
        auto * backend = ggml_backend_dev_init(device, nullptr);
        auto * ctx = ggml_init({16*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true});
        auto * w = ggml_new_tensor_1d(ctx, type, 128);
        ggml_set_param(w);
        auto * g = ggml_new_tensor_1d(ctx, gradient_type, 128);
        auto * m = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, 128);
        auto * r = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
        auto * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
        auto * graph = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(graph, ggml_opt_step_qlion_qat(ctx, w, g, m, r, p));
        auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        check(buffer != nullptr, "FP32 residual allocation failed");
        ggml_backend_buffer_clear(buffer, 0);
        const size_t block_bytes = ggml_type_size(type);
        std::vector<uint8_t> initial(ggml_nbytes(w), 0), actual(initial.size()), first(initial.size());
        std::vector<float> weights(128), gradient(128), residual(128), before(128);
        for (int block = 0; block < 4; ++block) {
            const float scales[] = {0.125f, 0.00390625f, 0.0001f, 0};
            const auto scale = ggml_fp32_to_fp16(scales[block]);
            std::memcpy(initial.data() + block*block_bytes, &scale, sizeof(scale));
            for (int j = 0; j < 32; ++j) {
                const int code = j%11 - 5;
                if (type == GGML_TYPE_Q8_0) ((int8_t *) (initial.data() + block*block_bytes + 2))[j] = code*16;
                else initial[block*block_bytes + 2 + j%16] |= (code + 8) << (j/16*4);
                gradient[block*32 + j] = code < 0 ? -1.0f : 1.0f;
                before[block*32 + j] = scales[block]*0.01f*(j%7 - 3);
            }
        }
        ggml_get_type_traits(type)->to_float(initial.data(), weights.data(), 128);
        const auto old_weights = weights;
        ggml_backend_tensor_set(w, initial.data(), 0, initial.size());
        ggml_backend_tensor_set(r, before.data(), 0, before.size()*sizeof(float));
        if (gradient_type == GGML_TYPE_F32) ggml_backend_tensor_set(g, gradient.data(), 0, 128*sizeof(float));
        else {
            std::vector<uint8_t> packed(ggml_nbytes(g));
            ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(gradient.data(), packed.data(), 128);
            ggml_backend_tensor_set(g, packed.data(), 0, packed.size());
        }
        const float alpha = 1e-7f;
        const float pars[] = {alpha, 0, 0, 0, 0, -32, 0, 0, 0};
        ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
        for (int step = 0; step <= 512; ++step) {
            check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "FP32 residual update failed");
            if (step == 0) ggml_backend_tensor_get(w, first.data(), 0, first.size());
        }
        ggml_backend_tensor_get(w, actual.data(), 0, actual.size());
        ggml_backend_tensor_get(r, residual.data(), 0, 128*sizeof(float));
        ggml_get_type_traits(type)->to_float(actual.data(), weights.data(), 128);
        check(actual != first, "FP32 error feedback did not change quantized weights");
        for (int j = 0; j < 128; ++j) {
            const double expected = double(old_weights[j]) + before[j] - 512*double(alpha)*gradient[j];
            check(std::isfinite(residual[j]) && std::abs(double(weights[j]) + residual[j] - expected) < 5e-7,
                "FP32 error feedback lost sub-quantum updates");
        }
        ggml_backend_buffer_free(buffer); ggml_free(ctx); ggml_backend_free(backend);
    }
}

static void test_preserve_weight_scale(ggml_backend_dev_t device) {
    for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        auto * backend = ggml_backend_dev_init(device, nullptr);
        auto * ctx = ggml_init({16*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true});
        auto * w = ggml_new_tensor_1d(ctx, type, 32);
        ggml_set_param(w);
        auto * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
        auto * m = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, 32);
        auto * r = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, 32);
        auto * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
        auto * step = ggml_opt_step_qlion_qat(ctx, w, g, m, r, p);
        auto * graph = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(graph, step);
        auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        check(buffer != nullptr, "scale preservation allocation failed");
        ggml_backend_buffer_clear(buffer, 0);
        std::vector<uint8_t> before(ggml_nbytes(w), 0), actual(before.size());
        const ggml_fp16_t scale = ggml_fp32_to_fp16(0.125f);
        std::memcpy(before.data(), &scale, sizeof(scale));
        for (int j = 0; j < 32; ++j) {
            if (type == GGML_TYPE_Q8_0) {
                ((int8_t *) (before.data() + 2))[j] = (j%13 - 6)*16;
            } else {
                before[2 + j%16] |= (j%13 + 2) << (j/16*4);
            }
        }
        std::vector<float> gradient(32, 1.0f), initial(32), decoded(32), residual(32);
        ggml_get_type_traits(type)->to_float(before.data(), initial.data(), 32);
        ggml_backend_tensor_set(w, before.data(), 0, before.size());
        ggml_backend_tensor_set(g, gradient.data(), 0, 32*sizeof(float));
        float pars[] = {0.001f, 0.9f, 0, 0, 0, -32, 0, 0, 0.9f};
        ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "zero LR projection failed");
        ggml_backend_tensor_get(w, actual.data(), 0, actual.size());
        check(actual == before, "zero LR changed a valid noncanonical weight block");
        std::vector<uint8_t> packed_residual(ggml_nbytes(r));
        ggml_backend_tensor_get(r, packed_residual.data(), 0, packed_residual.size());
        ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(packed_residual.data(), residual.data(), 32);
        check(std::all_of(residual.begin(), residual.end(), [](float v) { return v == 0; }), "zero LR created quantization error");
        pars[0] = 0.0001f;
        ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "small LR projection failed");
        ggml_backend_tensor_get(w, actual.data(), 0, actual.size());
        check(actual == before, "small update discarded the existing weight scale");
        pars[0] = 0.001f;
        ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
        for (int i = 0; i < 8; ++i) {
            check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "projection trajectory failed");
        }
        ggml_backend_tensor_get(w, actual.data(), 0, actual.size());
        ggml_get_type_traits(type)->to_float(actual.data(), decoded.data(), 32);
        ggml_backend_tensor_get(r, packed_residual.data(), 0, packed_residual.size());
        ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(packed_residual.data(), residual.data(), 32);
        for (int j = 0; j < 32; ++j) {
            check(std::abs(decoded[j] + residual[j] - (initial[j] - 0.0081f)) < 0.0001f, "projection lost small accumulated updates");
        }
        pars[0] = 0.125f;
        ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "large update projection failed");
        ggml_backend_tensor_get(w, actual.data(), 0, actual.size());
        check(actual != before, "scale preservation froze learning");
        ggml_backend_buffer_free(buffer); ggml_free(ctx); ggml_backend_free(backend);
    }
}

static void test_native_backend_step(
        enum qat_weight_format format,
        ggml_backend_dev_t device,
        bool required) {
    qat_tensor_state reference = make_state(format);
    const std::vector<uint8_t> weight_before = reference.weight;
    const std::vector<uint8_t> momentum_before = reference.momentum;
    const std::vector<uint8_t> residual_before = reference.residual;
    std::vector<float> gradient(reference.ne);
    for (int64_t i = 0; i < reference.ne; ++i) {
        gradient[i] = 0.05f * std::sin((float) i);
    }
    qat_qlion_params params;
    params.learning_rate = 0.003f;
    params.beta = 0.85f;
    params.beta2 = 0.99f;
    params.weight_decay = 0.01f;
    params.gradient_clip = 0.04f;
    qat_step_stats stats;
    std::string error;
    check(qat_tensor_state_step(reference, gradient.data(), params, stats, error), error.c_str());

    ggml_backend_t backend = device ? ggml_backend_dev_init(device, nullptr) : nullptr;
    if (!backend && !required) {
        printf("QAT backend test skipped: backend unavailable\n");
        return;
    }
    check(backend != nullptr, "failed to create QAT test backend");
    ggml_init_params init_params = {
        /*.mem_size   =*/ 16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(init_params);
    check(ctx != nullptr, "failed to create native QAT test context");
    ggml_tensor * weight = ggml_new_tensor_1d(ctx, qat_weight_ggml_type(format), reference.ne);
    ggml_set_param(weight);
    ggml_tensor * grad = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, reference.ne);
    ggml_tensor * momentum = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, reference.ne);
    ggml_tensor * residual = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, reference.ne);
    ggml_tensor * opt_params = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
    ggml_tensor * result = ggml_opt_step_qlion_qat(ctx, weight, grad, momentum, residual, opt_params);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "failed to allocate native QAT test tensors");

    const float native_params[] = { params.learning_rate, params.beta, params.weight_decay, params.gradient_clip, 0.0f, 0.0f, 0.0f, 0.0f, params.beta2 };
    ggml_backend_tensor_set(weight, weight_before.data(), 0, weight_before.size());
    ggml_backend_tensor_set(grad, gradient.data(), 0, gradient.size() * sizeof(float));
    ggml_backend_tensor_set(momentum, momentum_before.data(), 0, momentum_before.size());
    ggml_backend_tensor_set(residual, residual_before.data(), 0, residual_before.size());
    ggml_backend_tensor_set(opt_params, native_params, 0, sizeof(native_params));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "native backend QAT step failed");

    std::vector<uint8_t> weight_after(reference.weight.size());
    std::vector<uint8_t> momentum_after(reference.momentum.size());
    std::vector<uint8_t> residual_after(reference.residual.size());
    ggml_backend_tensor_get(weight, weight_after.data(), 0, weight_after.size());
    ggml_backend_tensor_get(momentum, momentum_after.data(), 0, momentum_after.size());
    ggml_backend_tensor_get(residual, residual_after.data(), 0, residual_after.size());
    check(weight_after == reference.weight, "native backend weight differs from reference");
    check(momentum_after == reference.momentum, "native backend momentum differs from reference");
    check(residual_after == reference.residual, "native backend residual differs from reference");

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void check_adaptive_residual(
        ggml_backend_dev_t device,
        const std::vector<uint8_t> & actual,
        const std::vector<uint8_t> & expected) {
    if (actual == expected) {
        return;
    }
    check(ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU, "CPU adaptive residual differs from reference");
    const int64_t ne = expected.size() / ggml_row_size(GGML_TYPE_Q4_0, 32) * 32;
    std::vector<float> ar(ne), rr(ne);
    ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(actual.data(), ar.data(), ne);
    ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(expected.data(), rr.data(), ne);
    for (int64_t ib = 0; ib < ne / 32; ++ib) {
        float maximum = 0;
        for (int j = 0; j < 32; ++j) {
            maximum = std::max(maximum, std::abs(rr[ib * 32 + j]));
        }
        for (int j = 0; j < 32; ++j) {
            // A signed-scale tie can put the two backends on opposite Q4_0 grids.
            check(std::isfinite(ar[ib * 32 + j]) && std::abs(ar[ib * 32 + j] - rr[ib * 32 + j]) <= 2 * maximum / 7 + 1e-6f,
                "adaptive residual exceeds quantization error bounds");
        }
    }
}

// Statistics are checked independently before testing the quantized update.
static void test_adaptive_statistics(ggml_backend_dev_t device, bool compact = false) {
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    check(backend != nullptr, "statistics backend init failed");
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * m = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, 544);
    ggml_tensor * state = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
    ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
    ggml_tensor * stats = ggml_qlion_qat_stats(ctx, m, state, p, compact);
    check(ggml_backend_supports_op(backend, stats), "backend does not support QLion statistics");
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, stats);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "statistics allocation failed");
    float pars[] = { 1, 0.9f, 0, 0, 0, compact ? -32.0f : 256.0f, 1, 2, 0.99f };
    const float initial[] = { 0, 0 };
    ggml_backend_tensor_set(state, initial, 0, sizeof(initial));
    ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
    std::vector<float> values(544);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = i / 32 + 1;
    }
    std::vector<uint8_t> quant(ggml_nbytes(m));
    std::vector<float> result(compact ? 10 : 27);
    const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (int step = 0; step < 3; ++step) {
        traits->from_float_ref(values.data(), quant.data(), 544);
        ggml_backend_tensor_set(m, quant.data(), 0, quant.size());
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "statistics compute failed");
        ggml_backend_tensor_get(stats, result.data(), 0, result.size() * sizeof(float));
        check(result[8] == pars[8], "statistics did not forward beta2");
        if (step == 0) {
            check(std::abs(result[9] - std::sqrt(105.0f)) < 1e-5f, "layer RMS is incorrect");
            for (int ib = 0; !compact && ib < 17; ++ib) {
                check(result[10 + ib] == (ib + 1) * (ib + 1), "block mean square is incorrect");
            }
        }
        check(step < 2 ? result[6] == -1 : std::abs(result[6] - std::sqrt(105.0f) / 2) < 1e-5f,
            "warmup threshold was not frozen after two samples");
        std::fill(values.begin(), values.end(), step == 0 ? 0.0f : 10.0f);
    }
    float saved[2];
    ggml_backend_tensor_get(state, saved, 0, sizeof(saved));
    check(saved[1] == 2, "warmup sample count kept growing");
    const ggml_fp16_t bad_scale = ggml_fp32_to_fp16(INFINITY);
    std::memcpy(quant.data(), &bad_scale, sizeof(bad_scale));
    ggml_backend_tensor_set(m, quant.data(), 0, quant.size());
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "nonfinite statistics compute failed");
    ggml_backend_tensor_get(stats, result.data(), 0, result.size() * sizeof(float));
    check((compact || result[10] == 0) && std::isfinite(result[9]) && result[6] == saved[0], "nonfinite momentum contaminated statistics");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void test_adaptive_backend_step(ggml_backend_dev_t device, bool fast = false) {
    for (qat_weight_format format : { QAT_WEIGHT_Q4_0, QAT_WEIGHT_MXFP4, QAT_WEIGHT_Q8_0 }) {
        for (int unit : { 1, 32, 256, -32 }) {
            for (float tau : { 0.0f, 1.0f, 1e30f }) {
                qat_tensor_state before = make_state(format, 544);
                std::vector<float> momentum(544), gradient(544, 0.5f);
                for (int ib = 0; ib < 17; ++ib) {
                    const float m = ib == 16 ? 16 : ib < 8 ? (ib % 2 ? 2 : 0) : (ib % 2 ? 8 : 4);
                    std::fill(momentum.begin() + ib * 32, momentum.begin() + (ib + 1) * 32, m);
                }
                std::fill(gradient.begin(), gradient.begin() + 32, 0);
                gradient[0] = NAN;
                gradient[1] = INFINITY;
                gradient[2] = -INFINITY;
                gradient[3] = 0;
                ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(momentum.data(), before.momentum.data(), 544);
                qat_tensor_state reference = before;
                const size_t wb = ggml_row_size(qat_weight_ggml_type(format), 32);
                const size_t mb = ggml_row_size(GGML_TYPE_Q8_0, 32);
                const size_t rb = ggml_row_size(GGML_TYPE_Q4_0, 32);
                for (int ib = 0; ib < 17; ++ib) {
                    const float rms = unit == 1 ? std::sqrt(592.0f / 17) : (unit == 32 || unit == -32) ? momentum[ib * 32] :
                        ib == 16 ? 16 : ib < 8 ? std::sqrt(2.0f) : std::sqrt(40.0f);
                    qat_tensor_state block;
                    block.format = format;
                    block.ne = 32;
                    block.weight.assign(before.weight.begin() + ib * wb, before.weight.begin() + (ib + 1) * wb);
                    block.momentum.assign(before.momentum.begin() + ib * mb, before.momentum.begin() + (ib + 1) * mb);
                    block.residual.assign(before.residual.begin() + ib * rb, before.residual.begin() + (ib + 1) * rb);
                    qat_qlion_params params;
                    params.learning_rate = rms > 0 ? 1.0f / (1.0f + tau / rms) : 0;
                    params.beta = 0.85f;
                    params.beta2 = params.beta;
                    params.weight_decay = 0.01f;
                    qat_step_stats ss;
                    std::string error;
                    // A subnormal update rounds to the unchanged target in the reference.
                    if (params.learning_rate == 0) {
                        params.learning_rate = 1e-30f;
                    }
                    check(qat_tensor_state_step(block, gradient.data() + ib * 32, params, ss, error), error.c_str());
                    std::copy(block.weight.begin(), block.weight.end(), reference.weight.begin() + ib * wb);
                    std::copy(block.momentum.begin(), block.momentum.end(), reference.momentum.begin() + ib * mb);
                    std::copy(block.residual.begin(), block.residual.end(), reference.residual.begin() + ib * rb);
                }
                ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
                check(backend != nullptr, "adaptive backend init failed");
                ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
                ggml_context * ctx = ggml_init(ip);
                ggml_tensor * w = ggml_new_tensor_1d(ctx, qat_weight_ggml_type(format), 544);
                ggml_set_param(w);
                ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 544);
                ggml_tensor * m = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, 544);
                ggml_tensor * r = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, 544);
                ggml_tensor * state = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
                ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
                ggml_tensor * stats = unit == -32 ? p : ggml_qlion_qat_stats(ctx, m, state, p, false);
                ggml_tensor * step = ggml_opt_step_qlion_qat(ctx, w, g, m, r, stats);
                check(ggml_backend_supports_op(backend, stats), "adaptive statistics unsupported");
                if (!ggml_backend_supports_op(backend, step)) {
                    check(format == QAT_WEIGHT_Q8_0, "adaptive INT4 update unsupported");
                    ggml_free(ctx);
                    ggml_backend_free(backend);
                    continue;
                }
                ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
                ggml_build_forward_expand(graph, step);
                ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
                check(buffer != nullptr, "adaptive allocation failed");
                ggml_backend_buffer_clear(buffer, 0);
                const float pars[] = { 1, 0.85f, 0.01f, 0, fast ? 1.0f : 0.0f, (float) unit, tau, 0, 0.85f };
                ggml_backend_tensor_set(w, before.weight.data(), 0, before.weight.size());
                ggml_backend_tensor_set(m, before.momentum.data(), 0, before.momentum.size());
                ggml_backend_tensor_set(r, before.residual.data(), 0, before.residual.size());
                ggml_backend_tensor_set(g, gradient.data(), 0, gradient.size() * sizeof(float));
                ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
                check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "adaptive step failed");
                std::vector<uint8_t> actual(reference.weight.size());
                ggml_backend_tensor_get(w, actual.data(), 0, actual.size());
                check(actual == reference.weight, "adaptive weight differs from independent reference");
                actual.resize(reference.momentum.size());
                ggml_backend_tensor_get(m, actual.data(), 0, actual.size());
                if (!fast) {
                    check(actual == reference.momentum, "adaptive scaling changed momentum quantization");
                } else {
                    std::vector<float> am(544), rm(544);
                    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(actual.data(), am.data(), 544);
                    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(reference.momentum.data(), rm.data(), 544);
                    for (int i = 0; i < 544; ++i) {
                        ggml_fp16_t reference_scale;
                        std::memcpy(&reference_scale, reference.momentum.data() + (i / 32) * ggml_row_size(GGML_TYPE_Q8_0, 32), sizeof(reference_scale));
                        const float tolerance = 0.5f * (std::abs(momentum[i]) / 128 + std::abs(ggml_fp16_to_fp32(reference_scale))) + 1e-5f;
                        check(std::isfinite(am[i]) && std::abs(am[i] - rm[i]) <= tolerance,
                            "adaptive fast momentum exceeds Q8_0 scale error");
                    }
                }
                actual.resize(reference.residual.size());
                ggml_backend_tensor_get(r, actual.data(), 0, actual.size());
                check_adaptive_residual(device, actual, reference.residual);
                ggml_backend_buffer_free(buffer);
                ggml_free(ctx);
                ggml_backend_free(backend);
            }
        }
    }
}

static void check_state_decodes(const char * what, const std::vector<uint8_t> & bytes, enum ggml_type type,
        int64_t ne, const std::vector<float> & expected) {
    std::vector<float> decoded(ne);
    ggml_get_type_traits(type)->to_float(bytes.data(), decoded.data(), ne);
    for (int64_t ib = 0; ib < ne / 32; ++ib) {
        float maximum = 0;
        for (int j = 0; j < 32; ++j) {
            maximum = std::max(maximum, std::abs(expected[ib * 32 + j]));
        }
        for (int j = 0; j < 32; ++j) {
            const float value = decoded[ib * 32 + j];
            check(std::isfinite(value) && std::abs(value - expected[ib * 32 + j]) <= 0.15f * maximum + 1e-4f, what);
        }
    }
}

static void test_adaptive_iq4_states(ggml_backend_dev_t device) {
    const int64_t ne = 544;
    const int64_t nb = ne / 32;
    const float lr = 0.5f;
    const float beta = 0.85f;
    const float wd = 0.01f;
    const float tau = 0.1f;
    for (const ggml_type mt : { GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL }) {
        for (const ggml_type rt : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL }) {
            for (const int unit : { -32, -1, -2, 32 }) {
                const bool fused = unit < 0;
                qat_tensor_state before = make_state(QAT_WEIGHT_Q4_0, ne);
                std::vector<float> mv(ne);
                for (int64_t i = 0; i < ne; ++i) {
                    mv[i] = ((i / 32) % 4 == 3 ? -1.0f : 1.0f) * (float) ((i % 13) * (i / 97 + 1));
                }
                std::vector<float> rv(ne);
                for (int64_t i = 0; i < ne; ++i) {
                    rv[i] = 0.25f * std::sin((float) i);
                }
                std::vector<uint8_t> m0(ggml_row_size(mt, ne));
                std::vector<uint8_t> r0(ggml_row_size(rt, ne));
                ggml_get_type_traits(mt)->from_float_ref(mv.data(), m0.data(), ne);
                ggml_get_type_traits(rt)->from_float_ref(rv.data(), r0.data(), ne);
                std::vector<float> gmv(ne), grv(ne);
                ggml_get_type_traits(mt)->to_float(m0.data(), gmv.data(), ne);
                ggml_get_type_traits(rt)->to_float(r0.data(), grv.data(), ne);
                std::vector<float> wv(ne);
                ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(before.weight.data(), wv.data(), ne);
                std::vector<float> gradient(ne, 0.5f);
                gradient[0] = NAN;
                gradient[1] = INFINITY;
                gradient[2] = -INFINITY;
                ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
                check(backend != nullptr, "iq4 state backend init failed");
                ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
                ggml_context * ctx = ggml_init(ip);
                ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, ne);
                ggml_set_param(w);
                ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne);
                ggml_tensor * m = ggml_new_tensor_1d(ctx, mt, ne);
                ggml_tensor * r = ggml_new_tensor_1d(ctx, rt, ne);
                ggml_tensor * state = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
                ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
                ggml_tensor * stats = fused ? p : ggml_qlion_qat_stats(ctx, m, state, p, false);
                ggml_tensor * step = ggml_opt_step_qlion_qat(ctx, w, g, m, r, stats);
                check(ggml_backend_supports_op(backend, step), "iq4 state step unsupported");
                ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
                ggml_build_forward_expand(graph, step);
                ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
                check(buffer != nullptr, "iq4 state allocation failed");
                ggml_backend_buffer_clear(buffer, 0);
                const float pars[] = { lr, beta, wd, 0.0f, 0.0f, (float) unit, tau, 0.0f, beta };
                ggml_backend_tensor_set(w, before.weight.data(), 0, before.weight.size());
                ggml_backend_tensor_set(m, m0.data(), 0, m0.size());
                ggml_backend_tensor_set(r, r0.data(), 0, r0.size());
                ggml_backend_tensor_set(g, gradient.data(), 0, gradient.size() * sizeof(float));
                ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
                check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "iq4 state step failed");
                std::vector<float> alpha(ne, lr);
                if (unit == -32 || unit == 32) {
                    for (int64_t ib = 0; ib < nb; ++ib) {
                        float sum = 0;
                        for (int j = 0; j < 32; ++j) {
                            sum += gmv[ib * 32 + j] * gmv[ib * 32 + j];
                        }
                        const float rms = std::sqrt(sum / 32);
                        const float scale = rms > 0 ? lr / (1.0f + tau / rms) : 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            alpha[ib * 32 + j] = scale;
                        }
                    }
                } else if (unit == -1) {
                    for (int64_t i = 0; i < ne; ++i) {
                        const float a = std::abs(gmv[i]);
                        alpha[i] = a > 0 ? lr * a / (a + tau) : 0.0f;
                    }
                }
                std::vector<float> want_m(ne), want_w(ne);
                for (int64_t i = 0; i < ne; ++i) {
                    const float gv = std::isfinite(gradient[i]) ? gradient[i] : 0.0f;
                    float mn = beta * gmv[i] + (1.0f - beta) * gv;
                    if (!std::isfinite(mn)) {
                        mn = 0.0f;
                    }
                    mn = std::max(-128.0f * 65504.0f, std::min(128.0f * 65504.0f, mn));
                    want_m[i] = mn;
                    if (unit == -2) {
                        const float a = std::abs(mn);
                        alpha[i] = a > 0 ? lr * a / (a + tau) : 0.0f;
                    }
                    const float direction = mn > 0.0f ? 1.0f : (mn < 0.0f ? -1.0f : 0.0f);
                    want_w[i] = wv[i] + grv[i] - alpha[i] * (direction + wd * wv[i]);
                }
                std::vector<uint8_t> actual_m(m0.size()), actual_r(r0.size()), actual_w(before.weight.size());
                ggml_backend_tensor_get(m, actual_m.data(), 0, actual_m.size());
                ggml_backend_tensor_get(r, actual_r.data(), 0, actual_r.size());
                ggml_backend_tensor_get(w, actual_w.data(), 0, actual_w.size());
                check_state_decodes("iq4 state momentum exceeds quantization error", actual_m, mt, ne, want_m);
                check_state_decodes("iq4 state weight exceeds quantization error", actual_w, GGML_TYPE_Q4_0, ne, want_w);
                // The stored residual must equal target minus the requantized weight.
                std::vector<float> wd_(ne), want_r(ne);
                ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(actual_w.data(), wd_.data(), ne);
                for (int64_t i = 0; i < ne; ++i) {
                    want_r[i] = want_w[i] - wd_[i];
                }
                check_state_decodes("iq4 state residual exceeds quantization error", actual_r, rt, ne, want_r);
                if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU && mt == GGML_TYPE_Q8_0) {
                    std::vector<uint8_t> expect_m(m0.size());
                    ggml_get_type_traits(mt)->from_float_ref(want_m.data(), expect_m.data(), ne);
                    check(actual_m == expect_m, "CPU Q8_0 momentum bytes changed under iq4 state test");
                }
                ggml_backend_buffer_free(buffer);
                ggml_free(ctx);
                ggml_backend_free(backend);
            }
        }
    }
}

static void test_adaptive_update_variants(ggml_backend_dev_t device, bool fused = false) {
    for (int variant = 0; variant < 6; ++variant) {
        const int64_t ne = variant == 2 ? 512 : 256;
        qat_tensor_state initial = make_state(QAT_WEIGHT_Q4_0, ne);
        std::vector<float> mv(ne), full_gradient(ne, 1);
        for (int64_t i = 0; i < ne; ++i) {
            mv[i] = i / 32 + 1;
            if ((variant == 3 || variant == 4) && (i / 64) % 2 == 0) {
                full_gradient[i] = 0;
            } else if (variant == 5 && (i / 64) % 2 != 0) {
                full_gradient[i] = 2;
            }
        }
        const auto * mt = ggml_get_type_traits(GGML_TYPE_Q8_0);
        mt->from_float_ref(mv.data(), initial.momentum.data(), ne);
        qat_tensor_state expected = initial;
        for (int64_t ib = 0; ib < ne / 32; ++ib) {
            if ((variant == 3 || variant == 4) && (ib / 2) % 2 == 0) {
                continue;
            }
            qat_tensor_state block;
            block.format = QAT_WEIGHT_Q4_0;
            block.ne = 32;
            block.weight.resize(18);
            std::memcpy(block.weight.data(), initial.weight.data() + ib * 18, 18);
            block.residual.resize(18);
            std::memcpy(block.residual.data(), initial.residual.data() + ib * 18, 18);
            block.momentum.resize(34);
            std::memcpy(block.momentum.data(), initial.momentum.data() + ib * 34, 34);
            qat_qlion_params qp;
            qp.learning_rate = 0.03125f * (1.0f / (1.0f + 1.0f / (float) (ib + 1)));
            qp.beta = 0;
            qp.beta2 = qp.beta;
            qat_step_stats ss;
            std::string error;
            check(qat_tensor_state_step(block, full_gradient.data() + ib * 32, qp, ss, error), error.c_str());
            std::copy(block.weight.begin(), block.weight.end(), expected.weight.begin() + ib * 18);
            std::copy(block.momentum.begin(), block.momentum.end(), expected.momentum.begin() + ib * 34);
            std::copy(block.residual.begin(), block.residual.end(), expected.residual.begin() + ib * 18);
        }
        ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
        check(backend != nullptr, "adaptive variant backend init failed");
        ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, 64, 4, variant == 2 ? 2 : 1);
        ggml_set_param(w);
        ggml_tensor * m = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 64, 4, variant == 2 ? 2 : 1);
        ggml_tensor * r = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, 64, 4, variant == 2 ? 2 : 1);
        ggml_tensor * state = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
        ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
        ggml_tensor * stats = fused ? p : ggml_qlion_qat_stats(ctx, m, state, p, false);
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, variant == 2 ? 2 : 1);
        ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 1, variant == 2 ? 2 : 1);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, variant == 2 ? 1 : 2, variant == 2 ? 2 : 1);
        ggml_tensor * count = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor * sparse = ggml_new_tensor_2d(ctx, variant == 4 ? GGML_TYPE_Q8_0 : GGML_TYPE_F32, 64, 2);
        ggml_tensor * g = ggml_new_tensor_3d(ctx, variant == 1 ? GGML_TYPE_Q8_0 : GGML_TYPE_F32, 64, 4, 1);
        ggml_tensor * step = nullptr;
        switch (variant) {
            case 0: case 1: step = ggml_opt_step_qlion_qat(ctx, w, g, m, r, stats); break;
            case 2: step = ggml_opt_step_qlion_qat_id(ctx, w, a, b, ids, m, r, stats); break;
            case 3: step = ggml_opt_step_qlion_qat_rows(ctx, w, sparse, ids, m, r, stats); break;
            case 4: step = ggml_opt_step_qlion_qat_sparse_rows(ctx, w, sparse, ids, count, m, r, stats); break;
            case 5: step = ggml_opt_step_qlion_qat_tied(ctx, w, a, b, sparse, ids, m, r, stats); break;
        }
        if (!ggml_backend_supports_op(backend, step)) {
            printf("Adaptive variant %d unsupported on %s\n", variant, ggml_backend_dev_name(device));
            ggml_free(ctx);
            ggml_backend_free(backend);
            continue;
        }
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(graph, step);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        check(buffer != nullptr, "adaptive variant allocation failed");
        ggml_backend_buffer_clear(buffer, 0);
        ggml_backend_tensor_set(w, initial.weight.data(), 0, initial.weight.size());
        ggml_backend_tensor_set(m, initial.momentum.data(), 0, initial.momentum.size());
        ggml_backend_tensor_set(r, initial.residual.data(), 0, initial.residual.size());
        const float pars[] = { 0.03125f, 0, 0, 0, 0, fused ? -32.0f : 32.0f, 1, 0, 0 };
        ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
        const int32_t routes[] = { 1, variant == 2 ? 0 : 3 };
        const int32_t nrows = 2;
        ggml_backend_tensor_set(ids, routes, 0, sizeof(routes));
        ggml_backend_tensor_set(count, &nrows, 0, sizeof(nrows));
        for (ggml_tensor * t : { a, b, sparse, g }) {
            std::vector<float> ones(ggml_nelements(t), 1);
            if (t->type == GGML_TYPE_Q8_0) {
                std::vector<uint8_t> q(ggml_nbytes(t));
                mt->from_float_ref(ones.data(), q.data(), ones.size());
                ggml_backend_tensor_set(t, q.data(), 0, q.size());
            } else {
                ggml_backend_tensor_set(t, ones.data(), 0, ones.size() * sizeof(float));
            }
        }
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "adaptive variant step failed");
        std::vector<uint8_t> actual(expected.weight.size());
        ggml_backend_tensor_get(w, actual.data(), 0, actual.size());
        check(actual == expected.weight, "adaptive fused variant used wrong block LR");
        actual.resize(expected.momentum.size());
        ggml_backend_tensor_get(m, actual.data(), 0, actual.size());
        check(actual == expected.momentum, "adaptive fused variant changed momentum or untouched rows");
        actual.resize(expected.residual.size());
        ggml_backend_tensor_get(r, actual.data(), 0, actual.size());
        check_adaptive_residual(device, actual, expected.residual);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
}

static void test_qlion2_q2_groups(ggml_backend_dev_t device) {
    qat_tensor_state initial = make_state(QAT_WEIGHT_Q2_0, 128);
    std::vector<float> mv(128), gradient(128, 1), weights(128), target(128);
    for (int i = 0; i < 128; ++i) {
        mv[i] = i / 32 + 1;
    }
    const auto * wt = ggml_get_type_traits(GGML_TYPE_Q2_0);
    const auto * mt = ggml_get_type_traits(GGML_TYPE_Q8_0);
    mt->from_float_ref(mv.data(), initial.momentum.data(), 128);
    mt->to_float(initial.momentum.data(), mv.data(), 128);
    wt->to_float(initial.weight.data(), weights.data(), 128);
    for (int ib = 0; ib < 4; ++ib) {
        float sum = 0;
        for (int j = 0; j < 32; ++j) {
            sum += mv[ib * 32 + j] * mv[ib * 32 + j];
        }
        const float rms = std::sqrt(sum / 32);
        const float alpha = 0.125f / (1 + 1 / rms);
        for (int j = 0; j < 32; ++j) {
            target[ib * 32 + j] = weights[ib * 32 + j] - alpha;
        }
    }
    std::vector<uint8_t> expected(initial.weight.size());
    wt->from_float_ref(target.data(), expected.data(), 128);
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_Q2_0, 128);
    ggml_set_param(w);
    ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
    ggml_tensor * m = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, 128);
    ggml_tensor * r = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, 128);
    ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
    ggml_tensor * step = ggml_opt_step_qlion_qat(ctx, w, g, m, r, p);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, step);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "QLion2 Q2 allocation failed");
    ggml_backend_buffer_clear(buffer, 0);
    const float pars[] = { 0.125f, 0, 0, 0, 0, -32, 1, 0, 0 };
    ggml_backend_tensor_set(w, initial.weight.data(), 0, initial.weight.size());
    ggml_backend_tensor_set(m, initial.momentum.data(), 0, initial.momentum.size());
    ggml_backend_tensor_set(g, gradient.data(), 0, gradient.size() * sizeof(float));
    ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "QLion2 Q2 step failed");
    std::vector<uint8_t> actual(expected.size());
    ggml_backend_tensor_get(w, actual.data(), 0, actual.size());
    check(actual == expected, "QLion2 Q2 did not use independent 32-element group LRs");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void test_qlion2_warmup_trajectory(ggml_backend_dev_t device) {
    for (qat_weight_format format : { QAT_WEIGHT_Q4_0, QAT_WEIGHT_MXFP4, QAT_WEIGHT_Q8_0 }) {
        qat_tensor_state initial = make_state(format, 544);
        ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
        ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w[2], * m[2], * r[2], * p[2], * state[2], * step[2], * stats[2];
        ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 544);
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 32, false);
        for (int fused = 0; fused < 2; ++fused) {
            w[fused] = ggml_new_tensor_1d(ctx, qat_weight_ggml_type(format), 544);
            ggml_set_param(w[fused]);
            m[fused] = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, 544);
            r[fused] = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, 544);
            state[fused] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
            p[fused] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
            stats[fused] = ggml_qlion_qat_stats(ctx, m[fused], state[fused], p[fused], fused != 0);
            stats[fused]->op_params[0] = fused;
            step[fused] = ggml_opt_step_qlion_qat(ctx, w[fused], g, m[fused], r[fused], stats[fused]);
            ggml_build_forward_expand(graph, step[fused]);
        }
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        check(buffer != nullptr, "QLion2 trajectory allocation failed");
        ggml_backend_buffer_clear(buffer, 0);
        for (int fused = 0; fused < 2; ++fused) {
            const float pars[] = { 0.03125f, 0.85f, 0, 0, 0, fused ? -32.0f : 32.0f, 1, 2, 0.85f };
            ggml_backend_tensor_set(w[fused], initial.weight.data(), 0, initial.weight.size());
            ggml_backend_tensor_set(p[fused], pars, 0, sizeof(pars));
        }
        std::vector<float> gradient(544);
        for (int iter = 0; iter < 8; ++iter) {
            for (int i = 0; i < 544; ++i) {
                gradient[i] = (i / 32 + 1) * (iter % 3 == 0 ? -0.5f : 0.25f);
            }
            ggml_backend_tensor_set(g, gradient.data(), 0, gradient.size() * sizeof(float));
            check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "QLion2 warmup trajectory failed");
            for (auto pair : { std::make_pair(w[0], w[1]), std::make_pair(m[0], m[1]), std::make_pair(r[0], r[1]) }) {
                std::vector<uint8_t> a(ggml_nbytes(pair.first)), b(a.size());
                ggml_backend_tensor_get(pair.first, a.data(), 0, a.size());
                ggml_backend_tensor_get(pair.second, b.data(), 0, b.size());
                check(a == b, "QLion2 warmup/frozen trajectory differs from QLion32");
            }
            float a[2], b[2];
            ggml_backend_tensor_get(state[0], a, 0, sizeof(a));
            ggml_backend_tensor_get(state[1], b, 0, sizeof(b));
            check(std::abs(a[0] - b[0]) < 1e-6f && a[1] == b[1], "QLion2 warmup threshold differs from QLion32");
            if (iter >= 2) {
                float unused_rms;
                ggml_backend_tensor_get(stats[1], &unused_rms, 9 * sizeof(float), sizeof(float));
                check(unused_rms == 0, "frozen QLion2 statistics still computed the layer RMS");
            }
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
}

static void test_training_cache_gradient(ggml_backend_dev_t device) {
    for (bool transposed : { false, true }) {
        ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
        const bool cpu_only = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU;
        ggml_backend_t cpu = cpu_only ? backend : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_backend_t backends[] = { backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, cpu_only ? 1 : 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
        ggml_init_params ip = { GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * values = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, transposed ? 1 : 2, transposed ? 4 : 2);
        ggml_set_param(values);
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, transposed ? 1 : 2, transposed ? 12 : 6);
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, transposed ? 4 : 2);
        ggml_tensor * stored = ggml_set_rows(ctx, cache, values, ids);
        ggml_set_op_params_i32(stored, 0, 1);
        ggml_tensor * view = ggml_view_2d(ctx, stored, transposed ? 4 : 2, transposed ? 2 : 4,
            (transposed ? 6 : 2) * sizeof(float), (transposed ? 1 : 2) * sizeof(float));
        ggml_tensor * coefficients = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, view->ne[0], view->ne[1]);
        ggml_tensor * output = ggml_sum(ctx, ggml_mul(ctx, view, coefficients));
        ggml_opt_params params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
        params.optimizer = GGML_OPT_OPTIMIZER_TYPE_SGD;
        params.ctx_compute = ctx;
        params.inputs = values;
        params.outputs = output;
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_buffer_clear(buffer, 0);
        const int64_t indices[] = { 1, 4 };
        const int64_t transposed_indices[] = { 1, 7, 4, 10 };
        const float before[] = { 1, 2, 3, 4 };
        const float coefficients_host[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        const float multipliers[] = { 1, 2, 7, 8 };
        const float transposed_multipliers[] = { 1, 5, 4, 8 };
        std::vector<float> past(12, 0.25f);
        ggml_backend_tensor_set(cache, past.data(), 0, ggml_nbytes(cache));
        ggml_backend_tensor_set(ids, transposed ? transposed_indices : indices, 0, ggml_nbytes(ids));
        ggml_backend_tensor_set(values, before, 0, sizeof(before));
        ggml_backend_tensor_set(coefficients, coefficients_host, 0, sizeof(coefficients_host));
        ggml_opt_context_t opt = ggml_opt_init(params);
        ggml_opt_alloc(opt, true);
        ggml_set_zero(ggml_opt_labels(opt));
        ggml_opt_result_t result = ggml_opt_result_init();
        ggml_opt_eval(opt, result);
        float after[4];
        ggml_backend_tensor_get(values, after, 0, sizeof(after));
        const float alpha = ggml_opt_get_default_optimizer_params(nullptr).sgd.alpha;
        for (int i = 0; i < 4; ++i) {
            const float gradient = (transposed ? 119 : 125) * (transposed ? transposed_multipliers[i] : multipliers[i]);
            check(std::isfinite(after[i]) && std::abs(after[i] - (before[i] - alpha * gradient)) < 1e-5f,
                "training cache gradient has wrong row, offset, or transposed V layout");
        }
        std::vector<float> cache_after(12);
        ggml_backend_tensor_get(cache, cache_after.data(), 0, ggml_nbytes(cache));
        for (int i = 0; i < 12; ++i) {
            const bool current = transposed ? i == 1 || i == 7 || i == 4 || i == 10 : i / 2 == 1 || i / 2 == 4;
            check(current || cache_after[i] == past[i], "past cache rows received gradients");
        }
        ggml_opt_result_free(result);
        ggml_opt_free(opt);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_sched_free(sched);
        if (!cpu_only) { ggml_backend_free(cpu); }
        ggml_backend_free(backend);
    }
}

static void test_small_q8_accumulator(ggml_backend_dev_t device) {
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * accumulator = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, 32);
    ggml_tensor * grad = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, 32);
    ggml_tensor * result = ggml_acc_qlion_qat(ctx, accumulator, grad, true);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "small Q8 accumulator allocation failed");
    std::vector<float> values(32, 0.25f);
    std::vector<uint8_t> expected(ggml_nbytes(grad)), actual(expected.size());
    ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(values.data(), expected.data(), 32);
    ggml_backend_tensor_set(grad, expected.data(), 0, expected.size());
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "small Q8 accumulator reset failed");
    ggml_backend_tensor_get(accumulator, actual.data(), 0, actual.size());
    check(actual == expected, "small Q8 accumulator reset changed gradient bytes");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void test_quantized_microgradient_accumulator(ggml_backend_dev_t device) {
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    check(backend != nullptr, "microgradient backend init failed");
    for (int64_t cols : { 32, 96, 704 }) {
        ggml_context * ctx = ggml_init({ 16*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true });
        auto * grad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, 5);
        auto * reference = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, cols, 5);
        auto * fused = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, cols, 5);
        auto * quantized = ggml_cast(ctx, grad, GGML_TYPE_Q8_0);
        auto * a = ggml_acc_qlion_qat(ctx, reference, quantized, true);
        auto * b = ggml_acc_qlion_qat(ctx, fused, grad, true);
        b->op_params[2] = 1;
        if (!ggml_backend_supports_op(backend, b)) {
            ggml_free(ctx);
            continue;
        }
        auto * graph = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(graph, a);
        ggml_build_forward_expand(graph, b);
        auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        check(buffer != nullptr, "microgradient allocation failed");
        ggml_backend_buffer_clear(buffer, 0);
        std::vector<float> values(cols * 5);
        std::vector<uint8_t> expected(ggml_nbytes(reference)), actual(expected.size());
        for (int step = 0; step < 8; ++step) {
            for (size_t i = 0; i < values.size(); ++i) {
                const int lane = i % 32;
                switch (step) {
                    case 0: values[i] = lane % 2 ? -0.0f : 0.0f; break;
                    case 1: values[i] = (int(i % 113) - 56) * 0.00703125f; break;
                    case 2: values[i] = lane == 0 ? (i / 32 % 2 ? -1.0f : 1.0f) : lane == 31 ? (i / 32 % 2 ? 1.0f : -1.0f) : (lane - 15.5f) / 128; break;
                    case 3: values[i] = (lane - 16) * 1e7f; break;
                    case 4: values[i] = i % 64 < 32 ? NAN : lane % 3 ? INFINITY : -INFINITY; break;
                    case 5: values[i] = i % 3 ? NAN : INFINITY; break;
                    case 6: values[i] = (lane - 16) * 0x1p-140f; break;
                    default: values[i] = (int(i % 137) - 68) * 0.00314159f; break;
                }
            }
            a->op_params[0] = b->op_params[0] = step == 0 || step == 5;
            ggml_backend_tensor_set(grad, values.data(), 0, values.size() * sizeof(float));
            check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "microgradient accumulation failed");
            ggml_backend_tensor_get(reference, expected.data(), 0, expected.size());
            ggml_backend_tensor_get(fused, actual.data(), 0, actual.size());
            check(actual == expected, "fused microgradient changed two-stage Q8 bytes");
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
}

static void benchmark_adaptive_trajectory(ggml_backend_dev_t device) {
    if (!getenv("QAT_ADAPTIVE_BENCH")) {
        return;
    }
    for (int unit : { 0, 1, 256, 32 }) {
        for (int warmup : { 0, 16 }) {
            if (unit == 0 && warmup != 0) {
                continue;
            }
            qat_tensor_state initial = make_state(QAT_WEIGHT_Q4_0, 544);
            ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
            ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, 544);
            ggml_set_param(w);
            ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 544);
            ggml_tensor * m = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, 544);
            ggml_tensor * r = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, 544);
            ggml_tensor * state = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
            ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
            ggml_tensor * stats = unit ? ggml_qlion_qat_stats(ctx, m, state, p, false) : p;
            ggml_tensor * step = ggml_opt_step_qlion_qat(ctx, w, g, m, r, stats);
            ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
            ggml_build_forward_expand(graph, step);
            ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            check(buffer != nullptr, "benchmark allocation failed");
            ggml_backend_buffer_clear(buffer, 0);
            const float pars[] = { 1, 0.9f, 0, 0, 0, (float) unit, 1, (float) warmup, 0.9f };
            ggml_backend_tensor_set(p, pars, 0, ggml_nbytes(p));
            ggml_backend_tensor_set(w, initial.weight.data(), 0, initial.weight.size());
            std::vector<float> weights(544), gradient(544), low(544, INFINITY), high(544, -INFINITY);
            double tail_loss = 0, last_loss = 0;
            int streak = 0, convergence = -1;
            const int64_t start = ggml_time_us();
            for (int iter = 0; iter < 400; ++iter) {
                ggml_backend_tensor_get(w, initial.weight.data(), 0, initial.weight.size());
                ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(initial.weight.data(), weights.data(), 544);
                double loss = 0;
                for (int i = 0; i < 544; ++i) {
                    const float target = 0.125f + 0.01f * std::sin((float) i);
                    const float curvature = 0.25f + 0.75f * (i / 32) / 16;
                    const float error = weights[i] - target;
                    gradient[i] = curvature * error;
                    loss += 0.5 * curvature * error * error / 544;
                    if (iter >= 300) {
                        low[i] = std::min(low[i], weights[i]);
                        high[i] = std::max(high[i], weights[i]);
                    }
                }
                last_loss = loss;
                if (iter >= 300) {
                    tail_loss += loss / 100;
                }
                streak = loss < 1e-3 ? streak + 1 : 0;
                if (streak == 20 && convergence < 0) {
                    convergence = iter - 19;
                }
                ggml_backend_tensor_set(g, gradient.data(), 0, gradient.size() * sizeof(float));
                check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "benchmark step failed");
            }
            double amplitude = 0;
            for (int i = 0; i < 544; ++i) {
                amplitude += (high[i] - low[i]) * (high[i] - low[i]) / 544;
            }
            printf("adaptive_bench backend=%s unit=%d warmup=%d tail_loss=%.9g last_loss=%.9g amplitude_rms=%.9g convergence_step=%d us_per_step=%.3f\n",
                ggml_backend_dev_name(device), unit, warmup, tail_loss, last_loss, std::sqrt(amplitude), convergence,
                (ggml_time_us() - start) / 400.0);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            ggml_backend_free(backend);
        }
    }
}

static void test_native_microbatch_step(
        enum qat_weight_format format,
        ggml_backend_dev_t device,
        bool required) {
    qat_tensor_state reference = make_state(format);
    const std::vector<uint8_t> weight_before = reference.weight;
    const std::vector<uint8_t> momentum_before = reference.momentum;
    const std::vector<uint8_t> residual_before = reference.residual;
    std::vector<float> grad_a(reference.ne);
    std::vector<float> grad_b(reference.ne);
    for (int64_t i = 0; i < reference.ne; ++i) {
        grad_a[i] = 0.025f * std::sin(0.13f * (float) i);
        grad_b[i] = 0.020f * std::cos(0.17f * (float) i);
    }

    const ggml_type_traits * q8_traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<uint8_t> expected_accumulator(ggml_row_size(GGML_TYPE_Q8_0, reference.ne));
    std::vector<float> accumulated(reference.ne);
    q8_traits->from_float_ref(grad_a.data(), expected_accumulator.data(), reference.ne);
    q8_traits->to_float(expected_accumulator.data(), accumulated.data(), reference.ne);
    for (int64_t i = 0; i < reference.ne; ++i) {
        accumulated[i] += grad_b[i];
    }
    q8_traits->from_float_ref(accumulated.data(), expected_accumulator.data(), reference.ne);
    q8_traits->to_float(expected_accumulator.data(), accumulated.data(), reference.ne);

    qat_qlion_params params;
    params.learning_rate = 0.003f;
    params.beta = 0.85f;
    params.beta2 = params.beta;
    params.weight_decay = 0.01f;
    params.gradient_clip = 0.04f;
    qat_step_stats stats;
    std::string error;
    check(qat_tensor_state_step(reference, accumulated.data(), params, stats, error), error.c_str());

    ggml_backend_t backend = device ? ggml_backend_dev_init(device, nullptr) : nullptr;
    if (!backend && !required) {
        return;
    }
    check(backend != nullptr, "failed to create microbatch test backend");
    ggml_init_params init_params = {
        /*.mem_size   =*/ 24 * ggml_tensor_overhead() + ggml_graph_overhead_custom(24, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(init_params);
    ggml_tensor * weight = ggml_new_tensor_1d(ctx, qat_weight_ggml_type(format), reference.ne);
    ggml_set_param(weight);
    ggml_tensor * tensor_grad_a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, reference.ne);
    ggml_tensor * tensor_grad_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, reference.ne);
    ggml_tensor * accumulator = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, reference.ne);
    ggml_tensor * momentum = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, reference.ne);
    ggml_tensor * residual = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, reference.ne);
    ggml_tensor * opt_params = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
    ggml_tensor * acc_a = ggml_acc_qlion_qat(ctx, accumulator, tensor_grad_a, true);
    ggml_tensor * acc_b = ggml_acc_qlion_qat(ctx, acc_a, tensor_grad_b, false);
    ggml_tensor * result = ggml_opt_step_qlion_qat(ctx, weight, acc_b, momentum, residual, opt_params);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 24, false);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "failed to allocate microbatch test tensors");

    const float native_params[] = { params.learning_rate, params.beta, params.weight_decay, params.gradient_clip, 0.0f, 0.0f, 0.0f, 0.0f, params.beta2 };
    std::vector<uint8_t> accumulator_zero(expected_accumulator.size(), 0);
    ggml_backend_tensor_set(weight, weight_before.data(), 0, weight_before.size());
    ggml_backend_tensor_set(tensor_grad_a, grad_a.data(), 0, grad_a.size() * sizeof(float));
    ggml_backend_tensor_set(tensor_grad_b, grad_b.data(), 0, grad_b.size() * sizeof(float));
    ggml_backend_tensor_set(accumulator, accumulator_zero.data(), 0, accumulator_zero.size());
    ggml_backend_tensor_set(momentum, momentum_before.data(), 0, momentum_before.size());
    ggml_backend_tensor_set(residual, residual_before.data(), 0, residual_before.size());
    ggml_backend_tensor_set(opt_params, native_params, 0, sizeof(native_params));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "native microbatch QAT step failed");

    std::vector<uint8_t> accumulator_after(expected_accumulator.size());
    std::vector<uint8_t> weight_after(reference.weight.size());
    std::vector<uint8_t> momentum_after(reference.momentum.size());
    std::vector<uint8_t> residual_after(reference.residual.size());
    ggml_backend_tensor_get(accumulator, accumulator_after.data(), 0, accumulator_after.size());
    ggml_backend_tensor_get(weight, weight_after.data(), 0, weight_after.size());
    ggml_backend_tensor_get(momentum, momentum_after.data(), 0, momentum_after.size());
    ggml_backend_tensor_get(residual, residual_after.data(), 0, residual_after.size());
    check(accumulator_after == expected_accumulator, "native microbatch accumulator differs from reference");
    check(weight_after == reference.weight, "native microbatch weight differs from reference");
    check(momentum_after == reference.momentum, "native microbatch momentum differs from reference");
    check(residual_after == reference.residual, "native microbatch residual differs from reference");

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static struct ggml_opt_optimizer_params test_qlion_optimizer_params(void * userdata) {
    struct ggml_opt_optimizer_params params = ggml_opt_get_default_optimizer_params(nullptr);
    params.qlion_qat.lr_scale_unit = userdata ? *(int *) userdata : 0;
    params.qlion_qat.lr_scale_warmup = userdata ? 2 : 0;
    params.qlion_qat.alpha = 0.01f;
    params.qlion_qat.beta = 0.0f;
    params.qlion_qat.beta2 = params.qlion_qat.beta;
    return params;
}

static void test_native_optimizer_graph(enum qat_weight_format format, int unit = 0, bool fused = false) {
    qat_tensor_state initial = make_state(format);
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    check(backend != nullptr, "failed to create optimizer CPU backend");
    ggml_backend_t backends[] = { backend };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    check(sched != nullptr, "failed to create optimizer scheduler");

    ggml_init_params static_params = {
        /*.mem_size   =*/ 3 * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_static = ggml_init(static_params);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx_static, qat_weight_ggml_type(format), 32, 1);
    ggml_set_name(weight, "tied.weight");
    ggml_set_param(weight);
    ggml_tensor * weight_alias = ggml_new_tensor_2d(ctx_static, qat_weight_ggml_type(format), 32, 1);
    ggml_set_name(weight_alias, "tied.weight");
    ggml_set_param(weight_alias);
    ggml_tensor * input = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, 32, 1);
    ggml_backend_buffer_t static_buffer = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    check(static_buffer != nullptr, "failed to allocate optimizer static tensors");
    std::vector<float> input_values(32, 1.0f);
    ggml_backend_tensor_set(weight, initial.weight.data(), 0, initial.weight.size());
    ggml_backend_tensor_set(weight_alias, initial.weight.data(), 0, initial.weight.size());
    ggml_backend_tensor_set(input, input_values.data(), 0, input_values.size() * sizeof(float));

    ggml_init_params compute_params = {
        /*.mem_size   =*/ GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_compute = ggml_init(compute_params);
    ggml_tensor * output = ggml_add(ctx_compute,
        ggml_mul_mat(ctx_compute, weight, input), ggml_mul_mat(ctx_compute, weight_alias, input));
    struct ggml_opt_params opt_params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    opt_params.ctx_compute = ctx_compute;
    opt_params.inputs = input;
    opt_params.outputs = output;
    opt_params.optimizer = fused ? GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT : GGML_OPT_OPTIMIZER_TYPE_QLION_QAT;
    opt_params.get_opt_pars = test_qlion_optimizer_params;
    opt_params.get_opt_pars_ud = unit ? &unit : nullptr;
    ggml_opt_context_t opt = ggml_opt_init(opt_params);
    check(ggml_opt_qat_state_count(opt) == 1, "optimizer did not create exactly one QAT state");
    check(ggml_opt_qat_state_param(opt, 0) == weight, "optimizer QAT state is attached to the wrong parameter");
    check(ggml_opt_qat_state_momentum(opt, 0)->type == GGML_TYPE_Q8_0, "optimizer momentum is not Q8_0");
    check(ggml_opt_qat_state_residual(opt, 0)->type == GGML_TYPE_Q4_0, "optimizer residual is not Q4_0");
    check(ggml_opt_step(opt) == 0, "optimizer initial step is incorrect");
    ggml_opt_alloc(opt, true);
    ggml_set_zero(ggml_opt_labels(opt));
    check(ggml_opt_grad_acc(opt, weight) == nullptr, "QLion QAT allocated a persistent full-size gradient accumulator");

    ggml_opt_result_t result = ggml_opt_result_init();
    ggml_opt_eval(opt, result);
    check(ggml_opt_step(opt) == 1, "optimizer step did not advance");
    std::vector<uint8_t> weight_after(initial.weight.size());
    std::vector<uint8_t> alias_after(initial.weight.size());
    ggml_backend_tensor_get(weight, weight_after.data(), 0, weight_after.size());
    ggml_backend_tensor_get(weight_alias, alias_after.data(), 0, alias_after.size());
    check(weight_after != initial.weight, "optimizer graph did not update native quantized weight");
    check(alias_after == weight_after, "tied parameter did not receive the native quantized update");
    check(ggml_validate_row_data(qat_weight_ggml_type(format), weight_after.data(), weight_after.size()),
        "optimizer graph produced an invalid native quantized weight");

    if (unit) {
        ggml_tensor * lr = ggml_opt_qat_state_lr_scale(opt, 0);
        check(lr && ggml_nelements(lr) == 2, "adaptive optimizer lacks two-scalar state");
        ggml_opt_alloc(opt, true);
        ggml_set_zero(ggml_opt_labels(opt));
        ggml_opt_eval(opt, result);
        float frozen[2];
        ggml_backend_tensor_get(lr, frozen, 0, sizeof(frozen));
        check(frozen[1] == 2 && frozen[0] > 0, "optimizer warmup statistics were not collected once per step");
        ggml_opt_alloc(opt, true);
        ggml_set_zero(ggml_opt_labels(opt));
        ggml_opt_eval(opt, result);
        float after[2];
        ggml_backend_tensor_get(lr, after, 0, sizeof(after));
        check(std::memcmp(frozen, after, sizeof(after)) == 0, "optimizer changed frozen tau");
    } else {
        check(ggml_opt_qat_state_lr_scale(opt, 0) == nullptr, "disabled scaling allocated persistent LR state");
    }

    ggml_opt_result_free(result);
    ggml_opt_free(opt);
    ggml_backend_buffer_free(static_buffer);
    ggml_free(ctx_static);
    ggml_free(ctx_compute);
    ggml_backend_sched_free(sched);
    ggml_backend_free(backend);
}

static std::vector<uint8_t> quantize_rows(enum ggml_type type, const std::vector<float> & values, int64_t row_size) {
    check(values.size() % row_size == 0, "quantize rows shape mismatch");
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    check(traits && traits->from_float_ref, "missing row quantizer");
    const int64_t rows = values.size() / row_size;
    const size_t row_bytes = ggml_row_size(type, row_size);
    std::vector<uint8_t> result(rows * row_bytes);
    for (int64_t row = 0; row < rows; ++row) {
        traits->from_float_ref(values.data() + row * row_size, result.data() + row * row_bytes, row_size);
    }
    return result;
}

static void sparse_reference_accumulate(
        std::vector<uint8_t> & accumulator,
        std::vector<int32_t> & active_ids,
        const std::vector<float> & grad,
        const std::vector<int32_t> & ids,
        int64_t cols,
        int64_t capacity,
        bool reset) {
    const ggml_type_traits * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, cols);
    if (reset) {
        std::fill(accumulator.begin(), accumulator.end(), 0);
        active_ids.clear();
    }
    for (size_t index = 0; index < ids.size(); ++index) {
        if (std::find(active_ids.begin(), active_ids.end(), ids[index]) != active_ids.end()) {
            continue;
        }
        check(active_ids.size() < (size_t) capacity, "sparse reference capacity exhausted");
        active_ids.push_back(ids[index]);
    }
    for (size_t slot = 0; slot < active_ids.size(); ++slot) {
        std::vector<float> values(cols, 0.0f);
        if (!reset || slot < active_ids.size()) {
            traits->to_float(accumulator.data() + slot * row_bytes, values.data(), cols);
        }
        bool touched = false;
        for (size_t index = 0; index < ids.size(); ++index) {
            if (ids[index] != active_ids[slot]) {
                continue;
            }
            touched = true;
            for (int64_t col = 0; col < cols; ++col) {
                values[col] += grad[col + cols * index];
            }
        }
        if (touched) {
            traits->from_float_ref(values.data(), accumulator.data() + slot * row_bytes, cols);
        }
    }
}

static void test_native_sparse_rows_accumulation(
        enum qat_weight_format format,
        ggml_backend_dev_t device,
        bool required) {
    constexpr int64_t cols = 64;
    constexpr int64_t rows = 7;
    constexpr int64_t capacity = 8;
    constexpr int64_t hash_capacity = 16;
    const enum ggml_type weight_type = qat_weight_ggml_type(format);
    const std::vector<int32_t> ids_a = { 1, 3, 1 };
    const std::vector<int32_t> ids_b = { 3, 4 };
    const std::vector<int32_t> ids_c = { 1, 5 };
    const std::vector<int32_t> ids_d = { 2 };
    const std::vector<int32_t> ids_e = { 0, 1, 0 };
    auto make_grad = [cols](size_t count, float phase) {
        std::vector<float> result(cols * count);
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] = 0.04f * std::sin(0.07f * (float) i + phase);
        }
        return result;
    };
    const std::vector<float> grad_a = make_grad(ids_a.size(), 0.1f);
    const std::vector<float> grad_b = make_grad(ids_b.size(), 0.4f);
    const std::vector<float> grad_c = make_grad(ids_c.size(), 0.7f);
    const std::vector<float> grad_d = make_grad(ids_d.size(), 1.0f);
    const std::vector<float> grad_e = make_grad(ids_e.size(), 1.3f);
    std::vector<float> initial_values(cols * rows);
    for (size_t i = 0; i < initial_values.size(); ++i) {
        initial_values[i] = 0.25f + 0.06f * std::cos(0.05f * (float) i);
    }
    const std::vector<uint8_t> initial_weight = quantize_rows(weight_type, initial_values, cols);
    const size_t weight_row_bytes = ggml_row_size(weight_type, cols);
    const size_t momentum_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, cols);
    const size_t residual_row_bytes = ggml_row_size(GGML_TYPE_Q4_0, cols);
    std::vector<uint8_t> expected_accumulator(capacity * momentum_row_bytes, 0);
    std::vector<int32_t> expected_ids;
    sparse_reference_accumulate(expected_accumulator, expected_ids, grad_a, ids_a, cols, capacity, true);
    sparse_reference_accumulate(expected_accumulator, expected_ids, grad_b, ids_b, cols, capacity, false);
    sparse_reference_accumulate(expected_accumulator, expected_ids, grad_c, ids_c, cols, capacity, false);
    check(expected_ids == std::vector<int32_t>({ 1, 3, 4, 5 }), "sparse reference row order changed");

    std::vector<float> full_gradient(cols * rows, 0.0f);
    const ggml_type_traits * q8_traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (size_t slot = 0; slot < expected_ids.size(); ++slot) {
        q8_traits->to_float(expected_accumulator.data() + slot * momentum_row_bytes,
            full_gradient.data() + expected_ids[slot] * cols, cols);
    }
    qat_tensor_state reference;
    std::string error;
    check(qat_tensor_state_init_quantized(reference, format, initial_weight.data(), initial_weight.size(), initial_values.size(), error), error.c_str());
    qat_qlion_params params;
    params.learning_rate = 0.006f;
    params.beta = 0.75f;
    params.beta2 = params.beta;
    params.weight_decay = 0.0f;
    params.gradient_clip = 0.04f;
    qat_step_stats stats;
    check(qat_tensor_state_step(reference, full_gradient.data(), params, stats, error), error.c_str());
    std::vector<float> unquantized_gradient(cols * rows, 0.0f);
    auto add_microbatch = [&](const std::vector<float> & grad, const std::vector<int32_t> & ids) {
        for (size_t index = 0; index < ids.size(); ++index) {
            for (int64_t col = 0; col < cols; ++col) {
                unquantized_gradient[ids[index] * cols + col] += grad[index * cols + col];
            }
        }
    };
    add_microbatch(grad_a, ids_a);
    add_microbatch(grad_b, ids_b);
    add_microbatch(grad_c, ids_c);
    qat_tensor_state nonaccumulated;
    check(qat_tensor_state_init_quantized(nonaccumulated, format, initial_weight.data(), initial_weight.size(), initial_values.size(), error), error.c_str());
    check(qat_tensor_state_step(nonaccumulated, unquantized_gradient.data(), params, stats, error), error.c_str());
    auto max_logical_difference = [&](ggml_type type, const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
        const ggml_type_traits * traits = ggml_get_type_traits(type);
        const size_t row_bytes = ggml_row_size(type, cols);
        std::vector<float> row_a(cols);
        std::vector<float> row_b(cols);
        float maximum = 0.0f;
        for (int64_t row = 0; row < rows; ++row) {
            traits->to_float(a.data() + row * row_bytes, row_a.data(), cols);
            traits->to_float(b.data() + row * row_bytes, row_b.data(), cols);
            for (int64_t col = 0; col < cols; ++col) {
                maximum = std::max(maximum, std::abs(row_a[col] - row_b[col]));
            }
        }
        return maximum;
    };
    const float weight_difference = max_logical_difference(weight_type, reference.weight, nonaccumulated.weight);
    const float momentum_difference = max_logical_difference(GGML_TYPE_Q8_0, reference.momentum, nonaccumulated.momentum);
    const float residual_difference = max_logical_difference(GGML_TYPE_Q4_0, reference.residual, nonaccumulated.residual);
    const char * format_name = format == QAT_WEIGHT_MXFP4 ? "mxfp4" : format == QAT_WEIGHT_Q4_0 ? "q4_0" :
        format == QAT_WEIGHT_Q2_0 ? "q2_0" : "q8_0";
    printf("QLion sparse effective-batch comparison %s: weight=%g momentum=%g residual=%g\n",
        format_name, weight_difference, momentum_difference, residual_difference);
    check(weight_difference <= (format == QAT_WEIGHT_Q8_0 ? 6.0e-3f : 0.0f) &&
        momentum_difference < 1.0e-4f && residual_difference < 6.5e-3f,
        "sparse accumulation differs excessively from the non-accumulated effective batch");
    std::vector<uint8_t> expected_momentum(reference.momentum.size(), 0);
    std::vector<uint8_t> expected_residual(reference.residual.size(), 0);
    for (int32_t row : expected_ids) {
        memcpy(expected_momentum.data() + row * momentum_row_bytes,
            reference.momentum.data() + row * momentum_row_bytes, momentum_row_bytes);
        memcpy(expected_residual.data() + row * residual_row_bytes,
            reference.residual.data() + row * residual_row_bytes, residual_row_bytes);
    }

    ggml_backend_t backend = device ? ggml_backend_dev_init(device, nullptr) : nullptr;
    if (!backend && !required) {
        return;
    }
    check(backend != nullptr, "failed to create sparse accumulation backend");
    ggml_init_params init_params = {
        /*.mem_size   =*/ 48 * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(24, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(init_params);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, weight_type, cols, rows);
    ggml_set_param(weight);
    ggml_tensor * accumulator = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, cols, capacity);
    ggml_tensor * state_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, capacity);
    ggml_tensor * state_hash = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, hash_capacity);
    ggml_tensor * state_count = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * micro_slots = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, capacity + 3);
    ggml_tensor * micro_next = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
    ggml_tensor * tensor_grad_a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, ids_a.size());
    ggml_tensor * tensor_ids_a = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ids_a.size());
    ggml_tensor * tensor_grad_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, ids_b.size());
    ggml_tensor * tensor_ids_b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ids_b.size());
    ggml_tensor * tensor_grad_c = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, ids_c.size());
    ggml_tensor * tensor_ids_c = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ids_c.size());
    ggml_tensor * tensor_grad_d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, ids_d.size());
    ggml_tensor * tensor_ids_d = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ids_d.size());
    ggml_tensor * tensor_grad_e = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, ids_e.size());
    ggml_tensor * tensor_ids_e = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ids_e.size());
    ggml_tensor * tensor_grad_empty = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, 0);
    ggml_tensor * tensor_ids_empty = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 0);
    ggml_tensor * momentum = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, cols, rows);
    ggml_tensor * residual = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, cols, rows);
    ggml_tensor * opt_params = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
    ggml_tensor * acc_a = ggml_acc_qlion_qat_rows(ctx, accumulator, state_ids, state_hash, state_count,
        micro_slots, micro_next, tensor_grad_a, tensor_ids_a, true, false);
    ggml_tensor * acc_b = ggml_acc_qlion_qat_rows(ctx, acc_a, state_ids, state_hash, state_count,
        micro_slots, micro_next, tensor_grad_b, tensor_ids_b, false, false);
    ggml_tensor * acc_c = ggml_acc_qlion_qat_rows(ctx, acc_b, state_ids, state_hash, state_count,
        micro_slots, micro_next, tensor_grad_c, tensor_ids_c, false, false);
    ggml_tensor * result = ggml_opt_step_qlion_qat_sparse_rows(ctx, weight, acc_c, state_ids, state_count,
        momentum, residual, opt_params);
    ggml_tensor * acc_d = ggml_acc_qlion_qat_rows(ctx, accumulator, state_ids, state_hash, state_count,
        micro_slots, micro_next, tensor_grad_d, tensor_ids_d, true, false);
    ggml_tensor * result_d = ggml_opt_step_qlion_qat_sparse_rows(ctx, weight, acc_d, state_ids, state_count,
        momentum, residual, opt_params);
    ggml_tensor * acc_e = ggml_acc_qlion_qat_rows(ctx, accumulator, state_ids, state_hash, state_count,
        micro_slots, micro_next, tensor_grad_e, tensor_ids_e, true, false);
    ggml_tensor * acc_empty = ggml_acc_qlion_qat_rows(ctx, accumulator, state_ids, state_hash, state_count,
        micro_slots, micro_next, tensor_grad_empty, tensor_ids_empty, true, false);
    ggml_tensor * result_empty = ggml_opt_step_qlion_qat_sparse_rows(ctx, weight, acc_empty, state_ids, state_count,
        momentum, residual, opt_params);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 24, false);
    ggml_build_forward_expand(graph, result);
    ggml_cgraph * graph_d = ggml_new_graph_custom(ctx, 24, false);
    ggml_build_forward_expand(graph_d, result_d);
    ggml_cgraph * graph_e = ggml_new_graph_custom(ctx, 24, false);
    ggml_build_forward_expand(graph_e, acc_e);
    ggml_cgraph * graph_empty = ggml_new_graph_custom(ctx, 24, false);
    ggml_build_forward_expand(graph_empty, result_empty);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "failed to allocate sparse accumulation tensors");

    const float native_params[] = { params.learning_rate, params.beta, params.weight_decay, params.gradient_clip, 0.0f, 0.0f, 0.0f, 0.0f, params.beta2 };
    std::vector<uint8_t> accumulator_zero(ggml_nbytes(accumulator), 0);
    std::vector<int32_t> ids_empty(capacity, -1);
    std::vector<int32_t> hash_empty(hash_capacity, -1);
    std::vector<uint8_t> momentum_zero(ggml_nbytes(momentum), 0);
    std::vector<uint8_t> residual_zero(ggml_nbytes(residual), 0);
    ggml_backend_tensor_set(weight, initial_weight.data(), 0, initial_weight.size());
    ggml_backend_tensor_set(accumulator, accumulator_zero.data(), 0, accumulator_zero.size());
    ggml_backend_tensor_set(state_ids, ids_empty.data(), 0, ids_empty.size() * sizeof(int32_t));
    ggml_backend_tensor_set(state_hash, hash_empty.data(), 0, hash_empty.size() * sizeof(int32_t));
    const int32_t count_zero = 0;
    ggml_backend_tensor_set(state_count, &count_zero, 0, sizeof(count_zero));
    ggml_backend_tensor_set(tensor_grad_a, grad_a.data(), 0, grad_a.size() * sizeof(float));
    ggml_backend_tensor_set(tensor_ids_a, ids_a.data(), 0, ids_a.size() * sizeof(int32_t));
    ggml_backend_tensor_set(tensor_grad_b, grad_b.data(), 0, grad_b.size() * sizeof(float));
    ggml_backend_tensor_set(tensor_ids_b, ids_b.data(), 0, ids_b.size() * sizeof(int32_t));
    ggml_backend_tensor_set(tensor_grad_c, grad_c.data(), 0, grad_c.size() * sizeof(float));
    ggml_backend_tensor_set(tensor_ids_c, ids_c.data(), 0, ids_c.size() * sizeof(int32_t));
    ggml_backend_tensor_set(tensor_grad_d, grad_d.data(), 0, grad_d.size() * sizeof(float));
    ggml_backend_tensor_set(tensor_ids_d, ids_d.data(), 0, ids_d.size() * sizeof(int32_t));
    ggml_backend_tensor_set(tensor_grad_e, grad_e.data(), 0, grad_e.size() * sizeof(float));
    ggml_backend_tensor_set(tensor_ids_e, ids_e.data(), 0, ids_e.size() * sizeof(int32_t));
    ggml_backend_tensor_set(momentum, momentum_zero.data(), 0, momentum_zero.size());
    ggml_backend_tensor_set(residual, residual_zero.data(), 0, residual_zero.size());
    ggml_backend_tensor_set(opt_params, native_params, 0, sizeof(native_params));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "sparse accumulation step failed");

    std::vector<uint8_t> accumulator_after(expected_accumulator.size());
    std::vector<int32_t> ids_after(capacity);
    int32_t count_after = 0;
    std::vector<uint8_t> weight_after(initial_weight.size());
    std::vector<uint8_t> momentum_after(ggml_nbytes(momentum));
    std::vector<uint8_t> residual_after(ggml_nbytes(residual));
    ggml_backend_tensor_get(accumulator, accumulator_after.data(), 0, accumulator_after.size());
    ggml_backend_tensor_get(state_ids, ids_after.data(), 0, ids_after.size() * sizeof(int32_t));
    ggml_backend_tensor_get(state_count, &count_after, 0, sizeof(count_after));
    ggml_backend_tensor_get(weight, weight_after.data(), 0, weight_after.size());
    ggml_backend_tensor_get(momentum, momentum_after.data(), 0, momentum_after.size());
    ggml_backend_tensor_get(residual, residual_after.data(), 0, residual_after.size());
    check(accumulator_after == expected_accumulator, "sparse Q8 accumulator differs from reference");
    check(count_after == 4, "sparse accumulator active row count is incorrect");
    check(std::equal(expected_ids.begin(), expected_ids.end(), ids_after.begin()), "sparse accumulator row order changed");
    check(weight_after == reference.weight, "sparse accumulated weight differs from dense Q8 reference");
    check(momentum_after == expected_momentum, "sparse accumulated momentum differs from dense Q8 reference");
    check(residual_after == expected_residual, "sparse accumulated residual differs from dense Q8 reference");

    const std::vector<uint8_t> weight_before_d = weight_after;
    const std::vector<uint8_t> momentum_before_d = momentum_after;
    const std::vector<uint8_t> residual_before_d = residual_after;
    check(ggml_backend_graph_compute(backend, graph_d) == GGML_STATUS_SUCCESS, "sparse accumulator reset step failed");
    ggml_backend_tensor_get(state_count, &count_after, 0, sizeof(count_after));
    ggml_backend_tensor_get(state_ids, ids_after.data(), 0, ids_after.size() * sizeof(int32_t));
    ggml_backend_tensor_get(weight, weight_after.data(), 0, weight_after.size());
    ggml_backend_tensor_get(momentum, momentum_after.data(), 0, momentum_after.size());
    ggml_backend_tensor_get(residual, residual_after.data(), 0, residual_after.size());
    check(count_after == 1 && ids_after[0] == 2, "sparse accumulator reset kept stale rows");
    for (int64_t row = 0; row < rows; ++row) {
        if (row == 2) {
            continue;
        }
        check(memcmp(weight_after.data() + row * weight_row_bytes,
            weight_before_d.data() + row * weight_row_bytes, weight_row_bytes) == 0, "reset period changed an untouched weight row");
        check(memcmp(momentum_after.data() + row * momentum_row_bytes,
            momentum_before_d.data() + row * momentum_row_bytes, momentum_row_bytes) == 0, "reset period changed an untouched momentum row");
        check(memcmp(residual_after.data() + row * residual_row_bytes,
            residual_before_d.data() + row * residual_row_bytes, residual_row_bytes) == 0, "reset period changed an untouched residual row");
    }

    check(ggml_backend_graph_compute(backend, graph_e) == GGML_STATUS_SUCCESS, "sparse row-zero accumulation failed");
    ggml_backend_tensor_get(state_count, &count_after, 0, sizeof(count_after));
    ggml_backend_tensor_get(state_ids, ids_after.data(), 0, ids_after.size() * sizeof(int32_t));
    check(count_after == 2, "duplicate sparse row created multiple slots");
    check(ids_after[0] == 0 && ids_after[1] == 1, "row zero or collision changed deterministic row order");

    check(ggml_backend_graph_compute(backend, graph_empty) == GGML_STATUS_SUCCESS, "empty sparse period failed");
    ggml_backend_tensor_get(state_count, &count_after, 0, sizeof(count_after));
    check(count_after == 0, "empty sparse period retained stale rows");

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void test_native_moe_dx(enum qat_weight_format format, ggml_backend_dev_t device, bool required, int64_t tokens = 3,
        int64_t cols = 32, int64_t rows = 7, bool strided = false, int n_threads = 4) {
    constexpr int64_t experts = 4;
    constexpr int64_t used = 2;
    const enum ggml_type weight_type = qat_weight_ggml_type(format);
    const ggml_type_traits * traits = ggml_get_type_traits(weight_type);
    std::vector<float> weight_values(cols * rows * experts);
    for (size_t i = 0; i < weight_values.size(); ++i) {
        weight_values[i] = 0.2f * std::sin(0.17f * (float) i);
    }
    const std::vector<uint8_t> weight_data = quantize_rows(weight_type, weight_values, cols);
    std::vector<float> decoded(weight_values.size());
    const size_t row_bytes = ggml_row_size(weight_type, cols);
    for (int64_t row = 0; row < rows * experts; ++row) {
        traits->to_float(weight_data.data() + row * row_bytes, decoded.data() + row * cols, cols);
    }
    std::vector<float> grad(rows * used * tokens);
    for (size_t i = 0; i < grad.size(); ++i) {
        grad[i] = 0.1f * std::cos(0.11f * (float) i);
    }
    std::vector<int32_t> route_ids(used * tokens, 0);
    if (tokens == 3) {
        route_ids = { 0, 2, 3, 2, 1, 3 };
    }
    std::vector<float> expected(cols * used * tokens, 0.0f);
    for (int64_t token = 0; token < tokens; ++token) {
        for (int64_t route = 0; route < used; ++route) {
            const int32_t expert = route_ids[route + used * token];
            for (int64_t col = 0; col < cols; ++col) {
                for (int64_t row = 0; row < rows; ++row) {
                    expected[col + cols * (route + used * token)] +=
                        decoded[col + cols * (row + rows * expert)] * grad[row + rows * (route + used * token)];
                }
            }
        }
    }

    ggml_backend_t backend = device ? ggml_backend_dev_init(device, nullptr) : nullptr;
    if (!backend && !required) {
        return;
    }
    check(backend != nullptr, "failed to create MoE dX test backend");
    const auto reg = ggml_backend_dev_backend_reg(device);
    auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (set_n_threads) {
        set_n_threads(backend, n_threads);
    }
    ggml_init_params params = {
        /*.mem_size   =*/ 8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * weight = ggml_new_tensor_3d(ctx, weight_type, cols, rows, experts);
    ggml_tensor * grad_storage = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rows * (strided ? 2 : 1), used, tokens);
    ggml_tensor * grad_tensor = ggml_view_3d(ctx, grad_storage, rows, used, tokens, grad_storage->nb[1], grad_storage->nb[2], 0);
    ggml_tensor * ids_storage = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used * (strided ? 2 : 1), tokens);
    ggml_tensor * ids = ggml_view_2d(ctx, ids_storage, used, tokens, ids_storage->nb[1], 0);
    ggml_tensor * dx = ggml_mul_mat_id_back(ctx, weight, grad_tensor, ids);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(graph, dx);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "failed to allocate MoE dX tensors");
    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size());
    for (int64_t token = 0; token < tokens; ++token) {
        for (int64_t route = 0; route < used; ++route) {
            ggml_backend_tensor_set(grad_storage, grad.data() + rows * (route + used * token),
                route * grad_storage->nb[1] + token * grad_storage->nb[2], rows * sizeof(float));
        }
        ggml_backend_tensor_set(ids_storage, route_ids.data() + used * token, token * ids_storage->nb[1], used * sizeof(int32_t));
    }
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "native quantized MoE dX failed");
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(dx, actual.data(), 0, actual.size() * sizeof(float));
    check(rmse(actual, expected) < 1.0e-6, "native quantized MoE dX differs from reference");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void test_batched_router_backward(ggml_backend_dev_t device, bool required, bool fourth_dim = false, ggml_type type = GGML_TYPE_F32) {
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    check(backend != nullptr, "failed to create router test backend");
    ggml_init_params params = { 8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    const int64_t ne2 = fourth_dim ? 1 : 2;
    const int64_t ne3 = fourth_dim ? 2 : 1;
    ggml_tensor * shape = ggml_new_tensor_4d(ctx, type, 2, 3, ne2, ne3);
    ggml_tensor * grad = ggml_new_tensor_4d(ctx, type, 2, 2, ne2, ne3);
    ggml_tensor * indices = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 4, ne2, ne3);
    ggml_tensor * selected = ggml_view_3d(ctx, indices, 2, ne2, ne3, indices->nb[1], indices->nb[2], 0);
    ggml_tensor * result = ggml_get_rows_back(ctx, grad, selected, shape);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(graph, result);
    if (!ggml_backend_supports_op(backend, result) && !required) {
        ggml_free(ctx);
        ggml_backend_free(backend);
        return;
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "failed to allocate router test tensors");
    const float upstream[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const int32_t ids[] = { 1, 1, 99, 99, 0, 2, 99, 99 };
    const std::vector<float> expected = { 0, 0, 4, 6, 0, 0, 5, 6, 0, 0, 7, 8 };
    if (type == GGML_TYPE_F16) {
        ggml_fp16_t upstream_f16[8];
        ggml_fp32_to_fp16_row(upstream, upstream_f16, 8);
        ggml_backend_tensor_set(grad, upstream_f16, 0, sizeof(upstream_f16));
    } else {
        ggml_backend_tensor_set(grad, upstream, 0, sizeof(upstream));
    }
    ggml_backend_tensor_set(indices, ids, 0, sizeof(ids));
    check(ggml_backend_supports_op(backend, result), "batched router backward is not supported");
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "batched router backward failed");
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(result, actual.data(), 0, actual.size() * sizeof(float));
    check(rmse(actual, expected) < 1.0e-6, "batched router backward differs from reference");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

struct moe_op_trace {
    bool routed_update = false;
    bool rows_update = false;
    bool full_gradient = false;
    bool rows_gradient = false;
};

static bool trace_moe_ops(struct ggml_tensor * tensor, bool ask, void * userdata) {
    GGML_UNUSED(ask);
    moe_op_trace & trace = *(moe_op_trace *) userdata;
    trace.routed_update = trace.routed_update || tensor->op == GGML_OP_OPT_STEP_QLION_QAT_ID;
    trace.rows_update = trace.rows_update || tensor->op == GGML_OP_OPT_STEP_QLION_QAT_ROWS;
    trace.full_gradient = trace.full_gradient || tensor->op == GGML_OP_OUT_PROD_ID;
    trace.rows_gradient = trace.rows_gradient || tensor->op == GGML_OP_GET_ROWS_BACK;
    return false;
}

static void test_native_routed_update(enum qat_weight_format format, ggml_backend_dev_t device, bool required, bool broadcast = false, int64_t tokens = 2) {
    constexpr int64_t cols = 32;
    constexpr int64_t rows = 5;
    constexpr int64_t experts = 11;
    constexpr int64_t used = 2;
    const enum ggml_type weight_type = qat_weight_ggml_type(format);
    std::vector<float> initial_values(cols * rows * experts);
    for (size_t i = 0; i < initial_values.size(); ++i) {
        initial_values[i] = 0.4f + 0.1f * std::sin(0.07f * (float) i);
    }
    const std::vector<uint8_t> initial_weight = quantize_rows(weight_type, initial_values, cols);
    std::vector<float> activations(cols * (broadcast ? 1 : used) * tokens);
    std::vector<float> upstream(rows * used * tokens);
    for (size_t i = 0; i < activations.size(); ++i) {
        activations[i] = 0.2f * std::cos(0.13f * (float) i);
    }
    for (size_t i = 0; i < upstream.size(); ++i) {
        upstream[i] = 0.15f * std::sin(0.19f * (float) i);
    }
    std::vector<int32_t> route_ids(used * tokens);
    for (size_t i = 0; i < route_ids.size(); ++i) {
        route_ids[i] = i % 4 == 2 ? experts - 1 : 0;
    }
    std::vector<float> full_gradient(initial_values.size(), 0.0f);
    for (int64_t token = 0; token < tokens; ++token) {
        for (int64_t route = 0; route < used; ++route) {
            const int64_t expert = route_ids[route + used * token];
            for (int64_t row = 0; row < rows; ++row) {
                for (int64_t col = 0; col < cols; ++col) {
                    full_gradient[col + cols * (row + rows * expert)] +=
                        activations[col + cols * ((broadcast ? 0 : route) + (broadcast ? 1 : used) * token)] * upstream[row + rows * (route + used * token)];
                }
            }
        }
    }
    qat_tensor_state reference;
    std::string error;
    check(qat_tensor_state_init_quantized(reference, format, initial_weight.data(), initial_weight.size(), initial_values.size(), error), error.c_str());
    qat_qlion_params params;
    params.learning_rate = 0.004f;
    params.beta = 0.8f;
    params.beta2 = params.beta;
    params.weight_decay = 0.01f;
    params.gradient_clip = 0.03f;
    qat_step_stats stats;
    check(qat_tensor_state_step(reference, full_gradient.data(), params, stats, error), error.c_str());
    ggml_backend_t backend = device ? ggml_backend_dev_init(device, nullptr) : nullptr;
    if (!backend && !required) {
        return;
    }
    check(backend != nullptr, "failed to create routed QAT backend");
    ggml_init_params init_params = {
        /*.mem_size   =*/ 12 * ggml_tensor_overhead() + ggml_graph_overhead_custom(12, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(init_params);
    ggml_tensor * weight = ggml_new_tensor_3d(ctx, weight_type, cols, rows, experts);
    ggml_set_param(weight);
    ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, broadcast ? 1 : used, tokens);
    ggml_tensor * g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rows, used, tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, tokens);
    ggml_tensor * momentum = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, cols, rows, experts);
    ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, cols, rows, experts);
    ggml_tensor * opt_params = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
    ggml_tensor * result = ggml_opt_step_qlion_qat_id(ctx, weight, a, g, ids, momentum, residual, opt_params);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 12, false);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "failed to allocate routed QAT tensors");
    const float native_params[] = { params.learning_rate, params.beta, params.weight_decay, params.gradient_clip, 0.0f, 0.0f, 0.0f, 0.0f, params.beta2 };
    ggml_backend_tensor_set(weight, initial_weight.data(), 0, initial_weight.size());
    ggml_backend_tensor_set(a, activations.data(), 0, activations.size() * sizeof(float));
    ggml_backend_tensor_set(g, upstream.data(), 0, upstream.size() * sizeof(float));
    ggml_backend_tensor_set(ids, route_ids.data(), 0, route_ids.size() * sizeof(int32_t));
    std::vector<uint8_t> momentum_zero(ggml_nbytes(momentum), 0);
    std::vector<uint8_t> residual_zero(ggml_nbytes(residual), 0);
    ggml_backend_tensor_set(momentum, momentum_zero.data(), 0, momentum_zero.size());
    ggml_backend_tensor_set(residual, residual_zero.data(), 0, residual_zero.size());
    ggml_backend_tensor_set(opt_params, native_params, 0, sizeof(native_params));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "native routed QAT update failed");
    std::vector<uint8_t> weight_after(reference.weight.size());
    std::vector<uint8_t> momentum_after(reference.momentum.size());
    std::vector<uint8_t> residual_after(reference.residual.size());
    ggml_backend_tensor_get(weight, weight_after.data(), 0, weight_after.size());
    ggml_backend_tensor_get(momentum, momentum_after.data(), 0, momentum_after.size());
    ggml_backend_tensor_get(residual, residual_after.data(), 0, residual_after.size());
    check(weight_after == reference.weight, "native routed QAT weight differs from reference");
    check(momentum_after == reference.momentum, "native routed QAT momentum differs from reference");
    check(residual_after == reference.residual, "native routed QAT residual differs from reference");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void test_native_rows_update(enum qat_weight_format format, ggml_backend_dev_t device, bool required) {
    constexpr int64_t cols = 64;
    constexpr int64_t rows = 5;
    constexpr int64_t indices = 4;
    const enum ggml_type weight_type = qat_weight_ggml_type(format);
    std::vector<float> initial_values(cols * rows);
    for (size_t i = 0; i < initial_values.size(); ++i) {
        initial_values[i] = 0.35f + 0.08f * std::sin(0.11f * (float) i);
    }
    const std::vector<uint8_t> initial_weight = quantize_rows(weight_type, initial_values, cols);
    std::vector<float> upstream(cols * indices);
    for (size_t i = 0; i < upstream.size(); ++i) {
        upstream[i] = 0.12f * std::cos(0.17f * (float) i);
    }
    const int32_t row_ids[indices] = { 1, 3, 1, 1 };
    std::vector<float> full_gradient(cols * rows, 0.0f);
    for (int64_t index = 0; index < indices; ++index) {
        for (int64_t col = 0; col < cols; ++col) {
            full_gradient[col + cols * row_ids[index]] += upstream[col + cols * index];
        }
    }
    qat_tensor_state reference;
    std::string error;
    check(qat_tensor_state_init_quantized(reference, format, initial_weight.data(), initial_weight.size(), initial_values.size(), error), error.c_str());
    qat_qlion_params params;
    params.learning_rate = 0.006f;
    params.beta = 0.0f;
    params.beta2 = params.beta;
    params.weight_decay = 0.0f;
    params.gradient_clip = 0.04f;
    qat_step_stats stats;
    check(qat_tensor_state_step(reference, full_gradient.data(), params, stats, error), error.c_str());
    const size_t weight_row_bytes = ggml_row_size(weight_type, cols);
    const size_t momentum_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, cols);
    const size_t residual_row_bytes = ggml_row_size(GGML_TYPE_Q4_0, cols);
    std::vector<uint8_t> expected_weight = initial_weight;
    std::vector<uint8_t> expected_momentum(reference.momentum.size(), 0);
    std::vector<uint8_t> expected_residual(reference.residual.size(), 0);
    for (int64_t row : { 1, 3 }) {
        memcpy(expected_weight.data() + row * weight_row_bytes,
            reference.weight.data() + row * weight_row_bytes, weight_row_bytes);
        memcpy(expected_momentum.data() + row * momentum_row_bytes,
            reference.momentum.data() + row * momentum_row_bytes, momentum_row_bytes);
        memcpy(expected_residual.data() + row * residual_row_bytes,
            reference.residual.data() + row * residual_row_bytes, residual_row_bytes);
    }

    ggml_backend_t backend = device ? ggml_backend_dev_init(device, nullptr) : nullptr;
    if (!backend && !required) {
        return;
    }
    check(backend != nullptr, "failed to create row QAT backend");
    ggml_init_params init_params = {
        /*.mem_size   =*/ 12 * ggml_tensor_overhead() + ggml_graph_overhead_custom(12, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(init_params);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, weight_type, cols, rows);
    ggml_set_param(weight);
    ggml_tensor * grad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, indices);
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, indices);
    ggml_tensor * momentum = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, cols, rows);
    ggml_tensor * residual = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, cols, rows);
    ggml_tensor * opt_params = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 9);
    ggml_tensor * result = ggml_opt_step_qlion_qat_rows(ctx, weight, grad, ids, momentum, residual, opt_params);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 12, false);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "failed to allocate row QAT tensors");
    const float native_params[] = { params.learning_rate, params.beta, params.weight_decay, params.gradient_clip, 0.0f, 0.0f, 0.0f, 0.0f, params.beta2 };
    std::vector<uint8_t> momentum_zero(ggml_nbytes(momentum), 0);
    std::vector<uint8_t> residual_zero(ggml_nbytes(residual), 0);
    ggml_backend_tensor_set(weight, initial_weight.data(), 0, initial_weight.size());
    ggml_backend_tensor_set(grad, upstream.data(), 0, upstream.size() * sizeof(float));
    ggml_backend_tensor_set(ids, row_ids, 0, sizeof(row_ids));
    ggml_backend_tensor_set(momentum, momentum_zero.data(), 0, momentum_zero.size());
    ggml_backend_tensor_set(residual, residual_zero.data(), 0, residual_zero.size());
    ggml_backend_tensor_set(opt_params, native_params, 0, sizeof(native_params));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "native row QAT update failed");
    std::vector<uint8_t> weight_after(reference.weight.size());
    std::vector<uint8_t> momentum_after(reference.momentum.size());
    std::vector<uint8_t> residual_after(reference.residual.size());
    ggml_backend_tensor_get(weight, weight_after.data(), 0, weight_after.size());
    ggml_backend_tensor_get(momentum, momentum_after.data(), 0, momentum_after.size());
    ggml_backend_tensor_get(residual, residual_after.data(), 0, residual_after.size());
    check(weight_after == expected_weight, "native row QAT weight differs from reference");
    check(momentum_after == expected_momentum, "native row QAT momentum differs from reference");
    check(residual_after == expected_residual, "native row QAT residual differs from reference");
    const size_t row_bytes = weight_row_bytes;
    check(memcmp(weight_after.data(), initial_weight.data(), row_bytes) == 0, "inactive embedding row 0 changed");
    check(memcmp(weight_after.data() + 2 * row_bytes, initial_weight.data() + 2 * row_bytes, row_bytes) == 0,
        "inactive embedding row 2 changed");
    check(memcmp(weight_after.data() + 4 * row_bytes, initial_weight.data() + 4 * row_bytes, row_bytes) == 0,
        "inactive embedding row 4 changed");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void test_moe_sparse_qat(enum qat_weight_format format) {
    constexpr int64_t cols = 32;
    constexpr int64_t rows = 32;
    constexpr int64_t experts = 4;
    constexpr int64_t used = 1;
    constexpr int64_t tokens = 2;
    const enum ggml_type weight_type = qat_weight_ggml_type(format);
    std::vector<float> weight_values(cols * rows * experts);
    for (int64_t expert = 0; expert < experts; ++expert) {
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < cols; ++col) {
                weight_values[col + cols * (row + rows * expert)] =
                    0.125f * (expert + 1) + 0.01f * std::sin((float) (col + 3 * row));
            }
        }
    }
    const std::vector<uint8_t> weight_data = quantize_rows(weight_type, weight_values, cols);

    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t backends[] = { backend };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_init_params static_params = {
        /*.mem_size   =*/ 6 * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_static = ggml_init(static_params);
    ggml_tensor * weight = ggml_new_tensor_3d(ctx_static, weight_type, cols, rows, experts);
    ggml_set_name(weight, "moe.weight");
    ggml_set_param(weight);
    ggml_tensor * input = ggml_new_tensor_3d(ctx_static, GGML_TYPE_F32, cols, used, tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx_static, GGML_TYPE_I32, used, tokens);
    ggml_backend_buffer_t static_buffer = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    check(static_buffer != nullptr, "failed to allocate MoE test tensors");
    std::vector<float> input_values(cols * used * tokens);
    for (size_t i = 0; i < input_values.size(); ++i) {
        input_values[i] = 0.25f + 0.02f * std::cos((float) i);
    }
    const int32_t route_ids[tokens] = { 1, 3 };
    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size());
    ggml_backend_tensor_set(input, input_values.data(), 0, input_values.size() * sizeof(float));
    ggml_backend_tensor_set(ids, route_ids, 0, sizeof(route_ids));

    ggml_init_params compute_params = {
        /*.mem_size   =*/ GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_compute = ggml_init(compute_params);
    ggml_tensor * output = ggml_mul_mat_id(ctx_compute, weight, input, ids);
    ggml_opt_params opt_params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    opt_params.ctx_compute = ctx_compute;
    opt_params.inputs = input;
    opt_params.outputs = output;
    opt_params.optimizer = GGML_OPT_OPTIMIZER_TYPE_QLION_QAT;
    opt_params.get_opt_pars = test_qlion_optimizer_params;
    ggml_opt_context_t opt = ggml_opt_init(opt_params);
    ggml_opt_alloc(opt, true);
    ggml_set_zero(ggml_opt_labels(opt));
    check(ggml_opt_grad_acc(opt, weight) == nullptr, "MoE QAT allocated a persistent full gradient accumulator");
    moe_op_trace trace;
    ggml_backend_sched_set_eval_callback(sched, trace_moe_ops, &trace);
    ggml_opt_result_t result = ggml_opt_result_init();
    ggml_opt_eval(opt, result);
    check(trace.routed_update, "MoE QAT did not use the routed optimizer update");
    check(!trace.full_gradient, "MoE QAT materialized a full expert gradient tensor");

    std::vector<uint8_t> weight_after(weight_data.size());
    ggml_backend_tensor_get(weight, weight_after.data(), 0, weight_after.size());
    const size_t expert_bytes = ggml_row_size(weight_type, cols) * rows;
    check(memcmp(weight_after.data(), weight_data.data(), expert_bytes) == 0, "inactive MoE expert 0 changed");
    check(memcmp(weight_after.data() + 2 * expert_bytes, weight_data.data() + 2 * expert_bytes, expert_bytes) == 0,
        "inactive MoE expert 2 changed");
    check(memcmp(weight_after.data() + expert_bytes, weight_data.data() + expert_bytes, expert_bytes) != 0,
        "active MoE expert 1 did not change");
    check(memcmp(weight_after.data() + 3 * expert_bytes, weight_data.data() + 3 * expert_bytes, expert_bytes) != 0,
        "active MoE expert 3 did not change");

    ggml_opt_result_free(result);
    ggml_opt_free(opt);
    ggml_backend_buffer_free(static_buffer);
    ggml_free(ctx_static);
    ggml_free(ctx_compute);
    ggml_backend_sched_free(sched);
    ggml_backend_free(backend);
}

static void test_embedding_sparse_qat(enum qat_weight_format format) {
    constexpr int64_t cols = 64;
    constexpr int64_t rows = 6;
    constexpr int64_t indices = 4;
    const enum ggml_type weight_type = qat_weight_ggml_type(format);
    std::vector<float> weight_values(cols * rows);
    for (size_t i = 0; i < weight_values.size(); ++i) {
        weight_values[i] = 0.3f + 0.05f * std::sin(0.09f * (float) i);
    }
    const std::vector<uint8_t> weight_data = quantize_rows(weight_type, weight_values, cols);

    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t backends[] = { backend };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_init_params static_params = {
        /*.mem_size   =*/ 4 * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_static = ggml_init(static_params);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx_static, weight_type, cols, rows);
    ggml_set_name(weight, "embedding.weight");
    ggml_set_param(weight);
    ggml_tensor * ids = ggml_new_tensor_1d(ctx_static, GGML_TYPE_I32, indices);
    ggml_backend_buffer_t static_buffer = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    check(static_buffer != nullptr, "failed to allocate embedding test tensors");
    const int32_t row_ids[indices] = { 1, 4, 1, 4 };
    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size());
    ggml_backend_tensor_set(ids, row_ids, 0, sizeof(row_ids));

    ggml_init_params compute_params = {
        /*.mem_size   =*/ GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_compute = ggml_init(compute_params);
    ggml_tensor * output = ggml_get_rows(ctx_compute, weight, ids);
    ggml_opt_params opt_params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    opt_params.ctx_compute = ctx_compute;
    opt_params.inputs = ids;
    opt_params.outputs = output;
    opt_params.optimizer = GGML_OPT_OPTIMIZER_TYPE_QLION_QAT;
    opt_params.get_opt_pars = test_qlion_optimizer_params;
    ggml_opt_context_t opt = ggml_opt_init(opt_params);
    ggml_opt_alloc(opt, true);
    ggml_set_zero(ggml_opt_labels(opt));
    check(ggml_opt_grad_acc(opt, weight) == nullptr, "embedding QAT allocated a persistent full gradient accumulator");
    moe_op_trace trace;
    ggml_backend_sched_set_eval_callback(sched, trace_moe_ops, &trace);
    ggml_opt_result_t result = ggml_opt_result_init();
    ggml_opt_eval(opt, result);
    check(trace.rows_update, "embedding QAT did not use the sparse row optimizer update");
    check(!trace.rows_gradient, "embedding QAT materialized a full row gradient tensor");

    std::vector<uint8_t> weight_after(weight_data.size());
    ggml_backend_tensor_get(weight, weight_after.data(), 0, weight_after.size());
    const size_t row_bytes = ggml_row_size(weight_type, cols);
    check(memcmp(weight_after.data(), weight_data.data(), row_bytes) == 0, "inactive embedding row 0 changed");
    check(memcmp(weight_after.data() + 2 * row_bytes, weight_data.data() + 2 * row_bytes, row_bytes) == 0,
        "inactive embedding row 2 changed");
    check(memcmp(weight_after.data() + 3 * row_bytes, weight_data.data() + 3 * row_bytes, row_bytes) == 0,
        "inactive embedding row 3 changed");
    check(memcmp(weight_after.data() + 5 * row_bytes, weight_data.data() + 5 * row_bytes, row_bytes) == 0,
        "inactive embedding row 5 changed");

    ggml_opt_result_free(result);
    ggml_opt_free(opt);
    ggml_backend_buffer_free(static_buffer);
    ggml_free(ctx_static);
    ggml_free(ctx_compute);
    ggml_backend_sched_free(sched);
    ggml_backend_free(backend);
}

struct qlion_accumulation_trace {
    bool sparse = false;
    bool dense = false;
    bool full_f32 = false;
    bool q8_microgradient_host = false;
};

static bool trace_qlion_accumulation(ggml_tensor * tensor, bool ask, void * userdata) {
    GGML_UNUSED(ask);
    qlion_accumulation_trace & trace = *(qlion_accumulation_trace *) userdata;
    trace.sparse = trace.sparse || tensor->op == GGML_OP_ACC_QLION_QAT_ROWS;
    trace.dense = trace.dense || tensor->op == GGML_OP_ACC_QLION_QAT;
    trace.full_f32 = trace.full_f32 ||
        (tensor->type == GGML_TYPE_F32 && tensor->ne[0] == 64 && tensor->ne[1] == 64);
    trace.q8_microgradient_host = trace.q8_microgradient_host ||
        (tensor->op == GGML_OP_CPY && tensor->type == GGML_TYPE_Q8_0 && tensor->src[0] &&
         tensor->src[0]->type == GGML_TYPE_F32 && tensor->buffer && ggml_backend_buffer_is_host(tensor->buffer));
    return false;
}

static void test_qlion_lazy_gradient_state(enum qat_weight_format format, ggml_backend_dev_t device, bool grad_cpu = false) {
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    check(backend != nullptr, "failed to create lazy-state backend");
    ggml_backend_t cpu_backend = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU ? nullptr :
        ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t backends[] = { backend, cpu_backend };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, cpu_backend ? 2 : 1,
        GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_init_params static_params = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_static = ggml_init(static_params);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx_static, qat_weight_ggml_type(format), 64, 64);
    ggml_set_name(weight, "rows.weight");
    ggml_set_param(weight);
    ggml_tensor * ids = ggml_new_tensor_1d(ctx_static, GGML_TYPE_I32, 3);
    ggml_tensor * ids_large = ggml_new_tensor_1d(ctx_static, GGML_TYPE_I32, 5);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    std::vector<float> values(64 * 64, 0.25f);
    const std::vector<uint8_t> initial = quantize_rows(qat_weight_ggml_type(format), values, 64);
    const int32_t row_ids[] = { 1, 3, 1 };
    const int32_t large_row_ids[] = { 1, 5, 6, 2, 1 };
    ggml_backend_tensor_set(weight, initial.data(), 0, initial.size());
    ggml_backend_tensor_set(ids, row_ids, 0, sizeof(row_ids));
    ggml_backend_tensor_set(ids_large, large_row_ids, 0, sizeof(large_row_ids));

    ggml_opt_params opt_params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    opt_params.optimizer = GGML_OPT_OPTIMIZER_TYPE_QLION_QAT;
    opt_params.opt_period = 4;
    opt_params.get_opt_pars = test_qlion_optimizer_params;
    opt_params.qat_grad_accumulator_cpu = grad_cpu;
    ggml_opt_context_t opt = ggml_opt_init(opt_params);
    ggml_opt_qat_register_param(opt, weight);
    ggml_opt_set_current_period(opt, 2);
    ggml_opt_result_t opt_result = ggml_opt_result_init();
    check(ggml_opt_qat_state_gradient_accumulator(opt, 0) == nullptr,
        "QLion allocated gradient state before graph classification");

    ggml_init_params compute_params = {
        GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true),
        nullptr,
        true,
    };
    ggml_context * ctx_compute = ggml_init(compute_params);
    ggml_tensor * output = ggml_get_rows(ctx_compute, weight, ids);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx_compute, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(graph, output);
    ggml_opt_prepare_alloc(opt, ctx_compute, graph, ids, output);
    ggml_opt_alloc(opt, true);
    ggml_tensor * gradient_state = ggml_opt_qat_state_gradient_accumulator(opt, 0);
    check(gradient_state != nullptr, "QLion did not select gradient state from the graph");
    if (grad_cpu) {
        check(ggml_backend_buffer_is_host(gradient_state->buffer), "QLion gradient state was not allocated in host RAM");
        check(!ggml_backend_buffer_is_host(ggml_opt_qat_state_momentum(opt, 0)->buffer), "QLion momentum left the GPU");
    }
    check(gradient_state->type == GGML_TYPE_Q8_0 && gradient_state->ne[1] == 6,
        "pure GET_ROWS_BACK gradient did not select compact Q8 row state");
    std::vector<float> labels_zero(ggml_nelements(ggml_opt_labels(opt)), 0.0f);
    ggml_backend_tensor_set(ggml_opt_labels(opt), labels_zero.data(), 0, labels_zero.size() * sizeof(float));
    qlion_accumulation_trace trace;
    ggml_backend_sched_set_eval_callback(sched, trace_qlion_accumulation, &trace);
    ggml_opt_eval(opt, opt_result);
    check(trace.sparse && !trace.dense && !trace.full_f32,
        "pure GET_ROWS_BACK created a full F32 gradient or selected dense Q8 accumulation");

    ggml_context * ctx_compute_large = ggml_init(compute_params);
    ggml_tensor * output_large = ggml_get_rows(ctx_compute_large, weight, ids_large);
    ggml_cgraph * graph_large = ggml_new_graph_custom(ctx_compute_large, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(graph_large, output_large);
    ggml_opt_prepare_alloc(opt, ctx_compute_large, graph_large, ids_large, output_large);
    ggml_opt_alloc(opt, true);
    gradient_state = ggml_opt_qat_state_gradient_accumulator(opt, 0);
    check(gradient_state->type == GGML_TYPE_Q8_0 && gradient_state->ne[1] >= 10 && gradient_state->ne[1] < weight->ne[1],
        "sparse gradient state failed to grow with larger microbatch");
    labels_zero.assign(ggml_nelements(ggml_opt_labels(opt)), 0.0f);
    ggml_backend_tensor_set(ggml_opt_labels(opt), labels_zero.data(), 0, labels_zero.size() * sizeof(float));
    ggml_opt_eval(opt, opt_result);
    check(ggml_opt_step(opt) == 1, "short QLion accumulation period did not produce one optimizer step");
    double loss = 0.0;
    ggml_opt_result_loss(opt_result, &loss, nullptr);
    check(std::abs(loss - 0.0625) < 1.0e-5, "short QLion accumulation period changed reported loss scaling");

    std::vector<uint8_t> weight_after(initial.size());
    ggml_backend_tensor_get(weight, weight_after.data(), 0, weight_after.size());
    check(weight_after != initial, "sparse gradient growth lost the optimizer update");
    ggml_tensor * momentum_state = ggml_opt_qat_state_momentum(opt, 0);
    const size_t momentum_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, 64);
    std::vector<uint8_t> first_row_momentum(momentum_row_bytes);
    ggml_backend_tensor_get(momentum_state, first_row_momentum.data(), 3 * momentum_row_bytes, momentum_row_bytes);
    check(std::any_of(first_row_momentum.begin(), first_row_momentum.end(), [](uint8_t byte) { return byte != 0; }),
        "sparse gradient growth lost a row from the first microbatch");

    ggml_opt_free(opt);
    ggml_opt_result_free(opt_result);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx_static);
    ggml_free(ctx_compute);
    ggml_free(ctx_compute_large);
    ggml_backend_sched_free(sched);
    if (cpu_backend) {
        ggml_backend_free(cpu_backend);
    }
    ggml_backend_free(backend);
}

static void test_qlion_mixed_gradient_state(enum qat_weight_format format, ggml_backend_dev_t device, bool grad_cpu = false, int period = 2) {
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    ggml_backend_t cpu_backend = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU ? nullptr :
        ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t backends[] = { backend, cpu_backend };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, cpu_backend ? 2 : 1,
        GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_init_params static_params = { 3 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_static = ggml_init(static_params);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx_static, qat_weight_ggml_type(format), 64, 64);
    ggml_set_name(weight, "mixed.weight");
    ggml_set_param(weight);
    ggml_tensor * ids = ggml_new_tensor_1d(ctx_static, GGML_TYPE_I32, 3);
    ggml_tensor * x = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, 64, 3);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    const std::vector<float> weight_values(64 * 64, 0.25f);
    const std::vector<uint8_t> weight_data = quantize_rows(qat_weight_ggml_type(format), weight_values, 64);
    const int32_t row_ids[] = { 1, 3, 1 };
    const std::vector<float> x_values(64 * 3, 0.1f);
    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size());
    ggml_backend_tensor_set(ids, row_ids, 0, sizeof(row_ids));
    ggml_backend_tensor_set(x, x_values.data(), 0, x_values.size() * sizeof(float));

    ggml_opt_params opt_params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    opt_params.optimizer = GGML_OPT_OPTIMIZER_TYPE_QLION_QAT;
    opt_params.opt_period = period;
    opt_params.get_opt_pars = test_qlion_optimizer_params;
    opt_params.qat_grad_accumulator_cpu = grad_cpu;
    ggml_opt_context_t opt = ggml_opt_init(opt_params);
    ggml_opt_qat_register_param(opt, weight);
    qlion_accumulation_trace trace;
    ggml_backend_sched_set_eval_callback(sched, trace_qlion_accumulation, &trace);
    std::vector<ggml_context *> compute_contexts;
    for (int micro = 0; micro < period; ++micro) {
        ggml_init_params compute_params = {
            GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true),
            nullptr,
            true,
        };
        ggml_context * ctx_compute = ggml_init(compute_params);
        compute_contexts.push_back(ctx_compute);
        ggml_tensor * output = ggml_add(ctx_compute, ggml_get_rows(ctx_compute, weight, ids), ggml_mul_mat(ctx_compute, weight, x));
        ggml_cgraph * graph = ggml_new_graph_custom(ctx_compute, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(graph, output);
        ggml_opt_prepare_alloc(opt, ctx_compute, graph, ids, output);
        ggml_opt_alloc(opt, true);
        ggml_tensor * gradient_state = ggml_opt_qat_state_gradient_accumulator(opt, 0);
        check(gradient_state && gradient_state->type == GGML_TYPE_Q8_0 && ggml_are_same_shape(weight, gradient_state),
            "mixed OUT_PROD and GET_ROWS_BACK did not select the full dense Q8 accumulator");
        if (grad_cpu) {
            check(ggml_backend_buffer_is_host(gradient_state->buffer), "dense Q8 accumulator was not allocated in host RAM");
            check(!ggml_backend_buffer_is_host(ggml_opt_qat_state_momentum(opt, 0)->buffer), "QLion momentum left the GPU");
        }
        std::vector<float> labels_zero(ggml_nelements(ggml_opt_labels(opt)), 0.0f);
        ggml_backend_tensor_set(ggml_opt_labels(opt), labels_zero.data(), 0, labels_zero.size() * sizeof(float));
        ggml_opt_eval(opt, nullptr);
        check(ggml_opt_step(opt) == (micro + 1) / period, "optimizer updated before the accumulation group completed");
        if (micro + 1 < period) {
            std::vector<uint8_t> actual(weight_data.size());
            ggml_backend_tensor_get(weight, actual.data(), 0, actual.size());
            check(actual == weight_data, "weights changed before the accumulation group completed");
        }
    }
    if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        check(trace.q8_microgradient_host == grad_cpu,
            "Q8_0 microgradient placement did not follow --qat-grad-accumulator");
    }
    ggml_tensor * momentum = ggml_opt_qat_state_momentum(opt, 0);
    std::vector<uint8_t> row_zero(ggml_row_size(GGML_TYPE_Q8_0, 64));
    ggml_backend_tensor_get(momentum, row_zero.data(), 0, row_zero.size());
    check(trace.dense && !trace.sparse, "mixed gradient did not use the dense Q8 accumulation operation");
    check(std::any_of(row_zero.begin(), row_zero.end(), [](uint8_t byte) { return byte != 0; }),
        "mixed gradient lost the dense OUT_PROD contribution to an untouched row");

    ggml_opt_free(opt);
    ggml_backend_buffer_free(buffer);
    for (ggml_context * ctx_compute : compute_contexts) {
        ggml_free(ctx_compute);
    }
    ggml_free(ctx_static);
    ggml_backend_sched_free(sched);
    if (cpu_backend) {
        ggml_backend_free(cpu_backend);
    }
    ggml_backend_free(backend);
}

static ggml_opt_optimizer_params test_moe_accumulation_params(void *) {
    auto params = ggml_opt_get_default_optimizer_params(nullptr);
    params.qlion_qat.alpha = 0.025f;
    params.qlion_qat.beta = 0.85f;
    params.qlion_qat.beta2 = params.qlion_qat.beta;
    params.qlion_qat.wd = 0.01f;
    return params;
}

static std::vector<uint8_t> moe_accumulation_trajectory(qat_weight_format format, bool fused, bool broadcast, bool automatic = false, bool mixed = false, bool actual = false, ggml_backend_dev_t device = nullptr) {
    const int64_t cols = 64, rows = 5, experts = 32, used = 2;
    auto * backend = device ? ggml_backend_dev_init(device, nullptr) : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (set_threads) set_threads(backend, 4);
    auto * cpu = device ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr) : nullptr;
    ggml_backend_t backends[] = { backend, cpu };
    auto * sched = ggml_backend_sched_new(backends, nullptr, cpu ? 2 : 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    auto * ctx_static = ggml_init({ 3*ggml_tensor_overhead(), nullptr, true });
    auto * weight = ggml_new_tensor_3d(ctx_static, qat_weight_ggml_type(format), cols, rows, experts);
    ggml_set_param(weight);
    ggml_set_name(weight, "moe.accumulation.weight");
    auto * input = ggml_new_tensor_3d(ctx_static, GGML_TYPE_F32, cols, broadcast ? 1 : used, 8);
    auto * ids = ggml_new_tensor_2d(ctx_static, GGML_TYPE_I32, used + 1, 8);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    std::vector<float> initial(ggml_nelements(weight));
    for (size_t i = 0; i < initial.size(); ++i) initial[i] = 0.2f + 0.1f*std::sin(i*0.13f);
    const auto data = quantize_rows(weight->type, initial, cols);
    ggml_backend_tensor_set(weight, data.data(), 0, data.size());
    auto params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
    params.optimizer = GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT;
    params.opt_period = 4;
    params.get_opt_pars = test_moe_accumulation_params;
    auto * opt = ggml_opt_init(params);
    if (!automatic) ggml_opt_set_qlion_moe_fused(opt, fused);
    if (actual) ggml_opt_set_qlion_moe_compact(opt, true);
    auto * compute = ggml_init({ 4*GGML_DEFAULT_GRAPH_SIZE*ggml_tensor_overhead() + 3*ggml_graph_overhead(), nullptr, true });
    std::vector<uint8_t> trajectory;
    for (int step = 0; step < 12; ++step) {
        const int64_t tokens = step >= 10 ? 8 : (step == 2 ? 3 : 1);
        std::vector<float> values(ggml_nelements(input));
        std::vector<int32_t> routes(ggml_nelements(ids), 0);
        for (size_t i = 0; i < values.size(); ++i) values[i] = 0.25f*std::cos(i*0.09f + step);
        for (int64_t t = 0; t < tokens; ++t) {
            routes[t*(used+1)] = step / 4 == 1 ? 27 : 1;
            routes[t*(used+1)+1] = t % 2 ? routes[t*(used+1)] : (step / 4 == 1 ? 31 : 3);
            if (step % 4 == 2 && t == 0) routes[t*(used+1)+1] = step / 4 == 1 ? 29 : 7;
        }
        ggml_backend_tensor_set(input, values.data(), 0, values.size()*sizeof(float));
        ggml_backend_tensor_set(ids, routes.data(), 0, routes.size()*sizeof(int32_t));
        ggml_reset(compute);
        auto * a = ggml_view_3d(compute, input, cols, input->ne[1], tokens, input->nb[1], input->nb[2], 0);
        auto * routing = ggml_view_2d(compute, ids, used, tokens, ids->nb[1], 0);
        routing = ggml_view_2d(compute, ggml_cont(compute, routing), used, tokens, used*sizeof(int32_t), 0);
        auto * output = ggml_mul_mat_id(compute, weight, a, routing);
        if (mixed && step >= 10) output = ggml_add(compute, output, ggml_mul_mat_id(compute, weight, a, routing));
        if (step == 3 || step == 11) output = ggml_scale(compute, output, 0.0f);
        auto * graph = ggml_new_graph_custom(compute, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(graph, output);
        ggml_opt_prepare_alloc(opt, compute, graph, input, output);
        ggml_opt_alloc(opt, true);
        auto * accumulator = actual ? nullptr : ggml_opt_qat_state_gradient_accumulator(opt, 0);
        if (!actual) check(accumulator != nullptr, "routed Q8 accumulator missing");
        const size_t dense_bytes = ggml_row_size(GGML_TYPE_Q8_0, cols)*rows*experts;
        if (!actual && fused && step < 10) check(ggml_nbytes(accumulator) < dense_bytes, "sparse expert accumulator retained dense storage");
        if (!actual && (!fused || step >= 10)) check(ggml_nbytes(accumulator) == dense_bytes, "dense accumulator fallback has wrong size");
        moe_op_trace trace;
        ggml_backend_sched_set_eval_callback(sched, trace_moe_ops, &trace);
        ggml_opt_eval(opt, nullptr);
        if (actual && !mixed) {
            accumulator = ggml_opt_qat_state_gradient_accumulator(opt, 0);
            check(accumulator && accumulator->ne[1] == (step % 4 >= 2 ? 3 : 2), "actual-route storage did not track the expert union");
            check(!trace.full_gradient, "actual-route accumulation allocated a full F32 expert gradient");
        }
        if (!actual) check(trace.full_gradient != (fused && ((!automatic && !mixed) || step < 10)), "unexpected full F32 expert gradient allocation");
        check(ggml_opt_step(opt) == (step + 1)/4, "MoE accumulation changed optimizer cadence");
        for (auto * tensor : { weight, ggml_opt_qat_state_momentum(opt, 0), ggml_opt_qat_state_residual(opt, 0) }) {
            const size_t offset = trajectory.size();
            trajectory.resize(offset + ggml_nbytes(tensor));
            ggml_backend_tensor_get(tensor, trajectory.data() + offset, 0, ggml_nbytes(tensor));
        }
    }
    ggml_opt_set_backend_sched(opt, nullptr);
    ggml_opt_free(opt);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx_static);
    ggml_free(compute);
    ggml_backend_free(cpu);
    ggml_backend_free(backend);
    return trajectory;
}

static void test_fused_moe_accumulation(ggml_backend_dev_t device, bool broadcast, int64_t cols, int64_t tokens = 5) {
    const int64_t rows = 5, experts = 8, used = 3;
    auto * backend = ggml_backend_dev_init(device, nullptr);
    check(backend != nullptr, "fused MoE backend init failed");
    auto * ctx = ggml_init({ 32*ggml_tensor_overhead() + 4*ggml_graph_overhead(), nullptr, true });
    auto * activations = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, broadcast ? 1 : used, tokens);
    auto * grad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rows, used, tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, tokens);
    auto * reference = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, cols, rows, experts);
    auto * fused = ggml_dup_tensor(ctx, reference);
    auto * outer = ggml_out_prod_id(ctx, activations, grad, ids, experts);
    auto * quantized = ggml_cast(ctx, outer, GGML_TYPE_Q8_0);
    auto * ref_reset = ggml_acc_qlion_qat(ctx, reference, quantized, true);
    auto * ref_add = ggml_acc_qlion_qat(ctx, reference, quantized, false);
    auto * fused_reset = ggml_acc_qlion_qat_id(ctx, fused, activations, grad, ids, true);
    auto * fused_add = ggml_acc_qlion_qat_id(ctx, fused, activations, grad, ids, false);
    std::vector<ggml_cgraph *> graphs;
    for (auto * output : { ref_reset, fused_reset, ref_add, fused_add }) {
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, output);
        graphs.push_back(graph);
    }
    check(ggml_backend_supports_op(backend, fused_reset), "CPU does not support fused MoE accumulator");
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "fused MoE allocation failed");
    std::vector<float> a(ggml_nelements(activations)), g(ggml_nelements(grad));
    std::vector<int32_t> routes(used*tokens);
    std::vector<uint8_t> expected(ggml_nbytes(reference)), actual(expected.size());
    for (int step = 0; step < 6; ++step) {
        for (size_t i = 0; i < a.size(); ++i) a[i] = 0.5f*std::sin(0.17f*i + step);
        for (size_t i = 0; i < g.size(); ++i) g[i] = 0.25f*std::cos(0.21f*i - step);
        for (size_t i = 0; i < routes.size(); ++i) routes[i] = step == 4 ? 0 : (i % 3 == 0 ? 1 : (i + step) % 4);
        // A masked microbatch must retain dense requantization semantics.
        if (step == 3) std::fill(g.begin(), g.end(), 0.0f);
        ggml_backend_tensor_set(activations, a.data(), 0, a.size()*sizeof(float));
        ggml_backend_tensor_set(grad, g.data(), 0, g.size()*sizeof(float));
        ggml_backend_tensor_set(ids, routes.data(), 0, routes.size()*sizeof(int32_t));
        const int index = step == 0 || step == 5 ? 0 : 2;
        check(ggml_backend_graph_compute(backend, graphs[index]) == GGML_STATUS_SUCCESS, "reference MoE accumulation failed");
        check(ggml_backend_graph_compute(backend, graphs[index+1]) == GGML_STATUS_SUCCESS, "fused MoE accumulation failed");
        ggml_backend_tensor_get(reference, expected.data(), 0, expected.size());
        ggml_backend_tensor_get(fused, actual.data(), 0, actual.size());
        check(actual == expected, "fused routed accumulator differs from dense Q8 bytes");
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void test_parabolic_search() {
    check(std::abs(qat_parabolic_vertex(1, 9, 1, 1) - 1.5) < 1e-12, "parabolic vertex differs from the quadratic minimum");
    check(std::isnan(qat_parabolic_vertex(1, 0, 1, 4)), "parabolic search accepted the left endpoint");
    check(std::isnan(qat_parabolic_vertex(1, 4, 1, 0)), "parabolic search accepted the right endpoint");
    check(std::isnan(qat_parabolic_vertex(1, 0, 1, 0)), "parabolic search accepted negative curvature");
    check(std::isnan(qat_parabolic_vertex(1, 0, 1, 2)), "parabolic search accepted a linear fit");
    check(std::abs(qat_parabolic_radius(0.01, 100, 5, 0.1) - 1.0) < 1e-12, "raised cosine peak differs from the maximum radius");
    check(std::abs(qat_parabolic_radius(0.01, 100, 5, 0.2) - 0.01) < 1e-12, "raised cosine trough differs from the minimum radius");
}

static void test_grouped_adamw(ggml_backend_dev_t device) {
    auto * backend = ggml_backend_dev_init(device, nullptr);
    check(backend != nullptr, "grouped AdamW backend init failed");
    constexpr int n = 77;
    for (int group : {8, 16, 32, 64}) {
        for (bool reconstruct : {false, true}) {
            for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q8_0}) {
                auto * ctx = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true});
                auto * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
                ggml_set_param(w);
                auto * g = ggml_dup_tensor(ctx, w);
                auto * m = ggml_new_tensor_1d(ctx, type, type == GGML_TYPE_Q8_0 ? 96 : n);
                auto * v = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (n + group - 1) / group);
                auto * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
                auto * out = ggml_opt_step_adamw_grouped(ctx, w, g, m, v, p, group, reconstruct);
                auto * graph = ggml_new_graph_custom(ctx, 16, false);
                ggml_build_forward_expand(graph, out);
                auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
                check(buffer != nullptr, "grouped AdamW buffer allocation failed");
                ggml_backend_buffer_clear(buffer, 0);
                std::vector<float> expected(n, 0.5f), gradient(n), decoded(n), actual(n);
                std::vector<double> previous_m(n), previous_v(ggml_nelements(v));
                std::vector<float> actual_v(previous_v.size());
                std::vector<uint8_t> packed(ggml_nbytes(m));
                ggml_backend_tensor_set(w, expected.data(), 0, ggml_nbytes(w));
                for (int step = 1; step <= 6; ++step) {
                    const float hp[8] = {0.003f, 0.9f, 0.98f, 1e-8f, 0.1f,
                        1.0f / (1.0f - std::pow(0.9f, step)), 1.0f / (1.0f - std::pow(0.98f, step)), 0.0f};
                    for (int i = 0; i < n; ++i) {
                        gradient[i] = std::sin(float(i * 17 + step * 9)) * (0.01f + i * 0.003f);
                    }
                    for (int begin = 0; begin < n; begin += group) {
                        const int end = std::min(n, begin + group);
                        double g2 = 0, m2 = 0;
                        for (int i = begin; i < end; ++i) {
                            const double grad = gradient[i];
                            previous_m[i] = hp[1] * previous_m[i] + (1.0 - hp[1]) * grad;
                            const double mh = previous_m[i] * hp[5];
                            m2 += mh * mh;
                            g2 += grad * grad;
                        }
                        m2 /= end - begin;
                        double & v_group = previous_v[begin / group];
                        v_group = hp[2] * v_group + (1.0 - hp[2]) * g2 / (end - begin);
                        const double vhat = v_group * hp[6];
                        const double a = reconstruct ? std::min(1.0, vhat / (m2 + hp[3])) : 0;
                        const double variance = vhat - a * m2;
                        double energy = 0;
                        for (int i = begin; i < end; ++i) {
                            const double mh = previous_m[i] * hp[5];
                            const double vi = a * mh * mh + variance;
                            energy += vi;
                            expected[i] = expected[i] * (1.0 - hp[0] * hp[4]) - hp[0] * mh / (std::sqrt(vi) + hp[3]);
                        }
                        check(std::abs(energy / (end - begin) - vhat) < 1e-10, "grouped reconstruction did not conserve energy");
                    }
                    ggml_backend_tensor_set(g, gradient.data(), 0, ggml_nbytes(g));
                    ggml_backend_tensor_set(p, hp, 0, sizeof(hp));
                    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "grouped AdamW graph failed");
                    ggml_backend_tensor_get(w, actual.data(), 0, ggml_nbytes(w));
                    ggml_backend_tensor_get(v, actual_v.data(), 0, ggml_nbytes(v));
                    ggml_backend_tensor_get(m, packed.data(), 0, packed.size());
                    if (type == GGML_TYPE_F32) {
                        std::memcpy(decoded.data(), packed.data(), packed.size());
                    } else {
                        decoded.resize(ggml_nelements(m));
                        ggml_get_type_traits(type)->to_float(packed.data(), decoded.data(), decoded.size());
                    }
                    for (int i = 0; i < n; ++i) {
                        check(std::abs(actual[i] - expected[i]) < 2e-6f, "grouped AdamW weight differs from FP64 reference");
                        const float tol = type == GGML_TYPE_F32 ? 1e-6f : 0.001f;
                        check(std::abs(decoded[i] - previous_m[i]) < tol, "grouped AdamW momentum differs from reference");
                        previous_m[i] = decoded[i];
                    }
                    for (size_t i = 0; i < previous_v.size(); ++i) {
                        check(std::abs(actual_v[i] - previous_v[i]) < 1e-7f, "grouped AdamW variance differs from reference");
                    }
                }
                ggml_backend_buffer_free(buffer);
                ggml_free(ctx);
            }
        }
    }
    printf("%s grouped AdamW reference passed\n", ggml_backend_dev_name(device));
    ggml_backend_free(backend);
}

int main() {
    test_parabolic_search();
    ggml_backend_load_all();
    if (const char * filter = getenv("QAT_TEST_IQ4_ONLY")) {
        int tested = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t device = ggml_backend_dev_get(i);
            if (strstr(ggml_backend_dev_name(device), filter)) {
                test_adaptive_iq4_states(device);
                ++tested;
            }
        }
        check(tested > 0, "no backend matched QAT_TEST_IQ4_ONLY");
        printf("QAT iq4 state tests passed on %d backend(s)\n", tested);
        return 0;
    }
    if (const char * filter = getenv("QAT_TEST_ADAPTIVE_ONLY")) {
        int tested = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t device = ggml_backend_dev_get(i);
            if (strstr(ggml_backend_dev_name(device), filter)) {
                if (strstr(ggml_backend_dev_name(device), "CUDA")) {
            for (bool broadcast : { false, true }) {
                for (auto format : { QAT_WEIGHT_MXFP4, QAT_WEIGHT_Q4_0, QAT_WEIGHT_Q8_0 }) {
                    check(moe_accumulation_trajectory(format, false, broadcast, false, false, false, device) ==
                        moe_accumulation_trajectory(format, true, broadcast, false, false, true, device),
                        "CUDA actual route accumulation changed the dense weight/momentum/residual trajectory");
                }
            }
        }
        test_small_q8_accumulator(device);
        test_training_cache_gradient(device);
        test_qlion2_warmup_trajectory(device);
        test_adaptive_statistics(device);
        test_adaptive_statistics(device, true);
                test_adaptive_backend_step(device);
                test_adaptive_backend_step(device, true);
                test_adaptive_iq4_states(device);
                test_adaptive_update_variants(device);
        test_adaptive_update_variants(device, true);
                ++tested;
            }
        }
        check(tested > 0, "no backend matched QAT_TEST_ADAPTIVE_ONLY");
        printf("QAT adaptive tests passed on %d backend(s)\n", tested);
        return 0;
    }

    test_zero_gradient(QAT_WEIGHT_MXFP4);
    test_zero_gradient(QAT_WEIGHT_Q4_0);
    test_zero_gradient(QAT_WEIGHT_Q8_0);
    test_q4_0_residual_round_trip();
    test_error_feedback(QAT_WEIGHT_MXFP4);
    test_error_feedback(QAT_WEIGHT_Q4_0);
    test_q8_0_momentum_cycles();
    test_zero_residual_blocks();
    test_output_formats();
    test_nonfinite_gradient_guard();
    test_reference_trajectory(QAT_WEIGHT_MXFP4);
    test_reference_trajectory(QAT_WEIGHT_Q4_0);
    test_q2_0_reference_trajectory();
    test_reference_trajectory(QAT_WEIGHT_Q8_0);
    test_state_resume_trajectory(QAT_WEIGHT_MXFP4);
    test_state_resume_trajectory(QAT_WEIGHT_Q4_0);
    test_state_resume_trajectory(QAT_WEIGHT_Q8_0);
    ggml_backend_dev_t cpu_device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    test_fp32_residual_registration();
    test_fp32_residual(cpu_device);
    test_preserve_weight_scale(cpu_device);
    benchmark_adaptive_trajectory(cpu_device);
    test_small_q8_accumulator(cpu_device);
    test_quantized_microgradient_accumulator(cpu_device);
    test_training_cache_gradient(cpu_device);
    test_qlion2_q2_groups(cpu_device);
    test_qlion2_warmup_trajectory(cpu_device);
    test_adaptive_statistics(cpu_device);
    test_adaptive_statistics(cpu_device, true);
    test_adaptive_backend_step(cpu_device);
    test_adaptive_backend_step(cpu_device, true);
    test_adaptive_update_variants(cpu_device);
    test_adaptive_update_variants(cpu_device, true);
    test_batched_router_backward(cpu_device, true);
    test_batched_router_backward(cpu_device, true, true, GGML_TYPE_F16);
    test_native_backend_step(QAT_WEIGHT_MXFP4, cpu_device, true);
    test_native_backend_step(QAT_WEIGHT_Q4_0, cpu_device, true);
    test_native_backend_step(QAT_WEIGHT_Q2_0, cpu_device, true);
    test_native_backend_step(QAT_WEIGHT_Q8_0, cpu_device, true);
    test_native_microbatch_step(QAT_WEIGHT_MXFP4, cpu_device, true);
    test_native_microbatch_step(QAT_WEIGHT_Q4_0, cpu_device, true);
    test_native_microbatch_step(QAT_WEIGHT_Q2_0, cpu_device, true);
    test_native_microbatch_step(QAT_WEIGHT_Q8_0, cpu_device, true);
    for (bool broadcast : { false, true }) {
        for (int64_t cols : { 32, 96, 704 }) test_fused_moe_accumulation(cpu_device, broadcast, cols);
        for (auto format : { QAT_WEIGHT_MXFP4, QAT_WEIGHT_Q4_0, QAT_WEIGHT_Q8_0, QAT_WEIGHT_Q2_0 }) {
            const auto reference = moe_accumulation_trajectory(format, false, broadcast);
            check(reference == moe_accumulation_trajectory(format, true, broadcast),
                "fused sparse/growing/dense MoE trajectory differs from reference weight/momentum/residual bytes");
            check(reference == moe_accumulation_trajectory(format, true, broadcast, false, false, true),
                "actual route accumulation changed the dense weight/momentum/residual trajectory");
            check(reference == moe_accumulation_trajectory(format, true, broadcast, true),
                "automatic sparse/dense MoE trajectory differs from reference");
        }
    }
    check(moe_accumulation_trajectory(QAT_WEIGHT_Q4_0, false, true, false, true) ==
        moe_accumulation_trajectory(QAT_WEIGHT_Q4_0, true, true, false, true), "mixed routed gradient fallback lost accumulated experts");
    test_fused_moe_accumulation(cpu_device, true, 64, 0);
    test_native_moe_dx(QAT_WEIGHT_MXFP4, cpu_device, true);
    test_native_moe_dx(QAT_WEIGHT_Q4_0, cpu_device, true);
    test_native_moe_dx(QAT_WEIGHT_Q8_0, cpu_device, true);
    test_native_moe_dx(QAT_WEIGHT_Q4_0, cpu_device, true, 33);
    test_native_moe_dx(QAT_WEIGHT_Q4_0, cpu_device, true, 129);
    for (const auto format : { QAT_WEIGHT_MXFP4, QAT_WEIGHT_Q4_0, QAT_WEIGHT_Q8_0 }) {
        for (const int64_t cols : { 96, 256, 288, 704 }) {
            for (const int n_threads : { 1, 4, 18 }) {
                test_native_moe_dx(format, cpu_device, true, 3, cols, 35, true, n_threads);
                test_native_moe_dx(format, cpu_device, true, 5, cols, 35, false, n_threads);
            }
        }
    }
    for (auto format : { QAT_WEIGHT_MXFP4, QAT_WEIGHT_Q4_0, QAT_WEIGHT_Q8_0 }) {
        test_native_routed_update(format, cpu_device, true, true);
        test_native_routed_update(format, cpu_device, true, false, 5);
    }
    test_native_routed_update(QAT_WEIGHT_MXFP4, cpu_device, true);
    test_native_routed_update(QAT_WEIGHT_Q4_0, cpu_device, true);
    test_native_routed_update(QAT_WEIGHT_Q8_0, cpu_device, true);
    test_native_rows_update(QAT_WEIGHT_MXFP4, cpu_device, true);
    test_native_rows_update(QAT_WEIGHT_Q4_0, cpu_device, true);
    test_native_rows_update(QAT_WEIGHT_Q2_0, cpu_device, true);
    test_native_rows_update(QAT_WEIGHT_Q8_0, cpu_device, true);
    test_native_sparse_rows_accumulation(QAT_WEIGHT_MXFP4, cpu_device, true);
    test_native_sparse_rows_accumulation(QAT_WEIGHT_Q4_0, cpu_device, true);
    test_native_sparse_rows_accumulation(QAT_WEIGHT_Q2_0, cpu_device, true);
    test_native_sparse_rows_accumulation(QAT_WEIGHT_Q8_0, cpu_device, true);
    test_grouped_adamw(cpu_device);
    const char * backend_filter = getenv("QAT_TEST_BACKEND");
    for (size_t i = 0; backend_filter && i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        if (!strstr(ggml_backend_dev_name(device), backend_filter)) {
            continue;
        }
        printf("Testing QAT backend: %s\n", ggml_backend_dev_name(device));
        if (strstr(ggml_backend_dev_name(device), "CUDA")) {
            test_grouped_adamw(device);
        }
        test_fp32_residual(device);
        test_preserve_weight_scale(device);
        test_small_q8_accumulator(device);
        test_quantized_microgradient_accumulator(device);
        test_training_cache_gradient(device);
        test_qlion2_warmup_trajectory(device);
        test_adaptive_statistics(device);
        test_adaptive_statistics(device, true);
        test_adaptive_backend_step(device);
        test_adaptive_backend_step(device, true);
        test_adaptive_update_variants(device);
        test_adaptive_update_variants(device, true);
        test_batched_router_backward(device, false);
        test_batched_router_backward(device, false, true);
        test_native_backend_step(QAT_WEIGHT_MXFP4, device, false);
        test_native_backend_step(QAT_WEIGHT_Q4_0, device, false);
        test_native_backend_step(QAT_WEIGHT_Q2_0, device, false);
        test_native_backend_step(QAT_WEIGHT_Q8_0, device, false);
        test_qlion2_q2_groups(device);
        test_native_microbatch_step(QAT_WEIGHT_MXFP4, device, false);
        test_native_microbatch_step(QAT_WEIGHT_Q4_0, device, false);
        test_native_microbatch_step(QAT_WEIGHT_Q2_0, device, false);
        test_native_microbatch_step(QAT_WEIGHT_Q8_0, device, false);
        test_native_moe_dx(QAT_WEIGHT_MXFP4, device, false);
        test_native_moe_dx(QAT_WEIGHT_Q4_0, device, false);
        test_native_moe_dx(QAT_WEIGHT_Q8_0, device, false);
        test_native_moe_dx(QAT_WEIGHT_Q4_0, device, false, 33);
        test_native_moe_dx(QAT_WEIGHT_Q4_0, device, false, 129);
        for (auto format : { QAT_WEIGHT_MXFP4, QAT_WEIGHT_Q4_0, QAT_WEIGHT_Q8_0 }) {
            test_native_routed_update(format, device, false);
            test_native_routed_update(format, device, false, true);
            test_native_routed_update(format, device, false, false, 5);
        }
        test_native_rows_update(QAT_WEIGHT_MXFP4, device, false);
        test_native_rows_update(QAT_WEIGHT_Q4_0, device, false);
        test_native_rows_update(QAT_WEIGHT_Q2_0, device, false);
        test_native_rows_update(QAT_WEIGHT_Q8_0, device, false);
        test_native_sparse_rows_accumulation(QAT_WEIGHT_MXFP4, device, false);
        test_native_sparse_rows_accumulation(QAT_WEIGHT_Q4_0, device, false);
        test_native_sparse_rows_accumulation(QAT_WEIGHT_Q2_0, device, false);
        test_native_sparse_rows_accumulation(QAT_WEIGHT_Q8_0, device, false);
        test_qlion_lazy_gradient_state(QAT_WEIGHT_MXFP4, device);
        test_qlion_lazy_gradient_state(QAT_WEIGHT_Q4_0, device);
        if (strstr(ggml_backend_dev_name(device), "CUDA")) {
            test_qlion_lazy_gradient_state(QAT_WEIGHT_Q8_0, device, true);
        }
        test_qlion_mixed_gradient_state(QAT_WEIGHT_MXFP4, device);
        test_qlion_mixed_gradient_state(QAT_WEIGHT_Q4_0, device);
        if (strstr(ggml_backend_dev_name(device), "CUDA")) {
            test_qlion_mixed_gradient_state(QAT_WEIGHT_Q8_0, device, true);
        }
    }
    for (int unit : { 1, 32, 256 }) {
        test_native_optimizer_graph(QAT_WEIGHT_Q4_0, unit);
        test_native_optimizer_graph(QAT_WEIGHT_Q4_0, unit, true);
    }
    test_native_optimizer_graph(QAT_WEIGHT_MXFP4);
    test_native_optimizer_graph(QAT_WEIGHT_Q4_0);
    test_native_optimizer_graph(QAT_WEIGHT_Q8_0);
    test_moe_sparse_qat(QAT_WEIGHT_MXFP4);
    test_moe_sparse_qat(QAT_WEIGHT_Q4_0);
    test_moe_sparse_qat(QAT_WEIGHT_Q8_0);
    test_embedding_sparse_qat(QAT_WEIGHT_MXFP4);
    test_embedding_sparse_qat(QAT_WEIGHT_Q4_0);
    test_embedding_sparse_qat(QAT_WEIGHT_Q8_0);
    test_qlion_lazy_gradient_state(QAT_WEIGHT_MXFP4, cpu_device);
    test_qlion_lazy_gradient_state(QAT_WEIGHT_Q4_0, cpu_device);
    test_qlion_lazy_gradient_state(QAT_WEIGHT_Q8_0, cpu_device);
    test_qlion_mixed_gradient_state(QAT_WEIGHT_MXFP4, cpu_device);
    test_qlion_mixed_gradient_state(QAT_WEIGHT_Q4_0, cpu_device);
    test_qlion_mixed_gradient_state(QAT_WEIGHT_Q4_0, cpu_device, false, 16);
    test_qlion_mixed_gradient_state(QAT_WEIGHT_Q8_0, cpu_device);
    printf("QAT reference tests passed\n");
    return 0;
}
